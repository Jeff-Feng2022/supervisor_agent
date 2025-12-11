import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from dotenv import load_dotenv
import uvicorn
import time
from mlflow_tracker import tracker
import re

# 导入智能体组件
from agent_supervisor import AgentSupervisor
from research_agent import ResearchAgent
from math_agent import MathAgent
from translation_agent import TranslationAgent

# 从main.py导入图创建逻辑
from main import create_multi_agent_graph

# 加载环境变量
load_dotenv()

# 设置API密钥
if "DEEPSEEK_API_KEY" not in os.environ:
    raise ValueError("DEEPSEEK_API_KEY environment variable not set")
if "TAVILY_API_KEY" not in os.environ:
    raise ValueError("TAVILY_API_KEY environment variable not set")

# 创建FastAPI应用
app = FastAPI(
    title="多智能体系统API",
    description="封装研究智能体和数学智能体的RESTful API",
    version="1.0.0"
)

# 初始化智能体组件
class AgentComponents:
    def __init__(self):
        self.supervisor = AgentSupervisor()
        self.research_agent = ResearchAgent()
        self.math_agent = MathAgent()
        self.translation_agent = TranslationAgent()
        
        # 创建多智能体图
        self.graph = create_multi_agent_graph(
                self.supervisor, 
                self.research_agent, 
                self.math_agent,
                self.translation_agent
        )

# 单例模式，避免重复初始化
agent_components = AgentComponents()

# 定义请求和响应模型
class QueryRequest(BaseModel):
    query: str = Field(..., description="用户查询内容")

class QueryResponse(BaseModel):
    query: str = Field(..., description="用户原始查询")
    response: str = Field(..., description="智能体的回答")
    agent_used: str = Field(..., description="实际使用的智能体")
    processing_time: Optional[float] = Field(
        None, 
        description="处理时间（秒）"
    )

# 自定义运行函数
def run_with_graph(query: str) -> Dict[str, Any]:
    """使用多智能体图处理查询"""
    initial_state = {
        "messages": [{"role": "user", "content": query}],
        "next_agent": None,
        "iteration_count": 0
    }
    return agent_components.graph.invoke(initial_state)

# 获取响应内容的辅助函数
def extract_response_content(result: Dict[str, Any]) -> str:
    """从智能体结果中提取响应内容"""
    if result and "messages" in result and result["messages"]:
        last_msg = result["messages"][-1]
        # 更严格的检查，确保只提取内容字段
        if hasattr(last_msg, 'content') and last_msg.content:
            # 如果内容是一个字符串，直接返回
            if isinstance(last_msg.content, str):
                return last_msg.content
            # 如果内容是其他类型，转换为字符串
            else:
                return str(last_msg.content)
        elif isinstance(last_msg, dict) and 'content' in last_msg and last_msg['content']:
            # 如果是字典形式且包含content键
            if isinstance(last_msg['content'], str):
                return last_msg['content']
            else:
                return str(last_msg['content'])
        else:
            # 尝试其他可能的字段
            if hasattr(last_msg, '__str__'):
                return str(last_msg)
            else:
                return "无法提取响应内容"
    return "未收到有效响应"

# API端点
@app.post("/query", response_model=QueryResponse, summary="发送查询到智能体系统")
async def query_agent(request: QueryRequest):
    """
    将用户查询发送到智能体系统并返回响应。
    
    系统会根据查询内容自动路由到合适的智能体：
    - 研究类问题 → 研究智能体
    - 数学计算类问题 → 数学智能体
    """
    start_time = time.time()
    
    # 开始API调用的MLflow运行
    api_run_id = tracker.start_run('api')
    
    # 记录API请求参数
    tracker.log_params('api', {
        'query': request.query,
        'agent_type': 'auto'
    })
    
    try:
        # 使用主管智能体自动路由到合适的智能体
        result = run_with_graph(request.query)
        content = extract_response_content(result)
        # 尝试确定使用的智能体类型
        agent_used = "supervisor_agent"
        # 简单的启发式方法来判断实际使用的智能体
        # 优先识别研究和数学响应关键词
        if "研究结果" in content:
            agent_used = "research_agent"
        elif "计算结果" in content:
            agent_used = "math_agent"
        elif "翻译结果" in content:
            agent_used = "translation_agent"
        else:
            # 如果返回的是纯数字或简单的算术表达式结果，也认定为 math_agent
            if isinstance(content, str):
                c = content.strip()
                if re.fullmatch(r"[0-9\s\.,+\-\*\/%\(\)]+", c):
                    agent_used = "math_agent"
        
        processing_time = time.time() - start_time
        
        # 记录API响应信息
        tracker.log_query_and_response('api', request.query, content, processing_time)
        tracker.log_params('api', {'agent_used': agent_used})
        tracker.log_metrics('api', {
            'success': 1,
            'processing_time': processing_time,
            'response_length': len(content)
        })
        
        # 结束API调用的MLflow运行
        tracker.end_run('api')
        
        return QueryResponse(
            query=request.query,
            response=content,
            agent_used=agent_used,
            processing_time=processing_time
        )
    except Exception as e:
        # 计算处理时间
        processing_time = time.time() - start_time
        
        # 记录错误信息
        error_msg = str(e)
        tracker.log_params('api', {'error': error_msg})
        tracker.log_metrics('api', {
            'success': 0,
            'processing_time': processing_time
        })
        
        # 结束API调用的MLflow运行
        tracker.end_run('api')
        
        raise HTTPException(status_code=500, detail=f"处理请求时出错: {error_msg}")


@app.get("/health", summary="健康检查端点")
async def health_check():
    """
    健康检查端点，验证API服务是否正常运行。
    """
    return {
        "status": "healthy",
        "message": "多智能体API服务正常运行"
    }

@app.get("/info", summary="获取API信息")
async def api_info():
    """
    获取API版本和功能信息。
    """
    return {
        "name": "多智能体系统API",
        "version": "1.0.0",
        "endpoints": [
            {"path": "/query", "method": "POST", "description": "发送查询到智能体系统"},
            {"path": "/health", "method": "GET", "description": "健康检查"},
            {"path": "/info", "method": "GET", "description": "获取API信息"}
        ],
        "agents": [
            {"type": "research", "description": "研究智能体，用于回答研究类问题"},
            {"type": "math", "description": "数学智能体，用于处理数学计算"},
            {"type": "supervisor", "description": "主管智能体，自动路由查询到合适的智能体"}
        ]
    }

# 主函数，用于本地运行
if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )