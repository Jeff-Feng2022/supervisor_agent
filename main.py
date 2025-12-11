import os
from getpass import getpass
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from typing import Dict, List, Optional, Any, TypedDict
from langchain_core.messages import HumanMessage
from mlflow_tracker import tracker
from langgraph.prebuilt import ToolNode

# 导入重构后的模块
from research_agent import ResearchAgent
from math_agent import MathAgent
from models import get_deepseek_model
from agent_supervisor import AgentSupervisor
from utils import pretty_print_message, pretty_print_messages

# 定义状态类型
class AgentState(Dict[str, Any]):
    messages: List[Any]
    next_agent: Optional[str] = None
    iteration_count: int = 0
    last_agent: Optional[str] = None
    auto_translate: bool = False
    research_result: Optional[str] = None

# 设置全局跟踪参数
tracker.set_global_params({
    "project_name": "agent_supervisor_system",
    "environment": "development",
    "version": "1.0.0"
})

# 创建多智能体图的函数
def create_multi_agent_graph(supervisor, research_agent, math_agent, translation_agent):
    # 创建状态图
    graph = StateGraph(AgentState)
    tool_node = ToolNode(supervisor.tools)
    # 添加节点
    graph.add_node("supervisor", supervisor._supervisor_node)
    graph.add_node("research_agent", research_agent._research_agent_node)
    graph.add_node("math_agent", math_agent._math_agent_node)
    graph.add_node("translation_agent", translation_agent._translation_agent_node)
    graph.add_node("tool_node", tool_node)
    # 设置入口点
    graph.set_entry_point("supervisor")
    
    # 添加边：主管决定下一个智能体
    graph.add_conditional_edges(
        "supervisor",
        supervisor._decide_next_agent,
        {
            "research_agent": "research_agent",
            "math_agent": "math_agent",
            "translation_agent": "translation_agent",
            "end": END
        }
    )
    
    # 所有智能体任务结束后都返回主管智能体
    graph.add_edge("math_agent", "supervisor")
    graph.add_edge("research_agent", "supervisor")
    graph.add_edge("translation_agent", "supervisor")
    graph.add_edge("tool_node", "supervisor")
    
    # 编译图
    return graph.compile()

# 演示函数
def demonstrate_agents():
    print("=== 智能体主管系统演示 ===")
    
    # 开始一个演示会话的MLflow运行
    demo_run_id = tracker.start_run('demo')
    
    try:
 
        print("\n3. 测试自定义多智能体图:")
        # 初始化各组件
        supervisor = AgentSupervisor()
        research_agent = ResearchAgent()
        math_agent = MathAgent()
        # 初始化翻译智能体
        from translation_agent import TranslationAgent
        translation_agent = TranslationAgent()
        
        # 创建多智能体图
        graph = create_multi_agent_graph(supervisor, research_agent, math_agent, translation_agent)
        
        # 可视化图结构
        try:
            from IPython.display import display, Image
            # 生成并显示图的PNG格式
            png_data = graph.get_graph().draw_mermaid_png()
            print("\n正在生成LangGraph图结构...")
            # 将图像保存到文件
            with open("langgraph_structure.png", "wb") as f:
                f.write(png_data)
            print("图结构已保存为 langgraph_structure.png")
        except Exception as e:
            print(f"无法生成图结构可视化: {e}")
            # 输出Mermaid格式的文本表示
            print("\n图结构的Mermaid表示:")
            print(graph.get_graph().draw_mermaid())
        
       
        
    except Exception as e:
        # 记录演示过程中的错误
        error_msg = str(e)
        tracker.log_params('demo', {'error': error_msg})
        tracker.log_metrics('demo', {'success': 0})
        print(f"演示过程中出错: {error_msg}")
    finally:
        # 结束演示会话的MLflow运行
        tracker.end_run('demo')
        # 确保所有其他运行都已结束
        tracker.end_all_runs()
