from typing import Dict, List, Optional, Any
from research_agent import ResearchAgent
from math_agent import MathAgent
from translation_agent import TranslationAgent
from models import get_deepseek_model
from mlflow_tracker import tracker
import time
import json
import re
import mlflow
from langchain_mcp_adapters.client import MultiServerMCPClient
import sys
import asyncio

class AgentSupervisor:
    def __init__(self):
        self.model = get_deepseek_model()
        self.translation_agent = TranslationAgent()
        self.research_agent = ResearchAgent()
        self.math_agent = MathAgent()
        self.mcp_servers = {
            "host-info": {
                "command": sys.executable,
                "args": ["host_info.py"],
                "transport": "stdio"
            }
        }
        self.client = MultiServerMCPClient(self.mcp_servers)
        self.tools = []
        self.model_with_tools = self.model

    async def load_mcp_tools(self):
        try:
            self.tools = await self.client.get_tools()
            self.model_with_tools = self.model.bind_tools(self.tools)
        except Exception as e:
            print(f"WARNING: Failed to load MCP tools: {e}")
            self.tools = []
            self.model_with_tools = self.model

    def _supervisor_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        run_id = tracker.start_run('supervisor')
        if "iteration_count" not in state:
            state["iteration_count"] = 0
        state["iteration_count"] += 1
        tracker.log_params('supervisor', {'iteration_count': state["iteration_count"]})
        if state["iteration_count"] > 3:
            state["next_agent"] = "end"
            tracker.log_params('supervisor', {
                'decision': 'end',
                'reason': 'max_iterations_exceeded'
            })
            tracker.end_run('supervisor')
            return state
        start_time = time.time()
        try:
            self.client = MultiServerMCPClient(self.mcp_servers)
            self.tools = []
            self.model_with_tools = self.model

            async def load_mcp_tools():
                try:
                    self.tools = await self.client.get_tools()
                    self.model_with_tools = self.model.bind_tools(self.tools)
                except Exception as e:
                    print(f"WARNING: Failed to load MCP tools: {e}")
                    self.tools = []
                    self.model_with_tools = self.model

            try:
                latest_request = latest_msg.content if hasattr(latest_msg, 'content') else latest_msg.get('content', '')
            except Exception:
                latest_request = ""

            tracker.log_params('supervisor', {'latest_request': latest_request})

            decision = None
            reason = ""
            confidence = 1.0

            last_agent = state.get("last_agent")
            auto_translate = state.get("auto_translate", False)
            print(f"DEBUG: Supervisor Node - last_agent: {last_agent}, auto_translate: {auto_translate}")

            t0 = time.time()
            tracker.log_params('supervisor', {
                'last_agent': str(last_agent),
                'auto_translate': str(auto_translate)
            })
            t1 = time.time()
            print(f"DEBUG: log_params took {t1 - t0:.4f}s")

            if last_agent == "research_agent":
                if auto_translate:
                    decision = "translation_agent"
                    reason = "auto_translate_after_research"
                    state["auto_translate"] = False
                else:
                    decision = "end"
                    reason = "research_complete"
            elif last_agent == "translation_agent":
                decision = "end"
                reason = "translation_complete"
            elif last_agent == "math_agent":
                decision = "end"
                reason = "math_complete"
            else:
                print("DEBUG: Calling intelligent routing...")
                t_llm_start = time.time()
                decision, reason, confidence = self._intelligent_routing(latest_request)
                print(f"DEBUG: Intelligent routing took {time.time() - t_llm_start:.4f}s")

            t2 = time.time()
            tracker.log_params('supervisor', {
                'decision': decision,
                'reason': reason,
                'confidence': confidence
            })
            t3 = time.time()
            print(f"DEBUG: log_decision took {t3 - t2:.4f}s")

            processing_time = time.time() - start_time
            tracker.log_metric('supervisor', 'decision_time', processing_time)
            tracker.log_metric('supervisor', 'confidence', confidence)
            tracker.log_metric('supervisor', 'success', 1)

            state["next_agent"] = decision
            if decision == "research_agent":
                state["auto_translate"] = True
            
            try:
                t_snap_start = time.time()
                state_snapshot = state.copy()
                if 'messages' in state_snapshot:
                    serialized_msgs = []
                    for msg in state_snapshot['messages']:
                        if hasattr(msg, 'dict'):
                            serialized_msgs.append(msg.dict())
                        elif hasattr(msg, 'content'):
                            serialized_msgs.append({'role': getattr(msg, 'type', 'unknown'), 'content': msg.content})
                        else:
                            serialized_msgs.append(str(msg))
                    state_snapshot['messages'] = serialized_msgs
                
                json_str = json.dumps(state_snapshot, indent=2, ensure_ascii=False)
                t_json_end = time.time()
                tracker.log_text('supervisor', json_str, "state_snapshot.json")
                t_snap_end = time.time()
                print(f"DEBUG: Snapshot took {t_snap_end - t_snap_start:.4f}s (JSON: {t_json_end - t_snap_start:.4f}s, Log: {t_snap_end - t_json_end:.4f}s)")
            except Exception as e:
                print(f"记录状态快照时出错: {e}")
                
        except Exception as e:
            tracker.log_params('supervisor', {'error': str(e)})
            tracker.log_metric('supervisor', 'success', 0)
            state["next_agent"] = "end"
        finally:
            tracker.end_run('supervisor')
            
        return state
    
    @mlflow.trace(name='supervisor_routing')
    def _intelligent_routing(self, query: str) -> tuple:
        try:
            if query and isinstance(query, str):
                q = query.strip()
                if re.fullmatch(r"[0-9\s\.\+\-\*\/\%\(\)\^]+", q):
                    return "math_agent", "detected_arithmetic_expression", 0.99
        except Exception:
            pass

        try:
            if query and isinstance(query, str):
                q_lower = query.strip().lower()
                if '翻译' in q_lower or 'translate' in q_lower:
                    return "translation_agent", "detected_translation_intent", 0.95
        except Exception:
            pass

        try:
            if query and isinstance(query, str):
                q_lower = query.strip().lower()
                research_triggers = [
                    'introduce', 'introduce about', 'tell me about', 'what is', 'who is',
                    'describe', 'explain', 'overview', 'overview of', 'give an overview', 'introducing'
                ]
                if any(trigger in q_lower for trigger in research_triggers):
                    if re.search(r"[0-9]", q_lower) and re.search(r"[\+\-\*\/\%\^]", q_lower):
                        return "math_agent", "detected_arithmetic_in_question", 0.99
                    return "research_agent", "detected_research_query", 0.95
        except Exception:
            pass
        prompt = f'''你是一个专业的查询路由系统。请严格根据用户请求类型进行路由决策。

        路由规则：
        1. research_agent - 用于信息查询、介绍说明、研究报告等
        例如："介绍人工智能"、"Gemini 3.0是什么"、"什么是机器学习"、"解释量子计算"

        2. math_agent - 用于数学计算、统计分析等
        例如："计算15% of 200"、"解方程 x^2 + 5x + 6 = 0"、"统计分析数据"

        3. end - 简单问候、无需处理的内容

        用户请求: "{query}"

        请只返回JSON格式：
{{"agent": "research_agent|math_agent|end", "reason": "简短决策原因", "confidence": 0.0-1.0}}'''

        try:
            response = self.model.invoke([("system", prompt), ("user", "请分析并返回JSON结果")])
            try:
                routing_result = json.loads(response.content)
            except json.JSONDecodeError:
                content = response.content.strip()
                if content.startswith('{') and content.endswith('}'):
                    start = content.find('{')
                    end = content.rfind('}') + 1
                    json_text = content[start:end]
                    routing_result = json.loads(json_text)
                else:
                    raise ValueError("无法找到有效的JSON格式")
            
            agent = routing_result.get("agent", "end")
            reason = routing_result.get("reason", "默认决策")
            confidence = float(routing_result.get("confidence", 0.5))
            
            if agent not in ["research_agent", "math_agent", "end"]:
                agent = "end"
                
            return agent, reason, confidence
        except Exception as e:
            return "end", f"路由失败: {str(e)}", 0.3
    
    @mlflow.trace(name='supervisor_decision')
    def _decide_next_agent(self, state: Dict[str, Any]) -> str:
        return state.get("next_agent", "end")