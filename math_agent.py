from langgraph.prebuilt import create_react_agent
import mlflow
from models import get_deepseek_model
from mlflow_tracker import tracker
import time

class MathAgent:
    def __init__(self):
        def add(a, b):
            return a + b
        
        def multiply(a, b):
            return a * b
        
        def divide(a, b):
            if b == 0:
                raise ValueError("Cannot divide by zero")
            return a / b
        
        self.agent = create_react_agent(
            model=get_deepseek_model(),
            tools=[add, multiply, divide],
            prompt=("You are a math expert agent.\n\n" 
                   "INSTRUCTIONS:\n" 
                   "- Assist ONLY with math-related tasks, DO NOT do any research\n" 
                   "- After you're done with your tasks, respond to the supervisor directly\n" 
                   "- Respond ONLY with the results of your work, do NOT include ANY other text."),
            name="math_agent"
        )
    
    @mlflow.trace(name='math')
    def run(self, query):
        run_id = tracker.start_run('math')
        
        tracker.log_params('math', {
            'query': query,
            'operation_type': 'math_calculation'
        })
        
        start_time = time.time()
        try:
            result = self.agent.invoke({"messages": [{"role": "user", "content": query}]})
            
            processing_time = time.time() - start_time
            
            if isinstance(result, dict) and 'messages' in result and result['messages']:
                last_msg = result['messages'][-1]
                response = last_msg.content if hasattr(last_msg, 'content') else last_msg.get('content', '')
            else:
                response = str(result)
            
            tracker.log_query_and_response('math', query, response, processing_time)
            
            tracker.log_metrics('math', {
                'success': 1,
                'processing_time': processing_time
            })
            
        except Exception as e:
            processing_time = time.time() - start_time
            
            error_msg = str(e)
            tracker.log_params('math', {'error': error_msg})
            tracker.log_metrics('math', {'success': 0, 'processing_time': processing_time})
            
            raise
        finally:
            tracker.end_run('math')
            
        return result
    
    def _math_agent_node(self, state: dict) -> dict:
        if state["messages"]:
            latest_msg = state["messages"][-1]
            latest_request = latest_msg.content if hasattr(latest_msg, 'content') else latest_msg.get('content', '')
        else:
            latest_request = ""
        
        try:
            result = self.run(latest_request)
            
            if isinstance(result, dict) and "messages" in result:
                state["messages"].extend(result["messages"])
            else:
                state["messages"].append({
                    "role": "assistant", 
                    "content": f"计算结果：{str(result)}"
                })
        except Exception as e:
            state["messages"].append({
                "role": "assistant", 
                "content": f"计算过程中出现错误：{str(e)}"
            })
        
        state["last_agent"] = "math_agent"
        
        return state