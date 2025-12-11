import os
from langgraph.prebuilt import create_react_agent
from models import get_deepseek_model
from mlflow_tracker import tracker
import time
import mlflow

class TranslationAgent:
    def __init__(self):
        self.agent = create_react_agent(
            model=get_deepseek_model(),
            tools=[],
            prompt=("You are a professional translation assistant.\n\n" 
                   "INSTRUCTIONS:\n" 
                   "- Translate text between languages accurately\n" 
                   "- After you're done with your tasks, respond to the supervisor directly\n" 
                   "- Respond ONLY with the translated text, do NOT include ANY other text."),
            name="translation_agent"
        )
    @mlflow.trace(name='translation')
    def run(self, query, source="unknown"):
        safe_query = str(query) if query is not None else ""
        run_id = tracker.start_run('translation')
        start_time = time.time()
        try:
            try:
                tracker.log_params('translation', {
                    'source': source,
                    'query_preview': safe_query[:100] + ("..." if len(safe_query) > 100 else "")
                })
            except Exception as log_error:
                print(f"Error logging parameters: {log_error}")
            result = self.agent.invoke({"messages": [{"role": "user", "content": safe_query}]})
            processing_time = time.time() - start_time
            response = ""
            if isinstance(result, dict) and 'messages' in result and result['messages']:
                last_msg = result['messages'][-1]
                if hasattr(last_msg, 'content'):
                    response = str(last_msg.content) if last_msg.content is not None else ""
                elif isinstance(last_msg, dict) and 'content' in last_msg:
                    response = str(last_msg['content']) if last_msg['content'] is not None else ""
                else:
                    response = str(last_msg) if last_msg is not None else ""
            else:
                response = str(result) if result is not None else ""
            
            tracker.log_query_and_response('translation', safe_query, response, processing_time)
            
            tracker.log_metrics('translation', {
                'success': 1,
                'processing_time': processing_time,
                'query_length': len(safe_query),
                'response_length': len(response)
            })
            
        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = str(e)
            tracker.log_params('translation', {'error': error_msg})
            tracker.log_metrics('translation', {'success': 0, 'processing_time': processing_time})
            raise
        finally:
            tracker.end_run('translation')
            
        return result
    
    def _translation_agent_node(self, state: dict) -> dict:
        source = "unknown"
        if state.get("research_result"):
            translation_request = f"请将以下研究结果翻译成英文：\n{state['research_result']}"
            source = "research_result"
        else:
            if state["messages"]:
                latest_msg = state["messages"][-1]
                latest_request = latest_msg.content if hasattr(latest_msg, 'content') else latest_msg.get('content', '')
            else:
                latest_request = ""
            translation_request = latest_request
            source = "user_message"
        
        try:
            result = self.run(translation_request, source=source)
            if isinstance(result, dict) and "messages" in result:
                last_message = result["messages"][-1]
                if hasattr(last_message, 'content'):
                    response_content = last_message.content
                elif isinstance(last_message, dict) and 'content' in last_message:
                    response_content = last_message['content']
                else:
                    response_content = str(last_message)
                
                clean_message = {
                    "role": "assistant",
                    "content": response_content
                }
                state["messages"].append(clean_message)
            else:
                state["messages"].append({
                    "role": "assistant", 
                    "content": f"翻译结果：{str(result)}"
                })
        except Exception as e:
            state["messages"].append({
                "role": "assistant", 
                "content": f"翻译过程中出现错误：{str(e)}"
            })
        
        state["last_agent"] = "translation_agent"
        
        return state