from langchain_tavily import TavilySearch
from langgraph.prebuilt import create_react_agent
from models import get_deepseek_model
from mlflow_tracker import tracker
import time
import mlflow


class ResearchAgent:
    def __init__(self):
        self.web_search = TavilySearch(max_results=1)
        self.agent = create_react_agent(
            model=get_deepseek_model(),
            tools=[self.web_search],
            prompt=("You are a research agent.\n\nINSTRUCTIONS:\n- Assist ONLY with research-related tasks, DO NOT do any math\n- After you're done with your tasks, respond to the supervisor directly\n- Respond ONLY with the results of your work, do NOT include ANY other text."),
            name="research_agent"
        )

    @mlflow.trace(name='research')
    def run(self, query):
        safe_query = str(query) if query is not None else ""
        run_id = tracker.start_run('research')
        start_time = time.time()
        try:
            try:
                tracker.log_params('research', {
                    'query': safe_query.encode('utf-8', errors='replace').decode('utf-8'),
                    'tool': 'TavilySearch'
                })
            except Exception as log_error:
                print(f"Error logging parameters: {log_error}")
            try:
                result = self.agent.invoke({"messages": [{"role": "user", "content": safe_query}]})
            except Exception as invoke_error:
                raise RuntimeError(f"Query execution failed: {invoke_error}")

            processing_time = time.time() - start_time

            response = ""
            try:
                if isinstance(result, dict) and 'messages' in result and result['messages']:
                    last_msg = result['messages'][-1]
                    if hasattr(last_msg, 'content'):
                        content_str = str(last_msg.content) if last_msg.content is not None else ""
                        response = content_str.encode('utf-8', errors='replace').decode('utf-8')
                    else:
                        content = last_msg.get('content', '')
                        content_str = str(content) if content is not None else ""
                        response = content_str.encode('utf-8', errors='replace').decode('utf-8')
                else:
                    result_str = str(result) if result is not None else ""
                    response = result_str.encode('utf-8', errors='replace').decode('utf-8')
            except Exception as parse_error:
                response = f"[Error parsing response: {parse_error}]"

            try:
                tracker.log_query_and_response('research', safe_query, response, processing_time)
            except Exception as log_error:
                print(f"Error logging query and response: {log_error}")

            try:
                tracker.log_metrics('research', {
                    'success': 1,
                    'processing_time': processing_time
                })
            except Exception as log_error:
                print(f"Error logging metrics: {log_error}")

        except Exception as e:
            processing_time = time.time() - start_time

            try:
                error_msg = str(e).encode('utf-8', errors='replace').decode('utf-8')
                tracker.log_params('research', {'error': error_msg})
                tracker.log_metrics('research', {'success': 0, 'processing_time': processing_time})
            except Exception as log_error:
                print(f"Error logging error: {log_error}")

            raise
        finally:
            try:
                tracker.end_run('research')
            except Exception as end_error:
                print(f"Error ending MLflow run: {end_error}")

        return result

    def _research_agent_node(self, state: dict) -> dict:
        if state["messages"]:
            latest_msg = state["messages"][-1]
            latest_request = latest_msg.content if hasattr(latest_msg, 'content') else latest_msg.get('content', '')
        else:
            latest_request = ""

        try:
            result = self.run(latest_request)

            if isinstance(result, dict) and "messages" in result and result["messages"]:
                state["messages"].extend(result["messages"])
                last_msg = result["messages"][-1]
                research_content = last_msg.get("content", "") if isinstance(last_msg, dict) else str(last_msg)
                state["research_result"] = research_content
            else:
                content = f"研究结果：{str(result)}"
                state["messages"].append({
                    "role": "assistant",
                    "content": content
                })
                state["research_result"] = content
        except Exception as e:
            error_content = f"研究过程中出现错误：{str(e)}"
            state["messages"].append({
                "role": "assistant",
                "content": error_content
            })
            state["research_result"] = error_content

        state["auto_translate"] = True
        state["last_agent"] = "research_agent"

        return state