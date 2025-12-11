from langchain_deepseek import ChatDeepSeek
import os
def get_deepseek_model():
    return ChatDeepSeek(
        model="deepseek-chat",
        api_key=os.environ["DEEPSEEK_API_KEY"]
    )