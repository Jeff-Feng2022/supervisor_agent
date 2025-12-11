import streamlit as st
import requests
import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json

# Page configuration
st.set_page_config(
    page_title="AI Agent Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        padding: 1rem;
        background: linear-gradient(90deg, #f0f2f6, #e6e9ef);
        border-radius: 10px;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        border-left: 4px solid #1f77b4;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left-color: #2196f3;
    }
    .assistant-message {
        background-color: #f3e5f5;
        border-left-color: #9c27b0;
    }
    .status-indicator {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 8px;
    }
    .status-online {
        background-color: #4caf50;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #dee2e6;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Session state initialization
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_stats" not in st.session_state:
    st.session_state.chat_stats = {
        "total_queries": 0,
        "successful_queries": 0,
        "total_response_time": 0,
        "agent_usage": {"auto": 0}
    }
if "api_status" not in st.session_state:
    st.session_state.api_status = {"online": False, "last_check": None}

# API configuration
API_BASE_URL = "http://localhost:8000"

def check_api_status():
    """Check if the API is online and working"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            st.session_state.api_status = {
                "online": True, 
                "last_check": datetime.now(),
                "response": response.json()
            }
            return True
    except:
        st.session_state.api_status = {
            "online": False, 
            "last_check": datetime.now()
        }
    return False

def call_api(query):
    """Make API call to the agent system"""
    try:
        response = requests.post(
            f"{API_BASE_URL}/query",
            json={"query": query},
            timeout=120
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        return None
    except Exception as e:
        st.error(f"Unexpected Error: {str(e)}")
        return None

def update_chat_stats(response_time, success=True):
    """Update chat statistics"""
    stats = st.session_state.chat_stats
    stats["total_queries"] += 1
    stats["total_response_time"] += response_time
    if success:
        stats["successful_queries"] += 1

def get_agent_distribution_data():
    """Get data for agent usage pie chart"""
    stats = st.session_state.chat_stats["agent_usage"]
    if not stats:
        return None
    
    labels = list(stats.keys())
    values = list(stats.values())
    return labels, values

# Main header
st.markdown('<h1 class="main-header">🤖 AI Agent Chatbot</h1>', unsafe_allow_html=True)

# Sidebar for controls and stats
with st.sidebar:
    st.header("🛠️ Control Panel")
    
    # API Status
    st.subheader("API Status")
    if st.button("🔄 Check Status", help="Check if the API is running"):
        check_api_status()
    
    if st.session_state.api_status["online"]:
        st.markdown('<span class="status-indicator status-online"></span><strong>API Online</strong>', unsafe_allow_html=True)
        if st.session_state.api_status.get("response"):
            info = st.session_state.api_status["response"]
            # 更改API描述以反映新增的翻译功能
            st.info(f"Version: {info.get('version', 'Unknown')}")
            # 显示支持的智能体信息
            agents_info = info.get('agents', [])
            if agents_info:
                st.write("Supported Agents:")
                for agent in agents_info:
                    st.write(f"- {agent.get('type', '')}: {agent.get('description', '')}")

    else:
        st.error("🔴 API Offline")
        if st.session_state.api_status["last_check"]:
            st.warning(f"Last checked: {st.session_state.api_status['last_check'].strftime('%H:%M:%S')}")
    
    st.divider()
    
    # Chat Statistics
    st.subheader("📊 Chat Statistics")
    stats = st.session_state.chat_stats
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Queries", stats["total_queries"])
    with col2:
        if stats["total_queries"] > 0:
            success_rate = (stats["successful_queries"] / stats["total_queries"]) * 100
            st.metric("Success Rate", f"{success_rate:.1f}%")
        else:
            st.metric("Success Rate", "0%")
    
    if stats["total_queries"] > 0:
        avg_time = stats["total_response_time"] / stats["total_queries"]
        st.metric("Avg Response Time", f"{avg_time:.2f}s")
    
    # Agent usage pie chart
    if sum(stats["agent_usage"].values()) > 0:
        labels, values = get_agent_distribution_data()
        if labels and values:
            fig = px.pie(
                values=values, 
                names=labels,
                title="Agent Usage Distribution",
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
 
    
    # Clear chat
    if st.button("🗑️ Clear Chat History", help="Remove all chat messages"):
        st.session_state.messages = []
        st.rerun()

# Main chat interface
# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "timestamp" in message:
            st.caption(f"Response time: {message.get('response_time', 'N/A')}s | {message['timestamp']}")

# Chat input
if query := st.chat_input("Ask me anything..."):
    # Add user message
    st.session_state.messages.append({
        "role": "user", 
        "content": query,
        "timestamp": datetime.now().strftime("%H:%M:%S")
    })
    
    # Display user message immediately
    with st.chat_message("user"):
        st.markdown(query)
    
    # Make API call
    with st.spinner("🤖 AI Agent is thinking..."):
        start_time = time.time()
        response_data = call_api(query)
        end_time = time.time()
        response_time = end_time - start_time
    
    if response_data:
        # Add assistant response
        response_text = response_data.get("response", "No response received")
        st.session_state.messages.append({
            "role": "assistant",
            "content": response_text,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "response_time": response_time
        })
        
        # Update statistics
        update_chat_stats(response_time, True)
        
        # Display assistant response
        with st.chat_message("assistant"):
            st.markdown(response_text)
            st.caption(f"Response time: {response_time:.2f}s | {datetime.now().strftime('%H:%M:%S')}")
    else:
        # Add error response
        st.session_state.messages.append({
            "role": "assistant",
            "content": "❌ Sorry, I couldn't process your request. Please check if the API is running.",
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "response_time": response_time
        })
        update_chat_stats(response_time, False)
        
        # Display error message
        with st.chat_message("assistant"):
            st.error("❌ Sorry, I couldn't process your request. Please check if the API is running.")
            st.caption(f"Response time: {response_time:.2f}s | {datetime.now().strftime('%H:%M:%S')}")

# Footer information
st.markdown("---")
