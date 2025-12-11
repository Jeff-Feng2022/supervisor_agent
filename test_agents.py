#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
from dotenv import load_dotenv
from mlflow_tracker import tracker
from research_agent import ResearchAgent
from math_agent import MathAgent
from translation_agent import TranslationAgent
from agent_supervisor import AgentSupervisor
from main import create_multi_agent_graph

def test_agents():
    print("=== Testing Multi-Agent System ===")
    tracker.set_global_params({
        "project_name": "agent_supervisor_system",
        "environment": "testing",
        "version": "1.0.0"
    })
    supervisor = AgentSupervisor()
    research_agent = ResearchAgent()
    math_agent = MathAgent()
    translation_agent = TranslationAgent()
    graph = create_multi_agent_graph(supervisor, research_agent, math_agent, translation_agent)
    def run_test(query, test_name):
        print(f"\n--- {test_name} ---")
        print(f"Input: {query}")
        initial_state = {
            "messages": [{"role": "user", "content": query}],
            "next_agent": None,
            "iteration_count": 0,
            "auto_translate": False,
            "last_agent": None
        }
        result = graph.invoke(initial_state)
        if result["messages"]:
            final_message = result["messages"][-1]
            content = final_message.get("content", str(final_message))
            print(f"Output: {content}")
        else:
            print("Output: No response")
        print(f"Iterations: {result.get('iteration_count', 0)}")
        print(f"Last agent: {result.get('last_agent', 'None')}")
    try:
        run_test("What is artificial intelligence?", "Research Agent Test")
        run_test("Calculate 125 * 87", "Math Agent Test")
        run_test("Translate 'Hello, how are you?' to Spanish", "Translation Agent Test")
        
        print("\n=== All Tests Completed ===")
        
    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        tracker.end_all_runs()

if __name__ == "__main__":
    load_dotenv()
    test_agents()