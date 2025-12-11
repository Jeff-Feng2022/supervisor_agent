#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate a PNG image of the LangGraph structure
"""

import os
from dotenv import load_dotenv

# Import our agent modules
from research_agent import ResearchAgent
from math_agent import MathAgent
from translation_agent import TranslationAgent
from agent_supervisor import AgentSupervisor

# Import graph creation function
from main import create_multi_agent_graph

def generate_graph_image():
    """Generate and save a PNG image of the graph structure"""
    print("Generating graph structure image...")
    
    # Initialize agents
    supervisor = AgentSupervisor()
    research_agent = ResearchAgent()
    math_agent = MathAgent()
    translation_agent = TranslationAgent()

    # Create the multi-agent graph (this already returns a compiled graph)
    app = create_multi_agent_graph(supervisor, research_agent, math_agent, translation_agent)
    
    try:
        # Generate PNG data
        png_data = app.get_graph().draw_mermaid_png()
        
        # Save to file
        with open("langgraph_structure.png", "wb") as f:
            f.write(png_data)
        
        print("Graph structure image saved as 'langgraph_structure.png'")
        
        
    except Exception as e:
        print(f"Error generating graph image: {e}")
        print("Make sure you have the required dependencies installed.")
        print("You can still view the graph structure as text:")
        print(app.get_graph().draw_mermaid())

if __name__ == "__main__":
    # Load environment variables
    load_dotenv()
    
    generate_graph_image()