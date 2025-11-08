import os
from dotenv import load_dotenv
from typing import TypedDict
from langchain_groq import ChatGroq
import langgraph.graph 
from langgraph.graph import StateGraph

# Load environment variables from .env file
load_dotenv()

# Access the API key
api_key = os.getenv("groq_api_key")

# You can now use api_key in your application
# print(f"Your API Key: {api_key}")

llm= ChatGroq(model="llama-3.1-8b-instant")

class AgentState(TypedDict):
    user_input: str
    storage: str
    final_output: str

def analyzernode(state:dict) -> dict:
    prompt= f"You are a data analysis agent specialized in gathering and analyzing Kerala Lottery winning data. Your main goal is to fetch the latest official Kerala lottery results from reliable sources and analyze patterns, trends, and statistical insights in the winning numbers. {state['user_input']}"
    response=llm.invoke(prompt)
    steps=response.content
    return{"storage": steps}

def patterncreatornode (state: dict) -> dict:
    pat= state.get("storage",[])
    prompt2= f"You are a Pattern Analysis Agent specialized in predicting potential Kerala Lottery winning number patterns.\
          Your input will be the analyzed dataset provided by the Lottery Data Agent, which includes past winning numbers, draw dates, frequency distributions, and statistical summaries. Using this data, identify recurring patterns such as frequently appearing numbers, digit combinations, or sequences; calculate hot numbers (most frequent), cold numbers (least frequent), and neutral numbers (average frequency); detect positional trends, e.g., whether certain digits appear more often in specific positions; analyze time-based patterns, e.g., numbers that appear more often in certain months or weekdays; and generate a “winning chance pattern,” which is a list or formula representing numbers or combinations with the highest probability of appearing in upcoming draws. Explain the reasoning briefly, for example, “Numbers 3, 7, and 9 show a 25% higher recurrence rate in the last 30 draws.” Use only statistical trends — do not claim guaranteed predictions. The output should be structured as a summary of observed patterns, frequency and trend analysis, suggested “Winning Chance Pattern Numbers,” and confidence or probability level (based on recurrence strength). Be objective, data-driven, and concise in your explanation. {pat}"
    resp=llm.invoke(prompt2)
    step=resp.content
    return{"final_output": step}

graph = StateGraph(AgentState)
graph.add_node("analyzer", analyzernode)
graph.add_node("patterner", patterncreatornode)
graph.set_entry_point("analyzer")
graph.add_edge("analyzer","patterner")
graph.set_finish_point("patterner")

graphcomp= graph.compile()

# Function to process input and return the final output
def process_input(state):
    final = graphcomp.invoke(state)
    return final