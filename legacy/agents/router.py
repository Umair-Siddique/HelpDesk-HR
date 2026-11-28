
import os
from langgraph.graph import MessagesState
import streamlit as st

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Literal

ROUTER_PROMPT = """
You are an intent routing agent for an HR Management System.
Classify the user's request into exactly one category:

policy: Give information about HR policies, company rules, or workforce management guidelines using the policy documents
sql: Generate and run SQL queries to retrieve or manipulate data in the HR database. 
unsupported: The request is not related to HR policies or SQL queries, and cannot be handled by this system.

Return ONLY one of: policy, sql, unsupported
"""

load_dotenv()
api_key = os.getenv("API_KEY")
langsmith_api_key = os.getenv("LANGSMITH_API_KEY")


class RouteDecision(BaseModel):
    route: Literal[
        "policy",
        "sql",
        "unsupported"
    ]

class Router:
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-5.4-nano", api_key=api_key, temperature=0.1)
        self.router_llm = self.llm.with_structured_output(RouteDecision)

    def route(self, state: MessagesState) -> str:
        """
        Routes the user input to the appropriate category.

        Args:
            state (MessagesState): The current state containing the user's input.

        Returns:
            str: The determined route category.
        """


        response = self.router_llm.invoke(state["messages"])
        return response.route

