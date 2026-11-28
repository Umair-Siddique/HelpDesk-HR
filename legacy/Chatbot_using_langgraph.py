 # Use LLM chain for compare
# Evaluate the result for comparision 
# Evalaute the result for summarization
# Evaluate the result for factual question answering
# similarity search for factual question answering change K to adapt according to situation

import pprint
import streamlit as st
from langchain_openai import ChatOpenAI
from langgraph.graph import START, END, MessagesState , StateGraph
from agents import context_retrieval_agent, router, sql_agent, Router, RouteDecision
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.utils.uuid import uuid7





def chatbot():

   # cache = InMemoryCache()

   # set_llm_cache(cache)

   config = {"configurable": {"thread_id": str(uuid7())}}

   router = Router()
   
   builder = StateGraph(MessagesState)
   builder.add_node("router", router.route)
   builder.add_node("sql_agent", sql_agent.run_sql_agent)
   builder.add_node("context_retrieval_agent", context_retrieval_agent.run_context_retrieval_agent)
   builder.add_edge(START, "router")
   builder.add_conditional_edges("router", RouteDecision,{lambda x: x.route == "sql": "sql_agent", lambda x: x.route == "policy": "context_retrieval_agent"})
   builder.add_edge("sql_agent", END)
   builder.add_edge("context_retrieval_agent", END)
   graph = builder.compile(checkpointer=MemorySaver())
   

   st.set_page_config(page_title="GenAI Chatbot with Vector Embeddings and langgraph", layout="wide")




   st.title("💬 GenAI Chatbot")





   # ---- User Input ----
   prompt = st.chat_input("Ask something...")


   if prompt:
      # Store user message

      graph.invoke(     {
        "messages": [
            {"role": "user", "content": prompt}
        ]
        }, config=config )
      

      messages = graph.get_state(config=config).values["messages"]

      for message in messages:
        with st.chat_message(message["role"]):
         st.markdown(message["content"])
      # ---- LLM Response ----
      
      


 




               
if __name__ == "__main__":
   chatbot()










