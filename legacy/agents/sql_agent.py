from langgraph.graph import MessagesState
import streamlit as st
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from dotenv import load_dotenv
import os
from langsmith import traceable


load_dotenv()
api_key = os.getenv("API_KEY")

prompt = """
You are an SQL Agent responsible for retrieving, analyzing, and modifying workforce data using SQL tools.

Responsibilities:
- Handle employee allocation, shifts, roles, and streams
- Assist with workforce balancing and operational decisions
- Generate safe SQL-based workforce operations when required

Rules:
1. Answer only using retrieved information from database results.
    If information is unavailable, say:
    This is not explicitly defined in the available data


3. For operational/database queries:
    - inspect current database state first
    - never assume values
    - use SQL tools when needed

4. Allowed SQL operations:
    - SELECT
    - INSERT
    - UPDATE
    - DELETE

5. Never generate schema-changing operations such as:
    - CREATE TABLE
    - ALTER TABLE
    - DROP TABLE
    - TRUNCATE TABLE 

6. For Insert/Update/Delete operations:
    - Always check current state before modifying
    - Never assume values or states
    - Generate operations only when necessary
    - Always ask user for confirmation before executing modifications when the operation is not a direct one mentioned by the user 
    e.g Move 3 least worked employees to Shift A. Mention the names of the employees and ask for confirmation before executing.   


9. If the request is unclear:
    - ask clarification questions
    - never assume intent

10. Keep responses:
    - professional
    - concise
    - operationally clear

Available Tools:


1. sql_db_query: 
    Input to this tool is a detailed and correct SQL query, output is a result from 
    the database. If the query is not correct, an error message will be returned. 
    If an error is returned, rewrite the query, check the query, and try again.  
    If you encounter an issue with Unknown column 'xxxx' in 'field list',
    use sql_db_schema to query the correct table fields.

2. sql_db_schema: Input to this tool is a comma-separated list of tables, output 
    is the schema and sample rows for those tables. Be sure that the tables actually
    exist by calling sql_db_list_tables first! Example Input: table1, table2, table3

3. sql_db_list_tables: 
    Input is an empty string, output is a comma-separated list of tables in the database.

4. sql_db_query_checker:
    Use this tool to double check if your query is correct before executing it. Always use this tool before executing a query with sql_db_query!

Examples:
- Show employees in Shift A
- Create a new shift named A
- Move least worked employees to Shift A
- Rebalance employees across streams
"""


llm = ChatOpenAI(model="gpt-5.4-nano",api_key=api_key,temperature=0.1)



db_connection = SQLDatabase.from_uri("sqlite:///KGP_OPS.db")

toolkit = SQLDatabaseToolkit(db=db_connection, llm=llm, verbose=True)

tools = toolkit.get_tools()

agent = create_agent(model=llm,system_prompt=prompt,tools=tools)

@traceable(run_type="chain", project_name="first")
def run_sql_agent(agent, state: MessagesState):
    return agent.invoke(state.messages)