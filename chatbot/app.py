import streamlit as st
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

from langchain_community.llms import Ollama

load_dotenv() # Loads the .env file if you need any future env vars

# Streamlit App Title
st.title("Local LangChain Chatbot with Ollama (gemma3:1b, llama2, etc.)")

# User can select which model they want
model_name = st.selectbox(
    "Select the model you want to use (download in advance via 'ollama run <model_name>')", 
    options=["gemma3:1b", "llama2", "codellama", "mistral", "phi3", "dolphin-mixtral"]
)
user_query = st.text_input("Enter your question:")

if user_query:
    # 1. Prepare Prompt Template
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Please answer the user's question."),
        ("user", "{question}")
    ])
    
    # 2. Create Ollama LLM instance with chosen model
    llm = Ollama(model=model_name)
    
    # 3. String Output Parser (to get clean output)
    output_parser = StrOutputParser()
    
    # 4. Create a LangChain chain (Prompt → LLM → Output)
    chain = prompt | llm | output_parser
    
    # 5. Run the chain with user query
    answer = chain.invoke({"question": user_query})
    
    # 6. Show the answer
    st.markdown("**Answer:**")
    st.write(answer)
