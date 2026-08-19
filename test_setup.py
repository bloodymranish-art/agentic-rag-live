"""
Quick sanity check: confirms Ollama + LangChain are working together.
"""
from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.1:8b")

response = llm.invoke("Say 'setup working' if you can read this.")
print(response.content)