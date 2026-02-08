🧠 Agentic RAG with Self-Reflection (LangGraph)

A self-reflective Retrieval-Augmented Generation (RAG) system built using LangGraph, where the agent autonomously plans, retrieves, answers, reflects, and retries to improve answer quality.

This project demonstrates an agentic RAG architecture suitable for complex, enterprise-level knowledge retrieval tasks.

🚀 Key Features

 Query decomposition into focused sub-questions
 Iterative retrieval loop with bounded retries
 Self-reflection to validate answer completeness and correctness
 Autonomous retry logic when answers are insufficient
 Interactive Streamlit UI for real-time experimentation

Architecture

User Question
→ Query Planner
→ Retriever
→ Answer Generator
→ Self-Reflection
→ Retry (if needed)
→ Final Answer

🛠️ Tech Stack
Python
LangGraph
LangChain
FAISS
Ollama Embeddings
Groq LLM (Llama 3.3)
Streamlit

🎯 Why Agentic RAG?

Traditional RAG systems:
    Retrieve once
    Answer once
    This Agentic RAG system:
    Evaluates its own answers
    Detects incompleteness
    Retries retrieval and generation autonomously

This makes it well-suited for:
    Enterprise knowledge bases
    Complex analytical queries
    High-accuracy information systems


▶️ Run Locally
pip install -r requirements.txt
export GROQ_API_KEY="your_groq_api_key"
python -m streamlit run app.py