import streamlit as st
import os
from typing import List
from pydantic import BaseModel
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from dotenv import load_dotenv
load_dotenv()



st.set_page_config(page_title="Agentic RAG", layout="wide")
st.title("🧠 Agentic RAG – Self-Reflective Knowledge Assistant")

docs=PyPDFLoader("apjspeech.pdf").load()
splitter=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=100)
chunks=splitter.split_documents(docs)
embeddings = OllamaEmbeddings(model="nomic-embed-text",base_url="http://host.docker.internal:11434")
vectorstores=FAISS.from_documents(chunks,embeddings)
retriever=vectorstores.as_retriever(search_kwargs={"k":1} )

llm=ChatGroq(model="llama-3.3-70b-versatile",groq_api_key=os.getenv("GROQ_API_KEY"))

class AgenticRAGState(BaseModel):
    question:str
    sub_ques:list[str]=[]
    retrieved_docs:List[Document]=[]
    answer:str=""
    reflection:str=""
    revision:bool=False
    attempts:int=0

def query(state:AgenticRAGState):
    prompt=f"""
        Decompose the provided question into smaller search queries:
        Question:{state.question}
        Return only bullet points
    """
    result=llm.invoke(prompt).content
    subqs=[line.replace("-","").strip() for line in result.split("\n") if line.strip()]

    return state.model_copy(update={"sub_ques":subqs})

def retrieve(state:AgenticRAGState):
    seen = set()
    docs = []

    for sub in state.sub_ques:
        results = retriever.invoke(sub)
        for d in results:
            if d.page_content not in seen:
                docs.append(d)
                seen.add(d.page_content)
    attempts = state.attempts
    if state.revision:          # 🔑 only increment on retry
        attempts += 1
    return state.model_copy(update={"retrieved_docs":docs,"attempts":attempts})

def generate(state:AgenticRAGState):
    plain_context="\n\n".join(d.page_content for d in state.retrieved_docs)
    prompt=f"""By using the provided context generate the answer
    Question:{state.question}
    context:
     {plain_context} """
    response=llm.invoke(prompt).content
    return state.model_copy(update={"answer":response})

def reflect(state:AgenticRAGState):
    prompt=f"""
    Check that whether the provided answer fully addresses the question
    State YES if it is complete and correct or NO with an explanation.

    Question:{state.question}
    Answer:{state.answer}

    Respond like:
    Reflection:YES or NO
    Explanation:
    """

    result=llm.invoke(prompt).content
    is_ok = result.lower().startswith("reflection: yes")

    return state.model_copy(update={"reflection":result,"revision":not is_ok})

from langgraph.graph import StateGraph,END

builder=StateGraph(AgenticRAGState)
builder.add_node("Query_planner",query)
builder.add_node("Retriever",retrieve)
builder.add_node("Answer",generate)
builder.add_node("Reflect",reflect)

builder.set_entry_point("Query_planner")

builder.add_edge("Query_planner","Retriever")
builder.add_edge("Retriever","Answer")
builder.add_edge("Answer","Reflect")

builder.add_conditional_edges("Reflect",
                              lambda s:"Retriever" if s.revision and s.attempts <3 else END)

graph=builder.compile()
graph

question = st.text_input("Ask a question about APJ Abdul Kalam's speech")

if question:
    with st.spinner("Thinking..."):
        state =AgenticRAGState(question=question)
        result = graph.invoke(state)

    st.subheader("✅ Final Answer")
    st.write(result["answer"])

    with st.expander("🧩 Sub-Questions"):
        for sq in result["sub_ques"]:
            st.write("-", sq)

    with st.expander("🔍 Self Reflection"):
        st.write(result["reflection"])

    st.info(f"🔁 Total Retrieval Attempts: {result['attempts']}")