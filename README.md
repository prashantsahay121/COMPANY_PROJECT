# 🤖 RAG AI Assistant
Hybrid Search • LangGraph • Grounded RAG System

---

## 📌 Project Overview

RAG AI Assistant is a Retrieval-Augmented Generation (RAG) based chatbot system built using LangChain and LangGraph.  
The system retrieves relevant information from multiple PDF documents and generates grounded responses using a local Large Language Model (LLM) via Ollama.

This project demonstrates a complete RAG pipeline including document ingestion, vector storage, retrieval, orchestration, hallucination control, and a web-based UI.

---

## 🚀 Key Features

- Multi-document PDF knowledge base
- Semantic similarity search using embeddings
- Vector database (ChromaDB)
- LangGraph-based workflow orchestration
- Intent routing
- Confidence-based fallback handling
- Hallucination prevention via grounded prompting
- Local LLM integration using Ollama (Mistral)
- Streamlit-based modern UI
- Fully offline capability (no OpenAI dependency required)

---

## 🏗️ System Architecture

User Query  
↓  
Intent Detection  
↓  
Vector Retrieval (ChromaDB)  
↓  
Context Validation  
↓  
LLM Response Generation (Ollama)  
↓  
Response Formatting  
↓  
Streamlit UI Display  

---

## 📂 Project Structure

FINAL_PROJECT/

- knowledge_base/        → PDF documents  
- vector_store/          → ChromaDB vector storage  
- ingest.py              → Document ingestion script  
- graph.py               → LangGraph workflow definition  
- test_graph.py          → CLI testing script  
- app.py                 → Streamlit web interface  
- avatar_idle.png        → Avatar image (optional)  
- background.jpg         → Background image (optional)  
- README.md  

---

## ⚙️ Installation Guide

### 1. Create Virtual Environment

python -m venv rag_env  
rag_env\Scripts\activate  

---

### 2. Install Required Packages

pip install streamlit  
pip install langchain  
pip install langgraph  
pip install chromadb  
pip install sentence-transformers  
pip install ollama  
pip install pypdf  

---

### 3. Install and Setup Ollama

Download from:  
https://ollama.com

Pull model:

ollama pull mistral  

Start Ollama server:

ollama serve  

---

## 📄 Document Ingestion

1. Place all PDF files inside:

knowledge_base/

2. Run ingestion:

python ingest.py  

This will:
- Load PDF documents
- Split text into chunks
- Generate embeddings
- Store vectors in ChromaDB

---

## 🧪 Backend Testing

To test retrieval and generation from terminal:

python test_graph.py  

---

## 💻 Run Web Application

streamlit run app.py  

Open in browser:

http://localhost:8501  

---

## 🛡️ Hallucination Control Strategy

- Confidence threshold-based routing
- Strict grounded prompt template
- Fallback response for low similarity
- No answer generation without retrieved context

---

## 📊 Technology Stack

LLM: Ollama (Mistral)  
Embeddings: sentence-transformers  
Vector Database: ChromaDB  
Orchestration: LangGraph  
Framework: LangChain  
Frontend: Streamlit  

---

## 🎯 Use Cases

- Academic PDF question answering
- Research assistant
- Offline AI chatbot
- RAG system demonstration
- Coursework / academic project

---

## 🔮 Possible Future Enhancements

- Source citation display
- Confidence score display
- Typing animation
- Speech synthesis integration
- Dark mode UI
- Multi-user session management

---

## 👨‍💻 Author

RAG AI Assistant developed using LangGraph-based architecture and local LLM deployment via Ollama.

