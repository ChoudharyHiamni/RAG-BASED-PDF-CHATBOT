# 📚 RAG-Based PDF Chatbot using LangChain

A **Retrieval-Augmented Generation (RAG)** based chatbot that answers user questions **only from a given PDF**.  
The system retrieves relevant context from the PDF and generates accurate answers along with **source page references**.

---

## 🚀 Project Overview

This project demonstrates how to build a **PDF Question Answering system** using:
- **LangChain**
- **Vector Databases**
- **Embeddings**
- **Large Language Models (LLMs)**

The chatbot ensures:
- Answers are grounded in the PDF content
- No hallucinated responses
- Source transparency (page numbers)

---

## 🧠 How It Works (Pipeline)

1. **PDF Loading**
   - PDF is loaded using `PyPDFLoader`
   - Each page is extracted with metadata (page number, source)

2. **Text Chunking**
   - Pages are split into overlapping chunks
   - Helps improve retrieval accuracy

3. **Embeddings**
   - Each chunk is converted into vector embeddings
   - Stored in a vector database (FAISS / Chroma)

4. **Retrieval**
   - User question is converted to embedding
   - Most relevant chunks are retrieved from vector DB

5. **Answer Generation**
   - LLM generates an answer using retrieved context only
   - Sources (page numbers) are returned with the answer

---

## 🛠️ Tech Stack

- **Python**
- **LangChain**
- **Hugging Face Transformers**
- **FAISS / Chroma Vector Store**
- **PyPDF**
- **LLMs (Open-source / API-based)**

---

## 📂 Project Structure

```text
RAG-BASED-PDF-CHATBOT/
│
├── data/
│   └── Book.pdf
│
├── ragpipeline.py
├── requirements.txt
├── README.md
├── .gitignore
└── venv/ (ignored)


▶️ How to Run the Project

Follow the steps below to run the PDF chatbot locally.
1.CLONE THE REPOSITORY
git clone https://github.com/ChoudharyHiamni/RAG-BASED-PDF-CHATBOT.git
cd RAG-BASED-PDF-CHATBOT

2.CREATE A VIRTUAL ENVIRONMENT
python -m venv venv

 ACTIVATE THE VIRTUAL ENVIRONMENT
venv\Scripts\activate

3.RUN THE APPLICATION
python ragpipeline.py

NOW,YOU CAN ASK QUESTION


🎯 Key Features

Answers only from PDF content

Source page references for transparency

Prevents hallucination

Modular RAG architecture

Suitable for interviews and learning project
