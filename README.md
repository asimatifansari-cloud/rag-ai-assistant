# 🤖 Interactive RAG & AI Assistant

A Retrieval-Augmented Generation (RAG) web application built with **Python, Streamlit, LangChain, and Groq API**. Users can upload any PDF document and ask context-aware questions with minimal hallucination.

## 🚀 Features
- **PDF Text Extraction:** Parses multi-page PDF documents using `PyPDF`.
- **Smart Chunking:** Splits documents into overlapping chunks (`RecursiveCharacterTextSplitter`) to preserve context.
- **Fast Retrieval:** Uses `BM25Retriever` to fetch the most relevant document sections.
- **Low-Latency LLM Responses:** Powered by Groq API (`openai/gpt-oss-20b`) for near-instant answers.

## 🛠️ Tech Stack
- **Frontend:** Streamlit
- **Orchestration:** LangChain (`langchain-core`, `langchain-community`)
- **LLM Engine:** Groq API
- **Retrieval:** BM25 (`rank-bm25`)

## ⚙️ How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com
   cd rag-ai-assistant
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Create a `.env` file in the root directory and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
5. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```