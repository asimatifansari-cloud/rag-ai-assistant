import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(page_title="RAG AI Assistant", page_icon="🤖")
st.title("🤖 Interactive RAG & AI Assistant")

# Sidebar for PDF upload
with st.sidebar:
    st.header("Document Upload")
    pdf_file = st.file_uploader("Upload your PDF file", type=["pdf"])

# Process PDF and initialize retriever
if pdf_file is not None:
    if "retriever" not in st.session_state:
        with st.spinner("Processing PDF and building knowledge base..."):
            pdf_reader = PdfReader(pdf_file)
            raw_text = ""
            for page in pdf_reader.pages:
                text = page.extract_text()
                if text:
                    raw_text += text

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            chunks = text_splitter.split_text(raw_text)

            st.session_state.retriever = BM25Retriever.from_texts(chunks)
            st.session_state.retriever.k = 3
        st.success("Document indexed! You can now ask questions.")

    # Chat interface
    user_query = st.text_input("Ask a question about your document:")

    if user_query:
        with st.spinner("Generating answer..."):
            docs = st.session_state.retriever.invoke(user_query)
            context = "\n\n".join([doc.page_content for doc in docs])

            llm = ChatGroq(
                model="openai/gpt-oss-20b",
                temperature=0.2
            )

            prompt = ChatPromptTemplate.from_template("""
            Answer the following question based only on the provided context. 
            If the answer is not in the context, say "I cannot find this information in the uploaded document."

            <context>
            {context}
            </context>

            Question: {input}
            """)

            chain = prompt | llm | StrOutputParser()
            answer = chain.invoke({"context": context, "input": user_query})

            st.write("### Answer:")
            st.write(answer)
else:
    st.info("Please upload a PDF file from the sidebar to start.")