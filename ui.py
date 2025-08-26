import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
import os
import tempfile
import uuid

st.title("📄 RAG Bot with File Upload")

# File uploader
uploaded_file = st.file_uploader("Upload a PDF, TXT, or MD file", type=["pdf", "txt", "md"])

if uploaded_file is not None:
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    # Load documents
    if uploaded_file.type == "application/pdf":
        loader = PyPDFLoader(tmp_path)
    else:
        loader = TextLoader(tmp_path)

    docs = loader.load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunk_docs = text_splitter.split_documents(docs)

    st.write(f"📄 Number of chunks created: {len(chunk_docs)}")
    st.write(f"📝 First chunk sample: {chunk_docs[0].page_content[:300]}")

    # Initialize embeddings
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # Create unique DB folder (avoids PermissionError)
    DB_PATH = f"chroma_store_{uuid.uuid4().hex}"

    # Create Chroma DB
    vectorstore = Chroma.from_documents(
        documents=chunk_docs,
        embedding=embeddings,
        persist_directory=DB_PATH
    )
    vectorstore.persist()

    # RetrievalQA chain
    llm = Ollama(model="mistral")
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever()
    )

    # Chat input
    user_query = st.text_input("Ask something about your document:")
    if user_query:
        response = qa.run(user_query)
        st.write("🤖 Answer:", response)

