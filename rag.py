# rag.py
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.embeddings import OllamaEmbeddings

def load_and_index(pdf_path: str, persist_dir: str = "chroma_db"):
    # Load PDF
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    # Split text into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    # Create embeddings using Ollama
    embeddings = OllamaEmbeddings(model="gemma:2b")

    # Store in Chroma DB
    vectordb = Chroma.from_documents(chunks, embeddings, persist_directory=persist_dir)
    vectordb.persist()
    print(f"✅ Indexed {len(chunks)} chunks into {persist_dir}")

if __name__ == "__main__":
    load_and_index("sample.pdf")   # Replace with your own PDF