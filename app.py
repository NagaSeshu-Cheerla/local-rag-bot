# app.py
from langchain_community.vectorstores import Chroma
from langchain.embeddings import OllamaEmbeddings
from langchain.chains import RetrievalQA
from langchain.llms import Ollama

from langchain_community.document_loaders import PyPDFLoader

def ask(query: str, persist_dir: str = "chroma_db"):
    # Load stored embeddings
    embeddings = OllamaEmbeddings(model="gemma:2b")
    vectordb = Chroma(persist_directory=persist_dir, embedding_function=embeddings)

    # Set up retriever + LLM
    retriever = vectordb.as_retriever()
    llm = Ollama(model="gemma:2b")

    qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
    answer = qa.run(query)
    return answer

if __name__ == "__main__":
    while True:
        q = input("Ask a question (or type 'exit'): ")
        if q.lower() == "exit":
            break
        print("🤖:", ask(q))
