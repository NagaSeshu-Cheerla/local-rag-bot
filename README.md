# Local RAG Bot 🤖

This project is a Retrieval-Augmented Generation (RAG) chatbot that runs locally using **Ollama**, **LangChain**, and **ChromaDB**.  
It allows uploading documents (PDF, TXT, MD) and asking questions with context-based answers.

---

## 🚀 Features
- Local LLM with Ollama (no cloud dependency)
- Document ingestion + chunking
- Vector database using Chroma
- Gradio UI for interaction
- Cited context in answers

---

## 🛠️ Setup
```bash
git clone https://github.com/<your-username>/local-rag-bot.git
cd local-rag-bot
pip install -r requirements.txt
python ui.py
