# Enterprise RAG Assistant

A clean, production-ready document-based AI assistant using hybrid retrieval and Reciprocal Rank Fusion (RRF).

## Overview
This project provides an elegant, easy-to-understand architecture for an advanced RAG (Retrieval-Augmented Generation) system. It supports uploading documents (PDF, TXT, DOCX), extracting and chunking text, generating embeddings, and storing them in a local Chroma vector database. 

It uses a **Hybrid Retrieval** approach:
1. **Dense Retrieval** using `sentence-transformers/all-MiniLM-L6-v2`.
2. **Sparse/Keyword Retrieval** using BM25.

These results are fused using **Reciprocal Rank Fusion (RRF)** to provide the LLM with highly relevant context for grounded answering.

## Architecture
- **Backend:** FastAPI, Langchain, ChromaDB, SentenceTransformers
- **Frontend:** Streamlit
- **LLM Support:** Ollama (local), OpenAI, Groq
- **Storage:** Local file system for uploads, ChromaDB persistence, and in-memory BM25 index for zero-dependency local setup.

## Setup Instructions

### 1. Clone & Environment Setup
```bash
git clone <your-repo-url>
cd fusion-rag

# Create a virtual environment
python -m venv venv

# Activate it (Windows)
venv\Scripts\activate
# Activate it (Mac/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Update the `.env` file according to your chosen LLM provider:
- `LLM_PROVIDER`: Choose `ollama`, `openai`, or `groq`.
- Set `OPENAI_API_KEY` or `GROQ_API_KEY` if applicable.

### 3. Local LLM Setup (Ollama)
If using `ollama` as the provider (default):
1. Install [Ollama](https://ollama.com/).
2. Pull the llama3 model:
   ```bash
   ollama pull llama3
   ```
3. Make sure the Ollama application is running in the background.

## Running the Application

### Start the Backend
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
The backend will be available at `http://localhost:8000`. You can view the API docs at `http://localhost:8000/docs`.

### Start the Frontend
In a new terminal window (with the virtual environment activated):
```bash
streamlit run frontend/app.py
```
The Streamlit app will automatically open in your browser at `http://localhost:8501`.

## Deployment

### Frontend (Streamlit Community Cloud)
1. Push your code to a public GitHub repository.
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/) and connect your GitHub account.
3. Deploy a new app, selecting `frontend/app.py` as the main file.
4. Add your `.env` variables into the "Advanced settings" -> "Secrets" section.

### Backend (Render / Railway)
1. In your Render/Railway dashboard, create a new Web Service.
2. Connect your GitHub repository.
3. Set the start command to: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Make sure to add your environment variables (`LLM_PROVIDER`, API keys) in the platform's settings.
5. Once deployed, update your Streamlit secrets `API_BASE_URL` to point to the new deployed backend URL.
