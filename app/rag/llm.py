from functools import lru_cache
from langchain_community.llms import Ollama
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from app.core.config import settings

@lru_cache(maxsize=1)
def get_llm():
    """
    Returns a cached instance of the appropriate LLM based on settings.
    """
    provider = settings.LLM_PROVIDER.lower()
    
    if provider == "openai":
        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not set.")
        return ChatOpenAI(api_key=settings.OPENAI_API_KEY, model="gpt-3.5-turbo", temperature=0)
    
    elif provider == "groq":
        if not settings.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is not set.")
        return ChatGroq(groq_api_key=settings.GROQ_API_KEY, model_name="llama3-8b-8192", temperature=0)
    
    else:
        # Default to local Ollama model
        return Ollama(model=settings.OLLAMA_MODEL, temperature=0)

def generate_grounded_answer(query: str, retrieved_chunks: list[str]) -> str:
    """
    Generates an answer using the retrieved context chunks.
    """
    llm = get_llm()
    context = "\n\n---\n\n".join(retrieved_chunks)
    
    prompt = f"""You are a helpful Enterprise RAG Assistant.
Answer the user's question based ONLY on the provided context below.
If the answer is not found in the context, clearly state that you do not know.
Do not hallucinate or use outside knowledge.

Context:
{context}

Question:
{query}

Answer:"""
    
    try:
        response = llm.invoke(prompt)
        # Standardize return for ChatModels (content) and standard LLMs (str)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        return f"Error communicating with LLM: {str(e)}"
