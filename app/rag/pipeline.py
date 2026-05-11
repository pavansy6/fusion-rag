from app.rag.retriever import search_dense, search_bm25, fuse_results_rrf
from app.rag.llm import generate_grounded_answer

def run_query_pipeline(query: str, top_k: int = 5) -> dict:
    """
    Executes the query pipeline:
    1. Dense retrieval
    2. BM25 retrieval
    3. RRF fusion
    4. LLM Generation
    """
    # 1. Dense Retrieval
    dense_results = search_dense(query, top_k=10) # Fetch more for fusion
    
    # 2. BM25 Retrieval
    sparse_results = search_bm25(query, top_k=10) # Fetch more for fusion
    
    # 3. Reciprocal Rank Fusion
    fused_results = fuse_results_rrf(dense_results, sparse_results, k=60, top_n=top_k)
    
    if not fused_results:
        return {
            "answer": "I don't have any relevant information to answer your question.",
            "citations": [],
            "debug": {
                "dense": [],
                "bm25": [],
                "fused": []
            }
        }
        
    # Extract chunks and filenames for LLM context
    chunks = [doc['chunk'] for doc in fused_results]
    
    # Collect unique filenames used
    citations = list(set([doc['metadata'].get('source', 'Unknown') for doc in fused_results]))
    
    # 4. Generate Answer
    answer = generate_grounded_answer(query, chunks)
    
    return {
        "answer": answer,
        "citations": citations,
        "debug": {
            "dense": dense_results[:top_k],
            "bm25": sparse_results[:top_k],
            "fused": fused_results
        }
    }
