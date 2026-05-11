import re
from functools import lru_cache
import chromadb
from rank_bm25 import BM25Okapi
from langchain_huggingface import HuggingFaceEmbeddings
from app.core.config import settings

# -------------------------------------------------------------------
# Embeddings & ChromaDB (Dense Retrieval)
# -------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """Returns a cached instance of the HuggingFace embedding model."""
    return HuggingFaceEmbeddings(
        model_name=settings.DENSE_EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},  # Use 'cuda' if GPU is available
        encode_kwargs={'normalize_embeddings': False}
    )

@lru_cache(maxsize=1)
def get_chroma_collection():
    """Initializes and returns the ChromaDB collection."""
    chroma_client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
    return chroma_client.get_or_create_collection(
        name="enterprise_rag_docs",
        metadata={"hnsw:space": "cosine"}
    )

def search_dense(query: str, top_k: int = 5) -> list[dict]:
    """Performs vector similarity search on ChromaDB."""
    embed_model = get_embedding_model()
    query_embedding = embed_model.embed_query(query)
    
    collection = get_chroma_collection()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )
    
    if not results['documents'] or not results['documents'][0]:
        return []
        
    retrieved = []
    for i in range(len(results['documents'][0])):
        retrieved.append({
            "id": results['ids'][0][i],
            "chunk": results['documents'][0][i],
            "metadata": results['metadatas'][0][i],
            "distance": results['distances'][0][i] if results['distances'] else 0.0
        })
    return retrieved

def _get_all_dense_documents() -> dict:
    """Fetches all documents from ChromaDB. Used to rebuild BM25 on startup."""
    collection = get_chroma_collection()
    return collection.get(include=["documents", "metadatas"])

# -------------------------------------------------------------------
# BM25 (Sparse Retrieval)
# -------------------------------------------------------------------

class BM25Index:
    """
    In-memory BM25 index built on startup from ChromaDB documents.
    Note: For large enterprise deployments, replace this with Elasticsearch.
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(BM25Index, cls).__new__(cls)
            cls._instance.initialize_index()
        return cls._instance

    def initialize_index(self):
        """Builds the initial BM25 index from ChromaDB."""
        all_data = _get_all_dense_documents()
        self.documents = all_data.get('documents', []) or []
        self.ids = all_data.get('ids', []) or []
        self.metadatas = all_data.get('metadatas', []) or []
        
        if self.documents:
            tokenized_corpus = [self._tokenize(doc) for doc in self.documents]
            self.bm25 = BM25Okapi(tokenized_corpus)
        else:
            self.bm25 = None

    def _tokenize(self, text: str):
        """Simple tokenizer for BM25."""
        return re.findall(r'\w+', text.lower())

    def add_documents(self, chunks: list[str], metadatas: list[dict], ids: list[str]):
        """Incremental addition to the in-memory index."""
        self.documents.extend(chunks)
        self.metadatas.extend(metadatas)
        self.ids.extend(ids)
        
        # Rebuild the BM25 index entirely (fast enough in memory for moderate sizes)
        tokenized_corpus = [self._tokenize(doc) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """BM25 retrieval over cached documents."""
        if not self.bm25 or not self.documents:
            return []
            
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        
        scored_docs = list(zip(self.ids, self.documents, self.metadatas, scores))
        scored_docs.sort(key=lambda x: x[3], reverse=True)
        
        retrieved = []
        for doc_id, doc, meta, score in scored_docs[:top_k]:
            if score > 0:
                retrieved.append({
                    "id": doc_id,
                    "chunk": doc,
                    "metadata": meta,
                    "score": score
                })
        return retrieved

# Singleton instance
bm25_index = BM25Index()

def search_bm25(query: str, top_k: int = 5) -> list[dict]:
    """Performs sparse keyword search using BM25."""
    return bm25_index.retrieve(query, top_k)

# -------------------------------------------------------------------
# Ingestion & Hybrid Integration
# -------------------------------------------------------------------

def add_chunks_to_indexes(chunks: list[str], metadatas: list[dict], ids: list[str]):
    """Stores documents in both ChromaDB (Dense) and BM25 (Sparse)."""
    # 1. Add to ChromaDB
    embed_model = get_embedding_model()
    embeddings = embed_model.embed_documents(chunks)
    collection = get_chroma_collection()
    collection.add(documents=chunks, embeddings=embeddings, metadatas=metadatas, ids=ids)
    
    # 2. Add to BM25 Cache
    bm25_index.add_documents(chunks, metadatas, ids)

# -------------------------------------------------------------------
# Reciprocal Rank Fusion (RRF)
# -------------------------------------------------------------------

def fuse_results_rrf(dense_results: list[dict], bm25_results: list[dict], k: int = 60, top_n: int = 5) -> list[dict]:
    """
    Fuses rankings from dense and BM25 retrieval using RRF.
    Formula: score = 1 / (k + rank)
    """
    fused_scores = {}
    doc_details = {}
    
    for rank, doc in enumerate(dense_results):
        doc_id = doc['id']
        doc_details[doc_id] = doc
        fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        
    for rank, doc in enumerate(bm25_results):
        doc_id = doc['id']
        doc_details[doc_id] = doc
        fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        
    sorted_fused = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    
    final_results = []
    for doc_id, score in sorted_fused[:top_n]:
        doc = doc_details[doc_id]
        doc['rrf_score'] = score
        final_results.append(doc)
        
    return final_results
