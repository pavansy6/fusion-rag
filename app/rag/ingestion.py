import os
import uuid
import docx
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.rag.retriever import add_chunks_to_indexes

def parse_file(file_path: str, filename: str) -> str:
    """Parses text from TXT, PDF, and DOCX files."""
    ext = os.path.splitext(filename)[1].lower()
    text = ""
    
    try:
        if ext == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        elif ext == ".pdf":
            reader = PdfReader(file_path)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        elif ext == ".docx":
            doc = docx.Document(file_path)
            for para in doc.paragraphs:
                text += para.text + "\n"
        else:
            raise ValueError(f"Unsupported file type: {ext}")
            
    except Exception as e:
        raise RuntimeError(f"Failed to parse {filename}: {str(e)}")
        
    return text

def get_text_splitter():
    """Returns a RecursiveCharacterTextSplitter configured from settings."""
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )

def ingest_document(file_path: str, filename: str) -> int:
    """
    Parses the document, chunks the text, and stores the chunks in both the vector store and BM25 index.
    """
    # 1. Parse text
    full_text = parse_file(file_path, filename)
    if not full_text.strip():
        raise ValueError("Document is empty or could not be parsed.")
        
    # 2. Chunk text
    splitter = get_text_splitter()
    chunks = splitter.split_text(full_text)
    
    if not chunks:
        raise ValueError("No chunks were generated from the document.")
        
    # 3. Prepare metadata and IDs
    metadatas = [{"source": filename} for _ in chunks]
    ids = [str(uuid.uuid4()) for _ in chunks]
    
    # 4. Store in Indexes (Chroma & BM25)
    add_chunks_to_indexes(chunks=chunks, metadatas=metadatas, ids=ids)
    
    return len(chunks)
