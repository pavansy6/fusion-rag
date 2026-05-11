import os
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from app.rag.ingestion import ingest_document
from app.rag.pipeline import run_query_pipeline
from app.core.config import settings

router = APIRouter()

class QueryRequest(BaseModel):
    query: str

@router.get("/health")
def health_check():
    """Health check endpoint"""
    return {"status": "ok", "provider": settings.LLM_PROVIDER}

@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Endpoint to upload and process a document.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")
        
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".txt", ".pdf", ".docx"]:
        raise HTTPException(status_code=400, detail="Unsupported file type. Use TXT, PDF, or DOCX.")
        
    file_path = os.path.join(settings.UPLOAD_DIR, file.filename)
    
    try:
        # Save file to disk
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)
            
        # Process and store
        num_chunks = ingest_document(file_path, file.filename)
        
        return {
            "message": "File processed successfully",
            "filename": file.filename,
            "chunks_stored": num_chunks
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/query")
def process_query(request: QueryRequest):
    """
    Endpoint to query the assistant.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
        
    try:
        result = run_query_pipeline(request.query)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
