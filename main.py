"""FastAPI Application - Chatbot REST API"""

import logging
from typing import List, Optional
from datetime import datetime

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import uuid
import tempfile
from contextlib import contextmanager

from config import settings
from pipeline import ChatbotPipeline

logging.basicConfig(level=settings.LOG_LEVEL)
logger = logging.getLogger(__name__)


@contextmanager
def _safe_temp_upload_path(filename: str):
    """
    Write an uploaded file's content to a safe, unique temp path and clean it
    up afterward
    """
    safe_name = os.path.basename(filename) or "upload"
    path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4().hex}_{safe_name}")
    try:
        yield path
    finally:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            logger.warning(f"Could not remove temp upload file: {path}")

# Initialize FastAPI app
app = FastAPI(
    title="Internal Chatbot API",
    description="API for corporate internal chatbot",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize pipeline
try:
    pipeline = ChatbotPipeline(
        redis_host=getattr(settings, 'REDIS_HOST', 'localhost'),
        redis_port=getattr(settings, 'REDIS_PORT', 6379),
        llm_model=getattr(settings, 'LLM_MODEL', None),
        num_gpu=getattr(settings, 'LLM_GPU_LAYERS', None),
        clear_on_startup=False,
    )
    logger.info("Pipeline initialized successfully")
except Exception as e:
    logger.error(f"Error initializing pipeline: {e}")
    pipeline = None


# ==================== PYDANTIC MODELS ====================

class Message(BaseModel):
    """Chat message"""
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: Optional[datetime] = None


class QueryRequest(BaseModel):
    """Query request"""
    question: str
    conversation_history: Optional[List[Message]] = None
    user_id: Optional[str] = None


class QueryResponse(BaseModel):
    """Query response"""
    answer: str
    sources: List[str]
    confidence: float
    quality_metrics: dict
    overall_quality_score: float
    execution_details: dict


class IngestRequest(BaseModel):
    """Data ingestion request"""
    file_path: str
    file_type: str  # 'pdf', 'docx', 'html'


class StatusResponse(BaseModel):
    """Status response"""
    status: str
    components: dict
    vector_db: dict


# ==================== HEALTH CHECK ====================

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if pipeline:
        return {"status": "healthy", "timestamp": datetime.now()}
    else:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")


# ==================== QUERY ENDPOINTS ====================

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Process user query through complete pipeline
    
    Request:
        - question: User's question
        - conversation_history: Previous messages (optional)
        - user_id: User identifier (optional)
    
    Response:
        - answer: Generated response
        - sources: List of cited sources
        - confidence: Confidence score
        - quality_metrics: Quality indicators
        - execution_details: Pipeline execution info
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    try:
        history = None
        if request.conversation_history:
            history = [
                {
                    'role': msg.role,
                    'content': msg.content
                }
                for msg in request.conversation_history
            ]
        
        result = pipeline.query(
            user_question=request.question,
            conversation_history=history,
            user_id=request.user_id
        )
        
        return QueryResponse(**result)
    
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )


# ==================== DATA INGESTION ENDPOINTS ====================

@app.post("/ingest/pdf")
async def ingest_pdf(file: UploadFile = File(...)):
    """
    Ingest PDF file
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    try:
        # Save uploaded file
        content = await file.read()
        
        with _safe_temp_upload_path(file.filename) as file_path:
            with open(file_path, 'wb') as f:
                f.write(content)
            
            # Process
            chunks_added = pipeline.ingest_pdf(file_path)
        
        return {
            "status": "success",
            "file_name": file.filename,
            "chunks_added": chunks_added,
            "message": f"Successfully ingested {chunks_added} chunks"
        }
    
    except Exception as e:
        logger.error(f"Error ingesting PDF: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error ingesting PDF: {str(e)}"
        )


@app.post("/ingest/docx")
async def ingest_docx(file: UploadFile = File(...)):
    """
    Ingest Word document
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    try:
        content = await file.read()
        
        with _safe_temp_upload_path(file.filename) as file_path:
            with open(file_path, 'wb') as f:
                f.write(content)
            
            chunks_added = pipeline.ingest_word(file_path)
        
        return {
            "status": "success",
            "file_name": file.filename,
            "chunks_added": chunks_added,
            "message": f"Successfully ingested {chunks_added} chunks"
        }
    
    except Exception as e:
        logger.error(f"Error ingesting Word document: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error ingesting document: {str(e)}"
        )


@app.post("/ingest/html")
async def ingest_html(url: str):
    """
    Ingest HTML from URL
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    try:
        chunks_added = pipeline.ingest_html(url, from_url=True)
        
        return {
            "status": "success",
            "url": url,
            "chunks_added": chunks_added,
            "message": f"Successfully ingested {chunks_added} chunks"
        }
    
    except Exception as e:
        logger.error(f"Error ingesting URL: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error ingesting URL: {str(e)}"
        )


# ==================== STATUS ENDPOINTS ====================

@app.get("/status", response_model=StatusResponse)
async def get_status():
    """
    Get pipeline status and statistics
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    try:
        status = pipeline.get_status()
        return StatusResponse(**status)
    
    except Exception as e:
        logger.error(f"Error getting status: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error getting status: {str(e)}"
        )


@app.post("/admin/clear-db")
async def clear_database():
    """
    Clear vector database (admin endpoint)
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    try:
        success = pipeline.clear_vector_db()
        
        if success:
            return {"status": "success", "message": "Database cleared"}
        else:
            raise HTTPException(status_code=500, detail="Failed to clear database")
    
    except Exception as e:
        logger.error(f"Error clearing database: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error clearing database: {str(e)}"
        )


# ==================== ROOT ENDPOINT ====================

@app.get("/")
async def root():
    """
    Root endpoint with API information
    """
    return {
        "name": "Internal Chatbot API",
        "version": "1.0.0",
        "description": "Corporate internal knowledge base chatbot",
        "endpoints": {
            "query": "/query",
            "ingest_pdf": "/ingest/pdf",
            "ingest_docx": "/ingest/docx",
            "ingest_html": "/ingest/html",
            "status": "/status",
            "health": "/health"
        },
        "docs": "/docs",
        "openapi": "/openapi.json"
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        app,
        host=settings.API_HOST,
        port=settings.API_PORT,
        log_level=settings.LOG_LEVEL.lower()
    )
