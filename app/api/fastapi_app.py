"""
FastAPI Backend for Thai Tourism Agent
Production-ready REST API
"""
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
import sys
from pathlib import Path


# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.complete_agent import CompleteTourismAgent
from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

# ============================================
# FastAPI App
# ============================================

app = FastAPI(
    title="Thai Tourism Agent API",
    description="AI-powered Thai tourism recommendation system",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================
# Global Agent Instance
# ============================================

agent: Optional[CompleteTourismAgent] = None

# ============================================
# Request/Response Models
# ============================================

class ChatRequest(BaseModel):
    """Chat request"""
    message: str = Field(..., description="User message", min_length=1)
    use_history: bool = Field(True, description="Use conversation history")

class ChatResponse(BaseModel):
    """Chat response"""
    success: bool
    message: str
    response: str
    sources: Optional[List[Dict]] = None
    trace: Optional[List[Dict]] = None

class SearchRequest(BaseModel):
    """Search request"""
    query: str = Field(..., description="Search query", min_length=1)
    top_k: int = Field(5, ge=1, le=20, description="Number of results")
    filters: Optional[Dict] = Field(None, description="Optional filters")

class SearchResponse(BaseModel):
    """Search response"""
    success: bool
    query: Dict
    results: List[Dict]
    total: int
    search_params: Dict

class RAGRequest(BaseModel):
    """Simple RAG request"""
    question: str = Field(..., description="User question", min_length=1)
    top_k: int = Field(5, ge=1, le=20, description="Number of contexts")
    filters: Optional[Dict] = None

class RAGResponse(BaseModel):
    """Simple RAG response"""
    success: bool
    question: str
    answer: str
    sources: List[Dict]
    total_sources: int

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    agent_ready: bool
    stats: Optional[Dict] = None

# ============================================
# Startup/Shutdown
# ============================================

@app.on_event("startup")
async def startup_event():
    """Initialize agent on startup"""
    global agent
    
    logger.info("🚀 Starting Thai Tourism Agent API")
    
    try:
        agent = CompleteTourismAgent(verbose=False)
        logger.info("✅ Agent initialized successfully")
    except Exception as e:
        logger.error(f"❌ Failed to initialize agent: {e}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("👋 Shutting down Thai Tourism Agent API")

# ============================================
# Endpoints
# ============================================

@app.get("/", tags=["System"])
async def root():
    """Root endpoint"""
    return {
        "message": "Thai Tourism Agent API",
        "version": "1.0.0",
        "docs": "/docs"
    }

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check endpoint"""
    if agent is None:
        return HealthResponse(
            status="error",
            agent_ready=False
        )
    
    try:
        stats = agent.get_stats()
        return HealthResponse(
            status="ok",
            agent_ready=True,
            stats=stats
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="error",
            agent_ready=False
        )

@app.post("/chat", response_model=ChatResponse, tags=["Agent"])
async def chat(request: ChatRequest):
    """
    Chat with the agent (with reasoning)
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        result = agent.chat(
            message=request.message,
            use_history=request.use_history
        )
        
        return ChatResponse(
            success=result['success'],
            message=request.message,
            response=result['response'],
            sources=result.get('sources'),
            trace=result.get('trace')
        )
    
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search", response_model=SearchResponse, tags=["Search"])
async def search(request: SearchRequest):
    """
    Direct search without agent reasoning
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        result = agent.search_directly(
            query=request.query,
            top_k=request.top_k,
            filters=request.filters
        )
        
        return SearchResponse(
            success=True,
            query=result['query'],
            results=result['results'],
            total=result['total'],
            search_params=result['search_params']
        )
    
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/rag", response_model=RAGResponse, tags=["RAG"])
async def simple_rag(request: RAGRequest):
    """
    Simple RAG: Search + Generate (no reasoning)
    Faster than chat but less intelligent
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        result = agent.simple_rag(
            question=request.question,
            top_k=request.top_k,
            filters=request.filters
        )
        
        return RAGResponse(**result)
    
    except Exception as e:
        logger.error(f"RAG error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/reset", tags=["Agent"])
async def reset_conversation():
    """Reset conversation history"""
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        agent.reset_conversation()
        return {"success": True, "message": "Conversation reset successfully"}
    except Exception as e:
        logger.error(f"Reset error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history", tags=["Agent"])
async def get_history():
    """Get conversation history"""
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        history = agent.get_conversation_history()
        return {
            "success": True,
            "history": history,
            "total": len(history)
        }
    except Exception as e:
        logger.error(f"History error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats", tags=["System"])
async def get_stats():
    """Get agent statistics"""
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        stats = agent.get_stats()
        return {"success": True, "stats": stats}
    except Exception as e:
        logger.error(f"Stats error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ============================================
# Main
# ============================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "fastapi_app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        log_level=settings.log_level.lower()
    )
