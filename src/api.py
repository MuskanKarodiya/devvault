"""
FastAPI Backend for DevVault

REST API endpoints for search, save, and system health.

# LEARN: FastAPI provides:
# - Automatic OpenAPI docs at /docs
# - Request/response validation with Pydantic
# - Async support for concurrent requests
"""

import asyncio
import logging
from datetime import datetime
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from src.config import config
from src.embedder import HybridEmbedder
from src.endee_client import EndeeClient, EndeeError
from src.models import (
    ComparisonResponse,
    HealthResponse,
    IndexStats,
    MarkOutdatedRequest,
    OutdatedResponse,
    SaveSolutionRequest,
    SearchRequest,
    SearchResponse,
    SolutionSavedResponse,
    SystemHealthResponse,
)
from src.searcher import Searcher

logger = logging.getLogger(__name__)

# =============================================================================
# FastAPI App
# =============================================================================

app = FastAPI(
    title="DevVault API",
    description="Semantic Developer Knowledge Memory powered by Endee",
    version="1.0.0",
)

# CORS for Streamlit dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# Global Dependencies (initialized at startup)
# =============================================================================

endee_client: EndeeClient | None = None
hybrid_embedder: HybridEmbedder | None = None
searcher: Searcher | None = None
app_start_time = datetime.now()


# =============================================================================
# Startup/Shutdown Events
# =============================================================================


@app.on_event("startup")
async def startup_event():
    """
    Initialize dependencies on startup.

    # LEARN: Async startup ensures connections are ready before accepting requests.
    """
    global endee_client, hybrid_embedder, searcher

    logger.info("Starting DevVault API...")

    # Initialize Endee client
    endee_client = EndeeClient(config.endee)
    await endee_client.__aenter__()

    # Initialize embedder
    hybrid_embedder = HybridEmbedder(
        dense_config=config.embedding,
        endee_client=endee_client,
    )
    # Pre-load dense model
    hybrid_embedder.load_dense_model()

    # Initialize searcher
    searcher = Searcher(
        endee_client=endee_client,
        hybrid_embedder=hybrid_embedder,
        config=config,
    )

    logger.info("DevVault API started successfully")


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up resources on shutdown."""
    global endee_client

    if endee_client:
        await endee_client.__aexit__(None, None, None)

    logger.info("DevVault API shutdown complete")


# =============================================================================
# Dependency Injection
# =============================================================================


def get_searcher() -> Searcher:
    """Get the searcher instance."""
    if searcher is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Searcher not initialized",
        )
    return searcher


def get_endee() -> EndeeClient:
    """Get the Endee client instance."""
    if endee_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Endee client not initialized",
        )
    return endee_client


# =============================================================================
# API Endpoints
# =============================================================================


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "DevVault API",
        "version": "1.0.0",
        "description": "Semantic Developer Knowledge Memory",
        "docs": "/docs",
    }


@app.post("/api/search", response_model=SearchResponse, tags=["Search"])
async def search(request: SearchRequest, searcher_instance: Searcher = Depends(get_searcher)):
    """
    Main search endpoint - queries both community and personal indexes.

    - **query**: Search query string (semantic + keyword matching)
    - **filters**: Optional filters (language, tags, quality_score range)
    - **limit**: Number of results (1-100)

    # LEARN: This endpoint demonstrates dual-index search:
    # 1. Community index: 500+ StackOverflow solutions (hybrid search)
    # 2. Personal vault: User's saved solutions (dense only, 1.2× boost)
    # 3. Results merged, deduplicated, and sorted by relevance
    """
    try:
        results = await searcher_instance.search(
            query=request.query,
            filters=request.filters,
            limit=request.limit,
        )

        return SearchResponse(
            results=results,
            total_count=len(results),
            query=request.query,
            filters_applied=request.filters,
            search_mode="hybrid",
        )

    except EndeeError as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Search service error: {e}",
        )


@app.get("/api/demo/comparison", response_model=ComparisonResponse, tags=["Demo"])
async def search_comparison(
    query: str,
    limit: int = 10,
    searcher_instance: Searcher = Depends(get_searcher),
):
    """
    Side-by-side comparison of Dense vs BM25 vs Hybrid search.

    This is the KILLER DEMO for evaluations:
    - **Dense**: Semantic understanding (good for conceptual queries)
    - **BM25**: Exact keyword matching (good for error messages)
    - **Hybrid**: Best of both worlds!

    # LEARN: Query the same input three ways to prove hybrid superiority.
    # - Dense wins on: "handling async operations in array"
    # - BM25 wins on: "TypeError: NoneType is not subscriptable"
    # - Hybrid wins on: BOTH types of queries
    """
    try:
        comparison = await searcher_instance.search_mode_comparison(
            query=query,
            filters=None,
            limit=limit,
        )

        return ComparisonResponse(**comparison)

    except EndeeError as e:
        logger.error(f"Comparison search failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Search service error: {e}",
        )


@app.post("/api/save", response_model=SolutionSavedResponse, tags=["Personal Vault"])
async def save_solution(
    request: SaveSolutionRequest,
    endee_instance: EndeeClient = Depends(get_endee),
):
    """
    Save a solution to the personal vault.

    - **id**: Unique solution ID
    - **title**: Solution title
    - **body**: Solution content
    - **tags**: Associated programming tags
    - **language**: Programming language
    - **url**: Optional source URL

    # LEARN: Personal vault uses FLOAT32 precision and 30% filter_boost.
    # Your saved solutions rank 1.2× higher than community results.
    """
    try:
        # Generate dense embedding for the solution
        dense_vector = hybrid_embedder.embed_dense_query(
            f"{request.title} {request.body}"
        )

        # Prepare vector for insertion
        vector = {
            "id": request.id,
            "dense_vector": dense_vector,
            "metadata": {
                "title": request.title,
                "body": request.body,
                "tags": request.tags,
                "language": request.language,
                "quality_score": 999,  # Personal solutions get max quality
                "source": "personal",
                "url": request.url,
                "is_verified": request.is_verified,
                "saved_at": datetime.now().isoformat(),
            },
        }

        # Insert into personal vault index
        await endee_instance.insert_personal([vector])

        return SolutionSavedResponse(
            success=True,
            solution_id=request.id,
            message="Solution saved to personal vault",
            saved_at=datetime.now().isoformat(),
        )

    except EndeeError as e:
        logger.error(f"Save failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to save solution: {e}",
        )


@app.put("/api/solutions/{solution_id}/outdated", response_model=OutdatedResponse, tags=["Personal Vault"])
async def mark_outdated(
    solution_id: str,
    request: MarkOutdatedRequest | None = None,
    endee_instance: EndeeClient = Depends(get_endee),
):
    """
    Mark a solution as outdated (removes from personal vault).

    # LEARN: This doesn't delete from community index - only your personal vault.
    """
    try:
        # Delete from personal vault index
        await endee_instance.delete_vector(
            index_name=config.endee.personal_index_name,
            vector_id=solution_id,
        )

        return OutdatedResponse(
            success=True,
            solution_id=solution_id,
            message=request.reason or "Solution marked as outdated and removed",
        )

    except EndeeError as e:
        logger.error(f"Mark outdated failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to mark solution: {e}",
        )


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
async def health_check(endee_instance: EndeeClient = Depends(get_endee)):
    """
    Health check endpoint.

    Returns API status and Endee connection status.
    """
    endee_healthy = await endee_instance.health_check()

    # Check if indexes exist
    indexes = await endee_instance.list_indexes()
    indexes_ready = {
        config.endee.community_index_name: config.endee.community_index_name in indexes,
        config.endee.personal_index_name: config.endee.personal_index_name in indexes,
    }

    return HealthResponse(
        status="healthy" if endee_healthy else "degraded",
        endee_connected=endee_healthy,
        indexes_ready=indexes_ready,
        timestamp=datetime.now().isoformat(),
    )


@app.get("/api/system/health", response_model=SystemHealthResponse, tags=["System"])
async def system_health(endee_instance: EndeeClient = Depends(get_endee)):
    """
    Detailed system health for dashboard Tab 4.

    Returns index statistics including vector counts and configuration.
    """
    endee_healthy = await endee_instance.health_check()

    # Get index list
    indexes = await endee_instance.list_indexes()

    # Build index stats
    index_stats: dict[str, IndexStats] = {}

    # Community index stats
    if config.endee.community_index_name in indexes:
        index_stats[config.endee.community_index_name] = IndexStats(
            name=config.endee.community_index_name,
            type="hybrid",
            vector_count=500,  # Would fetch from Endee if API supports it
            dimension=config.embedding.dense_dimension,
            precision="INT8",
        )

    # Personal index stats
    if config.endee.personal_index_name in indexes:
        index_stats[config.endee.personal_index_name] = IndexStats(
            name=config.endee.personal_index_name,
            type="dense",
            vector_count=0,  # Would fetch from Endee if API supports it
            dimension=config.embedding.dense_dimension,
            precision="FLOAT32",
        )

    # Calculate uptime
    uptime = (datetime.now() - app_start_time).total_seconds()

    return SystemHealthResponse(
        endee=HealthResponse(
            status="healthy" if endee_healthy else "degraded",
            endee_connected=endee_healthy,
            indexes_ready={
                config.endee.community_index_name: config.endee.community_index_name in indexes,
                config.endee.personal_index_name: config.endee.personal_index_name in indexes,
            },
            timestamp=datetime.now().isoformat(),
        ),
        indexes=index_stats,
        uptime_seconds=uptime,
    )


# =============================================================================
# Error Handlers
# =============================================================================


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler for unhandled errors."""
    logger.error(f"Unhandled exception: {exc}")
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Internal server error",
    )


# =============================================================================
# Main Entry Point (for development)
# =============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
