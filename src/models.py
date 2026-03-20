"""
DevVault Pydantic Models

Defines all request/response models for the API and internal data structures.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# =============================================================================
# Search Models
# =============================================================================


class SearchRequest(BaseModel):
    """Request model for semantic search."""

    query: str = Field(..., description="Search query string", min_length=1)
    filters: dict[str, Any] | None = Field(
        default=None, description="Optional filters: language, tags, quality_score"
    )
    limit: int = Field(default=10, ge=1, le=100, description="Number of results to return")

    model_config = {"json_schema_extra": {"examples": [{"query": "django authentication error"}]}}


class SearchResult(BaseModel):
    """Single search result."""

    id: str
    title: str
    body: str
    tags: list[str]
    language: str
    quality_score: int
    source: str  # "stackoverflow" or "personal"
    url: str | None = None
    is_personal: bool = False
    score: float = Field(description="Final similarity score after merging and boosting")
    dense_score: float | None = Field(default=None, description="Dense embedding similarity score")
    sparse_score: float | None = Field(default=None, description="BM25 sparse score")


class SearchResponse(BaseModel):
    """Response model for semantic search."""

    results: list[SearchResult]
    total_count: int
    query: str
    filters_applied: dict[str, Any] | None
    search_mode: str = "hybrid"  # "hybrid", "dense", or "sparse"


# =============================================================================
# Comparison Models
# =============================================================================


class ComparisonResult(BaseModel):
    """Result from search mode comparison."""

    mode: str  # "dense", "sparse", or "hybrid"
    results: list[SearchResult]
    count: int


class ComparisonResponse(BaseModel):
    """Response comparing all three search modes."""

    query: str
    dense: ComparisonResult
    sparse: ComparisonResult
    hybrid: ComparisonResult


# =============================================================================
# Save/Update Models
# =============================================================================


class SaveSolutionRequest(BaseModel):
    """Request to save a solution to personal vault."""

    id: str = Field(..., description="Unique solution ID")
    title: str = Field(..., description="Solution title")
    body: str = Field(..., description="Solution body content")
    tags: list[str] = Field(default_factory=list, description="Associated tags")
    language: str = Field(..., description="Programming language")
    url: str | None = Field(default=None, description="Source URL")
    is_verified: bool = Field(default=True, description="Whether solution is verified")


class SolutionSavedResponse(BaseModel):
    """Response after saving a solution."""

    success: bool
    solution_id: str
    message: str
    saved_at: str  # ISO timestamp


class MarkOutdatedRequest(BaseModel):
    """Request to mark a solution as outdated."""

    solution_id: str
    reason: str | None = Field(default=None, description="Optional reason for marking outdated")


class OutdatedResponse(BaseModel):
    """Response after marking solution as outdated."""

    success: bool
    solution_id: str
    message: str


# =============================================================================
# Health Models
# =============================================================================


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    endee_connected: bool
    indexes_ready: dict[str, bool]  # {"community_knowledge": True, "personal_vault": True}
    timestamp: str


class IndexStats(BaseModel):
    """Index statistics."""

    name: str
    type: str  # "hybrid" or "dense"
    vector_count: int
    dimension: int
    precision: str  # "INT8" or "FLOAT32"


class SystemHealthResponse(BaseModel):
    """Detailed system health for dashboard."""

    endee: HealthResponse
    indexes: dict[str, IndexStats]
    uptime_seconds: float
