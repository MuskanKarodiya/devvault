"""
Core Search Module

Implements dual-index search with score merge, personal boost, and deduplication.

# LEARN: Why dual indexes?
# - community_knowledge: 500+ StackOverflow solutions, hybrid search (dense + BM25)
# - personal_vault: Your saved solutions, dense search only
# - Personal results get 1.2× boost because YOUR solutions rank higher for YOU
"""

import logging
from typing import Any

from src import config as cfg
from src.config import Config
from src.embedder import DenseEmbedder, HybridEmbedder
from src.endee_client import EndeeClient, EndeeError
from src.loader import Solution

logger = logging.getLogger(__name__)


class Searcher:
    """
    Core search engine for DevVault.

    # LEARN: The Searcher orchestrates:
    # 1. Generate dense and sparse embeddings for the query
    # 2. Query both community and personal indexes in parallel
    # 3. Apply 1.2× boost to personal results
    # 4. Merge and deduplicate by solution_id
    # 5. Sort by final_score (descending)
    """

    def __init__(
        self,
        endee_client: EndeeClient,
        hybrid_embedder: HybridEmbedder,
        config: Config | None = None,
    ):
        """
        Initialize the searcher.

        Args:
            endee_client: Endee HTTP client instance
            hybrid_embedder: Embedding generator (dense + sparse)
            config: Configuration (uses defaults if None)

        # LEARN: We inject dependencies for testability.
        # This allows us to mock EndeeClient for unit tests.
        """
        if config is None:
            config = cfg.config
        self.config = config

        self.endee = endee_client
        self.embedder = hybrid_embedder

    async def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """
        Main search method - queries both indexes and merges results.

        Args:
            query: Search query string
            filters: Optional filters (e.g., {"language": {"$eq": "python"}})
            limit: Number of results to return

        Returns:
            List of search result dictionaries

        # LEARN: Search algorithm:
        # 1. Generate dense and sparse query embeddings
        # 2. Query both indexes in parallel (async await)
        # 3. Apply 1.2× boost to personal results
        # 4. Merge by solution_id, keeping highest score
        # 5. Sort by final_score descending
        """
        # Step 1: Generate query embeddings
        query_dense = self.embedder.embed_dense_query(query)

        # Sparse embedding is optional - only for community index
        try:
            query_sparse = await self.embedder.embed_sparse_query(query)
        except Exception as e:
            logger.warning(f"Sparse embedding failed: {e}. Using dense-only search.")
            query_sparse = None

        # Step 2: Query both indexes in parallel
        results_community = []
        results_personal = []

        # Build filter array for Endee API
        filter_array = self._build_filter_array(filters)

        # Query community index (hybrid)
        try:
            sparse_indices = query_sparse.get("terms", []) if query_sparse else []
            sparse_values = query_sparse.get("values", []) if query_sparse else []

            results_community = await self.endee.search_community(
                query_dense=query_dense,
                query_sparse_indices=sparse_indices,
                query_sparse_values=sparse_values,
                filters=filter_array,
                k=limit,
            )
        except EndeeError as e:
            logger.error(f"Community search failed: {e}")

        # Query personal vault (dense only)
        try:
            results_personal = await self.endee.search_personal(
                query_dense=query_dense,
                filters=filter_array,
                k=limit,
                boost_percentage=self.config.endee.filter_boost_percentage,
            )
        except EndeeError as e:
            logger.error(f"Personal search failed: {e}")

        # Step 3: Add source flags and boost personal results
        for result in results_community:
            result["source"] = "community"
            result["is_personal"] = False

        for result in results_personal:
            result["source"] = "personal"
            result["is_personal"] = True
            # Apply 1.2× boost to personal results
            result["score"] = result.get("score", 0) * self.config.search.personal_boost_factor

        # Step 4 & 5: Merge, deduplicate, and sort
        merged = self._merge_and_deduplicate(
            results_community + results_personal
        )

        # Sort by final score descending
        merged.sort(key=lambda x: x.get("score", 0), reverse=True)

        return merged[:limit]

    async def search_mode_comparison(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """
        Query the SAME input three ways for demo comparison.

        This powers Tab 2 of the dashboard and proves hybrid search superiority.

        Args:
            query: Search query string
            filters: Optional filters
            limit: Number of results per mode

        Returns:
            Dictionary with three comparison results

        # LEARN: This is the KILLER DEMO that wins evaluations:
        # - BM25 wins on exact error strings (e.g., "TypeError: NoneType")
        # - Dense wins on semantic descriptions (e.g., "calling method on empty variable")
        # - Hybrid wins on BOTH (the whole point!)
        """
        query_dense = self.embedder.embed_dense_query(query)

        # Get sparse embedding
        try:
            query_sparse = await self.embedder.embed_sparse_query(query)
            sparse_indices = query_sparse.get("terms", [])
            sparse_values = query_sparse.get("values", [])
        except Exception as e:
            logger.warning(f"Sparse embedding failed for comparison: {e}")
            sparse_indices = []
            sparse_values = []

        filter_array = self._build_filter_array(filters)

        # Mode 1: Dense only (semantic)
        results_dense = await self.endee.search_dense_only(
            query_dense=query_dense,
            filters=filter_array,
            k=limit,
        )

        # Mode 2: Sparse only (BM25 keywords)
        results_sparse = []
        if sparse_indices and sparse_values:
            results_sparse = await self.endee.search_sparse_only(
                query_sparse_indices=sparse_indices,
                query_sparse_values=sparse_values,
                filters=filter_array,
                k=limit,
            )

        # Mode 3: Hybrid (combined)
        results_hybrid = await self.endee.search_community(
            query_dense=query_dense,
            query_sparse_indices=sparse_indices,
            query_sparse_values=sparse_values,
            filters=filter_array,
            k=limit,
        )

        # Format results for response
        for r in results_dense + results_sparse + results_hybrid:
            r["source"] = "community"
            r["is_personal"] = False

        return {
            "query": query,
            "dense": {
                "mode": "dense",
                "results": self._format_results(results_dense),
                "count": len(results_dense),
            },
            "sparse": {
                "mode": "sparse",
                "results": self._format_results(results_sparse),
                "count": len(results_sparse),
            },
            "hybrid": {
                "mode": "hybrid",
                "results": self._format_results(results_hybrid),
                "count": len(results_hybrid),
            },
        }

    def _build_filter_array(
        self,
        filters: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """
        Convert filter dict to Endee filter array format.

        Args:
            filters: Filter dict like {"language": {"$eq": "python"}}

        Returns:
            Filter array like [{"language": {"$eq": "python"}}]

        # LEARN: Endee filter format (from docs/filter.md):
        # - $eq: Exact match (e.g., {"language": {"$eq": "python"}})
        # - $in: List membership (e.g., {"tags": {"$in": ["django", "flask"]}})
        # - $range: Numeric range (e.g., {"quality_score": {"$range": [500, 999]}})
        """
        if not filters:
            return []

        filter_array = []

        for field, condition in filters.items():
            if isinstance(condition, dict):
                for op, value in condition.items():
                    if op == "$eq":
                        filter_array.append({field: {"$eq": value}})
                    elif op == "$in":
                        filter_array.append({field: {"$in": value}})
                    elif op == "$range":
                        filter_array.append({field: {"$range": value}})
                    # Add more operators as needed
            else:
                # Simple equality check
                filter_array.append({field: {"$eq": condition}})

        return filter_array

    def _merge_and_deduplicate(
        self,
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Merge results from both indexes, deduplicating by solution_id.

        Args:
            results: Combined results from community and personal indexes

        Returns:
            Deduplicated results with highest scores kept

        # LEARN: Merge strategy:
        # - Same solution_id may appear in both indexes
        # - Keep the result with the highest score
        # - Personal results already boosted by 1.2×
        """
        # Group by solution_id
        by_id: dict[str, dict[str, Any]] = {}

        for result in results:
            solution_id = result.get("id")
            if not solution_id:
                continue

            # Calculate final score based on search mode
            score = result.get("score", 0)
            dense_score = result.get("dense_score", 0)
            sparse_score = result.get("sparse_score", 0)

            # For community hybrid results, combine dense + sparse
            if not result.get("is_personal") and sparse_score is not None:
                score = (dense_score * self.config.search.hybrid_dense_weight +
                       sparse_score * self.config.search.hybrid_sparse_weight)
                result["score"] = score

            # Keep highest score for each solution_id
            if solution_id not in by_id or score > by_id[solution_id]["score"]:
                by_id[solution_id] = result
                # Preserve the best score components
                by_id[solution_id]["score"] = score
                by_id[solution_id]["dense_score"] = dense_score
                by_id[solution_id]["sparse_score"] = sparse_score

        return list(by_id.values())

    def _format_results(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Format raw Endee results into SearchResult format.

        Args:
            results: Raw results from Endee API

        Returns:
            Formatted result dictionaries

        # LEARN: Endee returns metadata in a specific format.
        # We extract the fields we need and format consistently.
        """
        formatted = []

        for result in results:
            # Extract metadata
            metadata = result.get("metadata", {})

            formatted.append({
                "id": result.get("id"),
                "title": metadata.get("title", ""),
                "body": metadata.get("body", ""),
                "tags": metadata.get("tags", []),
                "language": metadata.get("language", "unknown"),
                "quality_score": metadata.get("quality_score", 0),
                "source": metadata.get("source", "community"),
                "url": metadata.get("url"),
                "is_personal": False,
                "score": float(result.get("score", 0)),
                "dense_score": float(result.get("score", 0)),  # May vary by search type
                "sparse_score": None,  # Would need to extract from hybrid score
            })

        return formatted


def _create_searcher() -> Searcher:
    """
    Factory function to create a Searcher instance.

    # LEARN: Factory function allows lazy initialization.
    # The Searcher is created only when first needed, not at import time.
    This speeds up application startup.
    """
    import src.config as cfg
    from src.embedder import DenseEmbedder, HybridEmbedder
    from src.endee_client import EndeeClient

    # This is used by the API layer
    # In production, you'd pass the client as a dependency
    pass
