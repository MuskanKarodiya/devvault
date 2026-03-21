"""
Endee HTTP Client

Wraps Endee's REST API for creating indexes, inserting vectors, and searching.
All methods are async for efficient concurrent request handling.

# LEARN: API endpoints verified from Endee C++ source code (src/main.cpp)
# - Create: POST /api/v1/index/create
# - Insert: POST /api/v1/index/<name>/vector/insert
# - Search: POST /api/v1/index/<name>/search (returns MessagePack)
# - List:   GET  /api/v1/index/list
# - Health: GET  /api/v1/health
"""

import json
import logging
from typing import Any

import httpx
import msgpack

from src.config import EndeeConfig

logger = logging.getLogger(__name__)


class EndeeError(Exception):
    """Base exception for Endee client errors."""

    pass


class EndeeConnectionError(EndeeError):
    """Raised when connection to Endee fails."""

    pass


class EndeeAPIError(EndeeError):
    """Raised when Endee API returns an error response."""

    def __init__(self, message: str, status_code: int | None = None, response: dict | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.response = response


class EndeeClient:
    """
    HTTP client for Endee vector database.

    # LEARN: All methods are async because:
    # - HTTP requests are I/O bound (wait for network)
    # - Async allows handling many concurrent requests
    # - Uvicorn's event loop is more efficient than threads
    """

    def __init__(self, config: EndeeConfig):
        """
        Initialize the Endee HTTP client.

        Args:
            config: EndeeConfig instance with URL and auth token

        # LEARN: httpx.AsyncClient is used instead of requests because:
        # - Native async/await support
        # - Connection pooling for better performance
        # - Same API as requests, easy migration
        """
        self.config = config
        self.base_url = config.url.rstrip("/")
        self.headers: dict[str, str] = {"Content-Type": "application/json"}

        if config.auth_token:
            self.headers["Authorization"] = config.auth_token

        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self):
        """Context manager entry — create HTTP client."""
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=self.headers,
            timeout=30.0,
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit — close HTTP client."""
        if self._client:
            await self._client.aclose()

    @property
    def client(self) -> httpx.AsyncClient:
        """
        Get HTTP client, raising error if not initialized.

        # LEARN: This forces use of async context manager:
        # async with EndeeClient(...) as client:
        #     await client.search(...)
        """
        if self._client is None:
            raise RuntimeError(
                "EndeeClient must be used as async context manager. "
                "Use: async with EndeeClient(...) as client:"
            )
        return self._client

    # =========================================================================
    # Health Check
    # =========================================================================

    async def health_check(self) -> bool:
        """
        Check if Endee server is running and accessible.

        Returns:
            True if server is healthy, False otherwise

        # LEARN: This is called on API startup to fail fast if Endee is down.
        # Better to show error at startup than return 500 to users later.
        """
        try:
            response = await self.client.get("/api/v1/health")
            return response.status_code == 200
        except httpx.HTTPError as e:
            logger.error(f"Endee health check failed: {e}")
            return False

    # =========================================================================
    # Index Creation
    # =========================================================================

    async def create_community_index(self) -> dict[str, Any]:
        """
        Create the community_knowledge index with hybrid search.

        Index specification (based on Endee C++ source):
        - index_name: "community_knowledge"
        - dim: 384 (all-MiniLM-L6-v2 dimension)
        - space_type: "cosine"
        - sparse_model: "endee_bm25"
        - precision: "int8"
        - M: 16 (HNSW connections)
        - ef_con: 200 (construction candidate pool)

        Returns:
            API response from index creation

        Raises:
            EndeeAPIError: If index creation fails

        # LEARN: From src/main.cpp line 340-474:
        # Required: index_name, dim, space_type
        # Optional: M, ef_con, precision, sparse_model
        # Index ID format: username/index_name (handled by server)
        """
        payload = {
            "index_name": self.config.community_index_name,
            "dim": 384,
            "space_type": "cosine",
            "sparse_model": "endee_bm25",
            "precision": "int8",
            "M": 16,
            "ef_con": 200,
        }

        response = await self._post("/api/v1/index/create", payload)
        logger.info(f"Created community index: {self.config.community_index_name}")
        return response

    async def create_personal_index(self) -> dict[str, Any]:
        """
        Create the personal_vault index with dense search only.

        Index specification:
        - index_name: "personal_vault"
        - dim: 384
        - space_type: "cosine"
        - sparse_model: "None" (dense only)
        - precision: "float32"
        - filter_boost: Not set at index level, passed in search

        Returns:
            API response from index creation

        Raises:
            EndeeAPIError: If index creation fails

        # LEARN: Personal vault is dense-only because:
        # - Small corpus (dozens of vectors)
        # - No need for BM25 exact matching
        # - Pure semantic search is sufficient
        """
        payload = {
            "index_name": self.config.personal_index_name,
            "dim": 384,
            "space_type": "cosine",
            "sparse_model": "None",
            "precision": "float32",
            "M": 16,
            "ef_con": 200,
        }

        response = await self._post("/api/v1/index/create", payload)
        logger.info(f"Created personal index: {self.config.personal_index_name}")
        return response

    # =========================================================================
    # Insert Vectors (Based on src/main.cpp line 914-970)
    # =========================================================================

    async def insert_community(
        self,
        vectors: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Insert vectors into the community_knowledge index.

        # LEARN: Endee uses POST /api/v1/index/<name>/vector/insert
        # Accepts JSON or MessagePack. We use JSON for simplicity.
        #
        # Vector format (from C++ source):
        # - id: str (vector identifier)
        # - vector: list[float] (dense embedding)
        # - sparse_indices: list[int] (BM25 term IDs, optional)
        # - sparse_values: list[float] (BM25 weights, optional)
        # - metadata: dict (filterable attributes)

        Args:
            vectors: List of vectors to insert. Each vector dict must contain:
                - id: str (unique identifier)
                - vector: list[float] (384-dim dense embedding)
                - sparse_indices: list[int] (BM25 term IDs)
                - sparse_values: list[float] (BM25 weights)
                - metadata: dict (title, body, tags, language, quality_score, source, url)

        Returns:
            API response with insertion results

        Raises:
            EndeeAPIError: If insertion fails
        """
        # Build payload in Endee's expected format
        insert_payload = []
        for vec in vectors:
            vector_data = {
                "id": vec["id"],
                "vector": vec["dense_vector"],
                "metadata": vec["metadata"],
            }
            # Add sparse vector if present
            if "sparse_vector" in vec and vec["sparse_vector"]:
                sparse = vec["sparse_vector"]
                vector_data["sparse_indices"] = sparse.get("terms", [])
                vector_data["sparse_values"] = sparse.get("values", [])

            insert_payload.append(vector_data)

        # POST to /api/v1/index/<name>/vector/insert
        path = f"/api/v1/index/{self.config.community_index_name}/vector/insert"
        response = await self._post_json(path, {"vectors": insert_payload})
        logger.info(f"Inserted {len(vectors)} vectors to community index")
        return response

    async def insert_personal(
        self,
        vectors: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Insert vectors into the personal_vault index.

        Args:
            vectors: List of vectors to insert. Each vector dict must contain:
                - id: str (unique identifier)
                - vector: list[float] (384-dim dense embedding)
                - metadata: dict (title, body, tags, language, is_verified, saved_at)

        Returns:
            API response with insertion results

        Raises:
            EndeeAPIError: If insertion fails
        """
        # Build payload for dense-only vectors
        insert_payload = []
        for vec in vectors:
            vector_data = {
                "id": vec["id"],
                "vector": vec["dense_vector"],
                "metadata": vec["metadata"],
            }
            insert_payload.append(vector_data)

        path = f"/api/v1/index/{self.config.personal_index_name}/vector/insert"
        response = await self._post_json(path, {"vectors": insert_payload})
        logger.info(f"Inserted {len(vectors)} vectors to personal index")
        return response

    # =========================================================================
    # Search (Based on src/main.cpp line 786-911)
    # =========================================================================

    async def search_community(
        self,
        query_dense: list[float],
        query_sparse_indices: list[int] | None = None,
        query_sparse_values: list[float] | None = None,
        filters: list[dict[str, Any]] | None = None,
        k: int = 10,
        boost_percentage: int = 0,
    ) -> list[dict[str, Any]]:
        """
        Search the community_knowledge index using hybrid search.

        # LEARN: From src/main.cpp line 786-911:
        # POST /api/v1/index/<name>/search
        # Parameters:
        # - k: number of results (required)
        # - vector: dense query vector (optional)
        # - sparse_indices: BM25 term IDs (optional)
        # - sparse_values: BM25 weights (optional)
        # - filter: JSON string of filter array (optional)
        # - filter_params: {prefilter_threshold, boost_percentage} (optional)
        # - include_vectors: bool (optional)
        # - ef: search candidate pool (optional)
        #
        # Returns: MessagePack encoded ResultSet

        Args:
            query_dense: Dense query embedding (384-dim)
            query_sparse_indices: BM25 term IDs from sparse query
            query_sparse_values: BM25 weights from sparse query
            filters: Filter array [{"field": {"$op": value}}]
            k: Number of results to return
            boost_percentage: Filter boost percentage (0-100)

        Returns:
            List of search results with scores

        Raises:
            EndeeAPIError: If search fails
        """
        payload = {"k": k}

        # Add dense vector
        if query_dense:
            payload["vector"] = query_dense

        # Add sparse vector (must have both indices and values)
        if query_sparse_indices is not None and query_sparse_values is not None:
            payload["sparse_indices"] = query_sparse_indices
            payload["sparse_values"] = query_sparse_values

        # Add filter as JSON string (Endee requirement)
        if filters:
            payload["filter"] = json.dumps(filters)

        # Add filter params for boost
        if boost_percentage > 0:
            payload["filter_params"] = {"boost_percentage": boost_percentage}

        path = f"/api/v1/index/{self.config.community_index_name}/search"
        results = await self._search_msgpack(path, payload)
        logger.debug(f"Community search returned {len(results)} results")
        return results

    async def search_personal(
        self,
        query_dense: list[float],
        filters: list[dict[str, Any]] | None = None,
        k: int = 10,
        boost_percentage: int = 30,
    ) -> list[dict[str, Any]]:
        """
        Search the personal_vault index using dense search only.

        # LEARN: Personal vault uses filter_boost_percentage=30
        # to expand HNSW candidate pool for selective queries.

        Args:
            query_dense: Dense query embedding (384-dim)
            filters: Optional filters
            k: Number of results to return
            boost_percentage: Filter boost percentage (default 30 for personal)

        Returns:
            List of search results with scores

        Raises:
            EndeeAPIError: If search fails
        """
        payload = {"k": k, "vector": query_dense}

        if filters:
            payload["filter"] = json.dumps(filters)

        if boost_percentage > 0:
            payload["filter_params"] = {"boost_percentage": boost_percentage}

        path = f"/api/v1/index/{self.config.personal_index_name}/search"
        results = await self._search_msgpack(path, payload)
        logger.debug(f"Personal search returned {len(results)} results")
        return results

    async def search_dense_only(
        self,
        query_dense: list[float],
        filters: list[dict[str, Any]] | None = None,
        k: int = 10,
    ) -> list[dict[str, Any]]:
        """
        Search community index using dense-only mode (for comparison demo).

        This allows Tab 2 to demonstrate the difference between:
        - Dense only (semantic)
        - BM25 only (keywords)
        - Hybrid (combined)

        # LEARN: Dense-only search = omit sparse_indices/sparse_values
        """
        payload = {"k": k, "vector": query_dense}

        if filters:
            payload["filter"] = json.dumps(filters)

        path = f"/api/v1/index/{self.config.community_index_name}/search"
        results = await self._search_msgpack(path, payload)
        return results

    async def search_sparse_only(
        self,
        query_sparse_indices: list[int],
        query_sparse_values: list[float],
        filters: list[dict[str, Any]] | None = None,
        k: int = 10,
    ) -> list[dict[str, Any]]:
        """
        Search community index using BM25-only mode (for comparison demo).

        # LEARN: Sparse-only search = omit vector parameter
        """
        payload = {
            "k": k,
            "sparse_indices": query_sparse_indices,
            "sparse_values": query_sparse_values,
        }

        if filters:
            payload["filter"] = json.dumps(filters)

        path = f"/api/v1/index/{self.config.community_index_name}/search"
        results = await self._search_msgpack(path, payload)
        return results

    # =========================================================================
    # Vector Management
    # =========================================================================

    async def delete_vector(
        self,
        index_name: str,
        vector_id: str,
    ) -> dict[str, Any]:
        """
        Delete a single vector from an index.

        # LEARN: DELETE /api/v1/index/<name>/vector/<id>/delete
        # From src/main.cpp line 1065-1092
        # This removes the vector's metadata, filters, and marks it as deleted in HNSW.
        # The ID is recycled for new vectors.

        Args:
            index_name: Name of the index
            vector_id: ID of the vector to delete

        Returns:
            API response

        Raises:
            EndeeAPIError: If deletion fails
        """
        path = f"/api/v1/index/{index_name}/vector/{vector_id}/delete"

        try:
            response = await self.client.delete(path)
            response.raise_for_status()

            # Return success message
            return {"success": True, "message": response.text}

        except Exception as e:
            raise EndeeAPIError(f"Failed to delete vector {vector_id}: {e}")

    # =========================================================================
    # Index Management
    # =========================================================================

    async def list_indexes(self) -> list[dict[str, Any]]:
        """
        List all indexes for the authenticated user.

        Returns:
            List of index information dictionaries

        # LEARN: GET /api/v1/index/list returns user's indexes
        # Format from src/main.cpp line 738-756
        """
        response = await self._get("/api/v1/index/list")
        return response.get("indexes", [])

    async def delete_index(self, index_name: str) -> dict[str, Any]:
        """
        Delete an index.

        Args:
            index_name: Name of the index to delete

        Returns:
            API response

        # LEARN: POST /api/v1/index/<name>/delete (from src/main.cpp line 788)
        """
        path = f"/api/v1/index/{index_name}/delete"
        return await self._post(path, {})

    # =========================================================================
    # HTTP Helpers
    # =========================================================================

    async def _get(self, path: str, params: dict | None = None) -> dict[str, Any]:
        """Make GET request to Endee API."""
        try:
            response = await self.client.get(path, params=params)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            raise EndeeAPIError(
                f"GET {path} failed: {e.response.status_code}",
                status_code=e.response.status_code,
            ) from e
        except httpx.HTTPError as e:
            raise EndeeConnectionError(f"Connection error during GET {path}: {e}") from e

    async def _post(self, path: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        """Make POST request to Endee API (returns JSON)."""
        try:
            response = await self.client.post(path, json=data)
            response.raise_for_status()
            # Check if response is JSON or plain text
            content_type = response.headers.get("content-type", "")
            if "application/json" in content_type:
                return response.json()
            else:
                return {"message": response.text}
        except httpx.HTTPStatusError as e:
            raise EndeeAPIError(
                f"POST {path} failed: {e.response.status_code}",
                status_code=e.response.status_code,
            ) from e
        except httpx.HTTPError as e:
            raise EndeeConnectionError(f"Connection error during POST {path}: {e}") from e

    async def _post_json(self, path: str, data: dict[str, Any]) -> dict[str, Any]:
        """Make POST request with JSON body."""
        return await self._post(path, data)

    async def _search_msgpack(
        self,
        path: str,
        data: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """
        Make search POST request and decode MessagePack response.

        # LEARN: Endee returns search results as MessagePack (from src/main.cpp line 897)
        # We decode using msgpack-python library
        """
        try:
            response = await self.client.post(path, json=data)
            response.raise_for_status()

            # Decode MessagePack response
            # ResultSet format: {results: [{id, distance, metadata}, ...]}
            unpacked = msgpack.unpackb(response.content, raw=False)

            # Convert to list of dicts
            results = unpacked.get(b"results", [])
            if isinstance(results, list):
                # Convert bytes keys to strings
                converted = []
                for result in results:
                    converted_result = {}
                    for k, v in result.items():
                        key = k.decode() if isinstance(k, bytes) else k
                        # Handle metadata which might have bytes keys
                        if key == "metadata" and isinstance(v, dict):
                            converted_result[key] = {
                                mk.decode() if isinstance(mk, bytes) else mk: mv
                                for mk, mv in v.items()
                            }
                        else:
                            converted_result[key] = v
                    converted.append(converted_result)
                return converted

            return []

        except httpx.HTTPStatusError as e:
            # Try to get error message from response
            try:
                error_body = e.response.json()
            except:
                error_body = {"message": e.response.text}

            raise EndeeAPIError(
                f"Search {path} failed: {e.response.status_code}",
                status_code=e.response.status_code,
                response=error_body,
            ) from e
        except httpx.HTTPError as e:
            raise EndeeConnectionError(f"Connection error during search {path}: {e}") from e
        except Exception as e:
            raise EndeeAPIError(f"Failed to decode search response: {e}") from e
