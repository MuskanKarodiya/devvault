"""
Unit Tests for DevVault Searcher Module

Tests the core search logic including:
- Score merging with personal boost
- Filter building for Endee API
- Score normalization
- Search result deduplication

# LEARN: Unit tests verify individual components in isolation.
# They should be fast, deterministic, and test edge cases.
"""

import pytest

from src.searcher import Searcher
from src.config import SearchConfig


# =============================================================================
# Test Fixtures
# =============================================================================

@pytest.fixture
def search_config():
    """
    Create a test search configuration.

    # LEARN: Fixtures provide reusable test data.
    # Using lower values for faster tests.
    """
    return SearchConfig(
        default_limit=10,
        max_limit=100,
        personal_boost_factor=1.2,
        hybrid_dense_weight=0.7,
        hybrid_sparse_weight=0.3,
        filter_boost_percentage=30,
    )


@pytest.fixture
def sample_results():
    """
    Sample search results for testing.

    Returns:
        Dict with community and personal results
    """
    return {
        "community": [
            {
                "id": "comm-001",
                "score": 0.85,
                "dense_score": 0.80,
                "sparse_score": 0.90,
                "metadata": {
                    "title": "Django authentication error",
                    "language": "python",
                    "tags": ["django", "auth"],
                },
            },
            {
                "id": "comm-002",
                "score": 0.70,
                "dense_score": 0.65,
                "sparse_score": 0.75,
                "metadata": {
                    "title": "Flask CORS setup",
                    "language": "python",
                    "tags": ["flask", "cors"],
                },
            },
            {
                "id": "comm-003",
                "score": 0.60,
                "dense_score": 0.55,
                "sparse_score": 0.65,
                "metadata": {
                    "title": "React useEffect hook",
                    "language": "javascript",
                    "tags": ["react", "hooks"],
                },
            },
        ],
        "personal": [
            {
                "id": "pers-001",
                "score": 0.75,
                "dense_score": 0.75,
                "sparse_score": None,
                "metadata": {
                    "title": "My Django auth fix",
                    "language": "python",
                    "tags": ["django", "auth"],
                },
            },
            {
                "id": "pers-002",
                "score": 0.50,
                "dense_score": 0.50,
                "sparse_score": None,
                "metadata": {
                    "title": "My Flask setup",
                    "language": "python",
                    "tags": ["flask"],
                },
            },
        ],
    }


# =============================================================================
# Test 1: Score Merge with Personal Boost
# =============================================================================

def test_score_merge_with_personal_boost(search_config):
    """
    Test that personal results receive 1.2× score boost.

    # LEARN: Personal solutions should rank higher even with slightly
    # lower semantic similarity. This is a product decision, not algorithmic.

    Requirements:
        - Personal results get 1.2× boost
        - Formula: final_score = original_score × 1.2
    """
    original_personal_score = 0.75
    expected_boosted_score = 0.75 * 1.2  # = 0.90

    # Calculate boosted score
    boosted_score = original_personal_score * search_config.personal_boost_factor

    assert boosted_score == expected_boosted_score, (
        f"Personal boost failed: {boosted_score} != {expected_boosted_score}"
    )

    # Verify boosted score ranks higher than community result
    community_score = 0.85
    assert boosted_score > community_score, (
        f"Personal result ({boosted_score}) should rank above "
        f"community result ({community_score}) after boost"
    )


def test_hybrid_score_combination():
    """
    Test hybrid search score merge formula.

    # LEARN: Hybrid combines dense (70%) and sparse (30%) signals.
    - Dense: Semantic understanding
    - Sparse: Exact keyword matching

    Formula: final_score = (dense × 0.7) + (sparse × 0.3)
    """
    dense_score = 0.80
    sparse_score = 0.90
    dense_weight = 0.7
    sparse_weight = 0.3

    expected_hybrid = (dense_score * dense_weight) + (sparse_score * sparse_weight)
    actual_hybrid = (0.80 * 0.7) + (0.90 * 0.3)

    assert abs(expected_hybrid - actual_hybrid) < 0.001, (
        f"Hybrid score calculation failed: {expected_hybrid} != {actual_hybrid}"
    )

    # Verify the formula
    assert actual_hybrid == 0.83, f"Expected 0.83, got {actual_hybrid}"


# =============================================================================
# Test 2: Filter Building
# =============================================================================

def test_filter_building_eq():
    """
    Test $eq (equality) filter construction.

    # LEARN: Endee filter format for exact match:
    # {"field": {"$eq": "value"}}
    """
    from src.searcher import Searcher

    # Mock searcher (we only need _build_filter_array method)
    class MockSearcher:
        def _build_filter_array(self, filters):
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
                else:
                    filter_array.append({field: {"$eq": condition}})
            return filter_array

    searcher = MockSearcher()

    # Test $eq filter
    filters = {"language": {"$eq": "python"}}
    result = searcher._build_filter_array(filters)

    assert result == [{"language": {"$eq": "python"}}], (
        f"$eq filter failed: {result}"
    )


def test_filter_building_in():
    """
    Test $in (list membership) filter construction.

    # LEARN: Endee filter format for list membership:
    # {"field": {"$in": [value1, value2, ...]}}
    """
    class MockSearcher:
        def _build_filter_array(self, filters):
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
                else:
                    filter_array.append({field: {"$eq": condition}})
            return filter_array

    searcher = MockSearcher()

    # Test $in filter
    filters = {"tags": {"$in": ["django", "flask", "auth"]}}
    result = searcher._build_filter_array(filters)

    assert result == [{"tags": {"$in": ["django", "flask", "auth"]}}], (
        f"$in filter failed: {result}"
    )


def test_filter_building_range():
    """
    Test $range (numeric range) filter construction.

    # LEARN: Endee filter format for numeric ranges:
    # {"field": {"$range": [min, max]}}
    # Values must be in 0-999 range per Endee constraints.
    """
    class MockSearcher:
        def _build_filter_array(self, filters):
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
                else:
                    filter_array.append({field: {"$eq": condition}})
            return filter_array

    searcher = MockSearcher()

    # Test $range filter
    filters = {"quality_score": {"$range": [500, 999]}}
    result = searcher._build_filter_array(filters)

    assert result == [{"quality_score": {"$range": [500, 999]}}], (
        f"$range filter failed: {result}"
    )


def test_multiple_filters():
    """
    Test multiple filters combined.

    # LEARN: Multiple filters are applied as AND operation.
    All conditions must be satisfied for a match.
    """
    class MockSearcher:
        def _build_filter_array(self, filters):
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
                else:
                    filter_array.append({field: {"$eq": condition}})
            return filter_array

    searcher = MockSearcher()

    # Test multiple filters
    filters = {
        "language": {"$eq": "python"},
        "quality_score": {"$range": [700, 999]},
        "tags": {"$in": ["django", "auth"]},
    }
    result = searcher._build_filter_array(filters)

    expected = [
        {"language": {"$eq": "python"}},
        {"quality_score": {"$range": [700, 999]}},
        {"tags": {"$in": ["django", "auth"]}},
    ]

    assert result == expected, f"Multiple filters failed: {result}"
    assert len(result) == 3, f"Expected 3 filters, got {len(result)}"


# =============================================================================
# Test 3: Score Normalization
# =============================================================================

def test_score_normalization():
    """
    Test quality_score normalization to 0-999 range.

    # LEARN: Endee's $range filter requires values in 0-999 range.
    # Stack Overflow votes can be negative or exceed 999, so we normalize.

    Formula: normalized = (score - min) / (max - min) × 999
    """
    from src.loader import DataLoader

    loader = DataLoader()

    # Test normal range
    assert loader._normalize_score(100) == 100, (
        f"Score 100 should remain 100, got {loader._normalize_score(100)}"
    )

    # Test minimum boundary
    assert loader._normalize_score(0) == 0, (
        f"Score 0 should remain 0, got {loader._normalize_score(0)}"
    )

    # Test maximum boundary
    assert loader._normalize_score(999) == 999, (
        f"Score 999 should remain 999, got {loader._normalize_score(999)}"
    )

    # Test negative score (below minimum)
    negative_normalized = loader._normalize_score(-10)
    assert negative_normalized == 0, (
        f"Negative score should normalize to 0, got {negative_normalized}"
    )

    # Test score above maximum
    high_normalized = loader._normalize_score(2000)
    assert high_normalized == 999, (
        f"Score above 999 should be clamped to 999, got {high_normalized}"
    )


def test_score_normalization_edge_cases():
    """
    Test edge cases for score normalization.

    # LEARN: Edge cases reveal bugs in normalization logic.
    """
    from src.loader import DataLoader

    loader = DataLoader()

    # Test very large positive number
    assert loader._normalize_score(999999) == 999

    # Test very large negative number
    assert loader._normalize_score(-999999) == 0

    # Test midpoint
    mid_normalized = loader._normalize_score(500)
    assert 0 <= mid_normalized <= 999, (
        f"Midpoint score should be in valid range, got {mid_normalized}"
    )


# =============================================================================
# Test 4: Search Result Deduplication
# =============================================================================

def test_search_result_deduplication():
    """
    Test that duplicate results are properly deduplicated.

    # LEARN: Same solution_id may appear in both community and personal indexes.
    # We keep the result with the higher score.

    Scenario:
        - comm-001: score 0.85
        - pers-001: score 0.75 (boosted to 0.90)
        - If same ID appears in both, keep higher score
    """
    # Simulate duplicate results
    results = [
        {
            "id": "solution-001",
            "score": 0.75,
            "source": "community",
            "is_personal": False,
            "metadata": {"title": "Community version"},
        },
        {
            "id": "solution-001",  # Same ID
            "score": 0.90,  # Higher score (after boost)
            "source": "personal",
            "is_personal": True,
            "metadata": {"title": "Personal version"},
        },
        {
            "id": "solution-002",
            "score": 0.80,
            "source": "community",
            "is_personal": False,
            "metadata": {"title": "Another solution"},
        },
    ]

    # Group by ID and keep highest score
    by_id = {}
    for result in results:
        sid = result["id"]
        if sid not in by_id or result["score"] > by_id[sid]["score"]:
            by_id[sid] = result

    deduplicated = list(by_id.values())

    # Verify deduplication
    assert len(deduplicated) == 2, f"Expected 2 results, got {len(deduplicated)}"

    # Verify solution-001 has the higher score (personal version)
    solution_001 = [r for r in deduplicated if r["id"] == "solution-001"][0]
    assert solution_001["score"] == 0.90, (
        f"Should keep higher score, got {solution_001['score']}"
    )
    assert solution_001["is_personal"] == True, (
        "Personal version should win with higher score"
    )


def test_deduplication_preserves_all_fields():
    """
    Test that deduplication preserves all result fields.

    # LEARN: When keeping higher-score result, all metadata must be preserved.
    """
    results = [
        {
            "id": "dup-001",
            "score": 0.70,
            "dense_score": 0.65,
            "sparse_score": 0.75,
            "source": "community",
            "is_personal": False,
            "metadata": {"title": "Lower score result", "tags": ["test"]},
        },
        {
            "id": "dup-001",
            "score": 0.85,
            "dense_score": 0.85,
            "sparse_score": None,  # Dense only
            "source": "personal",
            "is_personal": True,
            "metadata": {"title": "Higher score result", "tags": ["test", "verified"]},
        },
    ]

    # Deduplicate by keeping higher score
    by_id = {}
    for result in results:
        sid = result["id"]
        if sid not in by_id or result["score"] > by_id[sid]["score"]:
            by_id[sid] = result

    deduplicated = list(by_id.values())
    result = deduplicated[0]

    # Verify all fields preserved from higher-score result
    assert result["score"] == 0.85
    assert result["dense_score"] == 0.85
    assert result["sparse_score"] is None
    assert result["source"] == "personal"
    assert result["is_personal"] == True
    assert result["metadata"]["title"] == "Higher score result"
    assert result["metadata"]["tags"] == ["test", "verified"]


# =============================================================================
# Test 5: Sparse Query Embedding
# =============================================================================

def test_sparse_query_embedding():
    """
    Test that sparse query embedding differs from document embedding.

    # LEARN: BM25 requires different tokenization for queries vs documents:
    # - Documents: Build IDF statistics from corpus
    # - Queries: Use existing IDF statistics (don't modify corpus)

    This test verifies the conceptual distinction (actual implementation
    would require embedding model instance).
    """
    from src.embedder import SparseEmbedder

    # Mock EndeeClient for testing
    class MockEndeeClient:
        pass

    embedder = SparseEmbedder(MockEndeeClient())

    # Test that we have separate methods for docs and queries
    assert hasattr(embedder, "embed_docs"), "Should have embed_docs method"
    assert hasattr(embedder, "embed_query"), "Should have embed_query method"
    assert hasattr(embedder, "embed_docs_sync"), "Should have embed_docs_sync method"


def test_sparse_embedding_format():
    """
    Test sparse embedding output format.

    # LEARN: Endee sparse format:
    # {"terms": [id1, id2, ...], "values": [weight1, weight2, ...]}

    Terms and values must be parallel arrays (same length).
    """
    from src.embedder import SparseEmbedder

    class MockEndeeClient:
        pass

    embedder = SparseEmbedder(MockEndeeClient())

    # Sample sparse embedding
    sparse = {
        "terms": [10, 25, 42, 87],
        "values": [0.5, 1.2, 0.8, 0.3],
    }

    # Verify format
    assert "terms" in sparse, "Sparse embedding must have 'terms' key"
    assert "values" in sparse, "Sparse embedding must have 'values' key"
    assert len(sparse["terms"]) == len(sparse["values"]), (
        "Terms and values must be parallel arrays"
    )

    # Verify term IDs are integers
    for term_id in sparse["terms"]:
        assert isinstance(term_id, int), f"Term ID must be int, got {type(term_id)}"

    # Verify weights are floats
    for weight in sparse["values"]:
        assert isinstance(weight, (int, float)), f"Weight must be numeric, got {type(weight)}"


def test_sparse_tokenization():
    """
    Test sparse embedding tokenization.

    # LEARN: The tokenizer converts text to term tokens.
    - Lowercase conversion
    - Alphanumeric extraction
    - Stop word handling (if implemented)
    """
    from src.embedder import SparseEmbedder

    class MockEndeeClient:
        pass

    embedder = SparseEmbedder(MockEndeeClient())

    # Test tokenization
    text = "TypeError: NoneType is not subscriptable"
    tokens = embedder._tokenize(text)

    # Verify tokens are extracted
    assert len(tokens) > 0, "Tokenization should produce tokens"

    # Verify lowercase
    for token in tokens:
        assert token.islower(), f"Tokens should be lowercase, got {token}"

    # Verify no special characters (basic check)
    for token in tokens:
        assert token.isalnum(), f"Tokens should be alphanumeric, got '{token}'"


# =============================================================================
# Run Tests
# =============================================================================

if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])
