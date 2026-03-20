"""
Data Loader Module

Loads Stack Overflow Q&A data from HuggingFace and prepares it for indexing.

# LEARN: HuggingFace datasets library provides efficient streaming access
# to large datasets without downloading the entire file first.
"""

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from src.config import DataConfig

logger = logging.getLogger(__name__)


@dataclass
class Solution:
    """
    Represents a developer solution (Q&A pair).

    Attributes:
        id: Unique identifier
        title: Question title
        body: Combined question and answer body
        tags: List of tags (e.g., ["python", "django"])
        language: Extracted programming language
        quality_score: Normalized 0-999 score
        source: "stackoverflow" or "personal"
        url: Source URL (for Stack Overflow)
        is_verified: Whether solution is verified (personal vault)
        saved_at: ISO timestamp when saved (personal vault)
    """

    id: str
    title: str
    body: str
    tags: list[str]
    language: str
    quality_score: int
    source: str
    url: str | None
    is_verified: bool = True
    saved_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "title": self.title,
            "body": self.body,
            "tags": self.tags,
            "language": self.language,
            "quality_score": self.quality_score,
            "source": self.source,
            "url": self.url,
            "is_verified": self.is_verified,
            "saved_at": self.saved_at,
        }

    def to_endee_vector(
        self,
        dense_embedding: list[float] | None = None,
        sparse_indices: list[int] | None = None,
        sparse_values: list[float] | None = None,
    ) -> dict[str, Any]:
        """
        Convert to Endee vector format.

        Args:
            dense_embedding: Pre-computed dense embedding (optional)
            sparse_indices: BM25 term IDs (optional)
            sparse_values: BM25 weights (optional)

        Returns:
            Dictionary in Endee insert format

        # LEARN: Endee insert format (from C++ source):
        # - id: str
        # - vector: list[float] (dense embedding)
        # - sparse_indices: list[int] (BM25 term IDs, optional)
        # - sparse_values: list[float] (BM25 weights, optional)
        # - metadata: dict with filterable fields
        """
        vector = {
            "id": self.id,
            "metadata": {
                "title": self.title,
                "body": self.body,
                "tags": self.tags,
                "language": self.language,
                "quality_score": self.quality_score,
                "source": self.source,
                "url": self.url,
            },
        }

        if dense_embedding is not None:
            vector["dense_vector"] = dense_embedding

        if sparse_indices is not None and sparse_values is not None:
            vector["sparse_indices"] = sparse_indices
            vector["sparse_values"] = sparse_values

        return vector


class DataLoader:
    """
    Loads Stack Overflow data from HuggingFace.

    # LEARN: The stackexchange dataset on HuggingFace contains
    # questions, answers, votes, and tags from Stack Overflow.
    # We use a subset for demonstration purposes.
    """

    # Common programming languages for extraction
    LANGUAGE_TAGS = {
        "python",
        "javascript",
        "java",
        "c++",
        "c#",
        "ruby",
        "php",
        "swift",
        "go",
        "rust",
        "typescript",
        "sql",
        "html",
        "css",
        "docker",
        "git",
        "linux",
        "react",
        "django",
        "flask",
        "node.js",
        "mongodb",
        "postgresql",
    }

    def __init__(self, config: DataConfig | None = None):
        """
        Initialize the data loader.

        Args:
            config: DataConfig with dataset settings (uses defaults if None)
        """
        if config is None:
            from src.config import config as default_config
            config = default_config.data
        self.config = config

    def load_sample_data(self, path: str | None = None) -> list[Solution]:
        """
        Load handcrafted sample data for demonstration.

        Args:
            path: Path to sample_solutions.json

        Returns:
            List of Solution objects

        # LEARN: This is useful for instant testing without
        # downloading the full HuggingFace dataset.
        """
        if path is None:
            path = "data/sample_solutions.json"

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            solutions = [
                Solution(
                    id=item["id"],
                    title=item["title"],
                    body=item["body"],
                    tags=item["tags"],
                    language=item["language"],
                    quality_score=item["quality_score"],
                    source=item.get("source", "demo"),
                    url=item.get("url"),
                )
                for item in data["solutions"]
            ]

            logger.info(f"Loaded {len(solutions)} sample solutions")
            return solutions

        except FileNotFoundError:
            logger.warning(f"Sample data file not found: {path}")
            return []

    def load_stackoverflow_data(
        self,
        num_samples: int | None = None,
        min_score: int = 5,
    ) -> list[Solution]:
        """
        Load Stack Overflow Q&A data from HuggingFace.

        Args:
            num_samples: Number of samples to load (default from config)
            min_score: Minimum score (votes) for a question to be included

        Returns:
            List of Solution objects

        # LEARN: We filter for high-quality questions (min_score)
        # to ensure the community index has useful solutions.
        """
        if num_samples is None:
            num_samples = self.config.hf_num_samples

        logger.info(f"Loading {num_samples} samples from HuggingFace...")

        try:
            # Load the stackexchange dataset
            from datasets import load_dataset

            dataset = load_dataset(
                self.config.hf_dataset_name,
                self.config.hf_dataset_config,
                split=self.config.hf_dataset_split,
                streaming=True,  # Stream without downloading full file
            )

        except Exception as e:
            logger.warning(f"Failed to load from HuggingFace: {e}")
            logger.info("Loading from local sample data instead...")
            return self.load_sample_data()

        solutions = []
        count = 0

        for item in dataset:
            if count >= num_samples:
                break

            # Filter by score
            score = item.get("score", 0)
            if score < min_score:
                continue

            # Extract solution data
            solution = self._parse_stackoverflow_item(item)
            if solution:
                solutions.append(solution)
                count += 1

            if count % 100 == 0:
                logger.info(f"Loaded {count} solutions...")

        logger.info(f"Successfully loaded {len(solutions)} solutions")
        return solutions

    def _parse_stackoverflow_item(self, item: dict[str, Any]) -> Solution | None:
        """
        Parse a single Stack Overflow item into a Solution.

        Args:
            item: Raw item from HuggingFace dataset

        Returns:
            Solution object or None if parsing fails

        # LEARN: Stack Overflow data structure:
        # - title: Question title
        # - body: Question body (HTML)
        # - tags: List of tags
        # - score: Net votes (upvotes - downvotes)
        # - answers: List of answers
        # - accepted_answer_id: ID of accepted answer
        """
        try:
            # Extract basic fields
            title = item.get("title", "")
            question_body = self._clean_html(item.get("body", ""))

            # Get accepted answer or highest-voted answer
            answers = item.get("answers", [])
            if not answers:
                return None

            # Find accepted answer or highest voted
            accepted_answer_id = item.get("accepted_answer_id")
            best_answer = None

            if accepted_answer_id:
                for ans in answers:
                    if ans.get("answer_id") == accepted_answer_id:
                        best_answer = ans
                        break

            if best_answer is None:
                # Sort by score and get the highest
                answers_sorted = sorted(
                    answers, key=lambda x: x.get("score", 0), reverse=True
                )
                best_answer = answers_sorted[0] if answers_sorted else None

            if best_answer is None:
                return None

            answer_body = self._clean_html(best_answer.get("body", ""))

            # Combine question and answer
            body = f"Question: {question_body}\n\nAnswer: {answer_body}"

            # Extract tags and language
            tags = item.get("tags", [])
            language = self._extract_language(tags)

            # Normalize score to 0-999
            raw_score = item.get("score", 0)
            quality_score = self._normalize_score(raw_score)

            # Create URL
            question_id = item.get("question_id") or item.get("id", "")
            url = f"https://stackoverflow.com/questions/{question_id}"

            # Create solution ID
            solution_id = f"so-{question_id}"

            return Solution(
                id=solution_id,
                title=title,
                body=body,
                tags=tags,
                language=language,
                quality_score=quality_score,
                source="stackoverflow",
                url=url,
            )

        except Exception as e:
            logger.debug(f"Failed to parse item: {e}")
            return None

    def _extract_language(self, tags: list[str]) -> str:
        """
        Extract programming language from tags.

        Args:
            tags: List of tags from Stack Overflow

        Returns:
            Language string or "unknown"

        # LEARN: We check tags against a known list of languages.
        # The first matching tag is considered the primary language.
        """
        if not tags:
            return "unknown"

        tags_lower = [tag.lower() for tag in tags]

        for lang in self.LANGUAGE_TAGS:
            if lang.lower() in tags_lower:
                return lang

        # Check for common variations
        for tag in tags_lower:
            if "python" in tag:
                return "python"
            if "javascript" in tag or "js" in tag:
                return "javascript"
            if "typescript" in tag or "ts" in tag:
                return "typescript"
            if "java" in tag:
                return "java"

        return "unknown"

    def _normalize_score(self, score: int) -> int:
        """
        Normalize Stack Overflow score to 0-999 range.

        Args:
            score: Raw score (can be negative)

        Returns:
            Normalized score in 0-999 range

        # LEARN: Endee's $range filter requires 0-999 range.
        # We use min-max scaling with clipping.
        #
        # Formula: normalized = (score - min) / (max - min) * 999
        """
        # Define practical bounds
        min_score = self.config.quality_score_min
        max_score = self.config.quality_score_max

        # Clip to bounds
        clipped = max(min_score, min(score, max_score))

        # Normalize to 0-999
        normalized = int((clipped - min_score) / (max_score - min_score) * 999)

        return max(0, min(999, normalized))

    def _clean_html(self, html: str) -> str:
        """
        Remove HTML tags from text.

        Args:
            html: HTML string

        Returns:
            Plain text

        # LEARN: Stack Overflow bodies contain HTML.
        # We strip tags but keep the text content.
        """
        # Remove HTML tags
        text = re.sub(r"<[^>]+>", " ", html)
        # Remove code blocks (keep content but remove markers)
        text = re.sub(r"<code>|</code>|<pre>|</pre>", " ", text)
        # Clean up whitespace
        text = re.sub(r"\s+", " ", text)
        return text.strip()


def create_test_queries() -> list[dict[str, Any]]:
    """
    Load test queries for evaluation.

    Returns:
        List of test query dictionaries

    # LEARN: These queries are used to verify the search system
    # returns relevant results across different query types.
    """
    try:
        with open("data/test_queries.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        return data["queries"]
    except FileNotFoundError:
        # Return default test queries
        return [
            {
                "id": "test-001",
                "query": "django authentication not working after migration",
                "type": "mixed",
            },
            {
                "id": "test-002",
                "query": "TypeError NoneType is not subscriptable",
                "type": "exact_error",
            },
            {
                "id": "test-003",
                "query": "how to handle async operations in array map",
                "type": "semantic",
            },
        ]
