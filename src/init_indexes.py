"""
DevVault Index Initialization Script

Creates both Endee indexes and loads sample data.

# LEARN: This script must be run BEFORE starting the API:
# 1. Creates community_knowledge index (hybrid, INT8, BM25)
# 2. Creates personal_vault index (dense, FLOAT32)
# 3. Loads sample solutions with embeddings

Usage:
    python -m src.init_indexes
"""

import asyncio
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


async def create_indexes():
    """
    Create both Endee indexes with their specific configurations.

    # LEARN: Two different index types for different use cases:
    # - community_knowledge: Hybrid (dense + BM25), INT8 for speed
    # - personal_vault: Dense only, FLOAT32 for accuracy

    Returns:
        True if successful, False otherwise
    """
    from src.config import config
    from src.endee_client import EndeeClient

    logger.info("🚀 Initializing DevVault indexes...")
    logger.info(f"   Endee URL: {config.endee.url}")
    logger.info(f"   Community index: {config.endee.community_index_name}")
    logger.info(f"   Personal index: {config.endee.personal_index_name}")

    async with EndeeClient(config.endee) as client:
        # Check Endee connectivity
        logger.info("\n📡 Checking Endee connectivity...")
        if not await client.health_check():
            logger.error("❌ Cannot connect to Endee. Is it running?")
            logger.error("   Start with: docker compose up -d")
            return False
        logger.info("✅ Endee is running")

        # List existing indexes
        logger.info("\n📋 Checking existing indexes...")
        try:
            existing = await client.list_indexes()
            existing_names = [idx.get("name", "") for idx in existing]
            logger.info(f"   Existing: {existing_names if existing_names else 'None'}")
        except Exception as e:
            logger.warning(f"   Could not list indexes: {e}")
            existing_names = []

        # Create community_knowledge index
        if config.endee.community_index_name in existing_names:
            logger.info(f"   ⚠️  {config.endee.community_index_name} already exists")
            logger.info(f"       Skipping creation (delete and re-run to recreate)")
        else:
            logger.info(f"\n🏗️  Creating {config.endee.community_index_name} index...")
            logger.info("   Type: Hybrid (Dense + BM25)")
            logger.info("   Precision: INT8 (speed)")
            logger.info("   Sparse Model: endee_bm25")
            logger.info("   Dimension: 384")
            logger.info("   Distance: cosine")

            try:
                await client.create_community_index()
                logger.info(f"✅ {config.endee.community_index_name} created")
            except Exception as e:
                logger.error(f"❌ Failed to create community index: {e}")
                return False

        # Create personal_vault index
        if config.endee.personal_index_name in existing_names:
            logger.info(f"   ⚠️  {config.endee.personal_index_name} already exists")
            logger.info(f"       Skipping creation (delete and re-run to recreate)")
        else:
            logger.info(f"\n🏗️  Creating {config.endee.personal_index_name} index...")
            logger.info("   Type: Dense only")
            logger.info("   Precision: FLOAT32 (accuracy)")
            logger.info("   Dimension: 384")
            logger.info("   Distance: cosine")
            logger.info("   filter_boost: 30% (for selective queries)")

            try:
                await client.create_personal_index()
                logger.info(f"✅ {config.endee.personal_index_name} created")
            except Exception as e:
                logger.error(f"❌ Failed to create personal index: {e}")
                return False

    return True


async def load_sample_data():
    """
    Load sample solutions and insert into community index.

    # LEARN: Sample data serves two purposes:
    # 1. Instant demo capability without downloading HuggingFace dataset
    # 2. Test data for verifying the search system works

    Returns:
        Number of vectors inserted
    """
    from src.config import config
    from src.embedder import DenseEmbedder
    from src.endee_client import EndeeClient
    from src.loader import DataLoader, Solution

    logger.info("\n📦 Loading sample solutions...")

    # Load sample data from JSON
    loader = DataLoader()
    solutions = loader.load_sample_data()

    if not solutions:
        logger.warning("⚠️  No sample data found in data/sample_solutions.json")
        logger.warning("   Creating minimal test data...")

        # Create minimal fallback solutions
        from src.loader import Solution

        solutions = [
            Solution(
                id="demo-001",
                title="Django Authentication Error",
                body="After running migrate, authentication stopped working. Solution: Add django.contrib.auth back to INSTALLED_APPS.",
                tags=["python", "django", "authentication"],
                language="python",
                quality_score=850,
                source="demo",
                url=None,
            ),
            Solution(
                id="demo-002",
                title="TypeError NoneType is not subscriptable",
                body="Error occurs when accessing data['key'] but data is None. Solution: Check if data is not None before accessing.",
                tags=["python", "error-handling"],
                language="python",
                quality_score=900,
                source="demo",
                url=None,
            ),
        ]

    logger.info(f"   Loaded {len(solutions)} sample solutions")

    # Initialize dense embedder
    logger.info("\n🔤 Loading dense embedding model...")
    logger.info(f"   Model: {config.embedding.dense_model_name}")
    logger.info(f"   Dimension: {config.embedding.dense_dimension}")

    dense_embedder = DenseEmbedder(config.embedding)
    dense_embedder.load()
    logger.info("✅ Dense model loaded")

    # Generate embeddings
    logger.info("\n📊 Generating dense embeddings...")
    texts = [f"{s.title} {s.body}" for s in solutions]
    dense_embeddings = dense_embedder.embed(texts)
    logger.info(f"✅ Generated {len(dense_embeddings)} embeddings")

    # Generate sparse embeddings (BM25)
    logger.info("\n📝 Generating sparse embeddings (BM25)...")

    # Build sparse vocabulary from all documents
    from src.embedder import SparseEmbedder

    async with EndeeClient(config.endee) as client:
        sparse_embedder = SparseEmbedder(client)

        # Sync sparse embedding for initial data load
        sparse_embeddings = sparse_embedder.embed_docs_sync(texts)
        logger.info(f"✅ Generated {len(sparse_embeddings)} sparse embeddings")

        # Prepare vectors for insertion
        logger.info("\n📥 Preparing vectors for insertion...")

        vectors_to_insert = []
        for i, solution in enumerate(solutions):
            vector_data = {
                "id": solution.id,
                "dense_vector": dense_embeddings[i],
                "sparse_vector": sparse_embeddings[i],
                "metadata": {
                    "title": solution.title,
                    "body": solution.body,
                    "tags": solution.tags,
                    "language": solution.language,
                    "quality_score": solution.quality_score,
                    "source": solution.source,
                    "url": solution.url,
                },
            }
            vectors_to_insert.append(vector_data)

        # Insert into community index
        logger.info(f"\n💾 Inserting {len(vectors_to_insert)} vectors into {config.endee.community_index_name}...")

        try:
            result = await client.insert_community(vectors_to_insert)
            inserted_count = result.get("inserted_count", len(vectors_to_insert))
            logger.info(f"✅ Inserted {inserted_count} vectors")

            # Store metadata about the load
            metadata = {
                "loaded_at": datetime.now().isoformat(),
                "vector_count": inserted_count,
                "index_name": config.endee.community_index_name,
            }

            metadata_path = Path("data/index_metadata.json")
            metadata_path.parent.mkdir(exist_ok=True)
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)
            logger.info(f"📄 Metadata saved to {metadata_path}")

            return inserted_count

        except Exception as e:
            logger.error(f"❌ Failed to insert vectors: {e}")
            logger.error(f"   This might mean the index doesn't exist or has wrong configuration")
            logger.error(f"   Try deleting indexes and running this script again")
            return 0


async def verify_indexes():
    """
    Verify indexes are working by running a test search.

    # LEARN: Always verify after setup - catches configuration issues early.

    Returns:
        True if verification passed, False otherwise
    """
    from src.config import config
    from src.embedder import DenseEmbedder, HybridEmbedder
    from src.endee_client import EndeeClient
    from src.searcher import Searcher

    logger.info("\n🔍 Verifying indexes with test search...")

    try:
        async with EndeeClient(config.endee) as client:
            # Initialize embedder
            hybrid = HybridEmbedder(config.embedding, client)
            hybrid.load_dense_model()

            # Initialize searcher
            searcher = Searcher(client, hybrid, config)

            # Run test search
            test_query = "django authentication error"
            logger.info(f"   Query: '{test_query}'")

            results = await searcher.search(test_query, limit=5)

            logger.info(f"✅ Search returned {len(results)} results")

            if results:
                logger.info("   Top results:")
                for i, r in enumerate(results[:3], 1):
                    title = r.get("metadata", {}).get("title", "No title")[:50]
                    score = r.get("score", 0)
                    logger.info(f"      {i}. {title}... (score: {score:.3f})")

            return True

    except Exception as e:
        logger.error(f"❌ Verification failed: {e}")
        return False


async def main():
    """
    Main initialization flow.

    # LEARN: Sequential execution ensures dependencies are met:
    # 1. Create indexes (must exist before insertion)
    # 2. Load data (requires indexes to exist)
    # 3. Verify (confirms everything works)
    """
    start_time = datetime.now()

    logger.info("=" * 60)
    logger.info("  DevVault Index Initialization")
    logger.info("=" * 60)

    # Step 1: Create indexes
    indexes_created = await create_indexes()

    if not indexes_created:
        logger.error("\n❌ Index creation failed. Exiting.")
        sys.exit(1)

    # Step 2: Load sample data
    inserted_count = await load_sample_data()

    if inserted_count == 0:
        logger.warning("\n⚠️  No data was loaded. Indexes are empty.")
    else:
        logger.info(f"\n✅ Loaded {inserted_count} sample solutions")

    # Step 3: Verify
    verified = await verify_indexes()

    elapsed = (datetime.now() - start_time).total_seconds()

    logger.info("\n" + "=" * 60)
    if verified:
        logger.info("🎉 Initialization complete!")
        logger.info(f"   ✅ Both indexes created")
        logger.info(f"   ✅ {inserted_count} sample solutions loaded")
        logger.info(f"   ✅ Search verification passed")
        logger.info(f"\n   Next steps:")
        logger.info(f"      1. Start API:    python -m src.api")
        logger.info(f"      2. Start dashboard: streamlit run app/dashboard.py")
        logger.info(f"      3. Open: http://localhost:8501")
    else:
        logger.warning("⚠️  Initialization completed with warnings")
        logger.warning("    Check logs above for details")

    logger.info(f"\n   Time elapsed: {elapsed:.1f}s")
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("\n\n⚠️  Initialization interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"\n❌ Unexpected error: {e}", exc_info=True)
        sys.exit(1)
