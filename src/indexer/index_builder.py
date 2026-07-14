"""
Index Builder — Orchestrates the Full Indexing Pipeline
========================================================

This module ties together all indexer components to build the searchable
fashion image index:

    1. Discover images in the dataset directory
    2. Generate captions using BLIP multi-prompt (captioner.py)
    3. Extract structured attributes from captions (attribute_parser.py)
    4. Compute FashionSigLIP embeddings for each image (embedder.py)
    5. Store everything in ChromaDB (vectors + rich multi-value metadata)

The result is a ChromaDB collection that supports:
    - Dense vector search (cosine similarity on FashionSigLIP embeddings)
    - Metadata filtering (pre-filter by color, clothing type, etc.)
    - Full-text search on captions (as a fallback)
    - Multi-value attribute storage (ALL colors, ALL garments per image)
"""

import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
import numpy as np
from tqdm import tqdm

from src.config import (
    IMAGE_DIR,
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    MAX_IMAGES,
    IMAGE_EXTENSIONS,
    INDEX_CACHE_DIR,
)
from src.indexer.captioner import FashionCaptioner
from src.indexer.embedder import FashionEmbedder
from src.indexer.attribute_parser import AttributeParser

logger = logging.getLogger(__name__)


class IndexBuilder:
    """
    Builds and manages the ChromaDB fashion image index.

    The index stores three types of data per image:
      - Embedding: 768-dim FashionSigLIP vector (for dense retrieval)
      - Document: Full BLIP caption text (for text search fallback)
      - Metadata: Rich multi-value attributes + image path (for filtering & re-ranking)

    Key improvement over v1: metadata now stores ALL detected attributes
    as comma-separated strings, plus color-garment binding pairs. This
    enables compositional matching (e.g., "red tie AND white shirt").

    The builder supports:
      - Incremental indexing (skip already-indexed images)
      - Checkpoint/resume (captions and embeddings cached to disk)
      - Configurable image count limits
    """

    def __init__(self):
        """Initialize index builder with all sub-components."""
        self.captioner = FashionCaptioner()
        self.embedder = FashionEmbedder()
        self.parser = AttributeParser()

        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_PERSIST_DIR)
        )

        logger.info("IndexBuilder initialized")

    def discover_images(
        self, image_dir: Path = IMAGE_DIR, max_images: Optional[int] = MAX_IMAGES
    ) -> List[str]:
        """
        Discover image files in the dataset directory.

        Args:
            image_dir: Directory containing images
            max_images: Maximum number of images to index (None = all)

        Returns:
            Sorted list of absolute image paths
        """
        image_paths = sorted([
            str(p) for p in image_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ])

        if max_images and len(image_paths) > max_images:
            image_paths = image_paths[:max_images]

        logger.info(f"Discovered {len(image_paths)} images in {image_dir}")
        return image_paths

    def build_index(
        self,
        image_paths: Optional[List[str]] = None,
        force_rebuild: bool = False,
    ) -> chromadb.Collection:
        """
        Build the complete fashion image index.

        This is the main entry point for Part A (the Indexer). It:
          1. Discovers images
          2. Generates multi-prompt captions (with caching)
          3. Computes embeddings (with caching)
          4. Parses rich multi-value attributes from captions
          5. Stores everything in ChromaDB

        Args:
            image_paths: Explicit list of image paths (or None to auto-discover)
            force_rebuild: If True, delete existing index and rebuild from scratch

        Returns:
            The populated ChromaDB collection
        """
        # Step 0: Discover images
        if image_paths is None:
            image_paths = self.discover_images()

        n_images = len(image_paths)
        logger.info(f"Building index for {n_images} images")

        # Step 1: Handle existing collection
        if force_rebuild:
            try:
                self.chroma_client.delete_collection(COLLECTION_NAME)
                logger.info("Deleted existing collection (force_rebuild=True)")
            except Exception:
                pass

        collection = self.chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # Use cosine similarity
        )

        # Check which images are already indexed
        existing_ids = set(collection.get()["ids"]) if collection.count() > 0 else set()
        new_paths = [
            p for p in image_paths
            if Path(p).name not in existing_ids
        ]

        if not new_paths:
            logger.info(f"Index already complete ({collection.count()} images)")
            return collection

        logger.info(
            f"Indexing {len(new_paths)} new images "
            f"({len(existing_ids)} already indexed)"
        )

        # Step 2: Generate captions (multi-prompt)
        logger.info("Step 1/3: Generating multi-prompt captions...")
        captions = self.captioner.caption_batch(new_paths)

        # Step 3: Compute embeddings
        logger.info("Step 2/3: Computing embeddings...")
        embeddings = self.embedder.embed_images(new_paths)

        # Step 4: Parse rich attributes and store in ChromaDB
        logger.info("Step 3/3: Parsing attributes and storing in ChromaDB...")
        self._store_in_chromadb(collection, new_paths, captions, embeddings)

        logger.info(
            f"Index build complete! Total images: {collection.count()}"
        )
        return collection

    def _store_in_chromadb(
        self,
        collection: chromadb.Collection,
        image_paths: List[str],
        captions: Dict[str, str],
        embeddings: np.ndarray,
    ):
        """
        Store images with their embeddings, captions, and RICH metadata in ChromaDB.

        Uses parse_to_rich() to store ALL detected attributes as comma-separated
        strings, plus color-garment binding pairs. This enables compositional
        matching that was impossible with the old single-value schema.

        ChromaDB has a batch size limit, so we add in chunks of 100.

        Args:
            collection: Target ChromaDB collection
            image_paths: List of image paths
            captions: Dict mapping filename → caption
            embeddings: Numpy array of shape (N, 768)
        """
        batch_size = 100

        # Track metadata coverage statistics
        total = 0
        color_found = 0
        clothing_found = 0
        env_found = 0
        pairs_found = 0

        for i in tqdm(
            range(0, len(image_paths), batch_size),
            desc="Storing in ChromaDB",
        ):
            batch_paths = image_paths[i : i + batch_size]
            batch_embeddings = embeddings[i : i + batch_size]

            ids = []
            documents = []
            metadatas = []
            emb_list = []

            for j, path in enumerate(batch_paths):
                filename = Path(path).name
                caption = captions.get(filename, "")

                # Parse RICH multi-value attributes from caption
                rich_attrs = self.parser.parse_to_rich(caption)

                ids.append(filename)
                documents.append(caption)
                metadatas.append({
                    "image_path": str(path),
                    "caption": caption,
                    # Primary values (for filtering)
                    "color": rich_attrs["color"],
                    "clothing_type": rich_attrs["clothing_type"],
                    "environment": rich_attrs["environment"],
                    "style": rich_attrs["style"],
                    # Multi-value fields (for re-ranking)
                    "all_colors": rich_attrs["all_colors"],
                    "all_clothing_types": rich_attrs["all_clothing_types"],
                    "all_environments": rich_attrs["all_environments"],
                    "all_styles": rich_attrs["all_styles"],
                    "all_poses": rich_attrs["all_poses"],
                    # Color-garment binding
                    "color_garment_pairs": rich_attrs["color_garment_pairs"],
                })
                emb_list.append(batch_embeddings[j].tolist())

                # Track coverage
                total += 1
                if rich_attrs["color"] != "unknown":
                    color_found += 1
                if rich_attrs["clothing_type"] != "unknown":
                    clothing_found += 1
                if rich_attrs["environment"] != "unknown":
                    env_found += 1
                if rich_attrs["color_garment_pairs"] != "unknown":
                    pairs_found += 1

            collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=emb_list,
            )

        if total > 0:
            logger.info(
                f"Metadata coverage: color={color_found/total:.0%}, "
                f"clothing={clothing_found/total:.0%}, "
                f"environment={env_found/total:.0%}, "
                f"pairs={pairs_found/total:.0%}"
            )

    def get_collection(self) -> chromadb.Collection:
        """
        Get the existing ChromaDB collection (without rebuilding).

        Returns:
            The ChromaDB collection

        Raises:
            ValueError: If no index exists yet
        """
        try:
            collection = self.chroma_client.get_collection(
                name=COLLECTION_NAME,
            )
            if collection.count() == 0:
                raise ValueError("Collection exists but is empty")
            return collection
        except Exception as e:
            raise ValueError(
                f"No index found. Run the indexer first. Error: {e}"
            )

    def get_index_stats(self) -> Dict:
        """
        Get statistics about the current index.

        Returns:
            Dictionary with index statistics
        """
        try:
            collection = self.chroma_client.get_collection(name=COLLECTION_NAME)
            count = collection.count()

            # Sample some metadata to get attribute distribution
            if count > 0:
                sample_size = min(count, 200)
                sample = collection.get(limit=sample_size, include=["metadatas"])

                colors = [m.get("color", "unknown") for m in sample["metadatas"]]
                clothing = [m.get("clothing_type", "unknown") for m in sample["metadatas"]]
                environments = [m.get("environment", "unknown") for m in sample["metadatas"]]

                # Coverage stats
                color_coverage = sum(1 for c in colors if c != "unknown") / len(colors)
                clothing_coverage = sum(1 for c in clothing if c != "unknown") / len(clothing)
                env_coverage = sum(1 for e in environments if e != "unknown") / len(environments)

                return {
                    "total_images": count,
                    "metadata_coverage": {
                        "color": f"{color_coverage:.0%}",
                        "clothing_type": f"{clothing_coverage:.0%}",
                        "environment": f"{env_coverage:.0%}",
                    },
                    "sample_color_distribution": _count_values(colors),
                    "sample_clothing_distribution": _count_values(clothing),
                    "sample_environment_distribution": _count_values(environments),
                }
            return {"total_images": 0}
        except Exception:
            return {"total_images": 0, "status": "no index found"}


def _count_values(values: List[str]) -> Dict[str, int]:
    """Count occurrences of each value in a list."""
    counts: Dict[str, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    return dict(sorted(counts.items(), key=lambda x: -x[1]))


if __name__ == "__main__":
    """Build the index from scratch."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    from src.config import print_config
    print_config()

    builder = IndexBuilder()
    collection = builder.build_index()

    stats = builder.get_index_stats()
    print(f"\nIndex Statistics:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
