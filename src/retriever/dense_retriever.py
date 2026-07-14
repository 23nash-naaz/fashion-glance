"""
Dense Retriever — Stage 1: Approximate Nearest Neighbor Search
================================================================

Performs the initial candidate retrieval using ChromaDB's built-in HNSW
index. This stage prioritizes recall (finding all potentially relevant
images) over precision (exact matching).

The dense retriever:
  1. Encodes the query text with FashionSigLIP (with query expansion)
  2. Queries ChromaDB for the top-K nearest neighbors by cosine similarity
  3. Optionally applies metadata pre-filters to narrow the search space

The output candidates are then passed to the re-ranker (Stage 2) for
compositional scoring.
"""

import logging
from typing import Dict, List, Optional, Tuple

import chromadb
import numpy as np

from src.config import DENSE_RETRIEVAL_K, CHROMA_PERSIST_DIR, COLLECTION_NAME
from src.indexer.embedder import FashionEmbedder

logger = logging.getLogger(__name__)


class DenseRetriever:
    """
    Stage 1 retriever using FashionSigLIP embeddings + ChromaDB.

    This retriever performs approximate nearest neighbor (ANN) search
    in the FashionSigLIP embedding space. ChromaDB uses HNSW internally,
    giving us sub-linear search time even with millions of images.

    Supports query expansion: the query is encoded with synonym variants
    for more robust retrieval.

    Attributes:
        embedder: FashionSigLIP model for encoding queries
        collection: ChromaDB collection containing the index
    """

    def __init__(
        self,
        embedder: Optional[FashionEmbedder] = None,
        collection: Optional[chromadb.Collection] = None,
    ):
        """
        Initialize the dense retriever.

        Args:
            embedder: Pre-loaded FashionSigLIP embedder (shared with re-ranker)
            collection: Pre-loaded ChromaDB collection
        """
        self.embedder = embedder or FashionEmbedder()

        if collection is not None:
            self.collection = collection
        else:
            client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
            self.collection = client.get_collection(name=COLLECTION_NAME)

        logger.info(
            f"DenseRetriever initialized (index size: {self.collection.count()})"
        )

    def retrieve(
        self,
        query: str,
        top_k: int = DENSE_RETRIEVAL_K,
        metadata_filter: Optional[Dict] = None,
        use_expansion: bool = True,
    ) -> List[Dict]:
        """
        Retrieve the top-K candidate images for a text query.

        Uses query expansion by default to encode synonym variants and
        average embeddings for more robust retrieval.

        Args:
            query: Natural language search query
            top_k: Number of candidates to retrieve
            metadata_filter: Optional ChromaDB where-clause for pre-filtering
            use_expansion: Whether to use query expansion

        Returns:
            List of candidate dictionaries, each containing:
              - id: Image filename
              - distance: Cosine distance (lower = more similar)
              - dense_score: Cosine similarity (higher = more similar)
              - metadata: Structured attributes from the index
              - caption: BLIP-generated caption
        """
        # Encode query text (with or without expansion)
        if use_expansion:
            query_embedding = self.embedder.embed_text_expanded(query)
        else:
            query_embedding = self.embedder.embed_text(query)

        # Build ChromaDB query
        n_results = min(top_k, self.collection.count())
        query_params = {
            "query_embeddings": query_embedding.tolist(),
            "n_results": n_results,
            "include": ["distances", "metadatas", "documents", "embeddings"],
        }

        if metadata_filter:
            query_params["where"] = metadata_filter

        # Execute ANN search
        try:
            results = self.collection.query(**query_params)
        except Exception as e:
            logger.warning(f"Filtered query failed ({e}), falling back to unfiltered")
            query_params.pop("where", None)
            results = self.collection.query(**query_params)

        # Format results
        candidates = []
        for i in range(len(results["ids"][0])):
            distance = results["distances"][0][i]
            # ChromaDB cosine distance = 1 - cosine_similarity
            similarity = 1.0 - distance

            candidates.append({
                "id": results["ids"][0][i],
                "distance": distance,
                "dense_score": similarity,
                "metadata": results["metadatas"][0][i],
                "caption": results["documents"][0][i],
                "embedding": (
                    results["embeddings"][0][i]
                    if results["embeddings"] is not None
                    else None
                ),
            })

        logger.debug(
            f"Retrieved {len(candidates)} candidates for '{query}' "
            f"(score range: {candidates[0]['dense_score']:.4f} - "
            f"{candidates[-1]['dense_score']:.4f})"
            if candidates else f"No candidates found for '{query}'"
        )

        return candidates

    def retrieve_with_filter(
        self,
        query: str,
        decomposition: Dict,
        top_k: int = DENSE_RETRIEVAL_K,
    ) -> List[Dict]:
        """
        Retrieve candidates with intelligent metadata pre-filtering.

        Uses the query decomposition to construct metadata filters that
        narrow the search space. Falls back to unfiltered search if
        filtered results are too few.

        For compositional queries (multiple clothing types), we do NOT
        filter — filtering on a single type would exclude images with
        the other type.

        Args:
            query: Natural language search query
            decomposition: Output from QueryDecomposer.decompose()
            top_k: Number of candidates to retrieve

        Returns:
            List of candidate dictionaries (same format as retrieve())
        """
        # For compositional queries, skip filtering — we need ALL types
        if decomposition.get("has_composition"):
            return self.retrieve(query, top_k=top_k, use_expansion=True)

        # Try filtered retrieval for single-attribute queries
        filter_candidates = None

        if decomposition.get("clothing_types") and len(decomposition["clothing_types"]) == 1:
            metadata_filter = {
                "clothing_type": decomposition["clothing_types"][0]
            }
            filter_candidates = self.retrieve(
                query, top_k=top_k, metadata_filter=metadata_filter,
                use_expansion=True,
            )

        # If filtering yielded too few results, fall back to unfiltered
        if not filter_candidates or len(filter_candidates) < top_k // 4:
            logger.debug("Filtered results insufficient, falling back to unfiltered")
            return self.retrieve(query, top_k=top_k, use_expansion=True)

        return filter_candidates


if __name__ == "__main__":
    """Demo: retrieve candidates for evaluation queries."""
    logging.basicConfig(level=logging.INFO)
    from src.config import EVAL_QUERIES

    retriever = DenseRetriever()

    for eq in EVAL_QUERIES[:2]:  # Just test first 2 queries
        print(f"\n{'='*60}")
        print(f"Query: \"{eq['query']}\"")
        candidates = retriever.retrieve(eq["query"], top_k=5)
        for i, c in enumerate(candidates):
            print(f"  {i+1}. {c['id']} (score: {c['dense_score']:.4f})")
            print(f"     Caption: {c['caption'][:80]}...")
            print(f"     Attrs: color={c['metadata']['color']}, "
                  f"type={c['metadata']['clothing_type']}, "
                  f"env={c['metadata']['environment']}")
