"""
Search Engine — Unified Retrieval API
======================================

Provides a clean, high-level API for text-to-image fashion search.
Internally orchestrates the two-stage retrieval pipeline:

  Stage 1: Dense retrieval (FashionSigLIP + ChromaDB)
           → Retrieve 100 candidates by cosine similarity with query expansion

  Stage 2: Compositional re-ranking (multi-signal scoring)
           → Score candidates using decomposed sub-queries, multi-value
             metadata matching, color-garment binding verification,
             caption text similarity, and score normalization

The search engine also supports a "vanilla" mode (no re-ranking) for
ablation comparison.
"""

import logging
import time
from typing import Dict, List, Optional

import chromadb

from src.config import (
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    DENSE_RETRIEVAL_K,
    FINAL_TOP_K,
)
from src.indexer.embedder import FashionEmbedder
from src.retriever.dense_retriever import DenseRetriever
from src.retriever.query_decomposer import QueryDecomposer
from src.retriever.reranker import CompositionalReranker

logger = logging.getLogger(__name__)


class SearchEngine:
    """
    High-level search API wrapping the two-stage retrieval pipeline.

    Shares model instances across stages for efficiency:
      - FashionEmbedder is shared between DenseRetriever and Reranker
      - ChromaDB collection is shared between Retriever and Index

    Supports two modes:
      1. Full pipeline (default): Dense retrieval → Compositional re-ranking
      2. Vanilla mode: Dense retrieval only (for ablation comparison)

    Attributes:
        embedder: Shared FashionSigLIP model
        dense_retriever: Stage 1 retriever
        query_decomposer: Query understanding module
        reranker: Stage 2 compositional re-ranker
    """

    def __init__(
        self,
        embedder: Optional[FashionEmbedder] = None,
        collection: Optional[chromadb.Collection] = None,
    ):
        """
        Initialize the search engine with shared components.

        Args:
            embedder: Pre-loaded FashionSigLIP model (or None to auto-load)
            collection: Pre-loaded ChromaDB collection (or None to auto-load)
        """
        # Load shared embedding model
        self.embedder = embedder or FashionEmbedder()

        # Load shared ChromaDB collection
        if collection is not None:
            self.collection = collection
        else:
            client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
            self.collection = client.get_collection(name=COLLECTION_NAME)

        # Initialize pipeline components (sharing embedder and collection)
        self.dense_retriever = DenseRetriever(
            embedder=self.embedder,
            collection=self.collection,
        )
        self.query_decomposer = QueryDecomposer()
        self.reranker = CompositionalReranker(embedder=self.embedder)

        logger.info(
            f"SearchEngine initialized (index: {self.collection.count()} images)"
        )

    def search(
        self,
        query: str,
        top_k: int = FINAL_TOP_K,
        dense_k: int = DENSE_RETRIEVAL_K,
    ) -> Dict:
        """
        Full two-stage search: dense retrieval → compositional re-ranking.

        Args:
            query: Natural language search query
            top_k: Number of final results to return
            dense_k: Number of candidates to retrieve in Stage 1

        Returns:
            Dictionary containing:
              - query: Original query string
              - decomposition: Structured query decomposition
              - results: Top-K re-ranked results
              - timing: Latency breakdown
        """
        t_start = time.time()

        # Stage 0: Query decomposition
        t0 = time.time()
        decomposition = self.query_decomposer.decompose(query)
        t_decompose = time.time() - t0

        # Stage 1: Dense retrieval (with query expansion)
        t1 = time.time()
        candidates = self.dense_retriever.retrieve_with_filter(
            query=query,
            decomposition=decomposition,
            top_k=dense_k,
        )
        t_dense = time.time() - t1

        # Stage 2: Compositional re-ranking
        t2 = time.time()
        results = self.reranker.rerank(
            candidates=candidates,
            decomposition=decomposition,
            top_k=top_k,
        )
        t_rerank = time.time() - t2

        t_total = time.time() - t_start

        logger.info(
            f"Search '{query[:50]}...' → {len(candidates)} candidates → "
            f"{len(results)} results ({t_total:.2f}s)"
        )

        return {
            "query": query,
            "decomposition": decomposition,
            "results": results,
            "timing": {
                "decomposition_ms": t_decompose * 1000,
                "dense_retrieval_ms": t_dense * 1000,
                "reranking_ms": t_rerank * 1000,
                "total_ms": t_total * 1000,
            },
        }

    def search_vanilla(
        self,
        query: str,
        top_k: int = FINAL_TOP_K,
    ) -> Dict:
        """
        Vanilla search: dense retrieval only, no re-ranking.

        Used for ablation comparison to demonstrate the improvement
        from compositional re-ranking.

        Args:
            query: Natural language search query
            top_k: Number of results to return

        Returns:
            Dictionary with same structure as search()
        """
        t_start = time.time()

        # Decompose for metadata display (but don't use for scoring)
        decomposition = self.query_decomposer.decompose(query)

        # Dense retrieval only
        candidates = self.dense_retriever.retrieve(
            query=query,
            top_k=top_k,
            use_expansion=False,  # No query expansion for fair baseline
        )

        # Use dense score directly as final score
        for c in candidates:
            c["final_score"] = c["dense_score"]
            c["attribute_score"] = 0.0
            c["text_sim_score"] = 0.0

        t_total = time.time() - t_start

        return {
            "query": query,
            "decomposition": decomposition,
            "results": candidates[:top_k],
            "timing": {
                "total_ms": t_total * 1000,
            },
        }


if __name__ == "__main__":
    """Demo: run full vs vanilla search on evaluation queries."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    from src.config import EVAL_QUERIES

    engine = SearchEngine()

    for eq in EVAL_QUERIES[:2]:
        print(f"\n{'='*70}")
        print(f"Query: \"{eq['query']}\"")
        print(f"Category: {eq['category']}")

        # Full pipeline
        result = engine.search(eq["query"])
        print(f"\n[OURS] Top results:")
        for i, r in enumerate(result["results"]):
            print(
                f"  {i+1}. {r['id']} | final={r['final_score']:.4f} "
                f"(dense={r.get('dense_score', 0):.4f}, "
                f"attr={r.get('attribute_score', 0):.4f}, "
                f"text={r.get('text_sim_score', 0):.4f})"
            )

        # Vanilla baseline
        vanilla = engine.search_vanilla(eq["query"])
        print(f"\n[VANILLA] Top results:")
        for i, r in enumerate(vanilla["results"]):
            print(f"  {i+1}. {r['id']} | score={r['final_score']:.4f}")
