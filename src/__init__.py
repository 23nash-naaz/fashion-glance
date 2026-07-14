"""
Multimodal Fashion & Context Retrieval Engine
=============================================

An intelligent search engine that retrieves fashion images from a database
based on natural language descriptions. Goes beyond vanilla CLIP by combining:

1. Marqo-FashionSigLIP (fashion-specialized embeddings)
2. BLIP captioning (structured attribute extraction)
3. Compositional re-ranking (attribute-level scoring)

Architecture:
    Part A (Indexer): Image → Caption + Embedding → ChromaDB
    Part B (Retriever): Query → Decompose → Dense Retrieve → Re-Rank → Top-K
"""

__version__ = "1.0.0"
__author__ = "Nashrah"
