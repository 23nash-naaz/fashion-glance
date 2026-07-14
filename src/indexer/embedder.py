"""
Image Embedding Module — FashionSigLIP Encoder with Query Expansion
=====================================================================

Encodes fashion images into dense 768-dimensional vector representations
using Marqo-FashionSigLIP, a SigLIP model fine-tuned with Generalized
Contrastive Learning (GCL) on fashion-specific data.

Also provides query expansion: when encoding text, domain-specific synonym
variants are encoded and averaged to produce a more robust query embedding.

Why FashionSigLIP over vanilla CLIP:
    1. Trained on 7 fashion facets: color, material, category, details,
       keywords, descriptions, and titles
    2. SigLIP's sigmoid loss handles multi-positive labels better than
       CLIP's softmax contrastive loss
    3. Better fine-grained attribute discrimination (e.g., "navy" vs "blue")

Note: Uses the open_clip API directly (not transformers AutoModel) because
      the model's custom code has compatibility issues with transformers 5.x.
"""

import logging
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
import open_clip

from src.config import (
    FASHION_CLIP_MODEL,
    DEVICE,
    BATCH_SIZE_EMBED,
    EMBEDDING_DIM,
    INDEX_CACHE_DIR,
    QUERY_SYNONYMS,
)

logger = logging.getLogger(__name__)


class FashionEmbedder:
    """
    Generates normalized embeddings for images and text using FashionSigLIP.

    This is the core embedding backbone used for both:
      - Indexing (image -> vector)
      - Retrieval (text query -> vector)
      - Re-ranking (sub-query text -> vector, compared to stored image vectors)

    The embeddings live in a shared vision-language space, meaning cosine
    similarity between an image embedding and a text embedding directly
    measures semantic alignment.

    Supports query expansion: when encoding text for retrieval, synonym
    variants are also encoded and their embeddings are averaged to produce
    a more robust representation.

    Attributes:
        model: The FashionSigLIP model (via open_clip)
        preprocess: Image preprocessing pipeline
        tokenizer: Text tokenizer
        device: Compute device
        embedding_dim: Output vector dimensionality (768)
    """

    def __init__(self, model_name: str = FASHION_CLIP_MODEL):
        """
        Load the FashionSigLIP model via open_clip.

        Args:
            model_name: HuggingFace model identifier (used as hf-hub:ID)
        """
        logger.info(f"Loading embedding model: {model_name}")

        # Load via open_clip (more reliable than transformers AutoModel
        # for this model's custom architecture)
        hf_hub_id = f"hf-hub:{model_name}"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            hf_hub_id
        )
        self.tokenizer = open_clip.get_tokenizer(hf_hub_id)

        self.model = self.model.to(DEVICE)
        self.model.eval()

        self.device = DEVICE
        self.embedding_dim = EMBEDDING_DIM
        self.cache_path = INDEX_CACHE_DIR / "embeddings.npz"

        logger.info(f"Embedding model loaded on {DEVICE}")

    @torch.no_grad()
    def embed_images(
        self,
        image_paths: List[str],
        batch_size: int = BATCH_SIZE_EMBED,
        use_cache: bool = True,
    ) -> np.ndarray:
        """
        Encode a list of images into normalized embedding vectors.

        Processes images in batches for efficiency, and optionally caches
        the results to disk as a .npz file.

        Args:
            image_paths: List of image file paths
            batch_size: Number of images per batch
            use_cache: Whether to load/save from disk cache

        Returns:
            numpy array of shape (N, embedding_dim) with L2-normalized embeddings
        """
        # Check cache
        if use_cache and self.cache_path.exists():
            data = np.load(self.cache_path, allow_pickle=True)
            cached_names = list(data["filenames"])
            cached_embeddings = data["embeddings"]

            # Verify cache covers all requested images
            requested_names = [Path(p).name for p in image_paths]
            if set(requested_names).issubset(set(cached_names)):
                logger.info(f"Loaded {len(cached_names)} embeddings from cache")
                name_to_idx = {n: i for i, n in enumerate(cached_names)}
                indices = [name_to_idx[n] for n in requested_names]
                return cached_embeddings[indices]

        logger.info(f"Embedding {len(image_paths)} images (batch_size={batch_size})")

        all_embeddings = []
        filenames = []

        for i in tqdm(range(0, len(image_paths), batch_size), desc="Embedding images"):
            batch_paths = image_paths[i : i + batch_size]
            images = []

            for path in batch_paths:
                try:
                    img = Image.open(path).convert("RGB")
                    img_tensor = self.preprocess(img)
                    images.append(img_tensor)
                    filenames.append(Path(path).name)
                except Exception as e:
                    logger.warning(f"Failed to load {path}: {e}")
                    continue

            if not images:
                continue

            # Stack into a batch tensor
            batch_tensor = torch.stack(images).to(self.device)

            # Encode images
            image_features = self.model.encode_image(batch_tensor)

            # L2 normalize
            image_features = image_features / image_features.norm(
                dim=-1, keepdim=True
            )
            all_embeddings.append(image_features.cpu().numpy())

        embeddings = np.concatenate(all_embeddings, axis=0)

        # Save cache
        if use_cache:
            np.savez(
                self.cache_path,
                embeddings=embeddings,
                filenames=np.array(filenames),
            )
            logger.info(f"Saved {len(embeddings)} embeddings to cache")

        return embeddings

    @torch.no_grad()
    def embed_text(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Encode text queries into the same embedding space as images.

        This enables cross-modal retrieval: the cosine similarity between
        a text embedding and an image embedding measures how well the
        text describes the image.

        Args:
            texts: A single string or list of strings to encode

        Returns:
            numpy array of shape (N, embedding_dim) with L2-normalized embeddings
        """
        if isinstance(texts, str):
            texts = [texts]

        tokens = self.tokenizer(texts).to(self.device)

        text_features = self.model.encode_text(tokens)

        # L2 normalize
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features.cpu().numpy()

    @torch.no_grad()
    def embed_text_expanded(self, text: str) -> np.ndarray:
        """
        Encode text with query expansion for improved retrieval.

        Checks the query against QUERY_SYNONYMS and encodes all matching
        variants. The final embedding is the L2-normalized average of
        all variant embeddings. This helps when the exact query phrasing
        doesn't match the model's training distribution well.

        Example:
            "bright yellow raincoat"
            → also encodes "yellow rain jacket", "yellow waterproof coat"
            → averages all embeddings → more robust retrieval

        Args:
            text: Natural language search query

        Returns:
            numpy array of shape (1, embedding_dim) with L2-normalized embedding
        """
        variants = [text]
        text_lower = text.lower()

        # Find matching synonyms and create variant queries
        for key, synonyms in QUERY_SYNONYMS.items():
            if key.lower() in text_lower:
                for syn in synonyms:
                    variant = text_lower.replace(key.lower(), syn)
                    if variant not in [v.lower() for v in variants]:
                        variants.append(variant)

        if len(variants) > 1:
            logger.debug(
                f"Query expansion: '{text}' → {len(variants)} variants"
            )

        # Encode all variants
        all_embeddings = self.embed_text(variants)

        # Average and re-normalize
        avg_embedding = all_embeddings.mean(axis=0, keepdims=True)
        avg_embedding = avg_embedding / np.linalg.norm(
            avg_embedding, axis=1, keepdims=True
        )

        return avg_embedding

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between two sets of embeddings.

        Since embeddings are L2-normalized, this is just a dot product.

        Args:
            a: shape (N, D) or (D,)
            b: shape (M, D) or (D,)

        Returns:
            Similarity matrix of shape (N, M)
        """
        if a.ndim == 1:
            a = a[np.newaxis, :]
        if b.ndim == 1:
            b = b[np.newaxis, :]
        return a @ b.T


if __name__ == "__main__":
    """Quick test: embed an image and some text, compute similarity."""
    logging.basicConfig(level=logging.INFO)
    from src.config import IMAGE_DIR

    embedder = FashionEmbedder()

    # Embed first image
    img_path = str(next(IMAGE_DIR.glob("*.jpg")))
    img_emb = embedder.embed_images([img_path], use_cache=False)

    # Embed some text queries (with and without expansion)
    texts = ["a red dress", "a blue t-shirt", "formal business suit"]
    text_emb = embedder.embed_text(texts)

    # Compute similarities
    sims = embedder.cosine_similarity(img_emb, text_emb)
    print(f"\nImage: {Path(img_path).name}")
    for text, sim in zip(texts, sims[0]):
        print(f"  '{text}': {sim:.4f}")

    # Test query expansion
    expanded = embedder.embed_text_expanded("bright yellow raincoat")
    print(f"\nExpanded embedding shape: {expanded.shape}")
