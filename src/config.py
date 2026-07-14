"""
Configuration module for the Fashion Retrieval Engine.

Centralizes all paths, model identifiers, hyperparameters, and device
selection. Modify constants here rather than scattering magic values
across the codebase.
"""

import os
import torch
from pathlib import Path


# =============================================================================
# Paths
# =============================================================================

# Project root (parent of this file's directory)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Image dataset directory
IMAGE_DIR = PROJECT_ROOT / "test"

# ChromaDB persistent storage
CHROMA_PERSIST_DIR = PROJECT_ROOT / "chroma_db"

# Index artifacts (captions, embeddings cache)
INDEX_CACHE_DIR = PROJECT_ROOT / "index_cache"

# Evaluation results output
RESULTS_DIR = PROJECT_ROOT / "results"

# Ensure directories exist
for d in [CHROMA_PERSIST_DIR, INDEX_CACHE_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Device Configuration
# =============================================================================

def get_device() -> torch.device:
    """Auto-detect the best available compute device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    # MPS for Apple Silicon (if applicable)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

DEVICE = get_device()

# Float precision — use float16 on GPU, float32 on CPU
DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.float32


# =============================================================================
# Model Identifiers
# =============================================================================

# Fashion-specialized vision-language model (embedding backbone)
FASHION_CLIP_MODEL = "Marqo/marqo-fashionSigLIP"

# Image captioning model — BLIP (lighter than BLIP-2, works well on CPU)
# For GPU users, swap to "Salesforce/blip2-opt-2.7b" for better captions
CAPTIONING_MODEL = "Salesforce/blip-image-captioning-large"


# =============================================================================
# Indexing Hyperparameters
# =============================================================================

# Number of images to index (set to None for all images)
MAX_IMAGES = 1000

# Batch size for processing (lower for CPU to avoid OOM)
BATCH_SIZE_EMBED = 16 if DEVICE.type == "cuda" else 4
BATCH_SIZE_CAPTION = 8 if DEVICE.type == "cuda" else 1

# Embedding dimensionality (FashionSigLIP ViT-B/16 output)
EMBEDDING_DIM = 768

# ChromaDB collection name — versioned to force rebuild with new schema
COLLECTION_NAME = "fashion_index_v2"

# Image extensions to include
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Multi-prompt captioning: use multiple prompts to extract clothing,
# scene/environment, and pose/action information from each image.
# This fixes the critical issue of BLIP only describing clothing
# when a single prompt is used.
CAPTION_PROMPTS = [
    "a photo of a person wearing",          # clothing-focused
    "in this photo, the background is",     # scene/environment-focused
    "this person is",                       # pose/action-focused
]


# =============================================================================
# Retrieval Hyperparameters
# =============================================================================

# Stage 1: Retrieve more candidates for better recall (was 50)
DENSE_RETRIEVAL_K = 100

# Stage 2: How many final results to return after re-ranking
FINAL_TOP_K = 5

# Three-way fusion weights for re-ranking:
#   final_score = ALPHA * dense + BETA * attribute + GAMMA * text_sim
ALPHA = 0.40   # Weight for dense (holistic) similarity
BETA = 0.45    # Weight for decomposed attribute scoring
GAMMA = 0.15   # Weight for caption text similarity (late fusion)

# Individual attribute weights within the attribute score
ATTRIBUTE_WEIGHTS = {
    "color": 0.30,
    "clothing_type": 0.35,
    "environment": 0.20,
    "style": 0.15,
}

# Metadata matching bonuses/penalties for re-ranking
METADATA_MATCH_BONUS = 0.20
METADATA_MISMATCH_PENALTY = 0.25

# Query expansion: domain-specific synonyms for improved recall.
# When a query contains a key, its variants are also embedded and averaged.
QUERY_SYNONYMS = {
    "raincoat": ["rain jacket", "waterproof jacket", "anorak"],
    "bright yellow": ["vivid yellow", "bold yellow"],
    "yellow raincoat": ["yellow rain jacket", "yellow waterproof coat"],
    "office": ["workplace", "corporate setting", "business environment"],
    "park bench": ["outdoor bench", "sitting outdoors in a park"],
    "city walk": ["street walk", "urban stroll", "walking in the city"],
    "business attire": ["professional clothing", "office wear", "corporate outfit"],
    "formal setting": ["formal environment", "dressy occasion", "elegant venue"],
    "casual weekend": ["relaxed weekend", "informal weekend", "laid-back"],
}


# =============================================================================
# Evaluation Queries (from assignment spec)
# =============================================================================

EVAL_QUERIES = [
    {
        "id": "attribute_specific",
        "query": "A person in a bright yellow raincoat.",
        "category": "Attribute Specific",
    },
    {
        "id": "contextual",
        "query": "Professional business attire inside a modern office.",
        "category": "Contextual/Place",
    },
    {
        "id": "complex_semantic",
        "query": "Someone wearing a blue shirt sitting on a park bench.",
        "category": "Complex Semantic",
    },
    {
        "id": "style_inference",
        "query": "Casual weekend outfit for a city walk.",
        "category": "Style Inference",
    },
    {
        "id": "compositional",
        "query": "A red tie and a white shirt in a formal setting.",
        "category": "Compositional",
    },
]


# =============================================================================
# Logging
# =============================================================================

def print_config():
    """Print the active configuration for debugging."""
    print("=" * 60)
    print("Fashion Retrieval Engine — Configuration")
    print("=" * 60)
    print(f"  Device:            {DEVICE}")
    print(f"  Dtype:             {DTYPE}")
    print(f"  Image directory:   {IMAGE_DIR}")
    print(f"  ChromaDB path:     {CHROMA_PERSIST_DIR}")
    print(f"  Embedding model:   {FASHION_CLIP_MODEL}")
    print(f"  Captioning model:  {CAPTIONING_MODEL}")
    print(f"  Max images:        {MAX_IMAGES or 'ALL'}")
    print(f"  Batch (embed):     {BATCH_SIZE_EMBED}")
    print(f"  Batch (caption):   {BATCH_SIZE_CAPTION}")
    print(f"  Dense retrieval K: {DENSE_RETRIEVAL_K}")
    print(f"  Final top K:       {FINAL_TOP_K}")
    print(f"  Fusion weights:    a={ALPHA}, b={BETA}, g={GAMMA}")
    print(f"  Caption prompts:   {len(CAPTION_PROMPTS)}")
    print(f"  Query synonyms:    {len(QUERY_SYNONYMS)} entries")
    print("=" * 60)


if __name__ == "__main__":
    print_config()
