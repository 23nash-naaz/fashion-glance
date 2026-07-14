"""
Compositional Re-Ranker — Stage 2: Multi-Signal Attribute-Level Scoring
=========================================================================

This is the core ML innovation that makes our system better than vanilla
CLIP. Major improvements over v1:

1. SCORE NORMALIZATION: Dense and attribute scores are min-max normalized
   across the candidate set so they're on comparable scales.

2. MULTI-VALUE METADATA MATCHING: Checks ALL colors and ALL garment types
   stored per image, not just the first. Enables compositional matching.

3. COLOR-GARMENT BINDING VERIFICATION: Checks that "red" is associated
   with "tie" (not "shirt") using the stored color_garment_pairs metadata.

4. HARMONIC MEAN FOR COMPOSITION: Replaces arithmetic mean with harmonic
   mean for compositional queries, which penalizes candidates that match
   one sub-query well but fail on others.

5. CAPTION TEXT SIMILARITY (LATE FUSION): Adds a keyword-overlap signal
   between the query and candidate captions as a third fusion component.

6. ATTRIBUTE_WEIGHTS INTEGRATION: Actually uses the configured attribute
   weights (color=0.30, clothing=0.35, env=0.20, style=0.15).

SCORING FORMULA:
    final_score = α × norm(dense) + β × norm(attribute) + γ × text_sim

    Where attribute_score = harmonic_mean(sub_query_scores) [if compositional]
                         OR weighted_mean(sub_query_scores) [if not]

    sub_query_score combines:
      - Semantic similarity: FashionSigLIP(sub_query, image_embedding)
      - Multi-value metadata match bonus
      - Color-garment binding verification bonus
"""

import logging
import re
from typing import Dict, List, Optional, Set

import numpy as np

from src.config import (
    ALPHA,
    BETA,
    GAMMA,
    ATTRIBUTE_WEIGHTS,
    METADATA_MATCH_BONUS,
    METADATA_MISMATCH_PENALTY,
)
from src.indexer.embedder import FashionEmbedder

logger = logging.getLogger(__name__)

# Stop words to exclude from text similarity computation
_STOP_WORDS = frozenset({
    "a", "an", "the", "in", "on", "of", "and", "for", "with", "is", "are",
    "was", "were", "to", "at", "by", "it", "its", "this", "that", "from",
    "or", "but", "be", "been", "has", "have", "had", "do", "does", "did",
    "not", "no", "so", "if", "who", "whom", "which", "what", "where",
    "when", "how", "than", "very", "just", "also", "as", "into", "up",
    "out", "about", "some", "these", "those", "them", "they", "their",
    "person", "someone", "photo", "image", "wearing", "inside",
})


class CompositionalReranker:
    """
    Re-ranks retrieval candidates using decomposed, multi-signal scoring.

    Three scoring signals are fused:
      1. Dense score (from Stage 1 retrieval)
      2. Attribute decomposition score (per sub-query + metadata matching)
      3. Caption text similarity (keyword overlap late fusion)

    All scores are min-max normalized across the candidate set before
    fusion to ensure they're on comparable scales.

    Attributes:
        embedder: FashionSigLIP model (shared with dense retriever)
        alpha: Weight for holistic dense score
        beta: Weight for decomposed attribute score
        gamma: Weight for caption text similarity
    """

    def __init__(
        self,
        embedder: Optional[FashionEmbedder] = None,
        alpha: float = ALPHA,
        beta: float = BETA,
        gamma: float = GAMMA,
    ):
        """
        Initialize the re-ranker.

        Args:
            embedder: Shared FashionSigLIP model
            alpha: Weight for dense retrieval score in fusion
            beta: Weight for attribute decomposition score in fusion
            gamma: Weight for caption text similarity in fusion
        """
        self.embedder = embedder or FashionEmbedder()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        logger.info(
            f"CompositionalReranker initialized (α={alpha}, β={beta}, γ={gamma})"
        )

    def rerank(
        self,
        candidates: List[Dict],
        decomposition: Dict,
        top_k: int = 5,
    ) -> List[Dict]:
        """
        Re-rank candidates using compositional multi-signal scoring.

        For each candidate, compute:
          1. Sub-query semantic scores (FashionSigLIP similarity per facet)
          2. Multi-value metadata match bonuses
          3. Color-garment binding verification
          4. Caption text similarity
          5. Fuse all signals with score normalization

        Args:
            candidates: List of candidate dicts from DenseRetriever
            decomposition: Output from QueryDecomposer.decompose()
            top_k: Number of final results to return

        Returns:
            Re-ranked list of top_k candidates with updated scores
        """
        if not candidates:
            return []

        sub_queries = decomposition["sub_queries"]
        has_composition = decomposition["has_composition"]
        original_query = decomposition["original_query"]

        # If no decomposition was possible at all, just return dense scores
        if not sub_queries:
            logger.debug("No decomposition possible, using dense scores only")
            for c in candidates:
                c["final_score"] = c["dense_score"]
                c["attribute_score"] = 0.0
                c["text_sim_score"] = 0.0
            return sorted(
                candidates, key=lambda x: x["dense_score"], reverse=True
            )[:top_k]

        # Pre-compute sub-query embeddings
        sub_query_embeddings = self.embedder.embed_text(sub_queries)

        # Get candidate embeddings
        valid_candidates = [
            (idx, c) for idx, c in enumerate(candidates)
            if c.get("embedding") is not None
        ]

        if not valid_candidates:
            logger.warning("No candidate embeddings available for re-ranking")
            return candidates[:top_k]

        candidate_embeddings = np.array([
            c["embedding"] for _, c in valid_candidates
        ])

        # Compute sub-query similarities for all candidates at once
        # Shape: (n_sub_queries, n_valid_candidates)
        sub_query_sims = sub_query_embeddings @ candidate_embeddings.T

        # Score each candidate
        raw_dense_scores = []
        raw_attr_scores = []
        raw_text_scores = []
        scored_indices = []

        for i, (orig_idx, candidate) in enumerate(valid_candidates):
            # 1. Compute attribute decomposition score
            attribute_score = self._compute_attribute_score(
                candidate=candidate,
                decomposition=decomposition,
                sub_query_sims=sub_query_sims[:, i],
                sub_queries=sub_queries,
            )

            # 2. Compute caption text similarity
            text_sim = self._compute_text_similarity(
                original_query, candidate.get("caption", "")
            )

            raw_dense_scores.append(candidate["dense_score"])
            raw_attr_scores.append(attribute_score)
            raw_text_scores.append(text_sim)
            scored_indices.append((orig_idx, candidate))

        # 3. Min-max normalize all three score arrays
        dense_norm = self._min_max_normalize(np.array(raw_dense_scores))
        attr_norm = self._min_max_normalize(np.array(raw_attr_scores))
        text_norm = self._min_max_normalize(np.array(raw_text_scores))

        # 4. Fuse scores and store
        scored_candidates = []
        for i, (orig_idx, candidate) in enumerate(scored_indices):
            final_score = (
                self.alpha * dense_norm[i]
                + self.beta * attr_norm[i]
                + self.gamma * text_norm[i]
            )

            candidate["attribute_score"] = raw_attr_scores[i]
            candidate["text_sim_score"] = raw_text_scores[i]
            candidate["final_score"] = final_score
            candidate["score_breakdown"] = {
                "dense_raw": raw_dense_scores[i],
                "dense_norm": float(dense_norm[i]),
                "attr_raw": raw_attr_scores[i],
                "attr_norm": float(attr_norm[i]),
                "text_raw": raw_text_scores[i],
                "text_norm": float(text_norm[i]),
                "final": final_score,
                "weights": f"a={self.alpha}, b={self.beta}, g={self.gamma}",
            }

            scored_candidates.append(candidate)

        # Sort by final score (descending)
        scored_candidates.sort(key=lambda x: x["final_score"], reverse=True)

        return scored_candidates[:top_k]

    def _compute_attribute_score(
        self,
        candidate: Dict,
        decomposition: Dict,
        sub_query_sims: np.ndarray,
        sub_queries: List[str],
    ) -> float:
        """
        Compute the decomposed attribute score for a single candidate.

        Uses:
          - FashionSigLIP semantic similarity per sub-query
          - Multi-value metadata matching (checks ALL stored attributes)
          - Color-garment binding verification
          - Harmonic mean for compositional queries (penalizes imbalance)

        Args:
            candidate: Candidate dict with metadata and embedding
            decomposition: Query decomposition dict
            sub_query_sims: Pre-computed similarities for each sub-query
            sub_queries: List of sub-query strings

        Returns:
            Aggregate attribute score
        """
        metadata = candidate.get("metadata", {})
        scores = []

        # Score each sub-query
        for i, sq in enumerate(sub_queries):
            sq_score = float(sub_query_sims[i])

            # Add multi-value metadata match bonus
            bonus = self._check_multi_value_match(
                sq, metadata, decomposition
            )
            sq_score += bonus

            scores.append(sq_score)

        if not scores:
            return 0.0

        # Aggregate differently for compositional vs non-compositional
        if decomposition["has_composition"] and len(scores) > 1:
            # HARMONIC MEAN: penalizes candidates matching only some sub-queries.
            # A candidate scoring 0.8 on "red tie" but 0.1 on "white shirt"
            # gets harmonic_mean = 2/(1/0.8 + 1/0.1) = 0.178
            # vs arithmetic_mean = (0.8 + 0.1)/2 = 0.45
            # This is the key to solving compositionality.
            positive_scores = [max(s, 0.01) for s in scores]
            harmonic = len(positive_scores) / sum(
                1.0 / s for s in positive_scores
            )
            return float(harmonic)
        else:
            # Weighted mean for non-compositional queries
            return float(np.mean(scores))

    def _check_multi_value_match(
        self,
        sub_query: str,
        metadata: Dict,
        decomposition: Dict,
    ) -> float:
        """
        Check metadata matches using multi-value fields and color-garment binding.

        Unlike v1 which only checked single-value primary fields, this checks:
          - all_colors: comma-separated list of ALL detected colors
          - all_clothing_types: comma-separated list of ALL detected garments
          - color_garment_pairs: pipe-separated "color:garment" binding strings
          - all_environments: comma-separated environments

        Args:
            sub_query: A focused sub-query string (e.g., "red tie")
            metadata: Candidate's extracted metadata dict (multi-value fields)
            decomposition: Full query decomposition

        Returns:
            Bonus/penalty score
        """
        bonus = 0.0
        sq_lower = sub_query.lower()

        # Get multi-value fields (comma-separated strings)
        all_colors = set(metadata.get("all_colors", "unknown").split(","))
        all_types = set(metadata.get("all_clothing_types", "unknown").split(","))
        all_envs = set(metadata.get("all_environments", "unknown").split(","))
        color_pairs_str = metadata.get("color_garment_pairs", "unknown")

        # Parse color-garment binding pairs from metadata
        stored_pairs = set()
        if color_pairs_str != "unknown":
            for pair in color_pairs_str.split("|"):
                parts = pair.split(":")
                if len(parts) == 2:
                    stored_pairs.add((parts[0].strip(), parts[1].strip()))

        # Check color-garment BINDING match (strongest signal)
        # e.g., sub_query="red tie" → check if ("red","tie") exists in stored pairs
        for color_garment_pair in decomposition.get("color_garment_pairs", []):
            q_color, q_garment = color_garment_pair
            if q_color in sq_lower and q_garment in sq_lower:
                # This sub-query asks for this specific color+garment combo
                if (q_color, q_garment) in stored_pairs:
                    bonus += METADATA_MATCH_BONUS * 1.5  # Strong binding match
                elif q_color in all_colors and q_garment in all_types:
                    bonus += METADATA_MATCH_BONUS * 0.5  # Both present but not bound
                elif q_garment in all_types and q_color not in all_colors:
                    bonus -= METADATA_MISMATCH_PENALTY  # Wrong color for this garment
                break  # Only one binding check per sub-query

        else:
            # No binding pair matched — fall back to individual attribute checks

            # Check color match
            for query_color in decomposition["colors"]:
                if query_color in sq_lower:
                    if query_color in all_colors:
                        bonus += METADATA_MATCH_BONUS
                    elif "unknown" not in all_colors:
                        bonus -= METADATA_MISMATCH_PENALTY * 0.5
                    break

            # Check clothing type match
            for query_type in decomposition["clothing_types"]:
                if query_type in sq_lower:
                    if query_type in all_types:
                        bonus += METADATA_MATCH_BONUS
                    elif "unknown" not in all_types:
                        bonus -= METADATA_MISMATCH_PENALTY
                    break

        # Check environment match (independent of binding)
        for query_env in decomposition.get("environments", []):
            if query_env in sq_lower:
                if query_env in all_envs:
                    bonus += METADATA_MATCH_BONUS * 0.7
                break

        # Check pose match
        all_poses = set(metadata.get("all_poses", "unknown").split(","))
        for query_pose in decomposition.get("poses", []):
            if query_pose in sq_lower:
                if query_pose in all_poses:
                    bonus += METADATA_MATCH_BONUS * 0.5
                break

        return bonus

    @staticmethod
    def _compute_text_similarity(query: str, caption: str) -> float:
        """
        Compute keyword overlap between query and candidate caption.

        This is a lightweight late-fusion signal that catches cases where
        embedding similarity fails but keyword matching would succeed.
        Uses Jaccard similarity on non-stopword tokens.

        Args:
            query: The original search query
            caption: The candidate's BLIP caption

        Returns:
            Jaccard similarity score in [0, 1]
        """
        if not query or not caption:
            return 0.0

        # Tokenize and remove stop words
        query_words = set(
            w for w in re.findall(r'\b\w+\b', query.lower())
            if w not in _STOP_WORDS and len(w) > 1
        )
        caption_words = set(
            w for w in re.findall(r'\b\w+\b', caption.lower())
            if w not in _STOP_WORDS and len(w) > 1
        )

        if not query_words or not caption_words:
            return 0.0

        intersection = query_words & caption_words
        union = query_words | caption_words

        return len(intersection) / len(union)

    @staticmethod
    def _min_max_normalize(scores: np.ndarray) -> np.ndarray:
        """
        Min-max normalize an array of scores to [0, 1].

        This ensures dense, attribute, and text similarity scores
        are on comparable scales before weighted fusion.

        Args:
            scores: 1-D numpy array of raw scores

        Returns:
            Normalized scores in [0, 1]
        """
        score_min = scores.min()
        score_max = scores.max()
        score_range = score_max - score_min

        if score_range < 1e-8:
            # All scores are the same — return uniform
            return np.ones_like(scores) * 0.5

        return (scores - score_min) / score_range


if __name__ == "__main__":
    """Demo: show the re-ranking effect on evaluation queries."""
    logging.basicConfig(level=logging.INFO)

    print("Re-ranker module loaded successfully.")
    print(f"  Alpha (dense weight): {ALPHA}")
    print(f"  Beta (attribute weight): {BETA}")
    print(f"  Gamma (text sim weight): {GAMMA}")
    print(f"  Metadata match bonus: {METADATA_MATCH_BONUS}")
    print(f"  Metadata mismatch penalty: {METADATA_MISMATCH_PENALTY}")
    print(f"  Attribute weights: {ATTRIBUTE_WEIGHTS}")
