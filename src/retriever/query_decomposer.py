"""
Query Decomposer — Attribute-Level Query Understanding
========================================================

Decomposes natural language queries into structured attribute facets,
enabling compositional matching. This is the key innovation that addresses
CLIP's compositionality limitation.

Example:
    Input:  "A red tie and a white shirt in a formal setting"
    Output: {
        "colors": ["red", "white"],
        "clothing_types": ["tie", "shirt"],
        "environments": [],
        "styles": ["formal"],
        "poses": [],
        "sub_queries": [
            "red tie",
            "white shirt",
            "formal attire"
        ],
        "color_garment_pairs": [("red", "tie"), ("white", "shirt")]
    }

The decomposer reuses the same vocabulary as the attribute_parser to ensure
that indexed metadata and query-time facets share the same canonical names.
"""

import logging
from typing import Dict, List, Optional, Tuple

from src.indexer.attribute_parser import AttributeParser

logger = logging.getLogger(__name__)


class QueryDecomposer:
    """
    Decomposes natural language queries into attribute facets and sub-queries.

    Two levels of decomposition:
      1. Attribute extraction: Identifies color, clothing_type, environment,
         style, and pose from the query using the shared vocabulary
      2. Sub-query generation: Creates focused sub-queries using
         color-garment binding (e.g., "red" bound to "tie" → "red tie")

    The sub-queries are used during re-ranking to score individual attributes
    independently, solving the bag-of-words compositionality problem.
    """

    def __init__(self):
        self.parser = AttributeParser()

    def decompose(self, query: str) -> Dict:
        """
        Decompose a natural language query into structured facets.

        Args:
            query: Natural language search query

        Returns:
            Dictionary containing:
              - colors: list of detected canonical colors
              - clothing_types: list of detected clothing categories
              - environments: list of detected settings
              - styles: list of inferred style categories
              - poses: list of detected poses/actions
              - sub_queries: list of focused sub-query strings for re-ranking
              - color_garment_pairs: list of (color, garment) tuples
              - has_composition: whether multiple items need to co-occur
        """
        # Step 1: Extract structured attributes
        attrs = self.parser.parse(query)

        # Step 2: Extract color-garment binding
        color_garment_pairs = self.parser.extract_color_garment_pairs(query)

        # Step 3: Generate focused sub-queries using binding
        sub_queries = self._generate_sub_queries(attrs, color_garment_pairs, query)

        # Step 4: Detect if this is a compositional query
        n_clothing = len(attrs["clothing_types"])
        n_colors = len(attrs["colors"])
        has_composition = (n_clothing > 1) or (n_colors > 1 and n_clothing >= 1)

        decomposition = {
            "original_query": query,
            "colors": attrs["colors"],
            "clothing_types": attrs["clothing_types"],
            "environments": attrs["environments"],
            "styles": attrs["styles"],
            "poses": attrs.get("poses", []),
            "sub_queries": sub_queries,
            "color_garment_pairs": color_garment_pairs,
            "has_composition": has_composition,
        }

        logger.debug(f"Decomposed '{query}' → {decomposition}")
        return decomposition

    def _generate_sub_queries(
        self,
        attrs: Dict[str, List[str]],
        color_garment_pairs: List[Tuple[str, str]],
        original_query: str,
    ) -> List[str]:
        """
        Generate focused sub-queries from extracted attributes.

        Strategy (improved):
          - USE color-garment binding pairs first (most reliable)
          - Fall back to sequential pairing if no binding found
          - Add standalone environment/style/pose queries
          - If no structured decomposition possible, use original query

        Args:
            attrs: Output from AttributeParser.parse()
            color_garment_pairs: Bound (color, garment) pairs
            original_query: The original query string

        Returns:
            List of focused sub-query strings
        """
        sub_queries = []
        colors = attrs["colors"]
        clothing = attrs["clothing_types"]
        environments = attrs["environments"]
        styles = attrs["styles"]
        poses = attrs.get("poses", [])

        # Strategy 1: Use color-garment binding pairs (most accurate)
        if color_garment_pairs:
            used_colors = set()
            used_garments = set()
            for color, garment in color_garment_pairs:
                sub_queries.append(f"{color} {garment}")
                used_colors.add(color)
                used_garments.add(garment)

            # Add any remaining unbound garments
            for garment in clothing:
                if garment not in used_garments:
                    sub_queries.append(garment)

            # Add any remaining unbound colors
            for color in colors:
                if color not in used_colors:
                    sub_queries.append(f"{color} clothing")

        # Strategy 2: Fallback — pair colors with garments sequentially
        elif colors and clothing:
            if len(colors) == len(clothing):
                for c, cl in zip(colors, clothing):
                    sub_queries.append(f"{c} {cl}")
            elif len(colors) == 1:
                for cl in clothing:
                    sub_queries.append(f"{colors[0]} {cl}")
            elif len(clothing) == 1:
                for c in colors:
                    sub_queries.append(f"{c} {clothing[0]}")
            else:
                for i, cl in enumerate(clothing):
                    if i < len(colors):
                        sub_queries.append(f"{colors[i]} {cl}")
                    else:
                        sub_queries.append(cl)
        elif clothing:
            sub_queries.extend(clothing)
        elif colors:
            for c in colors:
                sub_queries.append(f"{c} clothing")

        # Strategy 3: Environment sub-queries
        for env in environments:
            sub_queries.append(f"{env} setting")

        # Strategy 4: Style sub-queries
        for style in styles:
            sub_queries.append(f"{style} attire")

        # Strategy 5: Pose sub-queries (NEW)
        for pose in poses:
            sub_queries.append(f"person {pose}")

        # Fallback: if no structured decomposition was possible,
        # use the original query as-is
        if not sub_queries:
            sub_queries = [original_query]

        return sub_queries

    def get_active_attributes(self, decomposition: Dict) -> List[str]:
        """
        Get a list of attribute categories that are active in this query.

        Used by the re-ranker to know which attribute scores to compute.

        Args:
            decomposition: Output from self.decompose()

        Returns:
            List of active attribute category names
        """
        active = []
        if decomposition["colors"]:
            active.append("color")
        if decomposition["clothing_types"]:
            active.append("clothing_type")
        if decomposition["environments"]:
            active.append("environment")
        if decomposition["styles"]:
            active.append("style")
        if decomposition.get("poses"):
            active.append("pose")
        return active


if __name__ == "__main__":
    """Demo: decompose the evaluation queries."""
    from src.config import EVAL_QUERIES

    decomposer = QueryDecomposer()

    for eq in EVAL_QUERIES:
        print(f"\n{'='*60}")
        print(f"Category: {eq['category']}")
        print(f"Query: \"{eq['query']}\"")
        result = decomposer.decompose(eq["query"])
        print(f"  Colors: {result['colors']}")
        print(f"  Clothing: {result['clothing_types']}")
        print(f"  Environment: {result['environments']}")
        print(f"  Styles: {result['styles']}")
        print(f"  Poses: {result['poses']}")
        print(f"  Color-garment pairs: {result['color_garment_pairs']}")
        print(f"  Sub-queries: {result['sub_queries']}")
        print(f"  Compositional: {result['has_composition']}")
