"""
Attribute Parser — Structured Extraction from Captions
=======================================================

Parses free-text BLIP captions into structured attribute dictionaries with:
  - color: Dominant garment color(s)
  - clothing_type: Category of clothing item(s)
  - environment: Scene/setting context
  - style: Inferred formality/style level
  - pose: Person's body position/action
  - color_garment_pairs: Bound (color, garment) associations

This module uses a rule-based approach with curated vocabularies rather
than an LLM, making it:
  - Fast (no model inference required)
  - Deterministic (same caption → same attributes)
  - Interpretable (easy to debug and extend)
  - Zero-cost (no API calls or GPU needed)

The same vocabularies are reused by the query_decomposer module to ensure
consistency between indexed attributes and query-time decomposition.
"""

import re
import logging
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# =============================================================================
# Curated Attribute Vocabularies
# =============================================================================

# Colors: includes fashion-specific color names beyond basic colors
COLOR_VOCABULARY: Dict[str, List[str]] = {
    # Primary colors
    "red": ["red", "crimson", "scarlet", "ruby", "cherry", "maroon", "burgundy", "wine"],
    "blue": ["blue", "navy", "cobalt", "azure", "cerulean", "sapphire", "indigo", "teal", "turquoise", "cyan"],
    "green": ["green", "olive", "emerald", "sage", "lime", "mint", "forest", "khaki", "army green"],
    "yellow": ["yellow", "gold", "golden", "mustard", "amber", "lemon", "canary", "saffron"],
    "orange": ["orange", "tangerine", "coral", "peach", "salmon", "rust", "copper", "burnt orange"],
    "purple": ["purple", "violet", "lavender", "plum", "magenta", "mauve", "lilac", "fuchsia", "orchid"],
    "pink": ["pink", "rose", "blush", "hot pink", "dusty pink", "salmon pink", "bubblegum"],
    "brown": ["brown", "tan", "beige", "chocolate", "camel", "mocha", "taupe", "coffee", "chestnut", "sienna"],
    "black": ["black", "charcoal", "ebony", "jet", "onyx"],
    "white": ["white", "ivory", "cream", "off-white", "pearl", "snow", "eggshell"],
    "gray": ["gray", "grey", "silver", "slate", "ash", "pewter", "steel", "gunmetal"],
    "multicolor": ["multicolor", "colorful", "rainbow", "printed", "patterned", "plaid", "striped",
                    "floral", "checkered", "polka dot", "tie-dye", "camouflage", "camo"],
}

# Flatten to a lookup: variant → canonical color
_COLOR_LOOKUP: Dict[str, str] = {}
for canonical, variants in COLOR_VOCABULARY.items():
    for v in variants:
        _COLOR_LOOKUP[v.lower()] = canonical


# Clothing types: hierarchical categories
CLOTHING_VOCABULARY: Dict[str, List[str]] = {
    # Tops
    "t-shirt": ["t-shirt", "tee", "t shirt", "tshirt", "crew neck"],
    "shirt": ["shirt", "button-down", "button down", "dress shirt", "blouse", "button up", "polo"],
    "sweater": ["sweater", "pullover", "knit", "cardigan", "jumper", "turtleneck"],
    "hoodie": ["hoodie", "sweatshirt", "hooded"],
    "tank_top": ["tank top", "tank", "sleeveless top", "camisole", "vest top"],

    # Outerwear
    "jacket": ["jacket", "blazer", "sport coat", "denim jacket", "leather jacket",
               "bomber", "windbreaker", "puffer"],
    "coat": ["coat", "overcoat", "trench", "trench coat", "pea coat", "parka", "topcoat"],
    "raincoat": ["raincoat", "rain coat", "rain jacket", "waterproof", "slicker", "anorak",
                 "waterproof jacket", "waterproof coat"],
    "vest": ["vest", "waistcoat", "gilet"],

    # Bottoms
    "pants": ["pants", "trousers", "slacks", "chinos", "khakis", "cargo pants"],
    "jeans": ["jeans", "denim", "denim pants"],
    "shorts": ["shorts", "bermuda", "board shorts"],
    "skirt": ["skirt", "mini skirt", "maxi skirt", "pencil skirt", "a-line skirt"],

    # Full body
    "dress": ["dress", "gown", "sundress", "maxi dress", "cocktail dress",
              "evening dress", "wrap dress", "shift dress"],
    "suit": ["suit", "business suit", "formal suit", "tuxedo", "tux"],
    "jumpsuit": ["jumpsuit", "romper", "overalls", "dungarees", "onesie"],

    # Accessories & other
    "tie": ["tie", "necktie", "bow tie", "bowtie", "cravat"],
    "scarf": ["scarf", "shawl", "wrap", "stole", "bandana"],
    "hat": ["hat", "cap", "beanie", "beret", "fedora", "sun hat", "bucket hat", "baseball cap"],
    "bag": ["bag", "handbag", "purse", "backpack", "tote", "clutch", "crossbody"],
    "shoes": ["shoes", "sneakers", "boots", "heels", "sandals", "loafers",
              "flats", "oxfords", "pumps", "trainers", "stilettos"],
    "sunglasses": ["sunglasses", "glasses", "shades", "eyewear"],
}

_CLOTHING_LOOKUP: Dict[str, str] = {}
for canonical, variants in CLOTHING_VOCABULARY.items():
    for v in variants:
        _CLOTHING_LOOKUP[v.lower()] = canonical


# Environment/setting keywords
ENVIRONMENT_VOCABULARY: Dict[str, List[str]] = {
    "office": ["office", "workplace", "desk", "cubicle", "conference", "meeting room",
               "boardroom", "corporate", "workspace"],
    "street": ["street", "sidewalk", "road", "crosswalk", "urban", "city",
               "downtown", "alley", "avenue", "boulevard", "pavement"],
    "park": ["park", "garden", "lawn", "bench", "tree", "trees", "greenery",
             "grass", "outdoor", "nature", "meadow", "field"],
    "home": ["home", "living room", "bedroom", "kitchen", "apartment", "house",
             "couch", "sofa", "domestic", "interior", "indoors"],
    "beach": ["beach", "ocean", "sea", "sand", "coast", "waterfront", "shore", "seaside"],
    "restaurant": ["restaurant", "cafe", "coffee shop", "bar", "dining", "bistro"],
    "store": ["store", "shop", "mall", "boutique", "retail", "showroom"],
    "runway": ["runway", "fashion show", "catwalk", "model", "stage", "photoshoot"],
    "studio": ["studio", "backdrop", "plain background", "white background",
               "neutral background", "photo studio"],
    "rainy": ["rainy", "rain", "wet", "umbrella", "drizzle", "storm", "puddle"],
}

_ENVIRONMENT_LOOKUP: Dict[str, str] = {}
for canonical, variants in ENVIRONMENT_VOCABULARY.items():
    for v in variants:
        _ENVIRONMENT_LOOKUP[v.lower()] = canonical


# Style/formality inference rules
STYLE_VOCABULARY: Dict[str, List[str]] = {
    "formal": ["formal", "elegant", "professional", "business", "office",
               "sophisticated", "polished", "dressy", "chic", "refined",
               "suit", "blazer", "tie", "dress shirt", "gown", "tuxedo"],
    "casual": ["casual", "relaxed", "comfortable", "everyday", "laid-back",
               "t-shirt", "tee", "jeans", "hoodie", "sneakers", "shorts",
               "weekend", "loungewear", "athleisure"],
    "sporty": ["sporty", "athletic", "activewear", "workout", "gym",
               "running", "fitness", "sports", "track", "yoga", "exercise"],
    "streetwear": ["streetwear", "urban", "hip-hop", "edgy", "trendy",
                   "oversized", "graphic", "sneaker", "bomber", "hoodie"],
    "bohemian": ["bohemian", "boho", "free-spirited", "flowy", "earthy",
                 "hippie", "vintage", "retro", "eclectic"],
    "elegant": ["elegant", "glamorous", "luxury", "couture", "haute",
                "evening wear", "black tie", "cocktail", "gala"],
}

_STYLE_LOOKUP: Dict[str, str] = {}
for canonical, variants in STYLE_VOCABULARY.items():
    for v in variants:
        _STYLE_LOOKUP[v.lower()] = canonical


# Pose/action vocabulary — NEW: captures what the person is DOING
POSE_VOCABULARY: Dict[str, List[str]] = {
    "sitting": ["sitting", "seated", "sat", "perched", "lounging", "sat down",
                "sitting down", "sits", "on a chair", "on a bench", "on a stool"],
    "standing": ["standing", "upright", "posing", "stood", "stands"],
    "walking": ["walking", "strolling", "striding", "moving", "walk",
                "walks", "on a walk", "city walk"],
    "running": ["running", "jogging", "sprinting"],
    "leaning": ["leaning", "resting against", "propped", "leaned"],
    "dancing": ["dancing", "dance", "twirling"],
    "carrying": ["carrying", "holding", "holds", "carrying a bag"],
}

_POSE_LOOKUP: Dict[str, str] = {}
for canonical, variants in POSE_VOCABULARY.items():
    for v in variants:
        _POSE_LOOKUP[v.lower()] = canonical


# =============================================================================
# Helper: Deduplicate overlapping span matches
# =============================================================================

def _deduplicate_spans(spans: List[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
    """Remove overlapping spans, keeping the longest match."""
    if not spans:
        return []
    # Sort by start position, then by span length descending
    spans_sorted = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    result = [spans_sorted[0]]
    for span in spans_sorted[1:]:
        last = result[-1]
        if span[0] >= last[1]:  # No overlap
            result.append(span)
        # else: skip (overlapping, and previous is longer due to sorting)
    return result


# =============================================================================
# Parser
# =============================================================================

class AttributeParser:
    """
    Extracts structured attributes from free-text captions or queries.

    This parser uses vocabulary matching with word boundary awareness to
    extract fashion-relevant attributes. It handles:
      - Multi-word terms ("leather jacket", "bow tie")
      - Color-clothing associations ("red shirt and blue pants")
      - Overlapping matches (prefers longest match)
      - Color-garment binding (associates each color with its garment)
      - Pose/action detection

    The same parser is used for both:
      - Indexer: parse BLIP captions → image metadata
      - Retriever: parse user queries → attribute facets for re-ranking
    """

    def parse(self, text: str) -> Dict[str, List[str]]:
        """
        Extract structured attributes from a text string.

        Args:
            text: Free-text caption or query

        Returns:
            Dictionary with keys: 'colors', 'clothing_types', 'environments',
            'styles', 'poses'. Each value is a list of canonical attribute names.
        """
        text_lower = text.lower()

        return {
            "colors": self._extract_from_vocabulary(text_lower, _COLOR_LOOKUP),
            "clothing_types": self._extract_from_vocabulary(text_lower, _CLOTHING_LOOKUP),
            "environments": self._extract_from_vocabulary(text_lower, _ENVIRONMENT_LOOKUP),
            "styles": self._extract_styles(text_lower),
            "poses": self._extract_from_vocabulary(text_lower, _POSE_LOOKUP),
        }

    def parse_to_flat(self, text: str) -> Dict[str, Optional[str]]:
        """
        Extract attributes and flatten to single values (most relevant).

        For ChromaDB metadata storage, we need single-value fields.
        Takes the first (most relevant) match for each category.

        Args:
            text: Free-text caption or query

        Returns:
            Dictionary with keys: 'color', 'clothing_type', 'environment', 'style'
            Each value is the primary (first matched) canonical attribute or None.
        """
        parsed = self.parse(text)
        return {
            "color": parsed["colors"][0] if parsed["colors"] else None,
            "clothing_type": parsed["clothing_types"][0] if parsed["clothing_types"] else None,
            "environment": parsed["environments"][0] if parsed["environments"] else None,
            "style": parsed["styles"][0] if parsed["styles"] else None,
        }

    def parse_to_rich(self, text: str) -> Dict[str, str]:
        """
        Extract ALL attributes as multi-value metadata for ChromaDB.

        Unlike parse_to_flat() which discards all but the first attribute,
        this method stores ALL detected attributes as comma-separated strings.
        This is critical for compositional queries like "red tie and white shirt"
        where we need to know BOTH colors and BOTH garment types.

        Also extracts color-garment binding pairs so we can verify that the
        correct color is associated with the correct garment.

        Args:
            text: Free-text caption or query

        Returns:
            Dictionary with string values suitable for ChromaDB metadata.
            Multi-value fields are stored as comma-separated strings.
        """
        parsed = self.parse(text)
        color_garment_pairs = self.extract_color_garment_pairs(text)

        return {
            # Multi-value fields (comma-separated)
            "all_colors": ",".join(parsed["colors"]) if parsed["colors"] else "unknown",
            "all_clothing_types": ",".join(parsed["clothing_types"]) if parsed["clothing_types"] else "unknown",
            "all_environments": ",".join(parsed["environments"]) if parsed["environments"] else "unknown",
            "all_styles": ",".join(parsed["styles"]) if parsed["styles"] else "unknown",
            "all_poses": ",".join(parsed["poses"]) if parsed["poses"] else "unknown",
            # Color-garment binding (pipe-separated pairs like "red:tie|white:shirt")
            "color_garment_pairs": "|".join(
                f"{c}:{g}" for c, g in color_garment_pairs
            ) if color_garment_pairs else "unknown",
            # Primary values (backward compat, also used for ChromaDB filtering)
            "color": parsed["colors"][0] if parsed["colors"] else "unknown",
            "clothing_type": parsed["clothing_types"][0] if parsed["clothing_types"] else "unknown",
            "environment": parsed["environments"][0] if parsed["environments"] else "unknown",
            "style": parsed["styles"][0] if parsed["styles"] else "unknown",
        }

    def extract_color_garment_pairs(self, text: str) -> List[Tuple[str, str]]:
        """
        Extract (color, garment) binding pairs by proximity analysis.

        Finds colors and garments in the text, then pairs each garment
        with the nearest preceding color within a character window.
        This solves the critical attribute binding problem: for
        "red tie and white shirt", it produces [("red","tie"), ("white","shirt")]
        instead of just taking the first color.

        Args:
            text: Free-text caption or query

        Returns:
            List of (canonical_color, canonical_garment) tuples
        """
        text_lower = text.lower()

        # Find all color matches with positions
        color_matches = []
        for term in sorted(_COLOR_LOOKUP.keys(), key=len, reverse=True):
            pattern = r'\b' + re.escape(term) + r'\b'
            for m in re.finditer(pattern, text_lower):
                color_matches.append((m.start(), m.end(), _COLOR_LOOKUP[term]))

        # Find all garment matches with positions
        garment_matches = []
        for term in sorted(_CLOTHING_LOOKUP.keys(), key=len, reverse=True):
            pattern = r'\b' + re.escape(term) + r'\b'
            for m in re.finditer(pattern, text_lower):
                garment_matches.append((m.start(), m.end(), _CLOTHING_LOOKUP[term]))

        # Deduplicate overlapping spans
        color_matches = _deduplicate_spans(color_matches)
        garment_matches = _deduplicate_spans(garment_matches)

        # Pair each garment with nearest preceding color within 50 chars
        pairs = []
        used_color_indices = set()

        for g_start, g_end, garment in sorted(garment_matches, key=lambda x: x[0]):
            best_idx = -1
            best_dist = float('inf')

            for idx, (c_start, c_end, color) in enumerate(color_matches):
                if idx in used_color_indices:
                    continue
                dist = g_start - c_end
                # Color should precede garment, within 50 characters
                if 0 <= dist <= 50 and dist < best_dist:
                    best_idx = idx
                    best_dist = dist

            if best_idx >= 0:
                pairs.append((color_matches[best_idx][2], garment))
                used_color_indices.add(best_idx)

        return pairs

    def _extract_from_vocabulary(
        self, text: str, lookup: Dict[str, str]
    ) -> List[str]:
        """
        Find all vocabulary matches in text, preferring longer matches.

        Args:
            text: Lowercased input text
            lookup: Dictionary mapping variant → canonical name

        Returns:
            List of unique canonical attribute names found
        """
        found = []
        seen = set()

        # Sort vocabulary terms by length (longest first) to prefer
        # "leather jacket" over "jacket"
        sorted_terms = sorted(lookup.keys(), key=len, reverse=True)

        for term in sorted_terms:
            # Use word boundaries to avoid partial matches
            # e.g., "green" shouldn't match inside "evergreen" unless intended
            pattern = r'\b' + re.escape(term) + r'\b'
            if re.search(pattern, text):
                val = lookup[term]
                if val not in seen:
                    seen.add(val)
                    found.append(val)

        return found

    def _extract_styles(self, text: str) -> List[str]:
        """
        Infer style/formality from text, combining explicit style words
        and implicit inference from clothing types.

        Args:
            text: Lowercased input text

        Returns:
            List of inferred style categories
        """
        # Direct style keyword matching
        found = set(self._extract_from_vocabulary(text, _STYLE_LOOKUP))

        # Implicit inference from clothing types
        clothing = self._extract_from_vocabulary(text, _CLOTHING_LOOKUP)
        for item in clothing:
            if item in {"suit", "blazer", "tie", "dress"}:
                found.add("formal")
            elif item in {"hoodie", "t-shirt", "jeans", "shorts", "sneakers"}:
                found.add("casual")
            elif item in {"raincoat", "coat", "parka"}:
                # Outerwear is style-neutral
                pass

        return list(found)

    def format_attributes(self, attrs: Dict[str, List[str]]) -> str:
        """
        Format extracted attributes as a readable string.

        Args:
            attrs: Output from self.parse()

        Returns:
            Human-readable summary of extracted attributes
        """
        parts = []
        if attrs["colors"]:
            parts.append(f"Colors: {', '.join(attrs['colors'])}")
        if attrs["clothing_types"]:
            parts.append(f"Clothing: {', '.join(attrs['clothing_types'])}")
        if attrs["environments"]:
            parts.append(f"Setting: {', '.join(attrs['environments'])}")
        if attrs["styles"]:
            parts.append(f"Style: {', '.join(attrs['styles'])}")
        if attrs.get("poses"):
            parts.append(f"Pose: {', '.join(attrs['poses'])}")
        return " | ".join(parts) if parts else "No attributes detected"


# Module-level singleton for convenience
parser = AttributeParser()


if __name__ == "__main__":
    """Demo: parse some example captions and queries."""
    test_inputs = [
        "a photo of a person wearing a red blazer and blue jeans in an office",
        "woman in a yellow raincoat walking on a rainy street",
        "man in business suit with white shirt and red tie at a corporate meeting",
        "casual weekend outfit with grey hoodie and black sneakers in the park",
        "elegant evening gown with pearl accessories at a gala event",
    ]

    p = AttributeParser()
    for text in test_inputs:
        attrs = p.parse(text)
        rich = p.parse_to_rich(text)
        pairs = p.extract_color_garment_pairs(text)
        print(f"\nInput: \"{text}\"")
        print(f"  → {p.format_attributes(attrs)}")
        print(f"  → Color-garment pairs: {pairs}")
        print(f"  → Rich metadata: { {k: v for k, v in rich.items() if v != 'unknown'} }")
