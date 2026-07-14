"""
Image Captioning Module — BLIP-based Multi-Prompt Attribute Extraction
=======================================================================

Generates natural language descriptions of fashion images using the BLIP
vision-language model. These captions are then parsed into structured
attributes (color, clothing type, environment) by the attribute_parser module.

Design Decisions:
    - Uses BLIP (not BLIP-2) by default for CPU compatibility (~1GB vs ~6GB)
    - Employs MULTI-PROMPT conditional captioning: three prompts targeting
      clothing, environment, and pose/action aspects separately
    - Merges all prompt responses into a single rich description
    - Supports batch processing with checkpointing for large datasets
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import torch
from PIL import Image
from tqdm import tqdm
from transformers import BlipProcessor, BlipForConditionalGeneration

from src.config import (
    CAPTIONING_MODEL,
    CAPTION_PROMPTS,
    DEVICE,
    DTYPE,
    BATCH_SIZE_CAPTION,
    INDEX_CACHE_DIR,
)

logger = logging.getLogger(__name__)


class FashionCaptioner:
    """
    Generates descriptive captions for fashion images using BLIP.

    Uses MULTI-PROMPT captioning to extract different aspects:
      - Prompt 1 (clothing): What the person is wearing
      - Prompt 2 (scene): The background and environment
      - Prompt 3 (pose): What the person is doing

    All three caption fragments are merged into a single rich description
    that gives the attribute parser much more to work with compared to
    a single clothing-focused prompt.

    Attributes:
        model: The loaded BLIP model
        processor: The BLIP tokenizer/image processor
        device: Compute device (cpu/cuda)
        prompts: List of conditional prompts for multi-aspect captioning
        cache_path: Path to the caption cache JSON file
    """

    def __init__(self, model_name: str = CAPTIONING_MODEL):
        """
        Initialize the captioner by loading the BLIP model.

        Args:
            model_name: HuggingFace model identifier for BLIP
        """
        logger.info(f"Loading captioning model: {model_name}")
        logger.info(f"Device: {DEVICE}, Dtype: {DTYPE}")

        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=DTYPE,
        ).to(DEVICE)
        self.model.eval()

        self.device = DEVICE
        self.prompts = CAPTION_PROMPTS

        # Versioned cache — v2 uses multi-prompt captions
        self.cache_path = INDEX_CACHE_DIR / "captions_v2.json"

        logger.info(f"Captioning model loaded ({len(self.prompts)} prompts)")

    def _generate_with_prompt(self, image: Image.Image, prompt: str) -> str:
        """
        Generate a caption for a single image with a specific prompt.

        Args:
            image: PIL Image (RGB)
            prompt: Conditional text prompt to steer generation

        Returns:
            Generated caption string
        """
        inputs = self.processor(
            images=image,
            text=prompt,
            return_tensors="pt",
        ).to(self.device, self.model.dtype if self.device.type == "cuda" else torch.float32)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=75,
                num_beams=3,           # Beam search for higher quality
                repetition_penalty=1.5, # Avoid repetitive descriptions
            )

        caption = self.processor.decode(generated_ids[0], skip_special_tokens=True)
        return caption.strip()

    def caption_single(self, image_path: str) -> str:
        """
        Generate a comprehensive caption for a single image using multi-prompt.

        Uses multiple conditional prompts to capture different aspects
        of the image (clothing, environment, pose) and merges them into
        a single rich description.

        Args:
            image_path: Path to the image file

        Returns:
            Merged caption string describing clothing, scene, and pose
        """
        image = Image.open(image_path).convert("RGB")

        captions = []
        for prompt in self.prompts:
            try:
                caption = self._generate_with_prompt(image, prompt)
                captions.append(caption)
            except Exception as e:
                logger.warning(f"Prompt '{prompt}' failed for {image_path}: {e}")
                continue

        # Merge all prompt captions into a single description.
        # Each caption often starts with the prompt prefix, so they're
        # naturally different aspects of the image.
        merged = " . ".join(captions)
        return merged

    def caption_batch(
        self,
        image_paths: List[str],
        use_cache: bool = True,
    ) -> Dict[str, str]:
        """
        Generate captions for a batch of images with caching support.

        Processes images one at a time (BLIP conditional generation doesn't
        support true batching easily), but caches results to disk so
        interrupted runs can be resumed.

        Args:
            image_paths: List of image file paths
            use_cache: If True, load/save captions from/to disk cache

        Returns:
            Dictionary mapping image filename → caption string
        """
        # Load existing cache if available
        captions: Dict[str, str] = {}
        if use_cache and self.cache_path.exists():
            with open(self.cache_path, "r") as f:
                captions = json.load(f)
            logger.info(f"Loaded {len(captions)} cached captions")

        # Determine which images still need captioning
        remaining = [
            p for p in image_paths
            if Path(p).name not in captions
        ]

        if not remaining:
            logger.info("All images already captioned (loaded from cache)")
            return captions

        logger.info(
            f"Captioning {len(remaining)} images with {len(self.prompts)} prompts "
            f"({len(captions)} cached)"
        )

        for i, img_path in enumerate(tqdm(remaining, desc="Captioning images")):
            try:
                caption = self.caption_single(img_path)
                captions[Path(img_path).name] = caption
            except Exception as e:
                logger.warning(f"Failed to caption {img_path}: {e}")
                captions[Path(img_path).name] = ""

            # Periodic checkpoint save (every 50 images)
            if use_cache and (i + 1) % 50 == 0:
                self._save_cache(captions)

        # Final save
        if use_cache:
            self._save_cache(captions)

        return captions

    def _save_cache(self, captions: Dict[str, str]):
        """Save caption cache to disk."""
        with open(self.cache_path, "w") as f:
            json.dump(captions, f, indent=2)
        logger.debug(f"Saved {len(captions)} captions to cache")


if __name__ == "__main__":
    """Quick test: caption a single image."""
    import sys
    logging.basicConfig(level=logging.INFO)

    captioner = FashionCaptioner()

    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        # Use the first image in the dataset
        from src.config import IMAGE_DIR
        img_path = str(next(IMAGE_DIR.glob("*.jpg")))

    caption = captioner.caption_single(img_path)
    print(f"\nImage: {img_path}")
    print(f"Caption: {caption}")
