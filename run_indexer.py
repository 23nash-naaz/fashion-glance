"""
Run Indexer — CLI for Building the Fashion Image Index
=======================================================

This script builds the complete search index (Part A of the assignment).
It processes images through the full pipeline:
    Image → BLIP Caption → FashionSigLIP Embedding → ChromaDB

Usage:
    python run_indexer.py                    # Index default 1000 images
    python run_indexer.py --max-images 500   # Index 500 images
    python run_indexer.py --max-images 0     # Index ALL images
    python run_indexer.py --force-rebuild    # Delete existing index first
    python run_indexer.py --stats            # Show index statistics only
"""

import argparse
import logging
import sys
import time

from src.config import print_config, MAX_IMAGES
from src.indexer.index_builder import IndexBuilder


def main():
    parser = argparse.ArgumentParser(
        description="Build the fashion image search index",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=MAX_IMAGES,
        help=f"Maximum number of images to index (0 = all, default: {MAX_IMAGES})",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Delete existing index and rebuild from scratch",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show index statistics without building",
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    print_config()

    builder = IndexBuilder()

    if args.stats:
        stats = builder.get_index_stats()
        print("\nIndex Statistics:")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        return

    # Build the index
    max_img = args.max_images if args.max_images > 0 else None
    image_paths = builder.discover_images(max_images=max_img)

    print(f"\n{'='*60}")
    print(f"  Starting Index Build")
    print(f"  Images: {len(image_paths)}")
    print(f"  Force rebuild: {args.force_rebuild}")
    print(f"{'='*60}\n")

    start_time = time.time()
    collection = builder.build_index(
        image_paths=image_paths,
        force_rebuild=args.force_rebuild,
    )
    elapsed = time.time() - start_time

    print(f"\n{'='*60}")
    print(f"  Index Build Complete!")
    print(f"  Total images indexed: {collection.count()}")
    print(f"  Time elapsed: {elapsed:.1f}s ({elapsed/len(image_paths):.2f}s/image)")
    print(f"{'='*60}")

    # Show stats
    stats = builder.get_index_stats()
    print("\nAttribute Distribution (sample):")
    for k, v in stats.items():
        if k != "total_images":
            print(f"  {k}:")
            if isinstance(v, dict):
                for attr, count in list(v.items())[:5]:
                    print(f"    {attr}: {count}")


if __name__ == "__main__":
    main()
