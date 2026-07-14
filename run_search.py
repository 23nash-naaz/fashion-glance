"""
Run Search — CLI for Querying the Fashion Image Index
=======================================================

This script provides the search interface (Part B of the assignment).
It accepts natural language queries and returns the top-K matching images.

Usage:
    python run_search.py "A person in a bright yellow raincoat"
    python run_search.py "Professional business attire" --top-k 10
    python run_search.py --eval                          # Run all evaluation queries
    python run_search.py --compare "red tie white shirt" # Compare vs vanilla CLIP
    python run_search.py --interactive                   # Interactive search mode
"""

import argparse
import logging
import sys
from pathlib import Path

from src.config import FINAL_TOP_K
from src.retriever.search_engine import SearchEngine


def main():
    parser = argparse.ArgumentParser(
        description="Search the fashion image index with natural language queries",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "query",
        nargs="?",
        default=None,
        help="Natural language search query",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=FINAL_TOP_K,
        help=f"Number of results to return (default: {FINAL_TOP_K})",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run all evaluation queries from the assignment",
    )
    parser.add_argument(
        "--compare",
        type=str,
        default=None,
        help="Compare our approach vs vanilla CLIP for the given query",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start interactive search mode",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed scoring breakdown",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Initialize search engine
    print("Loading search engine...")
    engine = SearchEngine()
    print("Ready!\n")

    if args.eval:
        # Run full evaluation
        from src.evaluation.evaluate import run_evaluation
        run_evaluation(engine=engine, top_k=args.top_k)

    elif args.compare:
        # Compare our approach vs vanilla CLIP
        _run_comparison(engine, args.compare, args.top_k)

    elif args.interactive:
        # Interactive mode
        _interactive_mode(engine, args.top_k, args.verbose)

    elif args.query:
        # Single query
        search_result = engine.search(args.query, top_k=args.top_k)
        _print_results(args.query, search_result)

    else:
        parser.print_help()


def _print_results(query: str, search_result: dict):
    """Pretty-print search results."""
    results = search_result["results"]
    decomp = search_result.get("decomposition", {})
    timing = search_result.get("timing", {})

    print(f"\n{'='*70}")
    print(f"  Query: \"{query}\"")
    print(f"  Sub-queries: {decomp.get('sub_queries', [])}")
    print(f"  Compositional: {decomp.get('has_composition', False)}")
    print(f"  Results: {len(results)}")
    if timing:
        print(f"  Latency: {timing.get('total_ms', 0):.0f}ms")
    print(f"{'='*70}")

    for i, r in enumerate(results):
        meta = r["metadata"]
        breakdown = r.get("score_breakdown", {})
        print(f"\n  [{i+1}] {r['id']}")
        print(f"      Score: {r['final_score']:.4f}")
        if breakdown:
            print(
                f"      Breakdown: dense={breakdown.get('dense_norm', 0):.3f}, "
                f"attr={breakdown.get('attr_norm', 0):.3f}, "
                f"text={breakdown.get('text_norm', 0):.3f}"
            )
        print(f"      Color: {meta.get('color', '?')} (all: {meta.get('all_colors', '?')})")
        print(f"      Type: {meta.get('clothing_type', '?')} (all: {meta.get('all_clothing_types', '?')})")
        print(f"      Env: {meta.get('environment', '?')} (all: {meta.get('all_environments', '?')})")
        print(f"      Pairs: {meta.get('color_garment_pairs', '?')}")
        print(f"      Caption: {r.get('caption', 'N/A')[:100]}")


def _run_comparison(engine: SearchEngine, query: str, top_k: int):
    """Run and display side-by-side comparison."""
    ours = engine.search(query, top_k=top_k)
    vanilla = engine.search_vanilla(query, top_k=top_k)

    print(f"\n{'='*70}")
    print(f"  COMPARISON: \"{query}\"")
    print(f"{'='*70}")

    print(f"\n  {'Our Approach':<40} {'Vanilla CLIP':<40}")
    print(f"  {'-'*40} {'-'*40}")

    ours_results = ours["results"]
    vanilla_results = vanilla["results"]

    for i in range(max(len(ours_results), len(vanilla_results))):
        left = ""
        right = ""

        if i < len(ours_results):
            r = ours_results[i]
            left = f"{r['id'][:25]} ({r['final_score']:.3f})"
        if i < len(vanilla_results):
            r = vanilla_results[i]
            right = f"{r['id'][:25]} ({r['final_score']:.3f})"

        print(f"  {i+1}. {left:<40} {right:<40}")


def _interactive_mode(engine: SearchEngine, top_k: int, verbose: bool):
    """Run an interactive search loop."""
    print("Interactive Fashion Search")
    print("Type your query and press Enter. Type 'quit' to exit.\n")

    while True:
        try:
            query = input("Search: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if not query:
            continue

        result = engine.search(query, top_k=top_k)
        _print_results(query, result)
        print()


if __name__ == "__main__":
    main()
