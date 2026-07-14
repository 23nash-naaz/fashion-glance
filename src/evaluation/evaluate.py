"""
Evaluation Module — Run Benchmark Queries and Visualize Results
================================================================

Runs the 5 evaluation queries from the assignment specification, displays
results as an image grid, and compares our approach vs the vanilla CLIP
baseline to demonstrate the improvement from compositional re-ranking.

Outputs:
  - Console: Score tables and decomposition details
  - results/ directory: Image grids saved as PNG files for the PDF writeup
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np

from src.config import EVAL_QUERIES, RESULTS_DIR
from src.retriever.search_engine import SearchEngine

logger = logging.getLogger(__name__)


def run_evaluation(
    engine: Optional[SearchEngine] = None,
    top_k: int = 5,
    save_grids: bool = True,
    compare_baseline: bool = True,
) -> List[Dict]:
    """
    Run all evaluation queries and generate result visualizations.

    Args:
        engine: Pre-initialized search engine (or will create one)
        top_k: Number of results per query
        save_grids: Whether to save result grids as images
        compare_baseline: Whether to also run vanilla CLIP baseline

    Returns:
        List of evaluation result dicts
    """
    if engine is None:
        engine = SearchEngine()

    all_results = []

    for eq in EVAL_QUERIES:
        print(f"\n{'='*70}")
        print(f"  Category: {eq['category']}")
        print(f"  Query: \"{eq['query']}\"")
        print(f"{'='*70}")

        # Our approach (full pipeline)
        search_result = engine.search(eq["query"], top_k=top_k)
        results = search_result["results"]
        decomposition = search_result["decomposition"]

        # Print decomposition details
        print(f"\n  Decomposition:")
        print(f"    Sub-queries: {decomposition.get('sub_queries', [])}")
        print(f"    Color-garment pairs: {decomposition.get('color_garment_pairs', [])}")
        print(f"    Compositional: {decomposition.get('has_composition', False)}")

        print(f"\n  Our Results:")
        for i, r in enumerate(results):
            meta = r["metadata"]
            breakdown = r.get("score_breakdown", {})
            print(
                f"    {i+1}. {r['id']} | final={r['final_score']:.4f} "
                f"(dense={breakdown.get('dense_norm', 0):.3f}, "
                f"attr={breakdown.get('attr_norm', 0):.3f}, "
                f"text={breakdown.get('text_norm', 0):.3f})"
            )
            print(
                f"       C:{meta.get('color','?')} | T:{meta.get('clothing_type','?')} | "
                f"E:{meta.get('environment','?')} | "
                f"AllC:{meta.get('all_colors','?')}"
            )

        eval_result = {
            "query_id": eq["id"],
            "category": eq["category"],
            "query": eq["query"],
            "results": results,
            "decomposition": decomposition,
            "timing": search_result.get("timing", {}),
        }

        # Vanilla baseline comparison
        if compare_baseline:
            vanilla_search = engine.search_vanilla(eq["query"], top_k=top_k)
            vanilla_results = vanilla_search["results"]
            eval_result["vanilla_results"] = vanilla_results

            print(f"\n  Vanilla CLIP Baseline:")
            for i, r in enumerate(vanilla_results):
                meta = r["metadata"]
                print(
                    f"    {i+1}. {r['id']} (score: {r['final_score']:.4f}) "
                    f"C:{meta.get('color','?')} | T:{meta.get('clothing_type','?')}"
                )

        all_results.append(eval_result)

        # Save visualization
        if save_grids:
            _save_result_grid(
                eval_result,
                output_dir=RESULTS_DIR,
                compare_baseline=compare_baseline,
            )

    # Print summary
    _print_summary(all_results)

    return all_results


def _save_result_grid(
    eval_result: Dict,
    output_dir: Path = RESULTS_DIR,
    compare_baseline: bool = True,
):
    """
    Save a visual grid of search results for a single query.

    Creates a figure with:
      - Top row: Our approach results (with scores)
      - Bottom row (if compare_baseline): Vanilla CLIP results

    Args:
        eval_result: Single evaluation result dict
        output_dir: Directory to save the grid image
        compare_baseline: Whether to include baseline comparison row
    """
    results = eval_result["results"]
    query = eval_result["query"]
    category = eval_result["category"]

    n_results = len(results)
    n_rows = 2 if (compare_baseline and "vanilla_results" in eval_result) else 1

    fig, axes = plt.subplots(
        n_rows, max(n_results, 1),
        figsize=(4 * n_results, 5 * n_rows),
    )

    if n_rows == 1 and n_results == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes[np.newaxis, :]
    elif n_results == 1:
        axes = axes[:, np.newaxis]

    fig.suptitle(
        f"[{category}] \"{query}\"",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Row 1: Our approach
    _draw_result_row(axes[0], results, "Ours")

    # Row 2: Vanilla baseline
    if n_rows == 2 and "vanilla_results" in eval_result:
        _draw_result_row(
            axes[1],
            eval_result["vanilla_results"],
            "Vanilla",
        )

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    output_path = output_dir / f"eval_{eval_result['query_id']}.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"  Saved: {output_path}")
    logger.info(f"Saved result grid: {output_path}")


def _draw_result_row(axes, results: List[Dict], title: str):
    """Draw a row of result images with scores and metadata."""
    for i, ax in enumerate(axes):
        if i < len(results):
            r = results[i]
            img_path = r["metadata"].get("image_path", "")

            if os.path.exists(img_path):
                try:
                    img = mpimg.imread(img_path)
                    ax.imshow(img)
                except Exception:
                    ax.text(0.5, 0.5, "Load Error", ha="center", va="center",
                            transform=ax.transAxes, fontsize=10)
            else:
                ax.text(0.5, 0.5, "Not Found", ha="center", va="center",
                        transform=ax.transAxes, fontsize=10)

            # Title with score breakdown
            score_text = f"Score: {r['final_score']:.3f}"
            breakdown = r.get("score_breakdown", {})
            if breakdown:
                score_text += (
                    f"\n(D:{breakdown.get('dense_norm', 0):.3f} "
                    f"A:{breakdown.get('attr_norm', 0):.3f} "
                    f"T:{breakdown.get('text_norm', 0):.3f})"
                )

            meta = r["metadata"]
            attr_text = (
                f"C:{meta.get('color', '?')} | "
                f"T:{meta.get('clothing_type', '?')} | "
                f"E:{meta.get('environment', '?')}"
            )

            ax.set_title(f"#{i+1} {score_text}\n{attr_text}", fontsize=8)
        else:
            ax.text(0.5, 0.5, "No result", ha="center", va="center",
                    transform=ax.transAxes)

        ax.axis("off")

    # Row label
    axes[0].set_ylabel(title, fontsize=10, fontweight="bold", rotation=0,
                       labelpad=80, va="center")


def _print_summary(all_results: List[Dict]):
    """Print a summary table of all evaluation results."""
    print(f"\n{'='*70}")
    print("EVALUATION SUMMARY")
    print(f"{'='*70}")
    print(f"{'Category':<25} {'Top-1 Score':<12} {'Color':<12} "
          f"{'Type':<15} {'Env':<12} {'AllColors':<20}")
    print("-" * 96)

    for er in all_results:
        if er["results"]:
            top = er["results"][0]
            meta = top["metadata"]
            print(
                f"{er['category']:<25} "
                f"{top['final_score']:<12.4f} "
                f"{meta.get('color', '?'):<12} "
                f"{meta.get('clothing_type', '?'):<15} "
                f"{meta.get('environment', '?'):<12} "
                f"{meta.get('all_colors', '?'):<20}"
            )
        else:
            print(f"{er['category']:<25} {'NO RESULTS':<12}")

    # Timing summary
    print(f"\nTiming:")
    for er in all_results:
        timing = er.get("timing", {})
        if timing:
            print(
                f"  {er['category']:<25} "
                f"total={timing.get('total_ms', 0):.0f}ms "
                f"(dense={timing.get('dense_retrieval_ms', 0):.0f}ms, "
                f"rerank={timing.get('reranking_ms', 0):.0f}ms)"
            )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    run_evaluation()
