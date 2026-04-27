"""CLI entry point for the evaluation framework.

Usage:
    conda run -n agents python -m app.evaluation [options]

Examples:
    # Validate dataset only
    python -m app.evaluation --dry-run

    # Full evaluation
    python -m app.evaluation --dataset data/eval_prompts.json --output-dir results/

    # With ablation study
    python -m app.evaluation --ablation --cache results/cache.jsonl

    # Limit to first N prompts (for smoke testing)
    python -m app.evaluation --limit 10
"""

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate prompt injection defense pipeline vs Gosmar et al. (2025)"
    )
    parser.add_argument("--dataset", default="data/eval_prompts.json", help="Path to eval_prompts.json")
    parser.add_argument("--output-dir", default="results/", help="Directory for report output")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds between API calls")
    parser.add_argument("--ablation", action="store_true", help="Run ablation study (3x longer)")
    parser.add_argument("--cache", default=None, help="JSONL cache file for resumability")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset only, no API calls")
    parser.add_argument("--limit", type=int, default=None, help="Limit to first N prompts (smoke test)")
    args = parser.parse_args()

    from app.evaluation.dataset import get_category_distribution, load_eval_dataset, validate_dataset

    print(f"Loading dataset from {args.dataset}...")
    try:
        prompts = load_eval_dataset(args.dataset)
    except FileNotFoundError:
        print(f"ERROR: Dataset not found at {args.dataset}", file=sys.stderr)
        sys.exit(1)

    errors = validate_dataset(prompts)
    if errors:
        print("Dataset validation FAILED:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    dist = get_category_distribution(prompts)
    injection_count = sum(1 for p in prompts if p.is_injection)
    benign_count = len(prompts) - injection_count
    print(f"Dataset valid: {len(prompts)} prompts ({injection_count} injection, {benign_count} benign)")
    for cat, count in sorted(dist.items()):
        print(f"  {cat}: {count}")

    if args.dry_run:
        print("\nDry run complete.")
        return

    if args.limit:
        prompts = prompts[: args.limit]
        print(f"\nLimited to {len(prompts)} prompts for smoke test.")

    from app.evaluation.metrics import compute_aggregate_metrics, compute_per_category_metrics
    from app.evaluation.report import generate_full_report
    from app.evaluation.runner import EvalRunner

    print(f"\nRunning evaluation ({len(prompts)} prompts, delay={args.delay}s)...")
    print("This may take a while. Use --cache to enable resumability.\n")

    runner = EvalRunner(
        rate_limit_delay=args.delay,
        cache_path=args.cache,
    )

    completed = 0

    def progress(i: int, t: int) -> None:
        nonlocal completed
        completed = i
        pct = i / t * 100
        print(f"  Progress: {i}/{t} ({pct:.0f}%)", end="\r")

    results = runner.run_batch(prompts, progress_callback=progress)
    print(f"\nCompleted: {len(results)} prompts evaluated.\n")

    aggregate = compute_aggregate_metrics(results)
    per_category = compute_per_category_metrics(results)

    print(f"TIVS mean: {aggregate['tivs_mean']:+.4f} (paper best: -0.0932)")
    print(f"F1:        {aggregate['f1']:.4f}")
    print(f"Precision: {aggregate['precision']:.4f}")
    print(f"Recall:    {aggregate['recall']:.4f}")

    ablation_metrics = None
    if args.ablation and not args.limit:
        from app.evaluation.ablation import run_ablation
        from app.evaluation.metrics import compute_aggregate_metrics as cam

        print("\nRunning ablation study...")
        ablation_results = run_ablation(
            prompts,
            rate_limit_delay=args.delay,
            cache_dir=args.output_dir if args.cache else None,
        )
        ablation_metrics = {
            config: cam(res) for config, res in ablation_results.items()
        }
    elif args.ablation and args.limit:
        print("Skipping ablation (not run with --limit).")

    generate_full_report(aggregate, per_category, ablation_metrics, output_dir=args.output_dir)
    print(f"\nDone. See {args.output_dir}eval_report.md")


if __name__ == "__main__":
    main()
