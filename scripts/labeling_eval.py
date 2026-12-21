"""Coordinator CLI for blind Threads labeling (§6 LABELING_TASK.md, §5.3 SPEC.md).

Run:
  .venv/bin/python -m scripts.labeling_eval \
    --r1 reviewer-1-done.xlsx --r2 reviewer-2-done.xlsx \
    [--llm llm-annotator.xlsx] [--key coordinator-key.json] \
    [--adjudicated adjudicated.json] \
    [--output-json report.json] [--output-md report.md]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from engine.labeling import (
    compare_with_llm,
    compute_agreement,
    evaluate_detection_model,
    generate_demo_labeling_package,
    parse_coordinator_key,
    parse_reviewer_workbook,
    render_evaluation_markdown,
    resolve_final_labels,
    validate_review,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate-demo", type=Path, help="Write synthetic demo package to directory")
    parser.add_argument("--r1", type=Path, help="Path to reviewer-1-done.xlsx")
    parser.add_argument("--r2", type=Path, help="Path to reviewer-2-done.xlsx")
    parser.add_argument("--llm", type=Path, help="Optional path to llm-annotator.xlsx")
    parser.add_argument("--key", type=Path, help="Optional path to coordinator-key.json")
    parser.add_argument("--adjudicated", type=Path, help="Optional JSON {code: {label, reason}}")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    args = parser.parse_args(argv)

    if args.generate_demo:
        args.generate_demo.mkdir(parents=True, exist_ok=True)
        pkg = generate_demo_labeling_package(prefill_done=True)
        for filename, content in pkg.items():
            (args.generate_demo / filename).write_bytes(content)
        print(f"Generated demo package in {args.generate_demo}")
        return

    if not args.r1 or not args.r2:
        parser.error("--r1 and --r2 are required unless --generate-demo is used")

    wb1 = parse_reviewer_workbook(args.r1)
    wb2 = parse_reviewer_workbook(args.r2)
    r1_map = {item.code: item for item in wb1.items}
    r2_map = {item.code: item for item in wb2.items}

    adjudications = json.loads(args.adjudicated.read_text(encoding="utf-8")) if args.adjudicated else {}
    agreement = compute_agreement(r1_map, r2_map)
    final_labels = resolve_final_labels(r1_map, r2_map, adjudications)

    if args.key or args.llm:
        try:
            validate_review(r1_map, r2_map, final_labels)
        except ValueError as exc:
            parser.error(str(exc))
    llm_report = None
    if args.llm:
        wb_llm = parse_reviewer_workbook(args.llm)
        llm = {i.code: i for i in wb_llm.items}
        try:
            validate_review(r1_map, r2_map, final_labels, llm=llm)
        except ValueError as exc:
            parser.error(str(exc))
        llm_report = compare_with_llm(final_labels, llm)

    model_report = None
    if args.key:
        try:
            key = parse_coordinator_key(args.key.read_bytes())
            validate_review(r1_map, r2_map, final_labels, key=key)
        except (ValueError, TypeError) as exc:
            parser.error(str(exc))
        model_report = evaluate_detection_model(
            final_labels,
            key,
            r1_items=r1_map,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
        )

    payload = {
        "final_labels": final_labels,
        "agreement": {k: v for k, v in agreement.items() if k != "disagreements"},
        "disagreements": [
            {k: v for k, v in d.items() if k not in ("profile_fields", "materials")}
            for d in agreement["disagreements"]
        ],
        "llm_comparison": llm_report,
        "model_evaluation": model_report,
    }
    markdown = render_evaluation_markdown(
        agreement,
        llm_comparison=llm_report,
        model_eval=model_report,
    )

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(markdown, encoding="utf-8")

    print(markdown)


if __name__ == "__main__":
    main()
