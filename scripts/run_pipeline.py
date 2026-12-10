#!/usr/bin/env python3
"""
Unified 4-Phase Reel Editor Pipeline
Runs:
  1. analyze_reference.py -> work/reference_blueprint.json (+ audio & template clips)
  2. analyze_media.py     -> work/media_inventory.json
  3. plan_edit.py         -> work/edit_plan.json
  4. render_reel.py       -> output/reel-exact.mp4
  5. compare_reels.py     -> work/critique_report.json + output/comparison_strip.jpg
     (If score < threshold and adjustments exist, patches edit_plan.json and re-renders once)
  6. render_reel.py       -> output/reel-aesthetic-pro.mp4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_py(script: Path, args: list[str]) -> None:
    subprocess.run([sys.executable, str(script), *args], check=True)


def apply_adjustments(plan_path: Path, report_path: Path) -> bool:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("passed") or not report.get("adjustments"):
        return False

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    adj_by_seg = {a["segment_index"]: a for a in report["adjustments"]}
    changed = False

    for variant_key in ("exact_plan", "aesthetic_pro_plan"):
        for slot in plan[variant_key]["slots"]:
            adj = adj_by_seg.get(slot["index"])
            if not adj:
                continue
            if adj["issue"] == "brightness_mismatch":
                cur = float(slot["color_grade"]["brightness_delta"])
                slot["color_grade"]["brightness_delta"] = round(
                    max(-0.25, min(0.25, cur + float(adj["suggested_brightness_delta"]))), 3
                )
                changed = True

    if changed:
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 4-phase AI Reel Editor pipeline")
    parser.add_argument("--reference", required=True, help="Path to reference reel (.mp4/.mov)")
    parser.add_argument("--media-dir", required=True, help="Directory of user photos & videos")
    parser.add_argument("--work-dir", default="work", help="Working artifacts directory")
    parser.add_argument("--out-dir", default="output", help="Final output reels directory")
    parser.add_argument("--threshold", type=float, default=85.0, help="Critique passing score")
    args = parser.parse_args()

    scripts_dir = Path(__file__).resolve().parent
    work_dir = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    blueprint = work_dir / "reference_blueprint.json"
    inventory = work_dir / "media_inventory.json"
    plan = work_dir / "edit_plan.json"
    critique = work_dir / "critique_report.json"
    strip = out_dir / "comparison_strip.jpg"

    run_py(scripts_dir / "analyze_reference.py", ["--video", args.reference, "--out", str(blueprint)])
    run_py(scripts_dir / "analyze_media.py", ["--media-dir", args.media_dir, "--out", str(inventory)])
    run_py(scripts_dir / "plan_edit.py", ["--blueprint", str(blueprint), "--inventory", str(inventory), "--out", str(plan)])

    # Render exact first and critique against reference
    run_py(scripts_dir / "render_reel.py", ["--plan", str(plan), "--out-dir", str(out_dir), "--variant", "exact"])
    run_py(
        scripts_dir / "compare_reels.py",
        [
            "--reference",
            args.reference,
            "--candidate",
            str(out_dir / "reel-exact.mp4"),
            "--blueprint",
            str(blueprint),
            "--out-report",
            str(critique),
            "--out-strip",
            str(strip),
            "--threshold",
            str(args.threshold),
        ],
    )

    if apply_adjustments(plan, critique):
        print("Applying critique adjustments and re-rendering exact reel...")
        run_py(scripts_dir / "render_reel.py", ["--plan", str(plan), "--out-dir", str(out_dir), "--variant", "exact"])
        run_py(
            scripts_dir / "compare_reels.py",
            [
                "--reference",
                args.reference,
                "--candidate",
                str(out_dir / "reel-exact.mp4"),
                "--blueprint",
                str(blueprint),
                "--out-report",
                str(critique),
                "--out-strip",
                str(strip),
                "--threshold",
                str(args.threshold),
            ],
        )

    # Render elevated aesthetic_pro reel
    run_py(scripts_dir / "render_reel.py", ["--plan", str(plan), "--out-dir", str(out_dir), "--variant", "aesthetic_pro"])
    print("\nPipeline complete!")
    print(f"  1) Exact Reel:         {out_dir / 'reel-exact.mp4'}")
    print(f"  2) Aesthetic Pro Reel: {out_dir / 'reel-aesthetic-pro.mp4'}")
    print(f"  3) Comparison Strip:   {strip}")
    print(f"  4) Critique Report:    {critique}")


if __name__ == "__main__":
    main()
