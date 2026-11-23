"""Summarize one checkpoint's trials on one corpus with equal motion-family weights."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

FAMILIES = {"locomotion", "turns", "floor", "upper_body", "jumping"}
METRICS = (
  "primary_success",
  "tight_success",
  "loose_success",
  "completed",
  "coverage",
  "path_m_mean",
  "heading_deg_mean",
  "pose_m_mean",
  "joint_rmse_rad_mean",
  "inference_ms_p95",
  "joint_step_rms_rad",
  "saturation_mean",
)


def read(path):
  with path.open() as f:
    return list(csv.DictReader(f))


def exclusions(overlap, source, campaign):
  relevant = (
    {"both_validation", "matched_train"}
    if campaign == "matched"
    else {"both_validation", "supermimic_native", "wbc_native"}
  )
  return {
    r["motion"]
    for r in read(overlap)
    if r["source"] == source and r["flag"] == "1" and r["library"] in relevant
  }


def aggregate(rows):
  # Each input schedule is complete and has exactly one trial per motion and revision.
  per_family = defaultdict(list)
  seen = set()
  for r in rows:
    k = (r["motion"], r["revision"])
    if k in seen:
      raise ValueError(f"Duplicate {k}")
    seen.add(k)
    per_family[r["family"]].append(r)
  if set(per_family) != FAMILIES:
    raise ValueError("Missing motion family")
  revisions = {r["revision"] for r in rows}
  if len(seen) != len(revisions) * len({k[0] for k in seen}):
    raise ValueError("Missing paired trials")
  families = {
    f: {m: mean(float(x[m]) for x in items) for m in METRICS}
    for f, items in per_family.items()
  }
  return {m: mean(v[m] for v in families.values()) for m in METRICS}, families


def summarize(rows):
  grouped = defaultdict(list)
  for r in rows:
    grouped[r["task"], r["checkpoint"], int(r["rate"]), int(r["preview_steps"])].append(
      r
    )
  result = []
  for (task, ckpt, rate, preview), items in sorted(grouped.items()):
    macro, families = aggregate(items)
    result.append(
      dict(
        task=task,
        checkpoint=ckpt,
        rate=rate,
        preview_steps=preview,
        n=len(items),
        **macro,
        families=families,
      )
    )
  return result


def planner(schedules):
  best = max(s["primary_success"] for s in schedules)
  return min(
    (s for s in schedules if s["primary_success"] >= best - 0.05 - 1e-12),
    key=lambda s: (s["rate"], s["preview_steps"]),
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("scores", type=Path)
  p.add_argument("overlap", type=Path)
  p.add_argument("output", type=Path)
  p.add_argument("--source", choices=["bones", "lafan"], required=True)
  p.add_argument("--campaign", choices=["matched", "existing"], required=True)
  a = p.parse_args()
  omitted = exclusions(a.overlap, a.source, a.campaign)
  rows = [r for r in read(a.scores) if r["motion"] not in omitted]
  out = summarize(rows)
  a.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
  main()
