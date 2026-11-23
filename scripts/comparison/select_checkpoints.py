"""Select validated per-seed checkpoints and a single planner interface for each pipeline."""

import argparse
import json
import re
from pathlib import Path
from statistics import mean

from summarize import exclusions, planner, read, summarize


def select(tables, overlap, pipeline, milestones):
  costs = exclusions(overlap, "bones", "matched")
  external = exclusions(overlap, "lafan", "matched")
  curves = []
  interface = []
  for seed in (42, 43, 44):
    files = list(tables.glob(f"{pipeline}-seed-{seed}-iteration-*-bones.csv"))
    if len(files) != len(milestones):
      raise ValueError(f"Expected complete validation curve for seed {seed}")
    by_step = {}
    for file in sorted(files):
      step = int(re.search(r"iteration-(\d+)", file.name)[1])
      summaries = summarize([r for r in read(file) if r["motion"] not in costs])
      if [(s["rate"], s["preview_steps"]) for s in summaries] != [(5, 15), (5, 45)]:
        raise ValueError("Missing checkpoint selection conditions")
      by_step[step] = dict(
        seed=seed,
        step=step,
        checkpoint=summaries[0]["checkpoint"],
        success=mean(s["primary_success"] for s in summaries),
        path=mean(s["path_m_mean"] for s in summaries),
      )
    if set(by_step) != set(milestones):
      raise ValueError("Unexpected checkpoints")
    best = min(by_step.values(), key=lambda x: (-x["success"], x["path"], x["step"]))
    for c in by_step.values():
      curves.append(dict(**c, selected=c == best))
    path = tables / f"{pipeline}-seed-{seed}-iteration-{best['step']:06}-lafan.csv"
    interface.append(summarize([r for r in read(path) if r["motion"] not in external]))
  shared = []
  for group in zip(*interface, strict=True):
    rate, h = group[0]["rate"], group[0]["preview_steps"]
    if any(s["rate"] != rate or s["preview_steps"] != h for s in group):
      raise ValueError("Unpaired planner settings")
    shared.append(
      dict(
        rate=rate,
        preview_steps=h,
        primary_success=mean(s["primary_success"] for s in group),
      )
    )
  if len(shared) != 9:
    raise ValueError("Incomplete external validation sweep")
  return dict(curves=curves, planner_grid=shared, interface=planner(shared))


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  for k in ("tables", "overlap", "output"):
    p.add_argument(k, type=Path)
  p.add_argument("--pipeline", choices=["sm", "wbc"], required=True)
  a = p.parse_args()
  steps = (
    [10000, 50000, 100000, 150000, 200000, 250000, 300000]
    if a.pipeline == "sm"
    else [5000, 25000, 45000, 75000, 100000, 150000, 175000, 199999]
  )
  a.output.write_text(
    json.dumps(select(a.tables, a.overlap, a.pipeline, steps), indent=2) + "\n"
  )
