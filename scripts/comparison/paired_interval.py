"""Paired source-cluster bootstrap for two sets of selected test trials."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from summarize import FAMILIES, exclusions, read


def samples(files, task, rate, horizon, omitted):
  out = defaultdict(list)
  for seed, path in enumerate(files):
    for r in read(path):
      if r["split"] != "test":
        raise ValueError("Expected test trials")
      if (
        r["motion"] in omitted
        or r["task"] != task
        or (int(r["rate"]), int(r["preview_steps"])) != (rate, horizon)
      ):
        continue
      out[seed, r["family"], r["source"], r["motion"], r["revision"]].append(
        float(r["primary_success"])
      )
  if any(len(v) != 1 for v in out.values()):
    raise ValueError("Duplicate trial")
  return {k: v[0] for k, v in out.items()}


def interval(left, right):
  if left.keys() != right.keys() or not left:
    raise ValueError("Unpaired or empty test")
  rng = np.random.default_rng(20261123)
  seeds = sorted({k[0] for k in left})
  n = len(seeds)
  if {k[1] for k in left} != FAMILIES:
    raise ValueError("Missing family")
  seed_draws = rng.integers(n, size=(10000, n))
  result = np.zeros(10000)
  point = 0
  for family in sorted(FAMILIES):
    sources = sorted({k[2] for k in left if k[1] == family})
    source_draws = rng.integers(len(sources), size=(10000, len(sources)))
    sums = np.zeros((n, len(sources)))
    counts = np.zeros_like(sums)
    for j, source in enumerate(sources):
      for i, seed in enumerate(seeds):
        keys = [k for k in left if k[:3] == (seed, family, source)]
        sums[i, j] = sum(left[k] - right[k] for k in keys)
        counts[i, j] = len(keys)
    if np.any(counts == 0):
      raise ValueError("Incomplete seed/source design")
    point += np.mean(sums.sum(1) / counts.sum(1)) / len(FAMILIES)
    picks = (seed_draws[:, :, None], source_draws[:, None, :])
    result += np.mean(sums[picks].sum(2) / counts[picks].sum(2), axis=1) / len(FAMILIES)
  return dict(
    difference=point,
    percentile95=np.quantile(result, [0.025, 0.975]).tolist(),
    replicates=len(result),
    training_seeds=n,
    pairs_per_seed=len(left) // n,
    source_performances=len({k[2] for k in left}),
  )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("overlap", type=Path)
  p.add_argument("--campaign", choices=["matched", "existing"], required=True)
  p.add_argument("--source", choices=["bones", "lafan"], required=True)
  for side in ("left", "right"):
    p.add_argument(
      "--" + side,
      nargs="+",
      type=Path,
      required=True,
      help="Per-seed CSVs, in matching order",
    )
    p.add_argument("--" + side + "-task", required=True)
    p.add_argument("--" + side + "-planner", nargs=2, type=int, required=True)
  a = p.parse_args()
  omitted = exclusions(a.overlap, a.source, a.campaign)
  print(
    json.dumps(
      interval(
        samples(a.left, a.left_task, *a.left_planner, omitted),
        samples(a.right, a.right_task, *a.right_planner, omitted),
      ),
      indent=2,
    )
  )
