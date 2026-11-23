"""Check the causal prefix and measure post-publication effects in paired test traces."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
  p = argparse.ArgumentParser(description=__doc__)
  for k in ("root", "selection", "output"):
    p.add_argument(k, type=Path)
  a = p.parse_args()
  chosen = json.loads(a.selection.read_text())
  rows = []
  for task, setting in chosen.items():
    base = a.root / task
    condition = f"{setting['rate']}hz-{setting['preview_steps']}steps-"
    for folder in sorted((base / (condition + "none")).iterdir()):
      other = base / (condition + "slow") / folder.name
      r = json.loads((folder / "trial.json").read_text())
      s = json.loads((other / "trial.json").read_text())
      for key in (
        "checkpoint",
        "motion",
        "planned",
        "reference_sha256",
        "revision_tick",
      ):
        if r[key] != s[key]:
          raise ValueError(f"Inconsistent paired {key} in {folder}")
      tick = r["revision_tick"]
      observed = min(r["observed"], s["observed"])
      prefix = min(tick, observed)
      with np.load(folder / "trace.npz") as z, np.load(other / "trace.npz") as revised:
        np.testing.assert_array_equal(z["qpos"][:prefix], revised["qpos"][:prefix])
        np.testing.assert_array_equal(z["action"][:prefix], revised["action"][:prefix])
        if observed <= tick and (r["observed"], r["status"]) != (
          s["observed"],
          s["status"],
        ):
          raise ValueError(
            f"Terminal status differs before packet publication in {folder}"
          )
        paired = observed - tick
        rows.append(
          dict(
            task=task,
            motion=r["motion"],
            family=r["family"],
            prefix_frames=prefix,
            reached_revision=int(paired > 0),
            paired_post_frames=max(0, paired),
            unchanged_status=r["status"],
            slow_status=s["status"],
            path_change_m=(
              float(
                (revised["path_m"][tick:observed] - z["path_m"][tick:observed]).mean()
              )
              if paired > 0
              else ""
            ),
            unchanged_coverage=r["observed"] / r["planned"],
            slow_coverage=s["observed"] / s["planned"],
          )
        )
  with a.output.open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
  main()
