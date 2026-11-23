"""Reduce checksummed 50 Hz trial traces under the comparison's frozen rules."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

LIMITS = {"path_m": 0.60, "heading_deg": 45.0, "pose_m": 0.12}
SCALES = {"tight": 0.75, "primary": 1.0, "loose": 1.25}
GRACE_FRAMES = 15
EXCURSION_FRACTION = 0.20


def longest(mask):
  boundaries = np.diff(np.r_[False, mask, False].astype(int))
  lengths = np.flatnonzero(boundaries == -1) - np.flatnonzero(boundaries == 1)
  return int(lengths.max(initial=0))


def score(path):
  r = json.loads(path.read_text())
  trace = path.with_name("trace.npz")
  with trace.open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != r["trace_sha256"]:
      raise ValueError(f"Trace digest mismatch in {trace}")
  n, planned = r["observed"], r["planned"]
  finished = r["status"] == "completed"
  if (
    not 0 < n <= planned
    or r["status"] not in ("completed", "fall")
    or (finished and n != planned)
  ):
    raise ValueError(f"Inconsistent terminal record in {path}")
  keys = (
    "task",
    "checkpoint",
    "split",
    "family",
    "source",
    "motion",
    "rate",
    "preview_steps",
    "revision",
    "planned",
    "observed",
    "status",
    "reference_sha256",
    "trace_sha256",
  )
  row = {k: r[k] for k in keys}
  row.update(completed=int(finished), coverage=n / planned)
  with np.load(trace) as z:
    data = {
      k: z[k]
      for k in (*LIMITS, "joint_rmse_rad", "inference_ms", "saturation", "action")
    }
    if any(len(v) != n or not np.isfinite(v).all() for v in data.values()):
      raise ValueError(f"Invalid samples in {path}")
    for k in (*LIMITS, "joint_rmse_rad", "inference_ms"):
      row[k + "_mean"] = float(data[k].mean())
      row[k + "_p95"] = float(np.percentile(data[k], 95))
      row[k + "_max"] = float(data[k].max())
    row["deadline_misses"] = int((data["inference_ms"] > 20).sum())
    row["saturation_mean"] = float(data["saturation"].mean())
    # Network outputs use different scales. Compare actual joint movement as well.
    dq = np.diff(np.vstack((z["initial"][7:], z["qpos"][:, 7:])), axis=0)
    row["joint_step_rms_rad"] = float(np.sqrt(np.mean(dq**2)))
    row["action_delta_rms"] = (
      float(np.sqrt(np.mean(np.diff(data["action"], axis=0) ** 2))) if n > 1 else ""
    )
    for label, scale in SCALES.items():
      bad = np.logical_or.reduce(
        [data[k] > limit * scale for k, limit in LIMITS.items()]
      )
      run = longest(bad)
      row[label + "_longest_frames"] = run
      row[label + "_outside_fraction"] = float(bad.mean())
      row[label + "_success"] = int(
        finished and run <= GRACE_FRAMES and bad.sum() <= EXCURSION_FRACTION * planned
      )
  return row


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("root", type=Path)
  parser.add_argument("output", type=Path)
  parser.add_argument("--split", required=True, choices=["validation", "test"])
  args = parser.parse_args()
  paths = sorted(args.root.rglob("trial.json"))
  if not paths:
    raise ValueError(f"No trials in {args.root}")
  args.output.parent.mkdir(parents=True, exist_ok=True)
  tmp = args.output.with_suffix(".tmp")
  with tmp.open("w") as f:
    for i, path in enumerate(paths):
      row = score(path)
      if row["split"] != args.split:
        raise ValueError(f"Unexpected split in {path}")
      if i == 0:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
      writer.writerow(row)
  tmp.replace(args.output)
  print(f"{len(paths)} trials -> {args.output}", flush=True)


if __name__ == "__main__":
  main()
