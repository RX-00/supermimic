"""Verify checkpoint identity and extract native reproduction outcomes from both evaluators."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def digest(p):
  with p.open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, rows):
  with path.open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  for k in ("native", "original", "output"):
    p.add_argument(k, type=Path)
  a = p.parse_args()
  native = []
  for fp in sorted(a.original.glob("*/evaluation/results.json")):
    old = json.loads(fp.read_text())
    task = old["task"]
    rp = a.native / "wbc" / task / "results.json"
    new = json.loads(rp.read_text())
    if (
      old["checkpoint_sha256"] != new["checkpoint_sha256"]
      or old["data_sha256"] != new["data_sha256"]
    ):
      raise ValueError(task)
    first, second = old["trials"], new["trials"]
    for x, y in zip(first, second, strict=True):
      keys = ("name", "suite", "start", "steps")
      if any(x[k] != y[k] for k in keys):
        raise ValueError("Trial specifications differ")
      native.append(
        dict(
          task=task,
          checkpoint=new["checkpoint_sha256"],
          **{k: x[k] for k in keys},
          original_status=x["status"],
          repeat_status=y["status"],
          original_observed=x["observed_steps"],
          repeat_observed=y["observed_steps"],
          repeat_anchor_drift_m=y["metrics"]["anchor_drift_m"],
          original_record=digest(fp),
          repeat_record=digest(rp),
        )
      )
  if len(native) != 240:
    raise ValueError("Expected six sets of forty native WBC trials")
  write(a.output / "native-wbc.csv", native)
  sm = []
  for f in sorted(a.native.glob("sweep-*/report.json")):
    d = json.loads(f.read_text())
    if not d["complete"] or d["evaluated_motions"] != d["loaded_motions"]:
      raise ValueError(f)
    sm.append(
      dict(
        sweep=f.parent.name,
        actor=d["checkpoint_sha256"]["actor.pt"],
        **{
          k: d[k]
          for k in (
            "evaluated_motions",
            "failed_motions",
            "mean_normalized_return",
            "expected_steps",
            "executed_steps",
          )
        },
        report_sha256=digest(f),
        clips_sha256=digest(f.with_name("clips.jsonl")),
      )
    )
  write(a.output / "native-supermimic.csv", sm)


if __name__ == "__main__":
  main()
