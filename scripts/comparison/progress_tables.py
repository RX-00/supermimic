"""Build reproducible matched-run cost, validation and test tables from available milestones."""

import argparse
import csv
import gzip
import io
import json
import re
from datetime import datetime
from pathlib import Path

from summarize import exclusions, read, summarize


def cluster_hours(record):
  _, mtime, start = record.read_text().splitlines()
  previous = record.with_name("prior-allocation-seconds.txt")
  seconds = int(previous.read_text()) if previous.is_file() else 0
  return (seconds + int(mtime) - datetime.fromisoformat(start).timestamp()) / 3600


def write(path, rows):
  fields = list(rows[0])
  with path.open("wb") as raw:
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as zipped:
      with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("run", type=Path)
  p.add_argument("docs", type=Path)
  a = p.parse_args()
  tables = a.run / "tables"
  sroot = a.run / "supermimic-matched-20261120"
  all_trials = {"validation": [], "test": []}
  curves = []
  meta = {}
  for file in sorted(tables.glob("*.csv")):
    match = re.fullmatch(
      r"(selected-test-|test-)?(sm|wbc)-seed-(\d+)-iteration-(\d+)-(bones|lafan)(?:-\d+hz-\d+steps)?",
      file.stem,
    )
    if not match:
      continue
    _, pipeline, seed, iteration, source = match.groups()
    seed, step = int(seed), int(iteration)
    rows = read(file)
    partition = rows[0]["split"]
    identity = dict(pipeline=pipeline, seed=seed, iteration=step, corpus=source)
    for r in rows:
      key = (
        partition,
        pipeline,
        seed,
        step,
        source,
        r["motion"],
        r["rate"],
        r["preview_steps"],
        r["revision"],
      )
      if key in meta:
        # Repeated nominal runs can differ in wall clock timing.
        if any(
          meta[key][k] != r[k]
          for k in (
            "checkpoint",
            "status",
            "observed",
            "primary_success",
            "path_m_mean",
          )
        ):
          raise ValueError(f"Conflicting paired test trials: {key}")
        continue
      meta[key] = r
      all_trials[partition].append(dict(**identity, **r))
    omitted = exclusions(a.docs / "overlap.csv", source, "matched")
    selected = [r for r in rows if r["motion"] not in omitted]
    if pipeline == "wbc":
      record = (
        a.run
        / "wbc-matched"
        / f"seed-{seed}"
        / f"iteration-{step:06}"
        / "cluster-checkpoint.txt"
      )
      hours = cluster_hours(record)
    else:
      root = sroot / f"seed-{seed}"
      (snap,) = root.glob(f"logs/*/*/iteration-{step:06}/snapshot.json")
      hours = (
        snap.stat().st_mtime - json.loads((root / "status.json").read_text())["started"]
      ) / 3600
    for s in summarize(selected):
      s.pop("families")
      curves.append(dict(**identity, partition=partition, hours=hours, **s))
  for partition, rows in all_trials.items():
    write(a.docs / "data" / f"matched-{partition}.csv.gz", rows)
  # Collapse repeated identical schedule summaries from separate output roots.
  distinct = {}
  for r in curves:
    key = tuple(
      r[k]
      for k in (
        "pipeline",
        "seed",
        "iteration",
        "corpus",
        "partition",
        "rate",
        "preview_steps",
      )
    )
    if key in distinct and distinct[key]["primary_success"] != r["primary_success"]:
      raise ValueError(key)
    distinct[key] = r
  write(a.docs / "data/matched-schedules.csv.gz", list(distinct.values()))


if __name__ == "__main__":
  main()
