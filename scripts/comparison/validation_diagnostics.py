"""Publish the separate SuperMimic duration and WBC late-checkpoint validation experiments."""

import argparse
import json
from pathlib import Path
from statistics import mean

from progress_tables import cluster_hours, write
from score import score
from summarize import exclusions, read, summarize

TAIL = (180000, 185000, 190000, 195000)


def summaries(rows, overlap):
  points = []
  for run, step, corpus in sorted(
    {(r["experiment"], int(r["iteration"]), r["corpus"]) for r in rows}
  ):
    omitted = exclusions(overlap, corpus, "matched")
    group = [
      r
      for r in rows
      if r["experiment"] == run
      and int(r["iteration"]) == step
      and r["corpus"] == corpus
    ]
    expected = 200 if corpus == "bones" else 288
    if len(group) != expected or any(r["split"] != "validation" for r in group):
      raise ValueError(f"Incomplete validation for {run} {step} {corpus}")
    data = summarize([r for r in group if r["motion"] not in omitted])
    fixed = (
      data
      if corpus == "bones"
      else [r for r in data if (r["rate"], r["preview_steps"]) == (2, 45)]
    )
    conditions = [(r["rate"], r["preview_steps"]) for r in fixed]
    assert conditions == ([(5, 15), (5, 45)] if corpus == "bones" else [(2, 45)])
    points.append(
      dict(
        experiment=run,
        seed=int(group[0]["seed"]),
        iteration=step,
        source=corpus,
        hours=float(group[0]["hours"]),
        checkpoint=fixed[0]["checkpoint"],
        success=mean(r["primary_success"] for r in fixed),
        completion=mean(r["completed"] for r in fixed),
        path_m=mean(r["path_m_mean"] for r in fixed),
      )
    )
  return points


def publish(run, doc):
  duration = run / "supermimic-matched-1m-20261125"
  training = duration / "seed-42"
  started = json.loads((training / "status.json").read_text())["started"]
  records = []
  for marker in sorted((duration / "validation/seed-42").glob("iteration-*/finished")):
    root = marker.parent
    step = int(root.name.split("-")[1])
    (snapshot,) = training.glob(f"logs/*/*/{root.name}/snapshot.json")
    hours = (snapshot.stat().st_mtime - started) / 3600
    for corpus in ("bones", "lafan"):
      for row in read(root / f"{corpus}-scores.csv"):
        records.append(
          dict(
            experiment="SuperMimic 1M",
            seed=42,
            iteration=step,
            hours=hours,
            corpus=corpus,
            **row,
          )
        )
  for step in TAIL:
    root = run / f"wbc-matched/seed-44/iteration-{step:06}"
    if not (root / "finished").is_file():
      raise ValueError(f"Missing validation for {root.name}")
    hours = cluster_hours(root / "cluster-checkpoint.txt")
    for corpus in ("bones", "lafan"):
      for path in sorted((root / corpus).rglob("trial.json")):
        records.append(
          dict(
            experiment="WBC late checkpoints",
            seed=44,
            iteration=step,
            hours=hours,
            corpus=corpus,
            **score(path),
          )
        )
  points = summaries(records, doc / "overlap.csv")
  observed = [
    {k: v for k, v in p.items() if k not in {"experiment", "hours"}}
    for p in points
    if p["experiment"] == "SuperMimic 1M"
  ]
  if observed != json.loads((duration / "duration-curve.json").read_text()):
    raise ValueError("Duration scores differ from the original scoring service")
  data = doc / "data"
  write(data / "diagnostic-validation.csv.gz", records)
  (data / "validation-diagnostics.json").write_text(json.dumps(points, indent=2) + "\n")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run", type=Path)
  parser.add_argument("doc", type=Path)
  args = parser.parse_args()
  publish(args.run, args.doc)
