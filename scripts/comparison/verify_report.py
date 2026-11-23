"""Check the published controller decision tables against their paired trial records."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from summarize import exclusions, planner, read, summarize


def trials(path):
  with gzip.open(path, "rt") as stream:
    return list(csv.DictReader(stream))


def table_line(text, cells):
  line = "| " + " | ".join(map(str, cells)) + " |"
  if line not in text.splitlines():
    raise ValueError(f"Missing or inconsistent report row: {line}")


def check(doc):
  text = (doc / "report.md").read_text()
  omit = exclusions(doc / "overlap.csv", "lafan", "existing")
  data = trials(doc / "data/existing-test.csv.gz")
  validation = trials(doc / "data/existing-validation.csv.gz")
  assert len(data) == 240 and len(validation) == 864
  validation = summarize([r for r in validation if r["motion"] not in omit])
  fixed = json.loads((doc / "existing-selection.json").read_text())
  labels = {
    "SuperMimic-GenCoord-G1": "SuperMimic 300k",
    "Wbc-G1-Zest": "WBC Zest v12",
    "Wbc-G1": "WBC G1 v12",
  }
  for task, label in labels.items():
    selected = planner([r for r in validation if r["task"] == task])
    if selected != fixed[task]:
      raise ValueError(f"Cannot reproduce selection for {task}")
    p, h = selected["rate"], selected["preview_steps"]
    a = [
      r
      for r in data
      if r["task"] == task
      and r["motion"] not in omit
      and int(r["rate"]) == p
      and int(r["preview_steps"]) == h
    ]
    if len(a) != 40:
      raise ValueError(task)
    (s,) = summarize(a)

    counts = {
      k: sum(int(r[k]) for r in a)
      for k in ("primary_success", "completed", "tight_success", "loose_success")
    }

    table_line(
      text,
      [
        label,
        f"{p} Hz / {h / 50:.2f} s",
        counts["primary_success"],
        counts["completed"],
        f"{s['coverage']:.1%}",
        f"{s['path_m_mean']:.3f}",
        f"{s['heading_deg_mean']:.1f}",
        f"{s['pose_m_mean']:.3f}",
        f"{counts['tight_success']} / {counts['loose_success']}",
      ],
    )
    table_line(
      text,
      [
        label,
        *[
          sum(int(r["primary_success"]) for r in a if r["family"] == f)
          for f in ("locomotion", "turns", "floor", "upper_body", "jumping")
        ],
      ],
    )
  native = read(doc / "native-wbc.csv")
  for task in sorted({r["task"] for r in native}):
    group = [r for r in native if r["task"] == task]
    columns = []
    for full in (True, False):
      g = [r for r in group if (r["suite"] == "full") == full]
      columns.append(
        " / ".join(
          str(sum(r[k] == "completed" for r in g))
          for k in ("original_status", "repeat_status")
        )
      )
    table_line(text, [task.removeprefix("Wbc-").replace("G1-", ""), *columns])
  matched = trials(doc / "data/matched-schedules.csv.gz")
  for seed in ("42", "43"):
    vals = {}
    for r in matched:
      p = r["pipeline"]
      if (r["seed"], r["partition"], r["rate"], r["preview_steps"]) != (
        seed,
        "test",
        "2",
        "45",
      ):
        continue
      if r["iteration"] != ("45000" if p == "wbc" else "300000"):
        continue
      vals[p, r["corpus"]] = float(r["primary_success"])
      vals[p, "hours"] = float(r["hours"])
    # SuperMimic allocation includes process shutdown; snapshot and final allocation can differ by seconds.
    fields = [f"{vals[p, 'hours']:.2f}" for p in ("sm", "wbc")]
    row = next(line for line in text.splitlines() if line.startswith(f"| {seed} |"))
    displayed = row.split("|")[2].strip().split(" / ")
    np.testing.assert_allclose(
      [float(x) for x in displayed], [float(x) for x in fields], rtol=0, atol=0.011
    )
    table_line(
      text,
      [
        seed,
        " / ".join(displayed),
        *[
          " / ".join(f"{vals[p, c]:.1%}" for p in ("sm", "wbc"))
          for c in ("bones", "lafan")
        ],
      ],
    )
  print(
    "Verified 3 controller rows, 15 family counts, 6 native reproduction rows and 2 paired budget rows."
  )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("doc", type=Path)
  check(p.parse_args().doc)
