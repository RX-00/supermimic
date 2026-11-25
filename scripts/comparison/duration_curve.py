"""Score the matched duration experiment on validation motions as milestones finish."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from statistics import mean

from score import score
from summarize import exclusions, summarize


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("campaign", type=Path)
  p.add_argument("overlap", type=Path)
  a = p.parse_args()
  q = json.loads((a.campaign / "queue.json").read_text())
  service = q["service"].removesuffix(".service") + "-validation.service"
  rows = []
  seen = set()
  while True:
    for marker in sorted(
      (a.campaign / "validation").glob("seed-*/iteration-*/finished")
    ):
      root = marker.parent
      if root in seen:
        continue
      for source in ("bones", "lafan"):
        omit = exclusions(a.overlap, source, "matched")
        data = [score(path) for path in sorted((root / source).rglob("trial.json"))]
        expected = 200 if source == "bones" else 288
        if len(data) != expected or any(r["split"] != "validation" for r in data):
          raise ValueError(f"Incomplete validation in {root}/{source}")
        out = root / (source + "-scores.csv")
        with out.open("w") as f:
          writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
          writer.writeheader()
          writer.writerows(data)
        schedules = summarize([r for r in data if r["motion"] not in omit])
        fixed = (
          schedules
          if source == "bones"
          else [r for r in schedules if (r["rate"], r["preview_steps"]) == (2, 45)]
        )
        if len(fixed) != (2 if source == "bones" else 1):
          raise ValueError(root)
        rows.append(
          dict(
            seed=int(root.parent.name.split("-")[1]),
            iteration=int(root.name.split("-")[1]),
            source=source,
            checkpoint=fixed[0]["checkpoint"],
            success=mean(r["primary_success"] for r in fixed),
            completion=mean(r["completed"] for r in fixed),
            path_m=mean(r["path_m_mean"] for r in fixed),
          )
        )
      seen.add(root)
      temp = a.campaign / "duration-curve.tmp"
      temp.write_text(
        json.dumps(
          sorted(rows, key=lambda r: (r["seed"], r["iteration"], r["source"])), indent=2
        )
        + "\n"
      )
      temp.replace(a.campaign / "duration-curve.json")
    if all(
      any(r["seed"] == plan["seed"] and r["iteration"] == q["iterations"] for r in rows)
      for plan in q["plans"]
    ):
      return
    state = subprocess.check_output(
      ["systemctl", "--user", "show", service, "-p", "SubState", "--value"], text=True
    ).strip()
    if state != "running":
      raise RuntimeError(f"Missing final checkpoint validation; {service} is {state}")
    time.sleep(60)


if __name__ == "__main__":
  main()
