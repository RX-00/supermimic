"""Score published validation milestones and run held-out matched comparisons as weights arrive."""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from select_checkpoints import select

SEEDS = (42, 43, 44)
WBC_STEPS = (5000, 25000, 45000, 75000, 100000, 150000, 175000, 199999)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("wbc", type=Path)
  p.add_argument("wbc_python", type=Path)
  a = p.parse_args()
  sm = Path(__file__).resolve().parents[2]
  run = sm / "logs/pipeline-comparison"
  art = sm / "artifacts/pipeline-comparison"
  docs = sm / "docs/pipeline-comparison"
  tables = run / "tables"
  tables.mkdir(exist_ok=True)
  sm_queue = run / "supermimic-matched-20261120"
  overlap = docs / "overlap.csv"
  env = dict(
    os.environ,
    PYTHONPATH=str(art / "py-extra"),
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
  )

  def execute(*args):
    subprocess.run(list(map(str, args)), check=True, env=env)

  def reduce(folder, table, split):
    if not table.exists():
      execute(
        sys.executable,
        sm / "scripts/comparison/score.py",
        folder,
        table,
        "--split",
        split,
      )

  def test(pipeline, seed, step, conditions):
    identity = f"{pipeline}-seed-{seed}-iteration-{step:06}"
    actor = (
      run / "wbc-matched" / f"seed-{seed}" / f"iteration-{step:06}"
      if pipeline == "wbc"
      else sm_queue / "validation" / f"seed-{seed}" / f"iteration-{step:06}" / "actor"
    )
    for source in ("bones", "lafan"):
      for rate, horizon in sorted(conditions):
        tag = f"{identity}-{source}-{rate}hz-{horizon}steps"
        output = run / "matched-selected-test" / tag
        table = tables / f"selected-test-{tag}.csv"
        if table.exists():
          continue
        execute(
          a.wbc_python,
          a.wbc / "scripts/comparison/sweep.py",
          a.wbc / "logs/stability-final-v12/completed/Wbc-G1-20236",
          docs / f"{source}-motions.csv",
          art / f"wbc-{source}",
          output,
          "--actor",
          actor,
          "--split",
          "test",
          "--rates",
          rate,
          "--horizons",
          horizon,
          "--revisions",
          "none",
          "slow",
          "--workers",
          4,
        )
        reduce(output, table, "test")

  evidence = run / "matched-selection"
  evidence.mkdir(exist_ok=True)
  budgets = {}
  while True:
    all_ready = True
    for seed in SEEDS:
      root = run / "wbc-matched" / f"seed-{seed}"
      hours = {}
      for step in WBC_STEPS:
        checkpoint = root / f"iteration-{step:06}"
        if not (checkpoint / "finished").is_file():
          all_ready = False
          continue
        _, mtime, start = (
          (checkpoint / "cluster-checkpoint.txt").read_text().splitlines()
        )
        hours[step] = (int(mtime) - datetime.fromisoformat(start).timestamp()) / 3600
        for source in ("bones", "lafan"):
          reduce(
            checkpoint / source,
            tables / f"wbc-seed-{seed}-iteration-{step:06}-{source}.csv",
            "validation",
          )
      sm_hours = json.loads((sm_queue / f"seed-{seed}/status.json").read_text())[
        "allocated_gpu_hours"
      ]
      # Enclose the target on both sides before selecting an equal-cost checkpoint.
      if hours and min(hours.values()) < sm_hours < max(hours.values()):
        step = min(hours, key=lambda k: abs(hours[k] - sm_hours))
        budgets[seed] = dict(step=step, wbc_hours=hours[step], sm_hours=sm_hours)
        test("wbc", seed, step, {(2, 45)})
    (evidence / "gpu-budgets.json").write_text(json.dumps(budgets, indent=2) + "\n")
    if all_ready:
      break
    # Fail visibly when a checkpoint producer has failed.
    for seed in SEEDS:
      service = f"wbc-preview-validation-seed{seed}.service"
      broken = (
        subprocess.run(
          ["systemctl", "--user", "is-failed", "--quiet", service]
        ).returncode
        == 0
      )
      if broken:
        raise RuntimeError(f"Validation failed in {service}")
    time.sleep(120)
  wbc = select(tables, overlap, "wbc", WBC_STEPS)
  (evidence / "wbc-selection.json").write_text(json.dumps(wbc, indent=2) + "\n")
  sm_choice = json.loads((docs / "supermimic-selection.json").read_text())
  conditions = {
    (2, 45),
    *(
      (s["interface"]["rate"], s["interface"]["preview_steps"])
      for s in (wbc, sm_choice)
    ),
  }
  for pipeline, selection in (("wbc", wbc), ("sm", sm_choice)):
    for r in selection["curves"]:
      if r["selected"]:
        budget = 300000 if pipeline == "sm" else budgets[r["seed"]]["step"]
        for step in sorted({budget, r["step"]}):
          test(pipeline, r["seed"], step, conditions)
  (evidence / "finished").write_text(datetime.now().astimezone().isoformat() + "\n")


if __name__ == "__main__":
  main()
