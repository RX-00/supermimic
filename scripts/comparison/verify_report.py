"""Check the published controller decision tables against their paired trial records."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from matched_report import SEEDS, matched, trials
from paired_interval import interval
from summarize import exclusions, planner, read, summarize
from validation_diagnostics import summaries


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
  paired = {}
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
    paired[task] = {
      (0, r["family"], r["source"], r["motion"], r["revision"]): float(
        r["primary_success"]
      )
      for r in a
    }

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
  actual = interval(paired["SuperMimic-GenCoord-G1"], paired["Wbc-G1-Zest"])
  assert actual == json.loads((doc / "existing-paired.json").read_text())
  native_sm = read(doc / "native-supermimic.csv")
  returns = " and ".join(f"{float(r['mean_normalized_return']):.6f}" for r in native_sm)
  failures = " and ".join(r["failed_motions"] for r in native_sm)
  assert returns in text and f"{failures} failures" in text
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
  sections, budgets = matched(doc)
  for name, section in sections.items():
    if section not in text:
      raise ValueError(f"Published matched {name} differs from trial records")
  for corpus, budget in budgets.items():
    assert budget == json.loads(
      (doc / f"data/budget-interval-{corpus}.json").read_text()
    )

  grouped = defaultdict(list)
  omitted = {
    c: exclusions(doc / "overlap.csv", c, "matched") for c in ("bones", "lafan")
  }
  for r in trials(doc / "data/matched-validation.csv.gz"):
    assert r["split"] == "validation"
    if r["motion"] not in omitted[r["corpus"]]:
      grouped[r["pipeline"], int(r["seed"]), int(r["iteration"]), r["corpus"]].append(r)
  cost = {
    (r["pipeline"], int(r["seed"]), int(r["iteration"])): float(r["hours"])
    for r in trials(doc / "data/matched-schedules.csv.gz")
    if r["partition"] == "validation"
  }
  allocations = json.loads((doc / "data/gpu-budgets.json").read_text())
  for policy, name in (("sm", "supermimic"), ("wbc", "wbc")):
    saved = json.loads((doc / f"{name}-selection.json").read_text())
    grids = defaultdict(list)
    for seed in SEEDS:
      curve = [row for row in saved["curves"] if row["seed"] == seed]
      for row in curve:
        metrics = summarize(grouped[policy, seed, row["step"], "bones"])
        assert [(m["rate"], m["preview_steps"]) for m in metrics] == [(5, 15), (5, 45)]
        assert row["success"] == mean(m["primary_success"] for m in metrics)
        assert row["path"] == mean(m["path_m_mean"] for m in metrics)
        assert {m["checkpoint"] for m in metrics} == {row["checkpoint"]}
      best = min(curve, key=lambda r: (-r["success"], r["path"], r["step"]))
      assert [r for r in curve if r["selected"]] == [best]
      for m in summarize(grouped[policy, seed, best["step"], "lafan"]):
        grids[m["rate"], m["preview_steps"]].append(m["primary_success"])
      if policy == "wbc":
        target = allocations[str(seed)]
        nearest = min(
          curve, key=lambda r: abs(cost[policy, seed, r["step"]] - target["sm_hours"])
        )
        assert target["step"] == nearest["step"]
        assert cost[policy, seed, nearest["step"]] == target["wbc_hours"]
      last = max(curve, key=lambda r: r["step"])
      table_line(
        text,
        [
          "SuperMimic" if policy == "sm" else "WBC Preview",
          seed,
          f"{best['step']:,}",
          f"{best['success']:.1%}",
          f"{cost[policy, seed, best['step']]:.2f}",
          f"{last['step']:,}",
          f"{last['success']:.1%}",
          f"{allocations[str(seed)][policy + '_hours']:.2f}",
        ],
      )
    grid = [
      dict(rate=k[0], preview_steps=k[1], primary_success=mean(values))
      for k, values in sorted(grids.items())
    ]
    assert len(grid) == 9 and all(
      len(values) == len(SEEDS) for values in grids.values()
    )
    assert grid == saved["planner_grid"] and planner(grid) == saved["interface"]
  points = summaries(
    trials(doc / "data/diagnostic-validation.csv.gz"), doc / "overlap.csv"
  )
  assert points == json.loads((doc / "data/validation-diagnostics.json").read_text())
  duration = [
    {k: v for k, v in p.items() if k not in {"experiment", "hours"}}
    for p in points
    if p["experiment"] == "SuperMimic 1M"
  ]
  assert duration == json.loads((doc / "data/duration-curve.json").read_text())
  for name in ("SuperMimic 1M", "WBC late checkpoints"):
    for b in (p for p in points if p["experiment"] == name and p["source"] == "bones"):
      ext = next(
        p
        for p in points
        if p["experiment"] == name
        and p["source"] == "lafan"
        and p["iteration"] == b["iteration"]
      )
      table_line(
        text,
        [
          name,
          f"{b['iteration']:,}",
          f"{b['hours']:.2f}",
          f"{b['success']:.1%}",
          f"{ext['success']:.1%}",
        ],
      )
  print(
    "Verified existing and native results, matched test tables and intervals, six validation curves, "
    "two planner selections, three GPU-hour matches and both duration diagnostics."
  )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("doc", type=Path)
  check(p.parse_args().doc)
