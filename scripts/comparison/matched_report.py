"""Rebuild matched test tables and paired uncertainty from published trial records."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from paired_interval import interval
from summarize import aggregate, exclusions

SEEDS = (42, 43, 44)
POLICIES = {"sm": "SuperMimic", "wbc": "WBC Preview"}
FAMILIES = ("locomotion", "turns", "floor", "upper_body", "jumping")


def trials(path):
  with gzip.open(path, "rt") as stream:
    return list(csv.DictReader(stream))


def table(cells):
  return "| " + " | ".join(map(str, cells)) + " |"


def matched(doc):
  budget = json.loads((doc / "data/gpu-budgets.json").read_text())
  steps = {}
  for policy, selection in (("sm", "supermimic"), ("wbc", "wbc")):
    fixed = json.loads((doc / f"{selection}-selection.json").read_text())
    steps[policy] = {r["seed"]: r["step"] for r in fixed["curves"] if r["selected"]}
    assert set(steps[policy]) == set(SEEDS)
    assert (fixed["interface"]["rate"], fixed["interface"]["preview_steps"]) == (2, 5)
  omitted = {
    c: exclusions(doc / "overlap.csv", c, "matched") for c in ("bones", "lafan")
  }
  groups = defaultdict(list)
  for r in trials(doc / "data/matched-test.csv.gz"):
    assert r["split"] == "test"
    if r["motion"] not in omitted[r["corpus"]] and r["rate"] == "2":
      groups[
        r["pipeline"],
        int(r["seed"]),
        int(r["iteration"]),
        r["corpus"],
        int(r["preview_steps"]),
      ].append(r)

  outcomes, pairs, families, seeds = [], [], [], []
  budgets = {}
  for mode in ("Equal cost", "Validation peak"):
    for preview in (45, 5):
      for corpus, count in (("bones", 166), ("lafan", 40)):
        success = {}
        references = {}
        for policy, label in POLICIES.items():
          metrics, by_family, pooled = [], [], []
          success[policy], references[policy] = {}, {}
          for seed in SEEDS:
            step = steps[policy][seed]
            if mode == "Equal cost":
              step = 300000 if policy == "sm" else budget[str(seed)]["step"]
            rows = groups[policy, seed, step, corpus, preview]
            if len(rows) != count or len({r["checkpoint"] for r in rows}) != 1:
              raise ValueError((policy, seed, step, corpus, preview, len(rows)))
            summary, detail = aggregate(rows)
            metrics.append(summary)
            by_family.append(detail)
            pooled.extend(rows)
            for r in rows:
              key = seed, r["family"], r["source"], r["motion"], r["revision"]
              success[policy][key] = float(r["primary_success"])
              references[policy][key] = (r["reference_sha256"], r["planned"])

          averages = {k: mean(s[k] for s in metrics) for k in metrics[0]}

          outcomes.append(
            table(
              [
                mode,
                f"{preview / 50:.2f}",
                corpus.upper(),
                label,
                f"{averages['primary_success']:.1%}",
                f"{sum(int(r['primary_success']) for r in pooled)} / {len(pooled)}",
                f"{sum(int(r['completed']) for r in pooled)} / {len(pooled)}",
                f"{averages['coverage']:.1%}",
                f"{averages['path_m_mean']:.3f}",
                f"{averages['heading_deg_mean']:.1f}",
                f"{averages['pose_m_mean']:.3f}",
                f"{averages['tight_success']:.1%} / {averages['loose_success']:.1%}",
              ]
            )
          )
          if preview == 45:
            seeds.append(
              table(
                [
                  mode,
                  corpus.upper(),
                  label,
                  *(f"{s['primary_success']:.1%}" for s in metrics),
                ]
              )
            )
            if mode == "Validation peak":
              families.append(
                table(
                  [
                    corpus.upper(),
                    label,
                    *(
                      f"{mean(f[name]['primary_success'] for f in by_family):.1%}"
                      for name in FAMILIES
                    ),
                  ]
                )
              )
        if references["sm"] != references["wbc"]:
          raise ValueError("Reference identity or trial duration mismatch")
        paired = interval(success["wbc"], success["sm"])
        if preview == 45 and mode == "Equal cost":
          budgets[corpus] = paired
        lo, hi = paired["percentile95"]
        pairs.append(
          table(
            [
              mode,
              f"{preview / 50:.2f}",
              corpus.upper(),
              f"{100 * paired['difference']:+.1f}",
              f"{100 * lo:+.1f} to {100 * hi:+.1f}",
            ]
          )
        )
  sections = {
    "results": [
      "| Checkpoints | Preview s | Test set | Actor | Family success | Passes | Finished | Coverage | Path m | Heading ° | Pose m | Tight / loose |",
      "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
      *outcomes,
    ],
    "intervals": [
      "| Checkpoints | Preview s | Test set | WBC minus SuperMimic, pp | Paired 95% interval, pp |",
      "|---|---:|---|---:|---:|",
      *pairs,
    ],
    "seeds": [
      "| Checkpoints at 0.90 s | Test set | Actor | Seed 42 | Seed 43 | Seed 44 |",
      "|---|---|---|---:|---:|---:|",
      *seeds,
    ],
    "families": [
      "| Test set at 0.90 s | Validation-selected actor | Locomotion | Turns | Floor | Upper body | Jumping |",
      "|---|---|---:|---:|---:|---:|---:|",
      *families,
    ],
  }
  return {key: "\n".join(rows) for key, rows in sections.items()}, budgets


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("doc", type=Path)
  parser.add_argument("--write-budget-intervals", action="store_true")
  args = parser.parse_args()
  sections, budgets = matched(args.doc)
  for title, body in sections.items():
    print(title, body, sep="\n", end="\n\n")
  if args.write_budget_intervals:
    for name, values in budgets.items():
      (args.doc / f"data/budget-interval-{name}.json").write_text(
        json.dumps(values, indent=2) + "\n"
      )
