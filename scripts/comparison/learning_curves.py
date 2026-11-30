"""Plot validation success against charged RTX 5090 time from the published records."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matched_report import trials
from matplotlib import pyplot as plt


def draw(doc):
  schedules = trials(doc / "data/matched-schedules.csv.gz")
  hours = {
    (r["pipeline"], int(r["seed"]), int(r["iteration"])): float(r["hours"])
    for r in schedules
  }
  points = json.loads((doc / "data/validation-diagnostics.json").read_text())
  fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, layout="constrained")
  colors = ["#19688a", "#be551e", "#71549b"]
  for ax, policy, name, title in zip(
    axes[:2],
    ("sm", "wbc"),
    ("supermimic", "wbc"),
    ("SuperMimic GenCoord", "WBC Preview"),
    strict=True,
  ):
    selections = json.loads((doc / f"{name}-selection.json").read_text())["curves"]
    for seed, color in zip((42, 43, 44), colors, strict=True):
      rows = [r for r in selections if r["seed"] == seed]
      ax.plot(
        [hours[policy, seed, r["step"]] for r in rows],
        [100 * r["success"] for r in rows],
        ".-",
        color=color,
        label=f"Seed {seed}",
      )
      chosen = next(r for r in rows if r["selected"])
      ax.scatter(
        hours[policy, seed, chosen["step"]],
        100 * chosen["success"],
        marker="D",
        color=color,
        s=27,
      )
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=False)
  tail = [
    r
    for r in points
    if r["experiment"] == "WBC late checkpoints" and r["source"] == "bones"
  ]
  axes[1].scatter(
    [p["hours"] for p in tail],
    [100 * p["success"] for p in tail],
    color=colors[2],
    marker="x",
    s=20,
  )
  for corpus, label, color in (
    ("bones", "BONES", colors[0]),
    ("lafan", "External LAFAN", colors[1]),
  ):
    pts = [
      p for p in points if p["experiment"] == "SuperMimic 1M" and p["source"] == corpus
    ]
    axes[2].plot(
      [p["hours"] for p in pts],
      [100 * p["success"] for p in pts],
      ".-",
      label=label,
      color=color,
    )
  axes[2].set_title("SuperMimic 1M · fresh seed 42")
  axes[2].legend(loc="center right", frameon=False)
  for ax in axes:
    ax.set(xlim=(0, 66), ylim=(-3, 62), xlabel="Allocated RTX 5090 hours")
    ax.grid(axis="y", color="#dadada", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
  axes[0].set_ylabel("Family-balanced validation success (%)")
  fig.savefig(doc / "learning-curves.png", dpi=160)
  plt.close(fig)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("doc", type=Path)
  draw(parser.parse_args().doc)
