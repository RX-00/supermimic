"""Choose and render paired BONES examples from existing-policy illustration trials."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from statistics import median

from summarize import FAMILIES, read


def main():
  p = argparse.ArgumentParser(description=__doc__)
  for k in ("scores", "traces", "renderer", "python", "model", "output"):
    p.add_argument(k, type=Path)
  a = p.parse_args()
  actors = ("SuperMimic-GenCoord-G1", "Wbc-G1-Zest")
  pair = {}
  for r in read(a.scores):
    pair.setdefault((r["motion"], r["revision"]), {})[r["task"]] = r
  if any(set(c) != set(actors) for c in pair.values()):
    raise ValueError("Missing paired actor")
  selections = []
  for f in sorted(FAMILIES):
    group = [
      (k, c)
      for k, c in pair.items()
      if k[1] == "none"
      and c[actors[0]]["family"] == f
      and all(int(x["primary_success"]) for x in c.values())
    ]
    rule = "Paired success nearest median mean path error in this family"
    if not group:
      group = [
        (k, c)
        for k, c in pair.items()
        if k[1] == "none"
        and c[actors[0]]["family"] == f
        and any(int(x["primary_success"]) for x in c.values())
      ]
      rule = "Median paired mean path error where one actor succeeded; no paired success in this family"
    if not group:
      continue

    def path(c):
      return sum(float(x["path_m_mean"]) for x in c.values()) / 2

    middle = median(path(c) for k, c in group)
    k, c = min(group, key=lambda item: (abs(path(item[1]) - middle), item[0]))
    selections.append((f, k, c, rule))
  revised = [
    (k, c)
    for k, c in pair.items()
    if k[1] == "slow" and all(int(x["primary_success"]) for x in c.values())
  ]
  if revised:
    # Pick substantial joint motion after the revision in a successful pair.
    def motion_after(item):
      import numpy as np

      k, c = item
      r = c[actors[0]]
      dest = (
        a.traces / actors[0] / f"{r['rate']}hz-{r['preview_steps']}steps-{k[1]}" / k[0]
      )
      start = json.loads((dest / "trial.json").read_text())["revision_tick"]
      with np.load(dest / "trace.npz") as z:
        return np.linalg.norm(np.diff(z["ref_qpos"][start:, 7:], axis=0), axis=1).sum()

    k, c = max(revised, key=motion_after)
    selections.append(
      (
        "revision",
        k,
        c,
        "Largest post-revision commanded joint travel among paired successes",
      )
    )
  falls = [
    (k, c)
    for k, c in pair.items()
    if k[1] == "none" and sum(int(x["completed"]) for x in c.values()) == 1
  ]
  if falls:
    k, c = max(
      falls,
      key=lambda item: abs(
        float(item[1][actors[0]]["coverage"]) - float(item[1][actors[1]]["coverage"])
      ),
    )
    selections.append(
      ("fall", k, c, "Largest coverage gap where exactly one controller fell")
    )
  drift = [
    (k, c)
    for k, c in pair.items()
    if k[1] == "none" and all(int(x["completed"]) for x in c.values())
  ]
  k, c = max(
    drift, key=lambda item: max(float(x["path_m_mean"]) for x in item[1].values())
  )
  selections.append(
    ("drift", k, c, "Largest individual mean path error among pairs that finished")
  )
  a.output.mkdir(exist_ok=True, parents=True)
  index = []
  for label, (name, rev), c, rule in selections:
    r = c[actors[0]]
    args = [
      str(a.python),
      str(a.renderer),
      str(a.model),
      str(a.output / (label + ".mp4")),
    ]
    for actor, display in zip(actors, ("SuperMimic 300k", "WBC Zest v12"), strict=True):
      args += [
        "--trial",
        str(a.traces / actor / f"{r['rate']}hz-{r['preview_steps']}steps-{rev}" / name),
        "--label",
        display,
      ]
    args += ["--credit", "Motion Data by Bones Studio  |  bones.studio"]
    subprocess.run(args, check=True, env=dict(os.environ, MUJOCO_GL="egl"))
    index.append(
      dict(
        video=label + ".mp4",
        motion=name,
        revision=rev,
        selection=rule,
        outcomes={
          k: {
            m: v[m]
            for m in (
              "primary_success",
              "status",
              "path_m_mean",
              "observed",
              "planned",
              "trace_sha256",
            )
          }
          for k, v in c.items()
        },
      )
    )
  (a.output / "index.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
  main()
