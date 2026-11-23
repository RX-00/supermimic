"""Screen held-out motion windows against training and validation, including reflections."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from wbc_mjlab.motion.motion_mirror import build_joint_mirror_map
from wbc_mjlab.robots.g1.symmetry import G1_SYMMETRY_CONFIG

# Sample every 0.2 s across one-second windows. Preserve contiguous clip boundaries.
OFFSETS = np.arange(0, 51, 10)
CUTOFF = 0.080


def read_csv(path):
  with path.open() as f:
    return list(csv.DictReader(f))


def positions(path, names):
  with np.load(path, allow_pickle=True) as z:
    if z["fps"].item() != 50 or list(z["joint_names"]) != names:
      raise ValueError(f"Unexpected clock or joints in {path}")
    return z["joint_pos"].astype(np.float32)


def pack(paths, names):
  q = [positions(p, names) for p in paths]
  return np.concatenate(q), np.cumsum([len(x) for x in q]), [p.stem for p in paths]


def query_windows(q):
  # Include windows at both ends.
  return np.unique(np.r_[np.arange(0, len(q) - 50, 25), len(q) - 51])


def compare(label, queries, lib, names, device):
  qlib, ends, ids = lib
  starts = np.r_[0, ends[:-1]]
  refs, keys = [], []
  perm, sign = build_joint_mirror_map(names, G1_SYMMETRY_CONFIG)
  for source, split, name, q in queries:
    for reflected in (False, True):
      v = (q[:, perm] * sign).astype(np.float32) if reflected else q
      for tick in query_windows(q):
        refs.append(v[tick + OFFSETS])
        keys.append((source, split, name, tick, reflected))
  refs = torch.tensor(np.asarray(refs).reshape(len(refs), -1), device=device)
  norms = refs.square().sum(1)
  best = torch.full_like(norms, float("inf"))
  at = torch.zeros(len(norms), device=device, dtype=torch.int64)
  spans = np.concatenate(
    [np.arange(s, e - 50, 5) for s, e in zip(starts, ends, strict=True)]
  )
  # Exhaustive at the sampled phases. Smaller batches bound temporary GPU memory.
  for i in range(0, len(spans), 8192):
    pos = spans[i : i + 8192]
    d = torch.tensor(qlib[pos[:, None] + OFFSETS].reshape(len(pos), -1), device=device)
    mse = (d.square().sum(1)[:, None] + norms - 2 * (d @ refs.T)).clamp_min_(0)
    v, idx = mse.min(0)
    improve = v < best
    at = torch.where(improve, torch.as_tensor(pos, device=device)[idx], at)
    best = torch.minimum(best, v)
  best = (best / refs.shape[1]).sqrt().cpu().numpy()
  at = at.cpu().numpy()
  by_motion = {}
  for j, key in enumerate(keys):
    metric = float(best[j])
    source, split, motion, tick, mirrored = key
    old = by_motion.get((source, motion))
    if old is not None and old["window_rms_rad"] <= metric:
      continue
    p = int(at[j])
    clip = int(np.searchsorted(ends, p, side="right"))
    by_motion[source, motion] = dict(
      library=label,
      source=source,
      split=split,
      motion=motion,
      query_tick=tick,
      mirror=mirrored,
      library_motion=ids[clip],
      library_tick=p - starts[clip],
      window_rms_rad=metric,
      flag=int(metric <= CUTOFF),
    )
  return list(by_motion.values())


def main():
  p = argparse.ArgumentParser(description=__doc__)
  for k in ("bones_root", "manifests", "artifacts", "wbc_npz", "output"):
    p.add_argument(k, type=Path)
  p.add_argument("--device", default="cuda:0")
  a = p.parse_args()
  native = a.bones_root / "processed-v1/packed"
  names = json.loads((native / "joint_names.json").read_text())
  bones = read_csv(a.manifests / "bones-motions.csv")
  external = read_csv(a.manifests / "lafan-motions.csv")
  canonical = a.bones_root / "processed-v1/npz"
  queries = [
    (source, r["split"], r["motion"], positions(root / (r["motion"] + ".npz"), names))
    for source, manifest, root in (
      ("bones", bones, canonical),
      ("lafan", external, a.artifacts / "lafan"),
    )
    for r in manifest
    if r["split"] in ("validation", "test")
  ]
  native_lib = (
    np.load(native / "joint_pos.npy", mmap_mode="r"),
    np.load(native / "motion_ends.npy"),
    json.loads((native / "motion_names.json").read_text()),
  )
  cases = [
    ("supermimic_native", [q for q in queries if q[0] == "lafan"], native_lib),
    ("wbc_native", queries, pack(sorted(a.wbc_npz.glob("*.npz")), names)),
    (
      "matched_train",
      queries,
      pack(
        [canonical / (r["motion"] + ".npz") for r in bones if r["split"] == "train"],
        names,
      ),
    ),
    (
      "both_validation",
      [q for q in queries if q[1] == "test"],
      pack(
        [
          canonical / (r["motion"] + ".npz")
          for r in bones
          if r["split"] == "validation"
        ]
        + [
          a.artifacts / "lafan" / (r["motion"] + ".npz")
          for r in external
          if r["split"] == "validation"
        ],
        names,
      ),
    ),
  ]
  rows = []
  for label, subset, lib in cases:
    rows.extend(compare(label, subset, lib, names, a.device))
    print(
      label,
      len(subset),
      sum(r["flag"] for r in rows if r["library"] == label),
      flush=True,
    )
  with a.output.open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
  main()
