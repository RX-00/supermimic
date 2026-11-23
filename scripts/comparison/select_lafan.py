"""Prepare paired 8-second external motions from the full (uncut) LAFAN1 retarget."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

# Distinct source takes; different performer IDs across partitions. No original
# WBC sample take is eligible, including after another retarget or time crop.
SOURCES = {
  "locomotion": (
    ["walk2_subject4", "run2_subject4"],
    ["walk3_subject5", "run1_subject5"],
  ),
  "turns": (["walk3_subject4"], ["walk2_subject3", "walk4_subject1"]),
  "floor": (
    ["fallAndGetUp1_subject4", "fallAndGetUp2_subject2"],
    ["fallAndGetUp1_subject5", "fallAndGetUp3_subject1"],
  ),
  "upper_body": (
    ["dance2_subject4", "dance1_subject2"],
    ["dance2_subject5", "dance1_subject3"],
  ),
  "jumping": (["jumps1_subject2"], ["jumps1_subject1", "jumps1_subject5"]),
}
ARCHIVE_SHA256 = "f3a0c2810363f5c50bf4146fa2db33c1ff5b90d00cb7c0bc2aa4622696375e11"


def checksum(path):
  with path.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def sample(take, start, names):
  rate = take["fps"]
  source_t = np.arange(len(take["dof"])) / rate
  t = start / rate + np.arange(401) / 50
  pos = interp1d(source_t, take["root_trans_offset"], axis=0)(t)
  joints = interp1d(source_t, take["dof"], axis=0)(t)
  rot = Slerp(source_t, Rotation.from_quat(take["root_rot"]))(t)
  omega = (rot[2:] * rot[:-2].inv()).as_rotvec() * 25
  pos[:, :2] -= pos[:1, :2].copy()
  return dict(
    fps=np.array([50]),
    joint_names=np.array(names),
    joint_pos=joints,
    joint_vel=np.gradient(joints, 0.02, axis=0),
    root_pos_w=pos,
    root_lin_vel_w=np.gradient(pos, 0.02, axis=0),
    root_quat_w=rot.as_quat()[:, [3, 0, 1, 2]],
    root_ang_vel_w=np.concatenate([omega[:1], omega, omega[-1:]]),
  )


def make(archive, joint_names, bones_packed, wbc_results, output):
  if checksum(archive) != ARCHIVE_SHA256:
    raise ValueError("Archive differs from BFM-Zero full-length LFS object")
  library = joblib.load(archive)
  names = json.loads(joint_names.read_text())
  exclude = {Path(p).stem for p in json.loads(wbc_results.read_text())["data_sha256"]}
  bones = set(json.loads((bones_packed / "motion_names.json").read_text()))
  output.mkdir(parents=True, exist_ok=False)
  rows = []
  for family, groups in SOURCES.items():
    for split, sources in zip(("validation", "test"), groups, strict=True):
      for source in sources:
        if source in exclude or source in bones:
          raise ValueError(f"Former training sequence {source}")
        take = library[source]
        if take["fps"] != 30 or take["dof"].shape[1] != len(names):
          raise ValueError(source)
        # Confirm the archive's global root quaternion convention.
        root = Rotation.from_quat(take["root_rot"])
        discrepancy = (
          root.inv() * Rotation.from_rotvec(take["pose_aa"][:, 0])
        ).magnitude()
        if discrepancy.max() > 1e-5:
          raise ValueError(f"Inconsistent source root rotations in {source}")
        candidates = []
        for a in range(0, len(root) - 240, 241):
          b = a + 241
          xyz = take["root_trans_offset"][a:b]
          if family == "turns":
            forward = root[a:b].as_matrix()[:, :2, 0]
            signal = np.ptp(np.unwrap(np.arctan2(forward[:, 1], forward[:, 0])))
          elif family in ("floor", "jumping"):
            signal = np.ptp(xyz[:, 2])
          elif family == "upper_body":
            signal = np.mean(np.ptp(take["dof"][a:b, 15:], axis=0))
          else:
            signal = np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1).sum()
          candidates.append((signal, a))
        candidates.sort()
        # Select typical and high-excursion references without controller outcomes.
        for rank in sorted({len(candidates) // 2, len(candidates) - 1}):
          _, start = candidates[rank]
          motion = f"{source}_{start:05d}"
          path = output / (motion + ".npz")
          ref = sample(take, start, names)
          np.savez(
            path,
            **{
              k: a.astype(np.float32) if a.dtype.kind == "f" else a
              for k, a in ref.items()
            },
          )
          rows.append(
            dict(
              split=split,
              family=family,
              motion=motion,
              source=source,
              start_30hz=start,
              frames=401,
              fps=50,
              sha256=checksum(path),
            )
          )
  with (output / "manifest.csv").open("w") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  for k in ("archive", "joint_names", "bones_packed", "wbc_results", "output"):
    p.add_argument(k, type=Path)
  make(**vars(p.parse_args()))
