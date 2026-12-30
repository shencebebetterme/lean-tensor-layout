"""Prove whether a flat TorchAO swizzle can preserve CUTLASS SFB addresses.

This command uses unbounded natural arithmetic in Lean. It needs dimensions
only and makes no claim that a particular allocation or GEMM is supported.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess

from verify import ROOT, integer, require


def classify(batches, rows, k):
    for x in batches, rows, k:
        integer(x, 1, 2**31 - 1)
    require(k % 16 == 0, "K must be divisible by 16")
    groups = k // 16
    row_tiles = (rows + 127) // 128
    flat_tiles = (batches * rows + 127) // 128
    bytes_per_tile_row = 512 * ((groups + 3) // 4)
    batch_size = batches * row_tiles * bytes_per_tile_row
    flat_size = flat_tiles * bytes_per_tile_row
    safe = batches == 1 or rows % 128 == 0
    report = dict(shape=[batches, rows, k], flatCompatible=safe,
                  flatBytes=flat_size, batchBytes=batch_size, sameSize=flat_size == batch_size)
    proof = f"""import TensorLayout
open TensorLayout
namespace Geometry

def dims : Shape := ⟨{batches}, {rows}, {groups}⟩

theorem sizes :
    dims.flatSize = {flat_size} ∧ dims.size = {batch_size} := by decide +kernel

theorem criterion :
    (∀ p, dims.live p → dims.flatSlot p = dims.slot p) ↔
      (dims.batches = 1 ∨ dims.rows % 128 = 0) :=
  dims.flat_compatible_iff (by decide +kernel) (by decide +kernel) (by decide +kernel)
"""
    if safe:
        proof += """
theorem compatible : ∀ p, dims.live p → dims.flatSlot p = dims.slot p :=
  criterion.mpr (by decide +kernel)
"""
    else:
        flat = (rows // 128) * bytes_per_tile_row + (rows % 32)*16 + (rows % 128 // 32)*4
        batch = row_tiles * bytes_per_tile_row
        report["batch1FirstScale"] = dict(flat=flat, batch=batch)
        proof += f"""
theorem incompatible : ¬ (∀ p, dims.live p → dims.flatSlot p = dims.slot p) := by
  rw [criterion]
  decide +kernel

def boundary : Cell := ⟨1, 0, 0⟩

theorem shifted : dims.live boundary ∧ dims.flatSlot boundary = {flat} ∧
    dims.slot boundary = {batch} ∧ dims.flatSlot boundary < dims.slot boundary :=
  by decide +kernel
"""
    return report, proof + "\nend Geometry\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("batches", "rows", "K"):
        p.add_argument(name, type=int)
    p.add_argument("--write", metavar="NEW.lean", type=Path)
    args = p.parse_args()
    try:
        report, proof = classify(args.batches, args.rows, args.K)
        run = subprocess.run(
            ["lake", "env", "lean", "--trust=0", "-DwarningAsError=true", "--stdin"],
            input=proof.encode(), cwd=ROOT, capture_output=True, timeout=90,
            env={**os.environ, "LEAN_NUM_THREADS": os.environ.get("LEAN_NUM_THREADS", "4")})
        require(run.returncode == 0, "kernel replay failed: " +
                (run.stdout + run.stderr).decode(errors="replace")[-2000:])
        if args.write:
            with args.write.open("xb") as target:
                target.write(proof.encode())
        print(json.dumps({"verified": True, **report}, sort_keys=True))
        return 0 if report["flatCompatible"] else 1
    except (ValueError, OSError, subprocess.SubprocessError) as err:
        p.error(str(err))


if __name__ == "__main__":
    raise SystemExit(main())
