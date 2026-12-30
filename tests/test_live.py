"""Live CPU recapture, independent geometry sweep and exact decode checks."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import capture
import numpy as np
import torch
from torchao.prototype.mx_formats.kernels import f4_unpacked_to_f32
from model import issue, decode1024
from shape import classify
from verify import replay, require


def exact_decode():
    nibbles = torch.arange(16, dtype=torch.uint8)
    codes = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn)
    product = f4_unpacked_to_f32(nibbles)[:, None] * codes.float()[None, :]
    ticks = [[decode1024(i, j) for j in range(127)] for i in range(16)]
    require(torch.equal(product * 1024, torch.tensor(ticks)), "unexpected decode")
    print("All 2,032 finite E2M1 × nonnegative E4M3 combinations agree with TorchAO.")


def recapture(work):
    out = work / "live"
    result = subprocess.run([sys.executable, "scripts/capture.py", out], cwd=ROOT,
                            stdout=subprocess.PIPE, check=True, timeout=360)
    observed = [json.loads(line) for line in result.stdout.splitlines()]
    require(set(r["case"] for r in observed) == set(capture.DEFAULTS), "missing observation")
    for row in observed:
        name = row["case"] + ".json"
        actual = (out / name).read_bytes()
        require(actual == (ROOT / "examples" / name).read_bytes(), "recapture changed " + name)
        report, _ = replay(actual)
        compare(report, row)
        require(row["changedRowsOnOnes"] == 0 and row["nonzeroRowsOnOnes"] == row["shape"][1],
                "aggregate probe changed")
        print(json.dumps(row, sort_keys=True))

    # Verify the custom raw-input path on the exact bytes of the failing case.
    raw = work / "input.f32"
    capture.fixture(2, 96, 64).numpy().tofile(raw)
    custom = work / "custom"
    subprocess.run([sys.executable, "scripts/capture.py", custom, "--shape", "2", "96", "64",
                    "--weights-f32", raw, "--policy", "flat"], cwd=ROOT,
                   stdout=subprocess.PIPE, check=True, timeout=360)
    require((custom / "sample.json").read_bytes() == (out / "bad.json").read_bytes(),
            "raw-input path changed the evidence")


def compare(report, observed):
    for k in ("shape", "physicalBytes", "sourceByteSum", "packedByteSum",
              "firstCoefficient1024", "changedCoefficients", "changedScales"):
        require(report[k] == observed[k], f"{k} differs in {observed['shape']}")
    require(report["wrongAddresses"] == 0, "CuTe SFB address discrepancy")


def sweep(work):
    helper = work / "query"
    capture.compile_helper(helper)
    rng = np.random.default_rng(481)
    replay_dims = {(1, 1, 16), (1, 129, 80), (2, 65, 48), (2, 127, 128),
                   (3, 86, 16), (2, 193, 64), (8, 128, 64)}
    runs = refusals = proved = 0
    for b, n, k in itertools.product([1, 2, 3, 8],
                                      [1, 31, 32, 33, 64, 65, 85, 86, 96, 127, 128, 129, 192, 193],
                                      [16, 48, 64, 80, 128]):
        size, _ = classify(b, n, k)
        if size["batchBytes"] > 4096:
            continue
        values = rng.standard_normal((b, n, k), dtype=np.float32)
        x = torch.from_numpy(values)
        # A whole-batch reshape requires equal allocation sizes.
        for policy in ("batch", "flat"):
            if policy == "flat" and not size["sameSize"]:
                continue
            data, observed = capture.measure(helper, x, policy)
            if (b, n, k) in replay_dims and (policy == "flat" or not size["flatCompatible"]):
                report, _ = replay(json.dumps(data).encode())
                proved += 1
            else:
                report, _ = issue(data)
            compare(report, observed)
            require(report["accepted"] == (policy == "batch" or size["flatCompatible"]),
                    f"wrong shape decision at {(b, n, k, policy)}")
            runs += 1
            refusals += int(not report["accepted"])
    print(f"{runs} producer/consumer runs, {refusals} incompatible, {proved} extra Lean replays.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    exact_decode()
    with TemporaryDirectory(prefix="nvfp4-live-") as d:
        recapture(Path(d))
        sweep(Path(d))
