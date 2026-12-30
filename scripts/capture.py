"""Compare TorchAO's NVFP4 swizzle with the CUTLASS SFB host layout on CPU."""

from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["TORCHAO_FORCE_SKIP_LOADING_SO_FILES"] = "1"

import numpy as np
import torch
from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor
from torchao.prototype.mx_formats.utils import to_blocked

from verify import ROOT, require

# Match the release-tag sources of the two producer functions and the consumer.
UPSTREAM = [
    ("torchao", "torchao/prototype/mx_formats/nvfp4_tensor.py",
     "2a89c384ab97cbf5febbc28e5b14139d7244e78a8d8273991ff3c2ba8e65beb5"),
    ("torchao", "torchao/prototype/mx_formats/utils.py",
     "41ecbdb1b62595f8354d4ed430ce5321bac8778cd5963004c9352c4162273efe"),
    ("nvidia-cutlass", "cutlass_library/source/include/cutlass/detail/sm100_blockscaled_layout.hpp",
     "c7afc5429445cffa7457b8d6cb0ef5b696635265340da2500aa926073ed77fc0"),
]

DEFAULTS = {
    "baseline": ((2, 128, 64), "flat"),
    "good": ((2, 96, 64), "batch"),
    "alternate": ((1, 33, 80), "flat"),
    "bad": ((2, 96, 64), "flat"),
}


def validate_shape(batches, rows, k):
    require(min(batches, rows, k) > 0 and k % 16 == 0,
            "expected positive B N K and K divisible by 16")
    tiles = batches * ((rows + 127) // 128) * ((k + 63) // 64)
    require(tiles <= 8, "capture limit is eight scale tiles")


def compile_helper(target):
    for name in ("requirements-headers.txt", "requirements-torch.txt"):
        for line in (ROOT / name).read_text().splitlines():
            if "==" in line:
                pkg, expected = line.split("==")
                require(version(pkg) == expected, f"expected {line}")
    for pkg, relative, digest in UPSTREAM:
        source = distribution(pkg).locate_file(relative)
        require(sha256(source.read_bytes()).hexdigest() == digest, f"source drift: {relative}")
    includes = [
        ("nvidia-cutlass", "cutlass_library/source/include"),
        ("nvidia-cuda-runtime-cu12", "nvidia/cuda_runtime/include"),
        ("nvidia-cuda-nvcc-cu12", "nvidia/cuda_nvcc/include"),
        ("nvidia-cuda-cccl-cu12", "nvidia/cuda_cccl/include"),
    ]
    flags = ["-I" + str(distribution(pkg).locate_file(path)) for pkg, path in includes]
    subprocess.run([os.getenv("CXX", "g++"), "-std=c++17", *flags,
                    str(ROOT / "scripts/cutlass_sfb.cpp"), "-o", str(target)],
                   check=True, timeout=240)


def query(helper, shape):
    """One observed address per group. C++ also checks the other 15 lanes."""
    b, n, k = shape
    validate_shape(*shape)
    raw = subprocess.check_output([str(helper), str(b), str(n), str(k)], timeout=20)
    return np.frombuffer(raw, dtype="<u2").reshape(
        b, (n + 127) // 128 * 128, (k + 63) // 64 * 4)


def fixture(b, n, k):
    """Dyadic weights. Batch 1 cancels within each group on an all-ones probe."""
    lane = torch.tensor([1., -1., .5, -.5, 1.5, -1.5, 2., -2.,
                         3., -3., 4., -4., 6., -6., 0., -0.])
    row = torch.arange(n).view(1, n, 1)
    group = torch.arange(k // 16).view(1, 1, -1)
    batch = torch.arange(b).view(b, 1, 1)
    codes = 56 + (row // 32 % 4) * 8 + (row + group * 2) % 8 + ((batch + 1) % 2) * 4
    scales = codes.byte().view(torch.float8_e4m3fn).float()
    data = scales.unsqueeze(-1) * lane
    data[0, :, :, 14] = scales[0]
    return data.reshape(b, n, k)


def swizzle(x, labels, policy):
    """Quantize the exact same data under each producer convention."""
    if policy == "batch":
        rows = [NVFP4Tensor.to_nvfp4(m, is_swizzled_scales=True) for m in x]
        packed = torch.stack([m.scale.view(torch.uint8) for m in rows])
        qdata = torch.stack([m.qdata for m in rows])
        decoded = torch.stack([m.dequantize() for m in rows])
        owners = torch.stack([to_blocked(tags) for tags in labels])
    else:
        require(policy == "flat", "unknown producer policy")
        result = NVFP4Tensor.to_nvfp4(x, is_swizzled_scales=True)
        packed = result.scale.view(torch.uint8)
        qdata, decoded = result.qdata, result.dequantize()
        owners = to_blocked(labels.flatten(0, 1))
    return packed.reshape(-1), qdata, decoded, owners.reshape(-1)


def measure(helper, x, policy):
    b, n, k = x.shape
    validate_shape(b, n, k)
    require(x.dtype == torch.float32 and torch.isfinite(x).all().item(),
            "expected finite fp32 input")
    groups = k // 16
    labels = torch.arange(1, b * n * groups + 1, dtype=torch.int16).view(b, n, groups)
    plain = NVFP4Tensor.to_nvfp4(x)
    reference = plain.dequantize()
    packed, qdata, decoded, owners = swizzle(x, labels, policy)
    require(torch.equal(plain.qdata, qdata), "FP4 payload changed during swizzle")
    require(torch.equal(reference, decoded), "source and producer round trip disagree")

    offsets = query(helper, x.shape)
    require(packed.numel() == offsets.size == owners.numel(), "different allocation sizes")
    require(np.array_equal(np.sort(offsets, axis=None), np.arange(offsets.size)),
            "host layout is not a permutation")
    source = plain.scale.view(torch.uint8).contiguous()
    by_tag = torch.cat((torch.zeros(1, dtype=torch.uint8), source.flatten()))[owners.long()]
    require(torch.equal(packed, by_tag), "tagged producer run does not reproduce scales")

    # Feed CuTe's actual host addresses into PyTorch and decode using only
    # the plain (unswizzled) NVFP4 path. No GPU or deployment ABI is assumed.
    gathered = packed[torch.tensor(offsets[:, :n, :groups], dtype=torch.int64)]
    target = NVFP4Tensor(qdata, gathered.view(torch.float8_e4m3fn), 16, torch.float32)
    loaded = target.dequantize()
    ones = torch.ones(k)
    delta = torch.nonzero(torch.ne(reference, loaded))
    first = None
    if len(delta):
        i = tuple(delta[0].tolist())
        first = [*i, int(reference[i] * 1024), int(loaded[i] * 1024)]
    observed = {
        "shape": [b, n, k],
        "policy": policy,
        "roundtripChanged": int(torch.ne(reference, decoded).sum()),
        "physicalBytes": packed.numel(),
        "nonzeroRowsOnOnes": int(torch.count_nonzero(reference @ ones)),
        "changedRowsOnOnes": int(torch.ne(reference @ ones, loaded @ ones).sum()),
        "changedCoefficients": len(delta),
        "firstCoefficient1024": first,
        "changedScales": int(torch.ne(source, gathered).sum()),
        "sourceByteSum": int(source.sum()),
        "packedByteSum": int(packed.sum()),
    }
    record = {
        "format": "nvfp4-sfb-v1",
        "batches": b, "rows": n, "k": k,
        "source": source.numpy().tobytes().hex(),
        "packed": packed.numpy().tobytes().hex(),
        "owners": owners.numpy().astype("<u2").tobytes().hex(),
        "offsets": offsets.tobytes().hex(),
        "qdata": qdata.numpy().tobytes().hex(),
    }
    return record, observed


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("out", type=Path, help="new directory")
    p.add_argument("--shape", type=int, metavar=("B", "N", "K"), nargs=3)
    p.add_argument("--weights-f32", type=Path, help="raw little-endian contiguous B × N × K")
    p.add_argument("--policy", choices=("flat", "batch"))
    args = p.parse_args()
    try:
        require(sys.byteorder == "little", "live capture needs a little-endian host")
        require(not args.out.exists(), "output directory exists")
        torch.set_num_threads(1)
        if args.shape:
            validate_shape(*args.shape)
            runs = {"sample": (tuple(args.shape), args.policy or "batch")}
        else:
            require(not args.weights_f32 and not args.policy, "--weights-f32 and --policy need --shape")
            runs = DEFAULTS
        results = {}
        with TemporaryDirectory(prefix="sfb-") as tmp:
            helper = Path(tmp) / "query"
            compile_helper(helper)
            for name, (shape, policy) in runs.items():
                if args.weights_f32:
                    require(args.weights_f32.is_file() and
                            args.weights_f32.stat().st_size == 4 * int(np.prod(shape)),
                            "wrong fp32 file size")
                    x = torch.from_numpy(np.fromfile(args.weights_f32, dtype="<f4").reshape(shape))
                else:
                    x = fixture(*shape)
                results[name] = measure(helper, x, policy)
        args.out.mkdir()
        for name, (record, observed) in results.items():
            (args.out / (name + ".json")).write_text(json.dumps(record, indent=2) + "\n")
            print(json.dumps({"case": name, **observed}, sort_keys=True))
    except (OSError, RuntimeError, ArithmeticError, ValueError, AssertionError,
            subprocess.SubprocessError, ImportError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
