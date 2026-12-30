# Lean Tensor Layout

Check a TorchAO NVFP4 scale buffer before handing it to a batched CUTLASS SFB reader.

[中文](README.zh-CN.md) · [Shape test](#check-a-shape-without-weights) · [Capture](#recapture-on-cpu) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory)

> **All 192 row outputs matched on an all-ones vector. Reading the same FP4 payload with the receiver's scale addresses changed 5,376 coefficients.**

The example passes a `[2, 96, 64]` tensor through TorchAO 0.16.0 on CPU and queries CUTLASS 4.2.0's C++ host layout. Both conventions allocate 1,024 scale bytes and both byte sums are 53,376. Even the producer's own dequantization round trip agrees with its unswizzled path. The first scale of batch 1 lands at byte **12** when the producer flattens the matrices. The receiver looks at byte **512**.

Swizzling the two matrices independently fixes all 384 misplaced live scales. This is a reproducible mismatch between two layout conventions at a proposed handoff. The test runs on a CPU and makes no claim of a defect in either library.

## Replay the evidence

Use [Lean 4.35.0](lean-toolchain) and Python 3.10+ from the repository root. Offline replay needs only Lean's distribution and Python's standard library.

```sh
lake build
python3 -S scripts/verify.py examples/good.json

# Proved rejection, expected exit 1
python3 -S scripts/verify.py examples/bad.json
```

| Recording | B × N × K | Producer | Different scales | Different coefficients | Exit |
|---|---|---|---:|---:|---:|
| [Baseline](examples/baseline.json) | 2 × 128 × 64 | Flat | 0 | 0 | 0 |
| [Handoff](examples/bad.json) | 2 × 96 × 64 | Flat | 384 | 5,376 | 1 |
| [Fixed](examples/good.json) | 2 × 96 × 64 | Per matrix | 0 | 0 | 0 |
| [Two K tiles](examples/alternate.json) | 1 × 33 × 80 | Flat | 0 | 0 | 0 |

Read `firstLive` in the rejection. At batch 1, row 0, group 0 the reader needs source tag 385. At address 512 it finds tag 513 from row 32 instead. The scale byte changes from 56 to 64, which doubles the first coefficient from 1 to 2. `firstCoefficient1024` reports `[1, 0, 0, 1024, 2048]` as batch, row, K column, original ticks and received ticks. All coordinates are zero-based. One tick is 2⁻¹⁰.

**Why does an all-ones input miss every change?** The deterministic fixture has 14 nonzero FP4 values that cancel in each affected 16-value block. Multiplying their sum by a different scale still gives zero. The unaffected matrix contributes 96 nonzero row outputs. [The joint proof](tests/pair.lean.in) compares the two actual recordings, including the unchanged payload and lookup table. The failure certificate derives both the all-ones identity and the exact count of changed coefficients.

## Check a shape without weights

```sh
python3 -S scripts/shape.py 32 4096 4096
# Same allocation size, conflicting addresses, expected exit 1
python3 -S scripts/shape.py 2 96 64
```

The arguments are batch count B, matrix rows N and number of FP4 columns K. Enter positive dimensions up to 2³¹ − 1 with K divisible by 16. The [geometry proof](TensorLayout/Layout.lean) covers arbitrary positive B, N and K/16 in natural arithmetic.

- Flattening before swizzling preserves **every** live scale address exactly when B = 1 or N is divisible by 128.
- Comparing allocation sizes misses the conflict when B × (roundUp(N, 128) − N) < 128 and the addresses differ. For B = 2 and N = 96, the two gaps add up to only 64 rows.

The command checks the proof in Lean. Use `--write NEW.lean` to save it. This test concerns address arithmetic alone. Device dimensions, alignment, index width limits and actual memory contents require separate checks.

## Save and verify a certificate

```sh
work=$(mktemp -d)
python3 -S scripts/verify.py examples/good.json --write "$work/Good.lean"
python3 -S scripts/verify.py examples/good.json --verify "$work/Good.lean"
```

Both commands work on the rejected recording too, with exit 1. Exit 0 certifies the handoff contract, 1 certifies a violation, and 2 signals an input, tool or verification error. `verified: true` means the Lean kernel checked the certificate, including a negative one. The [verifier](scripts/verify.py) binds the entire file by SHA-256, regenerates the proof, compares its exact bytes, and only runs new source with `lean --trust=0`. An added newline changes the digest. Proofs contain the weight and scale images.

## Recapture on CPU

Tested on Linux x86-64 with Python 3.13, GCC 11.5 and the pinned wheels below. PyTorch runs on CPU. Only the CUTLASS and CUDA headers are needed from NVIDIA's packages. The adapter disables TorchAO's optional compiled extensions and checks the installed versions and three upstream source digests.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-torch.txt
.venv/bin/python -m pip install --no-deps -r requirements-headers.txt
work=$(mktemp -d)
.venv/bin/python scripts/capture.py "$work/runs"
cmp examples/bad.json "$work/runs/bad.json"
```

[Capture](scripts/capture.py) calls [TorchAO's NVFP4Tensor](https://github.com/pytorch/ao/blob/v0.16.0/torchao/prototype/mx_formats/nvfp4_tensor.py#L125-L250) in plain and swizzled modes. It repeats [to_blocked](https://github.com/pytorch/ao/blob/v0.16.0/torchao/prototype/mx_formats/utils.py#L32-L73) on unique source labels and checks every packed byte against its tag. [The C++ adapter](scripts/cutlass_sfb.cpp) calls [Sm1xxBlockScaledConfig&lt;16&gt;::tile_atom_to_shape_SFB](https://github.com/NVIDIA/cutlass/blob/v4.2.0/include/cutlass/detail/sm100_blockscaled_layout.hpp#L41-L98) for operand B. It records the byte address of each padded group and checks all sixteen lanes agree. PyTorch gathers scales by those addresses and decodes the unchanged payload through the plain path. No GPU GEMM runs.

Supply a contiguous little-endian FP32 file with shape B × N × K. The following call independently swizzles each matrix. Use `--policy flat` for the direct TorchAO three-dimensional path when both allocations have equal length. A shape that cannot be constructed exits 2 during capture.

```sh
work=$(mktemp -d)
.venv/bin/python scripts/capture.py "$work/custom" --shape 2 96 64 \
  --policy batch --weights-f32 weights.f32
python3 -S scripts/verify.py "$work/custom/sample.json"
```

Omit `--weights-f32` for deterministic test weights. Each recording covers up to eight 512-byte tiles. Larger deployments can use the shape test and targeted small reproductions.

## What is proved

- [Layout](TensorLayout/Layout.lean) proves a bijection from the padded B × N × (K/16) domain to physical bytes. A tile holds 128 rows and four scales. Each line within it holds the four 4-byte words for rows separated by 32.
- [Audit](TensorLayout/Audit.lean) and [sound](TensorLayout.lean) connect the executable test to a contract over every physical slot. A live query must have its designated origin and scale byte. The local profile requires zero tags and zero bytes on padding. `Valid.flat_owners_iff` characterizes compatible origin tags even if scale values coincide.
- [Projection](TensorLayout/Projection.lean) derives all coefficient and row-dot equalities for any integer input on accepted traces. The proof uses an unchanged low-nibble-first FP4 payload and exact E2M1 × nonnegative finite E4M3 arithmetic, with no global scaling factor.
- [Collision](TensorLayout/Collision.lean) proves the all-ones identity and counts changed coefficients for a common balanced block pattern, as checked in the failure here. Every certificate checks byte sums and the number of changed scales. For other inputs the additional diagnostic counts are Python calculations unless stated by their generated theorems.

The [record format](docs/format.md) supports independent exporters. Trust the capture, integer decoding and provenance of the two runs, including that routing does not depend on the tag values. The proof starts at quantized bytes. It does not verify quantization from FP32, physical device reads, rounded accumulation, or end-to-end model quality. Padding policy is local to this handoff.

Run `scripts/check.sh` for the build, `leanchecker`, axiom audit, both certificate outcomes, joint proof, malformed inputs and mutations. `scripts/check.sh --live` adds exact recapture, 2,032 FP4/scale decode pairs, 368 CPU handoffs across tile boundaries and 11 extra Lean replays. The sweep found 48 incompatible handoffs among the tested conventions.
