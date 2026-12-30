"""Decode bounded raw byte images. All variable Lean terms are nonnegative
or signed integer literals constructed from typed data, never input text."""
from __future__ import annotations

import re
import struct

from verify import fields, integer, require

BUFFERS = ("source", "packed", "owners", "offsets", "qdata")


def image(x, size, name):
    require(type(x) is str and len(x) == size * 2 and re.fullmatch("[0-9a-f]+", x),
            f"{name} must encode {size} bytes in lowercase hex")
    return bytes.fromhex(x)


def parse(data):
    fields(data, "format", "batches", "rows", "k", *BUFFERS)
    require(data["format"] == "nvfp4-sfb-v1", "unexpected format")
    b = integer(data["batches"], 1, 8)
    n = integer(data["rows"], 1, 1024)
    k = integer(data["k"], 16, 512)
    require(k % 16 == 0, "K must be divisible by 16")
    g = k // 16
    pr = (n + 127) // 128 * 128
    pg = (g + 3) // 4 * 4
    size = b * pr * pg
    live = b * n * g
    require(size <= 4096, "maximum eight 512-byte tiles")
    raw = {name: image(data[name], length, name) for name, length in
           zip(BUFFERS, (live, size, size * 2, size * 2, live * 8))}
    require(max(raw["source"]) < 127 and max(raw["packed"]) < 127,
            "expected nonnegative finite E4M3 scales")
    return (b, n, g, pr, pg), raw


def decode1024(code, scale):
    # 16 FP4 codes, including both encodings of zero, in half units.
    m = (0, 1, 2, 3, 4, 6, 8, 12)[code & 7]
    exp, frac = divmod(scale, 8)
    s = frac if exp == 0 else (8 + frac) << (exp - 1)
    return (-m if code >= 8 else m) * s


def inspect(shape, raw):
    b, n, g, pr, pg = shape
    source, packed = raw["source"], raw["packed"]
    owners = struct.unpack("<" + "H" * len(packed), raw["owners"])
    offsets = struct.unpack("<" + "H" * len(packed), raw["offsets"])
    require(max(offsets) < len(packed), "captured read outside the scale allocation")
    require(max(owners) <= len(source), "tag outside the source image")
    wrong_addr = wrong_tag = changed = padding = changed_coeffs = 0
    patterns = set()
    live_fault = pad_fault = coefficient = None
    for batch in range(b):
        for row in range(pr):
            # Four 4-byte words per line of a 512-byte tile.
            line, word = row % 32, row // 32 % 4
            tile_row = (batch * pr + row) // 128
            for group in range(pg):
                slot = (tile_row * (pg // 4) + group // 4) * 512 + 16*line + 4*word + group%4
                pos = offsets[(batch * pr + row) * pg + group]
                active = row < n and group < g
                idx = (batch * n + row) * g + group
                tag = idx + 1 if active else 0
                expected = source[idx] if active else 0
                observed = packed[pos]
                wrong_addr += pos != slot
                if pos == slot and owners[pos] == tag and expected == observed:
                    continue
                fault = dict(batch=batch, row=row, group=group, slot=slot,
                             address=pos, expectedTag=tag, tag=owners[pos],
                             expectedScale=expected, scale=observed)
                if not active:
                    padding += 1
                    pad_fault = pad_fault or fault
                    continue
                live_fault = live_fault or fault
                wrong_tag += owners[pos] != tag
                if expected != observed:
                    changed += 1
                    chunk = raw["qdata"][idx * 8:idx * 8 + 8]
                    patterns.add(chunk)
                    for lane in range(16):
                        code = (chunk[lane // 2] >> (4 * (lane % 2))) & 15
                        a, z = decode1024(code, expected), decode1024(code, observed)
                        if a != z:
                            changed_coeffs += 1
                            if coefficient is None:
                                coefficient = [batch, row, group*16 + lane, a, z]
    balanced = None
    if len(patterns) == 1:
        block, = patterns
        if sum(decode1024(x, 56) for a in block for x in (a % 16, a // 16)) == 0:
            balanced = block.hex()
    # Compare the independent provenance tags with a producer that flattens
    # the batch and row axes before blocking. This predicate ignores padding.
    flat = True
    for idx in range(len(source)):
        row, group = divmod(idx, g)
        tile = (row // 128) * (pg // 4) + group // 4
        at = tile * 512 + (row % 32) * 16 + (row % 128 // 32) * 4 + group % 4
        if owners[at] != idx + 1:
            flat = False
            break
    return dict(
        flatOwners=flat,
        accepted=live_fault is None and pad_fault is None,
        shape=[b, n, g * 16], liveGroups=len(source), physicalBytes=len(packed),
        sourceByteSum=sum(source), packedByteSum=sum(packed),
        wrongAddresses=wrong_addr, wrongLiveOwners=wrong_tag, changedScales=changed,
        badPadding=padding, firstLive=live_fault, firstPadding=pad_fault,
        firstCoefficient1024=coefficient, changedCoefficients=changed_coeffs,
        balancedWordHex=balanced,
    )


def witness(label, fault):
    b, r, g = (fault[x] for x in ("batch", "row", "group"))
    first = ""
    if label == "live":
        first = f"""
theorem previous :
    allBelow (fun i => sample.test (sample.shape.liveAt i)) (sample.shape.src live) = true :=
  by decide +kernel
"""
    return f"""
def {label} : Cell := ⟨{b}, {r}, {g}⟩

theorem {label}Fault :
    sample.shape.covers {label} ∧
    sample.test {label} = false ∧
    sample.shape.slot {label} = {fault['slot']} ∧
    sample.addr {label} = {fault['address']} ∧
    sample.tag {label} = {fault['expectedTag']} ∧
    sample.owner (sample.addr {label}) = {fault['tag']} ∧
    sample.expected {label} = {fault['expectedScale']} ∧
    sample.scale (sample.addr {label}) = {fault['scale']} :=
  by decide +kernel
{first}"""


def issue(data):
    shape, raw = parse(data)
    report = inspect(shape, raw)
    b, r, g = shape[:3]
    literals = "\n".join(f"  {name} := {hex(int.from_bytes(raw[name], 'little'))}"
                         for name in BUFFERS)
    proof = f"""import TensorLayout
open TensorLayout
set_option maxHeartbeats 20000000
set_option maxRecDepth 65536
namespace Replay

def sample : Trace where
  shape := ⟨{b}, {r}, {g}⟩
{literals}

theorem totals :
    byteSum sample.source sample.shape.liveCount = {report['sourceByteSum']} ∧
    byteSum sample.packed sample.shape.size = {report['packedByteSum']} :=
  by decide +kernel
"""
    if report["flatOwners"]:
        proof += """
theorem flat : FlatOwners sample := (flat_iff sample).mp (by decide +kernel)
"""
    else:
        proof += """
theorem separate : ¬ FlatOwners sample := by
  rw [← flat_iff]
  decide +kernel
"""
    if report["accepted"]:
        proof += """
theorem checked : TensorLayout.check sample = true := by decide +kernel

theorem result : TensorLayout.Valid sample := TensorLayout.sound checked

theorem unchanged : sample.changed sample.shape.liveCount = 0 :=
  result.none_changed

theorem projection {b r : Nat} (hb : b < sample.shape.batches) (hr : r < sample.shape.rows)
    (x : Nat → Int) :
    Trace.dot sample.shape.groups b r sample.loadedCoeff x =
      Trace.dot sample.shape.groups b r sample.sourceCoeff x :=
  result.projection hb hr x
"""
    else:
        proof += f"""
theorem rejected : TensorLayout.check sample = false := by decide +kernel

theorem refuted : ¬ TensorLayout.Valid sample := by
  intro h
  have ok := TensorLayout.complete h
  rw [rejected] at ok
  contradiction

theorem count : sample.changed sample.shape.liveCount = {report['changedScales']} :=
  by decide +kernel
"""
        for key, label in (("firstLive", "live"), ("firstPadding", "pad")):
            if report[key]:
                proof += witness(label, report[key])
        if report["firstCoefficient1024"] is not None:
            batch, row, k, a, z = report["firstCoefficient1024"]
            proof += f"""
def atGroup : Cell := ⟨{batch}, {row}, {k//16}⟩

theorem coefficient :
    sample.shape.live atGroup ∧
    sample.sourceCoeff atGroup {k%16} = ({a} : Int) ∧
    sample.loadedCoeff atGroup {k%16} = ({z} : Int) ∧
    sample.sourceCoeff atGroup {k%16} ≠ sample.loadedCoeff atGroup {k%16} :=
  by decide +kernel
"""
        if report["balancedWordHex"] is not None:
            pattern = int.from_bytes(bytes.fromhex(report["balancedWordHex"]), "little")
            proof += f"""
theorem hidden : Balanced sample {hex(pattern)} := balanced (by decide +kernel)

theorem allOnes {{b r : Nat}} (hb : b < sample.shape.batches) (hr : r < sample.shape.rows) :
    Trace.dot sample.shape.groups b r sample.loadedCoeff (fun _ => 1) =
      Trace.dot sample.shape.groups b r sample.sourceCoeff (fun _ => 1) :=
  hidden.ones hb hr

theorem changedWeights :
    sample.changedCoeffs sample.shape.liveCount = {report['changedCoefficients']} := by
  rw [hidden.count, count]
  decide +kernel
"""
        if report["flatOwners"] and b > 1 and r % 128:
            proof += """
theorem incompatible (other : Trace) (hs : other.shape = sample.shape)
    (hf : FlatOwners other) : ¬ Valid other := by
  intro h
  have impossible := h.flat_owners_iff.mp hf
  rw [hs] at impossible
  exact absurd impossible (by decide +kernel)
"""
    return report, proof + "\nend Replay\n"
