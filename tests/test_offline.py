"""Offline CLI, counterfactuals, geometry, and a joint two-certificate proof."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import model
from shape import classify
from verify import replay


def example(case):
    return (ROOT / "examples" / f"{case}.json").read_bytes()


def cli(*args, status=0, signal="", stdin=None):
    result = subprocess.run(list(map(str, args)), cwd=ROOT, input=stdin,
                            timeout=240, capture_output=True)
    if result.returncode != status or signal.encode() not in result.stdout + result.stderr:
        raise AssertionError((args, status, result.returncode,
                              (result.stdout + result.stderr)[-2000:]))
    return result.stdout


def verify(*args, **kwargs):
    return cli(sys.executable, "-S", "scripts/verify.py", *args, **kwargs)


def swap(doc, field, a, b, width=1):
    change = deepcopy(doc)
    data = bytearray.fromhex(change[field])
    i, j = a * width, b * width
    data[i:i+width], data[j:j+width] = data[j:j+width], data[i:i+width]
    change[field] = data.hex()
    return change


def proof_case(doc):
    return replay(json.dumps(doc).encode())[0]


class Replay(unittest.TestCase):
    def test_records(self):
        expected = {"baseline": (1024, 75264, True), "alternate": (165, 10512, True),
                    "good": (768, 53376, False), "bad": (768, 53376, True)}
        with TemporaryDirectory() as tmp:
            for name, (live, total, flat) in expected.items():
                src = ROOT / "examples" / f"{name}.json"
                status = int(name == "bad")
                cert = Path(tmp) / f"{name}.lean"
                stdout = verify(src, "--write", cert, status=status)
                first = cert.read_bytes()
                self.assertEqual(stdout, verify(src, "--verify", cert, status=status))
                self.assertEqual(first, cert.read_bytes())
                report = json.loads(stdout)
                self.assertTrue(report["verified"])
                self.assertEqual(report["accepted"], not status)
                self.assertEqual(report["physicalBytes"], 1024)
                self.assertEqual(report["liveGroups"], live)
                self.assertEqual(report["sourceByteSum"], total)
                self.assertEqual(report["packedByteSum"], total)
                self.assertEqual(report["flatOwners"], flat)
                self.assertEqual(report["wrongAddresses"], 0)
                self.assertEqual(report["wrongLiveOwners"], 384 * status)
                self.assertEqual(report["badPadding"], 128 * status)
                self.assertEqual(report["changedScales"], 384 * status)
                self.assertEqual(report["changedCoefficients"], 5376 * status)
                if status:
                    self.assertIn(b"theorem changedWeights", first)
                    self.assertEqual(report["firstCoefficient1024"], [1, 0, 0, 1024, 2048])
                    self.assertEqual(report["firstLive"]["address"], 512)
                    self.assertEqual(report["firstPadding"]["address"], 12)

            stale = Path(tmp) / "candidate.lean"
            stale.write_bytes(first + b"\n#eval IO.println 42\n")
            verify(src, "--verify", stale, status=2, signal="certificate mismatch")
            verify(src, "--verify", Path(tmp) / "good.lean", status=2,
                   signal="certificate mismatch")
            verify(src, "--write", cert, status=2)
            self.assertEqual(cert.read_bytes(), first)

    def test_joint_proof(self):
        # Only namespaced, freshly generated source enters the paired proof.
        parts = ["import TensorLayout"]
        for name in ("Good", "Bad"):
            _, source = replay(example(name.lower()))
            body = source.decode().split("import TensorLayout\n", 1)[1]
            parts.append(body.replace("namespace Replay", f"namespace {name}")
                         .replace("end Replay", f"end {name}"))
        parts.append((ROOT / "tests/pair.lean.in").read_text())
        cli("lake", "env", "lean", "--trust=0", "-s64000", "-DwarningAsError=true",
            "--stdin", stdin="\n".join(parts).encode())

    def test_equivalent_and_malformed_data(self):
        raw = example("good")
        doc = json.loads(raw)
        new = json.dumps(dict(reversed(doc.items()))).encode()
        report, proof = replay(raw)
        self.assertNotEqual(new, raw)
        with self.assertRaisesRegex(ValueError, "certificate mismatch"):
            replay(new, proof)
        report2, proof2 = replay(new)
        self.assertEqual(report, report2)
        self.assertEqual(proof.split(b"\n", 1)[1], proof2.split(b"\n", 1)[1])
        self.assertNotEqual(proof, proof2)
        for field in doc:
            with self.assertRaises(ValueError):
                model.issue({k: v for k, v in doc.items() if k != field})
        bad = [
            {"k": 63}, {"k": True}, {"rows": 0}, {"rows": 1024},
            {"batches": 9}, {"source": doc["source"][:-2]}, {"qdata": "00"},
            {"format": "nvfp4-sfb-v1\n#eval 3"}, {"extra": None},
            {"packed": doc["packed"].upper()}, {"owners": "ffff" + doc["owners"][4:]},
            {"offsets": "0004" + doc["offsets"][4:]},
            {"packed": "7f" + doc["packed"][2:]},
            {"source": "80" + doc["source"][2:]}, {"packed": 0},
        ]
        for change in bad:
            with self.assertRaises(ValueError):
                model.issue(doc | change)
        for invalid in [b'{"k": 64,' + raw[1:], b'{"k":1e3}', b'{"k":NaN}', b'[]',
                        b'null', b'\xff', raw + b"{}"]:
            with self.assertRaises(ValueError):
                replay(invalid)

    def test_wrong_tags_even_when_every_byte_value_matches(self):
        good = json.loads(example("good"))
        scales = bytes.fromhex(good["packed"])
        self.assertEqual(scales[0], scales[128])
        # Equal-valued groups at row 0 and row 8 have distinct identities.
        report = proof_case(swap(good, "owners", 0, 128, 2))
        self.assertFalse(report["accepted"])
        self.assertEqual(report["wrongLiveOwners"], 2)
        self.assertEqual(report["changedScales"], 0)
        self.assertIsNone(report["firstCoefficient1024"])

    def test_route_padding_and_payload(self):
        good = json.loads(example("good"))
        consumer = proof_case(swap(good, "offsets", 0, 32, 2))
        self.assertFalse(consumer["accepted"])
        self.assertEqual(consumer["wrongAddresses"], 2)
        self.assertEqual(consumer["changedScales"], 0)
        pad = bytearray.fromhex(good["packed"])
        pad[12] = 1
        damaged = proof_case(good | {"packed": pad.hex()})
        self.assertFalse(damaged["accepted"])
        self.assertEqual(damaged["badPadding"], 1)
        self.assertIsNone(damaged["firstLive"])
        transposed = proof_case(swap(good, "packed", 0, 1))
        self.assertFalse(transposed["accepted"])
        self.assertEqual(transposed["changedScales"], 2)
        self.assertEqual(transposed["wrongLiveOwners"], 0)
        self.assertIsNone(transposed["balancedWordHex"])
        bad = json.loads(example("bad"))
        blind = proof_case(bad | {"qdata": "00" * (len(bad["qdata"]) // 2)})
        self.assertFalse(blind["accepted"])
        self.assertEqual(blind["changedCoefficients"], 0)
        self.assertIsNone(blind["firstCoefficient1024"])

    def test_shape(self):
        def run(*dims, status=0):
            return json.loads(cli(sys.executable, "-S", "scripts/shape.py", *dims, status=status))
        self.assertTrue(run(128, 4096, 4096)["flatCompatible"])
        self.assertTrue(run(1, 33, 80)["flatCompatible"])
        self.assertFalse(run(2, 64, 64, status=1)["sameSize"])
        same = run(2, 96, 64, status=1)
        self.assertEqual(same["batch1FirstScale"], {"flat": 12, "batch": 512})
        cli(sys.executable, "-S", "scripts/shape.py", 2, 96, 63, status=2)
        for batches in range(1, 17):
            for rows in range(1, 520):
                info, _ = classify(batches, rows, 144)
                self.assertEqual(info["sameSize"], batches * (-rows % 128) < 128)
                self.assertEqual(info["flatCompatible"], batches == 1 or rows % 128 == 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
