import json
import tempfile
import unittest
from pathlib import Path

from truetok.comparability import audit_receipts, classify_quant, load_policy

REPO = Path(__file__).resolve().parent.parent


def _rec(quant, kv="int8", empties=0, vram=20000.0):
    return {
        "model": {"quant": quant, "kv_dtype": kv},
        "telemetry": {"loaded_vram_mib": vram},
        "tracks": {"everyday": {"empty_answer_count": empties}},
    }


class ComparabilityTests(unittest.TestCase):
    def setUp(self):
        self.policy = load_policy()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, rel, rec):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec))

    def test_classify(self):
        self.assertEqual(classify_quant("UD-Q4_K_XL", self.policy)[0], "4bit")
        self.assertEqual(classify_quant("UD-IQ4_XS", self.policy)[0], "4bit")
        self.assertEqual(classify_quant("NVFP4", self.policy)[0], "4bit")
        self.assertEqual(classify_quant("EXL3-KFC-3.50bpw", self.policy), ("sub4", 3.5, None))
        self.assertEqual(classify_quant("EXL3-4.17bpw", self.policy)[0], "4bit")
        self.assertEqual(classify_quant("BF16 (Unquantized)", self.policy)[0], "bf16")
        self.assertIsNone(classify_quant("MysteryQuant", self.policy)[0])

    def test_sub4_row_on_4bit_board_fails_without_declaration(self):
        self._write("rtx5090_2m/a.json", _rec("UD-Q4_K_XL"))
        self._write("rtx5090_2m/low.json", _rec("EXL3-KFC-3.50bpw", kv="vbr"))
        policy = dict(self.policy, separate_rows={})
        errors, _ = audit_receipts(self.root, policy)
        self.assertTrue(any("low.json" in e and "sub4" in e for e in errors), errors)

    def test_declared_separate_row_passes(self):
        self._write("rtx5090_2m/a.json", _rec("UD-Q4_K_XL"))
        self._write("rtx5090_2m/low.json", _rec("EXL3-KFC-3.50bpw", kv="vbr"))
        policy = dict(self.policy, separate_rows={"rtx5090_2m/low.json": {"reason": "low-VRAM build"}})
        errors, _ = audit_receipts(self.root, policy)
        self.assertEqual(errors, [])

    def test_unknown_quant_fails(self):
        self._write("rtx3090/x.json", _rec("MysteryQuant"))
        errors, _ = audit_receipts(self.root, dict(self.policy, separate_rows={}))
        self.assertTrue(any("not in comparability.json" in e for e in errors), errors)

    def test_stale_separate_row_fails(self):
        self._write("rtx3090/x.json", _rec("UD-IQ4_XS"))
        policy = dict(self.policy, separate_rows={"rtx3090/gone.json": {"reason": "x"}})
        errors, _ = audit_receipts(self.root, policy)
        self.assertTrue(any("gone.json" in e for e in errors), errors)

    def test_empty_answer_outlier_warns(self):
        for i in range(4):
            self._write(f"b/ok{i}.json", _rec("NVFP4"))
        self._write("b/bad.json", _rec("NVFP4", empties=150))
        _, warnings = audit_receipts(self.root, dict(self.policy, separate_rows={}))
        self.assertTrue(any("bad.json" in w and "empty answers" in w for w in warnings), warnings)

    def test_committed_receipts_pass(self):
        errors, _ = audit_receipts(REPO / "receipts", self.policy)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
