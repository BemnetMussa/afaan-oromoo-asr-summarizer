"""Torch-free unit tests for broadcast manifest validation and gap decomposition."""

from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.eval_broadcasts import compute_gap_breakdown, validate_manifest

TEMPLATE_PATH = Path("docs/broadcast_manifest_template.csv")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


class TestEvalBroadcasts(unittest.TestCase):
    def test_valid_manifest_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "clip1.wav").write_bytes(b"RIFF")
            manifest = d / "manifest.csv"
            _write_csv(
                manifest,
                ["audio_file", "source", "reference_transcript", "reference_summary"],
                [
                    {
                        "audio_file": "clip1.wav",
                        "source": "BBC",
                        "reference_transcript": "Finfinnee keessatti mariin gaggeeffame.",
                        "reference_summary": "Finfinnee keessatti mariin gaggeeffame.",
                    }
                ],
            )
            res = validate_manifest(manifest, check_audio_exists=True)
            self.assertTrue(res["valid"])
            self.assertEqual(res["n_clips"], 1)
            self.assertEqual(res["errors"], [])
            self.assertEqual(res["stats"]["mean_transcript_words"], 4.0)

    def test_missing_file_duplicate_bad_ext_and_empty_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            manifest = d / "manifest.csv"
            _write_csv(
                manifest,
                ["audio_file", "source", "reference_transcript", "reference_summary"],
                [
                    {
                        "audio_file": "clip1.txt",
                        "source": "",
                        "reference_transcript": "",
                        "reference_summary": "Sum.",
                    },
                    {
                        "audio_file": "clip1.txt",
                        "source": "VOA",
                        "reference_transcript": "Hello world",
                        "reference_summary": "",
                    },
                ],
            )
            res = validate_manifest(manifest, check_audio_exists=True)
            self.assertFalse(res["valid"])
            joined = "\n".join(res["errors"])
            self.assertIn("unsupported audio extension", joined)
            self.assertIn("duplicate audio_file", joined)
            self.assertIn("empty reference_transcript", joined)
            self.assertIn("empty reference_summary", joined)
            self.assertIn("audio file not found", joined)
            self.assertTrue(res["warnings"])

    def test_missing_column_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.csv"
            _write_csv(manifest, ["audio_file", "source"], [{"audio_file": "a.wav", "source": "BBC"}])
            res = validate_manifest(manifest, check_audio_exists=False)
            self.assertFalse(res["valid"])
            self.assertIn("Missing required column", res["errors"][0])

    def test_template_has_required_columns_and_zero_rows(self):
        res = validate_manifest(TEMPLATE_PATH, check_audio_exists=False)
        self.assertFalse(res["valid"])
        self.assertEqual(res["n_clips"], 0)
        self.assertIn("0 data rows", res["errors"][0])

    def test_cli_validate_only_works_without_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "clip1.mp3").write_bytes(b"ID3")
            manifest = d / "manifest.csv"
            _write_csv(
                manifest,
                ["audio_file", "source", "reference_transcript", "reference_summary"],
                [
                    {
                        "audio_file": "clip1.mp3",
                        "source": "VOA",
                        "reference_transcript": "Oduu har'aa.",
                        "reference_summary": "Oduu har'aa.",
                    }
                ],
            )
            proc = subprocess.run(
                [sys.executable, "scripts/eval_broadcasts.py", "--validate-only", "--manifest", str(manifest)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn('"valid": true', proc.stdout)

    def test_compute_gap_breakdown(self):
        gap = compute_gap_breakdown(
            {"rouge1": 20.0, "rouge2": 8.0, "rougeL": 18.0, "chrf++": 25.0, "entity_precision_source_pct": 95.0},
            {"rouge1": 18.5, "rouge2": 7.0, "rougeL": 16.5, "chrf++": 24.0, "entity_precision_source_pct": 93.0},
            {"rouge1": 15.0, "rouge2": 5.0, "rougeL": 13.0, "chrf++": 22.0, "entity_precision_source_pct": 88.0},
        )
        self.assertEqual(gap["rouge1"], {"formatting_drop": -1.5, "asr_drop": -3.5, "total_drop": -5.0})
        self.assertEqual(gap["entity_precision_source_pct"]["asr_drop"], -5.0)


if __name__ == "__main__":
    unittest.main()
