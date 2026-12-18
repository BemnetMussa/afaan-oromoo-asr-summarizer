"""Torch-free unit tests for summarization grounding metrics and audit triage."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.audit_grounding_metrics import (
    _binary_metrics,
    _ungrounded_tokens_relaxed,
    audit_sheet,
    write_triage_csv,
)
from src.summary_metrics import (
    bullet_lead_copy_pct,
    bullet_repeat_3gram_pct,
    entity_precision_source,
    extract_entities,
    lead_copy_pct,
    person_title_hallucination_rate,
    repeat_3gram_pct,
    ungrounded_capitalized_tokens,
    ungrounded_person_title_priors,
    unsupported_entities,
)


class TestSummaryMetrics(unittest.TestCase):
    def test_extract_entities_skips_lone_sentence_initial(self):
        self.assertEqual(extract_entities("Ibsi kun Finfinnee keessatti bahe."), ["Finfinnee"])
        self.assertEqual(
            extract_entities("Ministirri Muummee Itoophiyaa ibsa kenne."),
            ["Ministirri Muummee Itoophiyaa"],
        )

    def test_span_vs_token_vs_prior_detection(self):
        src = "finfinnee keessatti ibsi kalee bahe."
        summ = "Ministirri Finfinnee Abiy Ahimad ibsa kenne."
        ents, span_bad = unsupported_entities(src, summ)
        self.assertTrue(ents)
        # Span-level treats partially grounded span as supported.
        self.assertEqual(span_bad, [])
        # Token-level and prior detectors catch the hallucinated tokens.
        tok_bad = ungrounded_capitalized_tokens(src, summ)
        self.assertIn("Ministirri", tok_bad)
        self.assertIn("Abiy", tok_bad)
        self.assertIn("Ahimad", tok_bad)
        priors = ungrounded_person_title_priors(src, summ)
        self.assertEqual(priors, ["Ministirri", "Abiy", "Ahimad"])

    def test_sentence_initial_title_caught_without_following_cap(self):
        src = "odeeffannoon kalee baheera."
        summ = "Pirezidaantiin ibsa kenne."
        self.assertEqual(ungrounded_capitalized_tokens(src, summ), ["Pirezidaantiin"])
        self.assertEqual(ungrounded_person_title_priors(src, summ), ["Pirezidaantiin"])
        self.assertEqual(
            person_title_hallucination_rate([src], [summ]),
            {
                "person_title_prior_hits": 1,
                "pct_summaries_with_person_title_prior": 100.0,
                "ungrounded_cap_tokens_total": 1,
                "pct_summaries_with_ungrounded_cap_token": 100.0,
            },
        )

    def test_corpus_metrics_and_bullets(self):
        src = "biyya keessatti qonnaan bultootni oomisha guddaa argatan."
        summ = "Biyya keessatti qonnaan bultootni oomisha guddaa argatan."
        self.assertEqual(repeat_3gram_pct(["a b c a b c", "a b c d"]), 50.0)
        self.assertEqual(bullet_repeat_3gram_pct([["a b c a b c"], ["d e f"]]), 50.0)
        self.assertEqual(lead_copy_pct([src], [summ]), 100.0)
        self.assertEqual(bullet_lead_copy_pct([[src]], [[summ]]), 100.0)
        ep = entity_precision_source([src], ["Ibsi kun Itoophiyaa"])
        self.assertEqual(ep["entities_total"], 1)
        self.assertEqual(ep["entities_unsupported"], 1)
        self.assertEqual(ep["pct_summaries_with_unsupported_entity"], 100.0)


class TestAuditGroundingMetrics(unittest.TestCase):
    def test_skeleton_relaxation_absorbs_vowel_and_gemination_variants(self):
        src = "itoophiyaa keessatti mariin gaggeeffame."
        summ = "Namni kun Itophiyaa keessaa dubbate."
        self.assertIn("Itophiyaa", ungrounded_capitalized_tokens(src, summ))
        self.assertEqual(_ungrounded_tokens_relaxed(src, summ, prefix_len=5, use_skeleton=True), [])

    def test_binary_metrics(self):
        m = _binary_metrics([True, True, False, False], [True, False, True, False])
        self.assertEqual((m["tp"], m["fp"], m["tn"], m["fn"]), (1, 1, 1, 1))
        self.assertEqual(m["precision"], 0.5)
        self.assertEqual(m["recall"], 0.5)
        self.assertEqual(m["f1"], 0.5)

    def test_audit_sheet_and_triage_leave_human_labels_blank(self):
        with tempfile.TemporaryDirectory() as tmp:
            sheet = Path(tmp) / "audit.csv"
            triage = Path(tmp) / "triage.csv"
            with sheet.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=["id", "summary", "metric_entities", "metric_unsupported", "source", "human_label", "human_notes"],
                )
                w.writeheader()
                w.writerow(
                    {
                        "id": "1",
                        "summary": "Ministirri Finfinnee ibsa kenne.",
                        "metric_entities": "",
                        "metric_unsupported": "",
                        "source": "finfinnee keessatti ibsi bahe.",
                        "human_label": "",
                        "human_notes": "",
                    }
                )
            rep, scored = audit_sheet(sheet)
            self.assertEqual(rep["span_missed_but_prior_caught"], 1)
            write_triage_csv(scored, triage)
            with triage.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["triage_priority"], "P1_span_miss_prior_hit")
            self.assertEqual(rows[0]["human_label"], "")


if __name__ == "__main__":
    unittest.main()
