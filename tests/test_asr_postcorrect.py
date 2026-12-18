"""Torch-free unit tests for meaning-critical ASR error metrics and post-correction."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.asr_error_metrics import (
    audit_meaning_errors,
    classify_1to1_substitution,
    collapse_gemination,
    collapse_vowel_length,
    is_gemination_only,
    is_hin_prefix_deletion,
    is_hudhaa_only,
    is_vowel_length_only,
    phonemic_skeleton,
    polarity_agreement,
    polarity_token_set,
    summarize_polarity,
)
from src.asr_postcorrect import (
    OromoASRPostCorrector,
    PostCorrectStats,
    build_unigram_lexicon,
    generate_surface_variants,
    oracle_meaning_correct,
    skeleton_index,
)


class TestASRErrorMetrics(unittest.TestCase):
    def test_phonemic_helpers(self):
        self.assertEqual(collapse_vowel_length("keessaa"), "kessa")
        self.assertEqual(collapse_gemination("keessaa"), "keesaa")
        self.assertEqual(phonemic_skeleton("ta'uu"), "tau")
        self.assertEqual(phonemic_skeleton("taa'uu"), "tau")

    def test_substitution_classifiers(self):
        self.assertTrue(is_vowel_length_only("keessaa", "keessa"))
        self.assertFalse(is_vowel_length_only("keessaa", "keesa"))
        self.assertTrue(is_gemination_only("qonnaa", "qonaa"))
        self.assertFalse(is_gemination_only("keessaa", "keessa"))
        self.assertTrue(is_hudhaa_only("ta'e", "tae"))
        self.assertTrue(is_hin_prefix_deletion("hintaane", "taane"))
        self.assertFalse(is_hin_prefix_deletion("hind", "d"))
        self.assertEqual(classify_1to1_substitution("keessaa", "keessa"), "vowel_length_only")
        self.assertEqual(classify_1to1_substitution("qonnaa", "qonaa"), "gemination_only")
        self.assertEqual(classify_1to1_substitution("ta'e", "tae"), "hudhaa_only")
        self.assertEqual(classify_1to1_substitution("mana", "biyya"), "other_lexical_sub")

    def test_audit_meaning_errors_and_to_dict(self):
        # Separate each substitution with a matching anchor token so jiwer yields isolated 1-to-1 chunks
        refs = [
            "biyya keessaa fi hin jiru kun ta'e",
            "inni qonnaa fi hintaane gara mana",
        ]
        hyps = [
            "biyya keessa fi jiru kun tae",
            "inni qonaa fi taane gara lafa",
        ]
        res = audit_meaning_errors(refs, hyps)
        d = res.to_dict()
        self.assertEqual(d["1to1_sub_breakdown"]["vowel_length_only"], 1)
        self.assertEqual(d["1to1_sub_breakdown"]["gemination_only"], 1)
        self.assertEqual(d["1to1_sub_breakdown"]["hudhaa_only"], 1)
        self.assertEqual(d["1to1_sub_breakdown"]["other_lexical_sub"], 2)  # hintaane->taane, mana->lafa
        self.assertEqual(d["hin_negation_errors"]["hin_prefix_del_subs"], 1)
        self.assertEqual(d["hin_negation_errors"]["hin_standalone_deletions"], 1)
        self.assertEqual(d["hin_negation_errors"]["total_hin_deletions"], 2)
        self.assertIn("top_20_substitutions", d)
        self.assertEqual(d["one_to_one_subs"], 5)

    def test_audit_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            audit_meaning_errors(["a"], ["a", "b"])

    def test_polarity_agreement_and_false_negation(self):
        self.assertEqual(polarity_token_set("inni hin jiru hintaane"), {"hin", "hintaane"})
        pa = polarity_agreement("inni hin jiru", "inni jiru")
        self.assertTrue(pa["polarity_flip_risk"])
        self.assertEqual(pa["missing_in_hyp"], ["hin"])
        self.assertEqual(pa["recall"], 0.0)

        summary = summarize_polarity(
            ["inni hin jiru", "inni dhufe"],
            ["inni jiru", "inni hin dhufe"],
        )
        self.assertEqual(summary["n_with_ref_negation"], 1)
        self.assertEqual(summary["n_polarity_flip_risk"], 1)
        self.assertEqual(summary["pct_flip_risk_among_negated"], 100.0)
        self.assertEqual(summary["n_affirmative_with_false_negation"], 1)
        self.assertEqual(summary["pct_false_neg_among_affirmative"], 100.0)
        self.assertEqual(summary["mean_polarity_precision"], 0.0)
        self.assertEqual(summary["mean_polarity_recall"], 0.0)


class TestOromoASRPostCorrector(unittest.TestCase):
    def test_multi_position_variant_generation(self):
        # Second double vowel ("ii" -> "i") must be included, not just first ("aa" -> "a")
        vs = generate_surface_variants("gaaffii", include_hin=False, max_hops=1)
        self.assertIn("gaffii", vs)
        self.assertIn("gaaffi", vs)
        # Second geminate must be included
        vs_gem = generate_surface_variants("bbatta", include_hin=False, max_hops=1)
        self.assertIn("batta", vs_gem)
        self.assertIn("bbata", vs_gem)
        # Second hudhaa must be included
        vs_hud = generate_surface_variants("ta'a'e", include_hin=False, max_hops=1)
        self.assertIn("taa'e", vs_hud)
        self.assertIn("ta'ae", vs_hud)

    def test_skeleton_mode_fixes_phonemic_and_blocks_hin_by_default(self):
        uni = {"keessaa": 20, "keessa": 2, "hintaanee": 50, "taanee": 1}
        pc = OromoASRPostCorrector(unigrams=uni, min_count=2, min_gain_ratio=1.5)
        stats = PostCorrectStats()
        out = pc.correct("keessa taanee", stats=stats)
        # Vowel-length fixed; hin- prefix NOT blindly injected when allow_hin_restore=False
        self.assertEqual(out, "keessaa taanee")
        self.assertEqual(stats.vowel_length_fixes, 1)
        self.assertEqual(stats.hin_prefix_restores, 0)

    def test_allow_hin_restore_opt_in_and_strip_tracking(self):
        uni = {"hintaane": 20, "taane": 1, "jiru": 30, "hinjiru": 1}
        pc = OromoASRPostCorrector(
            unigrams=uni,
            min_count=2,
            min_gain_ratio=1.5,
            mode="variants",
            max_hops=1,
            allow_hin_restore=True,
            hin_restore_min_count=3,
        )
        stats = PostCorrectStats()
        out = pc.correct("taane hinjiru", stats=stats)
        self.assertEqual(out, "hintaane jiru")
        self.assertEqual(stats.hin_prefix_restores, 1)
        self.assertEqual(stats.hin_prefix_strips, 1)

    def test_only_oov_preserves_attested_tokens(self):
        uni = {"keessaa": 50, "keessa": 5}
        pc = OromoASRPostCorrector(unigrams=uni, min_count=2, min_gain_ratio=1.5, only_oov=True)
        self.assertEqual(pc.correct("keessa"), "keessa")
        pc_eager = OromoASRPostCorrector(unigrams=uni, min_count=2, min_gain_ratio=1.5, only_oov=False)
        self.assertEqual(pc_eager.correct("keessa"), "keessaa")

    def test_json_roundtrip_and_invalid_mode(self):
        with self.assertRaises(ValueError):
            OromoASRPostCorrector(unigrams={"a": 1}, mode="bad")

        pc = OromoASRPostCorrector.from_texts(
            ["keessaa keessaa keessaa", "qonnaa qonnaa"],
            min_count=2,
            min_gain_ratio=2.0,
            mode="variants",
            only_oov=True,
            allow_hin_restore=False,
            max_hops=1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "lex.json"
            pc.to_json(p)
            raw = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(raw["config"]["mode"], "variants")
            loaded = OromoASRPostCorrector.from_json(p)
            self.assertEqual(loaded.unigrams, pc.unigrams)
            self.assertEqual(loaded.mode, "variants")
            self.assertTrue(loaded.only_oov)
            self.assertEqual(loaded.max_hops, 1)
            self.assertFalse(loaded.allow_hin_restore)

    def test_oracle_meaning_correct_clears_meaning_errors_only(self):
        # Anchor tokens keep each substitution isolated as a 1-to-1 jiwer alignment chunk.
        ref = "biyya keessaa fi hin jiru kun ta'e akka qonnaa fi hintaane gara mana"
        hyp = "biyya keessa fi jiru kun tae akka qonaa fi taane gara lafa"
        repaired = oracle_meaning_correct(ref, hyp)
        self.assertEqual(repaired, "biyya keessaa fi hin jiru kun ta'e akka qonnaa fi hintaane gara lafa")
        audit = audit_meaning_errors([ref], [repaired]).to_dict()
        self.assertEqual(audit["1to1_sub_breakdown"]["vowel_length_only"], 0)
        self.assertEqual(audit["1to1_sub_breakdown"]["gemination_only"], 0)
        self.assertEqual(audit["1to1_sub_breakdown"]["hudhaa_only"], 0)
        self.assertEqual(audit["hin_negation_errors"]["total_hin_deletions"], 0)
        self.assertEqual(audit["1to1_sub_breakdown"]["other_lexical_sub"], 1)  # mana -> lafa kept

    def test_build_lexicon_and_skeleton_index(self):
        uni = build_unigram_lexicon(["Keessaa keessa keessaa!", "ta'uu ta'uu"], min_count=2)
        self.assertEqual(uni, {"keessaa": 2, "ta'uu": 2})
        idx = skeleton_index({"keessaa": 10, "keessa": 2})
        self.assertEqual(idx["kesa"], [("keessaa", 10), ("keessa", 2)])


if __name__ == "__main__":
    unittest.main()
