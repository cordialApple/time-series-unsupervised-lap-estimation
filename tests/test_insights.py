import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


class InsightStatisticsTests(unittest.TestCase):
    def test_sign_flip_reaches_exact_floor(self):
        from lap_estimation.insights import sign_flip_p

        self.assertAlmostEqual(sign_flip_p(np.ones(8)), 2 / 256)
        self.assertAlmostEqual(sign_flip_p([1.0, -1.0]), 1.0)

    def test_holm_is_monotone_and_capped(self):
        from lap_estimation.insights import holm

        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        np.testing.assert_allclose(holm([0.9, 0.8]), [1.0, 1.0])

    def test_time_warp_recovers_pace_change(self):
        from lap_estimation.insights import time_warp

        reference = np.sin(np.linspace(0, 12, 200))[:, None]
        slower = np.sin(np.linspace(0, 12, 260))[:, None]

        index, cost = time_warp(reference, slower)

        self.assertLess(cost, 0.01)
        np.testing.assert_allclose(index, np.linspace(0, 259, 200), atol=8)

    def test_paired_profile_test_needs_run_specific_link(self):
        from lap_estimation.insights import paired_profile_test

        rng = np.random.default_rng(1)
        first = rng.normal(size=(7, 12))

        _, linked = paired_profile_test(first, first + 0.5 * rng.normal(size=first.shape))
        unrelated = [paired_profile_test(rng.normal(size=(6, 12)), rng.normal(size=(6, 12)))[1] for _ in range(40)]

        self.assertLess(linked, 0.001)
        self.assertLess(np.mean(np.array(unrelated) < 0.05), 0.2)

    def test_fault_trip_test_ignores_labels_unrelated_to_current(self):
        from lap_estimation.insights import fault_trips_at_high_current

        rng = np.random.default_rng(2)
        peaks = rng.uniform(200, 400, 80)
        pulls = pd.DataFrame({"session": np.repeat(np.arange(4), 20), "peak_a": peaks, "tripped": np.tile([True] * 4 + [False] * 16, 4)})

        unrelated = fault_trips_at_high_current(pulls, 999, rng)
        linked = fault_trips_at_high_current(pulls.assign(tripped=(peaks > 340) & (rng.random(80) < 0.8)), 999, rng)

        self.assertGreater(unrelated["p_value"], 0.05)
        self.assertLess(linked["p_value"], 0.01)

    def test_speed_estimate_matches_known_motion(self):
        from lap_estimation.insights import AIM_HZ, GRAVITY, estimate_speed

        seconds = np.arange(0, 60, 1 / AIM_HZ)
        speed = 12 * (1 - np.exp(-seconds / 4)) + 2 * np.sin(seconds / 3) * (seconds > 3 * np.pi)
        yaw = 0.8 * np.sin(seconds)

        estimate = estimate_speed(yaw, np.gradient(speed, 1 / AIM_HZ) / GRAVITY + 0.02, speed * yaw / GRAVITY)

        self.assertLess(np.abs(estimate - speed).mean(), 1.0)


class InsightFindingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from lap_estimation.insights import build_insights

        cls.insights = build_insights(ROOT, draws=499)

    def test_runs_match_one_course(self):
        self.assertEqual(self.insights["run_ids"], ["18a", "18b", "4", "6", "7", "12", "13", "14"])
        self.assertAlmostEqual(self.insights["run_duration_s"]["7"], 67.5, delta=0.5)
        self.assertAlmostEqual(self.insights["logger_mount_deg"], 37, delta=2)

    def test_headline_findings_reproduce(self):
        braking = self.insights["oil_braking"]["braking_bar_per_g"]
        dips = self.insights["battery_dips"]
        trips = self.insights["fault_trips"]

        self.assertTrue(all(value < 0 for value in braking["per_unit"]))
        self.assertAlmostEqual(braking["mean"], -1.9, delta=0.1)
        self.assertGreater(self.insights["oil_places"]["repeatability_r"], 5 * self.insights["oil_places"]["null_q95"])
        self.assertLess(self.insights["coasting"]["p_value"], 0.01)
        self.assertLess(self.insights["coasting"]["alignment_artifact_q95"], self.insights["coasting"]["r"])
        self.assertEqual(dips["matched"], dips["dips"])
        self.assertEqual(trips["below"], [0, 79])
        self.assertEqual(trips["above"], [11, 30])

    def test_cornering_claim_reproduces_and_fails_like_for_like(self):
        claim = self.insights["cornering_claim"]
        old, mean = claim["dashboard"], claim["mean"]

        self.assertEqual(old["seconds"], 28)
        self.assertAlmostEqual(old["low_oil"]["raw_lateral"], 1.24, places=2)
        self.assertAlmostEqual(old["whole_session"]["raw_lateral"], 0.53, places=2)
        self.assertLess(abs(mean["low_oil"]["cornering"] - mean["same_rpm"]["cornering"]), 0.05)
        self.assertLess(abs(mean["low_oil"]["raw_inline"] - mean["same_rpm"]["raw_inline"]), 0.05)
        self.assertGreater(mean["low_oil"]["raw_braking"], 2 * mean["same_rpm"]["raw_braking"])
        self.assertGreater(mean["low_oil"]["braking"], 2 * mean["same_rpm"]["braking"])
        self.assertLess(self.insights["oil_places"]["same_clock_r"], 0.2)

    def test_braking_improves_pressure_prediction_on_unseen_runs(self):
        fit = self.insights["oil_held_out_r2"]

        self.assertAlmostEqual(fit["rpm_and_temperature"]["mean"], 0.35, places=2)
        self.assertAlmostEqual(fit["with_braking"]["mean"], 0.63, places=2)
        self.assertAlmostEqual(fit["with_other_loads"]["mean"], 0.47, places=2)
        for without, with_braking in (("rpm_and_temperature", "with_braking"), ("with_other_loads", "with_all_loads")):
            self.assertTrue(np.all(np.array(fit[with_braking]["by_run"]) > fit[without]["by_run"]))

    def test_braking_effect_holds_in_matched_and_same_place_designs(self):
        event, place = self.insights["oil_event_study"], self.insights["oil_same_place"]

        self.assertLess(event["change_bar"]["high"], 0)
        self.assertLess(event["unmatched_change_bar"], event["placebo_range_bar"][0])
        self.assertTrue(event["pre_trend_bar"]["low"] < 0 < event["pre_trend_bar"]["high"])
        self.assertTrue(all(value < 0 for value in event["change_bar"]["per_unit"] + place["braking_bar_per_g"]["per_unit"]))
        self.assertTrue(place["cornering_bar_per_g"]["low"] < 0 < place["cornering_bar_per_g"]["high"])

    def test_report_corrects_for_every_question(self):
        from lap_estimation.insights_report import LEDGER, render_insights_markdown
        from lap_estimation.plotting_insights import render_insight_figures

        text = render_insights_markdown(self.insights)

        self.assertIn(f"all {len(LEDGER)} questions", text)
        for _, question, *_ in LEDGER.values():
            self.assertIn(question, text)
        with tempfile.TemporaryDirectory() as directory:
            for path in render_insight_figures(self.insights, directory):
                self.assertIn(f"figures/{path.name}", text)
                self.assertGreater(path.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
