"""Run with python3 crates/trackmania/test_train.py. No game assets required."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json

import numpy as np

import train
import deep
import together
import motivation
import world
import vision
import adapt
import shared
import spatial
import growth
import ppo
import school
import scheduler
import bandit_a01
import experience
import experience_a01
import direct
import openings
import distill
import joint
import capacity
import capacity_report
import tracking
import correction
import dagger
import dagger_report
import rescue
import rescue_report
import progress
import progress_report
import value
import feedback
import continuous
import continuous_report
import frequency
import frequency_report
import internalise
import influence
import influence_report
import planner
import prediction
import practice
import practice_report
import transformer
import vocabulary as vocab
from vocabulary_report import coverage, usage
import manoeuvres as moves


class TrainingTests(unittest.TestCase):
    def test_value_future_only_and_bootstrap_boundaries(self):
        ep = value.Episode(np.arange(4)*10, np.zeros((4, 2)), [(10, .5), (30, 1.)])
        y = ep.returns(10)
        np.testing.assert_allclose(y, [.5*np.exp(-1) + np.exp(-3), np.exp(-2), np.exp(-1), 0])
        # A perfect critic gives the same return at every cutoff.
        np.testing.assert_allclose(ep.bootstrap(0, [1, 2, 3, 4], 10, y), y[0])
        pred = np.array([1., .2, .6, 0.])
        np.testing.assert_allclose(ep.bootstrap(0, [1, 2, 4], 10, pred),
                                   [.7*np.exp(-1), .5*np.exp(-1) + .6*np.exp(-2), y[0]],
                                   atol=1e-7)
        with self.assertRaises(ValueError):
            ep.returns(0)
        with self.assertRaises(ValueError):
            value.Episode(np.array([10, 10]), np.ones((2, 2)), [])

    def test_value_learns_from_abstract_observations(self):
        # No images, actions, map identifiers or simulator.
        x = np.eye(2, dtype=np.float32)
        success = value.Episode(np.array([0]), x[:1], [(1, 1.)])
        failure = value.Episode(np.array([0]), x[1:], [])
        model = value.Value(2, 44)
        model.fit([success, failure]*128, 10, epochs=180)
        np.testing.assert_allclose(model.predict(x), [np.exp(-.1), 0], atol=.03)

    def test_value_fold_keeps_pairs_together_and_test_seeds_separate(self):
        cases = list(progress_report.cases())
        for i, count in enumerate((64, 32, 32)):
            jobs = progress.schedule(i, count)
            for j in range(0, len(jobs), 2):
                self.assertEqual(progress.fold(j), progress.fold(j+1))
                self.assertEqual(jobs[j]["seed"], jobs[j+1]["seed"])
                np.testing.assert_array_equal(jobs[j]["delta"], -np.array(jobs[j+1]["delta"]))
            for key in ("seed", "onset", "duration"):
                self.assertFalse({j[key] for j in jobs} & {j[key] for j in cases})

    def test_progress_features_are_causal(self):
        row = dict(views=[[32]*200, [16]*200, [64]*200], splits=[110, 0, 0])
        ep = progress.episode(row)
        np.testing.assert_array_equal(ep.observations[:, 200], [0, -.25, .75])
        changed = progress.episode(dict(row, views=row["views"][:2], splits=[0, 0, 0]))
        np.testing.assert_array_equal(changed.observations, ep.observations[:2])
        self.assertEqual(ep.events, [(110, .2)])

    def test_progress_recovery_uses_the_same_starts_for_every_driver(self):
        clean, left, right = [("a04", 1, d) for d in (0, 4, 8)]
        groups = {m: {clean: dict(splits=[0, 0, 6000]), left: dict(changes=5, decisions=9),
                      right: dict(changes=5, decisions=9)} for m in progress_report.MODES}
        groups["value-multi"][right]["changes"] = 4
        self.assertEqual(progress_report.subsets(groups)["both"], [left])
        groups["sparse-one"][clean]["splits"][2] = 0
        self.assertEqual(progress_report.subsets(groups)["both"], [])

    def test_rescue_return_excludes_progress_before_control_returns(self):
        job = dict(onset=2000, duration=200, limit=12300)
        self.assertEqual(rescue.reward(job, dict(splits=[500, 2300, 0])), 0.)
        self.assertAlmostEqual(rescue.reward(job, dict(splits=[0, 7300, 12300])), .98)
        self.assertGreater(rescue.reward(job, dict(splits=[0, 0, 3300])),
                           rescue.reward(job, dict(splits=[0, 0, 7300])))

    def test_rescue_update_follows_winner_and_limits_drift(self):
        x = np.zeros(32)
        noise = np.eye(32)[:2]
        np.testing.assert_array_equal(x, rescue.update(x, noise, [0., 0.]))
        for _ in range(20):
            x = rescue.update(x, noise, [1., -1.])
        self.assertGreater(x[0], 0.)
        self.assertAlmostEqual(x[0], -x[1])
        self.assertAlmostEqual(np.linalg.norm(x), .25)

    def test_rescue_challenges_are_paired_on_a_disjoint_timing_grid(self):
        jobs = list(rescue_report.cases())
        for i in range(0, len(jobs), 3):
            group = jobs[i:i+3]
            self.assertEqual([j["direction"] for j in group], [0, 4, 8])
            self.assertTrue(all(dict(j, direction=0) == group[0] for j in group))
        rng = np.random.default_rng(42)
        practice_jobs = [rescue.situation(rng, 4) for _ in range(100)]
        for key in ("seed", "onset", "duration"):
            self.assertFalse({j[key] for j in jobs} & {j[key] for j in practice_jobs})

    def test_rescue_strong_subset_requires_both_drivers_to_be_affected(self):
        clean, left, right = [("a04", 1, d) for d in (0, 4, 8)]
        parent = {clean: dict(splits=[0, 0, 6000]), left: dict(changes=4, decisions=9),
                  right: dict(changes=5, decisions=9)}
        child = dict(parent)
        child[left] = dict(changes=9, decisions=9)
        groups = rescue_report.subsets({"dagger-memory": parent, "rescue": child})
        self.assertEqual(groups["shared successes with half changed"], [right])

    def test_recurrent_steering_validation_resets_and_ignores_padding(self):
        rng = np.random.default_rng(606)
        weights = [rng.normal(0, .1, shape).astype(np.float32)
                   for shape in ((64, 96), (32, 96), (96,), (32, 1))]
        laps = [(rng.normal(size=(n, 2, 64)).astype(np.float32),
                 rng.normal(size=(n, 2)).astype(np.float32)) for n in (3, 7)]
        # Score each lap independently with a fresh state for each view.
        errors = []
        for h, y in laps:
            pred, _ = capacity.gru(weights, h)
            diff = pred[:, :, 0] - y
            errors.extend((diff[:, 0] - diff[:, 1]) * .5)
        self.assertAlmostEqual(dagger.score(weights, dagger.validation(laps)),
                               float(np.mean(np.square(errors))), places=6)

    def test_recurrent_windows_keep_paired_views_and_episode_boundaries(self):
        laps = []
        for start in (0, 100):
            t = np.arange(start, start + 60)
            y = np.column_stack([t, -t])
            laps.append((y[:, :, None], y))
        h, y = dagger.windows(laps, np.random.default_rng(129))
        np.testing.assert_array_equal(h[:, :, 0], y)
        np.testing.assert_array_equal(y[:, ::2], -y[:, 1::2])
        self.assertTrue((np.diff(y[:, ::2], axis=0) == 1).all())

    def test_dagger_report_rejects_mismatched_disturbances(self):
        rows = [{(d, "a04", 1): (0, 0, 0) for d in dagger_report.CONDITIONS}
                for _ in dagger.MODES]
        rows[-1]["left", "a04", 2] = rows[-1].pop(("left", "a04", 1))
        with self.assertRaisesRegex(ValueError, "unmatched"):
            dagger_report.summarize(rows)

    def test_dagger_probes_match_positions_and_validate_key_counts(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(dagger_report, "OUTPUT", Path(tmp)):
            file = Path(tmp) / "probe-dagger-a04.csv"
            header = "map,trial,lateral_m,forward_mps,steering,initial_m,distance_1s_m,overrides\n"
            row = "a04,1,0,3,left,0.2,7.5,"
            key = ("left", "a04", 1, "elevated", "0", "3")
            file.write_text(header + row + "12\n")
            result = dagger_report.distances("dagger", ["a04"], {key})
            self.assertEqual(result[key], (12, .2, 7.5))
            with self.assertRaisesRegex(ValueError, "unmatched"):
                dagger_report.distances("dagger", ["a04"], {(*key[:-1], "2")})
            file.write_text(header + row + "13\n")
            with self.assertRaisesRegex(ValueError, "invalid"):
                dagger_report.distances("dagger", ["a04"], {key})

    def test_correction_target_and_reference_dropout(self):
        rows = np.zeros((2, 654), np.float32)
        rows[:, 650:] = [[.5, -.5, .25, -.25], [.2, .75, 1., .5]]
        np.testing.assert_allclose(correction.targets(rows), [-.5, -.25])
        x = np.ones((2, 653), np.float32)
        correction.hide_reference(x)
        self.assertFalse(x[:, 400:600].any())
        self.assertFalse(x[:, 651:].any())
        self.assertTrue(x[:, :400].all())
        self.assertTrue(x[:, 600:651].all())

    def test_correction_mirror_and_gradient(self):
        rng = np.random.default_rng(26)
        x = rng.normal(size=(5, 653))
        y = rng.normal(size=5)
        params = [rng.normal(0, .1, size) for size in
                  [(653, 8), (8,), (8, 4), (4,), (4, 1)]]
        mirror = correction.mirror(x)
        np.testing.assert_array_equal(x, correction.mirror(mirror))
        np.testing.assert_allclose(correction.predict(params, x), -correction.predict(params, mirror))
        grads = correction.backward(params, x, y)

        def loss():
            return np.square(correction.forward(params, x)[2] - y).mean() / 2

        for value, grad in zip(params, grads, strict=True):
            original = value.copy()
            direction = rng.normal(size=value.shape)
            value[:] = original + 1e-7 * direction
            plus = loss()
            value[:] = original - 1e-7 * direction
            minus = loss()
            value[:] = original
            self.assertAlmostEqual((plus - minus) / 2e-7, (grad * direction).sum(), places=6)

    def test_visual_prediction_uses_only_commands_arriving_before_target(self):
        images = np.zeros((16, 1, 2, 20, 40), np.float32)
        images[-1, :, 0] = 1
        keys = np.zeros((16, 1, 4), np.float32)
        cache = [(np.ones((1, capacity.MEMORY), np.float32),)] * 16
        head = np.full((capacity.MEMORY + 40, 50), .001, np.float32)
        keys[9:, :, 3] = 1
        upstream, grad = capacity.visual_loss(head, cache, images, keys)
        self.assertTrue(upstream[0].any())
        self.assertFalse(upstream[1:].any())
        self.assertTrue(grad[-1].any())
        keys[10:] = 0
        actual = capacity.visual_loss(head, cache, images, keys)
        np.testing.assert_array_equal(actual[0], upstream)
        np.testing.assert_array_equal(actual[1], grad)

    def test_tracking_uses_aligned_views_and_fractions_of_key_holds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "drive.samples"
            data = np.zeros((8, 801), np.uint8)
            data[:2, 0] = 4
            data[5:, 0] = 8
            data[5, 1:] = 42
            data.tofile(path)
            plan = tracking.plan(path, 1, .1, 3, .07)
            self.assertEqual(plan["steering"], [-.4, .6])
            self.assertEqual(plan["reference"]["masks"][1], [42]*800)

    def test_tracking_selection_requires_paired_seeds_and_prefers_more_finishes(self):
        rows = [dict(track="a04", candidate=k, seed=i, splits=[0, 0, t if i < k else 0])
                for k, t in [(1, 5900), (2, 6500), (3, 7500)] for i in range(8)]
        self.assertEqual(tracking.select(rows), {"a04": 3})
        with self.assertRaises(ValueError):
            tracking.select(rows[:-1])

    def test_capacity_variants_start_with_matching_policy(self):
        rng = np.random.default_rng(449)
        base = train.initialize(rng)
        x = rng.normal(size=(7, 171, 32)).astype(np.float32)
        signals = rng.normal(size=(7, 256)).astype(np.float32)
        reference = train.forward(base, x, vectors=signals)[2]
        for mode in capacity.MODES:
            params = capacity.initialize(base, mode.startswith("wide"), mode.endswith("-gru"))
            _, hidden, logits = train.forward(params, x, vectors=signals)
            if mode.endswith("-gru"):
                correction, _ = capacity.gru(params[6:], hidden[:, None])
                logits += correction[:, 0]
            np.testing.assert_allclose(logits, reference, atol=1e-5)

    def test_gru_backpropagation_through_time(self):
        rng = np.random.default_rng(21)
        h = rng.normal(size=(5, 3, 32))
        weights = [w.astype(float) for w in
                   capacity.initialize(train.initialize(rng), False, True)[6:]]
        weights[-1][:] = rng.normal(0, .04, weights[-1].shape)
        logits, cache = capacity.gru(weights, h)
        # Last-frame loss must train earlier frames through recurrent state.
        error = np.zeros_like(logits)
        error[-1] = rng.normal(size=error[-1].shape)
        dh, grads = capacity.gru_backward(weights, h, cache, error)
        self.assertTrue(dh[0].any())
        for value, grad in zip([h, *weights], [dh, *grads], strict=True):
            delta = rng.normal(size=value.shape)
            original = value.copy()
            value[:] = original + 1e-6 * delta
            plus = capacity.gru(weights, h)[0]
            value[:] = original - 1e-6 * delta
            minus = capacity.gru(weights, h)[0]
            value[:] = original
            numeric = ((plus - minus) * error).sum() / 2e-6
            self.assertAlmostEqual(numeric, (delta * grad).sum(), places=6)

    def test_memory_comparison_excludes_repeat_spawn_and_checks_disturbances(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            csv = "map,camera,trial,lateral_m,forward_mps,cp1_ms,cp2_ms,finish_ms\n"
            csv += "".join(f"a03,elevated,{i},0,{i},0,,0\n" for i in range(13))
            for mode in ("clean", "left", "right"):
                path = folder / f"extra-wide-gru-{mode}-a03.csv"
                path.write_text(csv)
            clean, forced = capacity_report.read("wide-gru", extra=True, output=folder)
            self.assertEqual((len(clean), len(forced)), (12, 24))
            self.assertTrue(all(k[1] for k in clean))
            path.write_text(csv.replace("elevated,2,0,", "elevated,2,0.5,"))
            with self.assertRaisesRegex(ValueError, "disturbed starts"):
                capacity_report.read("wide-gru", extra=True, output=folder)

    def test_joint_credit_masks_forced_keys_and_inflight_actions(self):
        best = {}
        awards = joint.praise("a03", (6000, 0, 0), "right", best)
        self.assertEqual([a["goal"] for a in awards], ["right/a03/gate-1", "recovery"])
        credit = joint.credit(dict(direction="right", awards=awards), 400)
        self.assertFalse(credit[200:212].any())
        self.assertEqual(credit[212], .5)
        self.assertEqual(credit[294], .5)
        self.assertFalse(credit[295:].any())
        self.assertEqual(len(joint.praise("a03", (20000, 0, 0), "left", best)), 1)
        self.assertEqual(len(joint.praise("a03", (6000, 0, 0), None, best)), 1)
        self.assertEqual(joint.praise("a03", (0, 0, 0), "right", best), [])

    def test_planner_gradient_through_student_matches_finite_difference(self):
        rng = np.random.default_rng(23)
        student = [w.astype(float) for w in train.initialize(rng)]
        x = rng.normal(size=(3, 171, 32))
        keys = rng.integers(0, 2, (3, 4))
        logits = rng.normal(size=(3, 4))
        vectors = np.zeros((3, 256))
        vectors[:, :4] = np.tanh(logits / 2)
        _, upstream = train.backward(student, x, keys, vectors=vectors)
        grad = joint.message_gradient(vectors, upstream)

        def loss(z):
            vectors[:, :4] = np.tanh(z / 2)
            out = train.forward(student, x, vectors=vectors)[2]
            return (np.logaddexp(0, out) - keys * out).sum() / len(out)

        step = rng.normal(size=logits.shape) * 1e-6
        numeric = (loss(logits + step) - loss(logits - step)) / 2e-6
        self.assertAlmostEqual(numeric, (grad * step).sum() / 1e-6, places=7)

    def test_joint_episode_updates_both_models_even_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(21)
            data = rng.integers(0, 65, (360, 801), dtype=np.uint8)
            data[:, 0] = 9
            with continuous.staging(root) as base:
                data.tofile(base / "lap-0.samples")
                images, _ = train.lap(base / "lap-0.samples")
                continuous.save(base, transformer.initialize(42), train.initialize(rng),
                                np.zeros((211, 150), np.float32), images)
                (base / "model.json").write_text("[]")
                continuous.publish(base, dict(step=0, best={}, history=[], replay={"lap-0.samples": {}}))
            with patch.object(continuous, "collect", return_value=((0, 0, 0), data)), \
                    patch("builtins.print"):
                joint.step(root, ["a03"])
            for name in ("direct.json", "forecast.json", "predictive.json"):
                self.assertNotEqual(json.loads((base / name).read_text())["weights"],
                                    json.loads((root / "current" / name).read_text())["weights"])
            state = json.loads((root / "current/state.json").read_text())
            self.assertEqual(list(state["replay"]), ["lap-0.samples"])

    def test_distillation_replays_successes_and_resumes_after_a_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(45)
            samples = rng.integers(0, 65, (150, 801), dtype=np.uint8)
            samples[:, 0] = 9
            with continuous.staging(root) as folder:
                train.save(folder / "predictive.json", train.initialize(rng),
                           rng.random((150, 2, 20, 40), dtype=np.float32), 1.5)
                continuous.publish(folder, dict(step=0, successes=0, history=[], pending=[{}]))
            model = root / "current/predictive.json"
            original = json.loads(model.read_text())["weights"]
            with patch.object(continuous, "collect", return_value=((0, 0, 3000), samples)), \
                    patch("builtins.print"):
                with self.assertRaises(ValueError):
                    distill.step(root, "a04", 42, [0, 0, 2980])
                distill.step(root, "a04", 42, [0, 0, 3000])
            first = json.loads(model.read_text())["weights"]
            self.assertNotEqual(original[0], first[0])
            # The last 256 dense inputs are the silent strategy channel.
            self.assertEqual(original[2][-256*32:], first[2][-256*32:])
            self.assertEqual((root / "current/lap-0.samples").read_bytes(), samples[:-5].tobytes())
            with patch.object(continuous, "collect", return_value=((0, 0, 0), samples)), \
                    patch("builtins.print"):
                distill.step(root, "a04", 43)
            self.assertNotEqual(first, json.loads(model.read_text())["weights"])
            state = json.loads((root / "current/state.json").read_text())
            self.assertNotIn("pending", state)
            self.assertEqual((state["step"], state["successes"], state["imported"]), (2, 1, 1))

    def test_steering_prior_requires_three_laps_per_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, (n, key) in enumerate([(5, 4), (10, 8), (10, 8), (15, 0)]):
                path = Path(tmp) / f"{i}.samples"
                frames = np.zeros((n, 801), np.uint8)
                frames[:, 0] = key
                frames[0, 1:] = i
                frames.tofile(path)
                paths.append(path)
            memory = openings.fit(paths, 0)
            np.testing.assert_allclose(memory["steering"], [.25, 2/3])
            self.assertEqual([cue[0] for cue in memory["cues"]], list(range(4)))

    def test_opening_search_prefers_finishes_and_faster_times(self):
        rows = [dict(candidate=i, splits=splits) for i, splits in enumerate(
            [(5000, 7000, 0), (0, 0, 50000), (0, 0, 12000)])]
        self.assertEqual(openings.rank(rows, [0, 1, 2]), [2, 1, 0])

    def test_anonymous_praise_credits_only_recent_delivered_actions(self):
        best = {}
        awards = feedback.score([feedback.Praise(190, 1.)], best)
        self.assertEqual(best, {})
        self.assertEqual(feedback.credit(awards, 8, period_ms=20, delay_ms=100, window_ms=60),
                         [0, 0, 1, 1, 1, 0, 0, 0])
        self.assertEqual(feedback.credit(awards, 4, period_ms=20, delay_ms=200, window_ms=60),
                         [0, 0, 0, 0])

    def test_improvement_is_per_goal_bounded_and_requires_success(self):
        best = {}
        def walk(cost):
            return feedback.Praise(1000, 1., "walk", cost)
        first = feedback.score([walk(100), walk(80)], best)
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["bonus"], 0)
        self.assertEqual(feedback.score([], best), [])
        self.assertAlmostEqual(feedback.score([walk(95)], best)[0]["bonus"], .125)
        self.assertEqual(feedback.score([walk(110)], best)[0]["bonus"], 0)
        self.assertEqual(best, {"walk": 95})
        self.assertEqual(feedback.score([walk(1)], best)[0]["bonus"], .25)
        with self.assertRaises(ValueError):
            feedback.score([walk(float("nan"))], best)

    def test_gate_rewards_and_finish_have_bounded_delayed_credit(self):
        awards = feedback.score(continuous.milestones("a01", [5000, 9500, 15000]), {})
        self.assertEqual([a["praise"] for a in awards], [.2, .2, 1.])
        credit = continuous.credit_for(awards, 800)
        self.assertEqual(np.count_nonzero(credit), 600)
        self.assertEqual(credit[44], 0)
        self.assertAlmostEqual(credit[45], .2)
        self.assertEqual(credit[245], 0)
        self.assertEqual(credit[744], 1)
        self.assertEqual(credit[745], 0)
        keys = np.zeros((800, 4), np.float32)
        keys[45, 0] = 1
        labels, count = frequency.windows(keys, np.array([280, 9000]), credit)
        self.assertEqual(labels[0, 0], 1.)
        self.assertAlmostEqual(count[0, 0], .2)
        self.assertFalse(count[1].any())

    def test_audit_detects_changed_rewards(self):
        record = dict(track="a03", gain=1., splits=[5000, 0, 0], replay="section-0.samples",
                      awards=[dict(goal="a03/gate-1", at_ms=5000, praise=.2, bonus=0.)])
        state = dict(sections=1, teacher_best={"a03/gate-1": 5000})
        continuous_report.verify_awards([record], state)
        record["awards"][0]["bonus"] = 1.
        with self.assertRaises(ValueError):
            continuous_report.verify_awards([record], state)

    def test_gate_on_timeout_trains_only_from_the_teacher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            base.mkdir()
            rng = np.random.default_rng(42)
            data = rng.integers(0, 65, (301, 801), dtype=np.uint8)
            data[:, 0] = 1
            data.tofile(base / "seed.samples")
            images, _ = train.lap(base / "seed.samples")
            continuous.save(base, transformer.initialize(42), train.initialize(rng),
                            np.zeros((211, 150), np.float32), images)
            continuous.bootstrap(root, base, [base / "seed.samples"])
            child = root / "experiment"
            child.mkdir()
            continuous.fork_practice(root, child)
            with patch.object(continuous, "collect", return_value=((5000, 0, 0), data)), \
                    patch("builtins.print"):
                continuous.step(child, ["a03"], "rewarded")
                first = (child / "current").resolve()
                continuous.step(child, ["a03"], "rewarded")
            state = json.loads((child / "current/state.json").read_text())
            self.assertEqual((state["successes"], state["sections"]), (0, 1))
            self.assertEqual((child / "current/section-0.samples").read_bytes(),
                             data[30:245].tobytes())
            self.assertEqual(state["teacher_best"], {"a03/gate-1": 5000})
            self.assertEqual(state["paired_best"], state["teacher_best"])
            before, solo, paired = [prediction.load_teacher(d / "direct.json")
                                    for d in [root / "current", first, child / "current"]]
            self.assertFalse(np.array_equal(before[-1], solo[-1]))
            np.testing.assert_array_equal(solo[-1], paired[-1])
            self.assertFalse((root / "current/section-0.samples").exists())

    def test_only_delivered_solo_teacher_intentions_enter_replay(self):
        samples = np.arange(40)
        self.assertIsNone(continuous.accepted(samples, 0, True))
        self.assertIsNone(continuous.accepted(samples, 790, False))
        np.testing.assert_array_equal(continuous.accepted(samples, 790, True),
                                      np.arange(30, 35))

    def test_continual_training_resumes_and_preserves_previous_snapshot(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            base.mkdir()
            data = rng.integers(0, 65, (200, 801), dtype=np.uint8)
            data[:, 0] = 1
            data.tofile(base / "seed.samples")
            images, _ = train.lap(base / "seed.samples")
            continuous.save(base, transformer.initialize(42), train.initialize(rng),
                            np.zeros((211, 150), np.float32), images)
            def weights(folder, name):
                return json.loads((folder / name).read_text())["weights"]

            continuous.bootstrap(root, base, [base / "seed.samples"])
            with patch.object(continuous, "collect", return_value=((0, 0, 4000), data)), \
                    patch("builtins.print"):
                continuous.step(root, ["a03"])
                first = (root / "current").resolve()
                self.assertTrue((first / "teacher-0.samples").exists())
                self.assertNotEqual(weights(first, "direct.json"), weights(base, "direct.json"))
                continuous.bootstrap(root, base, [])
                continuous.step(root, ["a03"])
            second = (root / "current").resolve()
            state = json.loads((second / "state.json").read_text())
            self.assertEqual((state["step"], state["successes"]), (2, 1))
            self.assertIsNone(state["history"][-1]["gain"])
            self.assertEqual(weights(first, "direct.json"), weights(second, "direct.json"))
            for name in ["forecast.json", "predictive.json"]:
                self.assertNotEqual(weights(first, name), weights(second, name))
            with patch.object(continuous, "collect", return_value=((0, 0, 0), data)), \
                    patch.object(continuous, "save", side_effect=RuntimeError), \
                    self.assertRaises(RuntimeError):
                continuous.step(root, ["a03"])
            self.assertEqual((root / "current").resolve(), second)
            self.assertEqual(set(root.glob("snapshot-*")), {first, second})

    def test_frequency_report_rejects_unmatched_interventions(self):
        rows = [dict(map="a03", trial=str(i), steering=side,
                     lateral_m="0.3", forward_mps="2.0")
                for i in range(1, 4) for side in ("left", "right")]
        self.assertEqual(len(frequency_report.checked(rows, "a03", "recovery")), 6)
        with self.assertRaises(ValueError):
            frequency_report.checked(rows[:-1], "a03", "recovery")
        rows[1]["lateral_m"] = "0.4"
        with self.assertRaises(ValueError):
            frequency_report.checked(rows, "a03", "recovery")

    def test_frequency_off_grid_launch_observes_past_and_targets_future(self):
        times = frequency.launches(36, 50)
        np.testing.assert_array_equal(times, [0, 50, 100])
        images = np.arange(36).reshape(-1, 1, 1, 1)
        np.testing.assert_array_equal(frequency.snapshots(images, times)[:, :, 0, 0],
                                      [[0, 0, 0], [2, 0, 0], [5, 0, 0]])
        keys = np.zeros((36, 4), np.float32)
        keys[33, 2] = 1
        y, counts = frequency.windows(keys, times)
        self.assertEqual(y[1, 2], .5)
        np.testing.assert_array_equal(counts.sum(1), [24, 12, 4])
        self.assertFalse(counts[:, 60:].any())

    def test_overlapping_windows_match_legacy_at_600_ms(self):
        keys = np.random.default_rng(13).integers(2, size=(127, 4))
        expected = direct.targets(keys)
        actual = frequency.windows(keys, frequency.launches(len(keys), 600))
        for old, new in zip(expected, actual):
            np.testing.assert_array_equal(old, new)

    def test_each_forecast_uses_the_most_recent_published_plan(self):
        for hz in frequency.RATES:
            period = 1000 // hz
            frames = 110
            times = frequency.launches(frames, period)
            x = times[:, None] / 2000
            result = prediction.forecast(x, np.ones((1, 150)), frames - 30, period)
            expected = (np.arange(frames - 30) * 20 // period) * period / 2000
            np.testing.assert_allclose(result[:, 0], expected)

    def test_memory_blocks_are_independent(self):
        params = transformer.initialize(42)
        screens = np.random.default_rng(13).normal(size=(15, 2400)).astype(np.float32)
        before = frequency.forward(params, screens, 500)
        screens[:12] = 0
        after = frequency.forward(params, screens, 500)
        np.testing.assert_array_equal(before[12:], after[12:])
        self.assertFalse(np.array_equal(before[:12], after[:12]))

    def test_forecast_uses_the_previous_decision_and_current_observation(self):
        rng = np.random.default_rng(13)
        images = rng.random((91, 2, 20, 40), dtype=np.float32)
        head = rng.normal(0, .01, (211, 150)).astype(np.float32)
        params = transformer.initialize(42)
        signals = prediction.signals(params, head, images)
        self.assertFalse(signals[:30].any())
        images[1:60, 0] = 0
        changed = prediction.signals(params, head, images)
        np.testing.assert_allclose(changed[30:60, :4], signals[30:60, :4])
        self.assertTrue(np.any(changed[60, :4] != signals[60, :4]))
        np.testing.assert_allclose(changed[30, 4:54], changed[30, 4:54].clip(-1, 0))
        images[61:] = 1
        np.testing.assert_allclose(prediction.signals(params, head, images)[:61], changed[:61])

    def test_forecast_interpolates_and_replaces_the_published_window(self):
        x = np.eye(2)
        head = np.zeros((2, 150))
        head[0, 50:100] = 2
        head[1, :50] = .25
        result = prediction.forecast(x, head, 31)
        np.testing.assert_allclose(result[[0, 10, 15, 25, 30], 0], [0, 2/3, 1, 1/3, .25])

    def test_direct_keyboard_future_window_and_partial_slot(self):
        keys = np.zeros((63, 4), np.float32)
        keys[:30] = 1
        keys[31, 2] = keys[59, 1] = keys[62, 3] = 1
        y, counts = direct.targets(keys)
        self.assertEqual(y.shape, (2, 64))
        self.assertEqual(y[0, 2], .5)
        self.assertEqual(y[0, 57], .5)
        self.assertEqual(y[1, 7], 1)
        self.assertEqual(y.sum(), 2)
        self.assertEqual(counts.sum(), 33 * 4)
        self.assertFalse(counts[:, 60:].any())
        self.assertEqual(counts[1, 7], 1)
        self.assertEqual(direct.targets(keys[:30])[0].shape, (0, 64))

    def test_student_checks_finish_and_sample_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "a03"
            folder.mkdir()
            (root / "a03.csv").write_text(
                "map,trial,finish_ms\na03,1,730\na03,2,0\n")
            lap = folder / "1.samples"
            lap.write_bytes(bytes(801))
            with self.assertRaises(ValueError):
                internalise.successes(root, root)
            lap.write_bytes(bytes(1602))
            self.assertEqual(internalise.successes(root, root), [lap])
            (folder / "2.samples").write_bytes(bytes(1602))
            with self.assertRaises(ValueError):
                internalise.successes(root, root)

    def test_exchange_laps_are_disjoint_and_sorted_by_time(self):
        manifest = Path(train.__file__).with_name("smoke") / "a01-tmx.txt"
        rows = [tuple(map(int, row.split())) for row in manifest.read_text().splitlines()]
        ids, times = zip(*rows)
        self.assertEqual(sorted(times), list(times))
        self.assertEqual(len(set(ids)), len(rows))
        training, validation = train.split(ids)
        self.assertTrue(set(training).isdisjoint(validation))
        self.assertEqual(len(training) + len(validation), 4 + len(ids))
        self.assertEqual(validation[1:], [train.ROOT / f"tmx/{i}.samples" for i in ids[2::5]])

    def test_multi_split_keeps_validation_and_unseen_tracks_out(self):
        training, validation = train.multi_split()
        all_paths = training + validation
        self.assertEqual(len(all_paths), len(set(all_paths)))
        self.assertEqual({p.parent.parent.name for p in all_paths}, {"a01", "a02", "a03"})
        for name in ("a01", "a02", "a03"):
            manifest = Path(train.__file__).with_name("smoke") / f"{name}-tmx.txt"
            rows = [tuple(map(int, line.split())) for line in manifest.read_text().splitlines()]
            self.assertEqual(rows, sorted(rows, key=lambda row: row[1]))
            cache = train.ROOT.parent / name / "multi"
            expected = [cache / "ghost-2.samples"] + [cache / f"{i}.samples" for i, _ in rows[2::5]]
            self.assertEqual([p for p in validation if p.parent == cache], expected)
            self.assertEqual(sum(p.parent == cache for p in all_paths), len(rows) + 4)

    def test_pool_has_disjoint_maps_and_whole_validation_laps(self):
        training, validation = train.pool_split()
        maps = {f"a{i:02}" for i in range(1, 13)} - {"a08", "a09"}
        self.assertEqual({p.parent.parent.name for p in training}, maps)
        self.assertEqual(len(training), 3 * len(maps))
        self.assertEqual(len(validation), len(maps))
        for name in maps:
            cache = train.ROOT.parent / name / "pool"
            self.assertIn(cache / "ghost-2.samples", validation)
            self.assertEqual([p for p in training if p.parent == cache],
                             [cache / f"ghost-{i}.samples" for i in (0, 1, 3)])

    def test_pool_balances_before_mirroring_and_resamples(self):
        rng = np.random.default_rng(7)
        order = train.balanced_order([8, 4, 20], rng)
        originals = sorted(order[order < 32])
        self.assertEqual(len(set(originals)), 12)
        self.assertEqual(originals, sorted(order[order >= 32] - 32))
        np.testing.assert_array_equal(np.histogram(originals, bins=[0, 8, 12, 32])[0], [4, 4, 4])
        self.assertFalse(np.array_equal(sorted(order), sorted(train.balanced_order([8, 4, 20], rng))))
        with self.assertRaises(ValueError):
            train.balanced_order([1, 0], rng)

    def test_intent_split_holds_out_whole_laps_and_maps(self):
        training, validation = moves.split(train.ROOT)
        self.assertEqual((len(training), len(validation)), (70, 20))
        self.assertEqual(len(set(training + validation)), 90)
        for path in training + validation:
            self.assertNotIn(path.parent.parent.name, {"a13", "a14", "a15"})
        for paths, count in [(training, 40), (validation, 10)]:
            self.assertEqual(sum(p.stem.isdigit() for p in paths), count)

    def test_drift_requires_slip_and_same_direction_braking(self):
        # Car turns right while its velocity lags the heading by ten degrees.
        angle = np.linspace(0, .55, moves.WINDOW)
        poses = np.zeros((moves.WINDOW, 8))
        poses[:, 5] = -np.sin(angle / 2)
        poses[:, 7] = np.cos(angle / 2)
        keys = np.zeros((moves.WINDOW, 4))
        keys[:, 3] = 1
        for offset in [0, .18]:
            poses[:, 0] = -np.cumsum(np.sin(angle - offset))
            poses[:, 2] = np.cumsum(np.cos(angle - offset))
            keys[:, 1] = 0
            self.assertTrue((moves.infer(poses, keys) == 3).all())
            keys[:4, 1] = 1
            self.assertTrue((moves.infer(poses, keys) == (5 if offset else 3)).all())
        poses[:, [0, 5]] *= -1
        self.assertTrue((moves.infer(poses, keys) == 2).all())
        self.assertTrue((moves.infer(poses, keys[:, [0, 1, 3, 2]]) == 4).all())
        with self.assertRaises(ValueError):
            moves.infer(poses[:-1], keys)

    def test_strategy_mirrors_and_changes_predictions(self):
        rng = np.random.default_rng(42)
        params = train.initialize(rng)
        images = rng.random((6, 2, 20, 40))
        ids = np.arange(6)
        original = train.predict(params, images, ids)
        mirrored = train.predict(params, images[:, :, :, ::-1], moves.MIRROR[ids])
        np.testing.assert_allclose(original, mirrored[:, [0, 1, 3, 2]])
        neutral = train.predict(params, images)
        np.testing.assert_allclose(original[0], neutral[0])
        self.assertFalse(np.allclose(original[1:], neutral[1:]))

    def test_history_resets_between_laps(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for level in (0, 64):
                path = Path(tmp) / f"{level}.samples"
                samples = np.full((6, 801), level, dtype=np.uint8)
                samples[:, 0] = 5
                samples.tofile(path)
                paths.append(path)
            images, keys = train.load(paths)
            self.assertFalse(images[:, 1].any())
            np.testing.assert_array_equal(keys[6], [1, 0, 1, 0])

    def test_gradient_and_neutral_strategy(self):
        rng = np.random.default_rng(5)
        params = [p.astype(float) for p in train.initialize(rng)]
        x = train.patches(rng.random((3, 2, 20, 40)))
        y = rng.integers(0, 2, size=(3, 4))
        gradients = train.gradients(params, x, y)
        self.assertFalse(gradients[2][-256:].any())

        def loss():
            logits = train.forward(params, x)[2]
            return (np.logaddexp(0, logits) - y * logits).sum() / len(y)

        for p, g in zip(params, gradients):
            i = np.argmax(abs(g))
            value = p.flat[i]
            p.flat[i] = value + 1e-6
            above = loss()
            p.flat[i] = value - 1e-6
            below = loss()
            p.flat[i] = value
            self.assertAlmostEqual((above - below) / 2e-6, g.flat[i], places=6)

    def test_learned_gradient_accumulates_repeated_negative_entries(self):
        rng = np.random.default_rng(9)
        params = [p.astype(float) for p in train.initialize(rng)]
        table = train.initial_embeddings().astype(float)
        params.append(table)
        x = train.patches(rng.random((4, 2, 20, 40)))
        y = rng.integers(0, 2, size=(4, 4))
        ids = np.array([0, 2, 2, 5])
        gradient = train.gradients(params, x, y, ids)[-1]
        self.assertFalse(gradient[[0, 1, 3, 4]].any())
        col = np.argmax(np.where(table[2] < 0, abs(gradient[2]), 0))
        self.assertGreater(abs(gradient[2, col]), 1e-6)

        def loss(delta):
            table[2, col] += delta
            logits = train.forward(params, x, ids)[2]
            table[2, col] -= delta
            return (np.logaddexp(0, logits) - y * logits).sum() / len(y)

        numeric = (loss(1e-6) - loss(-1e-6)) / 2e-6
        self.assertAlmostEqual(gradient[2, col], numeric, places=6)

    def test_embeddings_update_and_keep_silence_zero(self):
        rng = np.random.default_rng(7)
        images = rng.random((60, 2, 20, 40), dtype=np.float32)
        ids = np.arange(len(images)) % 6
        y = rng.integers(0, 2, size=(len(ids), 4)).astype(np.float32)
        _, params = next(train.train(images, y, rng, 1, ids=ids, learned=True))
        self.assertFalse(params[-1][0].any())
        self.assertTrue(np.all(np.any(params[-1][1:] != train.initial_embeddings()[1:], axis=1)))
        original = train.predict(params, images, ids)
        mirrored = train.predict(params, images[:, :, :, ::-1], moves.MIRROR[ids])
        np.testing.assert_allclose(original, mirrored[:, [0, 1, 3, 2]])
        np.testing.assert_allclose(original[::6], train.predict(params, images)[::6])

    def test_causal_attention_ignores_future_frames_and_padding(self):
        params = transformer.initialize(42)
        x = np.random.default_rng(1).normal(size=(2, 6, 2400)).astype(np.float32)
        logits = transformer.forward(params, x)[0]
        prefix = transformer.forward(params, x[:, :3])[0]
        np.testing.assert_allclose(logits[:, :3], prefix, atol=1e-5)
        x[:, :3] = 0
        changed = transformer.forward(params, x)[0]
        self.assertFalse(np.allclose(logits[:, -1], changed[:, -1]))

    def test_transformer_derivatives(self):
        rng = np.random.default_rng(21)
        params = [w.astype(float) for w in transformer.initialize(2)]
        x = rng.normal(size=(1, 4, 2400))
        logits, cache = transformer.forward(params, x)
        direction = rng.normal(size=logits.shape)
        grads = transformer.backward(params, x, cache, direction)
        for w, grad in zip(params, grads, strict=True):
            index = np.unravel_index(np.argmax(abs(grad)), w.shape)
            start = w[index]
            w[index] = start + 1e-6
            plus = transformer.forward(params, x)[0]
            w[index] = start - 1e-6
            minus = transformer.forward(params, x)[0]
            w[index] = start
            self.assertAlmostEqual(grad[index], np.sum((plus-minus)*direction) / 2e-6, places=5)

    def test_selective_plans_replace_prior_messages_with_silence(self):
        np.testing.assert_array_equal(transformer.expand([6, 0, 64], 92),
                                      np.repeat([0, 6, 0, 64], [30, 30, 30, 2]))
        p = np.zeros((1, 64), np.float32)
        p[0, [0, 63]] = [.25, .75]
        x = transformer.gate_features(p)[0]
        self.assertEqual(len(x), 193)
        np.testing.assert_array_equal(x[[0, 1, 64, 128, 192]], [1, .25, .75, 1, .75])

    def test_frozen_teacher_ids_preserve_orientation_and_lap_tails(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "a01" / "intent"
            folder.mkdir(parents=True)
            paths = [folder / f"{i}.samples" for i in range(2)]
            paths[0].write_bytes(bytes(44 * 801))
            paths[1].write_bytes(bytes(45 * 801))
            profile = folder / "train.csv"
            profile.write_text("map,lap,request_ms,token,reflected\n"
                               "a01,0,0,56,62\na01,1,0,64,41\na01,1,600,7,7\n")
            ids = influence.teacher_ids(paths, profile)
        np.testing.assert_array_equal(ids, np.repeat([56, 0, 64, 7, 62, 0, 41, 7],
                                                     [30, 14, 30, 15] * 2))

    def test_strength_sampling_and_frozen_strategy_gradients(self):
        rng = np.random.default_rng(7)
        alpha = influence.magnitudes(rng, 10000)
        self.assertAlmostEqual((alpha == 1).mean(), 1 / 3, delta=.02)
        self.assertTrue(np.all((alpha >= 0) & (alpha <= 1)))
        x = train.patches(rng.random((3, 2, 20, 40), dtype=np.float32))
        y = np.ones((3, 4), np.float32)
        params = train.initialize(rng)
        table = train.initial_embeddings(65)
        ids = np.array([0, 6, 64])
        fixed, _ = train.backward(params, x, y, vectors=table[ids] * .25)
        control, _ = train.backward(params + [table * .25], x, y, ids)
        for a, b in zip(fixed, control[:6], strict=True):
            np.testing.assert_array_equal(a, b)

    def test_embedding_scaling_and_logit_blending_straddle_relu(self):
        params = [np.zeros_like(p) for p in train.initialize(np.random.default_rng(42))]
        params.append(np.zeros((65, 256), np.float32))
        params[6][1, 0] = 1
        params[2][-256, 0] = 1
        params[3][0] = -.5
        params[4][0, 0] = 1
        frames = np.zeros((2, 2, 20, 40), np.float32)
        result = {(method, level): logits for method, level, logits in
                  influence.sweep(params, frames, np.array([0, 1]))}
        self.assertEqual(len(result), 10)
        for logits in result.values():
            self.assertFalse(logits[0].any())
        self.assertEqual(result["shared", 0][1, 0], 0)
        self.assertEqual(result["shared", 100][1, 0], .5)
        self.assertEqual(result["embedding", 50][1, 0], 0)
        self.assertEqual(result["logits", 50][1, 0], .25)

    def test_paired_finishes_distinguish_same_totals_on_different_starts(self):
        solo = [dict(map="a03", trial=0, finish_ms=20000), dict(map="a03", trial=1, finish_ms=0)]
        aided = [dict(map="a03", trial=0, finish_ms=0), dict(map="a03", trial=1, finish_ms=21000)]
        runs = {("shared", 0): solo, ("logits", 25): aided}
        baseline, comparison = influence_report.summary({key: {} for key in runs}, runs)
        self.assertEqual(baseline["finishes"], comparison["finishes"])
        self.assertEqual((comparison["gained"], comparison["lost"]), (1, 1))

    def test_practice_comparison_checks_pairing_and_gate_counts(self):
        win = dict(cp1_ms="15000", cp2_ms="", finish_ms="25000")
        timeout = dict(cp1_ms="0", cp2_ms="", finish_ms="0")
        group = {"0": {1: win, 2: win}, "25": {1: win, 2: timeout},
                 "adaptive": {1: timeout, 2: win}}
        adaptive = list(practice_report.compare(group))[-1]
        self.assertEqual(adaptive["gained_vs_fixed"], 1)
        self.assertEqual(adaptive["lost_vs_fixed"], 1)
        self.assertEqual(adaptive["checkpoints"], 1)
        group["adaptive"].pop(2)
        with self.assertRaises(ValueError):
            list(practice_report.compare(group))

    def test_practice_reward_requires_an_official_finish_for_the_bonus(self):
        near = practice.reward(dict(progress=1., splits=[10000, 0, 0]))
        early = practice.reward(dict(progress=.6, splits=[10000, 0, 20000]))
        late = practice.reward(dict(progress=.9, splits=[10000, 0, 30000]))
        self.assertEqual(near, 1.25)
        self.assertGreater(early, late)
        self.assertGreater(late, near)

    def test_practice_updates_follow_the_better_paired_policy(self):
        plus = dict(track="a01", seed=4, start=[.2, 1.], reward=.7)
        minus = dict(plus, reward=.2)
        zero = np.zeros(2)
        directions = np.array([[1., -1.]])
        step = practice.update(zero, directions, [plus, minus])
        self.assertGreater(step[0], 0)
        self.assertLess(step[1], 0)
        np.testing.assert_allclose(practice.update(zero, directions, [minus, plus]), -step)
        np.testing.assert_array_equal(practice.update(zero, directions, [plus, plus]), zero)
        with self.assertRaises(ValueError):
            practice.update(zero, directions, [plus, dict(minus, seed=5)])

    def test_planner_observes_only_the_prior_window_and_resets(self):
        images = np.broadcast_to(np.arange(91)[:, None, None, None], (91, 2, 20, 40))
        snapshots = planner.snapshots(images)
        np.testing.assert_array_equal(snapshots[:, :, 0, 0],
                                      [[0, 0, 0], [30, 15, 0], [60, 45, 30]])
        params = [np.zeros((2400, 64)), np.zeros(64), np.zeros((64, 64)), np.arange(64)]
        np.testing.assert_array_equal(planner.messages(params, images),
                                      np.repeat([0, 64], [30, 61]))
        self.assertFalse(planner.messages(params, images[:30]).any())

    def test_planner_labels_follow_decisions_and_skip_short_tails(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "a01" / "intent"
            folder.mkdir(parents=True)
            path = folder / "lap.samples"
            samples = np.zeros((66, 801), np.uint8)
            samples[0, 1] = 64
            samples[1:, 1:] = 32
            samples.tofile(path)
            profile = folder / "train.csv"
            profile.write_text("map,lap,request_ms,token,reflected\n"
                               "a01,lap,0,2,4\na01,lap,600,56,62\n")
            x, y = planner.examples([path], profile, mirror=True)
        np.testing.assert_array_equal(y, [56, 62])
        self.assertEqual(x[0, 0], 1)
        self.assertEqual(x[1, 39], 1)
        self.assertEqual(x.sum(), 6)

    def test_vocabulary_channel_is_discrete_and_resets_at_lap_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for n in [36, 48]:
                path = Path(tmp) / f"{n}.samples"
                path.write_bytes(bytes(n * 801))
                poses = np.zeros((n, 8), "<f4")
                poses[:, 2] = np.arange(n)
                poses[:, 7] = 1
                poses.tofile(path.with_suffix(".poses"))
                paths.append(path)
            x, indices, _ = vocab.windows(paths)
        np.testing.assert_array_equal(indices, np.repeat([0, -1, 1, 2], [30, 6, 30, 18]))
        np.testing.assert_array_equal(vocab.window_starts(indices), [0, 36, 66])
        enc = vocab.Encoder(x, indices, 42, 16)
        ids = enc.encode(x, indices)
        self.assertEqual(len(set(ids[:30])), 1)
        self.assertTrue((ids[:30] > 0).all())
        self.assertFalse(ids[30:36].any())
        both = enc.select(np.arange(2 * len(indices)))
        np.testing.assert_array_equal(both, np.concatenate([ids, enc.encode(x * vocab.REFLECT, indices)]))

    def test_vocabulary_soft_gradient_and_dropout(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(4, 9))
        enc = vocab.Encoder(x, np.arange(4), 12, 32)
        enc.weights = [w.astype(float) for w in enc.weights]
        prob, cache = enc.forward(x)
        self.assertEqual(prob.shape, (4, 32))
        dp = rng.normal(size=prob.shape)
        for w, grad in zip(enc.weights, enc.derivative(dp, prob, cache)):
            i = np.unravel_index(abs(grad).argmax(), w.shape)
            value = w[i]
            w[i] = value + 1e-6
            above = (enc.forward(x)[0] * dp).sum()
            w[i] = value - 1e-6
            below = (enc.forward(x)[0] * dp).sum()
            w[i] = value
            self.assertAlmostEqual((above - below) / 2e-6, grad[i], places=6)
        enc.select(np.array([0, 5, 2, 7]))
        signal = rng.normal(size=(4, 256))
        table = train.initial_embeddings(33)
        self.assertFalse(any(g.any() for g in enc.backward(signal, table, np.zeros(4))))

    def test_independent_tokens_do_not_require_a_reflection_partner(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(2, 9)).astype(np.float32)
        indices = np.arange(2)
        encoder = vocab.Encoder(x, indices, 42, 128)
        encoder.weights[3][-1] = 100
        np.testing.assert_array_equal(encoder.select(np.arange(4)), [128] * 4)
        images = rng.random((4, 2, 20, 40), dtype=np.float32)
        labels = np.ones((4, 4), dtype=np.float32)
        _, params = next(train.train(images, labels, rng, 1, [2], learned=True, encoder=encoder))
        self.assertEqual(params[6].shape, (129, 256))
        self.assertFalse(params[6][0].any())
        ids = np.full(4, 128)
        expected = train.forward(params, train.patches(images), ids)[2]
        np.testing.assert_allclose(train.predict(params, images, ids, ensemble=False), expected)

    def test_coverage_excludes_the_target_lap(self):
        tokens = [dict(laps=4, windows=10), dict(laps=1, windows=2)]
        distinct, share = coverage(tokens, 4, 3)
        self.assertEqual(distinct, 1.75)
        self.assertAlmostEqual(share, 10 / 12)

    def test_window_usage_discounts_rare_tokens(self):
        uniform = usage([50, 0, 50])
        self.assertEqual(uniform["used"], 2)
        self.assertEqual(uniform["effective"], 2)
        skew = usage([197, 2, 1])
        self.assertEqual(skew["common"], 2)
        self.assertEqual(skew["used"], 3)
        self.assertLess(skew["effective"], 1.1)

    def test_mirroring_swaps_steering(self):
        rng = np.random.default_rng(7)
        params = train.initialize(rng)
        image = rng.random((1, 2, 20, 40))
        original = train.predict(params, image)
        flipped = train.predict(params, image[:, :, :, ::-1])
        np.testing.assert_allclose(original, flipped[:, [0, 1, 3, 2]])


class SpatialTests(unittest.TestCase):
    def test_expansion_preserves_single_plane_replay(self):
        params = together.initial() + [np.zeros(65, np.float32)]
        moments = together.zeros(params)
        frames = np.random.default_rng(82).integers(0, 65, (60, 800), dtype=np.uint8)
        before = motivation.sequence(params, frames)
        spatial.expand(params, moments)
        after = motivation.sequence(params, np.tile(frames, (1, 4)))
        np.testing.assert_allclose(before, after, atol=1e-5)
        for group in moments:
            self.assertEqual([p.shape for p in params], [p.shape for p in group])

    def test_averaging_removes_channel_preferences_only_in_the_copy(self):
        params = together.initial() + [np.zeros(65, np.float32)]
        spatial.expand(params, together.zeros(params))
        params[0][0, 0] += 1
        params[12][0, 0] -= 1
        averaged = spatial.average_inputs(params)
        for i, n in ((0, 2), (12, 3)):
            original = params[i].reshape(n, 4, -1)
            tied = averaged[i].reshape(n, 4, -1)
            np.testing.assert_array_equal(tied[:, 0], tied[:, 3])
            np.testing.assert_allclose(tied.sum(1), original.sum(1), atol=1e-6)
            self.assertFalse(np.array_equal(tied, original))

    def test_rgb_kernel_gradients(self):
        rng = np.random.default_rng(847)
        rgb = rng.integers(0, 256, (2, 2400), dtype=np.uint8)
        params = [p.astype(float) for p in spatial.initialize()]
        features, cache = spatial.encode(params, rgb)
        self.assertEqual(features.shape, (2, 4, 20, 40))
        error = rng.normal(size=features.shape)
        grads = spatial.backward(params, cache, error)
        for p, g in zip(params, grads, strict=True):
            i = np.argmax(abs(g))
            eps = 1e-7
            p.flat[i] += eps
            high = (spatial.encode(params, rgb)[0] * error).sum()
            p.flat[i] -= 2*eps
            low = (spatial.encode(params, rgb)[0] * error).sum()
            p.flat[i] += eps
            self.assertAlmostEqual(g.flat[i], (high-low)/(2*eps), delta=1e-5)

    def test_feature_gradients_distinguish_planes(self):
        rng = np.random.default_rng(283)
        params = together.initial() + [np.zeros(65, np.float32)]
        spatial.expand(params, together.zeros(params))
        for i in (0, 12):
            params[i] *= rng.uniform(.5, 1.5, size=params[i].shape)
        x = rng.uniform(.1, .9, (49, 4, 20, 40)).astype(np.float32)
        # Hold the mean (and hence the forecast residual) exactly fixed.
        x[:, 1] = 1 - x[:, 0]
        x[:, 3] = 1 - x[:, 2]
        error = np.zeros((49, 4), np.float32)
        error[36:, 2] = 1
        _, motor, planner = motivation.sequence(params, x*64, error, input_grad=True)
        for grad in (motor, planner):
            self.assertEqual(grad.shape, x.shape)
            self.assertGreater(np.linalg.norm(grad[:, 0] - grad[:, 1]), 0)
        for i in (0, 5, 38):
            g = motor[i] + planner[i]
            j = np.argmax(abs(g[0] - g[1]))
            eps = .001
            direction = np.zeros_like(x)
            direction[i, 0].flat[j], direction[i, 1].flat[j] = eps, -eps
            high = motivation.sequence(params, (x+direction)*64)
            low = motivation.sequence(params, (x-direction)*64)
            actual = ((high-low)*error).sum()/(2*eps)
            self.assertAlmostEqual(g[0].flat[j]-g[1].flat[j], actual, delta=.004)

    def test_growth_fade_requires_competence_and_accuracy(self):
        model = growth.Signals()
        model.history = [(2, .6)] * 4
        np.testing.assert_array_equal(model.strengths(), np.ones(16))
        model.history.extend([(1, .1), (2, .2)] * 2)
        weights = model.strengths()
        self.assertEqual(weights[0], 0)
        self.assertTrue(0 < weights[1] < 1)
        self.assertEqual(weights[2], 1)
        model.history.extend([(0, .1)] * 4)
        self.assertEqual(model.strengths()[0], 1)

    def test_growth_withdrawal_needs_no_labels(self):
        rgb = np.random.default_rng(102).integers(0, 256, (100, 2400), dtype=np.uint8)
        model = growth.Signals()
        guided = dict(policy_input=rgb, gates=[400, 1200])
        model.score([guided], True)
        self.assertEqual(guided["external"], .02)
        self.assertEqual(guided["internal"], 0.)
        frozen = model.progress.copy()
        rows = [dict(policy_input=rgb), dict(policy_input=rgb, gates=[0]*16)]
        model.score(rows, False)
        self.assertEqual(rows[0]["bonuses"], rows[1]["bonuses"])
        self.assertEqual(rows[0]["external"], 0.)
        self.assertGreater(rows[0]["internal"], 0.)
        self.assertTrue(0 < rows[0]["learning"] <= .02)
        np.testing.assert_array_equal(frozen, model.progress)
        self.assertEqual(len(model.history), 1)
        growth.official_only(rows)
        self.assertEqual(rows[0]["bonuses"], [])

    def test_growth_features_are_causal(self):
        rgb = np.zeros((100, 2400), dtype=np.uint8)
        _, before = growth.sequence(rgb)
        rgb[50:] = 255
        _, after = growth.sequence(rgb)
        np.testing.assert_array_equal(before[:5], after[:5])
        self.assertTrue(np.any(before[5:] != after[5:]))

    def test_spatial_update_with_legacy_and_rgb_replay(self):
        rng = np.random.default_rng(29)
        params = together.initial() + [np.zeros(65, np.float32)]
        spatial.expand(params, together.zeros(params))
        params.extend(spatial.initialize())
        with tempfile.TemporaryDirectory() as tmp:
            state = together.resume(Path(tmp)/"state.npz", params)
        state[-1].append((np.zeros((81, 800), np.uint8), np.zeros((81, 4), np.float32)))
        progress = motivation.value.Value(400, 316)
        rows = []
        for _ in range(2):
            rgb = rng.integers(0, 256, (91, 2400), dtype=np.uint8)
            features = shared.quantize(spatial.encode(params[-6:], rgb)[0])
            masks = np.floor(features.mean(1) + .5).astype(np.uint8)
            rows.append(dict(start=[0, 0], masks=masks, rgb=rgb.tobytes().hex(),
                             splits=[900, 1500, 1800]))
        jobs = [dict(exploration=rng.normal(0, deep.SIGMA, (91, 4))) for _ in rows]
        planner = world.World(np.empty((0, 97), np.float32))
        _, stats = shared.learn(state, 0, progress, planner, 1, 0, jobs, rows, spatial.SPATIAL)
        self.assertTrue(np.all(np.array(stats["deltas"])[-6:] > 0))
        self.assertTrue(np.all(np.array(stats["visual_gradients"]) > 0))
        np.testing.assert_array_equal(state[-1][-1][0], rgb)


class SharedTests(unittest.TestCase):
    def test_spatial_encoder_gradients_before_rounding(self):
        rng = np.random.default_rng(383)
        rgb = rng.integers(0, 256, (2, 2400), dtype=np.uint8)
        params = [p.astype(float) for p in shared.initialize()]
        y, cache = shared.encode(params, rgb)
        self.assertEqual(y.shape, (2, 800))
        error = rng.normal(size=y.shape)
        grads = shared.backward(params, cache, error)
        for p, g in zip(params, grads, strict=True):
            i = np.argmax(abs(g))
            eps = 1e-6
            p.flat[i] += eps
            high = (shared.encode(params, rgb)[0] * error).sum()
            p.flat[i] -= 2*eps
            low = (shared.encode(params, rgb)[0] * error).sum()
            p.flat[i] += eps
            self.assertAlmostEqual(g.flat[i], (high-low)/(2*eps), delta=1e-5)

    def test_actions_backpropagate_through_both_views_and_delayed_history(self):
        rng = np.random.default_rng(664)
        params = together.initial() + [np.linspace(-.2, .2, 65, dtype=np.float32)]
        features = rng.uniform(.1, .9, (49, 20, 40)).astype(np.float32)
        error = np.zeros((49, 4), np.float32)
        error[36:, 2] = 1
        _, motor, planner = motivation.sequence(params, features*64, error, input_grad=True)
        for g in (motor, planner):
            self.assertGreater(np.linalg.norm(g), 0)
        # Perturb one coordinate in each of the observation history, recency
        # difference and current residual paths. Scores use continuous inputs.
        total = motor + planner
        for i in (0, 5, 31, 38):
            j = abs(total[i]).argmax()
            eps = .0005
            direction = np.zeros_like(features)
            direction[i].flat[j] = eps
            high = motivation.sequence(params, (features+direction)*64)
            low = motivation.sequence(params, (features-direction)*64)
            numerical = ((high-low)*error).sum()/(2*eps)
            self.assertAlmostEqual(total[i].flat[j], numerical, delta=.006)

    def test_forecast_alone_reaches_shared_kernel_with_detached_targets(self):
        params = together.initial() + [np.zeros(65, np.float32)]
        rgb = np.random.default_rng(981).integers(0, 256, (60, 2400), dtype=np.uint8)
        cnn = shared.initialize()
        features, cache = shared.encode(cnn, rgb)
        _, motor, planning = motivation.sequence(params, features*64, np.zeros((60, 4)),
                                                 prediction_weight=1., input_grad=True)
        np.testing.assert_array_equal(motor, 0.)
        np.testing.assert_array_equal(planning[30:], 0.)
        self.assertGreater(np.linalg.norm(shared.backward(cnn, cache, planning)[0]), 0)

    def test_shared_round_updates_every_group_and_retains_rgb(self):
        rng = np.random.default_rng(831)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.npz"
            params = together.initial() + [np.zeros(65, np.float32)] + shared.initialize()
            state = together.resume(path, params)
            state[-1].append((np.zeros((81, 800), np.uint8), np.zeros((81, 4), np.float32)))
            progress = motivation.value.Value(400, 316)
            rows = []
            for _ in range(2):
                rgb = rng.integers(0, 256, (91, 2400), dtype=np.uint8)
                masks = shared.quantize(shared.encode(params[-4:], rgb)[0])
                rows.append(dict(start=[0, 0], masks=masks, rgb=rgb.tobytes().hex(),
                                 splits=[900, 1500, 1800]))
            jobs = [dict(exploration=rng.normal(0, deep.SIGMA, (91, 4))) for _ in rows]
            planner = world.World(np.empty((0, 97), np.float32))
            planner, stats = shared.learn(state, 0, progress, planner, 1, 0, jobs, rows)
            delta = np.array(stats["deltas"])
            for group in (delta[:12], delta[12:-5], delta[-5:-4], delta[-4:]):
                self.assertGreater(group.sum(), 0)
            self.assertTrue(np.all(np.array(stats["visual_gradients"]) > 0))
            motivation.persist(path, (1, *state[1:]), 0, progress, start=0, episodes=planner.episodes)
            with patch.object(shared, "ROOT", Path(tmp)):
                restored = shared.restore()[0]
            np.testing.assert_array_equal(restored[-1][-1][0], rgb)
            np.testing.assert_array_equal(restored[2][0][-4], state[2][0][-4])


class AdaptTests(unittest.TestCase):
    def test_resume_keeps_rgb_and_optimizer_updates(self):
        encoder = vision.Encoder()
        samples = np.array([[91, 81], [34, 81], [91, 50]], np.uint16)
        encoder.update(samples, 8, .001)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.npz"
            _, *rest = together.resume(path, [np.ones(3)])
            motivation.persist(path, (40, *rest), 12, motivation.value.Value(400, 316),
                               start=36, episodes=np.zeros((4, 97), np.float32), **encoder.save())
            state, _, _, start, planner, other = adapt.restore(path, "adapt")
            self.assertEqual(adapt.mix(state[0]-start), 100)
            self.assertEqual(len(planner.episodes), 4)
            self.assertEqual(other.step, 8)
            encoder.update(samples, 8, .001)
            other.update(samples, 8, .001)
            for a, b in zip(encoder.params, other.params, strict=True):
                np.testing.assert_array_equal(a, b)

    def test_synthetic_rollout_updates_both_systems_and_memory(self):
        rng = np.random.default_rng(425)
        with tempfile.TemporaryDirectory() as tmp:
            state = together.resume(Path(tmp)/"state.npz",
                                    together.initial() + [np.zeros(65, np.float32)])
        rows = [dict(start=[0, 0], masks=rng.integers(0, 65, (91, 800), dtype=np.uint8),
                     splits=[1600, 0, 0]) for _ in range(2)]
        jobs = [dict(exploration=rng.normal(0, deep.SIGMA, (91, 4))) for _ in rows]
        old = world.World(np.empty((0, 97), np.float32))
        updated, _, delta = world.learn(state, 0, motivation.value.Value(400, 316),
                                        old, 1, jobs, rows)
        self.assertEqual(len(old.episodes), 0)
        self.assertGreater(len(updated.episodes), 0)
        self.assertGreater(sum(delta[:12]), 0)
        self.assertGreater(sum(delta[12:-1]), 0)
        self.assertGreater(delta[-1], 0)


class VisionTests(unittest.TestCase):
    def test_rgb_table_has_same_channel_order_as_driver(self):
        inputs = vision.rgb([31*1024 + 32 + 2])
        self.assertEqual(inputs.shape, (1, 96))
        np.testing.assert_array_equal(np.flatnonzero(inputs), [31, 33, 66])

    def test_pointwise_encoder_learns_from_sample_positions(self):
        table = vision.fit(np.array([[91, 81], [34, 81], [91, 50]], np.uint16))
        self.assertEqual(table.shape, (32768,))
        self.assertLessEqual(table.max(), 64)
        self.assertGreater(table[91], 60)
        self.assertLess(table[81], 4)


class WorldTests(unittest.TestCase):
    def test_schedule_preserves_pairs_and_a01(self):
        rounds = [world.curriculum(i) for i in range(1, 13)]
        for maps in rounds:
            self.assertEqual(maps[::2], maps[1::2])
            self.assertIn("a01", maps)
        self.assertTrue(all(set(m) == {"a01"} for m in rounds[:3]))
        self.assertTrue(all(set(m) == {"a01", "a02"} for m in rounds[3:6]))
        self.assertEqual([sum(m.count(k) for m in rounds) for k in world.MAPS], [30, 12, 6])

    def test_visual_recall_requires_predicted_improvement(self):
        examples = np.zeros((2, 97), np.float32)
        examples[0, :64] = 1.
        examples[1, 32] = .5
        model = world.World(examples)
        model.dynamics[:] = 0
        model.dynamics[32, 0] = 1.
        views = np.zeros((2, 1, 32), np.float32)
        thoughts = views.copy()
        sent, scale = model.choose(views, thoughts)
        np.testing.assert_array_equal(sent, thoughts)
        model.value[0] = 1.
        sent, scale = model.choose(views, thoughts)
        self.assertAlmostEqual(sent[0, 0, 0], .175)
        self.assertAlmostEqual(scale[0, 0, 0], .65)
        self.assertEqual(sent[0, 0, 1], 0.)

    def test_world_learns_intention_dependent_dynamics_and_reloads(self):
        rows = np.zeros((1100, 97), np.float32)
        rows[::2, 32] = 1.
        rows[::2, 64] = 1.
        rows[::2, 96] = .2
        model = world.World(rows)
        self.assertEqual(len(model.episodes), 1024)
        self.assertEqual(len(model.export()["episodes"][0]), 64)
        forecast = model.predict(rows[:, :32], rows[:, 32:64])
        self.assertLess(np.mean((forecast[:, 0] - rows[:, 64])**2), .001)
        with tempfile.TemporaryDirectory() as tmp, patch.object(world, "ROOT", Path(tmp)):
            path = Path(tmp) / "state.npz"
            _, *rest = together.resume(path, [np.ones(3)])
            motivation.persist(path, (36, *rest), 12, motivation.value.Value(400, 316),
                               start=24, episodes=model.episodes)
            state, origin, _, start, restored = world.restore()
            self.assertEqual((state[0], origin, start), (36, 12, 24))
            np.testing.assert_array_equal(restored.dynamics, model.dynamics)
            np.testing.assert_array_equal(restored.value, model.value)

    def test_future_observations_only_become_available_after_practice(self):
        model = world.World(np.empty((0, 97), np.float32))
        masks = np.zeros((81, 800), np.uint8)
        masks[80] = 64
        row = dict(masks=masks, splits=[0]*3, bonuses=[(600, 1.), (800, .5)])
        samples = model.observe(together.initial()[12:], row)
        self.assertEqual(samples.shape, (2, 97))
        self.assertEqual(len(model.episodes), 0)
        np.testing.assert_array_equal(samples[:, :32], 0.)
        np.testing.assert_array_equal(samples[:, 64:96], 1.)
        self.assertAlmostEqual(samples[0, -1], .5*np.exp(-100/6000))


class MotivationTests(unittest.TestCase):
    def test_policy_gradient_through_gate_and_planner(self):
        params = [p.astype(float) for p in together.initial()] + [np.linspace(-.2, .2, 65)]
        masks = np.random.default_rng(5).integers(0, 65, (55, 800))
        error = np.zeros((55, 4))
        error[30:, 2] = 1
        grads = motivation.sequence(params, masks, error)
        for weight, grad in zip(params[-2:], grads[-2:], strict=True):
            i = abs(grad).argmax()
            self.assertGreater(abs(grad.flat[i]), 0)
            eps = 1e-4
            weight.flat[i] += eps
            high = (motivation.sequence(params, masks) * error).sum()
            weight.flat[i] -= 2*eps
            low = (motivation.sequence(params, masks) * error).sum()
            weight.flat[i] += eps
            self.assertAlmostEqual((high-low)/(2*eps), grad.flat[i], delta=.002)

    def test_repeated_views_and_regained_progress_pay_once(self):
        views = np.array([[0.], [1.], [0.], [1.]])
        events = list(motivation.intrinsic(views, [0., .5, .25, .5]))
        self.assertEqual(events, [(1, .001, .025), (2, 0., 0.), (3, 0., 0.)])
        events = list(motivation.intrinsic(np.eye(50), np.linspace(0, 1, 50)))
        self.assertAlmostEqual(sum(n for _, n, _ in events), .02)
        self.assertAlmostEqual(sum(p for _, _, p in events), .05)

    def test_progress_uses_prior_batch_and_stops_receiving_labels(self):
        model = motivation.value.Value(400, 3)
        row = dict(masks=np.zeros((31, 800), np.uint8), gates=[200], splits=[0]*3)
        rows = [row.copy(), row.copy()]
        motivation.feedback(rows, model, 1)
        for r in rows:
            self.assertEqual(r["bonuses"], [(200, .01)])
        self.assertEqual([motivation.fade(i) for i in range(6, 12)], [1, .75, .5, .25, 0, 0])
        with patch.object(model, "fit_targets") as fit:
            motivation.feedback(rows, model, 10)
            fit.assert_not_called()
        self.assertEqual(rows[0]["bonuses"], [])

    def test_resume_preserves_gate_moments_recognizer_and_fade(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.npz"
            _, params, moments, critic, replay = together.resume(path, together.initial())
            together.persist(path, 12, params, moments, critic, replay)
            with patch.object(together, "ROOT", Path(tmp)):
                target = Path(tmp) / "continued.npz"
                state, origin, model = motivation.restore(target)
                self.assertEqual(origin, 12)
                self.assertEqual(state[1][-1].shape, (65,))
                state[2][0][-1][0] = .5
                model.params[-1][0] = .25
                motivation.persist(target, (22, *state[1:]), origin, model)
            saved, start, other = motivation.restore(target)
            self.assertEqual(motivation.fade(saved[0] - start), 0)
            self.assertEqual(other.params[-1][0], .25)
            self.assertEqual(other.rng.random(), model.rng.random())
            self.assertEqual(saved[2][0][-1][0], .5)

    def test_no_bootstrap_without_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                together.resume(Path(tmp) / "missing.npz")


class TogetherTests(unittest.TestCase):
    def test_plan_delay_and_forecast_error(self):
        masks = np.zeros((41, 800), np.uint8)
        masks[30] = 64
        weights = transformer.initialize(2)
        signals, _ = together.plan(weights, masks)
        live = signals[::2]
        np.testing.assert_array_equal(live[:30], 0)
        np.testing.assert_array_equal(live[30, 32:64], .5)
        np.testing.assert_array_equal(live[31, 32:64], -.5)
        changed = masks.copy()
        changed[5] = 64
        other, _ = together.plan(weights, changed)
        np.testing.assert_array_equal(other[:70], signals[:70])
        self.assertTrue(np.any(other[70, :32] != signals[70, :32]))

    def test_action_gradient_reaches_thought_and_forecast(self):
        params = [p.astype(float) for p in together.initial()]
        masks = np.random.default_rng(7).integers(0, 65, (42, 800))
        error = np.zeros((42, 4))
        error[31:, 3] = 1
        grads = together.sequence(params, masks, error)
        for group in (slice(0, 32), slice(32, 64)):
            grad = grads[-1][:, group]
            self.assertGreater(abs(grad).max(), 0.)
            y, x = np.unravel_index(abs(grad).argmax(), grad.shape)
            weight = params[-1][:, group]
            eps = 1e-4
            weight[y, x] += eps
            high = (together.sequence(params, masks) * error).sum()
            weight[y, x] -= 2*eps
            low = (together.sequence(params, masks) * error).sum()
            weight[y, x] += eps
            self.assertAlmostEqual((high-low)/(2*eps), grad[y, x], delta=.002)

    def test_resume_preserves_training_without_reloading_demonstrations(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.npz"
            seed = [np.ones(3, np.float32)]
            _, actor, moments, critic, replay = together.resume(path, seed)
            actor[0][0] += 1
            self.assertEqual(seed[0][0], 1)
            moments[1][0][0] = .5
            critic.params[3][0] = 1
            replay.append((np.zeros((2, 800)), np.ones((2, 4))))
            together.persist(path, 3, actor, moments, critic, replay)
            step, restored, saved, other, memory = together.resume(path, seed)
            self.assertEqual(step, 3)
            np.testing.assert_array_equal(actor[0], restored[0])
            np.testing.assert_array_equal(saved[1][0], moments[1][0])
            self.assertEqual(other.rng.random(), critic.rng.random())
            self.assertEqual(other.params[3][0], 1)
            np.testing.assert_array_equal(memory[0][1], replay[0][1])


class PpoTests(unittest.TestCase):
    def test_coverage_visits_each_arm_before_repeating(self):
        agent = scheduler.Scheduler([0, 0, 1, 2, 2, 2, 3], [True] * 7, 32)
        draws = []
        for _ in range(7):
            index = agent.select(cover=True)
            draws.append(index)
            agent.update(10 if agent.labels[index] == 2 else -1)
        self.assertEqual(set(agent.labels[draws[:4]]), set(range(4)))
        self.assertEqual(sorted(draws), list(range(7)))

    def test_clip_blocks_only_improvements_beyond_the_ratio_bound(self):
        old = np.zeros((4, 4))
        noise = np.zeros_like(old)
        noise[:, 0] = .7
        mean = np.zeros_like(old)
        mean[:, 0] = [.1, -.1, -.1, .1]
        adv = np.array([1., -1., 1., -1.])
        grad = ppo.clipped_gradient(mean, old, noise, adv)
        np.testing.assert_array_equal(grad[:2], 0.)
        self.assertLess(grad[2, 0], 0)
        self.assertGreater(grad[3, 0], 0)

        def loss(mu):
            ratio = np.exp((noise**2 - (old + noise - mu)**2).sum(axis=1) / (2 * ppo.VAR))
            return -np.minimum(adv * ratio, adv * ratio.clip(.8, 1.2)).sum()

        delta = np.ones_like(old) * 1e-6
        self.assertAlmostEqual(grad.sum(), (loss(mean + delta) - loss(mean - delta)) / 2e-6)

    def test_critic_targets_match_the_actor_motor_delay(self):
        masks = np.zeros((18, 800), np.uint8)
        masks[5:] = 64
        splits = [120, 200, 300]
        ep = ppo.episode(masks, splits)
        np.testing.assert_allclose(ep.returns(ppo.HORIZON), deep.returns(splits, 18), rtol=1e-6)
        np.testing.assert_array_equal(ep.observations[5, 200:], 1.)
        np.testing.assert_array_equal(ep.observations[10, 200:], 0.)

    def test_replay_retains_only_previous_successes(self):
        rng = np.random.default_rng(9)
        params = capacity.initialize(train.initialize(rng), False, True)
        params.extend([np.ones((3, 8), np.float32) / 3 for _ in range(2)])
        moments = [[np.zeros_like(p) for p in params] for _ in range(2)]
        memory = []
        critic = ppo.value.Value(400, 1)
        masks = rng.integers(0, 65, (12, 800), dtype=np.uint8)
        initial = deep.sequence(params, masks)
        for step in (1, 2):
            jobs = [dict(exploration=rng.normal(0, .35, (12, 4))) for _ in range(2)]
            rows = [dict(start=[0., 0.], masks=masks, splits=[140, 180, ms])
                    for ms in (240 if step == 1 else 0, 0)]
            stats = ppo.update(params, critic, moments, memory, jobs, rows, step)
            self.assertEqual(stats["replayed"], step == 2)
            self.assertEqual(len(memory), 1)
            np.testing.assert_array_equal(memory[0][1], initial)


class DeepTests(unittest.TestCase):
    def test_reward_requires_time_for_the_motor_delay(self):
        returns = deep.returns([160, 0, 0], 10)
        self.assertTrue(np.all(returns[:3] > 0))
        np.testing.assert_array_equal(returns[3:], 0)

    def test_recovery_requires_matching_clean_finish_and_changed_keys(self):
        finish = dict(splits=[1, 2, 3], changes=2)
        miss = dict(splits=[1, 0, 0], changes=1)
        rows = [finish, miss, finish, dict(finish, changes=0), finish] + [miss] * 5
        self.assertEqual(deep.eligible(rows), {1, 2, 4})

    def test_handoffs_use_baseline_eligibility_and_same_release_time(self):
        finish = dict(start=[0., 1.], splits=[1, 2, 3], changes=0)
        forced = dict(finish, changes=2, splits=[1, 0, 0])
        jobs = school.mixed_jobs(school.scenarios(6, 1, True))
        with tempfile.TemporaryDirectory() as tmp, patch.object(deep, "REPORT", Path(tmp)), \
                patch.object(deep, "run", return_value=[finish, forced]) as run:
            school.save(Path(tmp) / "base.json",
                        dict(jobs=jobs, results=[finish, forced, finish, finish, finish]))
            deep.handoff(None)
            self.assertEqual(run.call_count, 2)
            for call in run.call_args_list:
                clean, pulse = call.args[2]
                self.assertEqual(pulse, dict(jobs[1], shared_approach=True))
                self.assertEqual(clean, dict(pulse, direction=0))

    def test_reinforce_credits_the_more_rewarding_sample(self):
        jobs = [dict(exploration=np.full((10, 4), sign)) for sign in (1, -1)]
        rows = [dict(start=[0, 0], masks=[0] * 8000, splits=[ms, 0, 0]) for ms in (180, 0)]
        with patch.object(deep, "sequence", side_effect=lambda p, m, error: [error]):
            gradient, = deep.reinforce([np.zeros((10, 4))], jobs, rows)
        self.assertTrue((gradient[:4] < 0).all())
        np.testing.assert_array_equal(gradient[4:], 0)

    def test_identity_initialisation_and_gradient_through_both_views_and_memory(self):
        rng = np.random.default_rng(846)
        params = capacity.initialize(train.initialize(rng), False, True)
        kernel = np.zeros((3, 8))
        kernel[1] = 1
        params = [x.astype(float) for x in params] + [kernel, kernel.copy()]
        masks = rng.integers(0, 65, (8, 800))
        now = masks.reshape(-1, 20, 40) / 64.
        prev = now[np.maximum(0, np.arange(8) - 5)]
        images = np.stack([now, now - prev], axis=1)
        raw = train.forward(params, train.patches(images))[2]
        flip = train.forward(params, train.patches(images[..., ::-1]))[2]
        np.testing.assert_allclose(deep.sequence(params, masks),
                                   (raw + flip[:, [0, 1, 3, 2]]) / 2, atol=1e-6)
        params[9][:] = rng.normal(0, .05, params[9].shape)
        error = rng.normal(size=(8, 4))
        grads = deep.sequence(params, masks, error)
        for param, grad in zip(params, grads, strict=True):
            index = np.unravel_index(abs(grad).argmax(), grad.shape)
            self.assertGreater(abs(grad[index]), 0)
            def loss():
                return (deep.sequence(params, masks) * error).sum()
            eps = 1e-6
            param[index] += eps
            high = loss()
            param[index] -= 2 * eps
            low = loss()
            param[index] += eps
            self.assertAlmostEqual((high-low)/(2*eps), grad[index], places=5)


class ExperienceTests(unittest.TestCase):
    def test_actions_follow_delay_and_end_before_observation(self):
        row = dict(views=[[0]] * 5, commands=[5] * 4 + [9] * 21)
        _, actions = experience_a01.signals(row)
        np.testing.assert_allclose(actions[:2], 0)
        np.testing.assert_allclose(actions[2], [1, 0, .8, .2])
        np.testing.assert_allclose(actions[3], [1, 0, 0, 1])
        self.assertEqual(experience_a01.window_start(dict(onset=1800, duration=120)), 21)

    def test_prediction_error_uses_previous_forecast_and_no_future(self):
        frames = np.arange(18, dtype=np.float32)[:, None] / 20
        actions = np.ones_like(frames)
        weights = experience.fit([(frames, actions, frames[:, 0])], width=4, steps=3)
        original = experience.features(weights, frames, actions, 5)
        frames[13:] = 0
        actions[13:] = 0
        changed = experience.features(weights, frames, actions, 5)
        for key in original:
            np.testing.assert_array_equal(original[key], changed[key])
        weights[-1].fill(0)
        record = experience.features(weights, frames, actions, 5)
        np.testing.assert_allclose(record["errors"], .05, atol=1e-6)
        np.testing.assert_allclose(record["value"], 0)

    def test_equal_block_weight_and_flat_features(self):
        records = [dict(a=[i], b=[i * 100] * 16, c=[0]) for i in range(4)]
        x = experience.combine(records, ["a", "b", "c"])
        np.testing.assert_allclose(np.linalg.norm(x[:, 0]), 1.)
        np.testing.assert_allclose(np.linalg.norm(x[:, 1:-1]), 1.)
        np.testing.assert_array_equal(x[:, -1], 0.)

    def test_replay_must_match_original(self):
        row = dict(start=[0, 0], changes=1, splits=[0, 0, 0], window=[[1]] * 8)
        data = dict(jobs=[dict(onset=1000, duration=100)], results=[[row]])
        with self.assertRaisesRegex(ValueError, "differs"):
            experience_a01.encode(data, None, [dict(row, views=[[0]] * 25)])


class SchedulerTests(unittest.TestCase):
    def test_clusters_use_motion_even_with_identical_average_observations(self):
        windows = np.array([[[1, 2], [2, 1]], [[2, 1], [1, 2]]] * 4)
        labels = scheduler.clusters(windows, 2)
        self.assertNotEqual(labels[0], labels[1])
        np.testing.assert_array_equal(labels, np.tile(labels[:2], 4))
        with self.assertRaises(ValueError):
            scheduler.clusters(np.ones_like(windows), 2)

    def test_selection_without_replacement_and_discounted_gain(self):
        for uniform in (False, True):
            agent = scheduler.Scheduler([0, 1, 1], [0, 1, 1], seed=13, discount=.5)
            selected = []
            for gain in (1., 0., 0.):
                selected.append(agent.select(uniform))
                if not uniform:
                    agent.update(gain)
            self.assertEqual(sorted(selected), [0, 1, 2])
            if not uniform:
                self.assertEqual(agent.target[agent.labels[selected[0]]], .25)
            with self.assertRaises(ValueError):
                agent.select(uniform)

    def test_simulation_reads_only_sampled_challenger_scores_and_uses_probe_veto(self):
        labels = np.arange(48) % 4
        success = np.ones((2, 48))
        scores = np.zeros_like(success)
        scores[1] = 1.
        for uniform in (True, False):
            result = bandit_a01.schedule(labels, success, scores, 42, uniform)
            self.assertEqual(result["proposal"], 1)
            self.assertEqual(result["accepted"], 0)
            visited = {i for i, _, _ in result["history"]}
            self.assertEqual(len(visited), 12)
            self.assertTrue(visited <= set(range(32)))
            altered = scores.copy()
            altered[1, list(set(range(48)) - visited)] = -10
            self.assertEqual(result, bandit_a01.schedule(labels, success, altered, 42, uniform))
            better = success.copy()
            better[0, 32:] = 0.
            self.assertEqual(bandit_a01.schedule(labels, better, scores, 42, uniform)["accepted"], 1)


class SchoolTests(unittest.TestCase):
    def test_same_start_and_pulse_with_separate_test_seeds(self):
        for test in (False, True):
            jobs = school.scenarios(17, 3, test)
            self.assertEqual(jobs, school.scenarios(17, 3, test))
            for offset in range(0, 9, 3):
                triple = jobs[offset:offset + 3]
                self.assertEqual([row["direction"] for row in triple], [0, 4, 8])
                self.assertEqual(len({(r["seed"], r["onset"], r["duration"])
                                      for r in triple}), 1)
                self.assertEqual(triple[0]["seed"] >> 63, int(test))

    def test_only_effective_disturbances_on_clean_finishes_count_as_recovery(self):
        finish = dict(changes=4, splits=[16000, 21000, 26000])
        missed = dict(changes=2, splits=[16000, 21000, 0])
        unchanged = dict(finish, changes=0)
        report = school.metrics([finish, unchanged, missed, missed, finish, finish])
        self.assertEqual(report["finishes"], [1, 2, 1])
        self.assertEqual(report["left"]["eligible"], 0)
        self.assertEqual(report["right"]["eligible"], 1)
        self.assertEqual(report["right"]["recovered"], 0)
        self.assertFalse(report["pass"])
        self.assertFalse(school.metrics([finish, unchanged, finish] * 20)["pass"])
        self.assertTrue(school.metrics([finish] * 60)["pass"])

    def test_late_probe_changes_only_timing_and_never_updates_state(self):
        state = dict(round=8, weights=school.INITIAL)
        original = school.scenarios(3, 2, True)
        with tempfile.TemporaryDirectory() as tmp, patch.object(school, "REPORT", Path(tmp)), \
                patch.object(school, "run") as run, patch("builtins.print"):
            run.return_value = [[dict(changes=0, splits=[0, 0, 0])] * len(original)]
            school.evaluate(None, state, 3, 2, late=True)
            self.assertEqual(run.call_args.args[1], [school.INITIAL])
            self.assertEqual(run.call_args.args[2],
                             [dict(j, onset=j["onset"] + 10000) for j in original])
            self.assertEqual(state, dict(round=8, weights=school.INITIAL))
            self.assertTrue((Path(tmp) / "late-round-8-3-2.json").is_file())

    def test_rejects_tradeoffs_and_ties_on_fresh_starts(self):
        def rows(*counts):
            return [dict(splits=[0, 0, 25000 if i < count else 0])
                    for i in range(6) for count in counts]

        base = rows(5, 4, 2, 4, 3)
        self.assertFalse(school.improves(base, base))
        self.assertFalse(school.improves(base, rows(4, 6, 6, 6, 6)))
        self.assertFalse(school.improves(base, rows(6, 3, 6, 6, 6)))
        self.assertTrue(school.improves(base, rows(5, 4, 3, 4, 3)))

    def test_separate_validation_can_veto_practice_winner(self):
        finish = dict(splits=[16000, 21000, 26000])
        missed = dict(splits=[0, 0, 0])
        state = dict(round=8, weights=school.INITIAL)
        with tempfile.TemporaryDirectory() as tmp, patch.object(school, "ROOT", Path(tmp)), \
                patch.object(school, "run") as run, patch("builtins.print"):
            run.side_effect = [[[missed] * 20, [finish] * 20] + [[missed] * 20] * 3,
                               [[finish] * 30, [missed] * 30]]
            school.learn(None, state)
            self.assertEqual(state, dict(round=9, weights=school.INITIAL))
            record = json.loads((Path(tmp) / "round-9.json").read_text())
            self.assertEqual(record["winner"], 0)
            self.assertEqual(record["validation"]["challenger"], 1)
            training = {j["seed"] for j in record["jobs"]}
            validation = {j["seed"] for j in record["validation"]["jobs"]}
            self.assertEqual(len(training | validation), 10)
            self.assertEqual(record["jobs"][3]["onset"], record["jobs"][1]["onset"] + 10000)

    def test_mixed_test_reuses_clean_runs_and_keeps_checkpoint(self):
        state = dict(round=10, reference="test", weights=[0.] * 5)
        base = dict(round=8, reference="test", weights=school.INITIAL)
        finish = dict(changes=3, splits=[16000, 21000, 26000])
        with tempfile.TemporaryDirectory() as tmp, patch.object(school, "ROOT", Path(tmp)), \
                patch.object(school, "REPORT", Path(tmp)), patch.object(school, "run") as run, \
                patch("builtins.print"):
            school.save(Path(tmp) / "checkpoint-8.json", base)
            run.return_value = [[finish] * 10] * 2
            school.compare(None, state, 4, 2)
            self.assertEqual(run.call_args.args[1], [school.INITIAL, state["weights"]])
            jobs = run.call_args.args[2]
            self.assertEqual([j["direction"] for j in jobs], [0, 4, 8, 4, 8] * 2)
            self.assertTrue(all(j["seed"] >> 63 for j in jobs))
            self.assertFalse((Path(tmp) / "state.json").exists())
            self.assertTrue((Path(tmp) / "mixed-round-10-4-2.json").exists())

    def test_practice_resumes_from_the_winner_and_keeps_it_on_ties(self):
        finish = dict(splits=[16000, 21000, 26000])
        missed = dict(splits=[16000, 21000, 0])
        state = dict(round=0, weights=school.INITIAL)
        expected = list(school.candidates(school.INITIAL, 1))[1]
        with tempfile.TemporaryDirectory() as tmp, patch.object(school, "ROOT", Path(tmp)), \
                patch.object(school, "run") as run, patch("builtins.print"):
            run.return_value = [[missed] * 9, [finish] * 9] + [[missed] * 9] * 3
            school.learn(None, state)
            saved = json.loads((Path(tmp) / "state.json").read_text())
            self.assertEqual(saved["weights"], expected)
            run.return_value = [[missed] * 9] * 5
            school.learn(None, saved)
            self.assertEqual(run.call_args.args[1][0], expected)
            self.assertEqual(saved, dict(round=2, weights=expected))


if __name__ == "__main__":
    unittest.main()
