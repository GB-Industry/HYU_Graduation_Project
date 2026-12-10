"""Artifact contracts only: no backend discovery, physics, or training."""

from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import NamedTuple
import unittest
from unittest.mock import patch

import numpy as np

from scripts import c_independent_demonstrations as demo


MODEL = "a" * 64


def example(bank="train", family="connected"):
    shape = (2, 4)
    present = np.array([[True] * 4, [True, True, False, False]])
    # Lane 0 succeeds with one unrepresentable tick. Lane 1 fails, despite
    # being exactly representable before and at failure. Neither leaks into BC.
    exact = present.copy()
    exact[0, 1] = False
    previous = np.column_stack((present[:, 0], exact[:, :-1])) & present
    valid = (present & exact & previous) & np.array([[True], [False]])
    a = dict(obs=np.zeros((*shape, 7), np.float32), action=np.zeros((*shape, 56), np.float32),
             valid=valid, present=present, representable=exact, previous_representable=previous)
    for k in demo.SNAPSHOT:
        bool_field = k in ("bad", "separated", "destination_loaded")
        ints = k.endswith("_ticks")
        tail = {"qpos": (34,), "qvel": (33,)}.get(k, ())
        a[f"snapshot__{k}"] = np.zeros((*shape, *tail), bool if bool_field else np.int32 if ints else np.float32)
    a["snapshot__time"][:] = 4. + demo.DT * np.arange(4)
    a["action"][0, 0] = .25
    a["snapshot__previous_action"] = np.zeros_like(a["action"])
    a["snapshot__previous_action"][0, 1] = .25
    for k in demo.COMMAND:
        tail = () if k in ("press_estimate_n", "support_updated") else (2,) if k == "grip" else (27,)
        a[f"teacher__{k}"] = np.zeros((*shape, *tail), bool if k == "support_updated" else np.float32)
    a["teacher__support_updated"][:, 0] = True
    for k in demo.OUTCOME:
        a[f"trace__{k}"] = np.zeros(shape, np.int32 if k in ("failure", "phase", "phase_after") else bool)
    a["trace__success"][0, 3] = a["trace__done"][0, 3] = a["trace__terminated"][0, 3] = True
    a["trace__failure"][1, 1] = 7
    a["trace__done"][1, 1] = a["trace__terminated"][1, 1] = True
    for stage in demo.STAGES:
        a[f"stage__{stage}"] = np.zeros(shape, bool)
    a["stage__source"][0, 0] = True
    a["stage__separated"][0, 3] = True
    cases = []
    for lane, press in enumerate(demo.PRESS_N[bank]):
        condition = dict(layout=demo.LAYOUT, moving_limb="RIGHT_FOOT", source_hold="rf", destination_hold="higher",
                         retained_holds=["lh", "rh", "lf"], prep_press_n=press)
        stages = dict.fromkeys(demo.STAGES)
        if lane == 0:
            stages.update(source=0, separated=3)
        cases.append(dict(lane=lane, case_id=500 + lane, condition=condition, physical_key=demo.case_key(MODEL, condition),
                          stage_ticks=stages, ticks=4 if lane == 0 else 2, qualified=lane == 0,
                          outcome="success" if lane == 0 else "failure", failure_code=0 if lane == 0 else 7,
                          success_time_s=4 * demo.DT if lane == 0 else None))
    return dict(bank=bank, family=family, model_sha256=MODEL, cases=cases), a


class DemonstrationArtifactTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_round_trip_and_training_masks(self):
        m, a = example()
        path = self.root / "train"
        pin = demo.write_bundle(path, m, a)
        for requested_path in (path, path / "manifest.json"):
            with self.subTest(path=requested_path):
                manifest, arrays = demo.load_bundle(requested_path, expected_sha256=pin)
                self.assertEqual(manifest["split"], demo.SPLIT)
                self.assertEqual(manifest["cases"][0]["stage_ticks"]["separated"], 3)
                self.assertEqual(manifest["cases"][1]["outcome"], "failure")
                np.testing.assert_array_equal(arrays["valid"], [[True, False, False, True], [False] * 4])
                self.assertEqual(int(arrays["trace__failure"][1, 1]), 7)
                self.assertEqual(set(a), set(arrays))
                for key in a:
                    np.testing.assert_array_equal(arrays[key], a[key])
        with self.assertRaises(FileExistsError):
            demo.write_bundle(path, m, a)

    def test_both_hashes_are_pinned(self):
        m, a = example()
        path = self.root / "train"
        pin = demo.write_bundle(path, m, a)
        with self.assertRaisesRegex(ValueError, "Manifest SHA-256"):
            demo.load_bundle(path, expected_sha256="0" * 64)
        data = path / demo.DATA
        data.write_bytes(data.read_bytes() + b"unexpected")
        with self.assertRaisesRegex(ValueError, "Data SHA-256"):
            demo.load_bundle(path, expected_sha256=pin)

    def test_case_partition_is_physical_and_held_model_is_not_claimed(self):
        train, a = example()
        dev, b = example("development", "improved_release")
        for m, arrays in ((train, a), (dev, b)):
            path = self.root / m["bank"]
            pin = demo.write_bundle(path, m, arrays)
            demo.load_bundle(path, expected_sha256=pin)
        demo.check_case_split(train, dev)
        # Changing a case ID and family does not hide a duplicate condition.
        dev["cases"][0].update(case_id=999, condition=train["cases"][0]["condition"])
        with self.assertRaisesRegex(ValueError, "Physical case"):
            demo.check_case_split(train, dev)
        with self.assertRaisesRegex(ValueError, "does not belong"):
            demo.write_bundle(self.root / "overlap", dev, b)

    def test_final_access_is_explicit_on_write_read_and_collect(self):
        m, a = example("final")
        path = self.root / "final"
        with self.assertRaisesRegex(ValueError, "Final bank"):
            demo.collect(path, bank="final")
        with self.assertRaisesRegex(ValueError, "Final bank"):
            demo.write_bundle(path, m, a)
        pin = demo.write_bundle(path, m, a, allow_final=True)
        with self.assertRaisesRegex(ValueError, "Final bank"):
            demo.load_bundle(path, expected_sha256=pin)
        self.assertEqual(demo.load_bundle(path, expected_sha256=pin, allow_final=True)[0]["bank"], "final")

    def test_gpu_path_opt_in_precedes_backend_imports(self):
        with self.assertRaisesRegex(ValueError, "allow-gpu"):
            demo.collect(self.root / "train")
        m, a = example()
        with self.assertRaisesRegex(ValueError, "allow-gpu"):
            demo.replay(m, a)

    def test_rejects_invalid_masks_shapes_and_nan_on_usable_rows(self):
        for key, value, message in (
            ("valid", [[True] * 4] * 2, "BC validity"),
            ("stage__source", [[True, False, False, False], [True, False, False, False]], "stage: source"),
            ("action", np.zeros((2, 4, 55), np.float32), "action ABI"),
            ("valid", np.zeros((2, 4), np.int32), "boolean mask"),
            ("obs", np.full((2, 4, 7), np.nan), "Nonfinite usable"),
            ("snapshot__time", np.zeros((2, 4), np.float32), "2 ms contiguous"),
            ("teacher__support_updated", np.ones((2, 4), bool), "10 ms"),
        ):
            with self.subTest(key=key, message=message):
                m, a = example()
                a[key] = np.asarray(value)
                with self.assertRaisesRegex(ValueError, message):
                    demo.write_bundle(self.root / "broken", m, a)

    def test_rejects_post_tick_data_misaligned_with_next_snapshot(self):
        m, a = example()
        after = a["snapshot__qpos"].copy()
        after[0, 0, 0] = .125
        a["trace__qpos_after"] = after
        with self.assertRaisesRegex(ValueError, "Post-tick qpos"):
            demo.write_bundle(self.root / "misaligned", m, a)

    def test_pinned_object_array_and_unsafe_data_link_are_rejected(self):
        m, a = example()
        path = self.root / "train"
        pin = demo.write_bundle(path, m, a)
        m, _ = demo.load_bundle(path, expected_sha256=pin)
        manifest_path = path / "manifest.json"
        data_path = path / demo.DATA
        m["data"]["path"] = "../data.npz"
        raw = demo._json_bytes(m)
        manifest_path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "Invalid data link"):
            demo.load_bundle(path, expected_sha256=sha256(raw).hexdigest())

        a["trace__pickle"] = np.empty((2, 4), object)
        buffer = BytesIO()
        np.savez_compressed(buffer, **a)
        data = buffer.getvalue()
        data_path.write_bytes(data)
        m["data"] = dict(path=demo.DATA, sha256=sha256(data).hexdigest())
        m["arrays"] = demo._schema(a)
        raw = demo._json_bytes(m)
        manifest_path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "Invalid NPY header"):
            demo.load_bundle(path, expected_sha256=sha256(raw).hexdigest())


class TeacherTapCPU(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("JAX_PLATFORMS") == "cpu", "Set JAX_PLATFORMS=cpu for the optional JAX tap test")
    def test_tap_preserves_transition_and_uses_pre_action_state(self):
        try:
            import jax
            import jax.numpy as jp
            from boulder_v1 import c_connected_env as connected
            from boulder_v1.unified_gpu import State
        except ImportError as exc:
            self.skipTest(str(exc))

        class Data(NamedTuple):
            time: object
            qpos: object
            qvel: object
            ctrl: object
            subtree_com: object

        class Epoch(NamedTuple):
            landing: object
            foot_support: object

        with jax.default_device(jax.devices("cpu")[0]):
            z, b, i = jp.zeros(1), jp.zeros(1, bool), jp.zeros(1, jp.int32)
            xyz, joint = jp.zeros((1, 3)), jp.zeros((1, 27))
            data = Data(z, jp.zeros((1, 34)), jp.zeros((1, 33)), joint, xyz[:, None])
            dyn = State(data, joint, joint, joint, joint, joint, joint, b)
            task = connected.ReleaseTask(None, i, z + 80, z + 80, z + 10, z, xyz, xyz, z, z, i, i, b, z)
            ep = connected.ReleaseEpisode(dyn, joint, joint, joint, joint, i, i, jp.zeros((1, 36)),
                                          z, z, b, b, i, b, b, task)
            epoch = Epoch(jp.zeros((1, 12)), jp.zeros((1, 2, 2), bool))
            result = SimpleNamespace(current=epoch, applied=epoch, endpoint=epoch)
            cfg = SimpleNamespace(n=1, family="connected", max_ticks=10, substeps=10, dt=demo.DT,
                                  root_body=0, lf_ankle=0, qadr=jp.arange(7, 34), vadr=jp.arange(6, 33),
                                  stable_count=501, targets=np.zeros(4, int), destination=1, bw=100.,
                                  span=1., unload_relief=0., normal=jp.zeros(3), ff=joint + 1., gear=1.,
                                  high=xyz, above=xyz, seat=xyz, landing_aim=xyz, dest=xyz, cold_com=xyz,
                                  rot=jp.eye(3), core_acceptance=False, reverse_roles=False)
            cfg.owner = SimpleNamespace(_step_impl=lambda old, ctrl, *_: (
                old._replace(data=old.data._replace(time=old.data.time + demo.DT, ctrl=ctrl)), result))
            cfg._pose_controller = lambda d, ref, rate, pos, press, trim, ff: (ref + 1., rate + 2., b, ff)
            cfg._support = lambda d, *_: (joint, joint + 100. * d.time[:, None])
            cfg._balanced_press = lambda d, t, press: joint + press[:, None]
            contact = jp.broadcast_to(jp.array([80., 0.]), (3, 1, 2))
            cfg._frames = lambda *_: (i, contact, jp.zeros_like(contact), contact > 0,
                                      jp.zeros((3, 1)), jp.zeros((3, 1)), jp.zeros((3, 1, 3)), jp.zeros((3, 1)))
            cfg._sole = lambda d: (xyz, jp.eye(3)[None])
            cfg._calm = lambda d: ~b
            cfg._lf_wall_gap = lambda d: z
            cfg._observations = lambda *args: joint

            seen = []
            def capture(count, pre, post, result, command, measures):
                jax.debug.callback(lambda *row: seen.append(tuple(np.asarray(x).item() for x in row)),
                                   pre.dynamics.data.time[0], post.dynamics.data.time[0], command["reference"][0, 0],
                                   command["rate"][0, 0], command["feedforward_nm"][0, 0], command["control"][0, 0],
                                   command["press_estimate_n"][0], command["support_updated"][0], ordered=True)
                return count + 1

            action = jp.zeros((1, 40))
            # This exercises the actual loop with a stub owner, on CPU only.
            with patch.object(connected, "_mask_integration_fields", lambda new, old, freeze: new):
                step = connected.CConnectedEnv._step
                normal = jax.jit(lambda s: step(cfg, s, action))(ep)
                tapped, count = jax.jit(lambda s: step(cfg, s, action, capture=capture, capture_state=0))(ep)
                jax.effects_barrier()
            self.assertEqual(int(count), 10)
            for original, captured in zip(jax.tree.leaves(normal), jax.tree.leaves(tapped), strict=True):
                np.testing.assert_array_equal(original, captured)
            pre, post, ref, rate, ff, ctrl, press, support = map(np.asarray, zip(*seen, strict=True))
            np.testing.assert_allclose(pre, demo.DT * np.arange(10), atol=1e-8)
            np.testing.assert_allclose(post, pre + demo.DT, atol=1e-8)
            np.testing.assert_array_equal(ref, 1 + np.arange(10))
            np.testing.assert_array_equal(rate, 2 * ref)
            np.testing.assert_allclose(ff, 1. + press + (np.arange(10) >= 5), atol=1e-6)
            np.testing.assert_array_equal(ff, ctrl)
            np.testing.assert_array_equal(support, np.arange(10) % 5 == 0)


if __name__ == "__main__":
    unittest.main()
