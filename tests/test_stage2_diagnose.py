"""Fake/pure only: no integration, application, campaign, or real backend imports.

PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python tests/test_stage2_diagnose.py
"""
import ast
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("stage2_diagnose_under_test", ROOT/"scripts/stage2_diagnose.py")
ORIGINAL_IMPORT = __import__


def forbidden_import(name, *args, **kwargs):
    if name.split(".")[0] in ("boulder_v1", "mujoco", "jax", "warp", "torch", "optax", "scipy", "scripts"):
        raise AssertionError("Real application/integration import forbidden: "+name)
    return ORIGINAL_IMPORT(name, *args, **kwargs)


with patch("builtins.__import__", side_effect=forbidden_import):
    diagnose = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(diagnose)


class Budget:
    def __init__(self, stop_at=None):
        self.actual = dict(episodes=0, native_intervals=0, policy_decisions=0, optimizer_updates=0, teacher=0, evaluation=0)
        self.checks = 0
        self.stop_at = stop_at

    def check(self):
        self.checks += 1
        if self.stop_at is not None and self.checks >= self.stop_at:
            raise RuntimeError("fake cooperative stop")

    def charge(self, *args, **kwargs):
        raise AssertionError("Posthoc diagnosis must not charge anything")

    def native_guard(self):
        raise AssertionError("Posthoc diagnosis must not enter Native integration")


class Model:
    nq, nv, nu = 32, 31, 25

    def __init__(self):
        self.actuator_trnid = np.c_[np.arange(25), np.zeros(25, int)]
        self.jnt_qposadr = np.arange(7, 32)
        self.jnt_bodyid = np.ones(25, int)
        self.body_rootid = np.array([0, 1, 2])
        self.geom_bodyid = np.array([0, 1, 1, 1, 1, 1, 1, 2, 1])
        self.geom_rgba = np.ones((9, 4))
        self.geom_rgba[6, 3] = 0.
        self.geom_type = np.array([6, 6, 6, 4, 3, 5, 2, 6, 4])
        self.geom_size = np.array([[1., 1., 1.], [.04, .095, .018], [.04, .095, .018],
            [.034, .038, .018], [.038, .2, 0.], [.03, .1, 0.], [.5, 0., 0.], [1., 1., 1.], [.01, .01, .01]])
        self.geom_contype = np.ones(9, int)
        self.geom_conaffinity = np.ones(9, int)
        self.geom_contype[3] = self.geom_conaffinity[3] = 0
        self.names = ["wall", "left_foot_geom", "right_foot_geom", "left_shoe_toe", "left_shin_geom",
            "cylinder_visual", "invisible_collider", "foreign_actor", ""]

    def geom(self, key):
        index = self.names.index(key) if isinstance(key, str) else int(key)
        return SimpleNamespace(id=index, name=self.names[index])

    def site(self, key):
        return SimpleNamespace(id=["left_foot_site", "right_foot_site"].index(key))

    def joint(self, index):
        return SimpleNamespace(name=f"joint_{index:02d}")

    def body(self, index):
        return SimpleNamespace(name=["world", "climber_root", "foreign_root"][index])


class Data:
    def __init__(self, model):
        self.qpos = np.zeros(32)
        self.geom_xpos = np.zeros((9, 3))
        self.geom_xmat = np.tile(np.eye(3).reshape(9), (9, 1))
        self.site_xpos = np.zeros((2, 3))
        self.site_xmat = np.tile(np.eye(3).reshape(9), (2, 1))


class FakeBackend:
    def __init__(self, bank):
        self.bank = bank
        self.model = Model()
        self.factory_calls = self.kinematics_calls = 0
        # No step/forward/inverse/control/optimization API exists on this fake.
        self.mujoco = SimpleNamespace(MjData=Data, mj_kinematics=self.kinematics)
        self.layout = SimpleNamespace(make_fixture=self.make_fixture)
        self.imports = []

    def importer(self, name, *args, **kwargs):
        self.imports.append(name)
        if name == "mujoco":
            return self.mujoco
        if name == "boulder_v1.weight_shift_layout":
            return self.layout
        return forbidden_import(name, *args, **kwargs)

    def make_fixture(self, bank, profile):
        assert bank is self.bank and profile is None
        self.factory_calls += 1
        return self.model, Data(self.model), None, None, None, deepcopy(bank["fixture_metadata"])

    def kinematics(self, model, data):
        assert model is self.model
        self.kinematics_calls += 1
        data.geom_xpos[:] = np.c_[np.zeros(9), [0., -.102, -.13, -.06+data.qpos[7], -.08, -.09, 1., 1., -.05], np.ones(9)]
        data.geom_xpos[:, 0] = data.qpos[7]
        c, s = np.cos(data.qpos[8]), np.sin(data.qpos[8])
        data.geom_xmat[2] = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]]).reshape(9)
        data.site_xpos[:] = data.geom_xpos[1:3]+[0., .055, -.007]
        data.site_xmat[:] = data.geom_xmat[1:3]


class PureTests(unittest.TestCase):
    def test_import_and_all_backend_import_sites_are_inside_run(self):
        with patch("builtins.__import__", side_effect=forbidden_import):
            module = importlib.util.module_from_spec(SPEC)
            SPEC.loader.exec_module(module)
        tree = ast.parse(Path(SPEC.origin).read_text())
        run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run")
        backend_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "boulder_v1.weight_shift_layout"
            or isinstance(n, ast.Import) and any(a.name == "mujoco" for a in n.names)]
        self.assertEqual(len(backend_nodes), 2)
        self.assertTrue(all(n in list(ast.walk(run)) for n in backend_nodes))
        calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        self.assertIn("mj_kinematics", calls)
        self.assertFalse(calls & {"mj_forward", "mj_inverse", "mj_step", "mj_fwdPosition", "mj_collision", "minimize", "step", "native_guard", "charge"})

    def test_exact_wall_radius_all_four_shapes_rotated_and_vectorized(self):
        # Row 1, not column 1, expresses world Y in geom-local coordinates.
        normal = np.array([2., -3., 6.])/7.
        x = np.cross(normal, [0., 0., 1.])
        x /= np.linalg.norm(x)
        rotation = np.stack((x, normal, np.cross(x, normal)))
        np.testing.assert_allclose(rotation@rotation.T, np.eye(3), atol=1e-15)
        size = np.array([.11, .23, .37])
        expected = {6: sum(abs(normal)*size), 4: np.sqrt(sum((normal*size)**2)),
            3: .11+.23*abs(normal[2]), 5: .11*np.sqrt(sum(normal[:2]**2))+.23*abs(normal[2])}
        for shape, radius in expected.items():
            with self.subTest(shape=shape):
                self.assertAlmostEqual(float(diagnose.wall_radius(shape, size, rotation)), radius)
                self.assertAlmostEqual(float(diagnose.wall_gap([4., -.5, -2.], rotation, size, shape)), .5-radius)
        np.testing.assert_allclose(diagnose.wall_radius(np.array(list(expected)), np.tile(size, (4, 1)),
            np.tile(rotation, (4, 1, 1))), list(expected.values()))
        self.assertAlmostEqual(float(diagnose.wall_radius(2, size, rotation)), size[0])
        self.assertAlmostEqual(float(diagnose.wall_radius(7, size, rotation)), size[0])
        self.assertNotAlmostEqual(float(diagnose.wall_radius(6, size, rotation)), sum(abs(rotation[:, 1])*size))

    def test_wall_sign_and_strict_quantization_tolerance(self):
        size = np.array([.04, .095, .018])
        self.assertAlmostEqual(float(diagnose.wall_gap([0., -.102, 1.], np.eye(3), size, 6)), .007)
        self.assertGreater(float(diagnose.wall_gap([0., -.095-1e-7, 1.], np.eye(3), size, 6)), 0.)
        self.assertLess(float(diagnose.wall_gap([0., -.095+3e-6, 1.], np.eye(3), size, 6)), -diagnose.ROM_EPS)

    def test_stationary_not_target_and_both_read_rows_and_force_minima(self):
        metrics = dict(applied_contact_valid=np.bool_(True), endpoint_contact_valid=np.bool_(True),
            foot_load_applied_min_N=np.array([0., 60.]), foot_load_endpoint_min_N=np.array([0., 61.]),
            external_support_applied_N=np.zeros((4, 3)), external_support_endpoint_N=np.zeros((4, 3)))
        row = dict(applied_contact_valid=True, endpoint_contact_valid=True)
        result = diagnose.stationary_support(metrics, row, "LEFT_FOOT")
        self.assertEqual(result["stationary_foot"], "RIGHT_FOOT")
        self.assertFalse(result["lost_stationary_foot"])
        self.assertTrue(result["both_epochs_contact_valid"])
        self.assertEqual(result["epochs"]["applied"]["source_normal_min_so_far_N"], 60.)
        # Target force may be zero. Conversely, a historical zero on the stationary
        # foot does not prove current loss when both terminal epochs are valid.
        self.assertFalse(diagnose.stationary_support(metrics, row, "RIGHT_FOOT")["lost_stationary_foot"])
        for epoch in ("applied", "endpoint"):
            changed = metrics | {epoch+"_contact_valid": False}
            with self.assertRaisesRegex(ValueError, "validity mismatch"):
                diagnose.stationary_support(changed, row, "RIGHT_FOOT")
            result = diagnose.stationary_support(changed, row | {epoch+"_contact_valid": False}, "RIGHT_FOOT")
            self.assertIsNone(result["lost_stationary_foot"])
            self.assertFalse(result["both_epochs_contact_valid"])
        self.assertIsNone(diagnose.stationary_support({}, row, "LEFT_FOOT")["lost_stationary_foot"])


class RunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source, self.output = self.root/"sealed", self.root/"current"
        self.source.mkdir()
        self.output.mkdir()
        xml = "<fake-only-no-real-compilation/>"
        digest = hashlib.sha256(xml.encode()).hexdigest()
        q = np.r_[0., -.6, 1., 1., 0., 0., 0., np.zeros(25)]
        self.bank = dict(fixture="symmetric_slope15", model_xml_sha256=digest,
            fixture_metadata=dict(mjcf_xml=xml, model_xml_sha256=digest, scene={}),
            layout=dict(region_id="anchor15", geometry_id="fake_geometry", model_sha256=digest, scene={}),
            starts=[dict(id="a", qpos=q.tolist()), dict(id="b", qpos=(q+np.r_[np.zeros(7), .01, np.zeros(24)]).tolist())])
        self.config = dict(trace_job="sealed", bank_job="bank", fixture="symmetric_slope15", layout_id="anchor15")
        self.job = dict(id="sealed", state="succeeded", output=str(self.source),
            config=self.config | dict(operation="validate", mode="gpu_validate", nworld=3), details=dict(files={}))
        self.get_calls = []
        def get(identity):
            self.get_calls.append(identity)
            return self.job
        self.supervisor = SimpleNamespace(directory=self.root, get=get)
        self.evaluation = dict(model_sha256=digest, geometry_id="fake_geometry", validation_job="sealed", arms={})
        self.arrays = dict(start_ids=np.array(["a", "b", "a"]), target_feet=np.array(["LEFT_FOOT", "RIGHT_FOOT", "LEFT_FOOT"]))
        for arm in ("zero", "positive-01"):
            rows = []
            qpos = np.tile(q, (4, 3, 1))
            qpos[:, 1] = self.bank["starts"][1]["qpos"]
            failure, done = np.zeros((4, 3), int), np.zeros((4, 3), bool)
            for world in range(3):
                last = world+1 if arm == "positive-01" else 3
                code = 10 if arm == "positive-01" and world < 2 else 14
                failure[last:, world], done[last:, world] = code, True
                qpos[last:, world, 7] += .03
                qpos[last:, world, 8] += .1
                rows.append(dict(start_id=str(self.arrays["start_ids"][world]),
                    target_foot=str(self.arrays["target_feet"][world]), failure=code,
                    actual_duration_s=last*.02-.002, applied_contact_valid=True, endpoint_contact_valid=True))
            self.evaluation["arms"][arm] = dict(metrics=rows)
            prefix = arm+"_"
            self.arrays.update({prefix+"qpos": qpos, prefix+"failure": failure, prefix+"done": done,
                prefix+"time_s": np.arange(4)*.02,
                prefix+"metric_mapper_target_reference": qpos[:, :, 7:]+.02,
                prefix+"metric_motor_PD_position_Nm": np.full((4, 3, 25), 3.25),
                prefix+"metric_motor_applied_torque_Nm": np.full((4, 3, 25), -7.5),
                prefix+"metric_controller_low_residual": np.full((4, 3), 1e-9),
                prefix+"metric_foot_load_applied_min_N": np.tile([50., 60.], (4, 3, 1)),
                prefix+"metric_foot_load_endpoint_min_N": np.tile([51., 61.], (4, 3, 1)),
                prefix+"metric_external_support_applied_N": np.zeros((4, 3, 4, 3)),
                prefix+"metric_external_support_endpoint_N": np.zeros((4, 3, 4, 3)),
                prefix+"metric_applied_contact_valid": np.ones((4, 3), bool),
                prefix+"metric_endpoint_contact_valid": np.ones((4, 3), bool)})
        self.seal()
        self.backend = FakeBackend(self.bank)
        self.budget = Budget()

    def seal(self):
        (self.source/"evaluation.json").write_text(json.dumps(self.evaluation))
        np.savez(self.source/"traces.npz", **self.arrays)
        self.job["details"]["files"] = {name: hashlib.sha256((self.source/name).read_bytes()).hexdigest()
            for name in ("evaluation.json", "traces.npz")}

    def execute(self):
        text = io.StringIO()
        with redirect_stdout(text), patch("builtins.__import__", side_effect=self.backend.importer):
            result = diagnose.run(self.config, self.budget, self.output, self.supervisor, self.bank)
        return result, text.getvalue()

    def test_fake_run_exact_factory_frozen_worlds_all_visible_geoms_and_numeric_fk(self):
        report, text = self.execute()
        self.assertTrue(report["complete"])
        self.assertEqual(report["failure10_worlds"], 2)
        self.assertEqual(self.get_calls, ["sealed"])
        self.assertEqual(self.backend.factory_calls, 1)
        self.assertEqual(self.backend.kinematics_calls, 4)
        self.assertGreater(self.budget.checks, 25)
        self.assertFalse(any(self.budget.actual.values()))
        self.assertEqual(report["actual_resources"], self.budget.actual)
        self.assertEqual(report["source_sha256"], self.job["details"]["files"])
        self.assertEqual(set(p.name for p in self.output.iterdir()), {"diagnosis.json"})
        self.assertEqual(json.loads((self.output/"diagnosis.json").read_text()), report)
        for world, item in enumerate(report["diagnoses"]):
            self.assertEqual((item["arm"], item["world"]), ("positive-01", world))
            self.assertEqual(item["snapshot_index"], world+1)
            self.assertEqual(item["last_recorded_index"], 3)
            self.assertAlmostEqual(item["snapshot_time_s"], (world+1)*.02)
            self.assertAlmostEqual(item["actual_duration_s"], (world+1)*.02-.002)
            self.assertEqual(item["wall_offenders"], ["left_shoe_toe"])
            self.assertEqual(item["attribution"], "WALL")
            self.assertEqual(item["worst5"][0]["shape"], "ELLIPSOID")
            self.assertEqual(len(item["visible_actor_geoms"]), 6)
            self.assertEqual(len(item["worst5"]), 5)
            names = {g["name"] for g in item["visible_actor_geoms"]}
            self.assertTrue({"left_shoe_toe", "left_shin_geom", "geom#8"} <= names)
            self.assertFalse({"wall", "invisible_collider", "foreign_actor"} & names)
            gaps = [g["gap_m"] for g in item["visible_actor_geoms"]]
            self.assertEqual(gaps, sorted(gaps))
            self.assertEqual(item["worst5"][0]["contype"], 0)
            self.assertAlmostEqual(item["feet"]["LEFT_FOOT"]["actual"]["wall_gap_m"], .007)
            self.assertAlmostEqual(item["feet"]["RIGHT_FOOT"]["orientation_error_rad"], .1)
            sole = item["feet"]["LEFT_FOOT"]["actual"]
            np.testing.assert_allclose(np.array(sole["shoe_center_m"])-sole["sole_center_m"], [0., 0., .018])
            self.assertNotEqual(sole["END_site_m"], sole["sole_center_m"])
            np.testing.assert_allclose(item["joints"]["actual_minus_mapper_target_rad"], -.02)
            self.assertEqual(item["controller_metrics"]["motor_applied_torque_Nm"], [-7.5]*25)
            self.assertEqual(item["controller_metrics"]["motor_PD_position_Nm"], [3.25]*25)
        for field in ("left_shoe_toe", '"gap_m"', '"shape"', '"center_m"', '"R"', "feet=", "joints=", "controller_metrics="):
            self.assertIn(field, text)
        for counter in ("native_steps", "native_intervals", "episodes", "optimizer_calls", "optimizer_updates", "policy_decisions"):
            self.assertEqual(report[counter], 0)
        self.assertFalse(report["forces_recomputed"])

    def test_every_recorded_arm_and_optional_mapper_reference(self):
        self.evaluation["arms"]["positive-02"] = deepcopy(self.evaluation["arms"]["positive-01"])
        for key, value in list(self.arrays.items()):
            if key.startswith("positive-01_") and "mapper_target_reference" not in key:
                self.arrays[key.replace("positive-01_", "positive-02_", 1)] = value.copy()
        self.seal()
        report, _ = self.execute()
        self.assertEqual(report["failure10_worlds"], 4)
        for item in report["diagnoses"][2:]:
            self.assertEqual(item["arm"], "positive-02")
            self.assertIsNone(item["joints"]["mapper_target_reference_rad"])

    def test_rejects_each_tampered_source_before_backend_import(self):
        for name in ("evaluation.json", "traces.npz"):
            with self.subTest(name=name):
                path = self.source/name
                original = path.read_bytes()
                path.write_bytes(original+b" ")
                with patch("builtins.__import__", side_effect=forbidden_import), self.assertRaisesRegex(ValueError, "unsealed producer"):
                    diagnose.run(self.config, self.budget, self.output, self.supervisor, self.bank)
                path.write_bytes(original)
        self.assertEqual(self.backend.factory_calls, 0)
        self.assertFalse(any(self.budget.actual.values()))

    def test_rejects_unsealed_foreign_or_wrong_mode_producers(self):
        original = deepcopy(self.job)
        for changes in (dict(state="running"), dict(id="foreign"), dict(output=str(self.output)),
                dict(config=original["config"] | dict(mode="gpu_eval")),
                dict(config=original["config"] | dict(operation="evaluate")),
                dict(config=original["config"] | dict(bank_job="other")), dict(details=dict(files={}))):
            with self.subTest(changes=changes):
                self.job.clear()
                self.job.update(deepcopy(original) | changes)
                with patch("builtins.__import__", side_effect=forbidden_import), self.assertRaises(ValueError):
                    diagnose.run(self.config, self.budget, self.output, self.supervisor, self.bank)
        self.job.clear()
        self.job.update(original)
        for identity in ("../sealed", str(self.source), "..", ""):
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                diagnose.run(self.config | dict(trace_job=identity), self.budget, self.output, self.supervisor, self.bank)

    def test_rejects_symlink_artifacts_even_with_matching_bytes(self):
        for name in ("evaluation.json", "traces.npz"):
            with self.subTest(name=name):
                path, other = self.source/name, self.root/("foreign-"+name)
                original = path.read_bytes()
                other.write_bytes(original)
                path.unlink()
                path.symlink_to(other)
                with patch("builtins.__import__", side_effect=forbidden_import), self.assertRaises(ValueError):
                    diagnose.run(self.config, self.budget, self.output, self.supervisor, self.bank)
                path.unlink()
                path.write_bytes(original)

    def test_rejects_xml_and_evaluation_geometry_binding_drift_before_import(self):
        for container, key in ((self.bank, "model_xml_sha256"), (self.bank["fixture_metadata"], "mjcf_xml"),
                (self.bank["layout"], "model_sha256"), (self.evaluation, "model_sha256"),
                (self.evaluation, "geometry_id"), (self.evaluation, "validation_job")):
            with self.subTest(key=key):
                original = container[key]
                container[key] = "changed"
                self.seal()
                with patch("builtins.__import__", side_effect=forbidden_import), self.assertRaisesRegex(ValueError, "binding mismatch"):
                    diagnose.run(self.config, self.budget, self.output, self.supervisor, self.bank)
                container[key] = original

    def test_malformed_states_metrics_and_terminal_freezing_are_not_repaired(self):
        original = {k: v.copy() for k, v in self.arrays.items()}
        for key, index, value in (("positive-01_qpos", (3, 0, 7), 1.),
                ("positive-01_qpos", (1, 0, 7), np.nan), ("positive-01_failure", (3, 0), 14),
                ("positive-01_done", (3, 0), False), ("positive-01_time_s", 1, .021),
                ("target_feet", 0, "RIGHT_FOOT"), ("start_ids", 0, "b"),
                ("positive-01_metric_endpoint_contact_valid", (1, 0), False)):
            with self.subTest(key=key):
                self.arrays = {k: v.copy() for k, v in original.items()}
                self.arrays[key][index] = value
                self.seal()
                with self.assertRaises(ValueError):
                    self.execute()
                self.assertFalse((self.output/"diagnosis.json").exists())
        self.assertFalse(any(self.budget.actual.values()))

    def test_cooperative_budget_stop_propagates_without_spending_or_publication(self):
        self.budget = Budget(stop_at=12)
        with self.assertRaisesRegex(RuntimeError, "fake cooperative stop"):
            self.execute()
        self.assertEqual(self.budget.checks, 12)
        self.assertFalse(any(self.budget.actual.values()))
        self.assertFalse((self.output/"diagnosis.json").exists())


if __name__ == "__main__":
    unittest.main()
