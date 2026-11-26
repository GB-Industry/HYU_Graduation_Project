"""Deployment artifact tests: stdlib, synthetic history, no GPU or network."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from scripts import pack_track_a as pack
from scripts import run_track_a_cloud


class PackageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.repo = self.base / "worktree"
        self.config = "configs/track_a_cloud_fixture.json"
        module = "src/boulder_v1/__init__.py"
        self.revision = "1" * 40
        self.git = patch.object(pack, "_git", side_effect=[str(self.repo), self.revision, " M ignored.py", module] * 8)
        self.git.start()
        self.addCleanup(self.git.stop)
        for name in sorted(pack.STATIC_SOURCE | {module}):
            self.write(name, b"# simple stub\n")
        self.write(self.config, {})

        assets, banks = {}, {}
        for key, (path, _) in pack.BANKS.items():
            raw = dict(starts=[dict(id=key + "_nominal")])
            assets[path] = self.write(path, raw)
            banks[key] = (path, assets[path])
        self.write(pack.LAYOUT, dict(foundation=dict(source_bank=banks["foundation"][0], source_bank_sha256=banks["foundation"][1])))
        checkpoints = {}
        for key, (path, _, _) in pack.CHECKPOINTS.items():
            state = self.write(f"{path}/state.npz", f"numeric fixture {key}".encode())
            manifest = self.write(f"{path}/manifest.json", dict(state_sha256=state,
                versions=dict(jax="0.8.2", optax="0.2.8"), curriculum=dict(teacher_free=True),
                contracts=dict(observation=dict(size=636)), config={}))
            checkpoints[key] = (path, manifest, state)
            assets.update({f"{path}/manifest.json": manifest, f"{path}/state.npz": state})
        self.assets = assets
        for key, value in (("CHECKPOINTS", checkpoints), ("BANKS", banks), ("ASSET_PINS", assets),
                           ("EVALUATIONS", {"fixture": ("run1", "nn32", "anchor", ("sample",))})):
            change = patch.object(pack, key, value)
            change.start()
            self.addCleanup(change.stop)

        self.report_dir = f"{pack.LOCAL}/run1"
        self.profile = dict(label="sample", mode="gaussian", seed=1103)
        self.profile_doc = dict(complete=True, optimizer_updates=0, stats_adaptation=False,
            checkpoint=dict(state_sha256=checkpoints["nn32"][2]), profile=self.profile,
            initial_state_sha256="2" * 64, rows=[dict(success=True, physical_valid=True)])
        self.write(f"{self.report_dir}/sample.json", self.profile_doc)
        self.write(f"{self.report_dir}/environment.json", dict(bank_sha256=banks["anchor"][1],
            contracts=dict(environment=dict(horizon_s=12.0))))
        self.write(f"{self.report_dir}/result.json", dict(complete=True,
            initial_checkpoint=self.profile_doc["checkpoint"]))
        source = dict(commit="3" * 40, dirty=True, sha256={module: "4" * 64})
        self.write(f"{self.report_dir}/run.json", dict(source=source, config=dict(seed=0, nworld=1,
            profiles=[self.profile]), env={"PASSWORD": "not allowed to be exported"}))
        for path, fields in ((checkpoints["staged20"][0], dict(final_checkpoint=checkpoints["staged20"][0])),
                             (banks["heldout"][0], dict(selected_checkpoint=dict(state_sha256=checkpoints["staged20"][2]),
                                                        training_allowed=False))):
            directory = Path(path).parent.as_posix()
            self.write(f"{directory}/run.json", dict(source=source, config=dict(seed=0)))
            self.write(f"{directory}/result.json", dict(complete=True, **fields))

    def write(self, name, data):
        raw = data if isinstance(data, bytes) else pack._json(data)
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return pack._sha(raw)

    def build(self, name="bundle.tar.gz"):
        archive = self.base / name
        manifest = pack.build_package(self.repo, archive)
        return archive, manifest

    def extract(self, archive):
        relocated = self.base / "another location"
        relocated.mkdir()
        with tarfile.open(archive) as bundle:
            bundle.extractall(relocated, filter="data")
        return relocated

    def test_deterministic_relocated_inventory_receipts_and_exclusions(self):
        for excluded in (".git/config", ".env", ".cache/warp/cache", "deploy/track_a/password.txt",
                         "src/boulder_v1/new_unreviewed.py", "scripts/unrelated.py",
                         f"{self.report_dir}/source.zip", f"{self.report_dir}/trace.npz", f"{pack.LOCAL}/runs.jsonl"):
            self.write(excluded, b"not part of the allowlist")
        (self.repo / "scripts/unlisted_link.py").symlink_to("unrelated.py")
        archive, manifest = self.build()
        second, _ = self.build("different-name.tar.gz")
        self.assertEqual(archive.read_bytes(), second.read_bytes())
        with tarfile.open(archive) as bundle:
            self.assertEqual(bundle.getnames(), sorted({pack.MANIFEST, *manifest["files"]}))
            self.assertTrue(all(member.isfile() and member.mtime == 0 and member.mode == 0o644
                                for member in bundle.getmembers()))
        self.assertEqual({name for name in manifest["files"] if name.startswith("outputs/")}, set(self.assets))
        self.assertEqual(manifest["source"]["commit"], self.revision)
        self.assertTrue(manifest["source"]["dirty"])
        relocated = self.extract(archive)
        self.assertEqual(pack.verify_package(relocated), manifest)
        receipts = relocated / pack.DEPLOY / "receipts"
        self.assertEqual(json.loads((receipts / "evaluation.json").read_text())["runs"]["fixture"]["conditions"][0]["successes"], 1)
        self.assertEqual(json.loads((receipts / "seed.json").read_text())["runs"]["fixture"],
                         dict(environment_seed=0, profiles=[self.profile]))
        self.assertNotIn("not allowed to be exported", (receipts / "source.json").read_text())
        with self.assertRaises(FileExistsError):
            self.build()

    def test_verify_rejects_tamper_extras_and_links(self):
        archive, _ = self.build()
        relocated = self.extract(archive)
        path = relocated / self.config
        raw = path.read_bytes()
        path.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            pack.verify_package(relocated)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            pack.verify_package(relocated)
        path.write_bytes(raw)
        extra = relocated / "scripts" / "unexpected.py"
        extra.write_text("not listed")
        with self.assertRaisesRegex(ValueError, "Unexpected package path"):
            pack.verify_package(relocated)
        extra.unlink()
        path.unlink()
        path.symlink_to(self.repo / self.config)
        with self.assertRaisesRegex(ValueError, "Unexpected package path"):
            pack.verify_package(relocated)

    def test_manifest_rejects_traversal_and_duplicates(self):
        archive, manifest = self.build()
        relocated = self.extract(archive)
        path = relocated / pack.MANIFEST
        raw = path.read_bytes()
        manifest["files"]["../external.py"] = "a" * 64
        path.write_bytes(pack._json(manifest))
        with self.assertRaisesRegex(ValueError, "Unsafe package path"):
            pack.verify_package(relocated)
        path.write_bytes(b'{"schema": "duplicate",' + raw[1:])
        with self.assertRaisesRegex(ValueError, "Duplicate key"):
            pack.verify_package(relocated)

    def test_frozen_pin_and_report_provenance_fail_closed(self):
        path = next(iter(self.assets))
        original = (self.repo / path).read_bytes()
        self.write(path, b"modified")
        with self.assertRaisesRegex(ValueError, "Frozen asset pin mismatch"):
            self.build()
        self.write(path, original)
        self.write(f"{self.report_dir}/sample.json", self.profile_doc | {"optimizer_updates": 1})
        with self.assertRaisesRegex(ValueError, "evaluation profile mismatch"):
            self.build()
        self.assertFalse((self.base / "bundle.tar.gz").exists())

    def test_rejects_named_secret_credentials_and_symlink_parent(self):
        self.write("configs/track_a_cloud_secret.json", {})
        with self.assertRaisesRegex(ValueError, "Unsafe package path"):
            self.build()
        (self.repo / "configs/track_a_cloud_secret.json").unlink()
        self.write(self.config, {"api_key": "synthetic should never ship"})
        with self.assertRaisesRegex(ValueError, "Possible credential"):
            self.build()
        configs = self.repo / "configs"
        destination = self.base / "linked"
        configs.rename(destination)
        configs.symlink_to(destination, target_is_directory=True)
        with self.assertRaises(OSError):
            self.build()

    def test_build_requires_main_files(self):
        (self.repo / pack.DRIVER).unlink()
        with self.assertRaisesRegex(ValueError, "must be ready"):
            self.build()

    def test_cloud_input_paths_are_relocatable(self):
        for path in ("/original/path/bank.json", "../outside/bank.json"):
            self.write(self.config, {"jobs": [{"bank": path}]})
            with self.assertRaisesRegex(ValueError, "Unsafe package path"):
                self.build()


class DeploymentTests(unittest.TestCase):
    def test_scaling_does_not_report_first_step_failure_rate_as_throughput(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temporary:
            path = Path(temporary)
            result = path / "result.json"
            cycles = [dict(transitions=192, physics_intervals=192, rollout_s=10., total_s=12.)]
            report = dict(counts=dict(training_interactions=192), elapsed_s=20.,
                          timings=dict(cycles=cycles, warm_zero_physics_intervals=640, warm_zero_step_s=2.))
            result.write_text(json.dumps(report))
            measured = run_track_a_cloud.measurement(path)
            self.assertIn("stop", measured)
            self.assertNotIn("ppo_transitions_per_update_s", measured)
            cycles[0]["physics_intervals"] = 19000
            result.write_text(json.dumps(report))
            measured = run_track_a_cloud.measurement(path)
            self.assertEqual(measured["ppo_transitions_per_update_s"], 16.)
            self.assertEqual(measured["physics_intervals_per_transition"], 19000/192)

    def test_launcher_verifies_before_shared_environment_or_driver(self):
        launcher = pack.ROOT / pack.DEPLOY / "launch.sh"
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temporary:
            home = Path(temporary)
            python = home / "bin" / "python"
            python.parent.mkdir()
            python.write_text("#!/bin/bash\nprintf '%s\\n' \"$*\" >> \"$CALLS\"\n"
                              "[[ $JAX_DEFAULT_MATMUL_PRECISION == highest ]] || exit 42\n"
                              "if [[ $* == *' verify '* ]]; then exit \"$VERIFY_STATUS\"; fi\n")
            python.chmod(0o700)
            calls = home / "calls"
            env = dict(os.environ, TRACK_A_VENV=temporary, TRACK_A_CUDA="cuda12", CALLS=str(calls), VERIFY_STATUS="17",
                       TRACK_A_GPU_UUID="GPU-12345678-1234-1234-1234-123456789abc")
            command = ["bash", str(launcher), "configs/track_a_cloud_fixture.json", "--root", str(home / "runs")]
            result = subprocess.run(command, cwd=home, env=env)
            self.assertEqual(result.returncode, 17)
            self.assertEqual(len(calls.read_text().splitlines()), 1)
            calls.unlink()
            subprocess.run(command, cwd=home, env=env | {"VERIFY_STATUS": "0"}, check=True)
            order = calls.read_text().splitlines()
            self.assertEqual(len(order), 3)
            self.assertIn("pack_track_a.py verify", order[0])
            self.assertIn("preflight.py cuda12 --metadata-only", order[1])
            self.assertIn("-m scripts.run_track_a_cloud", order[2])

    def test_shell_syntax_and_metadata_pins(self):
        deployment = pack.ROOT / pack.DEPLOY
        for script in ("setup.sh", "launch.sh"):
            subprocess.run(["bash", "-n", str(deployment / script)], check=True)
        spec = importlib.util.spec_from_file_location("deployment_preflight", deployment / "preflight.py")
        preflight = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(preflight)
        for variant, expected_count in (("cuda12", 39), ("cuda13", 41)):
            raw = (deployment / f"requirements-{variant}.lock").read_text().splitlines()
            pins = {name.split("[")[0]: pin for name, pin in (line.split("==") for line in raw if not line.startswith("#"))}
            self.assertEqual(len(pins), expected_count)
            self.assertEqual((pins["jax"], pins["optax"], pins["mujoco"], pins["warp-lang"]),
                             ("0.8.2", "0.2.8", "3.14.0", "1.17.0"))
            with patch.object(preflight.sys, "version_info", (3, 12)), patch.object(preflight.importlib.metadata, "version",
                    side_effect=lambda n: pins[n] if n in pins else self.missing(n)):
                preflight.check_metadata(variant)
                pins["optax"] = "0.0.0"
                with self.assertRaisesRegex(ValueError, "optax: expected"):
                    preflight.check_metadata(variant)

    @staticmethod
    def missing(name):
        from importlib.metadata import PackageNotFoundError
        raise PackageNotFoundError(name)


if __name__ == "__main__":
    unittest.main()
