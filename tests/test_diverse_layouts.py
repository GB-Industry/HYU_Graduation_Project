"""Layout, XML and worker contract tests. No integration, QP, JAX, or device launch."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import local_layout_worker as worker

layout = worker._layouts(pure=True)


CONFIG = json.loads(layout.CONFIG.read_text())


class DiverseLayoutTests(unittest.TestCase):
    def test_splits_and_seed(self):
        _test_split_by_family_and_reproducible_independent_draws(self, CONFIG)

    def test_mechanics(self):
        _test_sources_destinations_and_wall_geometry_are_mechanically_distinct(CONFIG)

    def test_mjcf(self):
        _test_mjcf_preserves_abi_controls_and_physical_options(self, CONFIG)

    def test_groups(self):
        _test_factory_checks_banks_and_gpu_groups_keep_one_model_per_environment(self, CONFIG)

    def test_proposals(self):
        with tempfile.TemporaryDirectory() as tmp:
            _test_proposals_worker_writes_new_train_only_artifacts(self, CONFIG, Path(tmp))

    def test_native_adapter(self):
        sentinel = object()
        old = worker.native._backend
        owner = worker._native_owner(sentinel)
        assert owner is not worker.native and worker.native._backend is old
        assert owner.run_physical.__globals__["_backend"] is not old

    def test_worker_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            _test_worker_records_ik_admission_and_integrated_results_separately(CONFIG, Path(tmp))

    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            _test_terminal_replay_contains_literal_endpoint(Path(tmp))


def _test_split_by_family_and_reproducible_independent_draws(case, config):
    full = layout.proposals(config, split="all", samples=3)
    by_family = {p["family"]: p["partition"] for p in full}
    assert len(by_family) == len(config["families"]) and len(full) == len({p["geometry_id"] for p in full}) == 3*len(by_family)
    for split in layout.SPLITS:
        rows = layout.proposals(config, split=split, samples=3)
        assert rows == [p for p in full if p["partition"] == split]
        for family in {p["family"] for p in rows}:
            assert layout.proposals(config, split=split, families=[family], samples=1) == [
                p for p in rows if p["family"] == family and p["intent"]["index"] == 0]
    assert layout.proposals(config | {"families": config["families"][::-1]}, split="all", samples=3) == [
        p for f in config["families"][::-1] for p in full if p["family"] == f["id"]]
    with case.assertRaisesRegex(ValueError, "outside"):
        layout.proposals(config, families=["overhang"])
    with case.assertRaisesRegex(ValueError, "exactly one"):
        layout.proposals(config | {"families": config["families"] + [config["families"][0] | {"split": "test"}]})


def _test_sources_destinations_and_wall_geometry_are_mechanically_distinct(config):
    rows = {c["family"]: c for c in layout.proposals(config, split="all")}
    metrics = {f: r["support_geometry"] for f, r in rows.items()}
    assert metrics["wide"]["hand_span_shoulder_width"] - metrics["narrow"]["hand_span_shoulder_width"] > .25
    assert metrics["wide"]["foot_span_hip_width"] - metrics["narrow"]["foot_span_hip_width"] > .24
    assert abs(metrics["high_low"]["signed_hand_height_difference_arm_reach"]) > .13
    assert abs(metrics["asymmetric"]["signed_foot_height_difference_leg_reach"]) > .07
    assert abs(metrics["stagger"]["foot_depth_difference_m"]) > .013
    assert metrics["highsteps"]["min_source_foot_height_gain_leg_reach"] > .05
    for name, r in rows.items():
        scene = r["scene"]
        refs = scene["contact_regions"]
        assert tuple(h["id"] for h in refs) == layout.h8.HOLD_ORDER
        assert all(len(h["position"]) == 3 and h["friction"] == .9 and h["grip_quality"] == 1. for h in refs)
        assert len({tuple(h["position"]) for h in refs}) == 8
        assert all(math.hypot(*v) > .04 for v in metrics[name]["canonical_destination_displacements_m"].values())
        assert r["physical_qualified"] is False
    side = rows["side_positions"]["scene"]["contact_regions"]
    hands = [r for r in side[:4] if r["half_size"] is None]
    assert all(abs(h["normal"][0]) > .15 for h in hands)
    assert abs(sum(h["position"][0] for h in hands) / 2) > .05
    assert metrics["slab"]["wall_angle_deg"] < -6 < 6 < metrics["overhang"]["wall_angle_deg"]
    cross = metrics["crossbody"]["canonical_destination_displacements_m"]
    assert any(side*cross[limb][0] < 0 for limb, side in (("LEFT_HAND", -1), ("RIGHT_HAND", 1)))
    assert any(side*cross[limb][0] < 0 for limb, side in (("LEFT_FOOT", -1), ("RIGHT_FOOT", 1)))


def _test_mjcf_preserves_abi_controls_and_physical_options(case, config):
    rows = layout.proposals(config, split="all")
    banks = [layout.prepare_bank(c) for c in rows]
    anchor = ET.fromstring(banks[0]["fixture_metadata"]["mjcf_xml"])
    prior = layout.h8.contract()
    assert len({b["model_xml_sha256"] for b in banks}) == len(banks)
    for candidate, bank in zip(rows, banks):
        metadata = bank["fixture_metadata"]
        assert metadata["native_steps"] == 0 and bank["starts"] == [] and not bank["physical_qualified"]
        assert bank["controller"] == prior["controller"]
        assert bank["physical_parameters"] == layout.ClimberProfile("baseline").to_dict()
        assert metadata["scene"] == candidate["scene"]
        xml = metadata["mjcf_xml"]
        assert hashlib.sha256(xml.encode()).hexdigest() == bank["model_xml_sha256"]
        tree = ET.fromstring(xml)
        assert len(tree.findall("./actuator/motor")) == 25 and len(tree.findall("./equality/connect")) == 8
        for path in ("option", "actuator", "contact", "default", "worldbody/body[@name='climber_root']"):
            assert ET.tostring(tree.find(path)) == ET.tostring(anchor.find(path))
        wall = tree.find("./worldbody/body[@name='wall_diverse']")
        assert wall.find("geom").attrib == anchor.find("./worldbody/body[@name='wall_diverse']/geom").attrib
        angle = candidate["support_geometry"]["wall_angle_deg"]
        if angle:
            w, x, y, z = map(float, wall.attrib["quat"].split())
            assert y == z == 0
            assert math.isclose(math.degrees(2*math.atan2(x, w)), angle, abs_tol=1e-12)
        else:
            assert "quat" not in wall.attrib
        assert [t["operation"] for t in bank["tasks"]] == ["rest", "transfer", "transfer", "transfer", "transfer"]
        assert all(t["context"]["geometry_id"] == candidate["geometry_id"] for t in bank["tasks"])
    mutated = deepcopy(rows[0])
    mutated["scene"]["contact_regions"][0]["position"][0] += .01
    with case.assertRaisesRegex(ValueError, "mismatch"):
        layout.prepare_bank(mutated)


def _fake_start(bank, index=0):
    return dict(id=f"start{index}", split=bank["layout"]["partition"], qpos=[float(index)] * 32,
        preload=[0.] * 25, stance_feedforward=[0.] * 25,
        contacts=bank["fixture_metadata"]["scene"]["start_configuration"],
        admission=dict(geometry_feasible=True, capture_admitted=True, startup_admissible=True, steps=0),
        physical_validated=False, physical_qualified=False)


def _test_factory_checks_banks_and_gpu_groups_keep_one_model_per_environment(case, config):
    first, second, *_ = rows = layout.proposals(config, split="all")
    a, b, heldout = map(layout.prepare_bank, (first, second, rows[-1]))
    for bank in (a, b, heldout):
        bank["starts"] = [_fake_start(bank), _fake_start(bank, 1)]
        bank["fixture_metadata"]["seed_qpos"] = bank["starts"][0]["qpos"]
    groups = layout.geometry_groups([a, b, heldout])
    assert len(groups) == 2
    assert groups[0]["start_ids"] == ["start0", "start1"]
    assert len(groups[0]["task_ids"]) == 5 and len(groups[0]["target10_task_ids"]) == 3
    with case.assertRaisesRegex(ValueError, "Duplicate geometry"):
        layout.geometry_groups([a, a])
    with case.assertRaisesRegex(ValueError, "crosses curriculum splits"):
        layout.geometry_groups([a, heldout | {"layout": heldout["layout"] | {"family": a["layout"]["family"]}}])
    with case.assertRaisesRegex(ValueError, "cannot train"):
        layout.gpu_group_kwargs(heldout, nworld=8, training=True)
    task_ids = groups[0]["target10_task_ids"]
    kwargs = layout.gpu_group_kwargs(a, nworld=8, task_ids=task_ids, training=True)
    assert [t["id"] for t in kwargs["tasks"]] == (task_ids*3)[:8]
    assert kwargs["train_only"] and kwargs["split"] == "train"
    with patch.object(layout, "_compiled", return_value=("model", "data", "scene", "profile")) as fake:
        assert kwargs["factory"](profile=None)[:4] == ("model", "data", "scene", "profile")
        fake.assert_called_once()
        a["starts"][1]["split"] = "test"
        with case.assertRaisesRegex(ValueError, "source row"):
            kwargs["factory"]()
    with case.assertRaisesRegex(ValueError, "Start split"):
        layout.geometry_groups([a])


def _test_proposals_worker_writes_new_train_only_artifacts(case, config, tmp_path):
    with patch.object(layout, "admit_bank", side_effect=AssertionError("static not allowed")), \
            patch.object(worker, "_native_owner", side_effect=AssertionError("Native not allowed")):
        result = worker.run(config, tmp_path, mode="proposals")
    assert result["complete"] and result["native_intervals"] == 0
    assert result["counts"]["proposals"] == 4
    assert all(r["partition"] == "train" and r["static"]["outcome"] == "proposal_only" for r in result["geometry_results"])
    assert result["gpu"]["groups"] == {s: [] for s in layout.SPLITS}
    with case.assertRaises(FileExistsError):
        worker.run(config, tmp_path, mode="proposals")


def _test_worker_records_ik_admission_and_integrated_results_separately(config, tmp_path):
    def admit(candidate, bank, offsets, check):
        family = candidate["family"]
        bank["static_attempts"] = [dict(ik=dict(converged=family != "narrow", reason="test"), admission=None)]
        if family in ("high_low", "stagger"):
            bank["starts"].append(_fake_start(bank))

    def native_rest(owner, bank, output, *args):
        bank_row = bank["starts"][0]
        return dict(status="PHYSICAL_FAILURE", stop_reason="loaded contact guard", native_intervals=17,
            source_preparation={}, evidence={}, source_preparation_intervals=17, task_intervals=0,
            physical_valid=False, task_success=False, start_id=bank_row["id"],
            quality={"all": dict(absolute_work_J=1.2, peak_torque_Nm=[3.] * 25)})

    with patch.object(worker, "_layouts", return_value=layout), patch.object(layout, "admit_bank", side_effect=admit), \
            patch.object(worker.native, "_json", side_effect=lambda x: x), patch.object(worker, "_native_owner"), \
            patch.object(worker, "_native_rest", side_effect=native_rest) as executed:
        result = worker.run(config, tmp_path, dynamic_cases=1)
        executed.assert_called_once()
    assert result["complete"] and result["native_intervals"] == 17
    assert result["counts"]["ik_converged"] == 3 and result["counts"]["static_admitted"] == 2
    rows = result["geometry_results"]
    assert [r["static"]["outcome"] for r in rows] == ["ik_rejected", "admission_rejected", "admitted", "admitted"]
    assert rows[1]["dynamic"]["reason"] == "no_static_admission"
    assert rows[2]["dynamic"]["outcome"] == "native_support_failed"
    assert rows[3]["dynamic"]["reason"] == "case_cap"


def _test_terminal_replay_contains_literal_endpoint(tmp_path):
    qpos = [0.] * 32
    qpos[0], qpos[3] = .012, 1.
    end = dict(native_s=3.1, qpos=qpos, qvel=[.01] * 31, ctrl=[.02] * 25, eq_active=[True, False] * 4)
    worker._terminal_record(tmp_path, dict(terminal_state=end, model_sha256="xml", geometry_id="test"))
    meta = json.loads((tmp_path/"record.json").read_text())
    assert meta["format_version"] == "native_sparse_skill_v1" and meta["source_time_s"] == 3.1
    with np.load(tmp_path/"trajectory.npz", allow_pickle=False) as arrays:
        assert arrays["time_s"].tolist() == [3.1]
        for k in ("qpos", "qvel", "ctrl", "eq_active"):
            assert arrays[k].tolist() == [end[k]]
