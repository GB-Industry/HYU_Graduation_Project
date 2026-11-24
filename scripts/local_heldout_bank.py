"""Create one frozen test geometry by replacing only prospective grasp locations."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from scripts.local_training_runner import atomic_json


def run(config, output):
    from boulder_v1 import contact_task_contact as contact, contact_task_layout as layout
    path = Path(config["bank"])
    source_bytes = path.read_bytes()
    anchor = json.loads(source_bytes)
    variant = contact.preflight(anchor)
    parent = deepcopy(variant["parent_bank"])
    if parent["layout"]["id"] != "movement_anchor":
        raise ValueError("Destination holdout must use the unchanged anchor source supports")
    metadata = parent["fixture_metadata"]
    foundation, _ = layout._foundation()
    proposal = layout.layout_candidate(foundation["fixture_metadata"]["scene"], layout.LOCAL_HELDOUT)
    if proposal["scene"]["contact_regions"][:4] != metadata["source_four"]:
        raise ValueError("Holdout derivation unexpectedly changed a supporting hold")
    profile = layout.ClimberProfile(**metadata["profile"])
    new_xml = layout._model_xml(layout._scene(proposal["scene"]), profile)
    digest = hashlib.sha256(new_xml.encode()).hexdigest()
    parent["layout"] = {k: proposal[k] for k in ("id", "partition", "geometry_id")}
    metadata.update(scene=proposal["scene"], layout_metadata=proposal["layout_metadata"], mjcf_xml=new_xml, model_xml_sha256=digest)
    parent.update(model_xml_sha256=digest, tasks=layout._tasks(metadata["scene"], parent["layout"], digest, metadata["profile_sha256"]))
    for pose in parent["starts"]:
        pose.update(split="test", id=layout.LOCAL_HELDOUT+"_"+pose["family"])
    parent["authoring"].update(scope="Unchanged cold source poses; new destination geometry; no inherited dynamic qualification", optimizer_calls=0)
    parent_bytes = json.dumps(parent, sort_keys=True, allow_nan=False).encode()
    calibration = anchor["contact_adoption"]
    child = contact.transfer_bank(parent, parent_job=output.name.split("-")[-1].zfill(32),
        parent_bank_sha256=hashlib.sha256(parent_bytes).hexdigest(), diagnostic=calibration["diagnostic_bank"],
        references=calibration["references"])
    contact.make_fixture(child)
    atomic_json(output/"bank.json", child)
    atomic_json(output/"result.json", dict(complete=True, counts={}, layout=child["layout"],
        calibration="unchanged contact100; no inherited physical qualification",
        source_bank_sha256=hashlib.sha256(source_bytes).hexdigest(),
        selected_checkpoint=config["checkpoint"], training_allowed=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.output)


if __name__ == "__main__":
    main()
