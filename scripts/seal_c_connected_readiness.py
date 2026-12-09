#!/usr/bin/env python3
"""Seal or revalidate corrected, zero-update Warp evidence without running physics.

The receipt, two corrected probe reports, and reviewed handoff must share a
readiness directory (the reports and handoff may be in subdirectories). The
producer records implementation and runtime at collection, not at sealing.
See build_receipt for the handoff binding. This is consistency checking, not
authentication of the producer or a replacement for physical review.
"""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import c_connected_evidence as e, run_c_transfer_queue as q


REPORT_SCHEMA = "c_connected_probe_v2"
HANDOFF_SCHEMA = "c_connected_handoff_v1"


def parse_bank(report, route, split, implementation, runtime):
    """Validate one corrected producer report, returning its carrier and canonical bank.

    Report header: REPORT_SCHEMA, measurement_schema, backend='warp', route,
    implementation=project_sources(repo), runtime=runtime_versions(), carrier
    from carrier_for (including core physical acceptance and normalization),
    zero training_interactions/optimizer_updates, clearance_control=True and
    return_attempt=None. Admission provides the carrier's model/family/layout/
    distribution, bank and ordered cases. Episodes provide case, mode, action,
    done, terminated, operational_abort, success, failure, elapsed_s and METRICS.
    Only use MEASUREMENT_SCHEMA with role-correct measurement and instrumented
    continuity; adding the version to a legacy report cannot qualify it.
    """
    admission = report["admission"]
    carrier = e.carrier_for(route, admission["model_sha256"])
    q.require(report.get("schema") == REPORT_SCHEMA and report.get("measurement_schema") == e.MEASUREMENT_SCHEMA
              and report["backend"] == "warp" and report["route"] == route
              and report["implementation"] == implementation and report["runtime"] == runtime,
              "Probe is not corrected current-source/current-runtime Warp evidence")
    q.require(e.same_json(report["carrier"], carrier)
              and all(admission[key] == carrier[key] for key in ("family", "layout", "distribution"))
              and admission["bank"] == split and report["clearance_control"] is True and report["return_attempt"] is None,
              "Wrong probe core carrier (route, ABI, acceptance, normalization), family, split or execution mode")
    for key in ("training_interactions", "optimizer_updates"):
        q.require(q.integer(report[key], key) == 0, "Probe must not train or update the optimizer")
    cases = admission["cases"]
    ids = [q.integer(case["case_id"], "case ID") for case in cases]
    q.require(2 <= len(ids) <= 24 and len(set(ids)) == len(ids)
              and all(case["admitted"] is True and case["split"] == split and case["layout"] == carrier["layout"]
                      and case["family"] == carrier["family"] for case in cases), "Wrong admitted cases for probe bank")
    # Validate the whole episode inventory; do not silently discard other modes.
    rows = report["episodes"]
    q.require(len(rows) == 2 * len(ids) and all(row["mode"] in ("feedback", "hold") for row in rows),
              "Probe needs exactly one feedback and hold episode per case")
    bank = dict(cases=cases, positive=[], hold=[])
    for mode, name in (("feedback", "positive"), ("hold", "hold")):
        positive = mode == "feedback"
        selected = [row for row in rows if row["mode"] == mode]
        q.require([q.integer(row["case"], "episode case ID") for row in selected] == ids,
                  "Probe episode order or case coverage differs from admission")
        for row in selected:
            q.require(row["done"] is True and row["operational_abort"] is False
                      and row["success"] is positive and row["terminated"] is positive
                      and q.integer(row["failure"], "failure code") == 0,
                      "Probe needs complete, guard-clean feedback and nondeparting hold controls")
            expected_action = [0.] * carrier["action"]["size"]
            if not positive:
                expected_action[30] = -1.
            action = row["action"]
            q.require(isinstance(action, list) and [e.number(x) for x in action] == expected_action,
                      "Wrong probe controller action")
            metrics = e.check_physical(row["metrics"], route, positive=positive, elapsed=row["elapsed_s"])
            bank[name].append(dict(case_id=row["case"], complete=True, guard_failures=0, success=positive,
                                   elapsed_s=row["elapsed_s"], **metrics))
    for positive, hold in zip(bank["positive"], bank["hold"], strict=True):
        e.comparable_start(positive, hold)
    return carrier, bank


def build_receipt(root, route, evidence, handoff, *, implementation, runtime):
    """Rebuild schema 2 from pinned bytes, shared by seal() and queue admission.

    `evidence` is {train, development} -> {path, sha256}; `handoff` is one such
    link. The handoff JSON must equal {schema: HANDOFF_SCHEMA, route,
    max_transitions, measurement_schema, evidence}, binding the reviewed reports
    to this exact route and cap, including the core carrier in the report bytes.
    All paths are relative to the receipt directory.
    """
    e.check_route(route)
    q.require(route in e.FAMILIES and set(evidence) == set(e.BANKS), "Wrong readiness route or report inventory")
    reviewed = e.linked_json(root, handoff)
    cap = e.TARGETS[route]
    q.require(e.same_json(reviewed, dict(schema=HANDOFF_SCHEMA, route=route, max_transitions=cap,
                                        measurement_schema=e.MEASUREMENT_SCHEMA, evidence=evidence)),
              "Corrected handoff does not bind this route, exact budget and both reports")
    carrier, banks, seen = None, {}, set()
    for split in e.BANKS:
        report = e.linked_json(root, evidence[split])
        identity, banks[split] = parse_bank(report, route, split, implementation, runtime)
        q.require(carrier in (None, identity), "Readiness bank model or carrier differs")
        carrier = identity
        ids = {case["case_id"] for case in banks[split]["cases"]}
        q.require(not seen.intersection(ids), "Readiness banks must have disjoint case IDs")
        seen.update(ids)
    return dict(schema=2, route=route, max_transitions=cap, backend="warp", implementation=implementation,
                runtime=runtime, measurement_schema=e.MEASUREMENT_SCHEMA, training_interactions=0, optimizer_updates=0,
                carrier=carrier, banks=banks, evidence=evidence, handoff=handoff)


def validate_receipt(receipt, root, route, *, implementation, runtime):
    """Require an exact reconstruction, including all parsed rows and link pins."""
    e.check_route(route)
    q.require(type(receipt.get("schema")) is int and receipt["schema"] == 2 and receipt.get("route") == route,
              "Corrected schema-2 readiness required; legacy evidence is historical only")
    q.require("handoff" in receipt and "evidence" in receipt, "Missing corrected readiness reports or handoff")
    expected = build_receipt(root, route, receipt["evidence"], receipt["handoff"],
                             implementation=implementation, runtime=runtime)
    q.require(e.same_json(receipt, expected), "Readiness receipt differs from the linked reports or exact route binding")
    return expected


def seal(train, development, destination, route, *, handoff):
    e.check_route(route)
    root = destination.absolute().parent
    q.require(root == root.resolve(), "Unsafe readiness directory")

    def link(path):
        path = path.absolute()
        _, checksum = e.pinned_json(path, root)
        return dict(path=path.relative_to(root).as_posix(), sha256=checksum)

    evidence = {name: link(path) for name, path in zip(e.BANKS, (train, development), strict=True)}
    receipt = build_receipt(root, route, evidence, link(handoff), implementation=e.project_sources(q.REPO),
                            runtime=e.runtime_versions())
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(receipt, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temp, root / destination.name)  # Publish exclusively, never replace an old receipt.
            q.fsync_dir(root)
        finally:
            temp.unlink(missing_ok=True)
    return receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--development", type=Path, required=True)
    p.add_argument("--handoff", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--route", choices=(*e.FAMILIES, "mixed-connected"), required=True)
    a = p.parse_args(argv)
    try:
        seal(a.train, a.development, a.output, a.route, handoff=a.handoff)
    except (q.QueueError, OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        print(f"C readiness seal blocked: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
