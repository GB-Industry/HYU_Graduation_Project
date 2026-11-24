"""Exact contact impedance derivatives and explicit adoption; engine-free import."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from . import contact_task_layout as layout
from .contact_task import _digest

PHASE = "contact_diagnostic"
PARENT_JOB = "6d5ec43f78c1483a843f015e76df2457"
PHYSICAL_PHASE = "contact_physical"
DIAGNOSTIC_AUTHOR = "b18199f3fa5b4ab0a795376f050a123c"
DIAGNOSTIC_GPU = "0b3e4fb83e004a599f8f6d3fb90edf19"
NATIVE_PROOFS = ("9d65b475a8ba4bff99c2525ab41a2bd7", "6498284dcbbc412bb83127c681d27833")


def contact_numerics():
    return dict(schema="contact_task_contact_numerics_v1", impratio=100, cone="pyramidal", noslip_iterations=0,
        modeling_rationale="Explicit anisotropic contact impedance model: tangential-to-normal impedance ratio 100; "
            "unchanged friction coefficients, geometry, solver and motor authority. Diagnostic Native/GPU evidence "
            "motivates adoption, not physical qualification or checkpoint compatibility.")


def derive_bank(parent, impratio, *, parent_job, parent_bank_sha256):
    """Copy all cold sources; change only the first top-level option's impratio.

    The caller authenticates the parent artifact and validates it with the
    ordinary layout factory. No optimization, source capture or dynamics here.
    """
    if (type(impratio) is not int or impratio not in (10, 100) or parent_job != PARENT_JOB
            or not isinstance(parent_bank_sha256, str) or len(parent_bank_sha256) != 64
            or any(c not in "0123456789abcdef" for c in parent_bank_sha256)):
        raise ValueError("Require explicit impratio 10/100 and the pinned sealed parent")
    if (any(key in parent for key in ("contact_variant", "edge_probe", "research_scope"))
            or len(parent["starts"]) != 3
            or [s["family"] for s in parent["starts"]] != ["nominal", "offset", "heldout"]):
        raise ValueError("Require the original full three-start author bank")
    xml = parent["fixture_metadata"]["mjcf_xml"]
    tree = ET.fromstring(xml)
    options = tree.findall("option")
    if (tree.tag != "mujoco" or len(options) != 1 or tree.find(".//option") is not options[0]
            or "impratio" in options[0].attrib or xml.count("<option ") != 1
            or hashlib.sha256(xml.encode()).hexdigest() != parent["model_xml_sha256"]
            or parent["fixture_metadata"]["model_xml_sha256"] != parent["model_xml_sha256"]):
        raise ValueError("Require exact parent XML with absent impratio (effective default 1)")
    # Do not reserialize the parent: every other XML byte is authoritative.
    xml = xml.replace("<option ", "<option impratio='" + str(impratio) + "' ", 1)
    digest = hashlib.sha256(xml.encode()).hexdigest()
    child = deepcopy(parent)
    for key in ("task_qualification", "qualification", "validation", "physical_signature_sha256"):
        child.pop(key, None)
    child.update(model_xml_sha256=digest, physical_qualified=False, training_gate=False)
    child["fixture_metadata"].update(mjcf_xml=xml, model_xml_sha256=digest)
    for task in child["tasks"]:
        task["context"]["model_sha256"] = digest
    child["contact_variant"] = dict(schema="contact_task_impratio_v1", contact_impratio=impratio,
        phase=PHASE, diagnostic_only=True, parent_job=parent_job, parent_bank_sha256=parent_bank_sha256,
        parent_model_xml_sha256=parent["model_xml_sha256"], parent_content_sha256=_digest(parent),
        parent_impratio_attribute_absent=True, parent_effective_impratio=1,
        parent_bank=deepcopy(parent))
    return child


def adopt_bank(diagnostic, references):
    """A new author derivation, never a flag upgrade of diagnostic evidence."""
    variant = preflight(diagnostic)
    if "contact_adoption" in diagnostic or variant["contact_impratio"] != 100:
        raise ValueError("Adoption requires an original impratio100 diagnostic bank")
    if (not isinstance(references, dict) or set(references) != {"author", "gpu", "native"}
            or references["author"].get("job") != DIAGNOSTIC_AUTHOR
            or references["gpu"].get("job") != DIAGNOSTIC_GPU
            or [r.get("job") for r in references["native"]] != list(NATIVE_PROOFS)):
        raise ValueError("Require explicit diagnostic author/GPU/Native adoption lineage")
    child = deepcopy(diagnostic)
    child["contact_variant"].update(diagnostic_only=False, phase=PHYSICAL_PHASE)
    child["contact_adoption"] = dict(schema="contact_task_adoption_v1", references=deepcopy(references),
        diagnostic_bank=deepcopy(diagnostic), contact_numerics=contact_numerics(),
        inherited_qualification=False, fresh_physical_admission_required=True)
    return child


def authored_bank(bank):
    """Detach only the ordinary qualification overlay, not any authored bytes."""
    result = deepcopy(bank)
    if "contact_adoption" in bank and "task_qualification" in bank:
        report = result.pop("task_qualification")
        if (result.pop("physical_signature_sha256", None) != report.get("binding", {}).get("physical_signature_sha256")
                or result.get("training_gate") is not report.get("training_gate")):
            raise ValueError("Adopted qualification overlay mismatch")
        result["training_gate"] = False
    return result


def transfer_bank(parent, *, parent_job, parent_bank_sha256, diagnostic, references):
    """Bounded semantic calibration transfer, never inherited dynamic admission."""
    if (parent.get("layout", {}).get("id") not in ("hand_lateral", "validation_support", layout.LOCAL_HELDOUT)
            or not isinstance(parent_job, str) or len(parent_job) != 32
            or any(c not in "0123456789abcdef" for c in parent_job)):
        raise ValueError("Calibration transfer is confined to declared hand layouts")
    calibration = adopt_bank(diagnostic, references)
    child = derive_bank(parent, 100, parent_job=PARENT_JOB, parent_bank_sha256=parent_bank_sha256)
    child["contact_variant"].update(parent_job=parent_job, diagnostic_only=False, phase=PHYSICAL_PHASE)
    child["contact_adoption"] = dict(schema="contact_task_calibration_transfer_v1",
        references=deepcopy(references), diagnostic_bank=deepcopy(diagnostic),
        calibration_parent=dict(job=parent_job, bank_sha256=parent_bank_sha256,
            calibration_model_xml_sha256=calibration["model_xml_sha256"]),
        contact_numerics=contact_numerics(), inherited_qualification=False,
        fresh_physical_admission_required=True)
    return child


def preflight(bank):
    """Reconstruct the entire authored child, rejecting even unrecognized fields."""
    try:
        variant = bank["contact_variant"]
        if "contact_adoption" in bank:
            adoption = bank["contact_adoption"]
            if adoption.get("schema") == "contact_task_calibration_transfer_v1":
                expected = transfer_bank(variant["parent_bank"], parent_job=variant["parent_job"],
                    parent_bank_sha256=variant["parent_bank_sha256"],
                    diagnostic=adoption["diagnostic_bank"], references=adoption["references"])
            else:
                expected = adopt_bank(adoption["diagnostic_bank"], adoption["references"])
        else:
            expected = derive_bank(variant["parent_bank"], variant["contact_impratio"],
                parent_job=variant["parent_job"], parent_bank_sha256=variant["parent_bank_sha256"])
        if _digest(authored_bank(bank)) != _digest(expected):
            raise ValueError("Contact derivative differs from exact parent reconstruction")
        return variant
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed contact derivative") from exc


def effective_options(bank, native, gpu=None):
    """Read compiled options, including Warp's derived value; never mutate owners."""
    variant = preflight(bank)
    expected = variant["contact_impratio"]
    actual = float(native.opt.impratio)
    if actual != expected:
        raise ValueError("Compiled Native impratio differs from diagnostic XML")
    result = dict(native_impratio=actual, model_xml_sha256=bank["model_xml_sha256"])
    if "contact_adoption" in bank:
        if int(native.opt.cone) != 0 or native.opt.noslip_iterations != 0:
            raise ValueError("Adopted contact numerics require pyramidal cone and noslip0")
        result["contact_numerics"] = contact_numerics()
    if gpu is not None:
        actual = np.asarray(gpu.opt.impratio)
        inverse = np.asarray(gpu.opt._impl.impratio_invsqrt)
        if (actual.size != 1 or not np.all(actual == expected) or inverse.size != 1
                or inverse.dtype.kind != "f"
                or not np.array_equal(inverse, np.full_like(inverse, 1./math.sqrt(expected)))):
            raise ValueError("Converted MJX-Warp impratio/derived option differs from diagnostic XML")
        result.update(gpu_impratio=float(actual.reshape(-1)[0]),
            gpu_impratio_invsqrt=float(inverse.reshape(-1)[0]), gpu_options_verified=True)
    return result


def make_fixture(bank, profile=None):
    """Ordinary parent validation first, then fresh child model/data; six-item ABI."""
    if isinstance(bank, (str, Path)):
        bank = json.loads(Path(bank).read_text())
    variant = preflight(bank)
    parent_model, _, scene, physical, seed, _ = layout.make_fixture(variant["parent_bank"], profile)
    if float(parent_model.opt.impratio) != 1.:
        raise ValueError("Compiled parent impratio must be the absent-attribute default 1")
    metadata = deepcopy(bank["fixture_metadata"])
    backend = layout._backend()
    model = backend.model(metadata["mjcf_xml"])
    effective_options(bank, model)
    return model, backend.data(model), scene, physical, seed.copy(), metadata
