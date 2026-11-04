#!/usr/bin/env python3
"""Three bounded, export-only matched videos. --plan uses no GL or subprocess encoder.

Reuse active_budget's ledger/lifecycle/cleanup, never the halted follow-up account.
Source SHA256 inventories describe actual bytes, including uncommitted sources;
producer_git is only the parent revision, not a claim that HEAD contains this file.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import ModuleType
import uuid

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import active_budget as base

WORKTREE = Path("/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural")
AUTH = ROOT / "configs/macro2_video_export_authorization_v1.json"
RUNS = ROOT / "outputs/macro2-video-export-v1"
RUNTIME = ROOT.with_name("boulder_prototype-stage6") / ".venv/bin/python"
AUTH_ID = "macro2-video-export-v1"
HEAD = "9a3acae3cbb5b8833cbbd3b311262739fdaf6cad"
CASES = dict(frozen_base="4fc9918adf2542ebb42668fceb9ae6a6",
    motor_base="1956778df2aa47d1aebde24d32e75263", longer_5pct="286c7c6989634a148c3fdb01bfe4313c")
ZERO = dict.fromkeys(base.COUNTERS, 0)
DISPLAY = dict(width=1280, height=720, fps=30, scene_only=True, view="rear")
OLD_LEDGERS = {
    ROOT / "outputs/macro2-followup-v1/ledger.sqlite3": "5797551717191edd976d9181ade31761b75e2b823cc391bf132ed65caed79bdd",
    ROOT / "outputs/macro2-active-v2/ledger.sqlite3": "c2f62cf282c527b220223ccc1069d6b0ab257c9ba72c580181f41d7a389f8bd3",
    ROOT / "outputs/macro2/ledger.sqlite3": "02c71cc85527c9546e970766501928642c0ec66ae0552790acf6136b6654828c",
    ROOT.with_name("boulder_prototype-functional-climbing") / "outputs/macro1-autonomous-local-v1/ledger.json":
        "7d71762f7a521e4b002c8b38fd20c3ce452f1e7a2cecc0b29ff17ba90f621185"}
CLEANUP_S = 5.


def source_identity():
    # Parent only. A worker must NEVER spawn Git (or any Python helper).
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, text=True)
    if head != HEAD:
        raise ValueError("Export parent revision changed; review authority first")
    return dict(head=head, source_state="uncommitted_source_export" if dirty else "committed_source_export",
        git_status_porcelain=dirty, sources=base.sources())


def verify_inputs(rules):
    for path, digest in OLD_LEDGERS.items():
        if path != path.resolve() or base.sha(path) != digest:
            raise ValueError("Old ledger bytes changed: " + str(path))
    for case, spec in rules["cases"].items():
        directory = ROOT / "outputs/macro2-followup-v1" / CASES[case]
        for name, digest in spec["hashes"].items():
            path = directory / name
            if path != path.resolve() or base.sha(path) != digest:
                raise ValueError("Frozen input bytes changed: " + str(path))
        request, receipt, result = [json.loads((directory / name).read_text())
            for name in ("request.json", "supervisor.json", "result.json")]
        base.WorkerBudget.verify_request(request, receipt)
        if (request["id"] != CASES[case] or request["output"] != str(directory)
                or request["config"]["dt"] != .002 or receipt["state"] != "succeeded"
                or result.get("complete") is not True or result.get("physical_success") is not True):
            raise ValueError("Input is not the fixed saved 2 ms full-success case")


def export_guards(allowed=(), output=None, video=None):
    from scripts.run_reliability_tests import GuardState, install_guards, guard_entry
    if "mujoco" in sys.modules or "OpenGL.platform" in sys.modules:
        raise RuntimeError("Export guards require fresh dependency imports")
    os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = "egl"
    audit_state = GuardState()
    child_audit(audit_state, allowed, output, video)
    state = install_guards()  # No context creation or native_guard().
    state.violations = audit_state.violations  # Include pre-import I/O violations.
    import mujoco
    originals = [value for name, value in vars(mujoco).items() if name.startswith(("mj_fwd", "mj_inv"))
        or name in ("mj_forward", "mj_forwardSkip", "mj_integratePos", "mj_normalizeQuat", "mj_Euler",
            "mj_RungeKutta", "mj_implicit", "mjd_transitionFD", "mjd_inverseFD", "mjd_stepFD")]
    for module in tuple(sys.modules.values()):
        if isinstance(module, ModuleType) and module.__name__.startswith("mujoco"):
            for name, value in tuple(vars(module).items()):
                if any(value is original for original in originals):
                    guard_entry(module, name, state)
    class NoApplication:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "boulder_v1" or fullname.startswith("boulder_v1."):
                state.deny("actor/application import " + fullname)
    sys.meta_path.insert(0, NoApplication())
    return state


def child_audit(state, allowed, output=None, video=None):
    """Trusted-local fence, including dependency imports and serial tool arguments."""
    def writable(value, dir_fd=None):
        if isinstance(value, int):
            path = Path(f"/proc/self/fd/{value}").resolve()
        else:
            path = Path(os.fsdecode(value))
            if not path.is_absolute() and dir_fd not in (None, -1):
                path = Path(f"/proc/self/fd/{dir_fd}").resolve() / path
            path = path.resolve()
        if output is None or not (path.is_relative_to(output)
                or path in (RUNS / "ledger.sqlite3", RUNS / "ledger.sqlite3-journal")):
            state.deny("write outside export output/account: " + str(path))

    def audit(event, args):
        if event == "subprocess.Popen":
            executable, command = args[:2]
            if (not isinstance(command, (list, tuple)) or not command
                    or executable != command[0] or executable not in allowed
                    or args[3] is not None and args[3].get("MACRO2_ACTIVE_JOB_TOKEN") != os.environ.get("MACRO2_ACTIVE_JOB_TOKEN")):
                state.deny("export subprocess/serial-child limit")
            encode = [executable, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", "1280x720",
                "-pix_fmt", "rgb24", "-r", "30.00", "-i", "-", "-an", "-vcodec", "libx264",
                "-pix_fmt", "yuv420p", "-crf", "10", "-v", "warning", "-threads", "2", str(video)]
            probe = ["/usr/bin/ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,pix_fmt,width,height,avg_frame_rate,"
                "r_frame_rate,nb_read_frames,duration", "-of", "json", str(video)]
            if (video is None or Path(video) != Path(video).resolve() or output != Path(video).parent
                    or list(command) not in ([probe] if executable == "/usr/bin/ffprobe" else
                        [[executable, "-hide_banner", "-encoders"], encode])):
                state.deny("export tool arguments/output")
            for child in psutil.Process().children(recursive=True):
                try:
                    if child.status() != psutil.STATUS_ZOMBIE:
                        state.deny("export subprocess/serial-child limit")
                except psutil.NoSuchProcess:
                    pass
        elif event in ("os.system", "os.fork", "os.forkpty", "os.exec", "os.posix_spawn"):
            state.deny(event)
        elif event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            mode, flags = args[1:3]
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if writing:
                # The open audit event omits dir_fd; require unambiguous write paths.
                if not Path(os.fsdecode(args[0])).is_absolute():
                    state.deny("relative export write")
                writable(args[0])
        elif event in ("os.remove", "os.rmdir", "os.chmod", "os.chown", "os.utime"):
            writable(args[0], args[1] if event in ("os.remove", "os.rmdir") else args[-1])
        elif event == "os.mkdir":
            # WorkerBudget opens the existing account before touching its ledger.
            if output is not None and Path(os.fsdecode(args[0])).is_absolute() and Path(os.fsdecode(args[0])) == RUNS:
                return
            writable(args[0], args[2])
        elif event == "os.truncate":
            writable(args[0])
        elif event in ("os.rename", "os.link"):
            writable(args[0], args[2])
            writable(args[1], args[3])
        elif event == "os.symlink":
            state.deny("export symlink")
        elif event == "sqlite3.connect" and Path(args[0]).resolve() != RUNS / "ledger.sqlite3":
            state.deny("SQLite outside export account")
    sys.addaudithook(audit)
    import psutil


def encoder_path():
    # Unlike get_ffmpeg_exe() discovery, this never runs a -version child.
    import imageio_ffmpeg
    from imageio_ffmpeg._definitions import FNAME_PER_PLATFORM, get_platform
    path = Path(imageio_ffmpeg.__file__).parent / "binaries" / FNAME_PER_PLATFORM[get_platform()]
    if not path.is_file() or path != path.resolve():
        raise ValueError("Canonical bundled imageio FFmpeg required")
    return str(path)


def compute_plan(rules, provenance):
    state = export_guards(output=RUNS)
    import mujoco
    import numpy as np
    from scripts import render_skill_sequence as render
    verify_inputs(rules)
    bounds, fovys, cases = [], [], {}
    for case, spec in rules["cases"].items():
        directory = ROOT / "outputs/macro2-followup-v1" / spec["id"]
        model, arrays, metadata, identity = render.load_recording(directory)
        _, framing = render._camera(mujoco, model, arrays, 1280, 720)
        cursors, indices = render.frame_cursor(arrays["time_s"], 30)
        scratch = mujoco.MjData(model)
        for index in indices:
            render._copy_state(mujoco, model, scratch, arrays, int(index))
        duration = float(arrays["time_s"][-1] - arrays["time_s"][0])
        if metadata["status"] != "SUCCESS" or not math.isclose(duration, spec["duration_s"], abs_tol=1e-8):
            raise ValueError("Saved input duration/outcome mismatch")
        bounds.append(framing)
        fovys.append(float(model.vis.global_.fovy))
        cases[case] = dict(input=str(directory), hashes=spec["hashes"], duration_s=duration,
            frame_count=len(cursors), pose_bounds=framing, input_identity=identity,
            recorded_outcome=metadata["status"], frame_cursor_fidelity_checked=True)
    lo = np.min([b["minimum_world_m"] for b in bounds], axis=0)
    hi = np.max([b["maximum_world_m"] for b in bounds], axis=0)
    half = math.radians(min(fovys) / 2)
    limiting = min(half, math.atan(math.tan(half) * 1280 / 720))
    camera = dict(minimum_world_m=lo.tolist(), maximum_world_m=hi.tolist(),
        lookat_world_m=((lo + hi) / 2).tolist(), distance_m=float(np.linalg.norm((hi - lo) / 2) * 1.12 / math.sin(limiting)),
        azimuth_deg=135., elevation_deg=-8., framing_margin_factor=1.12)
    for case, spec in cases.items():
        checked = render.render_sequence(spec["input"], RUNS / (case + ".mp4"),
            **DISPLAY, check=True, shared_camera=camera)
        if (checked["input_identity"] != spec["input_identity"] or not checked["frame_cursor_fidelity_checked"]
                or checked["frame_count"] != spec["frame_count"] or checked["physics_steps_executed"] != 0
                or any(checked["camera"][k] != v for k, v in camera.items())):
            raise ValueError("Shared-camera static renderer validation failed")
    verify_inputs(rules)
    if state.violations or provenance["sources"] != base.sources():
        raise ValueError("Plan guard violation or source inventory changed")
    return dict(authorization_id=AUTH_ID, authorization_sha256=base.sha(AUTH), provenance=provenance,
        display=DISPLAY, shared_camera=camera, minimum_fovy_deg=min(fovys), cases=cases,
        old_ledgers={str(p): h for p, h in OLD_LEDGERS.items()}, native_steps=0, actor=False, training=False,
        paid_usd=0, physics_certified=False, scope="Display-only saved source successes, not new physics certification")


def verify_plan(supervisor, digest=None):
    path = supervisor.directory / "plan.json"
    if path != path.resolve() or digest is not None and base.sha(path) != digest:
        raise ValueError("Immutable export plan SHA changed")
    plan = json.loads(path.read_text())
    if (plan["authorization_id"] != AUTH_ID or plan["authorization_sha256"] != base.sha(supervisor.authorization)
            or plan["provenance"]["sources"] != base.sources() or plan["provenance"]["head"] != HEAD
            or plan["display"] != DISPLAY or set(plan["cases"]) != set(CASES)
            or any(plan["cases"][c]["hashes"] != supervisor.rules["cases"][c]["hashes"]
                or plan["cases"][c]["input"] != str(ROOT / "outputs/macro2-followup-v1" / CASES[c]) for c in CASES)):
        raise ValueError("Export plan source/authority/input binding changed")
    if plan["encoder"] != encoder_path() or set(plan["executables"]) != {plan["encoder"], "/usr/bin/ffprobe"}:
        raise ValueError("Only bundled imageio FFmpeg and /usr/bin/ffprobe are authorized")
    verify_inputs(supervisor.rules)
    for executable, expected in plan["executables"].items():
        if base.sha(executable) != expected:
            raise ValueError("Pinned encoder/probe bytes changed")
    return plan


def verify_artifacts(job, plan):
    directory, case = Path(job["output"]), job["config"]["case"]
    paths = {"video": directory / (case + ".mp4"), "report": directory / (case + ".json"),
        "first": directory / (case + "_first.png"), "final": directory / (case + "_final.png")}
    for path in paths.values():
        if path != path.resolve() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError("Missing/noncanonical/empty export artifact: " + str(path))
    report = json.loads(paths["report"].read_text())
    if (report.get("physics_steps_executed") != 0 or report.get("physics_certified") is not False
            or report.get("dynamics_replayed") is not False or report.get("forces_recomputed") is not False
            or report.get("check_only") is not False or report.get("scene_only") is not True
            or report.get("view") != DISPLAY["view"] or report.get("resolution") != [1280, 720]
            or report.get("fps") != DISPLAY["fps"] or report.get("frame_cursor_fidelity_checked") is not True
            or report.get("video_alignment", {}).get("verified") is not True
            or report["video_alignment"].get("decoded_frame_count") != plan["cases"][case]["frame_count"]
            or report.get("input_identity") != plan["cases"][case]["input_identity"]
            or report.get("frame_count") != plan["cases"][case]["frame_count"]
            or any(report.get("camera", {}).get(k) != v for k, v in plan["shared_camera"].items())
            or not report.get("shared_camera") or report.get("artifacts") != {k: str(p) for k, p in paths.items()}):
        raise ValueError("Export camera/fidelity/guard evidence missing")
    return {path.name: base.sha(path) for path in paths.values()}


class Supervisor(base.Supervisor):
    def __init__(self, directory=RUNS, authorization=AUTH):
        self.directory, self.authorization = Path(directory).absolute(), Path(authorization).absolute()
        self.rules = r = json.loads(self.authorization.read_text())
        if (r.get("authorization_id") != AUTH_ID or r.get("export_only") is not True
                or r.get("approval", {}).get("option") != "3" or r["approval"].get("response") != "3 matched comparison videos"
                or r.get("starting_commit") != HEAD or r.get("display") != DISPLAY
                or r.get("counters") != ZERO or r.get("retries") != 0
                or any(r.get(k) is not False for k in ("native_authorized", "training_authorized", "actor_authorized", "gpu_physics_authorized"))
                or r.get("cost_usd") != 0 or {c: s["id"] for c, s in r["cases"].items()} != CASES):
            raise ValueError("Wrong export-only approval/authority/cases")
        for key, maximum in dict(jobs=3, videos=3, aggregate_runtime_s=600, per_job_runtime_s=240,
                default_runtime_s=180, max_workers=1, max_encoder_children=1,
                aggregate_cpu_tree_rss_bytes=2 * 1024**3, gpu_vram_bytes=5 * 1024**3).items():
            if type(r.get(key)) is not int or not 0 < r[key] <= maximum:
                raise ValueError("Authorization exceeds hard limit: " + key)
        if type(r.get("gpu_capacity_reserve_bytes")) is not int or r["gpu_capacity_reserve_bytes"] < 1024**3:
            raise ValueError("Require at least 1 GiB GPU free")
        if r.get("unit_test_only") and (not self.directory.resolve().is_relative_to("/tmp/opencode")
                or not self.authorization.resolve().is_relative_to("/tmp/opencode")):
            raise ValueError("Synthetic accounts must stay in /tmp/opencode")
        if not r.get("unit_test_only") and (ROOT != WORKTREE or self.directory != RUNS
                or self.authorization != AUTH or self.directory != self.directory.resolve()
                or self.authorization != self.authorization.resolve() or r["worktree"] != str(WORKTREE)
                or r["runs"] != "outputs/macro2-video-export-v1"):
            raise ValueError("Real grant has one canonical worktree/account")

    def _status(self, db):
        status = super()._status(db)
        status.update(attempts=len(status["jobs"]), spent_counts=ZERO.copy(),
            cumulative_reserved_runtime_s=sum(j["runtime_cap_s"] for j in status["jobs"]))
        return status

    def reserve(self, kind, config, quota, runtime_cap_s=180, *, frozen_sources=None, producer=None):
        if (kind != ("check" if self.rules.get("unit_test_only") else "export")
                or set(config) != {"case", "plan_sha256"} or config["case"] not in CASES
                or not isinstance(config["plan_sha256"], str) or len(config["plan_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in config["plan_sha256"])
                or quota != ZERO or any(type(v) is not int for v in quota.values())):
            raise ValueError("Only fixed export cases with all zero counters are admitted")
        if (type(runtime_cap_s) not in (int, float) or not math.isfinite(runtime_cap_s)
                or not CLEANUP_S + 1 <= runtime_cap_s <= self.rules["per_job_runtime_s"]):
            raise ValueError("Invalid runtime cap including cleanup reserve")
        snapshot = base.sources() if frozen_sources is None else frozen_sources
        if not self.rules.get("unit_test_only"):
            plan = verify_plan(self, config["plan_sha256"])
            if snapshot != plan["provenance"]["sources"] or producer != plan["provenance"]["head"]:
                raise ValueError("Reservation must bind actual plan sources/revision")
        with self.db() as db:
            status = self._status(db)
            pinned = db.execute("SELECT value FROM metadata WHERE key='plan_sha256'").fetchone()
            if pinned and pinned[0] != config["plan_sha256"]:
                raise ValueError("One immutable plan SHA per export account")
            if status["halt_reason"] or any(j["state"] == "uncertain" for j in status["jobs"]):
                raise RuntimeError("Export account halted or unknown exposure")
            if (status["attempts"] >= min(self.rules["jobs"], self.rules["videos"])
                    or any(j["config"]["case"] == config["case"] for j in status["jobs"])):
                raise RuntimeError("Attempt/case already spent; no retries")
            if any(j["state"] not in base.FINAL for j in status["jobs"]):
                raise RuntimeError("One application worker/reservation maximum")
            if (runtime_cap_s > status["remaining_unreserved_runtime_s"]
                    or status["cumulative_reserved_runtime_s"] + runtime_cap_s > self.rules["aggregate_runtime_s"]):
                raise RuntimeError("Aggregate runtime/reservation limit")
            identity = uuid.uuid4().hex
            fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
            job = dict(id=identity, state="reserved", kind=kind, config=config, quota=quota,
                runtime_cap_s=float(runtime_cap_s), fingerprint=fingerprint, sources=snapshot, producer_git=producer,
                output=str(self.directory / identity), authorization_sha256=base.sha(self.authorization),
                charged_runtime_s=0., boot_id=base.boot(), reserved_at_utc=time.time())
            db.execute("INSERT OR IGNORE INTO metadata VALUES('plan_sha256',?)", (config["plan_sha256"],))
            db.execute("INSERT INTO jobs VALUES(?,?)", (identity, json.dumps(job)))
        try:
            Path(job["output"]).mkdir(exist_ok=False)
            base.write(Path(job["output"]) / "request.json", job)
        except BaseException:
            self.cancel(identity)
            raise
        return job

    def close(self, identity, state, *, verified_end=False, details=None):
        details = dict(details or {})
        if state == "succeeded" and not self.rules.get("unit_test_only"):
            try:
                job = self.get(identity)
                directory = Path(job["output"])
                plan = verify_plan(self, job["config"]["plan_sha256"])
                base.WorkerBudget.verify_request(json.loads((directory / "request.json").read_text()), job)
                artifacts = verify_artifacts(job, plan)
                result = json.loads((directory / "result.json").read_text())
                if (result.get("complete") is not True or result.get("case") != job["config"]["case"]
                        or result.get("plan_sha256") != job["config"]["plan_sha256"]
                        or result.get("actual_resources") != ZERO
                        or any(type(v) is not int for v in result["actual_resources"].values())
                        or result.get("artifact_sha256") != artifacts or result.get("guard_violations") != []
                        or result.get("native_steps") != 0 or result.get("paid_usd") != 0
                        or any(result.get(k) is not False for k in ("actor", "training", "physics_certified"))
                        or any(result.get(k) is not True for k in
                            ("recorded_source_success", "sources_unchanged", "old_ledgers_unchanged"))
                        or result.get("provenance") != plan["provenance"]
                        or result.get("shared_camera") != plan["shared_camera"]):
                    raise ValueError("Missing complete zero-physics export receipt/evidence")
                inventory = self.receipt_files(directory)
                if (set(inventory) != {"request.json", "result.json", *artifacts}
                        or {p.name for p in directory.iterdir()} - {"worker.log"} != set(inventory)
                        or details.get("files", inventory) != inventory
                        or any(not isinstance(v, str) for v in inventory.values())
                        or any(p != p.resolve() for p in directory.iterdir())):
                    raise ValueError("Export artifact inventory changed or contains unexpected files")
                details["files"] = inventory
            except Exception as exc:
                state = "failed"
                details["reason"] = f"Export success evidence unavailable: {type(exc).__name__}: {exc}"
        if state in ("failed", "uncertain") and not self.rules.get("unit_test_only"):
            details["hard_limit"] = True
            inventory = self.receipt_files(Path(self.get(identity)["output"]))
            if "files" in details and details["files"] != inventory:
                details["sealed_files"] = details["files"]
            details["files"] = inventory
        return super().close(identity, state, verified_end=verified_end, details=details)

    def watcher_command(self, identity):
        return [sys.executable, "-B", str(Path(__file__).resolve()), "--watch", identity,
            "--directory", str(self.directory), "--authorization", str(self.authorization)]

    def execute(self, job, command):
        if not self.rules.get("unit_test_only"):
            if command != [str(RUNTIME), "-B", str(Path(__file__).resolve()), "--worker", str(Path(job["output"]) / "request.json")]:
                raise ValueError("Only the export worker command is authorized")
            verify_plan(self, job["config"]["plan_sha256"])
            if base.sources() != job["sources"]:
                raise ValueError("Parent source inventory changed")
        return super().execute(job, command)

    def receipt_files(self, directory):
        files = {}
        for path in directory.iterdir():
            if path.is_file() and path.name != "worker.log":
                try:
                    files[path.name] = base.sha(path)
                except OSError as exc:
                    files[path.name] = dict(error=f"{type(exc).__name__}: {exc}")
        return files

    def cleanup(self, job):
        import psutil
        clean = super().cleanup(job)
        # Base execute reaps the guardian too. Stop its token-free query helper
        # here so verified cleanup cannot overlook an orphaned nvidia-smi.
        guardian = job.get("watchdog_pid")
        if guardian and guardian != os.getpid():
            try:
                def group_members():
                    found = []
                    for p in psutil.process_iter():
                        try:
                            if os.getpgid(p.pid) == guardian and p.status() != psutil.STATUS_ZOMBIE:
                                found.append(p)
                        except (ProcessLookupError, psutil.NoSuchProcess):
                            pass
                    return found
                try:
                    if base.process_start(guardian) != job["watchdog_start"]:
                        return False
                except FileNotFoundError:
                    pass  # The leader may be gone while its token-free helper remains.
                processes = group_members()
                try:
                    os.killpg(guardian, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                psutil.wait_procs(processes, timeout=.4)
                processes = group_members()
                try:
                    os.killpg(guardian, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _, remaining = psutil.wait_procs(processes, timeout=1.)
                clean = clean and not remaining and not group_members()
            except (OSError, psutil.Error):
                clean = False
        return clean

    def usage(self, job):
        import psutil
        def live_children(process, recursive=False):
            try:
                children = process.children(recursive=recursive)
            except psutil.NoSuchProcess:
                return []
            live = []
            for child in children:
                try:
                    if child.status() != psutil.STATUS_ZOMBIE:
                        live.append(child)
                except psutil.NoSuchProcess:
                    pass
            return live
        owner = psutil.Process(job["owner_pid"])
        candidates = [owner, *live_children(owner, recursive=True), *self.members(job)]
        processes = {}
        for process in candidates:
            try:
                if process.status() != psutil.STATUS_ZOMBIE:
                    processes[process.pid] = process
            except psutil.NoSuchProcess:
                pass
        app = self.members(job)
        if len(app) > 2 or (job.get("pid") in processes and len(live_children(processes[job["pid"]], recursive=True)) > 1):
            raise RuntimeError("Application worker plus encoder/probe process cap")
        children = live_children(owner)
        if any(p.pid not in (job.get("pid"), job.get("watchdog_pid"), os.getpid()) for p in children):
            raise RuntimeError("Launcher helper process cap")
        helpers = []
        for process in live_children(psutil.Process(), recursive=True):
            try:
                helpers.append(Path(process.exe()).name)
            except psutil.NoSuchProcess:
                pass
        if len(helpers) > 1 or any(name != "nvidia-smi" for name in helpers):
            raise RuntimeError("Watchdog helper process cap")
        rss = 0
        for process in processes.values():
            try:
                rss += process.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        if rss > self.rules["aggregate_cpu_tree_rss_bytes"]:
            raise RuntimeError("Aggregate CPU tree RSS hard limit")
        return rss

    def graphics(self, job):
        executable = shutil.which("nvidia-smi")
        if executable is None:
            raise RuntimeError("GPU accounting unavailable")
        env = dict(os.environ)
        env.pop("MACRO2_ACTIVE_JOB_TOKEN", None)
        peak = 0
        with subprocess.Popen([executable, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as query:
            try:
                deadline = time.monotonic() + 2.
                while True:
                    peak = max(peak, self.usage(job))  # Includes nvidia-smi, without an application token.
                    try:
                        output, _ = query.communicate(timeout=.03)
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() >= deadline:
                            raise RuntimeError("GPU accounting timeout")
                rows = [[int(v.strip()) * 1024**2 for v in line.split(",")]
                    for line in output.splitlines() if line.strip()]
                if query.returncode or not rows or any(len(r) != 2 or not 0 <= r[0] <= r[1] for r in rows):
                    raise RuntimeError("GPU accounting invalid")
                used, total = sum(r[0] for r in rows), sum(r[1] for r in rows)
                if used > self.rules["gpu_vram_bytes"] or any(t - u < self.rules["gpu_capacity_reserve_bytes"] for u, t in rows):
                    raise RuntimeError("Total GPU VRAM/free-capacity hard limit")
                return used, total, peak
            finally:
                if query.poll() is None:
                    query.kill()
                    query.wait(timeout=1.)

    def watch(self, identity):
        while True:
            job = self.get(identity)
            if job["state"] in base.FINAL:
                return
            reason, rss, used, total = None, 0, 0, 0
            try:
                if job["boot_id"] != base.boot() or not base.alive(job["owner_pid"], job["owner_start"]):
                    raise RuntimeError("Supervisor died; fail closed")
                if base.clock() - job["started_clock"] >= job["runtime_cap_s"] - CLEANUP_S:
                    raise RuntimeError("Runtime deadline including cleanup reserve")
                rss = self.usage(job)
                if not self.rules.get("unit_test_only"):
                    used, total, peak = self.graphics(job)
                    rss = max(rss, peak)
            except BaseException as exc:
                reason = f"Export watchdog: {type(exc).__name__}: {exc}"
            with self.db() as db:
                current = json.loads(db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()[0])
                current.update(watchdog_pid=os.getpid(), watchdog_start=base.process_start(os.getpid()),
                    watchdog_ready=reason is None, watch_verified_clock=base.clock(),
                    peak_total_rss_bytes=max(rss, current.get("peak_total_rss_bytes", 0)),
                    peak_device_vram_bytes=max(used, current.get("peak_device_vram_bytes", 0)), gpu_total_bytes=total)
                if reason:
                    current.update(watchdog_stop=reason, hard_limit=True)
                    db.execute("INSERT OR REPLACE INTO metadata VALUES('halt',?)", (reason,))
                self._put(db, current)
            if reason:
                clean = self.cleanup(current)
                if not base.alive(job["owner_pid"], job["owner_start"]):
                    self.close(identity, "failed", verified_end=clean, details=dict(reason=reason, hard_limit=True))
                return
            time.sleep(.1)


def prove_worker(job, supervisor):
    budget = base.WorkerBudget(job, supervisor)  # Parent-death signal + exact request/source proof ONLY.
    live = supervisor.get(job["id"])
    if (not base.alive(live.get("watchdog_pid", -1), live.get("watchdog_start", -1))
            or not live.get("watchdog_ready") or live.get("watchdog_stop")
            or base.clock() - live.get("watch_verified_clock", -math.inf) > 3.
            or base.clock() - live["started_clock"] >= job["runtime_cap_s"] - CLEANUP_S):
        raise RuntimeError("Live verified watchdog/startup proof missing before GL")
    return budget


def worker(request):
    supervisor = Supervisor()
    request = Path(request).absolute()
    job = json.loads(request.read_text())
    if request != Path(job["output"]) / "request.json" or request.parent != RUNS / job["id"]:
        raise ValueError("Noncanonical export worker request")
    budget = prove_worker(job, supervisor)
    if job["kind"] != "export" or job["quota"] != ZERO or set(job["config"]) != {"case", "plan_sha256"} or job["config"]["case"] not in CASES:
        raise ValueError("Invalid export worker admission")
    case = job["config"]["case"]
    try:
        allowed = []
        state = export_guards(allowed, request.parent, request.parent / (case + ".mp4"))
        plan = verify_plan(supervisor, job["config"]["plan_sha256"])
        allowed.extend(plan["executables"])
        from scripts import render_skill_sequence as render
        import inspect
        if "shared_camera" not in inspect.signature(render.render_sequence).parameters:
            raise ValueError("Renderer shared_camera support must be reviewed before export")
        os.environ["IMAGEIO_FFMPEG_EXE"] = plan["encoder"]
        render.render_sequence(plan["cases"][case]["input"], request.parent / (case + ".mp4"),
            **DISPLAY, shared_camera=plan["shared_camera"])
        if state.violations:
            raise ValueError("Export guard violation")
        artifacts = verify_artifacts(job, plan)
        verify_plan(supervisor, job["config"]["plan_sha256"])
        base.write(request.parent / "result.json", dict(complete=True, case=case, plan_sha256=job["config"]["plan_sha256"],
            actual_resources=budget.actual, native_steps=0, actor=False, training=False, paid_usd=0,
            physics_certified=False, provenance=plan["provenance"], shared_camera=plan["shared_camera"],
            scope=plan["scope"], recorded_source_success=True, sources_unchanged=True, old_ledgers_unchanged=True,
            artifact_sha256=artifacts, guard_violations=state.violations))
        return 0
    except BaseException as exc:
        base.write(request.parent / "failure.json", dict(complete=False, error=f"{type(exc).__name__}: {exc}",
            actual_resources=budget.actual, native_steps=0, actor=False, training=False, paid_usd=0))
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--status", action="store_true")
    modes.add_argument("--case", choices=CASES)
    modes.add_argument("--all", action="store_true")
    modes.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    modes.add_argument("--watch", help=argparse.SUPPRESS)
    parser.add_argument("--runtime-cap-s", type=float, default=180)
    parser.add_argument("--directory", type=Path, default=RUNS, help=argparse.SUPPRESS)
    parser.add_argument("--authorization", type=Path, default=AUTH, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.watch:
        Supervisor(args.directory, args.authorization).watch(args.watch)
        return 0
    if args.directory != RUNS or args.authorization != AUTH:
        parser.error("Alternate accounts are for synthetic watchdog tests only")
    if args.worker:
        return worker(args.worker)
    supervisor = Supervisor()
    if args.status:
        print(json.dumps(supervisor.status(), indent=2))
        return 0
    if Path(sys.executable).absolute() != RUNTIME:
        raise ValueError("Use canonical Stage6 Python: " + str(RUNTIME))
    provenance = source_identity()
    if not (RUNS / "plan.json").exists():
        if not args.plan:
            parser.error("Create/review the immutable --plan first; rendering never bypasses it")
        plan = compute_plan(supervisor.rules, provenance)
        encoder = encoder_path()
        plan.update(encoder=encoder, executables={p: base.sha(p) for p in (encoder, "/usr/bin/ffprobe")})
        RUNS.mkdir(exist_ok=True)
        base.write(RUNS / "plan.json", plan)
    plan = verify_plan(supervisor)
    if provenance != plan["provenance"]:
        raise ValueError("Plan worktree provenance changed; never reset an existing plan")
    if args.plan:
        print(json.dumps(plan, indent=2))
        return 0
    # Static signature check before spending an attempt; no application import in the parent.
    import ast
    tree = ast.parse((ROOT / "scripts/render_skill_sequence.py").read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "render_sequence")
    if "shared_camera" not in [a.arg for a in function.args.kwonlyargs]:
        raise ValueError("Renderer needs reviewed shared_camera keyword before dispatch")
    for case in CASES if args.all else (args.case,):
        if source_identity() != provenance:
            raise ValueError("Parent provenance changed before launch")
        job = supervisor.reserve("export", dict(case=case, plan_sha256=base.sha(RUNS / "plan.json")), ZERO,
            args.runtime_cap_s, frozen_sources=provenance["sources"], producer=provenance["head"])
        result = supervisor.execute(job, [str(RUNTIME), "-B", str(Path(__file__).resolve()),
            "--worker", str(Path(job["output"]) / "request.json")])
        print(json.dumps({k: result[k] for k in ("id", "state", "charged_runtime_s", "output", "details")}, indent=2))
        if result["state"] != "succeeded":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
