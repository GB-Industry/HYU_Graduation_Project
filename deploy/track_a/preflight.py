#!/usr/bin/env python3
"""Operator-invoked remote smoke checks; --metadata-only never loads CUDA."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys


DRIVER_FLOOR = {"cuda12": (575, 57, 8), "cuda13": (580, 95, 5)}
SM_FLOOR = (7, 5)  # Both selected cuDNN builds support Turing or newer.
GPU_UUID = re.compile(r"GPU-[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}\Z", re.I)


def check_metadata(variant):
    if sys.version_info[:2] != (3, 12) or (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise ValueError("Require Linux x86_64 and CPython 3.12")
    lock = Path(__file__).with_name(f"requirements-{variant}.lock")
    for line in lock.read_text().splitlines():
        if line and not line.startswith("#"):
            name, expected = line.split("==", 1)
            name = name.split("[", 1)[0]
            actual = importlib.metadata.version(name)
            if actual != expected:
                raise ValueError(f"{name}: expected {expected}; found {actual}")
    other = "cuda12" if variant == "cuda13" else "cuda13"
    for kind in ("pjrt", "plugin"):
        try:
            importlib.metadata.version(f"jax-{other}-{kind}")
        except importlib.metadata.PackageNotFoundError:
            continue
        raise ValueError(f"Both CUDA variants are installed; construct a fresh venv for {variant}")


def check_gpu(variant, uuid, run_root):
    if not GPU_UUID.fullmatch(uuid):
        raise ValueError("Use a full non-MIG NVIDIA GPU UUID")
    for name in ("LD_LIBRARY_PATH", "JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "CUDA_FORCE_PTX_JIT"):
        if os.environ.get(name):
            raise ValueError(f"Unset {name} for the wheel-based GPU smoke check")
    query = ["nvidia-smi", "-i", uuid, "--format=csv,noheader,nounits"]
    fields = subprocess.check_output(query + ["--query-gpu=uuid,name,driver_version,compute_cap,memory.free,temperature.gpu"],
                                     text=True, timeout=15).strip().split(",")
    found, name, driver, sm, free, temperature = (field.strip() for field in fields)
    driver = tuple(map(int, driver.split(".")))
    sm = tuple(map(int, sm.split(".")))
    if found != uuid or driver < DRIVER_FLOOR[variant] or sm < SM_FLOOR:
        raise ValueError(f"Unsupported GPU/driver: {found} {name}, driver {driver}, SM {sm}")
    if int(free) < 8192 or int(temperature) >= 83 or shutil.disk_usage(run_root).free < 10 * 2**30:
        raise ValueError("Smoke check requires >=8 GiB free VRAM, <83 C, and >=10 GiB free run storage")
    active = subprocess.check_output(query + ["--query-compute-apps=pid"], text=True, timeout=15).strip()
    if active:
        raise ValueError("Selected device is already running compute or visibility cannot be established")

    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    import jax
    import jax.numpy as jnp
    import mujoco_warp
    import warp as wp

    @wp.kernel
    def increment(x: wp.array(dtype=wp.int32)):
        x[0] += 1

    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise ValueError(f"Expected exactly one JAX CUDA device, found {devices}")
    value = jax.jit(lambda x: x + 1)(jnp.array(1)).block_until_ready()
    wp.init()
    warp_devices = wp.get_cuda_devices()
    if len(warp_devices) != 1:
        raise ValueError(f"Expected exactly one Warp CUDA device, found {warp_devices}")
    output = wp.zeros(1, dtype=wp.int32, device=warp_devices[0])
    wp.launch(increment, dim=1, inputs=[output], device=warp_devices[0])
    if int(value) != 2 or output.numpy().item() != 1:
        raise ValueError("JAX/Warp smoke result mismatch")
    print(f"GPU smoke passed: {found} {name}, driver={driver}, sm={sm}; {mujoco_warp.__name__} imported")


def check_render(backend):
    os.environ.update(MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend)
    import imageio_ffmpeg
    import mujoco

    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="sphere" size=".1"/></worldbody></mujoco>')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=32, width=32) as renderer:
        renderer.update_scene(data)
        if renderer.render().shape != (32, 32, 3):
            raise ValueError("Unexpected MuJoCo render shape")
    print(f"Render smoke passed: {backend}, ffmpeg={imageio_ffmpeg.get_ffmpeg_version()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=DRIVER_FLOOR)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--metadata-only", action="store_true")
    modes.add_argument("--gpu", metavar="GPU-UUID")
    modes.add_argument("--render", choices=("egl", "osmesa"))
    parser.add_argument("--run-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        check_metadata(args.variant)
        if args.gpu:
            check_gpu(args.variant, args.gpu, args.run_root)
        if args.render:
            check_render(args.render)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Track A preflight failed: {error}\n")
    print(f"Track A {args.variant} dependency metadata matches lock")


if __name__ == "__main__":
    main()
