"""Explicit installation and offline verification for the WaveParse runtime.

Only setup performs network access. It never modifies the calling environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import fcntl

MINIMUM_FREE_BYTES = 20_000_000_000


def assert_storage_write(directory: Path, write_bytes: int = 0) -> int:
    """Check actual available space for this write, without future reservations."""
    if type(write_bytes) is not int or write_bytes < 0:
        raise ValueError("Imminent write bytes must be a non-negative integer.")
    volume = directory
    while not volume.exists():
        volume = volume.parent
    stat = os.statvfs(volume)
    block = stat.f_frsize or stat.f_bsize
    if block <= 0:
        raise RuntimeError("Invalid filesystem allocation block size.")
    allocated = ((write_bytes + block - 1) // block) * block
    available = shutil.disk_usage(volume).free
    if available < MINIMUM_FREE_BYTES + allocated:
        raise RuntimeError(f"Storage write paused: {available} bytes available; preserve at least {MINIMUM_FREE_BYTES} free bytes after the next {allocated}-byte write. Existing files remain available for recovery.")
    return available


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def host_target() -> str:
    system = {"Darwin": "darwin", "Linux": "linux"}.get(platform.system(), "unsupported")
    machine = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "x64", "AMD64": "x64"}.get(platform.machine(), platform.machine())
    return f"{system}-{machine}"


def default_directory(manifest: dict) -> Path:
    base = Path.home() / "Library/Caches" if sys.platform == "darwin" else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "ecg-waveparse" / manifest["runtimeId"] / host_target()


def run(command: list[str], *, storage_directory: Path | None = None, **kwargs) -> None:
    directory = storage_directory or Path.cwd()
    assert_storage_write(directory)
    subprocess.run(command, check=True, stdout=sys.stderr, stderr=sys.stderr, **kwargs)
    assert_storage_write(directory)


def verify_toolchain(manifest: dict) -> None:
    if platform.python_version() != manifest["python"]:
        raise RuntimeError(f"CPython {manifest['python']} required; found {platform.python_version()}.")
    if platform.python_implementation() != "CPython":
        raise RuntimeError("CPython is required.")
    node = os.environ.get("WAVEPARSE_NODE") or shutil.which("node")
    if not node:
        raise RuntimeError(f"Node.js {manifest['node']} is required.")
    version = subprocess.check_output([node, "--version"], text=True).strip()
    if version != "v" + manifest["node"]:
        raise RuntimeError(f"Node.js {manifest['node']} required; found {version}.")
    if host_target() not in manifest["platforms"]:
        raise RuntimeError(f"Unsupported runtime target {host_target()}; supported: {', '.join(manifest['platforms'])}.")


def download(url: str, destination: Path, expected_hash: str | None = None) -> None:
    if destination.is_file() and expected_hash and digest(destination) == expected_hash:
        return
    if not url.startswith("https://"):
        raise RuntimeError("Runtime downloads require HTTPS.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    assert_storage_write(destination.parent)
    request = urllib.request.Request(url, headers={"User-Agent": "ecg-waveparse-runtime-setup"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
        if not response.geturl().startswith("https://"):
            raise RuntimeError("Insecure download redirect refused.")
        while chunk := response.read(64 << 10):
            assert_storage_write(partial.parent, len(chunk))
            output.write(chunk)
    if expected_hash and digest(partial) != expected_hash:
        raise RuntimeError(f"Checksum mismatch for {destination.name}; file not activated.")
    partial.replace(destination)


def verify_dependencies(python: Path, requirements: Path, resources: Path, device: str) -> str:
    probe = r'''
import importlib.metadata as m, json, os, platform, re, sys
from pathlib import Path
expected = {}
for line in Path(sys.argv[1]).read_text().splitlines():
    match = re.match(r"([A-Za-z0-9_.-]+)==([^\s;]+)", line)
    if match: expected[re.sub(r"[-_.]+", "-", match[1]).lower()] = match[2]
actual = {re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower(): d.version for d in m.distributions()}
if actual != expected: raise RuntimeError("Installed Python distributions differ from the locked runtime: " + str({k:(expected.get(k),actual.get(k)) for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)}))
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
import onnxruntime as ort
ort.disable_telemetry_events()
import torch, cv2, numpy, scipy, pandas, rapidocr
sys.path.insert(0, sys.argv[2])
from ecg_pipeline.cleanroom.grid_rectifier_v5 import WaveParseGridRectifierV5
from ecg_pipeline.cleanroom.grid_aligner_v10 import WaveParseGridAlignerV10
from ecg_pipeline.cleanroom.gridformer_v7 import WaveParseGridFormerV7
from ecg_pipeline.cleanroom.pipeline import WaveParseCleanRoomDigitizer
from ecg_pipeline.native_grid_digitizer import trace_path
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
figure = plt.figure(figsize=(1, 1))
figure.canvas.draw()
plt.close(figure)
if "matplotlib.backends._macosx" in sys.modules: raise RuntimeError("GUI plotting backend loaded in local runtime")
requested = sys.argv[3]
mps_available = bool(torch.backends.mps.is_available())
if requested == "mps" and not mps_available: raise RuntimeError("MPS is unavailable")
is_darwin_arm64 = platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64")
resolved_device = "mps" if (requested == "mps" or (requested == "auto" and is_darwin_arm64 and mps_available)) else "cpu"
if platform.python_version() != "3.12.9": raise RuntimeError("Wrong inference Python version")
print(json.dumps({"rapidocrRoot": str(Path(rapidocr.__file__).parent), "plottingBackend": matplotlib.get_backend(), "resolvedDevice": resolved_device}))
'''
    response = subprocess.check_output([str(python), "-c", probe, str(requirements), str(resources), device], text=True, timeout=300, env={**os.environ, "PYTHONNOUSERSITE": "1", "MPLBACKEND": "Agg"})
    result = json.loads(response)
    if result["plottingBackend"].lower() != "agg":
        raise RuntimeError("Local runtime requires the non-interactive Agg plotting backend.")
    manifest = json.loads((resources / "config/waveparse-runtime.json").read_text())
    for model in manifest["ocrModels"]:
        file = Path(result["rapidocrRoot"]) / model["path"].removeprefix("rapidocr/")
        if not file.is_file() or digest(file) != model["sha256"]:
            raise RuntimeError(f"OCR model integrity mismatch: {model['path']}")
    subprocess.run([str(python), "-m", "pip", "check"], check=True, capture_output=True, text=True, timeout=60)
    return str(result["resolvedDevice"])


def models_for_quality(manifest: dict, quality: str) -> list[dict]:
    if quality not in ("fast", "flagship"):
        raise RuntimeError("quality must be fast or flagship.")
    cleanroom_models = list(manifest.get("cleanroomModels") or [])
    if not cleanroom_models:
        raise RuntimeError("Runtime manifest contains no clean-room MIT models.")
    if quality == "fast":
        return cleanroom_models
    optional_models = [
        m for m in (manifest.get("optionalModels") or [])
        if m.get("quality") == "flagship" or "flagship" in (m.get("qualities") or [])
    ]
    if not optional_models:
        raise RuntimeError("Runtime manifest contains no optional flagship MIT models.")
    return cleanroom_models + optional_models


def doctor(directory: Path, resources: Path, manifest: dict, device: str, quality: str = "fast", *, require_receipt: bool = True) -> dict:
    assert_storage_write(directory)
    verify_toolchain(manifest)
    if device not in ("auto", "cpu", "mps") or (device == "mps" and host_target() != "darwin-arm64"):
        raise RuntimeError("The requested device is unsupported.")
    expected_manifest = digest(resources / "config/waveparse-runtime.json")
    if require_receipt:
        receipt = json.loads((directory / "installed.json").read_text())
        if receipt.get("manifestSha256") != expected_manifest or receipt.get("target") != host_target():
            raise RuntimeError("Installed runtime belongs to a different manifest or platform; run setup for this release.")
    required_models = models_for_quality(manifest, quality)
    optional_paths = {m["path"] for m in (manifest.get("optionalModels") or [])}
    engine = directory / "engine"
    for model in required_models:
        file = engine / model["path"]
        if not file.is_file() or file.is_symlink() or digest(file) != model["sha256"]:
            if model["path"] in optional_paths:
                raise RuntimeError(
                    f"Optional flagship MIT model missing or invalid: {model['path']}. "
                    "Run 'ecg-waveparse setup --quality flagship' to install it."
                )
            raise RuntimeError(f"Clean-room MIT model integrity mismatch: {model['path']}")
    requirement = resources / manifest["platforms"][host_target()]["requirements"]
    if digest(requirement) != manifest["platforms"][host_target()]["requirementsSha256"]:
        raise RuntimeError("Packaged requirements lock was modified.")
    resolved_device = verify_dependencies(engine / ".venv/bin/python", requirement, resources, device)
    return {
        "ok": True,
        "target": host_target(),
        "runtimeDir": str(directory),
        "manifestSha256": expected_manifest,
        "device": resolved_device,
        "requestedDevice": device,
        "quality": quality,
        "plottingBackend": "Agg",
    }


def setup(directory: Path, resources: Path, manifest: dict, device: str, quality: str = "fast") -> dict:
    assert_storage_write(directory)
    verify_toolchain(manifest)
    required_models = models_for_quality(manifest, quality)
    directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock_path = directory.with_name(directory.name + ".setup.lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (directory / "installed.json").exists():
            expected_manifest = digest(resources / "config/waveparse-runtime.json")
            receipt = json.loads((directory / "installed.json").read_text())
            if receipt.get("manifestSha256") != expected_manifest or receipt.get("target") != host_target():
                raise RuntimeError("Installed runtime belongs to a different manifest or platform; choose a new --runtime-dir or reinstall.")
            engine = directory / "engine"
            for model in required_models:
                download(model["url"], engine / model["path"], model["sha256"])
            return doctor(directory, resources, manifest, device, quality)
        if directory.exists():
            raise RuntimeError("An incomplete runtime exists at the destination. Choose a new --runtime-dir; existing files were preserved.")
        stage = directory.with_name(directory.name + ".partial")
        stage.mkdir(mode=0o700, exist_ok=True)
        assert_storage_write(stage)
        engine = stage / "engine"
        engine.mkdir(exist_ok=True)
        for model in required_models:
            download(model["url"], engine / model["path"], model["sha256"])
        python = engine / ".venv/bin/python"
        if not python.exists():
            run([sys.executable, "-m", "venv", str(engine / ".venv")], storage_directory=engine)
        bootstrap = resources / "requirements-runtime-bootstrap.txt"
        if digest(bootstrap) != manifest["bootstrapSha256"]:
            raise RuntimeError("Packaged bootstrap lock was modified.")
        run([str(python), "-m", "pip", "install", "--disable-pip-version-check", "--require-hashes", "--no-deps", "-r", str(bootstrap)], storage_directory=engine)
        requirements = resources / manifest["platforms"][host_target()]["requirements"]
        if digest(requirements) != manifest["platforms"][host_target()]["requirementsSha256"]:
            raise RuntimeError("Packaged runtime lock was modified.")
        run([str(python), "-m", "pip", "install", "--disable-pip-version-check", "--require-hashes", "--no-deps", "--only-binary=:all:", "--no-binary=antlr4-python3-runtime", "--no-build-isolation", "-r", str(requirements)], storage_directory=engine)
        doctor(stage, resources, manifest, device, quality, require_receipt=False)
        # Relocate text entry points before atomic activation. Interpreter
        # symlinks continue to point to the user-provided base Python.
        for script in (engine / ".venv/bin").iterdir():
            if script.is_symlink() or not script.is_file():
                continue
            data = script.read_bytes()
            if b"\0" not in data:
                rewritten = data.replace(str(stage).encode(), str(directory).encode())
                assert_storage_write(script.parent, len(rewritten))
                script.write_bytes(rewritten)
        receipt = json.dumps({"manifestSha256": digest(resources / "config/waveparse-runtime.json"), "target": host_target()})
        assert_storage_write(stage, len(receipt.encode()))
        (stage / "installed.json").write_text(receipt)
        stage.rename(directory)
        return doctor(directory, resources, manifest, device, quality)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explicit runtime setup and offline verification for ECG WaveParse")
    parser.add_argument("operation", choices=["setup", "doctor"])
    parser.add_argument("--resource-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--runtime-dir", type=Path)
    parser.add_argument("--workspace-dir", type=Path)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    parser.add_argument("--quality", default="fast", choices=["fast", "flagship"])
    args = parser.parse_args()
    resources = args.resource_root.resolve()
    manifest = json.loads((resources / "config/waveparse-runtime.json").read_text())
    directory = (args.runtime_dir or default_directory(manifest)).resolve()
    operation = setup if args.operation == "setup" else doctor
    result = operation(directory, resources, manifest, args.device, args.quality)
    if args.workspace_dir:
        args.workspace_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        assert_storage_write(args.workspace_dir, len(b"waveparse"))
        with tempfile.TemporaryFile(dir=args.workspace_dir) as probe:
            assert_storage_write(args.workspace_dir, len(b"waveparse"))
            probe.write(b"waveparse"); probe.flush(); os.fsync(probe.fileno())
    print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"ok": False, "error": str(error)}), file=sys.stderr)
        sys.exit(1)
