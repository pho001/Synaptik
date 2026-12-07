#!/usr/bin/env python3
"""Build-time preparation only; generated resources have no Python dependency.

Requires Python 3.12+, CMake 3.26+, a C/C++ toolchain (Xcode CLT on macOS),
and a native build generator. Only the runtime/bridge target is built; the
compiler and linker are unmodified native executables from the pinned wheel.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile


RESOURCE_PATH = Path("io/github/pho001/synaptik/iree/internal/native")
NATIVE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(record, cache):
    destination = cache / record["sha256"]
    if destination.is_file() and digest(destination) == record["sha256"]:
        return destination
    request = urllib.request.Request(record["url"], headers={"User-Agent": "Synaptik-IREE-build"})
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temporary:
        path = Path(temporary.name)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                shutil.copyfileobj(response, temporary)
            temporary.flush()
            if digest(path) != record["sha256"]:
                raise RuntimeError("SHA-256 mismatch: " + record["url"])
            os.replace(path, destination)
        finally:
            path.unlink(missing_ok=True)
    return destination


def extract_source(record, cache, sources):
    archive = download(record, cache)
    destination = sources / record["sha256"]
    marker = destination / ".synaptik-extracted"
    if marker.is_file() and marker.read_text() == record["sha256"]:
        return destination
    with tempfile.TemporaryDirectory(dir=sources) as directory:
        temporary = Path(directory)
        with tarfile.open(archive, "r:gz") as source:
            source.extractall(temporary, filter="data")
        roots = list(temporary.iterdir())
        if len(roots) != 1 or not roots[0].is_dir():
            raise RuntimeError("Expected one archive root: " + record["url"])
        if destination.exists():
            shutil.rmtree(destination)
        roots[0].rename(destination)
    marker.write_text(record["sha256"])
    return destination


def native_host():
    system = {"Darwin": "macos", "Linux": "linux"}.get(platform.system())
    arch = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "x86_64", "amd64": "x86_64"}.get(platform.machine().lower())
    host = f"{system}-{arch}"
    if host not in ("macos-arm64", "linux-arm64", "linux-x86_64"):
        raise RuntimeError("No pinned native IREE compiler for " + host)
    return host


def copy_notices(source, destination):
    for path in sorted(source.rglob("*")):
        if path.is_file() and path.name.lower().split(".")[0] in ("license", "notice", "copying"):
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def prepare(cache, output):
    lock_path = NATIVE / "toolchain.lock.json"
    lock = json.loads(lock_path.read_text())
    if lock["schema_version"] != 1:
        raise RuntimeError("Unsupported IREE lock schema")
    host = native_host()
    cache.mkdir(parents=True, exist_ok=True)
    downloads = cache / "downloads"
    sources = cache / "sources"
    downloads.mkdir(exist_ok=True)
    sources.mkdir(exist_ok=True)
    source = extract_source(lock["source"], downloads, sources)
    # This build enables only local-task and (on macOS) Metal. Neither needs
    # LLVM, SPIRV-Cross, Vulkan, HIP, tests or tracing sources; flatcc is the
    # complete external runtime source closure for this configuration.
    for submodule in lock["runtime_submodules"]:
        dependency = extract_source(submodule, downloads, sources)
        target = source / submodule["path"]
        marker = target / ".synaptik-submodule"
        if not marker.is_file() or marker.read_text() != submodule["sha256"]:
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(dependency, target)
            marker.write_text(submodule["sha256"])

    build = cache / "runtime-build" / host
    configuration = ["-DCMAKE_BUILD_TYPE=Release", "-DSYNAPTIK_IREE_SOURCE_DIR=" + str(source)]
    if host.startswith("macos-"):
        configuration += ["-DCMAKE_OSX_DEPLOYMENT_TARGET=13.0", "-DCMAKE_OSX_ARCHITECTURES=arm64"]
    subprocess.run(["cmake", "-S", str(NATIVE), "-B", str(build), *configuration], check=True)
    subprocess.run(["cmake", "--build", str(build), "--target", "synaptik_iree", "--config", "Release", "--parallel"], check=True)

    extension = ".dylib" if host.startswith("macos-") else ".so"
    runtime_name = "libsynaptik_iree" + extension
    library_name = "libIREECompiler" + extension
    wheel_record = lock["compiler_wheels"][host]
    wheel = download(wheel_record, downloads)
    parent = output / RESOURCE_PATH
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".iree-", dir=parent) as directory:
        staged = Path(directory) / host
        staged.mkdir()
        with zipfile.ZipFile(wheel) as archive:
            prefix = "iree/compiler/_mlir_libs/"
            # The upstream wheel already gives these tools @loader_path (macOS)
            # or $ORIGIN (Linux) library search paths. Preserve the exact bytes
            # and sibling layout; no Python wrappers or import libraries ship.
            for filename in ("iree-compile", "iree-lld", library_name):
                with archive.open(prefix + filename) as src, (staged / filename).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                (staged / filename).chmod(0o755)
        shutil.copyfile(build / "lib" / runtime_name, staged / runtime_name)
        (staged / runtime_name).chmod(0o755)
        notices = staged / "notices"
        copy_notices(source, notices / "iree")
        for record in lock["compiler_notices"]:
            target = notices / record["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(download(record, downloads), target)
        # Keep exact provenance alongside redistributable notices.
        shutil.copyfile(lock_path, notices / "toolchain.lock.json")
        notice_records = []
        for path in sorted(notices.rglob("*")):
            if path.is_file():
                notice_records.append({"path": path.relative_to(staged).as_posix(),
                                       "bytes": path.stat().st_size, "sha256": digest(path)})
        (notices / "manifest.json").write_text(json.dumps({
            "schema_version": 1, "iree_version": lock["iree_version"],
            "iree_commit": lock["iree_commit"], "files": notice_records,
        }, indent=2) + "\n")

        records = {
            "schema.version": "1",
            "abi.version": "2",
            "host": host,
            "iree.version": lock["iree_version"],
            "iree.commit": lock["iree_commit"],
            "source.sha256": lock["source"]["sha256"],
            "compiler.wheel.sha256": wheel_record["sha256"],
            "compiler.file": "iree-compile",
            "compiler.library.file": library_name,
            "linker.file": "iree-lld",
            "runtime.file": runtime_name,
            "drivers": "local-task,metal" if host.startswith("macos-") else "local-task",
            "notices.manifest.file": "notices/manifest.json",
            "notices.manifest.sha256": digest(notices / "manifest.json"),
        }
        for key in ("compiler", "compiler.library", "linker", "runtime"):
            records[key + ".sha256"] = digest(staged / records[key + ".file"])
        for submodule in lock["runtime_submodules"]:
            records["source." + submodule["path"].replace("/", ".") + ".sha256"] = submodule["sha256"]
        for filename in ("synaptik_iree.c", "synaptik_iree.h", "CMakeLists.txt", "prepare.py", "toolchain.lock.json"):
            records["bridge." + filename + ".sha256"] = digest(NATIVE / filename)
        canonical = "".join(f"{key}={records[key]}\n" for key in sorted(records))
        records["fingerprint.sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
        (staged / "native.properties").write_text(
            "".join(f"{key}={records[key]}\n" for key in sorted(records)), encoding="utf-8")
        destination = parent / host
        if destination.exists():
            shutil.rmtree(destination)
        staged.rename(destination)
    print("Prepared pinned IREE native resources: " + str(destination), flush=True)


def main():
    if sys.version_info < (3, 12):
        raise RuntimeError("IREE native preparation requires Python 3.12+")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    prepare(arguments.cache.resolve(), arguments.output.resolve())


if __name__ == "__main__":
    main()
