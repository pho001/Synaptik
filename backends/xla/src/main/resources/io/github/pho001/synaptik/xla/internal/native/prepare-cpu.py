#!/usr/bin/env python3
"""Prepare the original checksum-pinned publisher CPU wheel; never compile or import it."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import urllib.request
import zipfile


SOURCE = Path(__file__).resolve().parent
RESOURCE = Path("io/github/pho001/synaptik/xla/internal/native")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(stream, destination, expected=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".prepare-", delete=False) as output:
            temporary = Path(output.name)
            shutil.copyfileobj(stream, output, 1024 * 1024)
            output.flush()
            os.fsync(output.fileno())
        digest = sha256(temporary)
        if expected is not None and digest != expected:
            raise ValueError("SHA-256 mismatch: " + str(destination))
        os.replace(temporary, destination)
        return digest
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def host_platform():
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine in ("arm64", "aarch64"):
        return "macos-arm64"
    if sys.platform == "linux" and machine in ("arm64", "aarch64"):
        return "linux-aarch64"
    if sys.platform == "linux" and machine in ("amd64", "x86_64"):
        return "linux-x86_64"
    if sys.platform == "win32" and machine in ("amd64", "x86_64"):
        return "windows-amd64"
    raise RuntimeError(f"Unsupported upstream CPU wheel host: {sys.platform}/{machine}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lock_path = SOURCE / "toolchain.properties"
    lock = dict(line.split("=", 1) for line in lock_path.read_text().splitlines()
                if line and not line.startswith("#"))
    if sha256(SOURCE / "pjrt_c_api.h") != lock["pjrt.header.sha256"]:
        raise ValueError("PJRT API header SHA-256 mismatch")
    host = host_platform()
    expected = lock[host + ".wheel.sha256"]
    wheel = args.cache / (expected + ".whl")
    if wheel.exists():
        if sha256(wheel) != expected:
            raise ValueError("Cached upstream CPU wheel SHA-256 mismatch: " + str(wheel))
    else:
        with urllib.request.urlopen(lock[host + ".wheel.url"], timeout=120) as response:
            publish(response, wheel, expected)
    destination = args.output / RESOURCE / host
    library = lock[host + ".library"]
    with zipfile.ZipFile(wheel) as archive:
        member = "cyxla_pjrt_cpu/" + library
        license_member = "cyxla_pjrt_cpu-" + lock["version"] + ".dist-info/licenses/LICENSE"
        for name in (member, license_member):
            if archive.namelist().count(name) != 1:
                raise ValueError("Missing or duplicate pinned wheel member: " + name)
        with archive.open(member) as stream:
            library_hash = publish(stream, destination / library)
        with archive.open(license_member) as stream:
            publish(stream, destination / "LICENSE")
    metadata = {key: lock[key] for key in (
        "artifact.identity", "publisher.commit", "jax.commit", "xla.commit",
        "stablehlo.commit", "stablehlo.version", "pjrt.header.sha256")}
    digest = hashlib.sha256()
    for path in (lock_path, SOURCE / "pjrt_c_api.h", Path(__file__).resolve()):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    metadata.update({"build.host": host, "build.fingerprint": digest.hexdigest(),
                     "wheel.sha256": expected, "library.sha256": library_hash})
    (destination / "fingerprint.properties").write_text(
        "".join(f"{key}={value}\n" for key, value in sorted(metadata.items())), encoding="utf-8")
    (destination / "library.sha256").write_text(library_hash + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
