#!/usr/bin/env python3
"""Build-only preparation of the locked Graft wheel; never imports its code."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(stream, destination, expected_hash, expected_size=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".prepare-", delete=False) as output:
            temporary = Path(output.name)
            shutil.copyfileobj(stream, output, 1024 * 1024)
            output.flush()
            os.fsync(output.fileno())
        if expected_size is not None and temporary.stat().st_size != expected_size:
            raise ValueError("Size mismatch for " + str(destination))
        if sha256(temporary) != expected_hash:
            raise ValueError("SHA-256 mismatch for " + str(destination))
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    lock = dict(line.split("=", 1) for line in (source / "graft-metal.properties").read_text().splitlines()
                if line and not line.startswith("#"))
    # Content-addressed cache. Corrupt cached downloads fail closed rather than
    # being trusted or silently replaced with different bytes.
    wheel = args.cache / (lock["wheel.sha256"] + ".whl")
    if wheel.exists():
        if sha256(wheel) != lock["wheel.sha256"]:
            raise ValueError("Cached Graft wheel SHA-256 mismatch: " + str(wheel))
    else:
        with urllib.request.urlopen(lock["wheel.url"], timeout=120) as response:
            publish(response, wheel, lock["wheel.sha256"])
    notice_dir = source.parents[6] / "META-INF/native-notices/graft-metal"
    inventory = json.loads((notice_dir / "manifest.json").read_text())
    for key, value in inventory["pinned_toolchain"].items():
        if lock.get(key) != value:
            raise ValueError("Stale Graft notice inventory: " + key)
    with zipfile.ZipFile(wheel) as archive:
        # Never extractall: only the literal pinned member can reach disk.
        member = "metal_pjrt_core/pjrt_c_api_mtl_plugin.dylib"
        if archive.namelist().count(member) != 1:
            raise ValueError("Missing or duplicate Graft library member")
        for record in inventory["files"]:
            if archive.namelist().count(record["upstream_path"]) != 1:
                raise ValueError("Missing or duplicate Graft notice")
            payload = archive.read(record["upstream_path"])
            if len(payload) != record["bytes"] or hashlib.sha256(payload).hexdigest() != record["sha256"]:
                raise ValueError("Graft wheel notice mismatch: " + record["path"])
            if payload != (notice_dir / record["path"]).read_bytes():
                raise ValueError("Packaged Graft notice differs from upstream: " + record["path"])
        destination = args.output / "io/github/pho001/synaptik/xla/internal/native/metal/macos-arm64/pjrt_c_api_mtl_plugin.dylib"
        if destination.is_file() and destination.stat().st_size == 236829256 and sha256(destination) == lock["library.sha256"]:
            return
        with archive.open(member) as stream:
            publish(stream, destination, lock["library.sha256"], 236829256)


if __name__ == "__main__":
    main()
