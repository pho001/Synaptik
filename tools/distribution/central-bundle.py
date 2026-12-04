#!/usr/bin/env python3
"""Build a signed Maven Central Portal ZIP from local Gradle staging repositories."""

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile


GROUP = "io.github.pho001.synaptik"
GROUP_PATH = Path(*GROUP.split("."))
POM_NAMESPACE = "{http://maven.apache.org/POM/4.0.0}"
SUFFIXES = (".pom", ".jar", "-sources.jar", "-javadoc.jar")
CENTRAL_LIMIT = 1_000_000_000  # 1 GB, including ZIP headers and sidecars.
CHUNK_SIZE = 1024 * 1024
MAVEN_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
FINGERPRINT = re.compile(r"(?:[A-Fa-f0-9]{40}|[A-Fa-f0-9]{64})")


class BundleError(Exception):
    pass


def collect(repos: list[Path], version: str) -> dict[str, tuple[Path, ...]]:
    components = {}
    for repo in repos:
        group_dir = repo / GROUP_PATH
        if not group_dir.is_dir():
            raise BundleError(f"{repo}: expected a staging repository with {GROUP_PATH}")
        found = False
        for artifact_dir in sorted(group_dir.iterdir()):
            if not artifact_dir.is_dir():
                continue
            version_dir = artifact_dir / version
            if not version_dir.exists():
                continue
            found = True
            artifact = artifact_dir.name
            if not MAVEN_SEGMENT.fullmatch(artifact):
                raise BundleError(f"{artifact_dir}: invalid Maven artifact ID")
            if artifact in components:
                raise BundleError(
                    f"duplicate {GROUP}:{artifact}:{version} in {version_dir} and "
                    f"{components[artifact][0].parent}; stage each component in one repository only"
                )
            if not version_dir.is_dir():
                raise BundleError(f"{version_dir}: expected a Maven version directory")
            files = tuple(version_dir / (f"{artifact}-{version}" + suffix) for suffix in SUFFIXES)
            missing = [file.name for file in files if not file.is_file()]
            if missing:
                raise BundleError(f"{version_dir}: missing required files: {', '.join(missing)}")
            components[artifact] = files
        if not found:
            raise BundleError(f"{repo}: no {GROUP} components staged at version {version}")
    return components


def validate_poms(components: dict[str, tuple[Path, ...]], version: str) -> None:
    for artifact, (pom, *_) in components.items():
        try:
            project = ET.parse(pom).getroot()
        except ET.ParseError as exc:
            raise BundleError(f"{pom}: invalid POM XML: {exc}") from exc
        if project.tag not in ("project", POM_NAMESPACE + "project"):
            raise BundleError(f"{pom}: expected a Maven project element")
        ns = POM_NAMESPACE if project.tag.startswith(POM_NAMESPACE) else ""

        def field(node: ET.Element, name: str) -> str:
            elements = node.findall(ns + name)
            if len(elements) > 1 or (elements and len(elements[0])):
                raise BundleError(f"{pom}: expected one plain {name} field in {node.tag}")
            return ((elements[0].text or "") if elements else "").strip()

        def coordinates(node: ET.Element) -> tuple[str, str, str]:
            return field(node, "groupId"), field(node, "artifactId"), field(node, "version")

        actual = coordinates(project)
        expected = (GROUP, artifact, version)
        if actual != expected:
            raise BundleError(f"{pom}: expected POM coordinates {':'.join(expected)}, got {':'.join(actual)}")

        # Check project dependencies, management (including BOM imports), and profiles.
        # Do not mistake exclusions or unrelated plugin configuration for dependencies.
        references = project.findall(ns + "parent")
        for model in [project, *project.findall(f"{ns}profiles/{ns}profile")]:
            references.extend(model.findall(f"{ns}dependencies/{ns}dependency"))
            references.extend(model.findall(f"{ns}dependencyManagement/{ns}dependencies/{ns}dependency"))
        for reference in references:
            group, dependency, required = coordinates(reference)
            if not group or "${" in group:
                raise BundleError(f"{pom}: {dependency or reference.tag} must declare a literal groupId")
            if group != GROUP:
                continue
            if required != version or dependency not in components:
                raise BundleError(
                    f"{pom}: dependency {group}:{dependency}:{required or '(missing version)'} "
                    f"must refer to a component staged in this bundle at exact version {version}"
                )
            if field(reference, "classifier") or field(reference, "type") not in ("", "jar", "pom"):
                raise BundleError(f"{pom}: dependency {group}:{dependency}:{version} must use an unclassified JAR or POM")


def add_signed(archive: zipfile.ZipFile, source: Path, entry: str, fingerprint: str) -> None:
    md5 = hashlib.md5(usedforsecurity=False)
    sha1 = hashlib.sha1(usedforsecurity=False)
    # Feed the exact bytes written into the archive to GPG as well as both digests.
    # Temporary files keep GPG's diagnostic and signature streams from filling pipes.
    with source.open("rb") as data, tempfile.TemporaryFile() as signature, tempfile.TemporaryFile() as errors:
        try:
            gpg = subprocess.Popen(
                ["gpg", "--no-options", "--batch", "--no-tty", "--disable-dirmngr",
                 "--local-user", fingerprint, "--armor", "--output", "-", "--detach-sign"],
                stdin=subprocess.PIPE, stdout=signature, stderr=errors,
            )
        except FileNotFoundError as exc:
            raise BundleError("gpg not found on PATH; install GnuPG and import your signing key locally") from exc
        with gpg:
            assert gpg.stdin is not None
            broken_pipe = False
            try:
                with gpg.stdin, archive.open(entry, "w") as member:
                    while chunk := data.read(CHUNK_SIZE):
                        gpg.stdin.write(chunk)
                        member.write(chunk)
                        md5.update(chunk)
                        sha1.update(chunk)
            except BrokenPipeError:
                # GPG exited before consuming all the data. Report its diagnostic below.
                broken_pipe = True
            status = gpg.wait()
        signature.seek(0)
        signed = signature.read()
        if broken_pipe or status != 0 or not signed.startswith(b"-----BEGIN PGP SIGNATURE-----"):
            errors.seek(0)
            detail = errors.read().decode(errors="replace").strip() or f"exit status {status}, no usable signature"
            raise BundleError(
                f"{source}: GPG could not sign with {fingerprint}: {detail}\n"
                "Check that the secret key is available locally and that pinentry can unlock it."
            )
        archive.writestr(entry + ".asc", signed)
    archive.writestr(entry + ".md5", md5.hexdigest())
    archive.writestr(entry + ".sha1", sha1.hexdigest())


def check_size(size: int) -> None:
    if size > CENTRAL_LIMIT:
        raise BundleError(f"bundle size {size:,} bytes exceeds Central's 1 GB ({CENTRAL_LIMIT:,} byte) limit")


def bundle(repos: list[Path], version: str, fingerprint: str, output: Path) -> int:
    components = collect(repos, version)
    # All entries are stored; this lower bound fails early before any signing.
    check_size(sum(file.stat().st_size for files in components.values() for file in files))
    validate_poms(components, version)
    destination = output.resolve()
    if any(file.resolve() == destination for files in components.values() for file in files):
        raise BundleError(f"{output}: output would overwrite a staged input file")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".central-bundle-", dir=output.parent) as temp:
        pending = Path(temp) / "bundle.zip"
        with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_STORED) as archive:
            for artifact, files in sorted(components.items()):
                prefix = GROUP_PATH / artifact / version
                for file in files:
                    add_signed(archive, file, (prefix / file.name).as_posix(), fingerprint)
                    check_size(pending.stat().st_size)
        check_size(pending.stat().st_size)
        pending.replace(output)
    return len(components)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="exact staged release version")
    parser.add_argument("--signing-key", required=True, metavar="FULL_GPG_FINGERPRINT")
    parser.add_argument("--output", required=True, type=Path, metavar="ZIP")
    parser.add_argument("repos", nargs="+", type=Path, metavar="REPO")
    args = parser.parse_args()
    if not MAVEN_SEGMENT.fullmatch(args.version) or args.version.upper().endswith("-SNAPSHOT"):
        parser.error("--version must be a Maven release version (not a SNAPSHOT or a path)")
    if not FINGERPRINT.fullmatch(args.signing_key):
        parser.error("--signing-key must be a full 40- or 64-digit hexadecimal GPG fingerprint")
    try:
        count = bundle(args.repos, args.version, args.signing_key, args.output)
    except (BundleError, OSError, zipfile.LargeZipFile) as exc:
        print(f"central-bundle: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("central-bundle: interrupted", file=sys.stderr)
        return 130
    print(f"Created {args.output} with {count} signed component(s); nothing uploaded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
