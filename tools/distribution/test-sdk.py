#!/usr/bin/env python3
"""Compile and run the same SDK consumer with Gradle and Maven against a staged repository."""

import argparse
import filecmp
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import tempfile
from xml.sax.saxutils import escape


GROUP = "io.github.pho001.synaptik"
STAGED = "staged-synaptik"
CHECKOUT = Path(__file__).resolve().parents[2]
PLATFORMS = {("Linux", "x86_64"): "linux-x86_64", ("Darwin", "arm64"): "macos-arm64"}
VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*)?")

SMOKE = """\
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.List;

public final class SdkSmoke {
    public static void main(String[] args) throws IOException {
        if (Runtime.version().feature() != 27) {
            throw new AssertionError("Expected JDK 27, got " + Runtime.version());
        }
        // Exercise the ONNX API (including its transitive artifact API and protobuf runtime).
        var malformed = Files.createTempFile("sdk-smoke-", ".onnx");
        try {
            Files.write(malformed, new byte[] {(byte) 0x80});
            ModelArtifact model = Onnx.read(malformed);
            throw new AssertionError("Malformed ONNX unexpectedly parsed: " + model);
        } catch (IOException expected) {
            if (!expected.getMessage().startsWith("Cannot parse ONNX file:")) throw expected;
        } finally {
            Files.delete(malformed);
        }

        var groupShape = Shape.of(1, 2, 1);
        var group = Model.builder().input(DataType.FLOAT32, 1, 2, 1).groupNorm(1).build();
        float expected = (float) (1 / Math.sqrt(1 + 1e-5));
        for (var backend : List.of("xla", "iree")) {
            var shape = Shape.of(2);
            var input = Tensor.input(DataType.FLOAT32, shape);
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var function = Execution.on(runtime).function(input.mul(input).sum())
                         .inputs(input).compilePolymorphic(1)) {
                var result = function.run(List.of(HostValue.floats(shape, 2, 3)));
                var value = result.getFirst();
                if (result.size() != 1 || !value.descriptor().shape().equals(Shape.scalar())
                        || !Arrays.equals(new float[] {13}, value.toFloatArray())) {
                    throw new AssertionError(backend + " CPU: expected scalar 13, got "
                            + value.descriptor().shape() + " " + Arrays.toString(value.toFloatArray()));
                }
                System.out.println(backend + " CPU sum of squares = 13.0");
                try (var inference = Execution.on(runtime).inference(group).compile()) {
                    var normalized = inference.run(List.of(HostValue.floats(groupShape, 9999, 10001))).getFirst();
                    var lanes = normalized.toFloatArray();
                    if (!normalized.descriptor().shape().equals(groupShape) || lanes.length != 2
                            || !(Math.abs(lanes[0] + expected) <= 1e-6f && Math.abs(lanes[1] - expected) <= 1e-6f)) {
                        throw new AssertionError(backend + " CPU GroupNorm: " + normalized.descriptor()
                                + " " + Arrays.toString(lanes));
                    }
                    System.out.println(backend + " CPU GroupNorm = " + Arrays.toString(lanes));
                }
            }
        }
    }
}
"""


def run_gradle(project, repository, version, libraries, backends):
    (project / "settings.gradle").write_text(f"""\
rootProject.name = 'sdk-smoke'
dependencyResolutionManagement {{
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {{
        exclusiveContent {{
            forRepository {{
                maven {{
                    url = uri({json.dumps(repository)})
                    metadataSources {{ mavenPom(); ignoreGradleMetadataRedirection() }}
                }}
            }}
            filter {{ includeGroup('{GROUP}') }}
        }}
        mavenCentral()
    }}
}}
""", encoding="utf-8")
    dependencies = "\n".join(
        f"    {scope} '{GROUP}:{artifact}:{version}'"
        for scope, artifacts in (("implementation", libraries), ("runtimeOnly", backends))
        for artifact in artifacts
    )
    (project / "build.gradle").write_text(f"""\
plugins {{ id 'application' }}
java {{ toolchain {{ languageVersion = JavaLanguageVersion.of(27) }} }}
application {{
    mainClass = 'SdkSmoke'
    applicationDefaultJvmArgs = ['--enable-native-access=ALL-UNNAMED']
}}
dependencies {{
{dependencies}
}}
""", encoding="utf-8")
    subprocess.run([str(CHECKOUT / "gradlew"), "-p", str(project), "--console=plain", "run"],
                   cwd=project, check=True)


def verify_maven_inputs(cache, repository):
    # Compare the consumed bytes; the resolver's internal repository-ID suffixes vary by Maven version.
    group_dir = cache.joinpath(*GROUP.split("."))
    for suffix in (".pom", ".jar"):
        files = sorted(group_dir.rglob(f"*{suffix}"))
        if not files:
            raise SystemExit(f"Maven resolved no {GROUP} {suffix} files")
        for artifact in files:
            relative = artifact.relative_to(cache)
            staged = repository / relative
            if not staged.is_file() or not filecmp.cmp(staged, artifact, shallow=False):
                raise SystemExit(f"Maven input differs from staged artifact {relative}")


def run_maven(project, repository, version, libraries, backends):
    dependencies = "\n".join(f"""\
    <dependency>
      <groupId>{GROUP}</groupId><artifactId>{artifact}</artifactId>
      <version>{version}</version><scope>{scope}</scope>
    </dependency>""" for scope, artifacts in (("compile", libraries), ("runtime", backends))
        for artifact in artifacts)
    (project / "pom.xml").write_text(f"""\
<project xmlns="http://maven.apache.org/POM/4.0.0">
  <modelVersion>4.0.0</modelVersion>
  <groupId>sdk.smoke</groupId><artifactId>sdk-smoke</artifactId><version>1</version>
  <properties>
    <project.build.sourceEncoding>UTF-8</project.build.sourceEncoding>
    <maven.compiler.release>27</maven.compiler.release>
  </properties>
  <repositories>
    <repository><id>{STAGED}</id><url>{escape(repository.as_uri())}</url></repository>
  </repositories>
  <dependencies>
{dependencies}
  </dependencies>
  <build><plugins>
    <plugin>
      <groupId>org.apache.maven.plugins</groupId><artifactId>maven-compiler-plugin</artifactId>
      <version>3.14.1</version>
    </plugin>
  </plugins></build>
</project>
""", encoding="utf-8")
    (project / "settings.xml").write_text(f"""\
<settings xmlns="http://maven.apache.org/SETTINGS/1.2.0">
  <mirrors><mirror>
    <id>smoke-central</id><mirrorOf>*,!{STAGED}</mirrorOf>
    <url>https://repo.maven.apache.org/maven2</url>
  </mirror></mirrors>
</settings>
""", encoding="utf-8")
    (project / "global-settings.xml").write_text("<settings/>\n", encoding="utf-8")
    cache = project / "maven-cache"
    subprocess.run(["mvn", "--batch-mode", "--no-transfer-progress", "-gs", "global-settings.xml",
                    "-s", "settings.xml", f"-Dmaven.repo.local={cache}", "compile",
                    "org.apache.maven.plugins:maven-dependency-plugin:3.9.0:build-classpath",
                    "-Dmdep.outputFile=classpath.txt"], cwd=project, check=True)
    verify_maven_inputs(cache, repository)
    classpath = os.pathsep.join(("target/classes", (project / "classpath.txt").read_text(encoding="utf-8").strip()))
    java = str(Path(os.environ["JAVA_HOME"]) / "bin" / "java") if os.environ.get("JAVA_HOME") else "java"
    subprocess.run([java, "--enable-native-access=ALL-UNNAMED", "-cp", classpath, "SdkSmoke"],
                   cwd=project, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path, help="directory containing the staged Maven layout")
    parser.add_argument("version")
    parser.add_argument("platform", choices=PLATFORMS.values())
    args = parser.parse_args()
    if not VERSION.fullmatch(args.version):
        parser.error("version must be a release version without the v prefix (e.g. 0.1.0-rc.1)")
    host = PLATFORMS.get((platform.system(), platform.machine()))
    if host != args.platform:
        parser.error(f"expected host platform {args.platform}, got {host or 'unsupported host'}")
    repo = args.repository.resolve()
    if not repo.is_dir():
        parser.error(f"repository is not a directory: {repo}")
    libraries = ("synaptik-execution", "synaptik-onnx")
    backends = tuple(f"synaptik-{backend}-{args.platform}" for backend in ("xla", "iree"))
    with tempfile.TemporaryDirectory(prefix="synaptik-sdk-") as temporary:
        project = Path(temporary).resolve()
        if project.is_relative_to(CHECKOUT):
            parser.error("use a temporary directory outside the Synaptik checkout (set TMPDIR)")
        source = project / "src/main/java/SdkSmoke.java"
        source.parent.mkdir(parents=True)
        source.write_text(SMOKE, encoding="utf-8")
        run_gradle(project, repo.as_uri(), args.version, libraries, backends)
        run_maven(project, repo, args.version, libraries, backends)


if __name__ == "__main__":
    main()
