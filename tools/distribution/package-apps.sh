#!/usr/bin/env bash
set -euo pipefail

version=${1:?pass the version without the v prefix}
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z]+([.-][0-9A-Za-z]+)*)?$ ]] || {
  echo "Invalid application release version: $version" >&2
  exit 2
}
case "$(uname -s)/$(uname -m)" in
  Darwin/arm64) platform=macos-arm64 ;;
  Linux/x86_64) platform=linux-x86_64 ;;
  *) printf 'Unsupported application packaging host: %s %s\n' "$(uname -s)" "$(uname -m)" >&2; exit 2 ;;
esac
if [[ "$platform" != "${2:-$platform}" ]]; then
  echo "Expected runner for $2, got $platform" >&2
  exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
root=$PWD
./gradlew --console=plain -PreleaseVersion="$version" :extensions:studio:distZip :extensions:workbench:distZip
studio="$root/extensions/studio/build/distributions/synaptik-$version.zip"
workbench="$root/extensions/workbench/build/distributions/synaptik-workbench-$version.zip"

scratch=$(mktemp -d "${TMPDIR:-/tmp}/synaptik-apps.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
unzip -q "$studio" -d "$scratch"
unzip -q "$workbench" -d "$scratch"
cd "$scratch"
"./synaptik-$version/bin/synaptik" --help > studio-help.txt
grep -F 'predict --model FILE' studio-help.txt

printf 'Premain-Class: WorkbenchSmoke\n' > smoke.mf
"${JAVA_HOME:+$JAVA_HOME/bin/}javac" -d . "$root/tools/distribution/WorkbenchSmoke.java"
"${JAVA_HOME:+$JAVA_HOME/bin/}jar" --create --file smoke.jar --manifest smoke.mf WorkbenchSmoke.class
python3 - "$version" "$platform" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

version, platform = sys.argv[1:]
launcher = ['xvfb-run', '-a'] if platform == 'linux-x86_64' and not os.getenv('DISPLAY') else []
notebook = Path('probe.ipynb')
notebook.write_text(json.dumps({
    'nbformat': 4, 'nbformat_minor': 5,
    'metadata': {'language_info': {'name': 'java'}},
    'cells': [{
        'id': 'probe', 'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
        'source': '''
import io.github.pho001.synaptik.execution.*;
import io.github.pho001.synaptik.runtime.*;
{
    var input = Tensor.input(DataType.FLOAT32, Shape.of(2));
    try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
         var function = Execution.on(runtime).function(input.mul(input).sum()).inputs(input).compilePolymorphic(1)) {
        var result = function.run(List.of(HostValue.floats(Shape.of(2), 2f, 3f)));
        System.out.println("xla sum of squares = " + result.getFirst().toFloatArray()[0]);
    }
}
''',
    }],
}), encoding='utf-8')
env = os.environ | {'JDK_JAVA_OPTIONS': '-javaagent:smoke.jar=probe.ipynb'}
if launcher:
    # Xvfb has no accessibility bus; do not activate the AT-SPI bridge in this isolated test.
    env['NO_AT_BRIDGE'] = '1'
subprocess.run([*launcher, f'./synaptik-workbench-{version}/bin/synaptik-workbench'],
               env=env, timeout=100, check=True)
cell, = json.loads(notebook.read_text(encoding='utf-8'))['cells']
assert cell['execution_count'] == 1, cell
output, = cell['outputs']
assert output['output_type'] == 'stream' and output['name'] == 'stdout', output
assert ''.join(output['text']).strip() == 'xla sum of squares = 13.0', output
print('Workbench: opened, executed with XLA CPU, and saved notebook with the expected result.')
PY

output="$root/build/app-distributions/$platform"
mkdir -p "$output"
cp "$studio" "$output/synaptik-studio-$version-$platform.zip"
cp "$workbench" "$output/synaptik-workbench-$version-$platform.zip"
printf 'Application ZIPs: %s\n' "$output"
