#!/usr/bin/env bash
set -euo pipefail

version=${1:?pass the version without the v prefix}
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z]+([.-][0-9A-Za-z]+)*)?$ ]] || {
  echo "Invalid application release version: $version" >&2
  exit 2
}
mode=${3:-all}
tasks=(:extensions:studio:distZip)
case "$mode" in
  all) tasks+=(:extensions:workbench:distZip) ;;
  studio) ;;
  *) printf 'Expected all or studio, got %s\n' "$mode" >&2; exit 2 ;;
esac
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
./gradlew --console=plain -PreleaseVersion="$version" "${tasks[@]}"
studio="$root/extensions/studio/build/distributions/synaptik-$version.zip"
output="$root/build/app-distributions/$platform"
bash "$root/tools/distribution/bundle-studio.sh" "$version" "$platform" "$studio" "$output"
if [[ "$mode" == studio ]]; then exit; fi
workbench="$root/extensions/workbench/build/distributions/synaptik-workbench-$version.zip"

scratch=$(mktemp -d "${TMPDIR:-/tmp}/synaptik apps.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
unzip -q "$workbench" -d "$scratch"
cd "$scratch"

printf 'Premain-Class: WorkbenchSmoke\n' > smoke.mf
"${JAVA_HOME:+$JAVA_HOME/bin/}javac" -d . "$root/tools/distribution/WorkbenchSmoke.java"
"${JAVA_HOME:+$JAVA_HOME/bin/}jar" --create --file smoke.jar --manifest smoke.mf WorkbenchSmoke.class
python3 - "$version" "$platform" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

version, platform = sys.argv[1:]
app = Path(f'synaptik-workbench-{version}')
jfreechart, = (app / 'lib').glob('jfreechart-*.jar')
materials = app / 'third-party' / jfreechart.stem
assert (materials / 'NOTICE').is_file(), materials
with ZipFile(materials / f'{jfreechart.stem}-source.zip') as archive:
    assert f'{jfreechart.stem}/pom.xml' in archive.namelist(), archive.filename
    assert (materials / 'LICENSE').read_bytes() == archive.read(f'{jfreechart.stem}/licence-LGPL.txt')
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
    for (var backend : List.of("xla", "iree")) {
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var function = Execution.on(runtime).function(input.mul(input).sum()).inputs(input).compilePolymorphic(1)) {
            var result = function.run(List.of(HostValue.floats(Shape.of(2), 2f, 3f)));
            System.out.println(backend + " sum of squares = " + result.getFirst().toFloatArray()[0]);
        }
    }
}
plot("Packaged line chart", 0, 1, 0);
spectrogram("Packaged spectrogram", 20, 40, 100, 2, new double[]{-60, -30, -45, 0});
''',
    }],
}), encoding='utf-8')
env = os.environ | {'JDK_JAVA_OPTIONS': '-javaagent:smoke.jar=probe.ipynb'}
if launcher:
    # Xvfb has no accessibility bus; do not activate the AT-SPI bridge in this isolated test.
    env['NO_AT_BRIDGE'] = '1'
subprocess.run([*launcher, str(app / 'bin' / 'synaptik-workbench')],
               env=env, timeout=100, check=True)
cell, = json.loads(notebook.read_text(encoding='utf-8'))['cells']
assert cell['execution_count'] == 1, cell
output, line_chart, spectrogram = cell['outputs']
assert output['output_type'] == 'stream' and output['name'] == 'stdout', output
assert ''.join(output['text']).splitlines() == ['xla sum of squares = 13.0', 'iree sum of squares = 13.0'], output
assert line_chart['data']['image/png'] and spectrogram['data']['image/png'], cell['outputs']
print('Workbench: included JFreeChart license and source, executed with XLA and IREE on CPU, and saved both charts.')
PY

cp "$workbench" "$output/synaptik-workbench-$version-$platform.zip"
printf 'Application ZIPs: %s\n' "$output"
