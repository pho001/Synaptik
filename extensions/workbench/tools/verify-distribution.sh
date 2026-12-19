#!/usr/bin/env bash
set -euo pipefail

version=${1:?pass the application version}
tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
workbench="$tools/../build/distributions/synaptik-workbench-$version.zip"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/synaptik apps.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
unzip -q "$workbench" -d "$scratch"
cd "$scratch"

printf 'Premain-Class: WorkbenchSmoke\n' > smoke.mf
"${JAVA_HOME:+$JAVA_HOME/bin/}javac" -d . "$tools/WorkbenchSmoke.java"
"${JAVA_HOME:+$JAVA_HOME/bin/}jar" --create --file smoke.jar --manifest smoke.mf WorkbenchSmoke.class
python3 - "$version" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

version = sys.argv[1]
app = Path(f'synaptik-workbench-{version}')
lib = app / 'lib'
suffix = 'so' if sys.platform == 'linux' else 'dylib'
assert (lib / 'xla-native' / f'libpjrt_cpu.{suffix}').is_file()
if sys.platform == 'darwin':
    assert (lib / 'xla-native' / 'pjrt_c_api_mtl_plugin.dylib').is_file()
assert (lib / 'iree-toolchain' / f'libIREECompiler.{suffix}').is_file()
for tool in ('iree-compile', 'iree-lld'):
    assert os.access(lib / 'iree-toolchain' / tool, os.X_OK), tool
jfreechart, = lib.glob('jfreechart-*.jar')
materials = app / 'third-party' / jfreechart.stem
assert (materials / 'NOTICE').is_file(), materials
with ZipFile(materials / f'{jfreechart.stem}-source.zip') as archive:
    assert f'{jfreechart.stem}/pom.xml' in archive.namelist(), archive.filename
    assert (materials / 'LICENSE').read_bytes() == archive.read(f'{jfreechart.stem}/licence-LGPL.txt')
launcher = ['xvfb-run', '-a'] if sys.platform == 'linux' and not os.getenv('DISPLAY') else []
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
