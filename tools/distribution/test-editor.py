#!/usr/bin/env python3
"""Exercise Studio → Workbench → Studio using only a shared native file."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


def main():
    extensions = Path(__file__).resolve().parents[2] / "extensions"
    with tempfile.TemporaryDirectory() as exchange:
        for app, test in (
            ("studio", "StudioWorkflowTest.importedAffineModelUsesNativeCommandsAndExportsOverTheSourcePath"),
            ("workbench", "ModelEditorTest.editStudioDocumentInPlace"),
            ("studio", "StudioWorkflowTest.reopenWorkbenchEditAndSaveAgain"),
        ):
            project = extensions / app
            wrapper = project / "gradlew"
            if not wrapper.is_file():
                wrapper = extensions.parent / "gradlew"
            subprocess.run(
                [wrapper, *sys.argv[1:], "test", "--tests", "*" + test, "--rerun"],
                cwd=project, env=dict(os.environ, SYNAPTIK_EDITOR_EXCHANGE=exchange), check=True,
            )
            suite, method = test.split(".")
            report, = (project / "build/test-results/test").glob(f"TEST-*.{suite}.xml")
            case, = ET.parse(report).findall(f".//testcase[@name='{method}()']")
            if case.find("skipped") is not None:
                raise RuntimeError(f"Exchange step was skipped: {test}")


if __name__ == "__main__":
    main()
