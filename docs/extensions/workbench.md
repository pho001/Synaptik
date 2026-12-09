<!-- docusaurus
title: Workbench
sidebar_position: 4
-->

# Workbench: run a Java notebook

Use Workbench to run Java cells and inspect inline plots or model diagrams. Its standalone ZIP includes XLA, plus IREE on supported macOS and Linux hosts. [Install the app](../start/install-apps.md), then start `./bin/synaptik-workbench` from the extracted directory.

## Open, run and save

1. **Open or create.** Use **File → Open…** for a Java `.ipynb` or **File → New Notebook** to start with an empty notebook.
2. **Check one cell.** In an empty code cell, enter `System.out.println(2 + 3);`. Use **Notebook → Run Cell** (`Shift+Enter`). The output should show `5`.
3. **Save the notebook.** Use **File → Save**, or **Save As…** to leave the original unchanged. The file keeps the cell sources and outputs, not live Java variables.

**Check that it runs from scratch:** use **Notebook → Restart & Run All**. Each tab has its own Java session; this command starts a fresh session for that notebook and runs its cells in order. It exposes dependencies on variables left over from earlier interactive runs.

## File format and trust

- **Before running an existing notebook:** make sure you trust its code. Cells execute through JShell in the Workbench JVM with the application's privileges, not in an isolated kernel.
- **Opening is not execution.** Opening an existing notebook shows its saved content without running its code. The built-in **Examples** tab is separate and runs its bundled demonstrations on startup.
- **Accepted files:** Jupyter **nbformat 4**, at most **32 MiB** on read or write. Workbench rejects notebooks that declare a language other than Java.
