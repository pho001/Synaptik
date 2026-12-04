package io.github.pho001.synaptik.iree.internal;

import java.io.IOException;
import java.util.Comparator;

/** Synchronous ownership of a compiler invocation. */
final class CompilerProcess {
    private CompilerProcess() {}

    static int waitFor(Process process) throws IOException {
        boolean interrupted = false;
        try {
            process.getOutputStream().close();
            return process.waitFor();
        } catch (InterruptedException failure) {
            interrupted = true;
            throw new IllegalStateException("Interrupted while compiling IREE StableHLO", failure);
        } finally {
            if (process.isAlive()) {
                terminate(process.toHandle());
                while (true) {
                    try { process.waitFor(); break; }
                    catch (InterruptedException ignored) { interrupted = true; }
                }
            }
            if (interrupted) Thread.currentThread().interrupt();
        }
    }

    private static void terminate(ProcessHandle process) {
        var descendants = process.descendants().sorted(
                Comparator.comparingInt(CompilerProcess::depth).reversed()).toList();
        for (var child : descendants) {
            if (child.isAlive()) child.destroyForcibly();
            child.onExit().join();
        }
        if (process.isAlive()) process.destroyForcibly();
        process.onExit().join();
    }

    private static int depth(ProcessHandle process) {
        int depth = 0;
        for (var parent = process.parent(); parent.isPresent(); parent = parent.orElseThrow().parent()) depth++;
        return depth;
    }
}
