package io.github.pho001.synaptik.extensions.studio;

import java.io.PrintStream;
import java.util.concurrent.CountDownLatch;

/** Command-line execution and shutdown; independent of terminal acquisition and screen navigation. */
final class HeadlessRunner {
    private HeadlessRunner() {}

    static int run(CliOptions options, PrintStream output, PrintStream error) {
        Workflow workflow = new Workflow(options);
        CountDownLatch admitted = new CountDownLatch(1);
        Thread cleanup = Thread.ofPlatform().name("synaptik-shutdown").unstarted(() -> {
            workflow.stop();
            boolean interrupted = false;
            for (;;) {
                try { admitted.await(); break; }
                catch (InterruptedException failure) { interrupted = true; }
            }
            workflow.awaitCleanup();
            if (interrupted) Thread.currentThread().interrupt();
        });
        Runtime.getRuntime().addShutdownHook(cleanup);
        boolean threadInterrupted = false;
        try {
            try { workflow.start(); }
            finally { admitted.countDown(); }
            while (!workflow.done()) {
                try { Thread.sleep(25); }
                catch (InterruptedException failure) { threadInterrupted = true; workflow.stop(); }
            }
            output.println(workflow.status());
            for (String line : workflow.details()) output.println(line);
            var snapshot = workflow.snapshot();
            if (snapshot != null) {
                for (String line : TuiView.report(snapshot)) output.println(TuiView.clip(line, 4096));
            }
            if (workflow.exitCode() != 0) error.println(workflow.status());
            return threadInterrupted ? 130 : workflow.exitCode();
        } finally {
            workflow.stop();
            workflow.awaitCleanup();
            try { Runtime.getRuntime().removeShutdownHook(cleanup); }
            catch (IllegalStateException shuttingDown) {
                // A JVM signal has already admitted the hook; it joins only the worker, never us.
            }
            if (threadInterrupted) Thread.currentThread().interrupt();
        }
    }

}
