package io.github.pho001.synaptik.iree.internal;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.file.Path;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import static org.junit.jupiter.api.Assertions.*;

class CompilerProcessTest {
    @Test @Timeout(30)
    void interruptionJoinsCompilerAndItsNativeWorkerBeforeReturning() throws Exception {
        String java = Path.of(System.getProperty("java.home"), "bin", "java").toString();
        String classes = Path.of(ForkingCompiler.class.getProtectionDomain().getCodeSource().getLocation().toURI()).toString();
        Process compiler = new ProcessBuilder(java, "-cp", classes, ForkingCompiler.class.getName()).start();
        ProcessHandle child = null;
        Thread waiter = null;
        try {
            var announced = CompletableFuture.supplyAsync(() -> {
                try { return new BufferedReader(new InputStreamReader(compiler.getInputStream())).readLine(); }
                catch (Exception failure) { throw new IllegalStateException(failure); }
            });
            child = ProcessHandle.of(Long.parseLong(announced.get(10, TimeUnit.SECONDS))).orElseThrow();
            assertTrue(child.isAlive());
            var done = new CompletableFuture<Throwable>();
            var interrupted = new AtomicBoolean();
            waiter = Thread.ofPlatform().start(() -> {
                try { CompilerProcess.waitFor(compiler); done.complete(null); }
                catch (Throwable failure) {
                    interrupted.set(Thread.currentThread().isInterrupted());
                    done.complete(failure);
                }
            });
            waiter.interrupt();
            assertInstanceOf(IllegalStateException.class, done.get(10, TimeUnit.SECONDS));
            assertTrue(interrupted.get(), "Caller interruption remains observable");
            assertFalse(compiler.isAlive(), "Compiler must have terminated before the call returns");
            assertFalse(child.isAlive(), "Linker/worker descendants must not outlive cancellation");
        } finally {
            if (child != null && child.isAlive()) child.destroyForcibly();
            compiler.destroyForcibly();
            compiler.waitFor();
            if (waiter != null) waiter.join(10000);
        }
    }

    public static final class ForkingCompiler {
        public static void main(String[] args) throws Exception {
            String java = Path.of(System.getProperty("java.home"), "bin", "java").toString();
            String classes = Path.of(ForkingCompiler.class.getProtectionDomain().getCodeSource().getLocation().toURI()).toString();
            Process child = new ProcessBuilder(java, "-cp", classes, NativeWorker.class.getName()).start();
            try {
                System.out.println(child.pid());
                System.out.flush();
                child.waitFor();
            } finally { child.destroyForcibly(); }
        }
    }

    public static final class NativeWorker {
        public static void main(String[] args) throws InterruptedException { Thread.sleep(Long.MAX_VALUE); }
    }
}
