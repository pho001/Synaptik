package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.stablehlo.StableHloModule;
import io.github.pho001.synaptik.xla.XlaBackend;
import java.util.List;

/** Real XLA execution is explicit in tests, not a method on a backend-independent IR value. */
final class NativeExecution {
    private NativeExecution() {}

    static List<byte[]> execute(StableHloModule module, List<byte[]> arguments) {
        try (var runtime = XlaBackend.open(); var function = runtime.compile(module)) {
            return function.run(arguments);
        }
    }
}
