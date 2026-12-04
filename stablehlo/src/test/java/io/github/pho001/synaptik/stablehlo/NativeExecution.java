package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.runtime.Program;
import io.github.pho001.synaptik.xla.XlaBackend;

import java.util.List;

/** Native tests explicitly select their compiler and execution backend. */
final class NativeExecution {
    private NativeExecution() {}

    static List<byte[]> execute(Program module, List<byte[]> arguments) {
        try (var runtime = XlaBackend.open(); var function = runtime.compile(module)) {
            return function.run(arguments);
        }
    }
}
