package io.github.pho001.synaptik.nn.internal;

import java.util.function.Supplier;

/** Selects the original Java assembly only while proving a legacy saved inference graph. */
public final class LegacyModelTrace {
    public enum Mode { SCAN, WHILE, JAVA, POSITIONS }

    private static final ScopedValue<Mode> ACTIVE = ScopedValue.newInstance();

    private LegacyModelTrace() {}

    public static boolean legacyScan() { return ACTIVE.isBound() && ACTIVE.get() != Mode.POSITIONS; }

    public static boolean legacyWhile() { return legacyScan() && ACTIVE.get() != Mode.SCAN; }

    public static boolean legacyPositions() { return ACTIVE.isBound(); }

    public static boolean javaOnly() { return ACTIVE.isBound() && ACTIVE.get() == Mode.JAVA; }

    public static <T> T evaluate(Mode mode, Supplier<T> trace) {
        return ScopedValue.where(ACTIVE, mode).call(trace::get);
    }
}
