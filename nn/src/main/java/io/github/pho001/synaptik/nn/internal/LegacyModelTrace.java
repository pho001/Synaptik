package io.github.pho001.synaptik.nn.internal;

import java.util.function.Supplier;

/** Selects the original Java assembly only while proving a legacy saved inference graph. */
public final class LegacyModelTrace {
    public enum Mode { SCAN, WHILE, JAVA, POSITIONS, BLOCKS, TRANSFORMERS, RECURRENT }

    private static final ScopedValue<Mode> ACTIVE = ScopedValue.newInstance();

    private LegacyModelTrace() {}

    public static boolean legacyScan() {
        return ACTIVE.isBound() && switch (ACTIVE.get()) {
            case SCAN, WHILE, JAVA -> true;
            case POSITIONS, BLOCKS, TRANSFORMERS, RECURRENT -> false;
        };
    }

    public static boolean legacyWhile() { return legacyScan() && ACTIVE.get() != Mode.SCAN; }

    public static boolean legacyPositions() {
        return ACTIVE.isBound() && switch (ACTIVE.get()) {
            case SCAN, WHILE, JAVA, POSITIONS -> true;
            case BLOCKS, TRANSFORMERS, RECURRENT -> false;
        };
    }

    public static boolean legacyBlocks(String kind) {
        return ACTIVE.isBound() && switch (ACTIVE.get()) {
            case RECURRENT -> recurrentFactory(kind);
            case TRANSFORMERS -> !kind.equals("SelfAttention") && !kind.equals("CrossAttention");
            default -> true;
        };
    }

    public static boolean recurrentFactory(String kind) {
        return switch (kind) {
            case "RNNCell", "GRUCell", "LSTMCell", "BidirectionalRNN", "BidirectionalGRU", "BidirectionalLSTM" -> true;
            default -> false;
        };
    }

    public static boolean javaOnly() { return ACTIVE.isBound() && ACTIVE.get() == Mode.JAVA; }

    public static <T> T evaluate(Mode mode, Supplier<T> trace) {
        return ScopedValue.where(ACTIVE, mode).call(trace::get);
    }
}
