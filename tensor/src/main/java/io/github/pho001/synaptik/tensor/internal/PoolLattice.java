package io.github.pho001.synaptik.tensor.internal;

import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolAxis;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolPadding;

/** Spatial window coordinates, independently of tensor storage and reduction dtype. */
public final class PoolLattice {
    private PoolLattice() {}

    public record Resolved(long before, long declaredAfter, long requiredAfter) {}

    public static Resolved resolve(PoolAxis axis, PoolPadding padding, long input, long positions) {
        long before = 0, after = 0;
        switch (padding) {
            case EXPLICIT -> {
                before = axis.before();
                after = axis.after();
            }
            case VALID -> { }
            case SAME_UPPER, SAME_LOWER -> {
                if (input == 0) return new Resolved(0, 0, 0);
                long total = Math.max(0, axis.effectiveKernel() - ((input - 1) % axis.stride() + 1));
                before = padding == PoolPadding.SAME_LOWER ? total - total / 2 : total / 2;
                after = total - before;
            }
        }
        long required = requiredTrailing(input, positions, axis.stride(), axis.effectiveKernel(), before);
        return new Resolved(before, after, required);
    }

    /** Physical padding needed after the final window, excluding any declared minimum. */
    public static long requiredTrailing(long input, long positions, long stride, long effective, long before) {
        return positions == 0 ? 0 : Math.max(0, Math.subtractExact(
                Math.addExact(Math.multiplyExact(positions - 1, stride), effective), Math.addExact(before, input)));
    }

    /** Constant offset for the runtime calculation of extra cells beyond the declared padding. */
    public static long extraTrailingOffset(PoolAxis axis) {
        return Math.subtractExact(axis.effectiveKernel() - axis.stride(), Math.addExact(axis.before(), axis.after()));
    }

    public static boolean canTrimCeiling(PoolAxis axis) {
        return axis.after() > axis.effectiveKernel() - axis.stride();
    }

    public static long trailingOffset(PoolAxis axis, boolean ceil) {
        long correction = (ceil ? axis.stride() : 1) - axis.effectiveKernel();
        return ceil && canTrimCeiling(axis) ? 0 : Math.addExact(axis.after(), correction);
    }

    public static long untrimmedCeiling(PoolAxis axis, long input) {
        long padded = Math.addExact(input, Math.addExact(axis.before(), axis.after()));
        return Math.addExact(1, Math.ceilDiv(padded - axis.effectiveKernel(), axis.stride()));
    }
}
