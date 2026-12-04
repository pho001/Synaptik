package io.github.pho001.synaptik.tensor.operation;

import java.util.function.LongFunction;

/** Batch-normalization statistics shared by the native lowering and portable graph writers. */
public final class BatchNormStatistics {
    private static final long SAMPLE_CORRECTION = 1;

    private BatchNormStatistics() {}

    /** Arithmetic in the operation's working dtype. */
    public enum Binary { ADD, DIVIDE, MULTIPLY, SUBTRACT }

    /** The same computation can be emitted into different numerical IRs. */
    public interface Arithmetic<V> {
        /** Applies a binary operation, allowing a scalar operand. */
        V binary(Binary operation, V left, V right);
        /** Sums over all non-channel dimensions, preserving the local representation of channel values. */
        V sum(V data);
        /** Aligns channel values for element-wise use with the full input. */
        V broadcastChannels(V channels);
    }

    /** Centered data, population variance and the two updated running statistics. */
    public record Training<V>(V centered, V mean, V variance, V nextMean, V nextVariance) {}

    /** Minimum sample count for training when the channel extent is nonzero. */
    public static long minimumSamples() { return SAMPLE_CORRECTION + 1; }

    /**
     * Computes batch statistics in one working dtype and updates the running values. Normalization
     * uses the population denominator; the running variance uses the unbiased sample denominator.
     * {@code denominator} receives a correction and supplies the sample count minus that correction,
     * cast to the working dtype. The caller admits the shape before evaluating this computation.
     */
    public static <V> Training<V> training(Arithmetic<V> math, V input, V runningMean, V runningVariance,
                                           V batchWeight, V one, LongFunction<V> denominator) {
        var n = denominator.apply(0);
        var mean = math.binary(Binary.DIVIDE, math.sum(input), n);
        var centered = math.binary(Binary.SUBTRACT, input, math.broadcastChannels(mean));
        var squareSum = math.sum(math.binary(Binary.MULTIPLY, centered, centered));
        var variance = math.binary(Binary.DIVIDE, squareSum, n);
        var unbiased = math.binary(Binary.DIVIDE, squareSum, denominator.apply(SAMPLE_CORRECTION));
        var oldWeight = math.binary(Binary.SUBTRACT, one, batchWeight);
        return new Training<>(centered, mean, variance, blend(math, runningMean, mean, oldWeight, batchWeight),
                blend(math, runningVariance, unbiased, oldWeight, batchWeight));
    }

    private static <V> V blend(Arithmetic<V> math, V running, V current, V oldWeight, V batchWeight) {
        return math.binary(Binary.ADD, math.binary(Binary.MULTIPLY, oldWeight, running),
                math.binary(Binary.MULTIPLY, batchWeight, current));
    }
}
