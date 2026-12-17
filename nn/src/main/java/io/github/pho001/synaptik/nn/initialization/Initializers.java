package io.github.pho001.synaptik.nn.initialization;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E4M3Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E5M2Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Objects;
import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * Immutable initialization recipes. Symbolic construction never samples host values or allocates
 * element storage; the explicit StateInitializer route produces detached native-order host bytes.
 * Host and device generators are deterministic independently, not bitwise equivalent.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="initializationRecipes"}
 */
public final class Initializers {
    private static final RandomGeneratorFactory<RandomGenerator> HOST_RANDOM =
            RandomGeneratorFactory.of("L64X128MixRandom");
    private static final Initializer ZEROS = new Recipe(Kind.FILL, 0, 0, true);
    private static final Initializer ONES = new Recipe(Kind.FILL, 1, 0, true);
    private static final WeightInitializer GLOROT_UNIFORM = Initializers::glorotUniform;

    private Initializers() {}

    /**
     * Exact zero in every logical dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callInitializersZeros0"}
     * @return immutable cold recipe or fan-aware recipe selector; no state values are sampled
     */
    public static Initializer zeros() {
        return ZEROS;
    }

    /**
     * Exact one in every logical dtype, including canonical true for BOOL.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callInitializersOnes0"}
     * @return immutable cold recipe or fan-aware recipe selector; no state values are sampled
     */
    public static Initializer ones() {
        return ONES;
    }

    /**
     * A finite constant rounded directly to the requested floating format.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callInitializersConstant1"}
     * @param value finite floating fill constant, rounded to the requested logical dtype
     * @throws IllegalArgumentException if the constant is NaN or infinite
     * @return immutable cold recipe or fan-aware recipe selector; no state values are sampled
     */
    public static Initializer constant(double value) {
        finite(value, "value");
        return new Recipe(Kind.FILL, value, 0, false);
    }

    /**
     * Normal samples; a zero standard deviation is a constant fill, without a random stream.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callInitializersNormal2"}
     * @param mean finite center of the normal distribution before rounding to the requested floating dtype
     * @param standardDeviation finite nonnegative normal-distribution spread; zero produces a constant fill without a random stream
     * @throws IllegalArgumentException if either parameter is nonfinite or the deviation is negative
     * @return immutable cold recipe or fan-aware recipe selector; no state values are sampled
     */
    public static Initializer normal(double mean, double standardDeviation) {
        finite(mean, "mean");
        finite(standardDeviation, "standardDeviation");
        if (standardDeviation < 0) throw new IllegalArgumentException("standardDeviation must be nonnegative");
        return standardDeviation == 0 ? constant(mean) : new Recipe(Kind.NORMAL, mean, standardDeviation, false);
    }

    /**
     * Uniform samples between finite ordered bounds; equal bounds produce a constant fill.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callInitializersUniform2"}
     * @param lower finite lower uniform bound, no greater than upper; equality produces a constant fill
     * @throws IllegalArgumentException if bounds are nonfinite or lower exceeds upper
     * @param upper finite upper uniform bound, no less than lower; equality produces a constant fill
     * @return immutable cold recipe or fan-aware recipe selector; no state values are sampled
     */
    public static Initializer uniform(double lower, double upper) {
        finite(lower, "lower");
        finite(upper, "upper");
        if (lower > upper) throw new IllegalArgumentException("lower must not exceed upper");
        return lower == upper ? constant(lower) : new Recipe(Kind.UNIFORM, lower, upper, false);
    }

    /**
     * Layout-aware Glorot policy; the applying layer supplies its fan values.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callInitializersGlorotUniform0"}
     * @return immutable cold recipe or fan-aware recipe selector; no state values are sampled
     */
    public static WeightInitializer glorotUniform() { return GLOROT_UNIFORM; }

    /**
     * Returns zero-mean Glorot normal with deviation sqrt(2/(fanIn+fanOut)), or a fan-aware policy.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callInitializersGlorotNormal0"}
     * @return immutable cold recipe or fan-aware recipe selector; no state values are sampled
     */
    public static WeightInitializer glorotNormal() { return Initializers::glorotNormal; }

    /**
     * Returns ReLU-gain normal with deviation sqrt(2/fanIn), or a policy awaiting the actual fan-in.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callInitializersKaimingReluNormal0"}
     * @return immutable cold recipe or fan-aware recipe selector; no state values are sampled
     */
    public static WeightInitializer kaimingReluNormal() {
        return (fanIn, fanOut) -> kaimingReluNormal(fanIn);
    }

    /**
     * Returns ReLU-gain uniform with half-width sqrt(6/fanIn), or a fan-aware policy.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callInitializersKaimingReluUniform0"}
     * @return immutable cold recipe or fan-aware recipe selector; no state values are sampled
     */
    public static WeightInitializer kaimingReluUniform() {
        return (fanIn, fanOut) -> kaimingReluUniform(fanIn);
    }

    /**
     * Glorot uniform in [-sqrt(6/(fanIn+fanOut)), sqrt(6/(fanIn+fanOut))].
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callInitializersGlorotUniform2"}
     * @param fanIn positive number of incoming contributions per output for the actual parameter layout
     * @param fanOut positive number of outgoing contributions per input for the actual parameter layout
     * @throws IllegalArgumentException if either fan is not positive
     * @return immutable cold recipe or fan-aware recipe selector; no state values are sampled
     */
    public static Initializer glorotUniform(long fanIn, long fanOut) {
        positive(fanIn, "fanIn");
        positive(fanOut, "fanOut");
        return new Recipe(Kind.SYMMETRIC_UNIFORM, Math.sqrt(6.0 / ((double) fanIn + fanOut)), 0, false);
    }

    /**
     * Glorot normal with standard deviation sqrt(2/(fanIn+fanOut)).
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callInitializersGlorotNormal2"}
     * @param fanIn positive number of incoming contributions per output for the actual parameter layout
     * @param fanOut positive number of outgoing contributions per input for the actual parameter layout
     * @throws IllegalArgumentException if either fan is not positive
     * @return immutable cold recipe or fan-aware recipe selector; no state values are sampled
     */
    public static Initializer glorotNormal(long fanIn, long fanOut) {
        positive(fanIn, "fanIn");
        positive(fanOut, "fanOut");
        return normal(0, Math.sqrt(2.0 / ((double) fanIn + fanOut)));
    }

    /**
     * Fan-in Kaiming normal for ReLU (gain sqrt(2)); no weight orientation is inferred.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callInitializersKaimingReluNormal1"}
     * @param fanIn positive number of incoming contributions per output for the actual parameter layout
     * @throws IllegalArgumentException if fanIn is not positive
     * @return immutable cold recipe or fan-aware recipe selector; no state values are sampled
     */
    public static Initializer kaimingReluNormal(long fanIn) {
        positive(fanIn, "fanIn");
        return normal(0, Math.sqrt(2.0 / fanIn));
    }

    /**
     * Fan-in Kaiming uniform for ReLU in [-sqrt(6/fanIn), sqrt(6/fanIn)].
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callInitializersKaimingReluUniform1"}
     * @param fanIn positive number of incoming contributions per output for the actual parameter layout
     * @throws IllegalArgumentException if fanIn is not positive
     * @return immutable cold recipe or fan-aware recipe selector; no state values are sampled
     */
    public static Initializer kaimingReluUniform(long fanIn) {
        positive(fanIn, "fanIn");
        return new Recipe(Kind.SYMMETRIC_UNIFORM, Math.sqrt(6.0 / fanIn), 0, false);
    }

    /**
     * Uses the initialization seed as the exact RNG key, with an unconsumed zero counter.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callInitializersRng0"}
     * @return immutable cold recipe or fan-aware recipe selector; no state values are sampled
     */
    public static Initializer rng() { return Rng.INSTANCE; }

    private enum Rng implements Initializer {
        INSTANCE;

        private static void validate(Shape shape, DataType type) {
            if (type != DataType.INT64 || !Shape.of(2).equals(shape))
                throw new IllegalArgumentException("RNG state must be INT64[2]");
        }

        /**
         * Produces detached native-order host bytes for the exact declared state descriptor.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="initializationRecipes"}
         * @param shape ordered logical input extents, each positive; axis order is preserved
         * @param type logical runtime input dtype, separate from the model parameter dtype
         * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
         * @return lazy tensor expression with the documented dtype and shape, not evaluated element storage
         */
        @Override public Tensor initialize(Shape shape, DataType type, long seed) {
            validate(shape, type);
            return GraphRngState.initial(seed, 0).tensor();
        }

        @Override public byte[] initialize(StateEntry entry, long seed) {
            validate(entry.descriptor().shape(), entry.descriptor().dataType());
            return ByteBuffer.allocate(2 * Long.BYTES).order(ByteOrder.nativeOrder())
                    .putLong(seed).putLong(0).array();
        }
    }

    private enum Kind { FILL, UNIFORM, SYMMETRIC_UNIFORM, NORMAL }

    private record Recipe(Kind kind, double first, double second, boolean allTypes) implements Initializer {
        private void validate(DataType dataType) {
            Objects.requireNonNull(dataType, "dataType");
            if (!allTypes && !dataType.isFloating()) {
                throw new IllegalArgumentException("Initializer requires a floating dtype: " + dataType);
            }
        }

        @Override
        public Tensor initialize(Shape shape, DataType dataType, long seed) {
            Objects.requireNonNull(shape, "shape");
            validate(dataType);
            if (kind == Kind.FILL) return Tensor.full(shape, scalar(first, dataType));
            DataType working = dataType == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
            GraphRngState state = GraphRngState.initial(seed, 0);
            Tensor samples = kind == Kind.NORMAL
                    ? RandomOps.normal(shape, working, state).output()
                    : RandomOps.uniform(shape, working, state).output();
            Tensor result = switch (kind) {
                case NORMAL -> {
                    Tensor scaled = second == 1 ? samples : samples.mul(scalar(second, working));
                    yield first == 0 ? scaled : scaled.add(scalar(first, working));
                }
                case SYMMETRIC_UNIFORM -> samples.mul(scalar(2, working))
                        .sub(scalar(1, working)).mul(scalar(first, working));
                case UNIFORM -> {
                    double width = working == DataType.FLOAT64 ? second - first : (float) second - (float) first;
                    if (Double.isFinite(width)) {
                        yield samples.mul(scalar(width, working)).add(scalar(first, working));
                    }
                    // Convex interpolation avoids an overflowing upper-lower for finite endpoints.
                    yield samples.mul(scalar(second, working))
                            .add(samples.neg().add(scalar(1, working)).mul(scalar(first, working)));
                }
                case FILL -> throw new AssertionError("Fill handled above");
            };
            return working == dataType ? result : result.cast(dataType);
        }

        @Override
        public byte[] initialize(StateEntry entry, long seed) {
            DataType dataType = entry.descriptor().dataType();
            validate(dataType);
            byte[] bytes = new byte[byteSize(entry)];
            if (bytes.length == 0 || (kind == Kind.FILL && Double.doubleToRawLongBits(first) == 0)) return bytes;
            ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
            long count = entry.descriptor().shape().elementCount();
            if (kind == Kind.FILL) {
                ScalarValue value = scalar(first, dataType);
                for (long index = 0; index < count; index++) putScalar(buffer, value);
                return bytes;
            }
            RandomGenerator random = HOST_RANDOM.create(seed);
            double width = second - first;
            for (long index = 0; index < count; index++) {
                double value = switch (kind) {
                    case NORMAL -> random.nextGaussian() * second + first;
                    // Preserve the original model defaults' seeded draws and arithmetic exactly.
                    case SYMMETRIC_UNIFORM -> (random.nextDouble() * 2.0 - 1.0) * first;
                    case UNIFORM -> {
                        double unit = random.nextDouble();
                        // The width is shared by all draws; interpolation handles overflow.
                        yield Double.isFinite(width) ? unit * width + first
                                : (1.0 - unit) * first + unit * second;
                    }
                    case FILL -> throw new AssertionError("Fill handled above");
                };
                putFloating(buffer, dataType, value, kind == Kind.SYMMETRIC_UNIFORM);
            }
            return bytes;
        }
    }

    private static ScalarValue scalar(double value, DataType dataType) {
        return CastValueConversions.convert(ScalarValue.float64(value), dataType);
    }

    private static void putScalar(ByteBuffer buffer, ScalarValue value) {
        switch (value.dataType()) {
            case FLOAT64 -> buffer.putDouble(value.float64Value());
            case FLOAT32 -> buffer.putFloat(value.float32Value());
            case FLOAT16 -> buffer.putShort(value.float16Bits());
            case BFLOAT16 -> buffer.putShort(value.bfloat16Bits());
            case FLOAT8_E4M3 -> buffer.put(value.float8E4m3Bits());
            case FLOAT8_E5M2 -> buffer.put(value.float8E5m2Bits());
            case INT32 -> buffer.putInt(value.int32Value());
            case INT64 -> buffer.putLong(value.int64Value());
            case BOOL -> buffer.put((byte) (value.booleanValue() ? 1 : 0));
        }
    }

    private static void putFloating(ByteBuffer buffer, DataType dataType, double value, boolean legacyGlorot) {
        switch (dataType) {
            case FLOAT64 -> buffer.putDouble(value);
            case FLOAT32 -> buffer.putFloat((float) value);
            case FLOAT16 -> buffer.putShort(legacyGlorot
                    ? Float16Bits.fromFloat((float) value) : Float16Bits.fromDouble(value));
            case BFLOAT16 -> buffer.putShort(BFloat16Bits.fromFloat((float) value));
            case FLOAT8_E4M3 -> buffer.put(Float8E4M3Bits.fromDouble(value));
            case FLOAT8_E5M2 -> buffer.put(Float8E5M2Bits.fromDouble(value));
            default -> throw new AssertionError("Nonfloating dtype validated above");
        }
    }

    private static void finite(double value, String name) {
        if (!Double.isFinite(value)) throw new IllegalArgumentException(name + " must be finite");
    }

    private static void positive(long value, String name) {
        if (value <= 0) throw new IllegalArgumentException(name + " must be positive");
    }

    private static int byteSize(StateEntry entry) {
        long size = entry.byteSize();
        if (size > Integer.MAX_VALUE - 8) {
            throw new IllegalArgumentException("State is too large for a detached host snapshot: " + entry.name());
        }
        return (int) size;
    }
}
