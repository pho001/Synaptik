package io.github.pho001.synaptik.tensor.ops;
import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.SplitMix64;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredInference;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import java.util.Objects;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Optional;
/**
 * Lazy stochastic factories with explicit, immutable key/counter state.
 * Sampling returns successor state rather than mutating a Java RNG. Reusing an input state
 * describes the same stream; callers advance a stream by retaining its returned state.
 * Random state and Boolean masks are not differentiable; dropout propagates input gradients
 * through its retained mask and inverse keep-probability scale.
 *
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUniform"}
 *
 * @see GraphRngState
 */
public final class RandomOps {
    private RandomOps() {}
    /**
     * Samples unit-uniform floating values from explicit graph RNG state, returning samples and successor state without consuming ambient state.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUniform"}
     * @param shape requested output shape
     * @param dataType requested floating sample dtype
     * @param state explicit graph RNG state; its tensor descriptor must be INT64[2]
     * @return requested-shape floating samples and successor RNG state
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static RandomResult uniform(Shape shape, DataType dataType, GraphRngState state) {
        var producer = new TensorProducer(new StructuredOperation.RandomUniform(shape, dataType),
                List.of(Objects.requireNonNull(state, "state").tensor()));
        return new RandomResult(producer.output(0), GraphRngState.fromTensor(producer.output(1)));
    }

    /**
     * Decomposes a unit-uniform draw into ordinary tensor operations with an explicit key/counter.
     * The stored samples and successor match {@link #uniform}; no provider RNG is required.
     *
     * @param shape ranked result shape
     * @param dtype ordinary floating dtype, including both native FLOAT8 formats
     * @param sizes actual INT64 shape vector for symbolic extents, or null for a fixed shape
     * @param state explicit INT64[2] RNG state
     * @return samples and exact successor
     */
    public static RandomResult uniformComposition(Shape shape, DataType dtype, Tensor sizes, GraphRngState state) {
        return unitComposition(shape, dtype, sizes, state, false);
    }
    /**
     * Samples standard-normal floating values from explicit graph RNG state; sampling occurs at execution, not on the host.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opNormal"}
     * @param shape requested output shape
     * @param dataType requested floating sample dtype
     * @param state explicit graph RNG state; its tensor descriptor must be INT64[2]
     * @return requested-shape floating samples and successor RNG state
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static RandomResult normal(Shape shape, DataType dataType, GraphRngState state) {
        var producer = new TensorProducer(new StructuredOperation.RandomNormal(shape, dataType),
                List.of(Objects.requireNonNull(state, "state").tensor()));
        return new RandomResult(producer.output(0), GraphRngState.fromTensor(producer.output(1)));
    }

    /** Samples uniform values in FLOAT32, then rounds to the supplied logical floating format. */
    public static RandomResult uniformEncoded(Shape shape, EncodedDataType format, GraphRngState state) {
        return encodedSamples(shape, format, state, false);
    }

    /** Samples standard-normal values in FLOAT32, then rounds to the supplied logical floating format. */
    public static RandomResult normalEncoded(Shape shape, EncodedDataType format, GraphRngState state) {
        return encodedSamples(shape, format, state, true);
    }

    private static RandomResult encodedSamples(Shape shape, EncodedDataType format, GraphRngState state, boolean normal) {
        if (Objects.requireNonNull(format, "format").unsigned())
            throw new IllegalArgumentException("Encoded random samples require a floating format");
        var samples = normal ? normal(shape, DataType.FLOAT32, state) : uniform(shape, DataType.FLOAT32, state);
        var values = EncodedOps.cast(samples.output(), format, null, false, IndexOperation.CastRounding.NEAREST);
        return new RandomResult(values, samples.nextState());
    }

    /**
     * Decomposes a normal draw with the native Box-Muller pairing and exact cursor advancement.
     * An odd output count consumes the entire last pair; an empty output consumes nothing.
     *
     * @param shape ranked result shape
     * @param dtype ordinary floating dtype, including both native FLOAT8 formats
     * @param sizes actual INT64 shape vector for symbolic extents, or null for a fixed shape
     * @param state explicit INT64[2] RNG state
     * @return normally distributed samples and exact successor
     */
    public static RandomResult normalComposition(Shape shape, DataType dtype, Tensor sizes, GraphRngState state) {
        return unitComposition(shape, dtype, sizes, state, true);
    }

    private static RandomResult unitComposition(Shape shape, DataType dtype, Tensor sizes, GraphRngState state, boolean normal) {
        samplingSizes(shape, sizes);
        if (!dtype.isFloating()) throw new IllegalArgumentException("Explicit random composition requires floating output");
        var cursor = Objects.requireNonNull(state, "state").tensor();
        var results = normal ? SplitMix64.normal(shape, dtype, sizes, cursor) : SplitMix64.uniform(shape, dtype, sizes, cursor);
        return new RandomResult(results.getFirst(), GraphRngState.fromTensor(results.getLast()));
    }

    /**
     * Draws parameterized uniform or normal samples from explicit graph RNG state.
     *
     * @param shape output shape, equal to the template shape when provided
     * @param dtype floating output element type
     * @param normal true for a normal draw, false for a uniform draw
     * @param first mean or lower bound
     * @param second standard deviation or upper bound
     * @param seed optional float stream key override
     * @param like optional shape template, or null for a draw with no template
     * @param state explicit graph RNG state
     * @return samples and successor RNG state
     */
    public static RandomResult draw(Shape shape, DataType dtype, boolean normal, float first, float second,
                                    Optional<Float> seed, Tensor like, GraphRngState state) {
        Tensor rng = Objects.requireNonNull(state, "state").tensor();
        var producer = new TensorProducer(new StructuredOperation.RandomDraw(shape, dtype, normal, first, second,
                seed, like != null), like == null ? List.of(rng) : List.of(like, rng));
        return new RandomResult(producer.output(0), GraphRngState.fromTensor(producer.output(1)));
    }

    /**
     * Decomposes a parameterized draw with an explicit key/counter and independently specified extents.
     * The optional stream override changes sampling, not the key in the successor.
     *
     * @param draw ranked native sampling descriptor
     * @param sizes actual INT64 shape vector for symbolic extents, or null for a fixed shape
     * @param state explicit INT64[2] RNG state
     * @return samples in the requested interval or normal law and exact successor
     */
    public static RandomResult drawComposition(StructuredOperation.RandomDraw draw, Tensor sizes, GraphRngState state) {
        samplingSizes(draw.shape(), sizes);
        var results = SplitMix64.draw(draw, sizes, Objects.requireNonNull(state, "state").tensor());
        return new RandomResult(results.getFirst(), GraphRngState.fromTensor(results.getLast()));
    }

    private static void samplingSizes(Shape shape, Tensor sizes) {
        if (!shape.isRanked() || (sizes == null) != shape.isFullyStatic())
            throw new IllegalArgumentException("Explicit sampling requires ranked output and a size vector only for symbolic extents");
        if (sizes != null && !sizes.descriptor().equals(new TensorDescriptor(DataType.INT64, Shape.of(shape.rank()))))
            throw new IllegalArgumentException("Explicit sampling sizes require an INT64 vector with one extent per axis");
    }

    /**
     * Applies fixed-probability inverted dropout to floating input. Each element consumes one
     * RNG position, even at zero probability. Reusing a state reuses the same random stream.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opDropout"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param probability finite probability of dropping an element, in [0, 1)
     * @param state explicit graph RNG state; its tensor descriptor must be INT64[2]
     * @return same-shape, same-dtype output and successor state
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static DropoutResult dropout(Tensor input, double probability, GraphRngState state) {
        Objects.requireNonNull(input, "input");
        if (!input.descriptor().dataType().isFloating()) throw new IllegalArgumentException("dropout input data type must be floating: " + input.descriptor().dataType());
        if (!Double.isFinite(probability) || probability < 0 || probability >= 1)
            throw new IllegalArgumentException("probability must be finite and in [0.0, 1.0): " + probability);
        return Objects.requireNonNull(state, "state").dropout(input, probability);
    }

    /**
     * Decomposes fixed dropout into ordinary tensor operations for an explicit key/counter.
     * Unlike {@link #dropoutWithMode}, this advances by the element count even at zero probability.
     *
     * @param input ranked, ordinary floating data
     * @param probability finite drop probability in [0, 1)
     * @param state explicit INT64[2] RNG state
     * @return data, Boolean keep mask and exact successor state
     */
    public static DynamicDropoutResult dropoutComposition(Tensor input, double probability, GraphRngState state) {
        var operation = new StructuredOperation.Dropout(probability);
        var random = Objects.requireNonNull(state, "state").tensor();
        if (!input.descriptor().dataType().isFloating())
            throw new IllegalArgumentException("Dropout input must be floating");
        var results = SplitMix64.fixedDropout(input, random, operation.probability());
        return new DynamicDropoutResult(results.get(0), results.get(1), GraphRngState.fromTensor(results.get(2)));
    }

    /**
     * Applies dynamic inverted dropout with a floating scalar ratio and a Boolean scalar mode.
     * In inference mode or at zero ratio the output is unchanged, the mask is all true, and
     * the counter does not advance. Otherwise one RNG position is consumed per element.
     *
     * @param input floating input tensor
     * @param ratio floating scalar drop probability, validated in [0, 1) at execution when training
     * @param trainingMode Boolean scalar indicating whether dropout is enabled
     * @param state explicit graph RNG state
     * @param seed optional sampling key override; the successor always retains the key from state
     * @return data, Boolean mask and successor RNG state from one producer
     */
    public static DynamicDropoutResult dropoutWithMode(Tensor input, Tensor ratio, Tensor trainingMode,
                                                       GraphRngState state, Optional<Long> seed) {
        var producer = new TensorProducer(new StructuredOperation.DropoutWithMode(seed),
                List.of(input, ratio, trainingMode, Objects.requireNonNull(state, "state").tensor()));
        return new DynamicDropoutResult(producer.output(0), producer.output(1),
                GraphRngState.fromTensor(producer.output(2)));
    }

    /** Applies runtime dropout to encoded floating values without changing inactive element codes. */
    public static DynamicDropoutResult dropoutWithModeEncoded(Tensor input, Tensor ratio, Tensor trainingMode,
            GraphRngState state, Optional<Long> seed, boolean saturate) {
        var format = input.descriptor().encodedDataType().filter(value -> !value.unsigned())
                .orElseThrow(() -> new IllegalArgumentException("Encoded Dropout requires a floating data format"));
        var ratioFormat = ratio.descriptor().encodedDataType().orElse(null);
        if (ratioFormat != null && ratioFormat.unsigned()) throw new IllegalArgumentException("Dropout ratio must be floating");
        var workingRatio = ratioFormat == null ? ratio : decodeFloat(ratio);
        var dropout = dropoutWithMode(decodeFloat(input), workingRatio, trainingMode, state, seed);
        var ratioBits = storedRatioBits(workingRatio);
        var positive = ratioBits.greaterThan(Tensor.scalar(ScalarValue.zero(ratioBits.descriptor().dataType())));
        var value = EncodedOps.cast(dropout.output(), format, null, saturate, IndexOperation.CastRounding.NEAREST);
        return new DynamicDropoutResult(Tensor.where(trainingMode.logicalAnd(positive), value, input),
                dropout.mask(), dropout.nextState());
    }

    private static Tensor decodeFloat(Tensor input) {
        return EncodedOps.cast(input, null, DataType.FLOAT32, false, IndexOperation.CastRounding.NEAREST);
    }

    /**
     * Decomposes runtime-mode dropout with an explicit key/counter and preserves its exact stream.
     * Data (including runtime-rank intermediates) and scalar ratio use ordinary floating data types.
     *
     * @param input source floating data
     * @param ratio scalar probability, checked only when training
     * @param trainingMode scalar Boolean training flag
     * @param state explicit INT64[2] RNG state
     * @param seed optional sampling key override, not published as the successor key
     * @return data, Boolean mask and exact successor
     */
    public static DynamicDropoutResult dropoutWithModeComposition(Tensor input, Tensor ratio, Tensor trainingMode,
                                                                  GraphRngState state, Optional<Long> seed) {
        var cursor = Objects.requireNonNull(state, "state").tensor();
        var op = new StructuredOperation.DropoutWithMode(seed);
        StructuredInference.infer(op, List.of(input.descriptor(), ratio.descriptor(), trainingMode.descriptor(), cursor.descriptor()));
        if (!portableFloat(input.descriptor()) || !portableFloat(ratio.descriptor()))
            throw new IllegalArgumentException("Explicit runtime Dropout composition requires ordinary floating data and ratio");
        var ratioType = ratio.descriptor().dataType();
        var bits = storedRatioBits(ratio);
        var zero = Tensor.scalar(ScalarValue.zero(bits.descriptor().dataType()));
        var minusZero = Tensor.scalar(switch (ratioType) {
            case FLOAT64 -> ScalarValue.int64(Long.MIN_VALUE);
            case FLOAT32 -> ScalarValue.int32(Integer.MIN_VALUE);
            default -> ScalarValue.int32(-(1 << (ratioType.bitWidth() - 1)));
        });
        var belowOne = bits.lessThan(storedRatioBits(Tensor.scalar(ScalarValue.one(ratioType))));
        var valid = belowOne.logicalAnd(bits.greaterOrEqual(zero).logicalOr(bits.equalTo(minusZero)));
        var active = trainingMode.logicalAnd(belowOne).logicalAnd(bits.greaterThan(zero));
        // Keep the guard live at zero input extent, through a scalar reshape checked by specialization.
        var admitted = trainingMode.logicalNot().logicalOr(valid);
        var zeroIndex = Tensor.scalar(ScalarValue.int64(0));
        var singleton = Tensor.where(admitted, Tensor.scalar(ScalarValue.int64(1)), zeroIndex).expandDims(0);
        var validation = RuntimeShapeOps.reshape(zeroIndex, singleton, true, Shape.of(1)).squeeze(0);
        var result = SplitMix64.dropoutWithMode(input, ratio, active, validation, cursor, seed);
        return new DynamicDropoutResult(result.get(0), result.get(1), GraphRngState.fromTensor(result.get(2)));
    }

    private static boolean portableFloat(TensorDescriptor type) {
        return !type.hasLogicalFormat() && type.dataType().isFloating();
    }

    /**
     * Lazy ports of a dynamic dropout operation.
     * @param output same-shape, same-dtype result
     * @param mask same-shape Boolean keep mask
     * @param nextState explicit successor RNG state
     */
    public record DynamicDropoutResult(Tensor output, Tensor mask, GraphRngState nextState) {
        /**
         * Pairs existing symbolic ports without evaluating them.
         * @param output dropout output expression
         * @param mask Boolean keep-mask expression
         * @param nextState successor state expression
         */
        public DynamicDropoutResult {
            Objects.requireNonNull(output, "output");
            Objects.requireNonNull(mask, "mask");
            Objects.requireNonNull(nextState, "nextState");
        }
    }

    /**
     * Propagates a dropout output cotangent to the data input using the saved forward mask,
     * without sampling or advancing an RNG. The ratio and mode must be the original forward
     * scalars. In inference mode or at zero ratio the pullback is the identity.
     *
     * @param gradient output cotangent, in the forward data dtype
     * @param mask saved Boolean mask, broadcast-compatible with the cotangent
     * @param ratio forward floating-point dropout ratio
     * @param trainingMode forward Boolean training mode
     * @return data input cotangent
     */
    public static Tensor dropoutPullback(Tensor gradient, Tensor mask, Tensor ratio, Tensor trainingMode) {
        DataType type = gradient.descriptor().dataType(), ratioType = ratio.descriptor().dataType();
        DataType work = type == DataType.FLOAT64 || ratioType == DataType.FLOAT64
                ? DataType.FLOAT64 : DataType.FLOAT32;
        Tensor ratioBits = storedRatioBits(ratio);
        Tensor active = trainingMode.logicalAnd(ratioBits.greaterThan(
                Tensor.scalar(ScalarValue.zero(ratioBits.descriptor().dataType()))));
        Tensor zero = Tensor.scalar(ScalarValue.zero(work));
        Tensor safeRatio = Tensor.where(active, ratio, Tensor.scalar(ScalarValue.zero(ratioType)));
        if (ratioType != DataType.FLOAT64 && ratioType != DataType.FLOAT32) safeRatio = safeRatio.cast(DataType.FLOAT32);
        if (safeRatio.descriptor().dataType() != work) safeRatio = safeRatio.cast(work);
        Tensor denominator = Tensor.scalar(ScalarValue.one(work)).sub(safeRatio);
        Tensor scaled = (type == work ? gradient : gradient.cast(work)).div(denominator);
        Tensor masked = Tensor.where(mask, scaled, zero);
        return Tensor.where(active, work == type ? masked : masked.cast(type), gradient);
    }

    // A stored positive subnormal can sample a false mask even if arithmetic flushes the ratio.
    private static Tensor storedRatioBits(Tensor ratio) {
        var type = ratio.descriptor().dataType();
        return switch (type) {
            case FLOAT64, FLOAT32 -> new TensorProducer(new ElementwiseOperation.BitCast(
                    type == DataType.FLOAT64 ? DataType.INT64 : DataType.INT32), List.of(ratio)).output(0);
            case FLOAT16, BFLOAT16, FLOAT8_E4M3, FLOAT8_E5M2 ->
                    new TensorProducer(new IndexOperation.LogicalBitCast(ratio.descriptor(),
                            new TensorDescriptor(type.bitWidth() == 16 ? NarrowInteger.INT16 : NarrowInteger.INT8,
                                    Shape.scalar())), List.of(ratio)).output(0).cast(DataType.INT32);
            default -> throw new IllegalArgumentException("dropout ratio must be floating");
        };
    }

    /**
     * Creates an exact INT64[2] graph RNG state from key and counter bit patterns.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opInitialState"}
     * @param key RNG stream key, interpreted as its exact 64-bit pattern
     * @param counter initial stream counter, interpreted as its exact 64-bit pattern
     * @return lazy output with the shape and dtype described above
     * @see Tensor
     */
    public static Tensor initialState(long key, long counter) {
        return new TensorProducer(new StructuredOperation.RngState(key, counter), List.of()).output(0);
    }
    /**
     * Constructs the canonical dropout producer with ports output, Boolean mask and successor INT64[2] state in that order.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opDropoutProducer"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param probability finite probability of dropping an element, in [0, 1)
     * @param state explicit graph RNG state; its tensor descriptor must be INT64[2]
     * @return producer with the ordered ports described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static TensorProducer dropoutProducer(Tensor input, double probability, Tensor state) {
        Objects.requireNonNull(input, "input");
        if (!input.descriptor().dataType().isFloating())
            throw new IllegalArgumentException("dropout input data type must be floating: " + input.descriptor().dataType());
        StructuredOperation.Dropout operation = new StructuredOperation.Dropout(probability);
        return new TensorProducer(operation, List.of(input, Objects.requireNonNull(state, "state")));
    }
}
