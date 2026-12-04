package io.github.pho001.synaptik.tensor.internal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation.NumericBinary;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.UnsignedKind;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation.RandomDraw;
import io.github.pho001.synaptik.tensor.ops.EncodedOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.List;
import java.util.Optional;

/** Native counter-to-bits law shared by compiled sampling and portable explicit-state graphs. */
public final class SplitMix64 {
    private SplitMix64() {}

    public interface Words<V> {
        V word(long bits);
        V add(V a, V b);
        V multiply(V a, V b);
        V xor(V a, V b);
        V shift(V a, int bits);
    }

    public static <V> V mix(Words<V> math, V key, V counter, V ordinal) {
        V z = math.add(key, math.multiply(math.word(0x9e3779b97f4a7c15L),
                math.add(math.add(counter, ordinal), math.word(1))));
        z = math.multiply(math.xor(z, math.shift(z, 30)), math.word(0xbf58476d1ce4e5b9L));
        z = math.multiply(math.xor(z, math.shift(z, 27)), math.word(0x94d049bb133111ebL));
        return math.xor(z, math.shift(z, 31));
    }

    public static final int DROPOUT_SHIFT = 11;

    public static long dropoutThreshold(double probability) {
        return (long) Math.ceil(Math.scalb(probability, Long.SIZE - DROPOUT_SHIFT));
    }

    public static int unitPrecision(DataType workType) {
        return workType == DataType.FLOAT64 ? 53 : 24;
    }

    /** Returns data, mask and successor for fixed dropout with an ordinary INT64[2] cursor. */
    public static List<Tensor> fixedDropout(Tensor input, Tensor state, double probability) {
        var descriptor = input.descriptor();
        var shape = descriptor.shape();
        var type = descriptor.dataType();
        if (descriptor.hasLogicalFormat() || !shape.isRanked())
            throw new IllegalArgumentException("Explicit Dropout composition requires ranked ordinary floating data");
        long fixedCount = shape.isFullyStatic() ? shape.elementCount() : -1;
        if (fixedCount == 0) return List.of(input, Tensor.full(shape, ScalarValue.bool(true)), state);
        var sizes = fixedCount < 0 ? RuntimeShapeOps.shape(input) : null;
        var count = sizes == null ? Tensor.scalar(ScalarValue.int64(fixedCount)) : sizes.prod(0);
        var key = state.select(0, 0);
        var counter = unsigned(state.select(0, 1));
        var next = successor(key, counter, count);
        if (probability == 0) {
            var mask = sizes == null ? Tensor.full(shape, ScalarValue.bool(true))
                    : RuntimeShapeOps.full(sizes, ScalarValue.bool(true), shape);
            return List.of(input, mask, next);
        }
        var ordinal = sizes == null ? Tensor.iota(Shape.of(fixedCount), 0, DataType.INT64).reshape(shape)
                : RuntimeShapeOps.reshape(RuntimeShapeOps.iota(count), sizes, true, shape);
        var sample = TENSOR.shift(bits(key, counter, ordinal), DROPOUT_SHIFT);
        var mask = signed(sample).greaterOrEqual(Tensor.scalar(ScalarValue.int64(dropoutThreshold(probability))));
        var work = type == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        var scale = work == DataType.FLOAT64 ? ScalarValue.float64(1 - probability)
                : ScalarValue.float32((float) (1 - probability));
        var scaled = input.cast(work).div(scale);
        var output = Tensor.where(mask, scaled, Tensor.scalar(ScalarValue.zero(work))).cast(type);
        return List.of(output, mask, next);
    }

    /** Same tensor arithmetic for a validated runtime ratio, training predicate and optional override key. */
    public static List<Tensor> dropoutWithMode(Tensor input, Tensor ratio, Tensor active, Tensor validation,
                                                 Tensor state, Optional<Long> seed) {
        var shape = input.descriptor().shape();
        var type = input.descriptor().dataType();
        var ratioType = ratio.descriptor().dataType();
        long fixedCount = shape.isFullyStatic() ? shape.elementCount() : -1;
        var sizes = fixedCount < 0 ? RuntimeShapeOps.shape(input) : null;
        var count = sizes == null ? Tensor.scalar(ScalarValue.int64(fixedCount)) : sizes.prod(0);
        var ordinal = sizes == null ? Tensor.iota(Shape.of(fixedCount), 0, DataType.INT64).reshape(shape)
                : RuntimeShapeOps.reshape(RuntimeShapeOps.iota(count), sizes, true, shape);
        var key = state.select(0, 0);
        var counter = unsigned(state.select(0, 1).add(validation));
        var sampleKey = seed.isPresent() ? Tensor.scalar(ScalarValue.int64(seed.orElseThrow())) : key;
        var work = ratioType == DataType.FLOAT64 || type == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        var ratioWork = ratioType == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        var p = Tensor.where(active, ratio, Tensor.scalar(ScalarValue.zero(ratioType))).cast(ratioWork);
        double unit = Math.scalb(1.0, Long.SIZE - DROPOUT_SHIFT);
        var scale = ratioWork == DataType.FLOAT64 ? ScalarValue.float64(unit) : ScalarValue.float32((float) unit);
        // An active positive subnormal must never get a zero threshold, even with flushed arithmetic.
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var minimum = Tensor.where(active, Tensor.scalar(ScalarValue.int64(1)), zero);
        var threshold = p.mul(scale).ceil().cast(DataType.INT64).maximum(minimum);
        var mask = signed(TENSOR.shift(bits(sampleKey, counter, ordinal), DROPOUT_SHIFT)).greaterOrEqual(threshold);
        var denominator = Tensor.scalar(ScalarValue.one(work)).sub(p.cast(work));
        var dropped = Tensor.where(mask, input.cast(work).div(denominator), Tensor.scalar(ScalarValue.zero(work)));
        var data = Tensor.where(active, dropped.cast(type), input);
        var consumed = Tensor.where(active, count, zero);
        return List.of(data, mask, successor(key, counter, consumed));
    }

    /** Returns unit uniform samples and the exact successor, using the native working precision. */
    public static List<Tensor> uniform(Shape shape, DataType type, Tensor sizes, Tensor state) {
        return sample(shape, type, sizes, state, false, null);
    }

    /** Box-Muller pairs with the fixed native counter layout and no allocation for an extra odd lane. */
    public static List<Tensor> normal(Shape shape, DataType type, Tensor sizes, Tensor state) {
        return sample(shape, type, sizes, state, true, null);
    }

    public static List<Tensor> draw(RandomDraw draw, Tensor sizes, Tensor state) {
        return sample(draw.shape(), draw.dataType(), sizes, state, draw.normal(), draw);
    }

    private static List<Tensor> sample(Shape shape, DataType type, Tensor sizes, Tensor state, boolean normal, RandomDraw draw) {
        long count = sizes == null ? shape.elementCount() : -1;
        if (count == 0) {
            if (type.bitWidth() == 8) return List.of(Tensor.full(shape, ScalarValue.float32(0)).cast(type), state);
            return List.of(Tensor.full(shape, ScalarValue.zero(type)), state);
        }
        var key = state.select(0, 0);
        var counter = unsigned(state.select(0, 1));
        var work = type == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        var elements = sizes == null ? null : sizes.prod(0);
        var pairs = normal && elements != null ? PairCount.of(elements) : null;
        Tensor values;
        if (draw != null && RandomDrawLaw.constant(draw)) {
            var fill = number(work, draw.first());
            values = sizes == null ? Tensor.full(shape, fill) : RuntimeShapeOps.full(sizes, fill, shape);
        } else {
            var sampleKey = draw != null && draw.seed().isPresent()
                    ? Tensor.scalar(ScalarValue.int64(RandomDrawLaw.seedBits(draw.seed().orElseThrow()))) : key;
            if (normal) values = pairs == null ? normalSamples(shape, count, work, sampleKey, counter)
                    : normalSamples(shape, sizes, pairs, work, sampleKey, counter);
            else {
                var ordinal = sizes == null ? Tensor.iota(Shape.of(count), 0, DataType.INT64).reshape(shape)
                        : RuntimeShapeOps.reshape(RuntimeShapeOps.iota(elements), sizes, true, shape);
                values = unit(bits(sampleKey, counter, ordinal), work);
            }
            if (draw != null) values = RandomDrawLaw.rescale(draw, work, values, new DrawArithmetic(work));
        }
        var consumed = sizes == null ? Tensor.scalar(ScalarValue.int64(positions(count, normal)))
                : pairs == null ? elements : pairs.total().mul(ScalarValue.int64(2));
        return List.of(values.cast(type), successor(key, counter, consumed));
    }

    public static long positions(long count, boolean normal) {
        // Like the stored counter, this increment is interpreted modulo 2^64.
        return normal ? count + count % 2 : count;
    }

    private static Tensor normalSamples(Shape shape, long count, DataType work, Tensor key, Tensor counter) {
        long pairs = count / 2, tail = count % 2;
        var ordinal = Tensor.iota(Shape.of(pairs + tail), 0, DataType.INT64).mul(ScalarValue.int64(2));
        var sample = boxMuller(ordinal, work, key, counter);
        var real = sample.real();
        var radius = sample.radius();
        var sine = sample.sine();
        Tensor output = real;
        if (pairs > 0) {
            var left = tail == 0 ? real : real.sliceAxis(0, 0, pairs);
            var right = tail == 0 ? radius.mul(sine) : radius.sliceAxis(0, 0, pairs).mul(sine.sliceAxis(0, 0, pairs));
            output = Tensor.stack(1, left, right).reshape(Shape.of(pairs * 2));
            if (tail != 0) output = Tensor.concat(0, output, real.sliceAxis(0, pairs, pairs + 1));
        }
        return output.reshape(shape);
    }

    private record PairCount(Tensor full, Tensor total) {
        static PairCount of(Tensor elements) {
            var two = ScalarValue.int64(2);
            var full = new TensorProducer(NumericBinary.TRUNCATE_DIVIDE, List.of(elements, Tensor.scalar(two))).output(0);
            return new PairCount(full, full.add(elements.sub(full.mul(two))));
        }
    }

    private static Tensor normalSamples(Shape shape, Tensor sizes, PairCount pairs, DataType work, Tensor key, Tensor counter) {
        var two = ScalarValue.int64(2);
        var sample = boxMuller(RuntimeShapeOps.iota(pairs.total()).mul(two), work, key, counter);
        var start = Tensor.full(Shape.of(1), ScalarValue.int64(0));
        var boundary = pairs.full().expandDims(0);
        var left = RuntimeShapeOps.slice(sample.real(), start, boundary, null, null);
        var prefix = left.descriptor().shape();
        var radius = RuntimeShapeOps.slice(sample.radius(), start, boundary, null, null, prefix);
        var sine = RuntimeShapeOps.slice(sample.sine(), start, boundary, null, null, prefix);
        var even = RuntimeShapeOps.reshape(Tensor.stack(1, left, radius.mul(sine)),
                pairs.full().mul(two).expandDims(0), true);
        var tail = RuntimeShapeOps.slice(sample.real(), boundary, pairs.total().expandDims(0), null, null);
        return RuntimeShapeOps.reshape(Tensor.concat(0, even, tail), sizes, true, shape);
    }

    private record BoxMuller(Tensor real, Tensor radius, Tensor sine) {}

    private static BoxMuller boxMuller(Tensor ordinal, DataType work, Tensor key, Tensor counter) {
        // Generate the two words together so each pair shares one vector mixer and its constants.
        var lanes = Tensor.stack(1, ordinal, ordinal.add(ScalarValue.int64(1)));
        int precision = unitPrecision(work);
        var mantissas = signed(TENSOR.shift(bits(key, counter, lanes), Long.SIZE - precision)).cast(work);
        var step = Tensor.scalar(number(work, Math.scalb(1.0, -precision)));
        var radial = mantissas.select(1, 0).add(ScalarValue.one(work)).mul(step);
        var angular = mantissas.select(1, 1).mul(step);
        var radius = radial.log().mul(number(work, -2)).sqrt();
        Tensor cosine, sine;
        if (work == DataType.FLOAT64) {
            var phase = SignalPhase.ofTurns(angular);
            cosine = phase.cosine();
            sine = phase.sine();
        } else {
            var angle = angular.mul(number(work, 2 * Math.PI));
            cosine = angle.cos();
            sine = angle.sin();
        }
        return new BoxMuller(radius.mul(cosine), radius, sine);
    }

    private static Tensor unit(Tensor words, DataType work) {
        int precision = unitPrecision(work);
        var mantissa = signed(TENSOR.shift(words, Long.SIZE - precision)).cast(work);
        return mantissa.mul(number(work, Math.scalb(1.0, -precision)));
    }

    private static ScalarValue number(DataType work, double value) {
        return work == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value);
    }

    private record DrawArithmetic(DataType work) implements RandomDrawLaw.Arithmetic<Tensor> {
        @Override public Tensor number(double value) { return Tensor.scalar(SplitMix64.number(work, value)); }
        @Override public Tensor add(Tensor a, Tensor b) { return a.add(b); }
        @Override public Tensor subtract(Tensor a, Tensor b) { return a.sub(b); }
        @Override public Tensor multiply(Tensor a, Tensor b) { return a.mul(b); }
        @Override public Tensor maximum(Tensor a, Tensor b) { return a.maximum(b); }
        @Override public Tensor minimum(Tensor a, Tensor b) { return a.minimum(b); }
    }

    private static Tensor bits(Tensor key, Tensor counter, Tensor ordinal) {
        return mix(TENSOR, unsigned(key), counter, unsigned(ordinal));
    }

    private static Tensor successor(Tensor key, Tensor counter, Tensor count) {
        return Tensor.stack(0, key, signed(TENSOR.add(counter, unsigned(count))));
    }

    private static Tensor unsigned(Tensor value) {
        return bitCast(value, new TensorDescriptor(EncodedDataType.UINT64, Shape.scalar()));
    }

    private static Tensor signed(Tensor value) {
        return bitCast(value, new TensorDescriptor(DataType.INT64, Shape.scalar()));
    }

    private static Tensor bitCast(Tensor value, TensorDescriptor target) {
        return new TensorProducer(new IndexOperation.LogicalBitCast(value.descriptor().withShape(Shape.scalar()), target),
                List.of(value)).output(0);
    }

    private static final Words<Tensor> TENSOR = new Words<>() {
        @Override public Tensor word(long bits) { return unsigned(Tensor.scalar(ScalarValue.int64(bits))); }
        @Override public Tensor add(Tensor a, Tensor b) { return EncodedOps.unsignedBinary(a, b, UnsignedKind.ADD); }
        @Override public Tensor multiply(Tensor a, Tensor b) { return EncodedOps.unsignedBinary(a, b, UnsignedKind.MUL); }
        @Override public Tensor xor(Tensor a, Tensor b) { return EncodedOps.unsignedBinary(a, b, UnsignedKind.XOR); }
        @Override public Tensor shift(Tensor a, int bits) { return EncodedOps.unsignedBinary(a, word(bits), UnsignedKind.SHIFT_RIGHT); }
    };
}
