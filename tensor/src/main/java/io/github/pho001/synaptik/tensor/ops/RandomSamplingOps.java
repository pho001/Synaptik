package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.RandomResult;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;
import java.util.Objects;
import java.util.Optional;

/** Discrete samples from lazy tensor parameters and explicit graph RNG state. */
public final class RandomSamplingOps {
    private RandomSamplingOps() {}

    /** Samples Bernoulli values from the supplied stream, in the shape of {@code probabilities}. */
    public static RandomResult bernoulli(Tensor probabilities, DataType dtype, GraphRngState state) {
        return bernoulli(probabilities, dtype, Optional.empty(), state);
    }

    /**
     * Samples typed zeroes and ones from floating probabilities in [0, 1]. A present seed overrides
     * the stream key for this draw only. Every element, including endpoints, advances the counter.
     */
    public static RandomResult bernoulli(Tensor probabilities, DataType dtype, Optional<Float> seed,
                                         GraphRngState state) {
        requireFloating(probabilities, "Bernoulli probabilities");
        Objects.requireNonNull(dtype, "dtype");
        var p = probabilities.cast(DataType.FLOAT64);
        var valid = p.greaterOrEqual(real(0)).logicalAnd(p.lessOrEqual(real(1)));
        var validation = checkedZero(any(valid.logicalNot()));
        var draw = RandomOps.draw(p.descriptor().shape(), DataType.FLOAT64, false, 0, 1, seed, probabilities, state);
        var mask = draw.output().lessThan(p).logicalOr(validation.cast(DataType.BOOL));
        return new RandomResult(mask.cast(dtype), draw.nextState());
    }

    /** Draws class indices with replacement from each row of unnormalized log weights. */
    public static RandomResult multinomial(Tensor logits, long sampleSize, DataType dtype, GraphRngState state) {
        return multinomial(logits, sampleSize, dtype, Optional.empty(), state);
    }

    /**
     * Draws {@code sampleSize} class indices with replacement from each row of unnormalized log weights.
     * Negative infinity excludes a class; each row needs a finite log weight and cannot contain NaN or
     * positive infinity. A present seed overrides the stream key for this draw only, not the counter.
     */
    public static RandomResult multinomial(Tensor logits, long sampleSize, DataType dtype, Optional<Float> seed,
                                           GraphRngState state) {
        requireFloating(logits, "Multinomial log weights");
        var shape = logits.descriptor().shape();
        boolean runtimeRank = !shape.isRanked();
        if (runtimeRank) {
            // The shape vector itself must have exactly two lanes; preserving
            // its values makes this a checked view, not a change of layout.
            var sizes = RuntimeShapeOps.reshape(RuntimeShapeOps.shape(logits), integer(2).expandDims(0), true, Shape.of(2));
            logits = RuntimeShapeOps.reshape(logits, sizes, true);
            shape = logits.descriptor().shape();
        } else if (shape.rank() != 2) {
            throw new IllegalArgumentException("Multinomial log weights must have rank 2");
        }
        if (sampleSize < 0) throw new IllegalArgumentException("Multinomial sample size must be non-negative");
        if (dtype != DataType.INT32 && dtype != DataType.INT64)
            throw new IllegalArgumentException("Multinomial indices must be INT32 or INT64");
        var classDimension = shape.dimension(1);
        long classLimit = dtype == DataType.INT32 ? 1L << 31 : Long.MAX_VALUE;
        var staticClasses = classDimension.staticSize();
        if (staticClasses.isPresent() && (staticClasses.getAsLong() == 0 || staticClasses.getAsLong() > classLimit))
            throw new IllegalArgumentException("Multinomial class count must be positive and fit the index dtype");

        var classes = RuntimeShapeOps.extent(logits, 1);
        var outputShape = Shape.ofDimensions(shape.dimension(0), new StaticDimension(sampleSize));
        var scores = logits.cast(DataType.FLOAT64);
        var largest = scores.max(1, true);
        var negativeInfinity = real(Double.NEGATIVE_INFINITY);
        var invalid = any(scores.lessThan(real(Double.POSITIVE_INFINITY)).logicalNot())
                .logicalOr(any(largest.greaterThan(negativeInfinity).logicalNot()));
        if (staticClasses.isEmpty()) {
            invalid = invalid.logicalOr(classes.lessThan(integer(1)));
            if (dtype == DataType.INT32) invalid = invalid.logicalOr(classes.greaterThan(integer(classLimit)));
        }
        var validation = checkedZero(invalid);
        // Center in double precision before narrowing. Exp in float avoids external F64 math symbols;
        // accumulate the weights and compare thresholds in double to retain small increments.
        var weights = scores.sub(largest).cast(DataType.FLOAT32).exp().cast(DataType.FLOAT64);
        var cdf = weights.cumSum(1);
        var total = cdf.max(1, true);
        // When rank was checked at runtime, the native draw needs a dependency
        // on the actual batch extent; use the same broadcast already needed by the threshold.
        if (runtimeRank) total = total.expand(outputShape);
        var draw = RandomOps.draw(outputShape, DataType.FLOAT64, false, 0, 1, seed, runtimeRank ? total : null, state);
        var threshold = draw.output().mul(total);
        var indices = inverseCdf(cdf, threshold, classes.add(validation));
        // Backends can reassociate prefix sums. Never let rounding at a plateau select an excluded class.
        var supported = scores.gatherElements(indices, 1).greaterThan(negativeInfinity);
        var samples = Tensor.where(supported, indices, scores.argMax(1, true));
        return new RandomResult(samples.cast(dtype), draw.nextState());
    }

    private static Tensor inverseCdf(Tensor cdf, Tensor threshold, Tensor classes) {
        var shape = threshold.descriptor().shape();
        var initialLow = Tensor.full(shape, ScalarValue.int64(0));
        var initialHigh = classes.sub(integer(1)).expand(shape);
        // Carry a scalar upper bound on every interval width: the loop takes at most ceil(log2(C)) steps.
        var carry = List.of(classes, initialLow, initialHigh);
        var invariants = List.of(cdf, threshold);
        var condition = formals(carry, invariants);
        var body = formals(carry, invariants);
        var span = body.get(0);
        var low = body.get(1);
        var high = body.get(2);
        var pivot = low.add(halve(high.sub(low)));
        var past = body.get(3).gatherElements(pivot, 1).lessOrEqual(body.get(4));
        // Already-converged lanes must remain unchanged as other lanes continue searching.
        var moveLow = low.lessThan(high).logicalAnd(past);
        var next = List.of(halve(span.sub(integer(1))).add(integer(1)),
                Tensor.where(moveLow, pivot.add(integer(1)), low), Tensor.where(past, high, pivot));
        return While.apply(carry, invariants,
                FunctionBody.recomputing(condition, List.of(condition.getFirst().greaterThan(integer(1)))),
                FunctionBody.recomputing(body, next)).get(1);
    }

    private static List<Tensor> formals(List<Tensor> carry, List<Tensor> invariants) {
        return java.util.stream.Stream.concat(carry.stream(), invariants.stream())
                .map(value -> Tensor.input(value.descriptor())).toList();
    }

    private static Tensor halve(Tensor value) {
        return new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, List.of(value, integer(2))).output(0);
    }

    private static Tensor any(Tensor condition) {
        // Numeric ReduceMax exports on older opsets too; an empty reduction does not signal failure.
        return condition.cast(DataType.INT64).max().greaterThan(integer(0));
    }

    private static Tensor checkedZero(Tensor invalid) {
        // A checked Gather provides a runtime status on both backends and remains a standard ONNX op.
        return IndexOps.gather(Tensor.full(Shape.of(1), ScalarValue.int64(0)), invalid.cast(DataType.INT64), 0);
    }

    private static void requireFloating(Tensor value, String role) {
        if (!value.descriptor().dataType().isFloating()) throw new IllegalArgumentException(role + " must be floating");
    }

    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
    private static Tensor real(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
}
