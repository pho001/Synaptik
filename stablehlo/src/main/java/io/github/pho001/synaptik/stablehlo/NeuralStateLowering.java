package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.GruCell;
import io.github.pho001.synaptik.tensor.internal.RandomDrawLaw;
import io.github.pho001.synaptik.tensor.internal.SignalPhase;
import io.github.pho001.synaptik.tensor.internal.SplitMix64;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.IntStream;

import static io.github.pho001.synaptik.tensor.internal.SplitMix64.DROPOUT_SHIFT;

/** Named neural arithmetic and explicit, immutable stochastic/recurrent state transitions. */
final class NeuralStateLowering {
    private NeuralStateLowering() {}

    static List<MlirContext.Value> lower(MlirContext c, Operation op, List<MlirContext.Value> in,
                                         List<TensorDescriptor> out) {
        List<MlirContext.Value> values;
        if (op instanceof NeuralOperation neural) {
            DataType type = MlirContext.workType(out.getFirst().dataType());
            values = switch (neural) {
                case NeuralOperation.Softmax p -> List.of(normalize(c, in.getFirst(), type, p.axis(), false));
                case NeuralOperation.LogSoftmax p -> List.of(normalize(c, in.getFirst(), type, p.axis(), true));
                case NeuralOperation.LayerNorm p -> norm(c, in, type, p.normalizedShape(), p.epsilon(), false, false);
                case NeuralOperation.AffineLayerNorm p -> norm(c, in, type, p.normalizedShape(), p.epsilon(), false, true);
                case NeuralOperation.RmsNorm p -> norm(c, in, type, p.normalizedShape(), p.epsilon(), true, false);
                case NeuralOperation.AffineRmsNorm p -> norm(c, in, type, p.normalizedShape(), p.epsilon(), true, true);
                case NeuralOperation.BatchNormInference p -> batch(c, in, type, p.channelAxis(), p.epsilon(), null);
                case NeuralOperation.BatchNormTraining p -> batch(c, in, type, p.channelAxis(), p.epsilon(), p.momentum());
                case NeuralOperation.MeanSquaredError p -> {
                    var d = sub(c, c.convert(in.get(0), type), c.convert(in.get(1), type));
                    yield List.of(lossReduce(c, mul(c, d, d), p.reduction(), null));
                }
                case NeuralOperation.DenseCategoricalCrossEntropyWithLogits p -> categorical(c, in, type, p.axis(), p.reduction(), false, null);
                case NeuralOperation.IndexCategoricalCrossEntropyWithLogits p -> categorical(c, in, type, p.axis(), p.reduction(), true, p.ignoreIndex().orElse(null));
                case NeuralOperation.ScaledDotProductAttention p -> attention(c, in, type, out, p);
            };
        } else if (op instanceof StructuredOperation.RngState p) {
            values = List.of(c.concatenate(List.of(c.reshape(c.integer(p.key()), Shape.of(1)),
                    c.reshape(c.integer(p.counter()), Shape.of(1))), 0));
        } else if (op instanceof StructuredOperation.Dropout p) {
            values = dropout(c, in, p.probability());
        } else if (op instanceof StructuredOperation.DropoutWithMode p) {
            return dropoutWithMode(c, in, out, p);
        } else if (op instanceof StructuredOperation.RandomUniform p) {
            values = random(c, in.getFirst(), p.shape(), p.dataType(), false);
        } else if (op instanceof StructuredOperation.RandomNormal p) {
            values = random(c, in.getFirst(), p.shape(), p.dataType(), true);
        } else if (op instanceof StructuredOperation.RandomDraw p) {
            values = draw(c, in.getLast(), out.getFirst().shape(), p);
        } else if (op instanceof StructuredOperation.Rnn p) {
            values = recurrent(c, in, out, p.direction(), 1);
        } else if (op instanceof StructuredOperation.Gru p) {
            values = recurrent(c, in, out, p.direction(), 3);
        } else if (op instanceof StructuredOperation.Lstm p) {
            values = recurrent(c, in, out, p.direction(), 4);
        } else return null;
        var result = new ArrayList<MlirContext.Value>(out.size());
        for (int i = 0; i < out.size(); i++) result.add(c.finish(values.get(i), out.get(i)));
        return List.copyOf(result);
    }

    private static MlirContext.Value normalize(MlirContext c, MlirContext.Value input, DataType type, int axis, boolean logarithm) {
        var source = c.broadcastSource(input);
        long width = MlirContext.dim(input.shape(), axis);
        if (source != null && width > 1) {
            int sourceAxis = axis - (input.shape().rank() - source.shape().rank());
            if (sourceAxis < 0 || MlirContext.dim(source.shape(), sourceAxis) == 1) {
                // The captured graph still exposes the full independent logits to autodiff.
                // Only this machine program uses the uniform law on proven repeated lanes.
                var small = c.convert(source, type);
                var finite = c.one("is_finite", List.of(small), new TensorDescriptor(DataType.BOOL, small.shape()), "");
                var normal = c.number(type, logarithm ? -Math.log(width) : 1.0 / width, Shape.scalar());
                var invalid = c.number(type, Double.NaN, Shape.scalar());
                return c.broadcast(c.select(finite, normal, invalid), input.shape());
            }
        }
        return softmax(c, c.convert(input, type), axis, logarithm);
    }

    private static MlirContext.Value softmax(MlirContext c, MlirContext.Value x, int axis, boolean log) {
        var axes = List.of(axis);
        var posInf = number(c, x, Double.POSITIVE_INFINITY);
        var nan = any(c, c.compare("NE", x, x), axes);
        var positive = any(c, c.compare("EQ", x, posInf), axes);
        var maximum = c.reduce(x, axes, "maximum", scalar(x.dataType(), Double.NEGATIVE_INFINITY));
        var shifted = sub(c, x, restore(c, maximum, x.shape(), axes));
        var exp = c.unary("exponential", shifted);
        var total = restore(c, sum(c, exp, axes), x.shape(), axes);
        var normal = log ? sub(c, shifted, c.unary("log", total)) : div(c, exp, total);
        var exceptional = c.select(c.compare("EQ", x, posInf), number(c, x, Double.NaN),
                number(c, x, log ? Double.NEGATIVE_INFINITY : 0));
        normal = c.select(restore(c, positive, x.shape(), axes), exceptional, normal);
        return c.select(restore(c, nan, x.shape(), axes), number(c, x, Double.NaN), normal);
    }

    private static List<MlirContext.Value> norm(MlirContext c, List<MlirContext.Value> in, DataType type,
                                                Shape normalized, ScalarValue epsilon, boolean rms, boolean affine) {
        var x = c.convert(in.getFirst(), type);
        var axes = range(x.shape().rank() - normalized.rank(), x.shape().rank());
        var centered = rms ? x : sub(c, x, restore(c, mean(c, x, axes), x.shape(), axes));
        var variance = mean(c, mul(c, centered, centered), axes);
        var inverse = c.unary("rsqrt", add(c, variance, c.convert(c.scalar(epsilon), type)));
        var y = mul(c, centered, restore(c, inverse, x.shape(), axes));
        if (affine) {
            y = mul(c, y, c.convert(in.get(1), type));
            if (!rms) y = add(c, y, c.convert(in.get(2), type));
        }
        return List.of(y);
    }

    private static List<MlirContext.Value> batch(MlirContext c, List<MlirContext.Value> in, DataType type,
                                                 int axis, ScalarValue epsilon, ScalarValue momentum) {
        var x = c.convert(in.getFirst(), type);
        var scale = c.convert(in.get(1), type);
        var bias = c.convert(in.get(2), type);
        var runningMean = c.convert(in.get(3), type);
        var runningVariance = c.convert(in.get(4), type);
        var channels = List.of(axis);
        BatchNormStatistics.Training<MlirContext.Value> statistics = null;
        MlirContext.Value centered, variance;
        if (momentum == null) {
            centered = sub(c, x, c.broadcast(runningMean, x.shape(), channels));
            variance = runningVariance;
        } else {
            var axes = IntStream.range(0, x.shape().rank()).filter(a -> a != axis).boxed().toList();
            long n = domain(x.shape(), axes);
            statistics = BatchNormStatistics.training(new BatchArithmetic(c, x.shape(), axes, channels), x,
                    runningMean, runningVariance, c.convert(c.scalar(momentum), type), c.one(type, Shape.scalar()),
                    correction -> c.number(type, n - correction, Shape.scalar()));
            centered = statistics.centered();
            variance = statistics.variance();
        }
        var inverse = div(c, c.one(type, variance.shape()),
                c.unary("sqrt", add(c, variance, c.convert(c.scalar(epsilon), type))));
        var y = add(c, mul(c, mul(c, centered, c.broadcast(inverse, x.shape(), channels)),
                c.broadcast(scale, x.shape(), channels)), c.broadcast(bias, x.shape(), channels));
        return statistics == null ? List.of(y)
                : List.of(y, statistics.nextMean(), statistics.nextVariance(), statistics.mean(), inverse);
    }

    private record BatchArithmetic(MlirContext c, Shape shape, List<Integer> axes, List<Integer> channels)
            implements BatchNormStatistics.Arithmetic<MlirContext.Value> {
        @Override public MlirContext.Value binary(BatchNormStatistics.Binary kind, MlirContext.Value left, MlirContext.Value right) {
            return c.binary(switch (kind) {
                case ADD -> "add";
                case DIVIDE -> "divide";
                case MULTIPLY -> "multiply";
                case SUBTRACT -> "subtract";
            }, left, right);
        }

        @Override public MlirContext.Value sum(MlirContext.Value data) { return NeuralStateLowering.sum(c, data, axes); }
        @Override public MlirContext.Value broadcastChannels(MlirContext.Value value) { return c.broadcast(value, shape, channels); }
    }

    private static List<MlirContext.Value> categorical(MlirContext c, List<MlirContext.Value> in,
            DataType type, int axis, LossReduction reduction, boolean indexed, ScalarValue ignore) {
        var logits = c.convert(in.getFirst(), type);
        var target = in.get(1);
        var axes = List.of(axis);
        var sampleShape = NeuralInference.removeAxis(logits.shape(), axis);
        var active = ignore == null ? c.broadcast(c.bool(true), sampleShape)
                : c.compare("NE", target, c.scalar(ignore));
        if (indexed) {
            var index = c.convert(target, DataType.INT64);
            var inBounds = and(c, c.compare("GE", index, c.integer(0)),
                    c.compare("LT", index, c.integer(MlirContext.dim(logits.shape(), axis))));
            c.require(or(c, c.compare("EQ", active, c.bool(false)), inBounds),
                    "categorical cross entropy target index is outside the class domain");
        }
        // Ignore precedes all logit evaluation. Zero dense targets suppress exceptional terms.
        var safeLogits = indexed ? c.select(restore(c, active, logits.shape(), axes), logits,
                c.zero(type, logits.shape())) : logits;
        var maximum = c.reduce(safeLogits, axes, "maximum", scalar(type, Double.NEGATIVE_INFINITY));
        var shifted = sub(c, safeLogits, restore(c, maximum, logits.shape(), axes));
        var logSum = c.unary("log", sum(c, c.unary("exponential", shifted), axes));
        var nll = sub(c, restore(c, logSum, logits.shape(), axes), shifted);
        MlirContext.Value loss;
        MlirContext.Value count = null;
        if (indexed) {
            var indices = c.iota(logits.shape(), axis, target.dataType());
            var chosen = c.compare("EQ", indices, restore(c, target, logits.shape(), axes));
            loss = sum(c, c.select(chosen, nll, c.zero(type, logits.shape())), axes);
            loss = c.select(active, loss, c.zero(type, sampleShape));
            count = c.convert(sum(c, c.convert(active, DataType.INT64), range(0, sampleShape.rank())), type);
        } else {
            target = c.convert(target, type);
            var nonzero = c.compare("NE", target, c.zero(type, target.shape()));
            loss = sum(c, c.select(nonzero, mul(c, target, nll), c.zero(type, logits.shape())), axes);
        }
        return List.of(lossReduce(c, loss, reduction, count));
    }

    private static MlirContext.Value lossReduce(MlirContext c, MlirContext.Value x, LossReduction reduction,
                                                 MlirContext.Value count) {
        if (reduction == LossReduction.NONE) return x;
        var total = sum(c, x, range(0, x.shape().rank()));
        if (reduction == LossReduction.SUM) return total;
        return div(c, total, count == null ? c.number(x.dataType(), domain(x.shape(), range(0, x.shape().rank())), Shape.scalar()) : count);
    }

    private static List<MlirContext.Value> attention(MlirContext c, List<MlirContext.Value> in,
            DataType type, List<TensorDescriptor> out, NeuralOperation.ScaledDotProductAttention op) {
        Shape outputShape = out.getFirst().shape();
        int rank = outputShape.rank(), batchRank = rank - 2, qAxis = rank - 2, kAxis = rank - 1;
        long queryLength = MlirContext.dim(outputShape, qAxis);
        long keyLength = MlirContext.dim(in.get(1).shape(), in.get(1).shape().rank() - 2);
        long embedding = MlirContext.dim(in.getFirst().shape(), in.getFirst().shape().rank() - 1);
        long valueWidth = MlirContext.dim(outputShape, rank - 1);
        long[] scoreDims = MlirContext.dims(outputShape); scoreDims[kAxis] = keyLength;
        Shape scoreShape = Shape.of(scoreDims);
        if (keyLength == 0) return op.includeWeights()
                ? List.of(c.zero(type, outputShape), c.zero(type, scoreShape))
                : List.of(c.zero(type, outputShape));
        var q = c.broadcast(c.convert(in.get(0), type), batchMatrixShape(outputShape, queryLength, embedding));
        var k = c.broadcast(c.convert(in.get(1), type), batchMatrixShape(outputShape, keyLength, embedding));
        var v = c.broadcast(c.convert(in.get(2), type), batchMatrixShape(outputShape, keyLength, valueWidth));
        var eligible = in.size() == 4 ? c.broadcast(in.get(3), scoreShape) : c.broadcast(c.bool(true), scoreShape);
        if (op.parameters().causal()) eligible = and(c, eligible,
                c.compare("LE", c.iota(scoreShape, kAxis, DataType.INT64), c.iota(scoreShape, qAxis, DataType.INT64)));
        // Dot products are independent per query/key pair; mask before any row reduction.
        var mask = eligible;
        var batchAxes = range(0, batchRank);
        var scores = c.dotGeneral(q, k, batchAxes, batchAxes, List.of(kAxis), List.of(kAxis));
        var scale = op.parameters().scale().map(s -> c.convert(c.scalar(s), type))
                .orElseGet(() -> c.number(type, 1 / Math.sqrt(embedding), Shape.scalar()));
        scores = mul(c, scores, scale);
        var reduceAxes = List.of(kAxis);
        var maskedScores = c.select(mask, scores, number(c, scores, Double.NEGATIVE_INFINITY));
        var maximum = c.reduce(maskedScores, reduceAxes, "maximum", scalar(type, Double.NEGATIVE_INFINITY));
        var shifted = sub(c, maskedScores, restore(c, maximum, scoreShape, reduceAxes));
        var exponentials = c.select(mask, c.unary("exponential", shifted), c.zero(type, scoreShape));
        var denominator = restore(c, sum(c, exponentials, reduceAxes), scoreShape, reduceAxes);
        var weights = c.select(mask, div(c, exponentials, denominator), c.zero(type, scoreShape));
        MlirContext.Value result;
        if (in.size() == 3 && !op.parameters().causal()) {
            // All keys remain eligible, including zero-weight products with nonfinite values.
            result = c.dotGeneral(weights, v, batchAxes, batchAxes, List.of(kAxis), List.of(qAxis));
        } else {
            // Eligibility, not numeric zero, suppresses a query/key/value contribution.
            long[] productDims = new long[rank + 1];
            System.arraycopy(scoreDims, 0, productDims, 0, rank);
            productDims[rank] = valueWidth;
            Shape productShape = Shape.of(productDims);
            var scoreMap = range(0, rank);
            var valueMap = new ArrayList<Integer>(batchAxes);
            valueMap.add(kAxis); valueMap.add(rank);
            var expandedMask = c.broadcast(mask, productShape, scoreMap);
            var safeWeights = c.select(expandedMask, c.broadcast(weights, productShape, scoreMap),
                    c.zero(type, productShape));
            var safeValues = c.select(expandedMask, c.broadcast(v, productShape, valueMap),
                    c.zero(type, productShape));
            var product = mul(c, safeWeights, safeValues);
            result = c.reduce(product, reduceAxes, "add", scalar(type, -0.0));
        }
        return op.includeWeights() ? List.of(result, weights) : List.of(result);
    }

    // Every logical element consumes one counter position, including at probability zero.
    private static List<MlirContext.Value> dropout(MlirContext c, List<MlirContext.Value> in, double probability) {
        var input = in.getFirst();
        var key = stateWord(c, in.get(1), 0);
        var counter = stateWord(c, in.get(1), 1);
        long count = domain(input.shape(), range(0, input.shape().rank()));
        var next = nextState(c, key, counter, count);
        if (probability == 0 || count == 0)
            return List.of(input, c.one(DataType.BOOL, input.shape()), next);
        var ordinal = c.reshape(c.iota(Shape.of(count), 0, DataType.INT64), input.shape());
        var z = splitMix(c, key, counter, ordinal);
        // m / 2^53 >= p iff m >= ceil(p * 2^53); keep the exact mapping without private f64.
        var mask = c.compare("GE", shift(c, z, DROPOUT_SHIFT), c.integer(SplitMix64.dropoutThreshold(probability)));
        var x = c.work(input);
        var scaled = div(c, x, c.number(x.dataType(), 1 - probability, Shape.scalar()));
        var y = c.select(mask, scaled, c.zero(x.dataType(), input.shape()));
        return List.of(y, mask, next);
    }

    private static List<MlirContext.Value> dropoutWithMode(MlirContext c, List<MlirContext.Value> in,
            List<TensorDescriptor> out, StructuredOperation.DropoutWithMode op) {
        var input = in.getFirst();
        var ratio = in.get(1);
        var training = in.get(2);
        var state = in.get(3);
        var shape = input.shape();
        var scalar = Shape.scalar();

        // Compare the signed storage encodings so even flushed subnormals are classified
        // correctly. Positive finite encodings increase monotonically; -0 is separately valid.
        var bits = NativeIndexing.storage(c, ratio);
        var zero = NativeIndexing.storage(c, c.zero(ratio.dataType(), scalar));
        var one = NativeIndexing.storage(c, c.one(ratio.dataType(), scalar));
        var negativeZero = NativeIndexing.storage(c, c.number(ratio.dataType(), -0.0, scalar));
        var belowOne = c.compare("LT", bits, one);
        var nonnegative = c.binary("or", c.compare("GE", bits, zero), c.compare("EQ", bits, negativeZero));
        c.require(c.binary("or", c.unary("not", training), and(c, belowOne, nonnegative)),
                "Dropout ratio must be in [0, 1) when training");

        long count = shape.elementCount();
        if (count == 0) return List.of(input, c.one(DataType.BOOL, shape), state);
        var active = and(c, training, and(c, belowOne, c.compare("GT", bits, zero)));
        // Keep the sampling and state updates in a single region. The selected ratio is
        // always safe to evaluate, including when an inactive call supplies a NaN or infinity.
        var p = c.work(NativeIndexing.restore(c, c.select(active, bits, zero), ratio));
        var key = stateWord(c, state, 0);
        var counter = stateWord(c, state, 1);
        var sampleKey = op.seed().isPresent() ? c.integer(op.seed().orElseThrow()) : key;
        var ordinal = c.reshape(c.iota(Shape.of(count), 0, DataType.INT64), shape);
        var samples = shift(c, splitMix(c, sampleKey, counter, ordinal), DROPOUT_SHIFT);
        // Scale before rounding to preserve the exact threshold. A positive but flushed
        // ratio still has threshold at least 1; inactive calls get 0 and an all-true mask.
        var scaledRatio = mul(c, p, c.number(p.dataType(), Math.scalb(1.0, Long.SIZE - DROPOUT_SHIFT), scalar));
        var threshold = c.binary("maximum", c.convert(active, DataType.INT64),
                c.convert(c.unary("ceil", scaledRatio), DataType.INT64));
        var mask = c.compare("GE", samples, threshold);

        DataType work = p.dataType() == DataType.FLOAT64 ? DataType.FLOAT64 : MlirContext.workType(input.dataType());
        var denominator = sub(c, c.one(work, scalar), c.convert(p, work));
        var scaled = div(c, c.convert(input, work), denominator);
        var dropped = c.finish(c.select(mask, scaled, c.zero(work, shape)), out.getFirst());
        var y = NativeIndexing.selectStored(c, active, dropped, input);
        var next = nextState(c, key, counter, c.select(active, c.integer(count), c.integer(0)));
        return List.of(y, mask, next);
    }

    private static List<MlirContext.Value> random(MlirContext c, MlirContext.Value state,
                                                  Shape shape, DataType destination, boolean normal) {
        long count = shape.elementCount();
        DataType type = MlirContext.workType(destination);
        if (count == 0) return List.of(c.zero(type, shape), state);
        var key = stateWord(c, state, 0);
        var counter = stateWord(c, state, 1);
        var sample = unitRandom(c, key, counter, shape, count, type, normal);
        return List.of(sample, nextState(c, key, counter, SplitMix64.positions(count, normal)));
    }

    private static List<MlirContext.Value> draw(MlirContext c, MlirContext.Value state, Shape shape,
                                                 StructuredOperation.RandomDraw op) {
        long count = shape.elementCount();
        DataType type = MlirContext.workType(op.dataType());
        if (count == 0) return List.of(c.zero(type, shape), state);
        var key = stateWord(c, state, 0);
        var counter = stateWord(c, state, 1);
        MlirContext.Value sample;
        if (RandomDrawLaw.constant(op)) {
            sample = c.number(type, op.first(), shape);
        } else {
            // An override selects the sample stream, not the stored continuation.
            var sampleKey = op.seed().isEmpty() ? key : c.integer(RandomDrawLaw.seedBits(op.seed().orElseThrow()));
            var unit = unitRandom(c, sampleKey, counter, shape, count, type, op.normal());
            sample = RandomDrawLaw.rescale(op, type, unit, new DrawArithmetic(c, type));
        }
        return List.of(sample, nextState(c, key, counter, SplitMix64.positions(count, op.normal())));
    }

    private record DrawArithmetic(MlirContext c, DataType type) implements RandomDrawLaw.Arithmetic<MlirContext.Value> {
        @Override public MlirContext.Value number(double value) { return c.number(type, value, Shape.scalar()); }
        @Override public MlirContext.Value add(MlirContext.Value a, MlirContext.Value b) { return NeuralStateLowering.add(c, a, b); }
        @Override public MlirContext.Value subtract(MlirContext.Value a, MlirContext.Value b) { return sub(c, a, b); }
        @Override public MlirContext.Value multiply(MlirContext.Value a, MlirContext.Value b) { return mul(c, a, b); }
        @Override public MlirContext.Value maximum(MlirContext.Value a, MlirContext.Value b) { return c.binary("maximum", a, b); }
        @Override public MlirContext.Value minimum(MlirContext.Value a, MlirContext.Value b) { return c.binary("minimum", a, b); }
    }

    private static MlirContext.Value unitRandom(MlirContext c, MlirContext.Value key, MlirContext.Value counter,
            Shape shape, long count, DataType type, boolean normal) {
        if (!normal) {
            var ordinal = c.reshape(c.iota(Shape.of(count), 0, DataType.INT64), shape);
            return unitUniform(c, splitMix(c, key, counter, ordinal), type, false);
        }
        long pairs = count / 2 + count % 2;
        var ordinal = mul(c, c.iota(Shape.of(pairs), 0, DataType.INT64), c.integer(2));
        // Box-Muller uses (0,1] for the logarithm and [0,1) for the angle.
        var radial = unitUniform(c, splitMix(c, key, counter, ordinal), type, true);
        var angular = unitUniform(c, splitMix(c, key, counter, add(c, ordinal, c.integer(1))), type, false);
        var radius = c.unary("sqrt", mul(c, c.number(type, -2, Shape.scalar()), c.unary("log", radial)));
        boolean polynomial = type == DataType.FLOAT64;
        var angle = polynomial ? null : mul(c, c.number(type, 2 * Math.PI, Shape.scalar()), angular);
        var phase = polynomial ? boundedPhase(c, angular) : null;
        var cosine = mul(c, radius, polynomial ? phase.cosine() : c.unary("cosine", angle));
        long fullPairs = count / 2;
        if (fullPairs == 0) return c.reshape(cosine, shape);
        var pairedCosine = cosine;
        var pairedRadius = radius;
        var pairedPhase = polynomial ? phase.sine() : angle;
        if (count % 2 != 0) {
            pairedCosine = c.slice(cosine, new long[]{0}, new long[]{fullPairs}, new long[]{1});
            pairedRadius = c.slice(radius, new long[]{0}, new long[]{fullPairs}, new long[]{1});
            pairedPhase = c.slice(pairedPhase, new long[]{0}, new long[]{fullPairs}, new long[]{1});
        }
        var pairedSine = mul(c, pairedRadius, polynomial ? pairedPhase : c.unary("sine", pairedPhase));
        // Interleave pairs in row-major order without constructing an overflowing padded shape.
        var sample = c.reshape(c.concatenate(List.of(c.reshape(pairedCosine, Shape.of(fullPairs, 1)),
                c.reshape(pairedSine, Shape.of(fullPairs, 1))), 1), Shape.of(fullPairs * 2));
        if (count % 2 != 0) sample = c.concatenate(List.of(sample,
                c.slice(cosine, new long[]{fullPairs}, new long[]{pairs}, new long[]{1})), 0);
        return c.reshape(sample, shape);
    }

    private record Phase(MlirContext.Value cosine, MlirContext.Value sine) {}

    /** Quadrant-reduced sin/cos, as in SignalPhase, without dispatching to f64 libm. */
    private static Phase boundedPhase(MlirContext c, MlirContext.Value turns) {
        var quarters = mul(c, turns, c.number(DataType.FLOAT64, 4, Shape.scalar()));
        var nearest = c.unary("floor", add(c, quarters, c.number(DataType.FLOAT64, .5, Shape.scalar())));
        var angle = mul(c, sub(c, quarters, nearest), c.number(DataType.FLOAT64, Math.PI / 2, Shape.scalar()));
        var square = mul(c, angle, angle);
        var polynomial = new PhasePolynomial(c);
        var sine = mul(c, SignalPhase.polynomial(square, true, polynomial), angle);
        var cosine = SignalPhase.polynomial(square, false, polynomial);
        var quadrant = c.binary("and", c.convert(nearest, DataType.INT64), c.integer(3));
        var even = c.compare("EQ", c.binary("and", quadrant, c.integer(1)), c.integer(0));
        var real = c.select(even, cosine, sine);
        var imaginary = c.select(even, sine, cosine);
        var negativeReal = or(c, c.compare("EQ", quadrant, c.integer(1)), c.compare("EQ", quadrant, c.integer(2)));
        return new Phase(c.select(negativeReal, c.unary("negate", real), real),
                c.select(c.compare("GE", quadrant, c.integer(2)), c.unary("negate", imaginary), imaginary));
    }

    private record PhasePolynomial(MlirContext c) implements SignalPhase.Horner<MlirContext.Value> {
        @Override public MlirContext.Value constant(double value) {
            return c.number(DataType.FLOAT64, value, Shape.scalar());
        }
        @Override public MlirContext.Value multiplyAdd(MlirContext.Value value, MlirContext.Value x, double coefficient) {
            return add(c, mul(c, value, x), constant(coefficient));
        }
    }

    private record RandomWords(MlirContext c) implements SplitMix64.Words<MlirContext.Value> {
        @Override public MlirContext.Value word(long bits) { return c.integer(bits); }
        @Override public MlirContext.Value add(MlirContext.Value a, MlirContext.Value b) { return NeuralStateLowering.add(c, a, b); }
        @Override public MlirContext.Value multiply(MlirContext.Value a, MlirContext.Value b) { return mul(c, a, b); }
        @Override public MlirContext.Value xor(MlirContext.Value a, MlirContext.Value b) { return c.binary("xor", a, b); }
        @Override public MlirContext.Value shift(MlirContext.Value a, int bits) { return NeuralStateLowering.shift(c, a, bits); }
    }

    private static MlirContext.Value splitMix(MlirContext c, MlirContext.Value key,
                                               MlirContext.Value counter, MlirContext.Value ordinal) {
        return SplitMix64.mix(new RandomWords(c), key, counter, ordinal);
    }

    private static MlirContext.Value unitUniform(MlirContext c, MlirContext.Value bits, DataType type, boolean positive) {
        // Keep exactly the working format's significand bits, so rounding never creates 1 in [0,1).
        int precision = SplitMix64.unitPrecision(type);
        var mantissa = c.convert(shift(c, bits, 64 - precision), type);
        if (positive) mantissa = add(c, mantissa, c.one(type, Shape.scalar()));
        return mul(c, mantissa, c.number(type, Math.scalb(1.0, -precision), Shape.scalar()));
    }

    private static MlirContext.Value nextState(MlirContext c, MlirContext.Value key,
                                                MlirContext.Value counter, long consumed) {
        return nextState(c, key, counter, c.integer(consumed));
    }

    private static MlirContext.Value nextState(MlirContext c, MlirContext.Value key,
                                                MlirContext.Value counter, MlirContext.Value consumed) {
        return c.concatenate(List.of(c.reshape(key, Shape.of(1)),
                c.reshape(add(c, counter, consumed), Shape.of(1))), 0);
    }

    private static List<MlirContext.Value> recurrent(MlirContext c, List<MlirContext.Value> in,
            List<TensorDescriptor> out, RecurrentDirection direction, int gates) {
        DataType type = MlirContext.workType(out.getFirst().dataType());
        long time = MlirContext.dim(in.getFirst().shape(), 0), batch = MlirContext.dim(in.getFirst().shape(), 1);
        long features = MlirContext.dim(in.getFirst().shape(), 2), width = MlirContext.dim(in.get(2).shape(), 1);
        boolean lstm = gates == 4;
        int weight = lstm ? 4 : 3;
        var x = c.convert(in.getFirst(), type);
        var lengths = in.get(1);
        var uniformLength = c.splat(lengths);
        boolean fullLengths = uniformLength != null && uniformLength.dataType() == DataType.INT64
                && uniformLength.int64Value() == time;
        if (!fullLengths) c.require(and(c, c.compare("GE", lengths, c.integer(0)),
                c.compare("LE", lengths, c.integer(time))), "recurrent validLengths must be in [0, time]");
        var hidden = c.convert(in.get(2), type);
        var inputWeight = c.convert(in.get(weight), type);
        var hiddenWeight = c.convert(in.get(weight + 1), type);
        var bias = in.size() > weight + 2 ? c.convert(in.get(weight + 2), type) : null;
        var initial = new ArrayList<MlirContext.Value>();
        initial.add(c.zero(type, out.getFirst().shape())); initial.add(hidden);
        if (lstm) initial.add(c.convert(in.get(3), type));
        if (time == 0 || batch == 0) return lstm
                ? List.of(initial.getFirst(), in.get(2), in.get(3))
                : List.of(initial.getFirst(), in.get(2));
        var safeX = x;
        if (!fullLengths) {
            var validityShape = Shape.of(time, batch);
            var validInput = c.compare("LT", c.iota(validityShape, 0, lengths.dataType()),
                    c.broadcast(lengths, validityShape, List.of(1)));
            safeX = c.select(c.broadcast(validInput, x.shape(), List.of(0, 1)), x, c.zero(type, x.shape()));
        }
        // One sequence-wide input GEMM; only the recurrent projection depends on the carry.
        long packedWidth = MlirContext.dim(inputWeight.shape(), 0);
        var projectedInput = project(c, c.reshape(safeX, Shape.of(Math.multiplyExact(time, batch), features)), inputWeight);
        if (bias != null) projectedInput = add(c, projectedInput, bias);
        var inputProjection = c.reshape(projectedInput, Shape.of(time, batch, packedWidth));
        // Iterate physical time backwards for REVERSE; t < length masks its valid prefix.
        var state = c.fixedLoop(time, initial, (iteration, carry) -> {
            var t = direction == RecurrentDirection.REVERSE ? sub(c, c.integer(time - 1), iteration) : iteration;
            var rowMask = fullLengths ? null : c.broadcast(c.compare("LT", t, lengths), hidden.shape(), List.of(0));
            var xp = c.reshape(c.dynamicSlice(inputProjection, List.of(t, c.integer(0), c.integer(0)),
                    new long[]{1, batch, packedWidth}), Shape.of(batch, packedWidth));
            var previous = carry.get(1);
            var safeH = fullLengths ? previous : c.select(rowMask, previous, c.zero(type, previous.shape()));
            var hp = project(c, safeH, hiddenWeight);
            MlirContext.Value next, cell = null;
            if (gates == 1) next = c.unary("tanh", add(c, xp, hp));
            else if (gates == 3) {
                var math = new GruCell.Arithmetic<MlirContext.Value>() {
                    @Override public MlirContext.Value add(MlirContext.Value a, MlirContext.Value b) {
                        return NeuralStateLowering.add(c, a, b);
                    }
                    @Override public MlirContext.Value subtract(MlirContext.Value a, MlirContext.Value b) { return sub(c, a, b); }
                    @Override public MlirContext.Value multiply(MlirContext.Value a, MlirContext.Value b) { return mul(c, a, b); }
                    @Override public MlirContext.Value sigmoid(MlirContext.Value a) { return NeuralStateLowering.sigmoid(c, a); }
                    @Override public MlirContext.Value tanh(MlirContext.Value a) { return c.unary("tanh", a); }
                };
                next = GruCell.evaluate(math, safeH, i -> gate(c, xp, i, width), i -> gate(c, hp, i, width)).hidden();
            } else {
                var inputGate = sigmoid(c, add(c, gate(c, xp, 0, width), gate(c, hp, 0, width)));
                var forget = sigmoid(c, add(c, gate(c, xp, 1, width), gate(c, hp, 1, width)));
                var candidate = c.unary("tanh", add(c, gate(c, xp, 2, width), gate(c, hp, 2, width)));
                var output = sigmoid(c, add(c, gate(c, xp, 3, width), gate(c, hp, 3, width)));
                var previousCell = carry.get(2);
                var safeCell = fullLengths ? previousCell : c.select(rowMask, previousCell, c.zero(type, previous.shape()));
                cell = add(c, mul(c, forget, safeCell), mul(c, inputGate, candidate));
                next = mul(c, output, c.unary("tanh", cell));
            }
            var emission = fullLengths ? next : c.select(rowMask, next, c.zero(type, next.shape()));
            var history = c.dynamicUpdateSlice(carry.getFirst(), c.reshape(emission, Shape.of(1, batch, width)), List.of(t, c.integer(0), c.integer(0)));
            var result = new ArrayList<MlirContext.Value>();
            result.add(history); result.add(fullLengths ? next : c.select(rowMask, next, previous));
            if (lstm) result.add(fullLengths ? cell : c.select(rowMask, cell, carry.get(2)));
            return result;
        });
        if (fullLengths) return state;
        var result = new ArrayList<MlirContext.Value>();
        result.add(state.getFirst());
        var untouched = c.broadcast(c.compare("EQ", lengths, c.integer(0)), hidden.shape(), List.of(0));
        for (int i = 1; i < state.size(); i++)
            result.add(NativeIndexing.selectStored(c, untouched, in.get(i + 1), c.finish(state.get(i), out.get(i))));
        return List.copyOf(result);
    }

    private static MlirContext.Value project(MlirContext c, MlirContext.Value x, MlirContext.Value weight) {
        return c.dotGeneral(x, weight, List.of(), List.of(), List.of(1), List.of(1));
    }

    private static MlirContext.Value sigmoid(MlirContext c, MlirContext.Value x) {
        var nonnegative = c.compare("GE", x, number(c, x, 0));
        var magnitude = c.select(nonnegative, c.unary("negate", x), x);
        var exp = c.unary("exponential", magnitude);
        var denominator = add(c, number(c, x, 1), exp);
        return c.select(nonnegative, div(c, number(c, x, 1), denominator), div(c, exp, denominator));
    }

    private static MlirContext.Value gate(MlirContext c, MlirContext.Value x, int gate, long width) {
        return c.slice(x, new long[]{0, gate * width}, new long[]{MlirContext.dim(x.shape(), 0), (gate + 1L) * width}, new long[]{1, 1});
    }

    private static Shape batchMatrixShape(Shape output, long rows, long columns) {
        long[] dims = MlirContext.dims(output); dims[dims.length - 2] = rows; dims[dims.length - 1] = columns;
        return Shape.of(dims);
    }

    private static MlirContext.Value stateWord(MlirContext c, MlirContext.Value state, int index) {
        return c.reshape(c.slice(state, new long[]{index}, new long[]{index + 1}, new long[]{1}), Shape.scalar());
    }
    private static MlirContext.Value shift(MlirContext c, MlirContext.Value x, int bits) {
        return c.binary("shift_right_logical", x, c.integer(bits));
    }
    private static MlirContext.Value restore(MlirContext c, MlirContext.Value x, Shape shape, List<Integer> axes) {
        return c.broadcast(x, shape, IntStream.range(0, shape.rank()).filter(a -> !axes.contains(a)).boxed().toList());
    }
    private static MlirContext.Value mean(MlirContext c, MlirContext.Value x, List<Integer> axes) {
        return div(c, sum(c, x, axes), c.number(x.dataType(), domain(x.shape(), axes), Shape.scalar()));
    }
    private static MlirContext.Value sum(MlirContext c, MlirContext.Value x, List<Integer> axes) {
        if (axes.isEmpty()) return x;
        return c.reduce(x, axes, "add", ScalarValue.zero(x.dataType()));
    }
    private static MlirContext.Value any(MlirContext c, MlirContext.Value x, List<Integer> axes) {
        return c.reduce(x, axes, "or", ScalarValue.bool(false));
    }
    private static long domain(Shape shape, List<Integer> axes) {
        long count = 1;
        for (int axis : axes) count = Math.multiplyExact(count, MlirContext.dim(shape, axis));
        return count;
    }
    private static List<Integer> range(int first, int end) { return IntStream.range(first, end).boxed().toList(); }
    private static ScalarValue scalar(DataType type, double value) { return type == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value); }
    private static MlirContext.Value number(MlirContext c, MlirContext.Value like, double value) { return c.number(like.dataType(), value, like.shape()); }
    private static MlirContext.Value add(MlirContext c, MlirContext.Value a, MlirContext.Value b) { return c.binary("add", a, b); }
    private static MlirContext.Value sub(MlirContext c, MlirContext.Value a, MlirContext.Value b) { return c.binary("subtract", a, b); }
    private static MlirContext.Value mul(MlirContext c, MlirContext.Value a, MlirContext.Value b) { return c.binary("multiply", a, b); }
    private static MlirContext.Value div(MlirContext c, MlirContext.Value a, MlirContext.Value b) { return c.binary("divide", a, b); }
    private static MlirContext.Value and(MlirContext c, MlirContext.Value a, MlirContext.Value b) { return c.binary("and", a, b); }
    private static MlirContext.Value or(MlirContext c, MlirContext.Value a, MlirContext.Value b) { return c.binary("or", a, b); }
}
