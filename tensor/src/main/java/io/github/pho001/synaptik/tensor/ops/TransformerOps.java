package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.ExtentChecks;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.OptionalDouble;
import java.util.OptionalLong;
import java.util.function.BiPredicate;

import static io.github.pho001.synaptik.tensor.internal.ExtentChecks.checkedView;

/** Tensor compositions for rotary positions, gates and recurrent attention state. */
public final class TransformerOps {
    private static final StaticDimension ZERO = new StaticDimension(0);
    private static final StaticDimension ONE = new StaticDimension(1);
    private static final StaticDimension TWO = new StaticDimension(2);

    private TransformerOps() {}

    /** How the components of each complex rotary pair are stored in a head. */
    public enum RotaryPairing {
        /** The real half is followed by the imaginary half. */
        SPLIT_HALVES,
        /** Each real component is immediately followed by its imaginary component. */
        INTERLEAVED
    }

    /** How positions address rows of a shared rotary cache. */
    public enum PositionIndexing {
        /** Position IDs are nonnegative, zero-based indices. */
        NON_NEGATIVE,
        /** In-range negative positions count once from the end of the cache. */
        WRAP_NEGATIVE
    }

    /**
     * @param packedHeads required for packed rank-three inputs and unused for rank-four inputs
     * @param rotaryWidth positive, even prefix width; empty rotates the full head
     * @param pairing layout of rotary pairs
     * @param positionIndexing index policy when position IDs are supplied
     */
    public record RotaryOptions(OptionalLong packedHeads, OptionalLong rotaryWidth,
                                RotaryPairing pairing, PositionIndexing positionIndexing) {
        public RotaryOptions {
            Objects.requireNonNull(packedHeads, "packedHeads");
            Objects.requireNonNull(rotaryWidth, "rotaryWidth");
            Objects.requireNonNull(pairing, "pairing");
            Objects.requireNonNull(positionIndexing, "positionIndexing");
            require(packedHeads.isEmpty() || packedHeads.getAsLong() > 0, "Packed head count must be positive");
            if (rotaryWidth.isPresent()) {
                long width = rotaryWidth.getAsLong();
                require(width > 0 && width % 2 == 0, "Rotary prefix width must be positive and even");
            }
        }
    }

    /**
     * Applies rotary position embedding to packed [batch, time, heads*width] or explicit
     * [batch, heads, time, width] input without changing its descriptor. All floating
     * operands have the same ordinary FLOAT16, BFLOAT16 or FLOAT32 dtype. Without position IDs,
     * each cache is [batch, time, pairs]; otherwise each is a shared [positions, pairs] table
     * indexed by INT64 [batch, time]. A prefix accepts a prefix-sized or full cache and leaves
     * the remainder of each head untouched. Position IDs do not receive gradients.
     * @param input activations with even head width
     * @param cosine cached cosine values
     * @param sine cached sine values
     * @param positions position IDs, or null for caches already arranged by batch and time
     * @param options layout, width and index policy
     * @return rotated activations in the original layout
     */
    public static Tensor rotaryEmbedding(Tensor input, Tensor cosine, Tensor sine, Tensor positions, RotaryOptions options) {
        return rotaryEmbedding(input, cosine, sine, positions, options, Dimension::equals);
    }

    /** Same rotation, with optional symbolic extent proofs from the caller's shape scope.
     * @param sameExtent proves extent equality; unproven equalities are checked at specialization
     */
    public static Tensor rotaryEmbedding(Tensor input, Tensor cosine, Tensor sine, Tensor positions,
                                         RotaryOptions options, BiPredicate<Dimension, Dimension> sameExtent) {
        var original = shape(input);
        var type = input.descriptor().dataType();
        require(activationType(type) && cosine.descriptor().dataType() == type && sine.descriptor().dataType() == type,
                "Rotary embedding requires matching FLOAT16, BFLOAT16 or FLOAT32 activations and caches");
        require(original.rank() == 3 || original.rank() == 4, "Rotary embedding requires rank-3 or rank-4 input");
        boolean packed = original.rank() == 3;
        require(!packed || options.packedHeads().isPresent(), "Rotary embedding with rank-3 input requires a positive packed head count");
        var batch = original.dimension(0);
        var time = original.dimension(packed ? 1 : 2);
        var heads = packed ? new StaticDimension(options.packedHeads().orElseThrow()) : original.dimension(1);
        long pairsPerPackedPosition = packed ? Math.multiplyExact(options.packedHeads().orElseThrow(), 2) : 2;
        var hidden = original.dimension(-1);
        var cosShape = shape(cosine);
        var sinShape = shape(sine);
        int cacheRank = positions == null ? 3 : 2;
        require(cosShape.rank() == cacheRank && sinShape.rank() == cacheRank,
                "Rotary caches must be rank 2 with position IDs and rank 3 without them");
        var checks = new ExtentChecks(sameExtent);
        var batchExtent = RuntimeShapeOps.extent(input, 0);
        var timeExtent = RuntimeShapeOps.extent(input, packed ? 1 : 2);
        var headsExtent = packed ? int64(options.packedHeads().orElseThrow()) : RuntimeShapeOps.extent(input, 1);
        var widthError = "Rotary input width must be an even multiple of the packed head count";
        if (hidden instanceof StaticDimension fixed) require(fixed.size() % pairsPerPackedPosition == 0, widthError);
        var headPairs = DimensionExpressions.floorDivide(hidden, pairsPerPackedPosition);
        var pairs = headPairs.isStatic() ? int64(headPairs.staticSize().orElseThrow())
                : quotient(RuntimeShapeOps.extent(input, -1), pairsPerPackedPosition);
        checks.match(input, -1, DimensionExpressions.multiply(headPairs, pairsPerPackedPosition),
                scaleExtent(pairs, pairsPerPackedPosition), widthError);
        var headWidth = DimensionExpressions.multiply(headPairs, 2);
        long partial = options.rotaryWidth().orElse(0);
        var half = partial == 0 ? headPairs : new StaticDimension(partial / 2);
        var cacheWidth = cosShape.dimension(-1);
        var cacheLanes = RuntimeShapeOps.extent(cosine, -1);
        boolean trimCache = false;
        if (partial == 0) {
            checks.match(cosine, -1, half, pairs, "Rotary cache width must equal half the head width");
            cacheWidth = half;
            cacheLanes = pairs;
        } else {
            if (headWidth.isStatic()) require(partial <= headWidth.staticSize().orElseThrow(), "Rotary prefix exceeds the head width");
            else checks.reject(pairs.lessThan(int64(partial / 2)));
            trimCache = !checks.equal(cacheWidth, half);
            if (!trimCache) {
                cacheWidth = half;
                cacheLanes = int64(partial / 2);
            } else if (!checks.equal(cacheWidth, headPairs)) {
                require(!cacheWidth.isStatic() || !headPairs.isStatic(),
                        "Rotary cache width must equal half the rotated or full head width");
                checks.reject(cacheLanes.notEqualTo(int64(partial / 2)).logicalAnd(cacheLanes.notEqualTo(pairs)));
            }
        }
        checks.match(sine, -1, cacheWidth, cacheLanes, "Rotary cache widths differ");
        Shape cacheShape;
        Tensor cacheSizes;
        if (positions == null) {
            var message = "Rotary caches must match batch and time extents";
            checks.match(cosine, 0, batch, batchExtent, message);
            checks.match(sine, 0, batch, batchExtent, message);
            checks.match(cosine, 1, time, timeExtent, message);
            checks.match(sine, 1, time, timeExtent, message);
            cacheShape = Shape.ofDimensions(batch, time, cacheWidth);
            cacheSizes = Tensor.stack(0, batchExtent, timeExtent, cacheLanes);
        } else {
            require(positions.descriptor().dataType() == DataType.INT64 && shape(positions).rank() == 2,
                    "Rotary position IDs must be a rank-2 INT64 tensor");
            var message = "Rotary position IDs must have shape [batch, time]";
            checks.match(positions, 0, batch, batchExtent, message);
            checks.match(positions, 1, time, timeExtent, message);
            var rows = RuntimeShapeOps.extent(cosine, 0);
            checks.match(sine, 0, cosShape.dimension(0), rows, "Rotary cache leading extents differ");
            cacheShape = Shape.ofDimensions(cosShape.dimension(0), cacheWidth);
            cacheSizes = Tensor.stack(0, rows, cacheLanes);
            positions = checkedView(positions, Shape.ofDimensions(batch, time), Tensor.stack(0, batchExtent, timeExtent), null);
        }
        cosine = checkedView(cosine, cacheShape, cacheSizes, null);
        sine = checkedView(sine, cacheShape, cacheSizes, null);
        if (trimCache) {
            cosine = cosine.sliceByLength(new long[]{0}, new long[]{partial / 2}, new int[]{cacheRank - 1}, new long[]{1});
            sine = sine.sliceByLength(new long[]{0}, new long[]{partial / 2}, new int[]{cacheRank - 1}, new long[]{1});
        }
        if (positions != null) {
            if (options.positionIndexing() == PositionIndexing.WRAP_NEGATIVE) {
                var extent = RuntimeShapeOps.extent(cosine, 0);
                // Wrapping once must not make an out-of-range index valid on reimport.
                var wrap = positions.lessThan(Tensor.scalar(ScalarValue.int64(0))).logicalAnd(positions.greaterOrEqual(extent.neg()));
                positions = Tensor.where(wrap, positions.add(extent), positions);
            }
            cosine = cosine.gather(positions, 0);
            sine = sine.gather(positions, 0);
        }
        cosine = cosine.expandDims(2);
        sine = sine.expandDims(2);

        var headShape = Shape.ofDimensions(batch, time, heads, headWidth);
        var checked = checks.checkedZero();
        var ordered = packed ? input : input.permute(0, 2, 1, 3);
        var x = checked == null ? (headShape.equals(ordered.descriptor().shape()) ? ordered : ordered.reshape(headShape))
                : checkedView(ordered, headShape, Tensor.stack(0, batchExtent, timeExtent, headsExtent, scaleExtent(pairs, 2)), null);
        boolean prefix = partial != 0 && !headWidth.equals(new StaticDimension(partial));
        var rotated = prefix ? x.sliceByLength(new long[]{0}, new long[]{partial}, new int[]{3}, new long[]{1}) : x;
        var result = rotatePairs(rotated, cosine, sine, options.pairing());
        if (prefix) {
            Tensor tail;
            if (headWidth instanceof StaticDimension fixed) {
                tail = x.sliceAxis(3, partial, fixed.size());
            } else {
                var tailWidth = DimensionExpressions.addConstant(headWidth, -partial);
                var indices = Tensor.iota(Shape.ofDimensions(tailWidth), 0, DataType.INT64).add(ScalarValue.int64(partial));
                tail = x.gather(indices, 3);
            }
            result = Tensor.concat(3, result, tail);
        }
        var merged = result.descriptor().shape().equals(headShape) ? result : result.reshape(headShape);
        if (checked != null)
            return checkedView(packed ? merged : merged.permute(0, 2, 1, 3), original, RuntimeShapeOps.shape(input), checked);
        return packed ? merged.reshape(original) : merged.permute(0, 2, 1, 3);
    }

    /**
     * Rotates adjacent pairs in each head by the angle {@code position * base^(-2*j/width)}
     * for zero-based pair index {@code j}. Computation uses FLOAT64 for FLOAT64 input and
     * FLOAT32 for other floating inputs.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="positionLayers"}
     * @param input floating activations {@code [batch, heads, time, width]} with positive, even, static width
     * @param positions signed INT32 or INT64 offsets of shape {@code [batch, time]}
     * @param base finite positive frequency base
     * @return rotated activations with the input shape and dtype
     * @see #rotatePairs
     */
    public static Tensor rotary(Tensor input, Tensor positions, double base) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(positions, "positions");
        var type = input.descriptor().dataType();
        var shape = input.descriptor().shape();
        require(type.isFloating() && shape.rank() == 4, "Rotary positions require floating rank-4 input");
        require(Double.isFinite(base) && base > 0, "rotary base must be positive and finite");
        long width = shape.dimension(3).staticSize().orElse(0);
        require(width > 0, "rotary head width must be positive and static");
        require(width % 2 == 0, "rotary head width must be even: " + width);
        var positionShape = Shape.ofDimensions(shape.dimension(0), shape.dimension(2));
        if (!positions.descriptor().dataType().isIntegral() || !positions.descriptor().shape().equals(positionShape))
            throw new IllegalArgumentException("rotary positions must be INT32 or INT64[B,T]: " + positions.descriptor());

        var work = type == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        double logStep = -2.0 * Math.log(base) / width;
        var step = work == DataType.FLOAT64 ? ScalarValue.float64(logStep) : ScalarValue.float32((float) logStep);
        var frequency = Tensor.iota(Shape.of(width / 2), 0, DataType.INT64).cast(work).mul(step).exp();
        var angle = positions.cast(work).expandDims(1).expandDims(-1).mul(frequency);
        return rotatePairs(input.cast(work), angle.cos(), angle.sin(), RotaryPairing.INTERLEAVED).cast(type);
    }

    /**
     * Rotates pairs on the last axis using already arranged cosine and sine coefficients.
     * The leading axes keep their order and the three tensors use the same floating dtype.
     * In contrast to {@link #rotaryEmbedding}, this does not build or index a cache.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="rotatePairs"}
     * @param input ranked activations {@code [..., 2 * pairs]}
     * @param cosine per-pair cosines with trailing extent {@code pairs}; leading axes may broadcast within the input
     * @param sine per-pair sines with the same trailing extent and broadcast rule
     * @param pairing adjacent components or split real and imaginary halves
     * @return rotated activations with the same shape, dtype and pair layout
     */
    public static Tensor rotatePairs(Tensor input, Tensor cosine, Tensor sine, RotaryPairing pairing) {
        var shape = shape(input);
        var cosShape = shape(cosine);
        var sinShape = shape(sine);
        var type = input.descriptor().dataType();
        require(type.isFloating() && cosine.descriptor().dataType() == type && sine.descriptor().dataType() == type,
                "Rotary pairs require matching floating dtypes");
        require(shape.rank() > 0 && cosShape.rank() > 0 && sinShape.rank() > 0,
                "Rotary pairs require a trailing axis");
        var pairs = cosShape.dimension(-1);
        require(pairs.equals(sinShape.dimension(-1)) && shape.dimension(-1).equals(DimensionExpressions.multiply(pairs, 2)),
                "Rotary coefficients must have one entry per pair");
        boolean interleaved = Objects.requireNonNull(pairing, "pairing") == RotaryPairing.INTERLEAVED;
        int widthAxis = shape.rank() - 1;
        var dimensions = new Dimension[shape.rank() + 1];
        for (int axis = 0; axis < widthAxis; axis++) dimensions[axis] = shape.dimension(axis);
        dimensions[widthAxis] = interleaved ? pairs : TWO;
        dimensions[widthAxis + 1] = interleaved ? TWO : pairs;

        var paired = input.reshape(Shape.ofDimensions(dimensions));
        int componentAxis = interleaved ? -1 : -2;
        var real = paired.select(componentAxis, 0);
        var imaginary = paired.select(componentAxis, 1);
        var rotatedReal = real.mul(cosine).sub(imaginary.mul(sine));
        var rotatedImaginary = real.mul(sine).add(imaginary.mul(cosine));
        var pairShape = real.descriptor().shape();
        require(pairShape.equals(rotatedReal.descriptor().shape()) && pairShape.equals(rotatedImaginary.descriptor().shape()),
                "Rotary coefficients cannot expand the activation shape");
        return interleaved ? Tensor.stack(-1, rotatedReal, rotatedImaginary).reshape(shape)
                : Tensor.concat(-1, rotatedReal, rotatedImaginary);
    }

    /**
     * Computes {@code gate * sigmoid(alpha * gate) * value}. Gate and value must have matching
     * ordinary floating dtype and identical ranked shapes; broadcasting is not permitted.
     * A unit alpha uses the native SiLU precision rules for the gate.
     * @param gate input to the swish gate
     * @param value input multiplied by the activated gate
     * @param alpha multiplier applied only to the sigmoid argument
     * @return gated values with the same descriptor
     */
    public static Tensor swiGlu(Tensor gate, Tensor value, double alpha) {
        return swiGlu(gate, value, alpha, Dimension::equals);
    }

    /** Same gate, with optional symbolic extent proofs from the caller's shape scope.
     * @param sameExtent proves extent equality; unproven equalities are checked at specialization
     */
    public static Tensor swiGlu(Tensor gate, Tensor value, double alpha, BiPredicate<Dimension, Dimension> sameExtent) {
        var type = gate.descriptor().dataType();
        require((activationType(type) || type == DataType.FLOAT64) && value.descriptor().dataType() == type,
                "SwiGLU requires two inputs of the same floating dtype");
        var expected = shape(gate);
        var supplied = shape(value);
        var message = "SwiGLU inputs must have identical shapes (no broadcasting)";
        require(expected.rank() == supplied.rank(), message);
        if (!expected.equals(supplied)) {
            for (int axis = 0; axis < expected.rank(); axis++) {
                var a = expected.dimension(axis);
                var b = supplied.dimension(axis);
                require(!a.isStatic() || !b.isStatic() || a.equals(b), message);
            }
            var sizes = RuntimeShapeOps.shape(gate);
            if (!sameShape(expected, supplied, sameExtent))
                sizes = RuntimeShapeOps.requireMatchingExtents(sizes, RuntimeShapeOps.shape(value));
            value = RuntimeShapeOps.reshape(value, sizes, true, expected);
        }
        if (alpha == 1) return gate.silu().mul(value);
        var scalar = type == DataType.FLOAT64 ? ScalarValue.float64(alpha) : ScalarValue.float32((float) alpha);
        var argument = gate.mul(castIfNeeded(Tensor.scalar(scalar), type));
        return gate.mul(argument.sigmoid()).mul(value);
    }

    /** State update law for linear attention. */
    public enum LinearUpdate {
        /** Add the outer product of the key and value. */
        LINEAR(false, false),
        /** Decay the prior state before adding the key-value outer product. */
        GATED(true, false),
        /** Add the key outer product with a beta-scaled value prediction residual. */
        DELTA(false, true),
        /** Decay the prior state and apply the delta update against the decayed state. */
        GATED_DELTA(true, true);

        private final boolean gated;
        private final boolean delta;

        LinearUpdate(boolean gated, boolean delta) {
            this.gated = gated;
            this.delta = delta;
        }
    }

    /**
     * @param queryHeads positive number of query heads, divisible by keyValueHeads
     * @param keyValueHeads positive number of independently stored key/value heads
     * @param update state update law
     * @param scale optional output multiplier, used in FLOAT32; empty selects inverse square root of key width
     */
    public record LinearAttentionOptions(long queryHeads, long keyValueHeads, LinearUpdate update, OptionalDouble scale) {
        public LinearAttentionOptions {
            require(queryHeads > 0 && keyValueHeads > 0 && queryHeads % keyValueHeads == 0,
                    "Query heads must be a positive multiple of positive key/value heads");
            Objects.requireNonNull(update, "update");
            Objects.requireNonNull(scale, "scale");
        }
    }

    /** @param output packed original-time emissions
     * @param nextState carry to supply to the next chunk, with one matrix per key/value head
     */
    public record LinearAttentionResult(Tensor output, Tensor nextState) {}

    /**
     * Runs a causal linear-attention recurrence, emitting the scaled product of each query
     * with the updated state. Q/K/V are [batch, time, heads*width], with one common ordinary
     * FLOAT16, BFLOAT16 or FLOAT32 dtype. Actual per-head widths must be positive and compatible.
     * Updates accumulate in FLOAT32; emissions use query dtype and next state uses past dtype,
     * or query dtype if there was no past. An empty chunk returns the unmodified initial state.
     * @param query packed query heads
     * @param key packed key heads, using the query head width
     * @param value packed value heads
     * @param past [batch, key/value heads, key width, value width], or null for zeros
     * @param decay log decay [batch, time, key/value heads] or [batch, time, key/value heads * key width], required only by gated laws
     * @param beta update rate [batch, time, 1 or key/value heads], required only by delta laws
     * @param options head counts, update law and scale
     * @return emissions and the unduplicated next state
     */
    public static LinearAttentionResult linearAttention(Tensor query, Tensor key, Tensor value, Tensor past,
                                                        Tensor decay, Tensor beta, LinearAttentionOptions options) {
        return linearAttention(query, key, value, past, decay, beta, options, Dimension::equals);
    }

    /** Same recurrence, with optional symbolic extent proofs from the caller's shape scope.
     * @param sameExtent proves extent equality; unproven equalities are checked at specialization
     */
    public static LinearAttentionResult linearAttention(Tensor query, Tensor key, Tensor value, Tensor past,
                                                        Tensor decay, Tensor beta, LinearAttentionOptions options,
                                                        BiPredicate<Dimension, Dimension> sameExtent) {
        if (Autocast.isEnabled()) return Autocast.disabled().call(
                () -> linearAttention(query, key, value, past, decay, beta, options, sameExtent));
        var update = options.update();
        require(update.gated == (decay != null), "Linear attention decay is required exactly for gated updates");
        require(update.delta == (beta != null), "Linear attention beta is required exactly for delta updates");
        long qHeads = options.queryHeads();
        long kvHeads = options.keyValueHeads();
        var type = query.descriptor().dataType();
        require(activationType(type), "Linear attention requires FLOAT16, BFLOAT16 or FLOAT32 activations");
        var qShape = shape(query);
        require(qShape.rank() == 3, "Linear attention query must be rank 3");
        var batch = qShape.dimension(0);
        var time = qShape.dimension(1);
        var checks = new ExtentChecks(sameExtent);
        var geometry = new LinearGeometry(query, checks);
        var kWidth = geometry.checkSequence(key, type, "key");
        var vWidth = geometry.checkSequence(value, type, "value");
        var stateType = past == null ? type : past.descriptor().dataType();
        require(activationType(stateType), "Linear attention state must be FLOAT16, BFLOAT16 or FLOAT32");
        var pShape = past == null ? null : shape(past);
        require(pShape == null || pShape.rank() == 4, "Linear attention past state must be rank 4");
        var qPacked = qShape.dimension(2);
        var depth = linearDepth(qPacked, qHeads, kWidth, kvHeads, pShape == null ? null : pShape.dimension(2));
        var width = linearDepth(vWidth, kvHeads, null, 1, pShape == null ? null : pShape.dimension(3));
        var dk = headExtent(query, qHeads, depth);
        var dv = headExtent(value, kvHeads, width);
        if (!depth.isStatic()) checks.reject(dk.lessOrEqual(int64(0)));
        if (!width.isStatic()) checks.reject(dv.lessOrEqual(int64(0)));
        var qSize = DimensionExpressions.multiply(depth, qHeads);
        var kSize = DimensionExpressions.multiply(depth, kvHeads);
        var vSize = DimensionExpressions.multiply(width, kvHeads);
        var qLength = scaleExtent(dk, qHeads);
        var kLength = scaleExtent(dk, kvHeads);
        var vLength = scaleExtent(dv, kvHeads);
        var widthError = "Linear attention packed Q/K/V widths disagree with the head counts or state";
        checks.match(query, 2, qSize, qLength, widthError);
        checks.match(key, 2, kSize, kLength, widthError);
        checks.match(value, 2, vSize, vLength, widthError);
        var heads = new StaticDimension(kvHeads);
        var groups = new StaticDimension(qHeads / kvHeads);
        var h = int64(kvHeads);
        var g = int64(groups.size());
        var stateShape = Shape.ofDimensions(batch, heads, depth, width);
        var stateExtents = Tensor.stack(0, geometry.batchExtent, h, dk, dv);
        var outputShape = Shape.ofDimensions(batch, time, DimensionExpressions.multiply(width, qHeads));
        var outputExtents = Tensor.stack(0, geometry.batchExtent, geometry.timeExtent, scaleExtent(dv, qHeads));
        if (past != null) {
            var message = "Linear attention past state must have shape [batch, key/value heads, key width, value width]";
            checks.match(past, 0, batch, geometry.batchExtent, message);
            checks.match(past, 1, heads, h, message);
            checks.match(past, 2, depth, dk, message);
            checks.match(past, 3, width, dv, message);
        }
        Tensor gate = update.gated ? geometry.gate(decay, type, heads, depth, dk, true) : null;
        Tensor rate = update.delta ? geometry.gate(beta, type, heads, heads, h, false) : null;
        var checked = checks.checkedZero();
        var initial = past == null
                ? linearZeros(stateShape, stateExtents, checked, stateType)
                : checkedView(past, stateShape, stateExtents, checked);
        if (time.equals(ZERO)) return new LinearAttentionResult(
                linearZeros(outputShape, outputExtents, checked, type), initial);

        // Treat query groups as matrix rows instead of repeating the stored key/value state.
        var sequences = new ArrayList<Tensor>(3 + (update.gated ? 1 : 0) + (update.delta ? 1 : 0));
        sequences.add(geometry.sequence(query, qSize, checked,
                Shape.ofDimensions(batch, time, heads, groups, depth), h, g, dk).permute(1, 0, 2, 3, 4));
        sequences.add(geometry.sequence(key, kSize, null,
                Shape.ofDimensions(batch, time, heads, depth), h, dk).permute(1, 0, 2, 3));
        sequences.add(geometry.sequence(value, vSize, null,
                Shape.ofDimensions(batch, time, heads, width), h, dv).permute(1, 0, 2, 3));
        if (gate != null) sequences.add(gate.permute(1, 0, 2, 3));
        if (rate != null) sequences.add(rate.permute(1, 0, 2, 3));
        initial = work(initial);
        var configuredScale = options.scale();
        boolean runtimeScale = configuredScale.isEmpty() && !depth.isStatic();
        float factor = (float) configuredScale.orElseGet(() -> 1.0 / Math.sqrt(depth.staticSize().orElse(1)));
        var scale = runtimeScale ? dk.cast(DataType.FLOAT32).rsqrt()
                : factor == 1 ? null : Tensor.scalar(ScalarValue.float32(factor));
        Tensor emissions;
        Tensor last;
        if (time.equals(ONE)) {
            var step = linearStep(initial, sequences.stream().map(sequence -> sequence.select(0, 0)).toList(), update, scale);
            emissions = step.output().expandDims(0);
            last = step.nextState();
        } else {
            var scaleFormal = runtimeScale ? Tensor.input(scale.descriptor()) : scale;
            var carry = Tensor.input(initial.descriptor());
            var formals = sequences.stream().map(sequence -> {
                var dimensions = sequence.descriptor().shape().dimensions();
                return Tensor.input(DataType.FLOAT32, Shape.ofDimensions(dimensions.subList(1, dimensions.size()).toArray(Dimension[]::new)));
            }).toList();
            var step = linearStep(carry, formals, update, scaleFormal);
            var invariantFormals = runtimeScale ? List.of(scaleFormal) : List.<Tensor>of();
            var invariants = runtimeScale ? List.of(scale) : List.<Tensor>of();
            if (depth.isStatic() && width.isStatic() && (batch.isStatic() || batch instanceof DynamicDimension)) {
                var body = new ScanBody(List.of(carry), formals, invariantFormals, List.of(step.nextState()), List.of(step.output()));
                var result = Scan.apply(List.of(initial), sequences, invariants, body, false);
                emissions = result.outputs().getFirst();
                last = result.finalCarry().getFirst();
            } else {
                var stepInputs = new ArrayList<Tensor>(1 + formals.size() + invariantFormals.size());
                stepInputs.add(carry);
                stepInputs.addAll(formals);
                stepInputs.addAll(invariantFormals);
                var body = FunctionBody.recomputing(stepInputs, List.of(step.nextState(), step.output()));
                var result = Scan.applyRuntimeFixed(List.of(initial), sequences, invariants, body);
                emissions = result.getLast();
                last = checkedView(result.getFirst(), stateShape, stateExtents, null);
            }
        }
        var ordered = emissions.permute(1, 0, 2, 3, 4);
        var output = checked == null && width.isStatic() ? ordered.reshape(outputShape)
                : RuntimeShapeOps.reshape(ordered, outputExtents, true, outputShape);
        return new LinearAttentionResult(castIfNeeded(output, type), castIfNeeded(last, stateType));
    }

    private static LinearAttentionResult linearStep(Tensor state, List<Tensor> step, LinearUpdate update, Tensor scale) {
        var key = step.get(1);
        var value = step.get(2);
        if (update.gated) state = state.mul(step.get(3).exp().expandDims(-1));
        if (update.delta) {
            var residual = value.sub(key.expandDims(-2).matmul(state).squeeze(-2));
            value = residual.mul(step.getLast());
        }
        var next = state.add(key.expandDims(-1).mul(value.expandDims(-2)));
        var output = step.getFirst().matmul(next);
        return new LinearAttentionResult(scale == null ? output : output.mul(scale), next);
    }

    private static Tensor work(Tensor value) {
        return castIfNeeded(value, DataType.FLOAT32);
    }

    private static Tensor castIfNeeded(Tensor value, DataType type) {
        return value.descriptor().dataType() == type ? value : value.cast(type);
    }

    private static Dimension linearDepth(Dimension packed, long heads, Dimension alternate, long alternateHeads,
                                         Dimension state) {
        var depth = headDepth(packed, heads);
        var otherDepth = alternate == null ? null : headDepth(alternate, alternateHeads);
        if (!depth.isStatic() && otherDepth != null && otherDepth.isStatic()) depth = otherDepth;
        if (!depth.isStatic() && state != null && state.isStatic()) depth = state;
        require(depth.staticSize().orElse(1) > 0, "Linear attention per-head widths must be positive");
        return depth;
    }

    private static Dimension headDepth(Dimension packed, long heads) {
        require(!packed.isStatic() || packed.staticSize().orElseThrow() % heads == 0,
                "Linear attention packed width must be divisible by its head count");
        return DimensionExpressions.floorDivide(packed, heads);
    }

    private static Tensor headExtent(Tensor packed, long heads, Dimension depth) {
        var fixed = depth.staticSize();
        return fixed.isPresent() ? int64(fixed.getAsLong()) : quotient(RuntimeShapeOps.extent(packed, 2), heads);
    }

    private static Tensor quotient(Tensor extent, long divisor) {
        return divisor == 1 ? extent
                : new TensorProducer(new ElementwiseOperation.PositiveIntDivide(divisor), List.of(extent)).output(0);
    }

    private static Tensor scaleExtent(Tensor extent, long factor) {
        return factor == 1 ? extent : extent.mul(ScalarValue.int64(factor));
    }

    private static Tensor int64(long value) { return Tensor.scalar(ScalarValue.int64(value)); }

    private static Tensor linearZeros(Shape target, Tensor sizes, Tensor checked, DataType type) {
        var zero = ScalarValue.zero(type);
        if (checked != null) return RuntimeShapeOps.full(sizes.add(checked), zero, target);
        return target.dimensions().stream().allMatch(Dimension::isStatic) ? Tensor.full(target, zero)
                : RuntimeShapeOps.full(sizes, zero, target);
    }

    private static final class LinearGeometry {
        private final Dimension batch;
        private final Dimension time;
        private final Tensor batchExtent;
        private final Tensor timeExtent;
        private final ExtentChecks checks;

        LinearGeometry(Tensor query, ExtentChecks checks) {
            var shape = query.descriptor().shape();
            this.batch = shape.dimension(0);
            this.time = shape.dimension(1);
            this.batchExtent = RuntimeShapeOps.extent(query, 0);
            this.timeExtent = RuntimeShapeOps.extent(query, 1);
            this.checks = checks;
        }

        Dimension checkSequence(Tensor input, DataType type, String role) {
            var shape = shape(input);
            var message = "Linear attention " + role + " must match query dtype, batch and time extents in a rank-3 tensor";
            require(input.descriptor().dataType() == type && shape.rank() == 3, message);
            checks.match(input, 0, batch, batchExtent, message);
            checks.match(input, 1, time, timeExtent, message);
            return shape.dimension(2);
        }

        Tensor sequence(Tensor input, Dimension packed, Tensor checked, Shape target, Tensor... tail) {
            var value = work(input);
            if (checked == null && input.descriptor().shape().equals(Shape.ofDimensions(batch, time, packed)))
                return value.reshape(target);
            return RuntimeShapeOps.reshape(value, sequenceSizes(tail, checked), true, target);
        }

        private Tensor sequenceSizes(Tensor[] tail, Tensor checked) {
            var sizes = new Tensor[tail.length + 2];
            sizes[0] = batchExtent;
            sizes[1] = timeExtent;
            System.arraycopy(tail, 0, sizes, 2, tail.length);
            var vector = Tensor.stack(0, sizes);
            return checked == null ? vector : vector.add(checked);
        }

        Tensor gate(Tensor input, DataType type, StaticDimension heads, Dimension fullLanes, Tensor fullExtent, boolean decay) {
            var packed = checkSequence(input, type, decay ? "decay" : "beta");
            var sharedWidth = decay ? heads : ONE;
            var fullWidth = decay ? DimensionExpressions.multiply(fullLanes, heads.size()) : heads;
            long packedHeads = decay ? heads.size() : 1;
            var h = int64(heads.size());
            boolean shared = checks.equal(packed, sharedWidth);
            boolean full = !shared && checks.equal(packed, fullWidth);
            var lanes = shared ? ONE : full ? fullLanes : headDepth(packed, packedHeads);
            var size = shared ? int64(1) : full ? fullExtent : quotient(RuntimeShapeOps.extent(input, 2), packedHeads);
            if (!shared && !full) {
                require(!packed.isStatic() || !fullWidth.isStatic(), decay
                        ? "Linear attention decay width must be heads or heads * key width"
                        : "Linear attention beta width must be one or key/value heads");
                var extent = RuntimeShapeOps.extent(input, 2);
                checks.reject(extent.notEqualTo(int64(sharedWidth.size())).logicalAnd(extent.notEqualTo(scaleExtent(fullExtent, packedHeads))));
            }
            var target = decay ? Shape.ofDimensions(batch, time, heads, lanes) : Shape.ofDimensions(batch, time, lanes, ONE);
            var view = sequence(input, packed, null, target, decay ? h : size, decay ? size : int64(1));
            if (shared || full) return view;
            var broadcast = decay ? Shape.ofDimensions(batch, time, heads, fullLanes) : Shape.ofDimensions(batch, time, heads, ONE);
            var sizes = sequenceSizes(new Tensor[]{decay ? h : fullExtent, decay ? fullExtent : int64(1)}, null);
            var expanded = new TensorProducer(new Operation.ExpandFromShape(broadcast), List.of(view, sizes)).output(0);
            // This is an exact-shape view under the gate-width check, not a bidirectional broadcast.
            return RuntimeShapeOps.reshape(expanded, sizes, true, broadcast);
        }
    }

    private static boolean sameShape(Shape a, Shape b, BiPredicate<Dimension, Dimension> sameExtent) {
        if (a.rank() != b.rank()) return false;
        for (int axis = 0; axis < a.rank(); axis++)
            if (!sameExtent.test(a.dimension(axis), b.dimension(axis))) return false;
        return true;
    }

    private static Shape shape(Tensor tensor) {
        var desc = tensor.descriptor();
        require(!desc.hasLogicalFormat() && desc.shape().isRanked(), "Transformer operations require ordinary ranked tensors");
        return desc.shape();
    }

    private static boolean activationType(DataType type) {
        return type == DataType.FLOAT16 || type == DataType.BFLOAT16 || type == DataType.FLOAT32;
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new IllegalArgumentException(message);
    }
}
