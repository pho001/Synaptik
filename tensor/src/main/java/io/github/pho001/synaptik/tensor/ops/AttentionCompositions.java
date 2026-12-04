package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.ExtentChecks;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.function.BiPredicate;
import java.util.function.UnaryOperator;

import static io.github.pho001.synaptik.tensor.internal.ExtentChecks.checkedView;
import static io.github.pho001.synaptik.tensor.ops.AttentionOps.*;

/** Primitive tensor compositions for attention policies not covered by the fused SDPA operation. */
final class AttentionCompositions {
    private AttentionCompositions() {}

    static GroupedAttentionResult grouped(Tensor query, Tensor key, Tensor value, Tensor mask, CachePolicy cache,
                                          GroupedAttentionOptions options, BiPredicate<Dimension, Dimension> sameExtent) {
        var type = query.descriptor().dataType();
        var valueType = value.descriptor().dataType();
        var precision = options.softmaxPrecision().orElse(type);
        require(floating(type) && floating(valueType), "Attention requires floating inputs");
        expect(query, type, 4, "Q");
        expect(key, type, 4, "K");
        expect(value, valueType, 4, "V");
        var qs = shape(query);
        var checks = new ExtentChecks(sameExtent);
        var aligned = alignInputs(query, key, value, checks);
        key = aligned.key();
        value = aligned.value();
        var heads = qs.dimension(1);
        var kvHeads = shape(key).dimension(1);
        var queryLength = qs.dimension(2);
        var groups = checkedGroups(query, key, checks);
        var groupedLength = groups == null ? null : DimensionExpressions.multiply(groups, queryLength);

        Tensor pastKey = null;
        Tensor lengths = null;
        Optional<KeyValue> present = Optional.empty();
        if (cache instanceof ValidLengths valid) {
            lengths = valid.lengths();
            expect(lengths, DataType.INT64, 1, "valid lengths");
            var lengthBatch = shape(lengths).dimension(0);
            var batch = qs.dimension(0);
            require(sameExtent.test(lengthBatch, batch) || !lengthBatch.isStatic() || !batch.isStatic(),
                    "Attention requires one valid length per batch");
            var badLength = lengths.lessThan(int64(0)).logicalOr(lengths.greaterThan(extent(key, 2))).any();
            var checkedSize = extent(query, 0).expandDims(0).add(IndexOps.checkedZero(badLength));
            lengths = RuntimeShapeOps.reshape(lengths, checkedSize, true, Shape.ofDimensions(batch));
        } else if (cache instanceof AppendCache append) {
            if (append.past().isPresent()) {
                var past = alignCache(append.past().orElseThrow(), key, value, checks);
                pastKey = past.key();
                var pastValue = past.value();
                key = Tensor.concat(2, pastKey, key);
                value = Tensor.concat(2, pastValue, value);
            }
            present = Optional.of(new KeyValue(key, value));
        }

        var attentionKey = key;
        var attentionValue = value;
        if (groups != null && (type == DataType.FLOAT16 || type == DataType.BFLOAT16)) {
            // Preserve the per-head contraction layout at low precision: tiling groups together can change rounding.
            attentionKey = repeatHeads(key, heads, groups);
            attentionValue = repeatHeads(value, heads, groups);
            groupedLength = null;
        }
        var factor = factor(query, options.scale(), type, false);
        var scaledQ = query.mul(factor);
        var scaledKT = attentionKey.permute(0, 1, 3, 2).mul(factor);
        // Combining the query groups along the free matrix row axis reuses the KV head without repeating its cache.
        var raw = groupedLength == null ? scaledQ.matmul(scaledKT)
                : reframe(reframe(scaledQ, kvHeads, groupedLength).matmul(scaledKT), heads, queryLength);
        var capped = raw;
        if (options.softcap() != 0) {
            var cap = Tensor.scalar(floatingScalar(type, options.softcap()));
            capped = raw.div(cap).tanh().mul(cap);
        }
        var logits = capped;
        Tensor zero = null;
        Tensor fullyMasked = null;
        if (mask != null || options.causal() || options.leftWindow() >= 0 || options.rightWindow() >= 0 || lengths != null) {
            zero = Tensor.scalar(ScalarValue.zero(type));
            var negInf = floatingScalar(type, Double.NEGATIVE_INFINITY);
            var bias = mask == null ? null : maskBias(mask, key, shape(raw), options.maskPadding(), zero, negInf);
            if (options.causal() || options.leftWindow() >= 0 || options.rightWindow() >= 0 || lengths != null) {
                var allowed = structuralMask(query, key, pastKey, lengths, options.leftWindow(), options.causal() ? 0 : options.rightWindow());
                var additional = Tensor.where(allowed, zero, Tensor.scalar(negInf));
                bias = bias == null ? additional : bias.add(additional);
            }
            logits = logits.add(bias);
            // Test the bias, not logits: +inf + -inf can produce NaN.
            var rowBias = shape(bias).rank() == 0 ? bias : bias.max(-1, true);
            fullyMasked = rowBias.equalTo(Tensor.scalar(negInf));
        }
        var probabilities = guardedSoftmax(logits, precision).cast(type);
        if (fullyMasked != null) probabilities = Tensor.where(fullyMasked, zero, probabilities);

        var matmulType = DataTypePromotion.promoteFloating(type, valueType);
        var p = probabilities.cast(matmulType);
        var values = attentionValue.cast(matmulType);
        var output = (groupedLength == null ? p.matmul(values)
                : reframe(reframe(p, kvHeads, groupedLength).matmul(values), heads, queryLength)).cast(type);
        if (fullyMasked != null) output = Tensor.where(fullyMasked, zero, output);
        var stage = options.scores().orElse(null);
        Tensor scores = stage == null ? null : switch (stage) {
            case RAW -> raw;
            case CAPPED -> capped;
            case MASKED -> logits;
            case PROBABILITIES -> probabilities;
        };
        var checked = checks.checkedZero();
        if (checked != null)
            present = present.map(pair -> new KeyValue(guard(pair.key(), checked), guard(pair.value(), checked)));
        return new GroupedAttentionResult(guard(output, checked), present, Optional.ofNullable(guard(scores, checked)));
    }

    static Tensor flex(Tensor query, Tensor key, Tensor value, FlexAttentionOptions options,
                       BiPredicate<Dimension, Dimension> sameExtent) {
        var type = query.descriptor().dataType();
        require(floating(type), "FlexAttention requires floating inputs");
        expect(query, type, 4, "Q");
        expect(key, type, 4, "K");
        expect(value, type, 4, "V");
        var checks = new ExtentChecks(sameExtent);
        var aligned = alignInputs(query, key, value, checks);
        key = aligned.key();
        value = aligned.value();
        var repeat = checkedGroups(query, key, checks);
        if (repeat != null) {
            var heads = shape(query).dimension(1);
            key = repeatHeads(key, heads, repeat);
            value = repeatHeads(value, heads, repeat);
        }
        var compute = options.softmaxPrecision().orElse(type == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32);
        var factor = factor(query, options.scale(), type, true);
        var scores = query.mul(factor).matmul(key.mul(factor).permute(0, 1, 3, 2)).cast(compute);
        scores = modify(options.scoreModifier().orElse(null), scores, "score", sameExtent);
        var probabilities = modify(options.probabilityModifier().orElse(null), scores.softmax(-1), "probability", sameExtent);
        return guard(probabilities.matmul(value.cast(compute)).cast(type), checks.checkedZero());
    }

    private static Tensor modify(UnaryOperator<Tensor> modifier, Tensor input, String name,
                                 BiPredicate<Dimension, Dimension> sameExtent) {
        if (modifier == null) return input;
        var result = Objects.requireNonNull(modifier.apply(input), name + " modifier result");
        var shape = shape(result);
        require(input.descriptor().hasSameElementType(result.descriptor()) && shape.isRanked() && shape.rank() == 4,
                "FlexAttention " + name + " modifier must preserve rank and element type");
        var expected = shape(input);
        if (shape.equals(expected)) return result;
        var checks = new ExtentChecks(sameExtent);
        for (int axis = 0; axis < 4; axis++)
            checks.match(result, axis, expected.dimension(axis), extent(input, axis),
                    "FlexAttention " + name + " modifier must preserve extents");
        return checkedView(result, expected, RuntimeShapeOps.shape(input), checks.checkedZero());
    }

    private static Tensor factor(Tensor query, Optional<ScalarValue> scale, DataType type, boolean castLiteral) {
        var explicit = scale.orElse(null);
        if (explicit != null && explicit.dataType() == DataType.FLOAT64) {
            double root = Math.sqrt(explicit.float64Value());
            return Tensor.scalar(floatingScalar(type, root));
        }
        float root;
        if (explicit != null) {
            root = (float) Math.sqrt(explicit.float32Value());
        } else if (shape(query).dimension(3) instanceof StaticDimension depth) {
            float inverse = 1f / (float) Math.sqrt((float) depth.size());
            root = (float) Math.sqrt(inverse);
        } else {
            return extent(query, 3).cast(DataType.FLOAT32).sqrt().reciprocal().sqrt().cast(type);
        }
        return castLiteral ? Tensor.scalar(ScalarValue.float32(root)).cast(type) : Tensor.scalar(floatingScalar(type, root));
    }

    private static Tensor reframe(Tensor input, Dimension heads, Dimension length) {
        var s = shape(input);
        return input.reshape(Shape.ofDimensions(s.dimension(0), heads, length, s.dimension(3)));
    }

    private static Tensor repeatHeads(Tensor input, Dimension heads, Dimension groups) {
        var s = shape(input);
        return input.expandDims(2).expand(Shape.ofDimensions(s.dimension(0), s.dimension(1), groups,
                s.dimension(2), s.dimension(3))).reshape(Shape.ofDimensions(s.dimension(0), heads, s.dimension(2), s.dimension(3)));
    }

    private static Tensor maskBias(Tensor mask, Tensor key, Shape target, MaskPadding padding, Tensor zero, ScalarValue negInf) {
        var ms = shape(mask);
        var type = mask.descriptor().dataType();
        var encoded = mask.descriptor().encodedDataType().orElse(null);
        require(ms.isRanked() && ms.rank() <= 4 && (encoded != null ? encoded.unsigned()
                        : type == DataType.BOOL || type.isIntegral() || floating(type)),
                "Attention mask must be a broadcastable boolean or numeric tensor");
        var bias = type == DataType.BOOL ? Tensor.where(mask, zero, Tensor.scalar(negInf)) : mask.cast(negInf.dataType());
        if (ms.rank() == 0) return bias;
        if (padding == MaskPadding.PAD_WITH_NEGATIVE_INFINITY && !ms.dimension(-1).equals(target.dimension(-1))) {
            var after = new long[ms.rank()];
            if (ms.dimension(-1) instanceof StaticDimension from && target.dimension(-1) instanceof StaticDimension to) {
                require(from.size() <= to.size(), "Attention mask is longer than the KV sequence");
                after[ms.rank() - 1] = to.size() - from.size();
                bias = bias.pad(new long[ms.rank()], after, negInf);
            } else {
                // One sentinel column supplies -inf to every padded position, including empty masks.
                after[ms.rank() - 1] = 1;
                var width = extent(mask, ms.rank() - 1);
                var indices = coordinates(key, 2).minimum(width);
                bias = IndexOps.checkedOperand(bias, width.greaterThan(extent(key, 2)))
                        .pad(new long[ms.rank()], after, negInf).gather(indices, -1);
            }
        }
        // Avoid broadcasting the bias across batch/heads unless symbolic axes need a directional constraint.
        var actual = shape(bias);
        for (int i = 1; i <= actual.rank(); i++) {
            var from = actual.dimension(-i);
            var to = target.dimension(-i);
            if (from.equals(to) || from instanceof StaticDimension fixed && fixed.size() == 1) continue;
            if (from instanceof StaticDimension && to instanceof StaticDimension)
                throw new IllegalArgumentException("Attention mask is not broadcastable to the scores");
            return bias.expand(target);
        }
        return bias;
    }

    private static Tensor structuralMask(Tensor query, Tensor key, Tensor past, Tensor nonpad, long left, long right) {
        var columns = coordinates(key, 2);
        var lengths = nonpad == null ? null : nonpad.expandDims(1).expandDims(2).expandDims(3);
        var allowed = lengths == null ? null : columns.lessThan(lengths);
        if (left < 0 && right < 0) return allowed;
        var rows = coordinates(query, 2).expandDims(1);
        if (lengths != null) rows = rows.add(lengths.sub(extent(query, 2)));
        else if (past != null) rows = rows.add(extent(past, 2));
        var distance = rows.sub(columns);
        if (left >= 0) allowed = intersect(allowed, distance.lessOrEqual(int64(left)));
        if (right >= 0) allowed = intersect(allowed, distance.greaterOrEqual(int64(-right)));
        return allowed;
    }

    private static Tensor guardedSoftmax(Tensor logits, DataType precision) {
        var x = logits.cast(precision);
        var zero = Tensor.scalar(ScalarValue.zero(precision));
        var maximum = x.max(-1, true);
        var none = maximum.equalTo(Tensor.scalar(floatingScalar(precision, Double.NEGATIVE_INFINITY)));
        var positive = maximum.equalTo(Tensor.scalar(floatingScalar(precision, Double.POSITIVE_INFINITY)));
        var normal = Tensor.where(positive, Tensor.scalar(floatingScalar(precision, Double.NaN)), x.softmax(-1));
        return Tensor.where(none, zero, normal);
    }

    private static Tensor intersect(Tensor first, Tensor second) {
        return first == null ? second : first.logicalAnd(second);
    }

    private static Tensor coordinates(Tensor tensor, int axis) {
        return Tensor.iota(Shape.ofDimensions(shape(tensor).dimension(axis)), 0, DataType.INT64);
    }

    private static Tensor extent(Tensor tensor, int axis) {
        return shape(tensor).dimension(axis) instanceof StaticDimension fixed ? int64(fixed.size())
                : new TensorProducer(new IndexOperation.ShapeOf(axis, axis + 1), List.of(tensor)).output(0).squeeze(0);
    }

    private static Tensor int64(long value) {
        return Tensor.scalar(ScalarValue.int64(value));
    }

    private static KeyValue alignInputs(Tensor q, Tensor k, Tensor v, ExtentChecks checks) {
        var qs = shape(q);
        var ks = shape(k);
        var vs = shape(v);
        var batch = qs.dimension(0);
        var heads = ks.dimension(1);
        var time = ks.dimension(2);
        var depth = qs.dimension(3);
        var b = extent(q, 0);
        var h = extent(k, 1);
        var t = extent(k, 2);
        var d = extent(q, 3);
        var message = "Attention batch or KV axes mismatch";
        checks.match(k, 0, batch, b, message);
        checks.match(v, 0, batch, b, message);
        checks.match(v, 1, heads, h, message);
        checks.match(v, 2, time, t, message);
        checks.match(k, 3, depth, d, "Attention Q/K depth mismatch");
        return new KeyValue(checkedView(k, Shape.ofDimensions(batch, heads, time, depth), Tensor.stack(0, b, h, t, d), null),
                checkedView(v, Shape.ofDimensions(batch, heads, time, vs.dimension(3)), Tensor.stack(0, b, h, t, extent(v, 3)), null));
    }

    private static KeyValue alignCache(KeyValue past, Tensor key, Tensor value, ExtentChecks checks) {
        expect(past.key(), key.descriptor().dataType(), 4, "past key");
        expect(past.value(), value.descriptor().dataType(), 4, "past value");
        var time = shape(past.key()).dimension(2);
        var t = extent(past.key(), 2);
        return new KeyValue(cacheView(past.key(), key, time, t, checks), cacheView(past.value(), value, time, t, checks));
    }

    private static Tensor cacheView(Tensor past, Tensor current, Dimension time, Tensor t, ExtentChecks checks) {
        var shape = shape(current);
        var b = extent(current, 0);
        var h = extent(current, 1);
        var d = extent(current, 3);
        var message = "Attention past cache and current state shape mismatch";
        checks.match(past, 0, shape.dimension(0), b, message);
        checks.match(past, 1, shape.dimension(1), h, message);
        checks.match(past, 2, time, t, "Attention past cache sequence lengths differ");
        checks.match(past, 3, shape.dimension(3), d, message);
        return checkedView(past, Shape.ofDimensions(shape.dimension(0), shape.dimension(1), time, shape.dimension(3)),
                Tensor.stack(0, b, h, t, d), null);
    }

    private static Dimension checkedGroups(Tensor query, Tensor key, ExtentChecks checks) {
        var message = "Attention head counts and Q/K depth must be positive";
        checks.positive(query, 1, message);
        checks.positive(key, 1, message);
        checks.positive(query, 3, message);
        var heads = shape(query).dimension(1);
        var kvHeads = shape(key).dimension(1);
        if (heads.equals(kvHeads)) return null;
        var groups = DimensionExpressions.exactDivide(heads, kvHeads);
        if (!groups.isStatic()) {
            var qh = extent(query, 1);
            var kh = extent(key, 1);
            var divisor = kh.maximum(ScalarValue.int64(1));
            var quotient = new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, List.of(qh, divisor)).output(0);
            checks.reject(quotient.mul(kh).notEqualTo(qh));
        }
        return groups;
    }

    private static Tensor guard(Tensor result, Tensor checked) {
        return result == null || checked == null ? result
                : checkedView(result, shape(result), RuntimeShapeOps.shape(result), checked);
    }

    private static void expect(Tensor input, DataType type, int rank, String name) {
        require(!input.descriptor().hasLogicalFormat() && input.descriptor().dataType() == type
                        && shape(input).isRanked() && shape(input).rank() == rank, "Attention " + name + " dtype or rank mismatch");
    }

    static boolean floating(DataType type) {
        return type == DataType.FLOAT16 || type == DataType.BFLOAT16 || type == DataType.FLOAT32 || type == DataType.FLOAT64;
    }

    private static ScalarValue floatingScalar(DataType type, double value) {
        return switch (type) {
            case FLOAT64 -> ScalarValue.float64(value);
            case FLOAT32 -> ScalarValue.float32((float) value);
            case FLOAT16 -> ScalarValue.float16((float) value);
            case BFLOAT16 -> ScalarValue.bfloat16((float) value);
            default -> throw new IllegalArgumentException("Expected floating attention dtype, got " + type);
        };
    }

    private static Shape shape(Tensor input) { return input.descriptor().shape(); }

    private static void require(boolean condition, String message) {
        if (!condition) throw new IllegalArgumentException(message);
    }
}
