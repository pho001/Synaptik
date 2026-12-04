package io.github.pho001.synaptik.ml;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.HashSet;
import java.util.List;

/** Feature transforms and predictions from fitted numeric parameters. */
public final class FittedModels {
    private static final StaticDimension ONE = new StaticDimension(1);

    private FittedModels() {}

    public enum Norm { MAX, L1, L2 }
    public enum ScoreTransform { NONE, LOGISTIC, SOFTMAX, SOFTMAX_ZERO, PROBIT }

    /** Score layout and decision rule; decisions use transformed scores before final FLOAT32 conversion. */
    public enum LinearDecision {
        BEST_TRANSFORMED,
        BINARY_SIGNED_MARGIN,
        THRESHOLD_TRANSFORMED,
        /** Infer one signed-margin row or two independent score rows from the fitted data and feature width. */
        BINARY_BY_WIDTH
    }

    public enum FloatingKeyEquality {
        /** Distinguish signed zeros and NaN payloads. */
        STORED_BITS,
        /** Tie signed zeros and treat all NaNs as one key. */
        NUMERIC_WITH_NAN
    }

    public record Classification(Tensor labels, Tensor scores) {
        public List<Tensor> outputs() { return List.of(labels, scores); }
    }

    /** Classifies using target-major coefficient rows. For a one-label threshold, zero is the fallback. */
    public static Classification linearClassifier(Tensor input, List<Float> coefficients, List<Float> intercepts,
                                                   List<Long> labels, LinearDecision decision, ScoreTransform transform) {
        var scores = linearScores(input, coefficients, intercepts, labels.size(), decision, transform);
        var predicted = decision == LinearDecision.THRESHOLD_TRANSFORMED
                ? Tensor.where(unaryPositive(scores, transform), Tensor.scalar(ScalarValue.int64(labels.getFirst())),
                        Tensor.scalar(ScalarValue.int64(0)))
                : integerVector(labels).gather(firstMaximum(scores), 0);
        return new Classification(predicted, scores.cast(DataType.FLOAT32));
    }

    /** Returns zero-based class indices; the threshold case returns 0 for fallback and 1 for the only class. */
    public static Classification linearOrdinalClassifier(Tensor input, List<Float> coefficients, List<Float> intercepts,
                                                          int classes, LinearDecision decision, ScoreTransform transform) {
        var scores = linearScores(input, coefficients, intercepts, classes, decision, transform);
        var indices = decision == LinearDecision.THRESHOLD_TRANSFORMED
                ? unaryPositive(scores, transform).cast(DataType.INT64) : firstMaximum(scores);
        return new Classification(indices, scores.cast(DataType.FLOAT32));
    }

    private static Tensor unaryPositive(Tensor scores, ScoreTransform transform) {
        return scores.squeeze(1).greaterOrEqual(real(scores.descriptor().dataType(), transform == ScoreTransform.NONE ? 0 : 0.5));
    }

    private static Tensor linearScores(Tensor input, List<Float> coefficients, List<Float> intercepts, int classes,
                                       LinearDecision decision, ScoreTransform transform) {
        var shape = vectorOrMatrix(input, "LinearClassifier");
        require(!coefficients.isEmpty(), "LinearClassifier requires coefficients");
        if (decision == LinearDecision.BINARY_BY_WIDTH) {
            require(classes == 2, "LinearClassifier width-based layout needs two classes");
            int count = coefficients.size();
            if (!intercepts.isEmpty()) {
                require(intercepts.size() == 1 || intercepts.size() == 2,
                        "LinearClassifier requires one or two binary coefficient blocks");
                decision = intercepts.size() == 1 ? LinearDecision.BINARY_SIGNED_MARGIN : LinearDecision.BEST_TRANSFORMED;
            } else if (shape.dimension(-1) instanceof StaticDimension width) {
                decision = width.size() == count ? LinearDecision.BINARY_SIGNED_MARGIN : LinearDecision.BEST_TRANSFORMED;
            } else if ((count & 1) != 0) {
                decision = LinearDecision.BINARY_SIGNED_MARGIN;
            } else {
                var matrix = computationInput(shape.rank() == 1 ? input.expandDims(0) : input);
                var weights = floatVector(coefficients, matrix.descriptor().dataType());
                var compact = extent(matrix, 1).equalTo(Tensor.scalar(ScalarValue.int64(count)));
                return RuntimeControlOps.conditional(compact, List.of(matrix, weights),
                        binaryBranch(matrix, weights, 1, count, transform),
                        binaryBranch(matrix, weights, 2, count / 2, transform)).getFirst();
            }
        }
        require(switch (decision) {
            case BEST_TRANSFORMED -> classes >= 2;
            case BINARY_SIGNED_MARGIN -> classes == 2;
            case THRESHOLD_TRANSFORMED -> classes == 1;
            case BINARY_BY_WIDTH -> throw new AssertionError("Binary layout was not resolved");
        }, "LinearClassifier decision policy does not match the class count");
        int blocks = decision == LinearDecision.BINARY_SIGNED_MARGIN ? 1 : classes;
        require(coefficients.size() % blocks == 0 && (intercepts.isEmpty() || intercepts.size() == blocks),
                "LinearClassifier needs equal nonempty coefficient blocks and one intercept per block when supplied");
        int width = coefficients.size() / blocks;
        require(!(shape.dimension(-1) instanceof StaticDimension extent) || extent.size() == width,
                "LinearClassifier coefficient width must match the input feature dimension");
        var x = computationInput(shape.rank() == 1 ? input.expandDims(0) : input);
        var type = x.descriptor().dataType();
        return linearProjection(x, floatVector(coefficients, type), intercepts.isEmpty() ? null : floatVector(intercepts, type),
                blocks, width, decision == LinearDecision.BINARY_SIGNED_MARGIN, transform);
    }

    private static FunctionBody binaryBranch(Tensor matrix, Tensor weights, int blocks, int width, ScoreTransform transform) {
        var features = Tensor.input(matrix.descriptor());
        var coefficients = Tensor.input(weights.descriptor());
        var columns = Tensor.scalar(ScalarValue.int64(width));
        if (blocks == 2) {
            // A wrong width must fail even if the matrix is empty and has no elements to reshape.
            var invalid = extent(features, 1).notEqualTo(columns).cast(DataType.INT64);
            columns = Tensor.full(Shape.of(1), ScalarValue.int64(width)).gather(invalid, 0);
        }
        var shape = Shape.ofDimensions(features.descriptor().shape().dimension(0), new StaticDimension(width));
        var checked = RuntimeShapeOps.reshape(features, Tensor.stack(0, extent(features, 0), columns), true, shape);
        // The compact branch performs its transform at FLOAT32 precision. Widen only the finished scores
        // to join them with the full branch before choosing labels in its original precision.
        var scores = linearProjection(checked, coefficients, null, blocks, width, blocks == 1, transform)
                .cast(matrix.descriptor().dataType());
        return FunctionBody.recomputing(List.of(features, coefficients), List.of(scores));
    }

    private static Tensor linearProjection(Tensor x, Tensor weights, Tensor intercepts, int blocks, int width,
                                           boolean signedMargin, ScoreTransform transform) {
        var scores = x.matmul(weights.reshape(blocks, width).transpose());
        if (intercepts != null) scores = scores.add(intercepts);
        // Historical compact binary models convert their signed margin to FLOAT32 before transformation.
        if (signedMargin)
            scores = Tensor.concat(1, scores.neg(), scores).cast(DataType.FLOAT32);
        return transform(scores, transform);
    }

    /** A fitted categorical transform, not tensor OneHot with a numeric depth operand. */
    public static Tensor oneHotCategories(Tensor input, List<Long> categories, boolean allowUnknown) {
        require(!categories.isEmpty(), "OneHotEncoder requires at least one category");
        require(new HashSet<>(categories).size() == categories.size(), "OneHotEncoder categories must be unique");
        var matches = input.cast(DataType.INT64).expandDims(-1).equalTo(integerVector(categories));
        var result = matches.cast(DataType.FLOAT32);
        if (allowUnknown) return result;
        var missing = matches.any(-1, true).logicalNot().cast(DataType.INT64);
        var guard = Tensor.full(Shape.of(1), ScalarValue.float32(0)).gather(missing, 0);
        return result.add(guard);
    }

    /** Maps keys to values, using the last matching entry or the supplied default. */
    public static Tensor encodeLabels(Tensor input, List<ScalarValue> keys, List<ScalarValue> values,
                                      ScalarValue fallback, FloatingKeyEquality equality) {
        require(keys.size() == values.size(), "LabelEncoder keys and values must have equal length");
        var keyType = input.descriptor().dataType();
        require(fittedType(keyType), "LabelEncoder requires FLOAT32, FLOAT64, INT32, or INT64 keys");
        boolean floating = keyType.isFloating();
        Tensor comparable = !floating ? input.cast(keyType) : new TensorProducer(
                new ElementwiseOperation.BitCast(keyType == DataType.FLOAT32 ? DataType.INT32 : DataType.INT64),
                List.of(input)).output(0);
        Tensor result = Tensor.scalar(fallback);
        for (int i = 0; i < keys.size(); i++) {
            var key = keys.get(i);
            require(key.dataType() == keyType && values.get(i).dataType() == fallback.dataType(),
                    "LabelEncoder table types must match the input and default");
            var match = floating ? floatingLabelMatch(input, comparable, key, equality) : comparable.equalTo(Tensor.scalar(key));
            result = Tensor.where(match, Tensor.scalar(values.get(i)), result);
        }
        return keys.isEmpty() ? result.expand(input.descriptor().shape()) : result;
    }

    private static Tensor floatingLabelMatch(Tensor input, Tensor comparable, ScalarValue key, FloatingKeyEquality equality) {
        boolean single = key.dataType() == DataType.FLOAT32;
        long bits = single ? Float.floatToRawIntBits(key.float32Value()) : Double.doubleToRawLongBits(key.float64Value());
        if (equality == FloatingKeyEquality.NUMERIC_WITH_NAN) {
            double value = single ? key.float32Value() : key.float64Value();
            if (Double.isNaN(value)) return input.isNaN();
            if (value == 0) {
                var negativeZero = single ? ScalarValue.int32(Integer.MIN_VALUE) : ScalarValue.int64(Long.MIN_VALUE);
                return comparable.equalTo(Tensor.scalar(ScalarValue.zero(comparable.descriptor().dataType())))
                        .logicalOr(comparable.equalTo(Tensor.scalar(negativeZero)));
            }
        }
        return comparable.equalTo(Tensor.scalar(single ? ScalarValue.int32((int) bits) : ScalarValue.int64(bits)));
    }

    public static Tensor binarizer(Tensor input, float threshold) {
        DataType type = input.descriptor().dataType();
        require(fittedType(type) && !input.descriptor().hasLogicalFormat(),
                "Binarizer requires FLOAT32, FLOAT64, INT32, or INT64 features");
        if (type.isFloating()) return input.greaterThan(real(type, threshold)).cast(type);
        // An integer is greater than a real threshold iff it is greater than its floor.
        // Keep the comparison integral: a float or double cast would lose large INT64 values.
        double boundary = type == DataType.INT32 ? 0x1p31 : 0x1p63;
        if (Float.isNaN(threshold) || threshold >= boundary) return input.greaterThan(input).cast(type);
        if (threshold < -boundary) return input.equalTo(input).cast(type);
        return input.greaterThan(Tensor.scalar(integer(type, (long) Math.floor(threshold)))).cast(type);
    }

    /** Empty parameter lists denote the identity offset or scale. */
    public static Tensor scale(Tensor input, List<Float> offsets, List<Float> scales) {
        require(offsets.isEmpty() || scales.isEmpty() || offsets.size() == scales.size(),
                "Scaler offset and scale must have equal lengths");
        var result = computationInput(input);
        var type = result.descriptor().dataType();
        if (!offsets.isEmpty()) result = result.sub(featureFloats(input, offsets, type, "Scaler offset"));
        if (!scales.isEmpty()) result = result.mul(featureFloats(input, scales, type, "Scaler scale"));
        return result.cast(DataType.FLOAT32);
    }

    /** Normalizes each row; MAX uses its largest signed value, not its largest magnitude. */
    public static Tensor normalize(Tensor input, Norm norm) {
        var shape = vectorOrMatrix(input, "Normalizer");
        if (shape.dimension(-1) instanceof StaticDimension width && width.size() == 0) return input.cast(DataType.FLOAT32);
        var x = computationInput(input);
        var divisor = switch (norm) {
            case MAX -> x.max(-1, true);
            case L1 -> x.abs().sum(-1, true);
            case L2 -> x.mul(x).sum(-1, true).sqrt();
        };
        var type = x.descriptor().dataType();
        return x.div(Tensor.where(divisor.equalTo(real(type, 0)), real(type, 1), divisor)).cast(DataType.FLOAT32);
    }

    public static Tensor extractFeatures(Tensor input, Tensor indices) {
        var shape = input.descriptor().shape();
        require(shape.isRanked() && shape.rank() > 0, "ArrayFeatureExtractor data must have at least one axis");
        var indexShape = indices.descriptor().shape();
        require(indices.descriptor().dataType() == DataType.INT64 && !indices.descriptor().hasLogicalFormat()
                        && indexShape.isRanked(), "ArrayFeatureExtractor requires ranked INT64 indices");
        if (indexShape.rank() == 0) indices = indices.expandDims(0);
        else if (indexShape.rank() > 1) {
            Dimension count = ONE;
            for (var axis : indexShape.dimensions()) count = DimensionExpressions.multiply(count, axis);
            indices = indices.reshape(Shape.ofDimensions(count));
        }
        int axis = shape.rank() - 1;
        var result = input.gather(wrap(indices, extent(input, axis)), axis);
        return shape.rank() == 1 ? result.expandDims(0) : result;
    }

    public static Tensor vectorize(List<Tensor> inputs, List<Long> dimensions) {
        require(!inputs.isEmpty(), "FeatureVectorizer requires at least one input");
        require(dimensions.isEmpty() || dimensions.size() == inputs.size(),
                "FeatureVectorizer inputdimensions must give one width per input");
        var elementType = inputs.getFirst().descriptor();
        var vectors = new Tensor[inputs.size()];
        for (int i = 0; i < vectors.length; i++) {
            var input = inputs.get(i);
            require(input.descriptor().hasSameElementType(elementType), "FeatureVectorizer inputs must have the same element type");
            var shape = vectorOrMatrix(input, "FeatureVectorizer");
            var vector = (shape.rank() == 1 ? input.expandDims(0) : input).cast(DataType.FLOAT32);
            if (!dimensions.isEmpty()) {
                long width = dimensions.get(i);
                require(width >= 0, "FeatureVectorizer widths must be nonnegative");
                if (shape.dimension(-1) instanceof StaticDimension actual) {
                    if (actual.size() < width) vector = padFeatures(vector, width - actual.size());
                    else if (actual.size() > width) {
                        vector = vector.slice(new long[]{0}, new long[]{width}, new int[]{1}, new long[]{1});
                    }
                } else {
                    // Route all missing features to one zero appended to each row.
                    var positions = Tensor.iota(Shape.of(width), 0, DataType.INT64)
                            .minimum(extent(vector, 1));
                    vector = padFeatures(vector, 1).gather(positions, 1);
                }
            }
            vectors[i] = vector;
        }
        return vectors.length == 1 ? vectors[0] : Tensor.concat(1, vectors);
    }

    private static Tensor padFeatures(Tensor input, long width) {
        return input.pad(new long[]{0, 0}, new long[]{0, width}, ScalarValue.float32(0));
    }

    public static Tensor imputeFloating(Tensor input, float replaced, List<Float> replacements) {
        vectorOrMatrix(input, "Imputer");
        var type = input.descriptor().dataType();
        require(type == DataType.FLOAT32 || type == DataType.FLOAT64, "Expected FLOAT32 or FLOAT64 features");
        var condition = Float.isNaN(replaced) ? input.isNaN() : input.equalTo(real(type, replaced));
        return Tensor.where(condition, featureFloats(input, replacements, type, "Imputer floating replacements"), input);
    }

    public static Tensor imputeIntegral(Tensor input, long replaced, List<Long> replacements) {
        vectorOrMatrix(input, "Imputer");
        var type = input.descriptor().dataType();
        require(type == DataType.INT32 || type == DataType.INT64, "Expected INT32 or INT64 features");
        int count = replacements.size();
        checkFeatureCount(input, count, "Imputer integral replacements");
        var replacement = count == 1 ? Tensor.scalar(integer(type, replacements.getFirst()))
                : Tensor.stack(0, replacements.stream().map(value -> Tensor.scalar(integer(type, value))).toArray(Tensor[]::new));
        return Tensor.where(input.equalTo(Tensor.scalar(integer(type, replaced))), replacement, input);
    }

    /** Evaluates one target-major coefficient row per target. */
    public static Tensor linearRegressor(Tensor input, int targets, List<Float> coefficients, List<Float> intercepts,
                                         ScoreTransform transform) {
        vectorOrMatrix(input, "LinearRegressor");
        require(targets > 0 && !coefficients.isEmpty() && coefficients.size() % targets == 0,
                "LinearRegressor requires one equal nonempty coefficient block per target");
        require(intercepts.isEmpty() || intercepts.size() == targets, "LinearRegressor needs one intercept per target");
        var x = computationInput(input);
        var type = x.descriptor().dataType();
        var weights = floatVector(coefficients, type).reshape(targets, coefficients.size() / targets).transpose();
        var scores = x.matmul(weights);
        if (!intercepts.isEmpty()) scores = scores.add(floatVector(intercepts, type));
        return transform(scores, transform).cast(DataType.FLOAT32);
    }

    public static Tensor transform(Tensor scores, ScoreTransform transform) {
        var type = scores.descriptor().dataType();
        return switch (transform) {
            case NONE -> scores;
            case LOGISTIC -> scores.sigmoid();
            case SOFTMAX -> scores.softmax(-1);
            case SOFTMAX_ZERO -> {
                var negativeMax = scores.max(-1, true).neg();
                var numerators = Tensor.where(scores.abs().greaterThan(real(type, 1e-7)),
                        scores.add(negativeMax).exp(), scores.mul(negativeMax.exp()));
                var sum = numerators.sum(-1, true);
                yield Tensor.where(sum.equalTo(real(type, 0)), real(type, 0.5), numerators.div(sum));
            }
            case PROBIT -> {
                var one = real(type, 1);
                var x = scores.mul(real(type, 2)).sub(one);
                var argument = one.sub(x).mul(x.add(one));
                var endpoints = argument.equalTo(real(type, 0));
                // Inverse-erf approximation with finite endpoint behavior.
                double a = 0.147;
                var log = Tensor.where(endpoints, one, argument).log();
                var v = log.mul(real(type, 0.5)).add(real(type, 2 / (Math.PI * a)));
                var magnitude = v.mul(v).sub(log.div(real(type, a))).sqrt().sub(v).sqrt().mul(real(type, Math.sqrt(2)));
                yield Tensor.where(x.lessThan(real(type, 0)), magnitude.neg(), magnitude);
            }
        };
    }

    static Tensor computationInput(Tensor input) {
        var descriptor = input.descriptor();
        var type = descriptor.dataType();
        require(!descriptor.hasLogicalFormat() && fittedType(type),
                "Fitted arithmetic requires FLOAT32, FLOAT64, INT32, or INT64 features");
        return type == DataType.FLOAT64 ? input : input.cast(DataType.FLOAT32);
    }

    private static boolean fittedType(DataType type) {
        return type == DataType.FLOAT32 || type == DataType.FLOAT64 || type == DataType.INT32 || type == DataType.INT64;
    }

    static Shape vectorOrMatrix(Tensor input, String operator) {
        var shape = input.descriptor().shape();
        require(shape.isRanked() && (shape.rank() == 1 || shape.rank() == 2), operator + " requires a vector or matrix");
        return shape;
    }

    private static void checkFeatureCount(Tensor input, int count, String name) {
        require(count > 0, name + " must not be empty");
        if (count == 1) return;
        var shape = input.descriptor().shape();
        require(shape.isRanked() && shape.rank() > 0, name + " requires a feature axis");
        require(!(shape.dimension(-1) instanceof StaticDimension width) || width.size() == count,
                name + " must contain either one value or one value per feature");
    }

    private static Tensor featureFloats(Tensor input, List<Float> values, DataType type, String name) {
        checkFeatureCount(input, values.size(), name);
        return values.size() == 1 ? real(type, values.getFirst()) : floatVector(values, type);
    }

    private static Tensor floatVector(List<Float> values, DataType type) {
        return Tensor.stack(0, values.stream().map(value -> real(type, value)).toArray(Tensor[]::new));
    }

    private static Tensor real(DataType type, double value) {
        return Tensor.scalar(type == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value));
    }

    private static ScalarValue integer(DataType type, long value) {
        require(type != DataType.INT32 || value >= Integer.MIN_VALUE && value <= Integer.MAX_VALUE,
                "Imputer replacement value does not fit INT32: " + value);
        return type == DataType.INT64 ? ScalarValue.int64(value) : ScalarValue.int32((int) value);
    }

    static void require(boolean valid, String message) {
        if (!valid) throw new IllegalArgumentException(message);
    }

    static Tensor integerVector(List<Long> values) {
        if (values.isEmpty()) return Tensor.full(Shape.of(0), ScalarValue.int64(0));
        return Tensor.stack(0, values.stream().map(value -> Tensor.scalar(ScalarValue.int64(value))).toArray(Tensor[]::new));
    }

    private static Tensor extent(Tensor data, int axis) {
        var fixed = data.descriptor().shape().dimension(axis).staticSize();
        return fixed.isPresent() ? Tensor.scalar(ScalarValue.int64(fixed.getAsLong()))
                : new TensorProducer(new IndexOperation.ShapeOf(axis, axis + 1), List.of(data)).output(0).squeeze(0);
    }

    private static Tensor wrap(Tensor indices, Tensor extent) {
        var negative = indices.lessThan(Tensor.scalar(ScalarValue.int64(0))).logicalAnd(indices.greaterOrEqual(extent.neg()));
        return Tensor.where(negative, indices.add(extent), indices);
    }

    // Exact ordering of floating storage: preserve subnormals, tie signed zeros, rank NaN first.
    static Tensor firstMaximum(Tensor scores) {
        return scoreKeys(scores).argMax(1);
    }

    private static Tensor scoreKeys(Tensor data) {
        var type = data.descriptor().dataType();
        if (!type.isFloating()) return data;
        var keyType = type == DataType.FLOAT64 ? DataType.INT64 : DataType.INT32;
        var bits = new TensorProducer(new ElementwiseOperation.BitCast(keyType), List.of(data)).output(0);
        var zero = Tensor.scalar(ScalarValue.zero(keyType));
        var highest = Tensor.scalar(keyType == DataType.INT64 ? ScalarValue.int64(Long.MAX_VALUE) : ScalarValue.int32(Integer.MAX_VALUE));
        var magnitude = new TensorProducer(ElementwiseOperation.Bitwise.AND, List.of(bits, highest)).output(0);
        var ordered = Tensor.where(bits.lessThan(zero), magnitude.neg(), magnitude);
        var infinity = Tensor.scalar(keyType == DataType.INT64 ? ScalarValue.int64(0x7ff0_0000_0000_0000L)
                : ScalarValue.int32(0x7f80_0000));
        return Tensor.where(magnitude.greaterThan(infinity), highest, ordered);
    }
}
