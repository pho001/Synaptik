package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;
import java.util.Optional;

/** Type rules shared by fitted-value authoring and rebinding native value instructions. */
public final class ValueFeatureOps {
    private ValueFeatureOps() {}

    /** Resolves a label table's logical element kind, preserving the narrow INT16 format. */
    public static ValueType labelType(String kind, Shape shape) {
        return switch (kind) {
            case "TEXT" -> new ValueType.Text(shape);
            case "INT16" -> new ValueType.Tensor(new TensorDescriptor(NarrowInteger.INT16, shape));
            case "INT32", "INT64", "FLOAT32", "FLOAT64" -> new ValueType.Tensor(new TensorDescriptor(DataType.valueOf(kind), shape));
            default -> throw new IllegalArgumentException("Unknown fitted label kind: " + kind);
        };
    }

    /** Flattens the index axes and replaces the final feature axis; a vector gets a leading unit axis. */
    public static Shape textFeatureShape(ValueType.Text data, ValueType.Tensor indices) {
        require(isNumeric(indices, DataType.INT64), "ArrayFeatureExtractor requires INT64 indices");
        var input = data.shape();
        if (!input.isRanked()) return input;
        require(input.rank() > 0, "ArrayFeatureExtractor requires data with at least one axis");
        var axes = new Dimension[Math.max(2, input.rank())];
        if (input.rank() == 1) axes[0] = new StaticDimension(1);
        else for (int i = 0; i < input.rank() - 1; i++) axes[i] = input.dimension(i);
        var shape = indices.descriptor().shape();
        Dimension count = new StaticDimension(1);
        if (shape.isRanked()) {
            for (var axis : shape.dimensions()) count = DimensionExpressions.multiply(count, axis);
        } else count = DimensionExpressions.unknown(0, Optional.empty());
        axes[axes.length - 1] = count;
        return Shape.ofDimensions(axes);
    }

    /** Validates token storage and preserves the batch axis of a fitted n-gram reduction. */
    public static Shape tokenFeatureShape(ValueType tokens, long width, boolean text) {
        require(text ? tokens instanceof ValueType.Text : isNumeric(tokens, DataType.INT32) || isNumeric(tokens, DataType.INT64),
                "TF-IDF requires a matching text or INT32/INT64 token pool");
        var shape = ValueTypes.shape(tokens);
        if (!shape.isRanked()) return shape;
        require(shape.rank() == 1 || shape.rank() == 2, "TF-IDF tokens must be a vector or matrix");
        return shape.rank() == 1 ? Shape.of(width) : Shape.ofDimensions(shape.dimension(0), new StaticDimension(width));
    }

    /** Checks the fixed vocabulary against one score vector or a matrix of score rows. */
    public static void checkZipScores(ValueType.Tensor scores, int labels) {
        require(isNumeric(scores, DataType.FLOAT32), "ZipMap requires FLOAT32 scores");
        var shape = scores.descriptor().shape();
        if (shape.isRanked()) {
            require(shape.rank() == 1 || shape.rank() == 2, "ZipMap expects [C] or [N,C]");
            require(!(shape.dimension(-1) instanceof StaticDimension dim) || dim.size() == labels,
                    "ZipMap label count does not match input columns");
        }
    }

    static ValueOperation rebind(ValueOperation fitted, List<Port> operands, String output) {
        var input = operands.getFirst().type();
        var previous = fitted.outputs().getFirst().type();
        var data = fitted.integers();
        var text = fitted.text();
        var type = switch (fitted.kind()) {
            case ML_LABEL_ENCODER, ML_CATEGORY_MAPPER -> {
                require(input instanceof ValueType.Text || input instanceof ValueType.Tensor, "Label input must be dense");
                var shape = ValueTypes.shape(input);
                boolean category = fitted.kind() == StructuredGraph.ValueKind.ML_CATEGORY_MAPPER;
                var key = category ? previous instanceof ValueType.Text ? "INT64" : "TEXT" : text.getFirst();
                require(labelType(key, shape).accepts(input), "Fitted label key type must match the new input");
                yield ValueTypes.withShape(previous, shape);
            }
            case ML_TEXT_FEATURE_EXTRACTOR -> {
                if (!(input instanceof ValueType.Text source) || !(operands.get(1).type() instanceof ValueType.Tensor indices))
                    throw new IllegalArgumentException("Text feature selection requires text and INT64 indices");
                yield new ValueType.Text(textFeatureShape(source, indices));
            }
            case ML_TEXT_ONE_HOT_ENCODER -> {
                if (!(input instanceof ValueType.Text source)) throw new IllegalArgumentException("Text one-hot encoding requires text");
                yield ValueTypes.withShape(previous, ValueTypes.insertAxis(source.shape(), -1, new StaticDimension(text.size())));
            }
            case TEXT_TF_IDF -> {
                int start = 5 + Math.toIntExact(data.get(3));
                int end = start + Math.toIntExact(data.get(4));
                long width = 0;
                for (int i = start; i < end; i++) width = Math.max(width, data.get(i) + 1);
                yield ValueTypes.withShape(previous, tokenFeatureShape(input, width, text.size() > 1));
            }
            case ML_ZIP_MAP -> {
                if (!(previous instanceof ValueType.Sequence sequence) || !(sequence.element() instanceof ValueType.Associative map)
                        || !(input instanceof ValueType.Tensor scores))
                    throw new IllegalArgumentException("Expected a fitted ZipMap and tensor scores");
                checkZipScores(scores, map.key() == ValueType.KeyType.STRING ? text.size() - 1 : data.size());
                yield previous;
            }
            default -> throw new AssertionError(fitted.kind());
        };
        return new ValueOperation(fitted.kind(), operands.stream().map(Port::name).toList(), List.of(new Port(output, type)), data, text);
    }

    private static boolean isNumeric(ValueType type, DataType expected) {
        return type instanceof ValueType.Tensor tensor && !tensor.descriptor().hasLogicalFormat() && tensor.descriptor().dataType() == expected;
    }

    private static void require(boolean valid, String message) {
        if (!valid) throw new IllegalArgumentException(message);
    }
}
