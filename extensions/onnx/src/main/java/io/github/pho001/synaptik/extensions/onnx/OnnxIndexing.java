package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.ops.IndexOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.narrow;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.stringAttribute;

final class OnnxIndexing {
    private OnnxIndexing() {}

    record Gather(int axis, boolean foldedIndices) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var input = operands.getFirst();
            var shape = input.descriptor().shape();
            return List.of(gather(input, operands.getLast(), shape.isRanked() ? shape.normalizeAxis(axis) : axis));
        }
    }

    static Tensor gather(Tensor data, Tensor indices, int axis) {
        return data.gather(IndexOps.normalizeNegativeIndices(indices, RuntimeShapeOps.extent(data, axis)), axis);
    }

    static boolean isIndexed(String kind) {
        return switch (kind) {
            case "GatherElements", "GatherND", "Scatter", "ScatterElements", "ScatterND" -> true;
            default -> false;
        };
    }

    static Indexed decodeIndexed(String kind, Map<String, AttributeProto> attributes, long opset) {
        boolean tuples = kind.equals("GatherND") || kind.equals("ScatterND");
        int selector = Math.toIntExact(integerAttribute(attributes.get(tuples ? "batch_dims" : "axis"), 0));
        var reduction = scatterKind(kind) ? reduction(attributes, opset) : ScatterReduction.NONE;
        return new Indexed(kind, selector, reduction, opset);
    }

    private static boolean scatterKind(String kind) {
        return kind.equals("Scatter") || kind.equals("ScatterElements") || kind.equals("ScatterND");
    }

    record Indexed(String kind, int selector, ScatterReduction reduction, long opset)
            implements OnnxGradientRouting.NativePlan {
        boolean writes() { return scatterKind(kind); }

        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var data = operands.getFirst();
            var indices = operands.get(1);
            var updates = writes() ? operands.get(2) : null;
            require(data.descriptor().dataType() != DataType.BFLOAT16 || opset >= 13 && !kind.equals("Scatter"),
                    kind + " does not admit BFLOAT16 in opset " + opset);
            var indexType = indices.descriptor();
            var shape = data.descriptor().shape();
            if (kind.equals("GatherND") || kind.equals("ScatterND")) {
                require(!indexType.hasLogicalFormat() && indexType.dataType() == DataType.INT64,
                        kind + " requires INT64 indices");
                int batch = selector;
                var indexShape = indices.descriptor().shape();
                require(batch >= 0 && (!shape.isRanked() || batch < shape.rank())
                                && (!indexShape.isRanked() || batch < indexShape.rank()),
                        kind + " batch_dims must be nonnegative and smaller than both ranks");
                boolean gather = kind.equals("GatherND");
                if (shape.isRanked() && indexShape.isRanked()) {
                    var fixed = indexShape.dimension(-1).staticSize();
                    var resultShape = gather ? null : updates.descriptor().shape();
                    int suffixRank = gather ? regions.annotatedRank() : resultShape.isRanked() ? resultShape.rank() : -1;
                    require(fixed.isPresent() || suffixRank >= 0, kind + " requires a fixed tuple width or result rank");
                    long depth = fixed.orElse(shape.rank() - batch + indexShape.rank() - 1L - suffixRank);
                    require(depth >= (gather ? 1 : 0) && depth <= shape.rank() - batch,
                            kind + " tuple width is outside the indexed rank");
                    if (fixed.isEmpty())
                        indices = new TensorProducer(new IndexOperation.TupleWidth(depth), List.of(indices)).output(0);
                }
                var normalized = IndexOps.normalizeNegativeTuples(data, indices, batch);
                return List.of(gather ? data.gatherNd(normalized, batch)
                        : scatter(kind, data, normalized, updates, 0, reduction));
            }
            require(!indexType.hasLogicalFormat()
                            && (indexType.dataType() == DataType.INT32 || indexType.dataType() == DataType.INT64),
                    kind + " requires INT32 or INT64 indices");
            int axis = shape.isRanked() ? shape.normalizeAxis(selector) : selector;
            var normalized = IndexOps.normalizeNegativeIndices(indices, RuntimeShapeOps.extent(data, axis));
            return List.of(kind.equals("GatherElements") ? data.gatherElements(normalized, axis)
                    : scatter(kind, data, normalized, updates, axis, reduction));
        }
    }

    private static Tensor scatter(String kind, Tensor data, Tensor indices, Tensor updates, int axis,
                                  ScatterReduction reduction) {
        var descriptor = data.descriptor();
        require(descriptor.hasSameElementType(updates.descriptor()), kind + " data and updates must have the same dtype");
        if (reduction == ScatterReduction.NONE) return nativeScatter(kind, data, indices, updates, axis, reduction);

        if (descriptor.dataType() == DataType.BOOL) {
            // The pinned ONNX references use NumPy BOOL addition (OR) and multiplication (AND).
            // Integer extrema implement both without counting updates or risking overflow.
            var logical = switch (reduction) {
                case ADD, MAX -> ScatterReduction.MAX;
                case MUL, MIN -> ScatterReduction.MIN;
                case NONE -> throw new AssertionError(reduction);
            };
            return nativeScatter(kind, data.cast(DataType.INT32), indices, updates.cast(DataType.INT32), axis, logical)
                    .cast(DataType.BOOL);
        }

        boolean arithmetic = reduction == ScatterReduction.ADD || reduction == ScatterReduction.MUL;
        var narrow = descriptor.narrowInteger().orElse(null);
        if (narrow != null && arithmetic) {
            require(narrow.bitWidth() >= 8, kind + " does not admit " + narrow + " data");
            // Reducing modulo 2^32 and then truncating gives the same low bits as wrapping at every update.
            return narrow(nativeScatter(kind, data.cast(DataType.INT32), indices, updates.cast(DataType.INT32),
                    axis, reduction), narrow);
        }

        var encoded = descriptor.encodedDataType().orElse(null);
        if (encoded != null && encoded.unsigned()) {
            if (arithmetic) {
                var workType = encoded == EncodedDataType.UINT32 ? DataType.INT32 : DataType.INT64;
                return OnnxNumericFormats.encode(nativeScatter(kind, OnnxNumericFormats.decode(data, workType), indices,
                        OnnxNumericFormats.decode(updates, workType), axis, reduction), encoded);
            }
            return OnnxNumericFormats.orderedValue(nativeScatter(kind, OnnxNumericFormats.orderedKey(data), indices,
                    OnnxNumericFormats.orderedKey(updates), axis, reduction), encoded);
        }
        return nativeScatter(kind, data, indices, updates, axis, reduction);
    }

    private static Tensor nativeScatter(String kind, Tensor data, Tensor indices, Tensor updates, int axis,
                                        ScatterReduction reduction) {
        return kind.equals("ScatterND") ? data.scatterNd(indices, updates, reduction)
                : data.scatterElements(indices, updates, axis, reduction);
    }

    static Tensor oneHot(Tensor index, Tensor depth, Tensor targets, Tensor values, long rawAxis, long opset) {
        var indexType = index.descriptor().dataType();
        require(indexType != DataType.BOOL && indexType != DataType.BFLOAT16, "Unsupported OneHot index dtype: " + indexType);
        var valueType = values.descriptor().dataType();
        require(valueType != DataType.BFLOAT16 || opset >= 28, "OneHot with BFLOAT16 values requires opset 28");
        int rank = index.descriptor().shape().rank();
        require(rawAxis >= -rank - 1L && rawAxis <= rank, "Invalid OneHot axis: " + rawAxis);
        int axis = (int) (rawAxis < 0 ? rawAxis + rank + 1L : rawAxis);
        return IndexOps.oneHotValues(index, depth, targets, values, axis, opset >= 11);
    }

    private static ScatterReduction reduction(Map<String, AttributeProto> attributes, long opset) {
        var mode = stringAttribute(attributes.get("reduction"), "none");
        return switch (mode) {
            case "none" -> ScatterReduction.NONE;
            case "add" -> ScatterReduction.ADD;
            case "mul" -> ScatterReduction.MUL;
            case "min", "max" -> {
                require(opset >= 18, "Scatter " + mode + " reduction requires opset 18");
                yield mode.equals("min") ? ScatterReduction.MIN : ScatterReduction.MAX;
            }
            default -> throw new IllegalArgumentException("Unknown Scatter reduction: " + mode);
        };
    }

    private static Tensor scalar(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
}
