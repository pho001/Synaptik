package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeSliceWindow;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.function.IntFunction;
import java.util.stream.IntStream;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;

final class OnnxReduction {
    private OnnxReduction() {}

    static boolean supports(String kind) {
        return kind(kind) != null;
    }

    static boolean axesInput(String kind, long opset) {
        return opset >= (kind.equals("ReduceSum") ? 13 : 18);
    }

    static Operation.ReduceKind kind(String name) {
        return switch (name) {
            case "ReduceSum" -> Operation.ReduceKind.SUM;
            case "ReduceMean" -> Operation.ReduceKind.MEAN;
            case "ReduceMin" -> Operation.ReduceKind.MIN;
            case "ReduceMax" -> Operation.ReduceKind.MAX;
            case "ReduceProd" -> Operation.ReduceKind.PROD;
            case "ReduceL1" -> Operation.ReduceKind.L1;
            case "ReduceL2" -> Operation.ReduceKind.L2;
            case "ReduceLogSum" -> Operation.ReduceKind.LOG_SUM;
            case "ReduceLogSumExp" -> Operation.ReduceKind.LOG_SUM_EXP;
            case "ReduceSumSquare" -> Operation.ReduceKind.SUM_SQUARE;
            default -> null;
        };
    }

    static String name(Operation.ReduceKind kind) {
        return switch (kind) {
            case SUM -> "ReduceSum";
            case MEAN -> "ReduceMean";
            case MIN -> "ReduceMin";
            case MAX -> "ReduceMax";
            case PROD -> "ReduceProd";
            case L1 -> "ReduceL1";
            case L2 -> "ReduceL2";
            case LOG_SUM -> "ReduceLogSum";
            case LOG_SUM_EXP -> "ReduceLogSumExp";
            case SUM_SQUARE -> "ReduceSumSquare";
        };
    }

    record Plan(Operation.ReduceKind kind, int[] fixedAxes, boolean keep, boolean noop, boolean foldedAxes,
                EncodedDataType encoded, NarrowInteger narrow) implements OnnxGradientRouting.NativePlan {
        boolean runtimeAxes() { return fixedAxes == null; }
        Plan withDataAxes() {
            return runtimeAxes() ? this : new Plan(kind, null, keep, noop, true, encoded, narrow);
        }

        boolean rankSensitive() {
            return runtimeAxes() || (fixedAxes.length == 0 ? !noop : Arrays.stream(fixedAxes).anyMatch(axis -> axis < 0));
        }

        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            return List.of(lower(operands.getFirst(), runtimeAxes() ? operands.get(1) : null, null,
                    regions.annotatedRank(), regions::runtimeShape));
        }

        Tensor lower(Tensor input, Tensor axes, RuntimeSliceWindow window, int annotatedRank, IntFunction<Shape> outputShape) {
            require(window == null || encoded == null || kind != Operation.ReduceKind.MEAN,
                    "Unsigned ReduceMean requires an unmasked reduction");
            if (window != null && fixedAxes != null) {
                var selected = selectedAxes(input.descriptor().shape().rank());
                return restore(window.reduce(kind, selected, keep, data -> fixed(kind, prepare(data), selected, keep)));
            }
            var data = prepare(window == null ? input : window.materialize());
            if (runtimeAxes()) return restore(runtime(data, axes, annotatedRank, outputShape));
            var shape = data.descriptor().shape();
            if (shape.isRanked()) return restore(fixed(kind, data, selectedAxes(shape.rank()), keep));
            return restore(fixedAxes.length != 0 || noop ? nativeReduction(kind, data, fixedAxes, keep)
                    : runtime(data, OnnxImport.integerVector(new long[0]), annotatedRank, outputShape));
        }

        private int[] selectedAxes(int rank) {
            return fixedAxes.length == 0 && !noop ? IntStream.range(0, rank).toArray() : fixedAxes;
        }

        private Tensor prepare(Tensor input) {
            if (encoded == null) return narrow == null ? input : input.cast(DataType.INT32);
            return switch (kind) {
                case MEAN -> input;
                case MIN, MAX -> OnnxNumericFormats.orderedKey(input);
                case LOG_SUM, LOG_SUM_EXP, L2 -> OnnxNumericFormats.decode(input, DataType.FLOAT64);
                default -> OnnxNumericFormats.decode(input, DataType.INT64);
            };
        }

        private Tensor restore(Tensor reduced) {
            if (encoded == null && narrow == null) return reduced;
            boolean minimum = kind == Operation.ReduceKind.MIN;
            if (encoded != null) {
                if (kind == Operation.ReduceKind.MEAN) return reduced;
                if (!extrema(kind)) return OnnxNumericFormats.encode(reduced, encoded);
                if (encoded == EncodedDataType.UINT32)
                    reduced = minimum ? reduced.minimum(ScalarValue.int64(0xffff_ffffL))
                            : reduced.maximum(ScalarValue.int64(0));
                return OnnxNumericFormats.orderedValue(reduced, encoded);
            }
            // Preserve the extrema identity for empty reductions in the logical dtype.
            var bounded = minimum ? reduced.minimum(ScalarValue.int32(narrow.maxValue()))
                    : reduced.maximum(ScalarValue.int32(narrow.minValue()));
            return OnnxImport.narrow(bounded, narrow);
        }

        private Tensor runtime(Tensor input, Tensor axes, int annotatedRank, IntFunction<Shape> outputShape) {
            var descriptor = axes.descriptor();
            require(descriptor.dataType() == DataType.INT64 && !descriptor.hasLogicalFormat()
                            && (!descriptor.shape().isRanked() || descriptor.shape().rank() == 1),
                    "Reduction axes must be an INT64 vector");
            var inputShape = input.descriptor().shape();
            int rank = inputShape.isRanked() ? inputShape.rank() : -1;
            var count = descriptor.shape().knownElementCount();
            require(rank < 0 || count.orElse(0) <= rank, "Reduction axis count exceeds input rank");
            if (rank >= 0 && count.orElse(-1) == 0)
                return fixed(kind, input, noop ? new int[0] : IntStream.range(0, rank).toArray(), keep);
            int outputRank = !keep && !noop && count.orElse(-1) == 0 ? 0
                    : rank < 0 ? annotatedRank : keep ? rank
                    : count.isPresent() ? rank - Math.toIntExact(count.getAsLong()) : annotatedRank;
            return RuntimeShapeOps.reduce(input, axes, kind, keep, noop, outputShape.apply(outputRank));
        }
    }

    static Plan plan(NodeProto node, TensorDescriptor input, Map<String, AttributeProto> attributes,
                     Map<String, OnnxTensor.Literal> literals, long opset, boolean runtimeAxes) {
        String operator = node.getOpType();
        var kind = kind(operator);
        var narrow = input.narrowInteger().orElse(null);
        require(narrow == null || narrow.bitWidth() == 8 && opset >= 12 && extrema(kind),
                operator + " does not admit this dtype in opset " + opset);
        var encoded = input.encodedDataType().orElse(null);
        if (encoded != null) {
            require(encoded.unsigned(), operator + " does not admit low floating formats");
            require(opset < 28 || kind != Operation.ReduceKind.LOG_SUM && kind != Operation.ReduceKind.LOG_SUM_EXP,
                    operator + " requires floating-point inputs from opset 28");
            if (kind == Operation.ReduceKind.L1) kind = Operation.ReduceKind.SUM;
        }
        checkType(kind, input.dataType(), opset);
        var selected = runtimeAxes ? null : Arrays.stream(requestedAxes(node, attributes, literals, opset))
                .mapToInt(Math::toIntExact).toArray();
        return new Plan(kind, selected, flag(attributes, "keepdims", 1), flag(attributes, "noop_with_empty_axes", 0), false,
                encoded, narrow);
    }

    private static boolean extrema(Operation.ReduceKind kind) {
        return kind == Operation.ReduceKind.MIN || kind == Operation.ReduceKind.MAX;
    }

    private static long[] requestedAxes(NodeProto node, Map<String, AttributeProto> attributes,
                                       Map<String, OnnxTensor.Literal> literals, long opset) {
        long[] selected = new long[0];
        if (axesInput(node.getOpType(), opset)) {
            if (node.getInputCount() == 2 && !node.getInput(1).isEmpty()) selected = OnnxShapeOps.vector(node, literals, 32);
        } else if (attributes.containsKey("axes")) {
            selected = OnnxShapeOps.integers(attributes.get("axes"), "axes");
        }
        require(opset >= 11 || Arrays.stream(selected).allMatch(axis -> axis >= 0),
                "Negative reduction axes require opset 11");
        return selected;
    }

    private static void checkType(Operation.ReduceKind kind, DataType type, long opset) {
        String name = name(kind);
        require(type != DataType.BFLOAT16 || opset >= 13, name + " with BFLOAT16 requires opset 13");
        require(type != DataType.BOOL || (kind == Operation.ReduceKind.MIN || kind == Operation.ReduceKind.MAX) && opset >= 20,
                name + " with BOOL requires opset 20 and Min or Max");
        require(opset < 28 || !type.isIntegral() || kind != Operation.ReduceKind.LOG_SUM && kind != Operation.ReduceKind.LOG_SUM_EXP,
                name + " requires floating-point data from opset 28");
    }

    private static Tensor fixed(Operation.ReduceKind kind, Tensor input, int[] axes, boolean keep) {
        var type = input.descriptor().dataType();
        return switch (kind) {
            case SUM -> input.sum(axes, keep);
            case MEAN -> type.isIntegral() ? nativeReduction(kind, input, axes, keep) : input.mean(axes, keep);
            case MAX -> type == DataType.BOOL ? input.any(axes, keep) : input.max(axes, keep);
            case MIN -> type == DataType.BOOL ? input.all(axes, keep) : input.min(axes, keep);
            case PROD -> input.prod(axes, keep);
            case L1 -> type.isIntegral() ? input.abs().sum(axes, keep) : input.l1Norm(axes, keep);
            case L2 -> type.isIntegral() ? nativeReduction(kind, input, axes, keep) : input.l2Norm(axes, keep);
            case SUM_SQUARE -> input.mul(input).sum(axes, keep);
            case LOG_SUM -> type.isIntegral() ? nativeReduction(kind, input, axes, keep) : input.sum(axes, keep).log();
            case LOG_SUM_EXP -> type.isIntegral() ? nativeReduction(kind, input, axes, keep) : input.logSumExp(axes, keep);
        };
    }

    private static Tensor nativeReduction(Operation.ReduceKind kind, Tensor input, int[] axes, boolean keep) {
        var shape = input.descriptor().shape();
        if (kind == Operation.ReduceKind.MEAN && input.descriptor().encodedDataType().filter(EncodedDataType::unsigned).isPresent())
            return input.mean(axes, keep);
        var normalized = Arrays.stream(axes).map(axis -> shape.isRanked() ? shape.normalizeAxis(axis) : axis).sorted().boxed().toList();
        return new TensorProducer(new ReductionOperation.Reduce(normalized, kind, keep), List.of(input)).output(0);
    }

    static boolean flag(Map<String, AttributeProto> attributes, String name, long fallback) {
        long value = integerAttribute(attributes.get(name), fallback);
        require(value == 0 || value == 1, name + " must be 0 or 1");
        return value == 1;
    }
}
