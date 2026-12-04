package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.ops.WindowOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.List;
import java.util.Set;
import java.util.function.Function;

/** Standard ONNX encodings for native channels-first patch extraction and ordered overlap addition. */
final class OnnxNativeWindowExport {
    private OnnxNativeWindowExport() {}

    static int minimumOpset(Operation operation, GraphNode node, Graph graph) {
        if (oneAxis(operation)) {
            var descriptor = graph.value(node.inputs().getFirst()).descriptor();
            return descriptor.hasLogicalFormat() || OnnxTensor.nativeFloat8(descriptor.dataType()) ? 28 : 15;
        }
        if (!folds(operation) && !unfolds(operation) && !sums(operation) && !poolAdjoints(operation)) return 0;
        var input = graph.value(node.inputs().getFirst()).descriptor();
        switch (input.dataType()) {
            case FLOAT16, BFLOAT16, FLOAT32, FLOAT64 -> { }
            default -> throw unsupported(operation, node, "input dtype " + input.dataType()
                    + " has no exact standard window encoding supported by this writer");
        }
        // Reshape with allowzero and Shape with start/end first appear in opset 14 and 15.
        return poolAdjoints(operation) ? 18 : 15;
    }

    static NodeProto.Builder convert(Operation operation, GraphNode node, Graph graph, Set<String> taken,
                                     GraphProto.Builder out, NodeProto.Builder proto, int opset,
                                     Function<Shape, String> shapeInput) {
        if (oneAxis(operation)) {
            var descriptor = graph.value(node.inputs().getFirst()).descriptor();
            if (operation instanceof SpatialOperation.FoldAxis && descriptor.shape().dimension(-1).staticSize().orElseThrow()
                    > Onnx.MAX_BYTES / 256)
                throw unsupported(operation, node, "kernel has too many offsets for the ordered overlap graph");
            var input = Tensor.input(descriptor);
            var result = OnnxExport.compositionValue(WindowOps.axisComposition(input, (SpatialOperation) operation),
                    List.of(input), proto.getInputList(), taken, out, opset);
            return OnnxExport.alias(result, proto.getOutput(0), graph.value(node.outputs().getFirst()).descriptor());
        }
        if (poolAdjoints(operation)) {
            var primal = Tensor.input(graph.value(node.inputs().getFirst()).descriptor());
            var source = Tensor.input(graph.value(node.inputs().get(1)).descriptor());
            var value = WindowOps.maxPoolAdjointComposition(primal, source, (SpatialOperation) operation);
            var result = OnnxExport.compositionValue(value, List.of(primal, source), proto.getInputList(), taken, out, opset);
            return OnnxExport.alias(result, proto.getOutput(0), graph.value(node.outputs().getFirst()).descriptor());
        }
        if (!folds(operation) && !unfolds(operation) && !sums(operation)) return null;
        var input = graph.value(node.inputs().getFirst()).descriptor();
        var output = graph.value(node.outputs().getFirst()).descriptor().shape();
        try {
            var formal = Tensor.input(input);
            var formals = List.of(formal);
            List<String> names = proto.getInputList();
            Tensor sizes = null;
            if (folds(operation) || transposes(operation)) {
                var dimensions = folds(operation)
                        ? Shape.ofDimensions(output.dimensions().subList(2, output.rank()).toArray(Dimension[]::new)) : output;
                long kernel = switch (operation) {
                    case SpatialOperation.Fold2d f -> Math.multiplyExact(f.window().kernelHeight(), f.window().kernelWidth());
                    case SpatialOperation.Fold3d f -> Math.multiplyExact(f.window().kernelDepth(),
                            Math.multiplyExact(f.window().kernelHeight(), f.window().kernelWidth()));
                    case SpatialOperation.WindowSum2dTranspose s -> Math.multiplyExact(s.window().kernelHeight(), s.window().kernelWidth());
                    case SpatialOperation.WindowSum3dTranspose s -> Math.multiplyExact(s.window().kernelDepth(),
                            Math.multiplyExact(s.window().kernelHeight(), s.window().kernelWidth()));
                    default -> throw new AssertionError(operation);
                };
                if (kernel > Onnx.MAX_BYTES / 256)
                    throw unsupported(operation, node, "kernel has too many offsets for the ordered overlap graph");
                sizes = Tensor.input(DataType.INT64, Shape.of(dimensions.rank()));
                formals = List.of(formal, sizes);
                names = List.of(proto.getInput(0), shapeInput.apply(dimensions));
            }
            var value = switch (operation) {
                case SpatialOperation.Fold2d f -> WindowOps.foldByGather(formal, output, sizes, f.window());
                case SpatialOperation.Fold3d f -> WindowOps.foldByGather(formal, output, sizes, f.window());
                case SpatialOperation.Unfold2d p -> WindowOps.unfoldByGather(formal, p.window(), null);
                case SpatialOperation.Unfold3d p -> WindowOps.unfoldByGather(formal, p.window(), null);
                case SpatialOperation.PaddedUnfold2d p -> WindowOps.unfoldByGather(formal, p.window(), p.paddingValue());
                case SpatialOperation.PaddedUnfold3d p -> WindowOps.unfoldByGather(formal, p.window(), p.paddingValue());
                case SpatialOperation.WindowSum2d _, SpatialOperation.WindowSum3d _ ->
                        WindowOps.windowSumComposition(formal, (SpatialOperation) operation);
                case SpatialOperation.WindowSum2dTranspose _, SpatialOperation.WindowSum3dTranspose _ ->
                        WindowOps.windowSumTransposeComposition(formal, sizes, (SpatialOperation) operation);
                default -> throw new AssertionError(operation);
            };
            var result = OnnxExport.compositionValue(value, formals, names, taken, out, opset);
            return proto.clearInput().setOpType("Identity").addInput(result);
        } catch (ArithmeticException overflow) {
            throw unsupported(operation, node, "window geometry exceeds INT64: " + overflow.getMessage());
        }
    }

    private static IllegalArgumentException unsupported(Operation operation, GraphNode node, String reason) {
        return new IllegalArgumentException("ONNX window export at node #" + node.id().value() + " "
                + operation.getClass().getSimpleName() + ": " + reason);
    }

    private static boolean oneAxis(Operation operation) {
        return operation instanceof SpatialOperation.UnfoldAxis || operation instanceof SpatialOperation.FoldAxis;
    }

    private static boolean folds(Operation operation) {
        return operation instanceof SpatialOperation.Fold2d || operation instanceof SpatialOperation.Fold3d;
    }

    private static boolean sums(Operation operation) {
        return operation instanceof SpatialOperation.WindowSum2d || operation instanceof SpatialOperation.WindowSum3d
                || transposes(operation);
    }

    private static boolean transposes(Operation operation) {
        return operation instanceof SpatialOperation.WindowSum2dTranspose || operation instanceof SpatialOperation.WindowSum3dTranspose;
    }

    private static boolean poolAdjoints(Operation operation) {
        return switch (operation) {
            case SpatialOperation.MaxPool2dGather _, SpatialOperation.MaxPool2dGrad _,
                 SpatialOperation.MaxPool3dGather _, SpatialOperation.MaxPool3dGrad _ -> true;
            default -> false;
        };
    }

    private static boolean unfolds(Operation operation) {
        return switch (operation) {
            case SpatialOperation.Unfold2d _, SpatialOperation.Unfold3d _,
                 SpatialOperation.PaddedUnfold2d _, SpatialOperation.PaddedUnfold3d _ -> true;
            default -> false;
        };
    }
}
