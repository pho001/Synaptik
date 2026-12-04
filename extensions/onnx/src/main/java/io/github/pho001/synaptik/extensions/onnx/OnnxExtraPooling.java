package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.DescriptorPool;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.MaxUnpool;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolAxis;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolPadding;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolReduction;
import io.github.pho001.synaptik.tensor.ops.ExtraPoolingOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxExtraPooling {
    private OnnxExtraPooling() {}

    static LpPlan lpPool(Map<String, AttributeProto> attributes, long opset) {
        var kernel = window(attributes, "LpPool");
        int rank = kernel.length;
        require(opset >= 18 || !(attributes.containsKey("ceil_mode") || attributes.containsKey("dilations")),
                "LpPool ceil_mode and dilations require opset 18 or later");
        var mode = OnnxSpatial.paddingMode(attributes);
        var padding = mode.equals("NOTSET") ? PoolPadding.EXPLICIT : PoolPadding.valueOf(mode);
        boolean ceil = OnnxReduction.flag(attributes, "ceil_mode", 0);
        var axes = windowAxes(attributes, kernel, rank, OnnxSpatial.vector(attributes, "dilations", rank, 1));
        var geometry = new DescriptorPool(axes, padding, ceil && padding == PoolPadding.EXPLICIT, PoolReduction.L1);
        return new LpPlan(geometry, exponent(attributes, opset), opset);
    }

    static LpPlan globalLpPool(Map<String, AttributeProto> attributes, long opset) {
        return new LpPlan(null, exponent(attributes, opset), opset);
    }

    record LpPlan(DescriptorPool geometry, double exponent, long opset) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var input = operands.getFirst();
            if (geometry == null) {
                checkType(input, "GlobalLpPool", opset);
                return List.of(ExtraPoolingOps.globalLpPool(input, exponent));
            }
            checkType(input, "LpPool", opset);
            require(input.descriptor().shape().rank() == geometry.axes().size() + 2, "Invalid LpPool kernel_shape");
            return List.of(ExtraPoolingOps.lpPool(input, geometry, exponent));
        }
    }

    static UnpoolPlan maxUnpool(Map<String, AttributeProto> attributes, boolean explicitShape, long opset) {
        var kernel = window(attributes, "MaxUnpool");
        return new UnpoolPlan(new MaxUnpool(windowAxes(attributes, kernel, kernel.length, null), explicitShape), opset);
    }

    record UnpoolPlan(MaxUnpool geometry, long opset) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var input = operands.getFirst();
            checkType(input, "MaxUnpool", opset);
            int rank = input.descriptor().shape().rank();
            require(rank == geometry.axes().size() + 2, "Invalid MaxUnpool kernel_shape");
            Tensor target = null;
            if (geometry.explicitShape()) {
                var requested = operands.get(2);
                var descriptor = requested.descriptor();
                require(descriptor.dataType() == DataType.INT64 && descriptor.shape().rank() == 1
                                && descriptor.shape().dimension(0).staticSize().orElse(-1) == rank,
                        "MaxUnpool output_shape must be an INT64 vector of length " + rank);
                var zero = ScalarValue.zero(input.descriptor().dataType());
                var extents = regions.shapeValues().dimensions(requested);
                target = extents == null ? new TensorProducer(new Operation.FullFromShape(regions.runtimeShape(rank), zero),
                        List.of(requested)).output(0) : Tensor.full(Shape.ofDimensions(extents.toArray(Dimension[]::new)), zero);
            }
            return List.of(ExtraPoolingOps.maxUnpool(input, operands.get(1), target, geometry));
        }
    }

    private static long[] window(Map<String, AttributeProto> attributes, String kind) {
        var kernel = OnnxSpatial.decodedVector(attributes, "kernel_shape");
        require(kernel != null && kernel.length != 0, kind + " requires spatial axes and kernel_shape");
        return kernel;
    }

    private static List<PoolAxis> windowAxes(Map<String, AttributeProto> attributes, long[] kernel, int n, long[] dilations) {
        var stride = OnnxSpatial.vector(attributes, "strides", n, 1);
        var pads = OnnxSpatial.vector(attributes, "pads", n * 2, 0);
        var axes = new ArrayList<PoolAxis>(n);
        for (int i = 0; i < n; i++) axes.add(new PoolAxis(kernel[i], stride[i], dilations == null ? 1 : dilations[i], pads[i], pads[i + n]));
        return axes;
    }

    static void write(NodeProto.Builder proto, MaxUnpool operation) {
        var axes = operation.axes();
        proto.addAttribute(OnnxSpatial.integers("kernel_shape", axes.stream().mapToLong(PoolAxis::kernel).toArray()));
        proto.addAttribute(OnnxSpatial.integers("strides", axes.stream().mapToLong(PoolAxis::stride).toArray()));
        if (!operation.explicitShape() && axes.stream().anyMatch(axis -> axis.before() != 0 || axis.after() != 0)) {
            var pads = new long[axes.size() * 2];
            for (int i = 0; i < axes.size(); i++) {
                pads[i] = axes.get(i).before();
                pads[i + axes.size()] = axes.get(i).after();
            }
            proto.addAttribute(OnnxSpatial.integers("pads", pads));
        }
    }

    private static double exponent(Map<String, AttributeProto> attributes, long opset) {
        var attribute = attributes.get("p");
        if (attribute == null) return 2;
        if (opset == 1) {
            require(attribute.getType() == AttributeType.FLOAT, "Lp pooling p must be FLOAT in opset 1");
            return attribute.getF();
        }
        require(attribute.getType() == AttributeType.INT, "Lp pooling p must be INT from opset 2");
        return attribute.getI();
    }

    private static void checkType(Tensor input, String kind, long opset) {
        var type = input.descriptor().dataType();
        require(type == DataType.FLOAT16 || type == DataType.FLOAT32 || type == DataType.FLOAT64
                        || type == DataType.BFLOAT16 && opset >= 22,
                kind + " with " + type + " is unsupported in opset " + opset);
    }
}
