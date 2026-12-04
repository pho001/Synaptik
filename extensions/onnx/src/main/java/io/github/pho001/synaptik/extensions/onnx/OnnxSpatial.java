package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.AveragePool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv3dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.ops.ConvolutionOps;
import io.github.pho001.synaptik.tensor.ops.PoolingOps;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxSpatial {
    private OnnxSpatial() {}

    static ConvPlan decodeConv(Map<String, AttributeProto> attributes, long opset) {
        return new ConvPlan(decodeConvolutionGeometry(attributes), opset);
    }

    record ConvPlan(ConvGeometry geometry, long opset) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            return List.of(apply(operands.getFirst(), operands.get(1), operands.size() == 3 ? operands.getLast() : null));
        }

        Tensor apply(Tensor input, Tensor weight, Tensor bias) {
            var type = input.descriptor().dataType();
            require(type.isFloating() && (type != DataType.BFLOAT16 || opset >= 22),
                    "Conv with " + type + " is unsupported in opset " + opset);
            require(weight.descriptor().dataType() == type && (bias == null || bias.descriptor().dataType() == type),
                    "Conv operands must have the same dtype");
            return ConvolutionOps.convolve(input, weight, bias, geometry.apply(input, weight, bias != null));
        }
    }

    static ConvGeometry decodeConvolutionGeometry(Map<String, AttributeProto> attributes) {
        var mode = paddingMode(attributes);
        var padding = mode.equals("NOTSET") ? SpatialOperation.PoolPadding.EXPLICIT : SpatialOperation.PoolPadding.valueOf(mode);
        return new ConvGeometry(decodedVector(attributes, "kernel_shape"), decodedVector(attributes, "strides"),
                decodedVector(attributes, "dilations"), decodedVector(attributes, "pads"),
                padding, OnnxImport.integerAttribute(attributes.get("group"), 1));
    }

    record ConvGeometry(long[] kernel, long[] strides, long[] dilations, long[] pads,
                        SpatialOperation.PoolPadding padding, long groups) {
        SpatialOperation.Convolution apply(Tensor input, Tensor weight, boolean bias) {
            int n = input.descriptor().shape().rank() - 2;
            require(n >= 1 && weight.descriptor().shape().rank() == n + 2, "Conv requires matching channel-first ranks");
            requireLength(kernel, n, "kernel_shape");
            requireLength(strides, n, "strides");
            requireLength(dilations, n, "dilations");
            requireLength(pads, n * 2, "pads");
            var axes = new ArrayList<SpatialOperation.ConvolutionAxis>(n);
            for (int i = 0; i < n; i++) {
                require(kernel == null || kernel[i] > 0, "Conv kernel extents must be positive");
                axes.add(new SpatialOperation.ConvolutionAxis(at(strides, i, 1), at(dilations, i, 1),
                        at(pads, i, 0), at(pads, i + n, 0), at(kernel, i, 0)));
            }
            return new SpatialOperation.Convolution(axes, padding, groups, bias);
        }
    }

    static long[] decodedVector(Map<String, AttributeProto> attributes, String name) {
        var field = attributes.get(name);
        if (field == null) return null;
        require(field.getType() == AttributeType.INTS, "Invalid " + name);
        return field.getIntsList().stream().mapToLong(Long::longValue).toArray();
    }

    private static void requireLength(long[] values, int size, String name) {
        require(values == null || values.length == size, "Invalid " + name);
    }

    private static long at(long[] values, int index, long fallback) {
        return values == null ? fallback : values[index];
    }

    record PoolPlan(SpatialOperation.DescriptorPool operation, boolean columnMajor, boolean maximum, boolean indexed,
                    int publications, long opset) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            return apply(operands.getFirst());
        }

        List<Tensor> apply(Tensor input) {
            checkPoolType(input, opset, maximum);
            require(input.descriptor().shape().rank() == operation.axes().size() + 2, "Invalid kernel_shape");
            if (indexed) {
                var result = PoolingOps.maxPoolWithIndices(input, operation, columnMajor);
                return List.of(result.values(), result.indices());
            }
            var value = PoolingOps.pool(input, operation);
            return publications == 1 ? List.of(value) : Arrays.asList(value, null);
        }
    }

    private static void checkPoolType(Tensor input, long opset, boolean maximum) {
        String kind = maximum ? "MaxPool" : "AveragePool";
        var type = input.descriptor().dataType();
        boolean byteMaximum = maximum && opset >= 12
                && input.descriptor().narrowInteger().filter(format -> format.bitWidth() == 8).isPresent();
        require(byteMaximum || type.isFloating() && (type != DataType.BFLOAT16 || opset >= 22),
                kind + " with " + type + " is unsupported in opset " + opset);
    }

    static PoolPlan decodePool(Tensor input, Map<String, AttributeProto> attributes, long opset, boolean maximum,
                               boolean indexed, int publications) {
        require(!indexed || opset >= 8, "MaxPool indices require opset 8 or later");
        String kind = maximum ? "MaxPool" : "AveragePool";
        int rank = input.descriptor().shape().rank() - 2;
        require(rank >= 1 && attributes.containsKey("kernel_shape"),
                kind + " requires at least one spatial axis and kernel_shape");
        String mode = paddingMode(attributes);
        var padding = mode.equals("NOTSET") ? SpatialOperation.PoolPadding.EXPLICIT
                : SpatialOperation.PoolPadding.valueOf(mode);
        boolean ceil = OnnxReduction.flag(attributes, "ceil_mode", 0);
        boolean columnMajor = maximum && OnnxReduction.flag(attributes, "storage_order", 0);
        var reduction = maximum ? SpatialOperation.PoolReduction.MAX
                : OnnxReduction.flag(attributes, "count_include_pad", 0)
                        ? SpatialOperation.PoolReduction.AVERAGE_INCLUDE_PADDING
                        : SpatialOperation.PoolReduction.AVERAGE_EXCLUDE_PADDING;
        var kernel = vector(attributes, "kernel_shape", rank, 0);
        var strides = vector(attributes, "strides", rank, 1);
        var dilations = vector(attributes, "dilations", rank, 1);
        var pads = vector(attributes, "pads", rank * 2, 0);
        var axes = new ArrayList<SpatialOperation.PoolAxis>(rank);
        for (int i = 0; i < rank; i++)
            axes.add(new SpatialOperation.PoolAxis(kernel[i], strides[i], dilations[i], pads[i], pads[i + rank]));
        // Both SAME modes and VALID use their auto_pad rounding rule, independent of ceil_mode.
        var op = new SpatialOperation.DescriptorPool(axes, padding, ceil && padding == SpatialOperation.PoolPadding.EXPLICIT,
                reduction);
        return new PoolPlan(op, columnMajor, maximum, indexed, publications, opset);
    }

    static String paddingMode(Map<String, AttributeProto> attributes) {
        String mode = OnnxImport.stringAttribute(attributes.get("auto_pad"), "NOTSET");
        require(mode.matches("NOTSET|VALID|SAME_UPPER|SAME_LOWER"), "Invalid auto_pad: " + mode);
        require(mode.equals("NOTSET") || !attributes.containsKey("pads"), "pads and auto_pad are mutually exclusive");
        return mode;
    }

    static ScalarValue floatingScalar(DataType type, float value) {
        return switch (type) {
            case FLOAT64 -> ScalarValue.float64(value);
            case FLOAT32 -> ScalarValue.float32(value);
            case FLOAT16 -> ScalarValue.float16(value);
            case BFLOAT16 -> ScalarValue.bfloat16(value);
            default -> throw new IllegalArgumentException("Expected a floating-point tensor, got " + type);
        };
    }

    static long[] vector(Map<String, AttributeProto> attributes, String name, int size, long defaultValue) {
        var field = attributes.get(name);
        if (field != null) {
            require(field.getType() == AttributeType.INTS && field.getIntsCount() == size, "Invalid " + name);
            return field.getIntsList().stream().mapToLong(Long::longValue).toArray();
        }
        var result = new long[size];
        Arrays.fill(result, defaultValue);
        return result;
    }

    static void write(NodeProto.Builder node, SpatialOperation.SameConvolution geometry) {
        node.addAttribute(AttributeProto.newBuilder().setName("auto_pad").setType(AttributeType.STRING)
                .setS(ByteString.copyFromUtf8(geometry.lower() ? "SAME_LOWER" : "SAME_UPPER")));
        node.addAttribute(integers("strides", geometry.strides().stream().mapToLong(Long::longValue).toArray()));
        node.addAttribute(integers("dilations", geometry.dilations().stream().mapToLong(Long::longValue).toArray()));
        node.addAttribute(AttributeProto.newBuilder().setName("group").setType(AttributeType.INT).setI(geometry.groups()));
    }

    static void write(NodeProto.Builder node, SpatialOperation.Convolution geometry) {
        var axes = geometry.axes();
        node.addAttribute(integers("strides", axes.stream().mapToLong(SpatialOperation.ConvolutionAxis::stride).toArray()));
        node.addAttribute(integers("dilations", axes.stream().mapToLong(SpatialOperation.ConvolutionAxis::dilation).toArray()));
        node.addAttribute(AttributeProto.newBuilder().setName("group").setType(AttributeType.INT).setI(geometry.groups()));
        if (axes.stream().allMatch(axis -> axis.kernel() != 0))
            node.addAttribute(integers("kernel_shape", axes.stream().mapToLong(SpatialOperation.ConvolutionAxis::kernel).toArray()));
        if (geometry.padding() != SpatialOperation.PoolPadding.EXPLICIT) {
            node.addAttribute(AttributeProto.newBuilder().setName("auto_pad").setType(AttributeType.STRING)
                    .setS(ByteString.copyFromUtf8(geometry.padding().name())));
        } else if (axes.stream().anyMatch(axis -> axis.before() != 0 || axis.after() != 0)) {
            long[] pad = new long[axes.size() * 2];
            for (int i = 0; i < axes.size(); i++) {
                pad[i] = axes.get(i).before();
                pad[i + axes.size()] = axes.get(i).after();
            }
            node.addAttribute(integers("pads", pad));
        }
    }

    static void write(NodeProto.Builder node, Conv2dAttrs g) {
        write(node, g.groups(), new long[] {g.strideHeight(), g.strideWidth()},
                new long[] {g.paddingHeight(), g.paddingWidth()}, new long[] {g.dilationHeight(), g.dilationWidth()});
    }

    static void write(NodeProto.Builder node, Conv3dAttrs g) {
        write(node, g.groups(), new long[] {g.strideDepth(), g.strideHeight(), g.strideWidth()},
                new long[] {g.paddingDepth(), g.paddingHeight(), g.paddingWidth()},
                new long[] {g.dilationDepth(), g.dilationHeight(), g.dilationWidth()});
    }

    private static void write(NodeProto.Builder node, long groups, long[] strides, long[] padding, long[] dilation) {
        writeGeometry(node, strides, padding, dilation);
        node.addAttribute(AttributeProto.newBuilder().setName("group").setType(AttributeType.INT).setI(groups));
    }

    static void write(NodeProto.Builder node, SpatialOperation.DescriptorPool pool) {
        var axes = pool.axes();
        node.addAttribute(integers("kernel_shape", axes.stream().mapToLong(SpatialOperation.PoolAxis::kernel).toArray()));
        node.addAttribute(integers("strides", axes.stream().mapToLong(SpatialOperation.PoolAxis::stride).toArray()));
        if (axes.stream().anyMatch(axis -> axis.dilation() != 1))
            node.addAttribute(integers("dilations", axes.stream().mapToLong(SpatialOperation.PoolAxis::dilation).toArray()));
        if (pool.padding() != SpatialOperation.PoolPadding.EXPLICIT) {
            node.addAttribute(AttributeProto.newBuilder().setName("auto_pad").setType(AttributeType.STRING)
                    .setS(ByteString.copyFromUtf8(pool.padding().name())));
        } else if (axes.stream().anyMatch(axis -> axis.before() != 0 || axis.after() != 0)) {
            var pads = new long[2 * axes.size()];
            for (int i = 0; i < axes.size(); i++) {
                pads[i] = axes.get(i).before();
                pads[i + axes.size()] = axes.get(i).after();
            }
            node.addAttribute(integers("pads", pads));
        }
        if (pool.ceilMode())
            node.addAttribute(AttributeProto.newBuilder().setName("ceil_mode").setType(AttributeType.INT).setI(1));
        if (pool.reduction() == SpatialOperation.PoolReduction.AVERAGE_INCLUDE_PADDING)
            node.addAttribute(AttributeProto.newBuilder().setName("count_include_pad").setType(AttributeType.INT).setI(1));
        if (pool.reduction() == SpatialOperation.PoolReduction.L1)
            node.addAttribute(AttributeProto.newBuilder().setName("p").setType(AttributeType.INT).setI(1));
    }

    static SpatialOperation.DescriptorPool geometry(MaxPool2dAttrs g) {
        return nativePool(true, g.ceilMode(), new long[]{g.kernelHeight(), g.kernelWidth()},
                new long[]{g.strideHeight(), g.strideWidth()}, new long[]{g.paddingHeight(), g.paddingWidth()},
                new long[]{g.dilationHeight(), g.dilationWidth()});
    }

    static SpatialOperation.DescriptorPool geometry(MaxPool3dAttrs g) {
        return nativePool(true, g.ceilMode(), new long[]{g.kernelDepth(), g.kernelHeight(), g.kernelWidth()},
                new long[]{g.strideDepth(), g.strideHeight(), g.strideWidth()},
                new long[]{g.paddingDepth(), g.paddingHeight(), g.paddingWidth()},
                new long[]{g.dilationDepth(), g.dilationHeight(), g.dilationWidth()});
    }

    static SpatialOperation.DescriptorPool geometry(AveragePool2dAttrs g) {
        return nativePool(false, g.ceilMode(), new long[]{g.kernelHeight(), g.kernelWidth()},
                new long[]{g.strideHeight(), g.strideWidth()}, new long[]{g.paddingHeight(), g.paddingWidth()},
                new long[]{g.dilationHeight(), g.dilationWidth()});
    }

    static SpatialOperation.DescriptorPool geometry(AveragePool3dAttrs g) {
        return nativePool(false, g.ceilMode(), new long[]{g.kernelDepth(), g.kernelHeight(), g.kernelWidth()},
                new long[]{g.strideDepth(), g.strideHeight(), g.strideWidth()},
                new long[]{g.paddingDepth(), g.paddingHeight(), g.paddingWidth()},
                new long[]{g.dilationDepth(), g.dilationHeight(), g.dilationWidth()});
    }

    private static SpatialOperation.DescriptorPool nativePool(boolean maximum, boolean ceil, long[] kernel,
                                                              long[] stride, long[] pad, long[] dilation) {
        var axes = new ArrayList<SpatialOperation.PoolAxis>(kernel.length);
        for (int i = 0; i < kernel.length; i++)
            axes.add(new SpatialOperation.PoolAxis(kernel[i], stride[i], dilation[i], pad[i], pad[i]));
        return new SpatialOperation.DescriptorPool(axes, SpatialOperation.PoolPadding.EXPLICIT, ceil,
                maximum ? SpatialOperation.PoolReduction.MAX : SpatialOperation.PoolReduction.AVERAGE_INCLUDE_PADDING);
    }

    private static void writeGeometry(NodeProto.Builder node, long[] strides, long[] padding, long[] dilation) {
        var pads = Arrays.copyOf(padding, padding.length * 2);
        System.arraycopy(padding, 0, pads, padding.length, padding.length);
        node.addAttribute(integers("strides", strides)).addAttribute(integers("pads", pads));
        if (dilation != null) node.addAttribute(integers("dilations", dilation));
    }

    static AttributeProto.Builder integers(String name, long[] values) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INTS).addAllInts(Arrays.stream(values).boxed().toList());
    }
}
