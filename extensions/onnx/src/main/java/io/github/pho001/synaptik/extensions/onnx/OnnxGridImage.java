package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.image.Image;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.stringAttribute;

final class OnnxGridImage {
    private OnnxGridImage() {}

    static OnnxGradientRouting.NativePlan decode(String kind, Map<String, AttributeProto> attrs, long opset) {
        boolean align = OnnxReduction.flag(attrs, "align_corners", 0);
        if (kind.equals("GridSample")) {
            require(opset >= 16, "GridSample requires opset 16 or later");
            return new GridSamplePlan(sampleMode(attrs, opset), samplePadding(attrs), align, opset);
        }
        require(opset >= 20, "AffineGrid requires opset 20 or later");
        return new AffineGridPlan(align);
    }

    record AffineGridPlan(boolean align) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            return List.of(affineGrid(operands.getFirst(), operands.get(1), regions));
        }

        private Tensor affineGrid(Tensor theta, Tensor size, OnnxImport.Regions regions) {
            require(gridType(theta.descriptor().dataType(), true), "Unsupported AffineGrid theta dtype");
            var affineSizeLiteral = regions.inputLiteral(1);
            if (affineSizeLiteral != null) {
                var tensor = affineSizeLiteral.metadata();
                require(tensor.getDataType() == OnnxTensor.INT64.number && tensor.getDimsCount() == 1
                                && (tensor.getDims(0) == 4 || tensor.getDims(0) == 5),
                        "AffineGrid size must be INT64[4] or INT64[5]");
                int count = (int) tensor.getDims(0);
                var values = ByteBuffer.wrap(affineSizeLiteral.data(count * Long.BYTES))
                        .order(ByteOrder.nativeOrder()).asLongBuffer();
                long batch = values.get(0);
                require(batch >= 0, "AffineGrid size N must be nonnegative");
                var spatial = new ArrayList<Dimension>(count - 2);
                for (int i = 2; i < count; i++) {
                    long extent = values.get(i);
                    require(extent >= 0, "AffineGrid spatial sizes must be nonnegative");
                    spatial.add(new StaticDimension(extent));
                }
                return Image.affineGrid(theta, new StaticDimension(batch), spatial, align);
            }
            var sizeShape = size.descriptor().shape();
            var thetaShape = theta.descriptor().shape();
            require(size.descriptor().dataType() == DataType.INT64 && sizeShape.rank() == 1 && thetaShape.rank() == 3,
                    "AffineGrid requires rank-three theta and rank-one INT64 size");
            var derived = regions.shapeValues().dimensions(size);
            if (derived != null) {
                require(derived.size() == 4 || derived.size() == 5, "AffineGrid size must have four or five elements");
                return Image.affineGrid(theta, derived.getFirst(), derived.subList(2, derived.size()), align);
            }
            long rank = sizeShape.dimension(0).staticSize().orElseGet(() -> thetaShape.dimension(1).staticSize()
                    .orElseGet(() -> thetaShape.dimension(2).staticSize().orElse(0) - 1) + 2) - 2;
            require(rank == 2 || rank == 3, "AffineGrid requires a known spatial rank of two or three");
            return Image.affineGrid(theta, size, (int) rank, align);
        }
    }

    record GridSamplePlan(GridSampleOps.Mode mode, GridSampleOps.Padding padding, boolean align, long opset)
            implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var data = operands.getFirst();
            var grid = operands.get(1);
            require(opset >= 20 || data.descriptor().shape().rank() == 4, "GridSample before opset 20 requires rank-four inputs");
            var type = data.descriptor().dataType();
            require(gridType(type, opset >= 22) || type.isBoolean() || type.isIntegral(),
                    "Unsupported GridSample data dtype in opset " + opset + ": " + type);
            require(gridType(grid.descriptor().dataType(), opset >= 22),
                    "Unsupported GridSample grid dtype in opset " + opset);
            return List.of(Image.gridSample(data, grid, mode, padding, align));
        }
    }

    static GridSampleOps.Mode sampleMode(Map<String, AttributeProto> attrs, long opset) {
        boolean oldModes = opset < 20;
        var mode = stringAttribute(attrs.get("mode"), oldModes ? "bilinear" : "linear");
        return switch (mode) {
            case "nearest" -> GridSampleOps.Mode.NEAREST;
            case "linear", "bilinear" -> {
                require(oldModes == mode.equals("bilinear"), "GridSample mode " + mode + " is unavailable in opset " + opset);
                yield GridSampleOps.Mode.LINEAR;
            }
            case "cubic", "bicubic" -> {
                require(oldModes == mode.equals("bicubic"), "GridSample mode " + mode + " is unavailable in opset " + opset);
                yield GridSampleOps.Mode.CUBIC;
            }
            default -> throw new IllegalArgumentException("Unsupported GridSample mode " + mode);
        };
    }

    static GridSampleOps.Padding samplePadding(Map<String, AttributeProto> attrs) {
        var pad = stringAttribute(attrs.get("padding_mode"), "zeros");
        return switch (pad) {
            case "zeros" -> GridSampleOps.Padding.ZEROS;
            case "border" -> GridSampleOps.Padding.BORDER;
            case "reflection" -> GridSampleOps.Padding.REFLECTION;
            default -> throw new IllegalArgumentException("Unsupported GridSample padding_mode " + pad);
        };
    }

    static boolean gridType(DataType type, boolean bfloat16) {
        return type == DataType.FLOAT16 || type == DataType.FLOAT32 || type == DataType.FLOAT64
                || bfloat16 && type == DataType.BFLOAT16;
    }
}
