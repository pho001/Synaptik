package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv3dAttrs;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.SpatialInference;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.Convolution;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.ConvolutionAxis;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolPadding;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution;
import io.github.pho001.synaptik.tensor.operation.TransposedConvolutionInference;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;
import java.util.function.IntToLongFunction;
import java.util.stream.IntStream;

/** Standard-op compositions of the grouped, channel-first convolution transposes. */
final class ConvolutionAdjointComposition {
    private ConvolutionAdjointComposition() {}

    static Tensor compose(SpatialOperation operation, Tensor first, Tensor second, Tensor savedExtents) {
        var geometry = switch (operation) {
            case SpatialOperation.Conv2dInputGrad op -> geometry(op.geometry());
            case SpatialOperation.Conv3dInputGrad op -> geometry(op.geometry());
            case SpatialOperation.Conv2dWeightGrad op -> geometry(op.geometry());
            case SpatialOperation.Conv3dWeightGrad op -> geometry(op.geometry());
            default -> throw new IllegalArgumentException("Expected a native 2D or 3D convolution adjoint");
        };
        var result = SpatialInference.infer(operation, List.of(first.descriptor(), second.descriptor())).getFirst();
        var shape = result.shape();
        var extents = savedExtents.descriptor();
        if (extents.dataType() != DataType.INT64 || extents.hasLogicalFormat() || !extents.shape().equals(Shape.of(shape.rank())))
            throw new IllegalArgumentException("Saved convolution extents must be a rank-length INT64 vector");
        var type = result.dataType();
        var work = type == DataType.FLOAT64 ? type : DataType.FLOAT32;
        first = first.cast(work);
        second = second.cast(work);
        var saved = new Extent[shape.rank()];
        for (int axis = 0; axis < saved.length; axis++) {
            var dimension = shape.dimension(axis);
            saved[axis] = dimension instanceof StaticDimension fixed ? Extent.fixed(fixed.size())
                    : new Extent(dimension, savedExtents.gather(index(axis), 0));
        }
        var value = operation instanceof SpatialOperation.Conv2dInputGrad || operation instanceof SpatialOperation.Conv3dInputGrad
                ? inputGradient(first, second, saved, geometry) : weightGradient(first, second, saved, geometry);
        return RuntimeShapeOps.reshape(value, savedExtents, true, shape).cast(type);
    }

    static List<Tensor> descriptor(SpatialOperation operation, List<Tensor> operands, Tensor cotangent) {
        var conv = switch (operation) {
            case Convolution direct -> direct;
            case SpatialOperation.SameConvolution same -> new Convolution(IntStream.range(0, same.strides().size())
                    .mapToObj(axis -> new ConvolutionAxis(same.strides().get(axis), same.dilations().get(axis), 0, 0, 0)).toList(),
                    same.lower() ? PoolPadding.SAME_LOWER : PoolPadding.SAME_UPPER, same.groups(), same.bias());
            default -> throw new IllegalArgumentException("Expected descriptor convolution");
        };
        var input = operands.getFirst();
        var weight = operands.get(1);
        var source = extents(input);
        var filters = extents(weight);
        cotangent = checkedSeed(operation, operands, cotangent, source, filters, conv.groups(), false,
                axis -> conv.axes().get(axis).kernel());
        var target = extents(cotangent);
        var work = cotangent.descriptor().dataType() == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        var seed = cotangent.cast(work);
        int rank = conv.axes().size();
        var strides = new long[rank];
        var dilation = new long[rank];
        var leading = new Tensor[rank];
        for (int axis = 0; axis < rank; axis++) {
            var spec = conv.axes().get(axis);
            strides[axis] = spec.stride();
            dilation[axis] = spec.dilation();
            leading[axis] = switch (conv.padding()) {
                case EXPLICIT -> index(spec.before());
                case VALID -> index(0);
                case SAME_LOWER, SAME_UPPER -> sameCrop(spec, conv.padding(), source[axis + 2], filters[axis + 2], target[axis + 2]);
            };
        }
        var geometry = new Geometry(conv.groups(), strides, leading, dilation);
        var dx = restore(inputGradient(seed, weight.cast(work), source, geometry), input);
        var dw = restore(weightGradient(input.cast(work), seed, filters, geometry), weight);
        return gradients(dx, dw, seed, operands, conv.bias());
    }

    static List<Tensor> transpose(TransposedConvolution operation, List<Tensor> operands, Tensor cotangent) {
        var input = operands.getFirst();
        var weight = operands.get(1);
        var source = extents(input);
        var filters = extents(weight);
        cotangent = checkedSeed(operation, operands, cotangent, source, filters, operation.groups(), true,
                axis -> operation.axes().get(axis).kernel());
        var target = extents(cotangent);
        var work = cotangent.descriptor().dataType() == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        var seed = cotangent.cast(work);
        var groups = Extent.fixed(operation.groups());
        var batch = source[0];
        var inputChannels = filters[0].divide(operation.groups());
        var outputChannels = filters[1];
        var inputs = volume(source);
        var outputs = volume(target);
        var kernel = volume(filters);
        var flattened = batch.multiply(inputs);
        int rank = operation.axes().size();
        var strides = new long[rank];
        var dilation = new long[rank];
        var leading = new Tensor[rank];
        for (int axis = 0; axis < rank; axis++) {
            var spec = operation.axes().get(axis);
            strides[axis] = spec.stride();
            dilation[axis] = spec.dilation();
            leading[axis] = leadingCrop(spec, operation.padding(), source[axis + 2], filters[axis + 2], target[axis + 2]);
        }
        // In both pullbacks a source site projects to j = i*stride + tap*dilation - crop.
        var geometry = new Geometry(operation.groups(), strides, leading, dilation);
        var route = lattice(false, geometry, filters, target, source, kernel, inputs, outputs);
        var sampled = sample(reshape(seed, batch, groups, outputChannels, outputs), route.indices());
        var patches = reshape(sampled.permute(3, 1, 0, 4, 2), kernel, groups, flattened, outputChannels);
        var weights = reshape(weight.cast(work), groups, inputChannels, outputChannels, kernel).permute(3, 0, 2, 1);
        var products = reshape(matmul(patches, weights), kernel, groups, batch, inputs, inputChannels);
        var lanes = route.valid().expandDims(1).expandDims(2).expandDims(4);
        var dx = Tensor.where(lanes, products, zero(seed)).sum(0).permute(1, 0, 3, 2);

        // Missing sites must not multiply an input NaN/Inf by the sentinel cotangent.
        var sourceLanes = reshape(input.cast(work), batch, groups, inputChannels, inputs).expandDims(3);
        var validInputs = Tensor.where(route.valid(), sourceLanes, zero(seed)).permute(3, 1, 2, 0, 4);
        var dw = matmul(reshape(validInputs, kernel, groups, inputChannels, flattened), patches).permute(1, 2, 3, 0);
        return gradients(restore(dx, input), restore(dw, weight), seed, operands, operation.bias());
    }

    private static List<Tensor> gradients(Tensor dx, Tensor dw, Tensor seed, List<Tensor> operands, boolean bias) {
        if (!bias) return List.of(dx, dw);
        var summed = new int[seed.descriptor().shape().rank() - 1];
        for (int axis = 1; axis < summed.length; axis++) summed[axis] = axis + 1;
        return List.of(dx, dw, seed.sum(summed, false).cast(operands.getLast().descriptor().dataType()));
    }

    private static Tensor checkedSeed(SpatialOperation operation, List<Tensor> operands, Tensor seed, Extent[] input,
                                      Extent[] filter, long groups, boolean transpose, IntToLongFunction kernel) {
        var expected = SpatialInference.infer(operation, operands.stream().map(Tensor::descriptor).toList()).getFirst();
        if (!expected.equals(seed.descriptor())) throw new IllegalArgumentException("Convolution cotangent must match its output descriptor");
        // The primal may have no live publications. Retain the same geometry checks in the adjoint.
        var expectedInput = transpose ? filter[0] : filter[1].multiply(Extent.fixed(groups));
        var outputChannels = transpose ? filter[1].multiply(Extent.fixed(groups)) : filter[0];
        Tensor invalid = mismatch(input[1], expectedInput);
        var grouped = filter[0];
        if (groups != 1 && !grouped.dimension().isStatic())
            invalid = either(invalid, grouped.value().notEqualTo(grouped.divide(groups).value().mul(ScalarValue.int64(groups))));
        for (int axis = 2; axis < filter.length; axis++) {
            if (filter[axis].dimension().isStatic()) continue;
            long declared = kernel.applyAsLong(axis - 2);
            var extent = filter[axis].value();
            invalid = either(invalid, declared == 0 ? extent.lessOrEqual(index(0)) : extent.notEqualTo(index(declared)));
        }
        if (operands.size() == 3) {
            var bias = operands.getLast();
            var width = new Extent(bias.descriptor().shape().dimension(0), RuntimeShapeOps.extent(bias, 0));
            invalid = either(invalid, mismatch(outputChannels, width));
        }
        if (invalid == null) return seed;
        var sizes = RuntimeShapeOps.shape(seed).add(IndexOps.checkedZero(invalid));
        return RuntimeShapeOps.reshape(seed, sizes, true, expected.shape());
    }

    private static Tensor mismatch(Extent first, Extent second) {
        return first.dimension().equals(second.dimension()) ? null : first.value().notEqualTo(second.value());
    }

    private static Tensor either(Tensor first, Tensor second) {
        return first == null ? second : second == null ? first : first.logicalOr(second);
    }

    private static Tensor sameCrop(ConvolutionAxis axis, PoolPadding padding, Extent input, Extent kernel, Extent output) {
        var one = ScalarValue.int64(1);
        var span = kernel.value().sub(one).mul(ScalarValue.int64(axis.dilation())).add(one);
        var total = output.value().sub(one).mul(ScalarValue.int64(axis.stride())).add(span).sub(input.value())
                .maximum(ScalarValue.int64(0));
        var half = divide(total, index(2));
        return padding == PoolPadding.SAME_LOWER ? total.sub(half) : half;
    }

    private static Tensor restore(Tensor value, Tensor original) {
        var descriptor = original.descriptor();
        var shape = descriptor.shape();
        return (shape.isFullyStatic() ? value.reshape(shape)
                : RuntimeShapeOps.reshape(value, RuntimeShapeOps.shape(original), true, shape)).cast(descriptor.dataType());
    }

    private static Tensor leadingCrop(TransposedConvolution.Axis axis, PoolPadding padding, Extent input, Extent kernel, Extent output) {
        if (axis.outputSize() < 0) {
            if (padding == PoolPadding.EXPLICIT) return index(axis.before());
            if (padding == PoolPadding.VALID) return index(0);
        }
        if (input.dimension() instanceof StaticDimension x && kernel.dimension() instanceof StaticDimension w
                && output.dimension() instanceof StaticDimension y) {
            return index(TransposedConvolutionInference.leadingCrop(axis, padding, x.size(), w.size(), y.size()));
        }
        var stride = ScalarValue.int64(axis.stride());
        var one = ScalarValue.int64(1);
        var span = kernel.value().sub(one).mul(ScalarValue.int64(axis.dilation())).add(one);
        var total = (axis.outputSize() >= 0
                ? input.value().sub(one).mul(stride).sub(output.value()).add(span)
                : span.sub(stride)).add(ScalarValue.int64(axis.outputPadding()));
        var half = divide(total, index(2));
        // Signed total crop uses mathematical floor, including odd negative extensions.
        var oddNegative = total.lessThan(index(0)).logicalAnd(total.notEqualTo(half.mul(ScalarValue.int64(2))));
        var floor = half.sub(oddNegative.cast(DataType.INT64));
        return padding == PoolPadding.SAME_UPPER ? floor : total.sub(floor);
    }

    private static Tensor inputGradient(Tensor seed, Tensor filter, Extent[] image, Geometry geometry) {
        var weights = extents(filter);
        var positions = extents(seed);
        var groups = Extent.fixed(geometry.groups());
        var batch = image[0];
        var inputChannels = weights[1];
        var outputChannels = weights[0].divide(geometry.groups());
        var kernel = volume(weights);
        var images = volume(image);
        var sites = volume(positions);
        var batchImages = batch.multiply(images);
        var lattice = lattice(true, geometry, weights, image, positions, kernel, images, sites);

        // Gather the cotangent at each inverse window coordinate, preserving native kernel orientation.
        // [N,G,O,P] -> [N,G,O,K,X] -> [K,G,N*X,O] times [K,G,O,I].
        var seedSites = reshape(seed, batch, groups, outputChannels, sites);
        var sampled = reshape(sample(seedSites, lattice.indices()).permute(3, 1, 0, 4, 2),
                kernel, groups, batchImages, outputChannels);
        var filters = reshape(filter, groups, outputChannels, inputChannels, kernel).permute(3, 0, 1, 2);
        var product = reshape(matmul(sampled, filters), kernel, groups, batch, images, inputChannels);
        // A missing sample contributes nothing even when the corresponding filter tap is NaN or infinity.
        var valid = lattice.valid().expandDims(1).expandDims(2).expandDims(4);
        return Tensor.where(valid, product, zero(seed)).sum(0).permute(1, 0, 3, 2);
    }

    private static Tensor weightGradient(Tensor input, Tensor seed, Extent[] weights, Geometry geometry) {
        var image = extents(input);
        var positions = extents(seed);
        var groups = Extent.fixed(geometry.groups());
        var batch = image[0];
        var inputChannels = weights[1];
        var outputChannels = weights[0].divide(geometry.groups());
        var kernel = volume(weights);
        var images = volume(image);
        var sites = volume(positions);
        var batchSites = batch.multiply(sites);
        var lattice = lattice(false, geometry, weights, image, positions, kernel, sites, images);

        // One batch/spatial contraction for each group and tap. Zero both operands at missing samples
        // so padding never introduces an otherwise absent 0 * NaN/Inf product.
        var pixels = reshape(input, batch, groups, inputChannels, images);
        var sampled = reshape(sample(pixels, lattice.indices()).permute(3, 1, 0, 4, 2),
                kernel, groups, batchSites, inputChannels);
        var seedSites = reshape(seed, batch, groups, outputChannels, sites).expandDims(3);
        var masked = Tensor.where(lattice.valid(), seedSites, zero(seed));
        var cotangent = reshape(masked.permute(3, 1, 2, 0, 4), kernel, groups, outputChannels, batchSites);
        return matmul(cotangent, sampled).permute(1, 2, 3, 0);
    }

    private static Lattice lattice(boolean inverse, Geometry geometry, Extent[] weights, Extent[] image, Extent[] positions,
                                   Extent kernel, Extent domain, Extent source) {
        var tap = kernel.indices();
        var point = domain.indices();
        var linear = index(0);
        var pitch = index(1);
        Tensor valid = null;
        // Decode both row-major grids from their flat ordinals and encode the sampled coordinate.
        for (int axis = weights.length - 1; axis >= 2; axis--) {
            var k = weights[axis].value();
            var from = inverse ? image[axis].value() : positions[axis].value();
            var to = inverse ? positions[axis].value() : image[axis].value();
            var safeFrom = from.maximum(ScalarValue.int64(1));
            var nextTap = divide(tap, k);
            var nextPoint = divide(point, safeFrom);
            var offset = tap.sub(nextTap.mul(k)).mul(ScalarValue.int64(geometry.dilation()[axis - 2]))
                    .sub(geometry.padding()[axis - 2]).expandDims(1);
            var x = point.sub(nextPoint.mul(safeFrom)).expandDims(0);
            var stride = geometry.strides()[axis - 2];
            Tensor coordinate, inBounds;
            if (inverse) {
                var delta = x.sub(offset);
                coordinate = stride == 1 ? delta : divide(delta, index(stride));
                inBounds = delta.greaterOrEqual(index(0)).logicalAnd(coordinate.lessThan(to));
                if (stride != 1) inBounds = inBounds.logicalAnd(delta.equalTo(coordinate.mul(ScalarValue.int64(stride))));
            } else {
                coordinate = x.mul(ScalarValue.int64(stride)).add(offset);
                inBounds = coordinate.greaterOrEqual(index(0)).logicalAnd(coordinate.lessThan(to));
            }
            valid = valid == null ? inBounds : valid.logicalAnd(inBounds);
            linear = linear.add(Tensor.where(inBounds, coordinate, index(0)).mul(pitch));
            if (axis > 2) {
                pitch = pitch.mul(to);
                tap = nextTap;
                point = nextPoint;
            }
        }
        return new Lattice(Tensor.where(valid, linear, source.value()), valid);
    }

    private static Tensor sample(Tensor data, Tensor indices) {
        // A single spatial sentinel handles padding, stride holes, and an empty source lattice.
        var pad = ScalarValue.zero(data.descriptor().dataType());
        return data.pad(new long[4], new long[]{0, 0, 0, 1}, pad).gather(indices, 3);
    }

    private static Tensor matmul(Tensor left, Tensor right) {
        // The adjoints pick their working type, independent of the caller's autocast scope.
        return new TensorProducer(new LinearOperation.Matmul(), List.of(left, right)).output(0);
    }

    private static Tensor zero(Tensor like) { return Tensor.scalar(ScalarValue.zero(like.descriptor().dataType())); }

    private static Tensor reshape(Tensor value, Extent... extents) {
        var dimensions = new Dimension[extents.length];
        for (int axis = 0; axis < extents.length; axis++) dimensions[axis] = extents[axis].dimension();
        var shape = Shape.ofDimensions(dimensions);
        // A known target needs no runtime shape operands in the static execution path.
        if (shape.isFullyStatic()) return value.reshape(shape);
        var sizes = new Tensor[extents.length];
        for (int axis = 0; axis < extents.length; axis++) sizes[axis] = extents[axis].value();
        return RuntimeShapeOps.reshape(value, Tensor.stack(0, sizes), true, shape);
    }

    private static Extent[] extents(Tensor value) {
        var shape = value.descriptor().shape();
        var result = new Extent[shape.rank()];
        for (int axis = 0; axis < result.length; axis++)
            result[axis] = new Extent(shape.dimension(axis), RuntimeShapeOps.extent(value, axis));
        return result;
    }

    private static Extent volume(Extent[] extents) {
        var size = extents[2];
        for (int axis = 3; axis < extents.length; axis++) size = size.multiply(extents[axis]);
        return size;
    }

    private static Tensor divide(Tensor dividend, Tensor divisor) {
        return new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, List.of(dividend, divisor)).output(0);
    }

    private static Tensor index(long value) { return Tensor.scalar(ScalarValue.int64(value)); }

    private record Extent(Dimension dimension, Tensor value) {
        static Extent fixed(long size) { return new Extent(new StaticDimension(size), index(size)); }

        Extent multiply(Extent other) {
            var result = DimensionExpressions.multiply(dimension, other.dimension);
            return result instanceof StaticDimension fixed ? fixed(fixed.size()) : new Extent(result, value.mul(other.value));
        }

        Extent divide(long divisor) {
            if (divisor == 1) return this;
            var result = DimensionExpressions.floorDivide(dimension, divisor);
            return result instanceof StaticDimension fixed ? fixed(fixed.size())
                    : new Extent(result, ConvolutionAdjointComposition.divide(value, index(divisor)));
        }

        Tensor indices() {
            var shape = Shape.ofDimensions(dimension);
            return dimension.isStatic() ? Tensor.iota(shape, 0, DataType.INT64) : RuntimeShapeOps.iota(value, shape);
        }
    }

    private record Lattice(Tensor indices, Tensor valid) {}

    private record Geometry(long groups, long[] strides, Tensor[] padding, long[] dilation) {}

    private static Geometry geometry(Conv2dAttrs g) {
        return new Geometry(g.groups(), new long[]{g.strideHeight(), g.strideWidth()},
                new Tensor[]{index(g.paddingHeight()), index(g.paddingWidth())}, new long[]{g.dilationHeight(), g.dilationWidth()});
    }

    private static Geometry geometry(Conv3dAttrs g) {
        return new Geometry(g.groups(), new long[]{g.strideDepth(), g.strideHeight(), g.strideWidth()},
                new Tensor[]{index(g.paddingDepth()), index(g.paddingHeight()), index(g.paddingWidth())},
                new long[]{g.dilationDepth(), g.dilationHeight(), g.dilationWidth()});
    }
}
