package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.precision.AutocastRules;
import java.util.List;
import java.util.Objects;
import java.util.function.BiPredicate;
import java.util.function.Supplier;

/**
 * Constructs grouped cross-correlations; rank-one remains an ordinary rank-two composition.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv1d"}
 */
public final class ConvolutionOps {
    private ConvolutionOps() {}

    /** Channels-first N-D cross-correlation with descriptor-based kernel, stride, dilation and padding. */
    public static Tensor convolve(Tensor input, Tensor weight, Tensor bias, SpatialOperation.Convolution geometry) {
        var type = input.descriptor().dataType();
        if (geometry.axes().size() == 1 && geometry.groups() > 1 && (type == DataType.FLOAT16 || type == DataType.BFLOAT16)) {
            // Lift a singleton axis so grouped low-precision convolution uses the same lowering as 2-D convolution.
            var axes = List.of(geometry.axes().getFirst(), new SpatialOperation.ConvolutionAxis(1, 1, 0, 0, 1));
            var lifted = new SpatialOperation.Convolution(axes, geometry.padding(), geometry.groups(), geometry.bias());
            var data = input.expandDims(-1);
            var filters = weight.expandDims(-1);
            return new TensorProducer(lifted, bias == null ? List.of(data, filters) : List.of(data, filters, bias))
                    .output(0).squeeze(-1);
        }
        return new TensorProducer(geometry, bias == null ? List.of(input, weight) : List.of(input, weight, bias)).output(0);
    }

    /** Constructs a filter and optional bias from uniform scalar values. */
    public static Tensor convolveUniform(Tensor input, Shape filterShape, ScalarValue filter, ScalarValue bias,
                                         SpatialOperation.Convolution geometry) {
        if (geometry.groups() != 1) throw new IllegalArgumentException("Uniform convolution requires one group");
        var weights = Tensor.full(filterShape, filter);
        var offsets = bias == null ? null : Tensor.full(Shape.ofDimensions(filterShape.dimension(0)), bias);
        return convolve(input, weights, offsets, geometry);
    }

    /**
     * Constructs grouped conv1d cross-correlation (the kernel is not spatially reversed). Input is channels-first [N,C,spatial...], weight is [outChannels,C/groups,kernel...], and optional bias is [outChannels]. Output keeps batch, replaces channels and derives spatial extents from kernel, stride, padding and dilation; numeric promotion and active autocast rules determine dtype. Channel/group and known spatial mismatches are rejected.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv1d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param weight projection or convolution weights in the operation layout
     * @param geometry validated stride, padding, dilation, grouping or pooling kernel configuration
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor conv1d(Tensor input, Tensor weight, Conv1dAttrs geometry) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(weight, "weight");
        Objects.requireNonNull(geometry, "geometry");
        SpatialInference.convolution1d(List.of(input.descriptor(), weight.descriptor()), geometry, false);
        Conv2dAttrs mapped = new Conv2dAttrs(1, geometry.stride(), 0, geometry.padding(), 1, geometry.dilation(), geometry.groups());
        return conv2d(input.expandDims(2), weight.expandDims(2), mapped).squeeze(2);
    }
    /**
     * Constructs grouped conv1d cross-correlation (the kernel is not spatially reversed). Input is channels-first [N,C,spatial...], weight is [outChannels,C/groups,kernel...], and optional bias is [outChannels]. Output keeps batch, replaces channels and derives spatial extents from kernel, stride, padding and dilation; numeric promotion and active autocast rules determine dtype. Channel/group and known spatial mismatches are rejected.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv1d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param weight projection or convolution weights in the operation layout
     * @param bias additive output-channel or output-feature bias
     * @param geometry validated stride, padding, dilation, grouping or pooling kernel configuration
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor conv1d(Tensor input, Tensor weight, Tensor bias, Conv1dAttrs geometry) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(weight, "weight");
        Objects.requireNonNull(bias, "bias");
        Objects.requireNonNull(geometry, "geometry");
        SpatialInference.convolution1d(List.of(input.descriptor(), weight.descriptor(), bias.descriptor()), geometry, true);
        Conv2dAttrs mapped = new Conv2dAttrs(1, geometry.stride(), 0, geometry.padding(), 1, geometry.dilation(), geometry.groups());
        return conv2d(input.expandDims(2), weight.expandDims(2), bias, mapped).squeeze(2);
    }
    /**
     * Constructs grouped conv2d cross-correlation (the kernel is not spatially reversed). Input is channels-first [N,C,spatial...], weight is [outChannels,C/groups,kernel...], and optional bias is [outChannels]. Output keeps batch, replaces channels and derives spatial extents from kernel, stride, padding and dilation; numeric promotion and active autocast rules determine dtype. Channel/group and known spatial mismatches are rejected.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv2d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param weight projection or convolution weights in the operation layout
     * @param geometry validated stride, padding, dilation, grouping or pooling kernel configuration
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor conv2d(Tensor input, Tensor weight, Conv2dAttrs geometry) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(weight, "weight");
        Objects.requireNonNull(geometry, "geometry");
        return AutocastRules.produce(new SpatialOperation.Conv2d(geometry, false), List.of(input, weight)).output(0);
    }
    /**
     * Constructs grouped conv2d cross-correlation (the kernel is not spatially reversed). Input is channels-first [N,C,spatial...], weight is [outChannels,C/groups,kernel...], and optional bias is [outChannels]. Output keeps batch, replaces channels and derives spatial extents from kernel, stride, padding and dilation; numeric promotion and active autocast rules determine dtype. Channel/group and known spatial mismatches are rejected.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv2d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param weight projection or convolution weights in the operation layout
     * @param bias additive output-channel or output-feature bias
     * @param geometry validated stride, padding, dilation, grouping or pooling kernel configuration
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor conv2d(Tensor input, Tensor weight, Tensor bias, Conv2dAttrs geometry) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(weight, "weight");
        Objects.requireNonNull(bias, "bias");
        Objects.requireNonNull(geometry, "geometry");
        return AutocastRules.produce(new SpatialOperation.Conv2d(geometry, true), List.of(input, weight, bias)).output(0);
    }
    /**
     * Constructs grouped conv3d cross-correlation (the kernel is not spatially reversed). Input is channels-first [N,C,spatial...], weight is [outChannels,C/groups,kernel...], and optional bias is [outChannels]. Output keeps batch, replaces channels and derives spatial extents from kernel, stride, padding and dilation; numeric promotion and active autocast rules determine dtype. Channel/group and known spatial mismatches are rejected.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv3d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param weight projection or convolution weights in the operation layout
     * @param geometry validated stride, padding, dilation, grouping or pooling kernel configuration
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor conv3d(Tensor input, Tensor weight, Conv3dAttrs geometry) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(weight, "weight");
        Objects.requireNonNull(geometry, "geometry");
        return AutocastRules.produce(new SpatialOperation.Conv3d(geometry, false), List.of(input, weight)).output(0);
    }
    /**
     * Constructs grouped conv3d cross-correlation (the kernel is not spatially reversed). Input is channels-first [N,C,spatial...], weight is [outChannels,C/groups,kernel...], and optional bias is [outChannels]. Output keeps batch, replaces channels and derives spatial extents from kernel, stride, padding and dilation; numeric promotion and active autocast rules determine dtype. Channel/group and known spatial mismatches are rejected.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv3d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param weight projection or convolution weights in the operation layout
     * @param bias additive output-channel or output-feature bias
     * @param geometry validated stride, padding, dilation, grouping or pooling kernel configuration
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor conv3d(Tensor input, Tensor weight, Tensor bias, Conv3dAttrs geometry) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(weight, "weight");
        Objects.requireNonNull(bias, "bias");
        Objects.requireNonNull(geometry, "geometry");
        return AutocastRules.produce(new SpatialOperation.Conv3d(geometry, true), List.of(input, weight, bias)).output(0);
    }

    /**
     * Decomposes a native channel-first 2D or 3D convolution adjoint into gathers and grouped contractions.
     * The operation's saved shape determines the exact result, including any trailing stride remainder.
     * @param operation native input or weight gradient
     * @param first cotangent for an input gradient, primal input for a weight gradient
     * @param second weight for an input gradient, cotangent for a weight gradient
     * @param savedExtents actual result extents as a plain INT64 vector of the result's rank
     * @return the gradient in its inferred result dtype
     */
    public static Tensor adjointComposition(SpatialOperation operation, Tensor first, Tensor second, Tensor savedExtents) {
        return ConvolutionAdjointComposition.compose(operation, first, second, savedExtents);
    }

    /** Standard tensor composition of descriptor convolution's data, weight and optional bias pullbacks. */
    public static List<Tensor> adjointComposition(SpatialOperation operation, List<Tensor> operands, Tensor cotangent) {
        return ConvolutionAdjointComposition.descriptor(operation, operands, cotangent);
    }

    /** Optional pointwise activation of the emitted samples, not of the state. */
    public enum CausalActivation {
        /** Return the cross-correlation and optional bias directly. */
        IDENTITY,
        /** Multiply each emitted sample by its sigmoid in FLOAT32. */
        SILU
    }

    /** @param output emitted samples of shape [batch, channels, time]
     * @param nextState newest raw samples of shape [batch, channels, kernel width - 1]
     */
    public record CausalResult(Tensor output, Tensor nextState) {}

    /**
     * Runs a channel-wise, stride-one causal cross-correlation over a chunk. The output
     * contains one sample per input position; the next state retains the last kernel-width
     * minus one raw samples even when the chunk is shorter than the state. All operands
     * must have a matching ordinary FLOAT16, BFLOAT16 or FLOAT32 dtype.
     * For known positive channel counts with symbolic time or kernel width, grouped
     * convolution specializes its geometry from the actual tensor descriptors.
     * Unproven relationships between ranked operands are checked from their actual extents.
     * @param input chunk of shape [batch, channels, time]
     * @param weight filters of shape [channels, 1, kernel width], with positive kernel width
     * @param bias per-channel bias, or null to omit it
     * @param past oldest-to-newest state, or null to start with zeros
     * @param activation activation of the output only
     * @return output and explicit next state
     */
    public static CausalResult causalConv1d(Tensor input, Tensor weight, Tensor bias, Tensor past,
                                            CausalActivation activation) {
        return causalConv1d(input, weight, bias, past, activation, Dimension::equals);
    }

    /** Same cross-correlation, with an optional symbolic proof of matching extents.
     * @param sameExtent proves a required equality independently of the runtime check
     */
    public static CausalResult causalConv1d(Tensor input, Tensor weight, Tensor bias, Tensor past,
                                            CausalActivation activation, BiPredicate<Dimension, Dimension> sameExtent) {
        Objects.requireNonNull(activation, "activation");
        if (Autocast.isEnabled()) return Autocast.disabled().call(
                () -> causalConvChecked(input, weight, bias, past, activation, sameExtent));
        return causalConvChecked(input, weight, bias, past, activation, sameExtent);
    }

    private static CausalResult causalConvChecked(Tensor input, Tensor weight, Tensor bias, Tensor past,
                                                  CausalActivation activation, BiPredicate<Dimension, Dimension> sameExtent) {
        var type = input.descriptor().dataType();
        causalCheck(!input.descriptor().hasLogicalFormat()
                        && (type == DataType.FLOAT16 || type == DataType.BFLOAT16 || type == DataType.FLOAT32),
                "Causal convolution requires ordinary FLOAT16, BFLOAT16 or FLOAT32 inputs");
        var x = input.descriptor().shape();
        var w = weight.descriptor().shape();
        causalCheck(x.isRanked() && w.isRanked() && x.rank() == 3 && w.rank() == 3
                        && weight.descriptor().hasSameElementType(input.descriptor()),
                "Causal convolution needs rank-3 input and weight with matching dtype");
        var channels = x.dimension(1);
        var one = new StaticDimension(1);
        var kernel = w.dimension(2);
        var fixedKernel = kernel.staticSize();
        causalCheck(fixedKernel.orElse(1) > 0, "Causal convolution kernel must be nonempty");
        var carry = Shape.ofDimensions(x.dimension(0), channels, DimensionExpressions.addConstant(kernel, -1));
        var chunk = input;
        var originalWeights = weight;
        var unitExtent = Tensor.scalar(ScalarValue.int64(1));
        var runtimeChannels = RuntimeShapeOps.extent(chunk, 1);
        var runtimeKernel = RuntimeShapeOps.extent(originalWeights, 2);
        var runtimeBatch = RuntimeShapeOps.extent(chunk, 0);
        var runtimeCarry = runtimeKernel.sub(unitExtent);
        var weightError = "Causal convolution weights must have shape [channels, 1, kernel width]";
        var invalid = fixedKernel.isPresent() ? null : runtimeKernel.lessOrEqual(Tensor.scalar(ScalarValue.int64(0)));
        invalid = causalMatch(invalid, weight, 0, channels, runtimeChannels, sameExtent, weightError);
        invalid = causalMatch(invalid, weight, 1, one, unitExtent, sameExtent, weightError);
        if (bias != null) {
            var shape = bias.descriptor().shape();
            var message = "Causal convolution bias must have shape [channels] with matching dtype";
            causalCheck(shape.isRanked() && shape.rank() == 1 && bias.descriptor().hasSameElementType(input.descriptor()), message);
            invalid = causalMatch(invalid, bias, 0, channels, runtimeChannels, sameExtent, message);
        }
        if (past != null) {
            var shape = past.descriptor().shape();
            var message = "Causal convolution past state must have shape [batch, channels, kernel width - 1] with matching dtype";
            causalCheck(shape.isRanked() && shape.rank() == 3 && past.descriptor().hasSameElementType(input.descriptor()), message);
            invalid = causalMatch(invalid, past, 0, carry.dimension(0), runtimeBatch, sameExtent, message);
            invalid = causalMatch(invalid, past, 1, channels, runtimeChannels, sameExtent, message);
            invalid = causalMatch(invalid, past, 2, carry.dimension(2), runtimeCarry, sameExtent, message);
        }
        var checked = invalid == null ? null : IndexOps.checkedZero(invalid);
        // Either result can be used independently, including for an empty chunk or batch.
        input = causalView(chunk, x, checked, () -> RuntimeShapeOps.shape(chunk));
        weight = causalView(originalWeights, Shape.ofDimensions(channels, one, kernel), null,
                () -> Tensor.stack(0, runtimeChannels, unitExtent, runtimeKernel));
        if (bias != null) bias = causalView(bias, Shape.ofDimensions(channels), null, () -> runtimeChannels.expandDims(0));
        var initial = causalView(past == null ? Tensor.full(carry, ScalarValue.zero(type)) : past, carry, checked,
                () -> Tensor.stack(0, runtimeBatch, runtimeChannels, runtimeCarry));
        var time = x.dimension(2);
        var fixedTime = time.staticSize();
        if (fixedTime.orElse(-1) == 0) return new CausalResult(input, initial);
        boolean pointwise = fixedKernel.orElse(-1) == 1;
        var source = pointwise ? input : Tensor.concat(2, initial, input);
        long groups = channels.staticSize().orElse(-1);
        Tensor output;
        if (groups == 0 || x.dimension(0).staticSize().orElse(-1) == 0) {
            output = input;
        } else if (groups > 0 && fixedTime.isPresent() && fixedKernel.isPresent()) {
            // The normal grouped kernel also supplies the native convolution adjoint.
            var geometry = new Conv2dAttrs(1, 1, 0, 0, 1, 1, groups);
            var data = source.expandDims(-1);
            var filters = weight.expandDims(-1);
            output = (bias == null ? conv2d(data, filters, geometry) : conv2d(data, filters, bias, geometry)).squeeze(-1);
        } else if (groups > 0) {
            // Descriptor convolution specializes its window, including a zero-time chunk.
            var unit = new SpatialOperation.ConvolutionAxis(1, 1, 0, 0, 0);
            boolean lift = groups > 1 && type != DataType.FLOAT32;
            var axes = lift ? List.of(unit, new SpatialOperation.ConvolutionAxis(1, 1, 0, 0, 1)) : List.of(unit);
            var op = new SpatialOperation.Convolution(axes, SpatialOperation.PoolPadding.EXPLICIT, groups, bias != null);
            var data = lift ? source.expandDims(-1) : source;
            var filters = lift ? weight.expandDims(-1) : weight;
            output = new TensorProducer(op, bias == null ? List.of(data, filters) : List.of(data, filters, bias)).output(0);
            if (lift) output = output.squeeze(-1);
        } else {
            // A symbolic channel count cannot be represented by a static convolution group attribute.
            var filters = causalWork(weight, type);
            if (pointwise) {
                output = causalWork(input, type).mul(filters.squeeze(-1).expandDims(0));
            } else {
                var positions = Tensor.iota(Shape.ofDimensions(time), 0, DataType.INT64).expandDims(1);
                var offsets = Tensor.iota(Shape.ofDimensions(kernel), 0, DataType.INT64).expandDims(0);
                var patches = causalWork(source.gather(positions.add(offsets), 2), type);
                output = patches.matmul(filters.permute(0, 2, 1)).squeeze(-1);
            }
            if (bias != null) output = output.add(causalWork(bias, type).expandDims(0).expandDims(2));
            if (type != DataType.FLOAT32) output = output.cast(type);
        }
        if (activation == CausalActivation.SILU) {
            var work = causalWork(output, type);
            output = work.mul(work.sigmoid());
            if (type != DataType.FLOAT32) output = output.cast(type);
        }
        var zero = new StaticDimension(0);
        var next = pointwise ? initial : source.cropToShape(carry, Shape.ofDimensions(zero, zero, time));
        if (checked != null || !output.descriptor().shape().equals(x))
            output = RuntimeShapeOps.reshape(output, RuntimeShapeOps.shape(chunk), true, x);
        return new CausalResult(output, next);
    }

    private static Tensor causalMatch(Tensor invalid, Tensor value, int axis, Dimension expected,
                                      Tensor extent, BiPredicate<Dimension, Dimension> sameExtent, String message) {
        var actual = value.descriptor().shape().dimension(axis);
        if (actual.equals(expected) || sameExtent.test(actual, expected)) return invalid;
        causalCheck(!actual.isStatic() || !expected.isStatic(), message);
        var mismatch = RuntimeShapeOps.extent(value, axis).notEqualTo(extent);
        return invalid == null ? mismatch : invalid.logicalOr(mismatch);
    }

    private static Tensor causalView(Tensor value, Shape expected, Tensor checked, Supplier<Tensor> extents) {
        if (checked == null && value.descriptor().shape().equals(expected)) return value;
        var sizes = extents.get();
        return RuntimeShapeOps.reshape(value, checked == null ? sizes : sizes.add(checked), true, expected);
    }

    private static Tensor causalWork(Tensor value, DataType type) {
        return type == DataType.FLOAT32 ? value : value.cast(DataType.FLOAT32);
    }

    private static void causalCheck(boolean check, String message) {
        if (!check) throw new IllegalArgumentException(message);
    }
}
