package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.Arrays;
import java.util.Objects;

/**
 * Stateless logical shape and dtype transforms; no physical memory layout is selected here.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="transformFlatten"}
 */
public final class Transforms {
    private Transforms() {}

    /**
     * Reshapes in logical element order; static element counts must match, symbolic checks defer.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="transformReshape"}
     * @param name stable layer path
     * @param input exact input descriptor, of any dtype
     * @param shape exact immutable target shape, including scalar or symbolic dimensions
     * @param policy model precision/autocast policy
     * @return stateless model with the target shape and input dtype
     */
    public static Model reshape(String name, TensorDescriptor input, Shape shape, PrecisionPolicy policy) {
        Objects.requireNonNull(shape, "shape");
        return LayerModels.unary(name, input, policy, "reshape", LayerState.metadata("shape", shape), x -> x.reshape(shape));
    }

    /**
     * Collapses an inclusive axis range using symbolic dimension multiplication. Dimensions outside
     * the range remain unchanged, including symbolic batch axes; zero products remain zero.
     * A scalar has no axes and therefore no valid flatten range; use reshape to make it rank one.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="transformFlatten"}
     * @param name stable layer path
     * @param input exact input descriptor, of any dtype
     * @param startAxis first collapsed axis, allowing negative indices
     * @param endAxis last collapsed axis, allowing negative indices; must not precede startAxis
     * @param policy model precision/autocast policy
     * @return stateless model with the selected range replaced by its dimension product
     */
    public static Model flatten(String name, TensorDescriptor input, int startAxis, int endAxis, PrecisionPolicy policy) {
        Shape source = input.shape();
        int first = source.normalizeAxis(startAxis);
        int last = source.normalizeAxis(endAxis);
        if (first > last) throw new IllegalArgumentException("startAxis must not follow endAxis");
        Dimension[] dimensions = new Dimension[source.rank() - (last - first)];
        for (int axis = 0; axis < first; axis++) dimensions[axis] = source.dimension(axis);
        Dimension product = new StaticDimension(1);
        for (int axis = first; axis <= last; axis++) {
            if (source.dimension(axis) instanceof StaticDimension(var size) && size == 0) {
                product = new StaticDimension(0);
                break;
            }
        }
        if (!(product instanceof StaticDimension(var size) && size == 0)) {
            for (int axis = first; axis <= last; axis++) {
                product = DimensionExpressions.multiply(product, source.dimension(axis));
            }
        }
        dimensions[first] = product;
        for (int axis = last + 1; axis < source.rank(); axis++) dimensions[axis - (last - first)] = source.dimension(axis);
        Shape target = Shape.ofDimensions(dimensions);
        return LayerModels.unary(name, input, policy, "Flatten",
                LayerState.metadata("startAxis", startAxis, "endAxis", endAxis), x -> x.reshape(target));
    }

    /**
     * Reorders axes with a complete permutation, without selecting a physical storage layout.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="transformPermute"}
     * @param name stable layer path
     * @param input exact input descriptor, of any dtype
     * @param axes complete non-repeating permutation; negative axes are accepted; defensively copied
     * @param policy model precision/autocast policy
     * @return stateless model with permuted dimensions and unchanged dtype
     */
    public static Model permute(String name, TensorDescriptor input, int[] axes, PrecisionPolicy policy) {
        int[] copied = Objects.requireNonNull(axes, "axes").clone();
        return LayerModels.unary(name, input, policy, "permute", LayerState.metadata("axes", Arrays.toString(copied)),
                x -> x.permute(copied));
    }

    /**
     * Removes one statically known singleton axis.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="transformSqueeze"}
     * @param name stable layer path
     * @param input exact input descriptor, of any dtype
     * @param axis singleton input axis, allowing negative indices
     * @param policy model precision/autocast policy
     * @return stateless model with rank reduced by one and unchanged dtype
     */
    public static Model squeeze(String name, TensorDescriptor input, int axis, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "squeeze", LayerState.metadata("axis", axis), x -> x.squeeze(axis));
    }

    /**
     * Inserts a singleton axis; a scalar can become shape [1].
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="transformExpandDims"}
     * @param name stable layer path
     * @param input exact input descriptor, of any dtype
     * @param axis insertion position in [-rank-1,rank]
     * @param policy model precision/autocast policy
     * @return stateless model with rank increased by one and unchanged dtype
     */
    public static Model expandDims(String name, TensorDescriptor input, int axis, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "expandDims", LayerState.metadata("axis", axis), x -> x.expandDims(axis));
    }

    /**
     * Broadcasts directionally into an exact target shape using the frontend expansion rules.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="transformExpand"}
     * @param name stable layer path
     * @param input exact input descriptor, of any dtype
     * @param shape compatible target shape with at least the input rank
     * @param policy model precision/autocast policy
     * @return stateless model with the target shape and unchanged dtype
     */
    public static Model expand(String name, TensorDescriptor input, Shape shape, PrecisionPolicy policy) {
        Objects.requireNonNull(shape, "shape");
        return LayerModels.unary(name, input, policy, "expand", LayerState.metadata("shape", shape), x -> x.expand(shape));
    }

    /**
     * Repeats complete logical blocks along each axis, rather than repeating individual elements.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="transformTile"}
     * @param name stable layer path
     * @param input exact input descriptor, of any dtype
     * @param repeats positive repeat count per input axis; defensively copied
     * @param policy model precision/autocast policy
     * @return stateless model with frontend-inferred tiled dimensions and unchanged dtype
     */
    public static Model tile(String name, TensorDescriptor input, long[] repeats, PrecisionPolicy policy) {
        long[] copied = Objects.requireNonNull(repeats, "repeats").clone();
        return LayerModels.unary(name, input, policy, "tile", LayerState.metadata("repeats", Arrays.toString(copied)),
                x -> x.tile(copied));
    }

    /**
     * Slices a single axis with explicit half-open bounds and the frontend's slice normalization.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="transformSliceAxis"}
     * @param name stable layer path
     * @param input exact input descriptor, of any dtype
     * @param axis sliced input axis, allowing negative indices
     * @param start inclusive slice bound
     * @param end exclusive slice bound
     * @param step nonzero signed stride
     * @param policy model precision/autocast policy
     * @return stateless model with inferred slice shape and unchanged dtype
     */
    public static Model sliceAxis(String name, TensorDescriptor input, int axis, long start, long end,
                                  long step, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "sliceAxis",
                LayerState.metadata("axis", axis, "start", start, "end", end, "step", step),
                x -> x.sliceAxis(axis, start, end, step));
    }

    /**
     * Adds constant-value padding before and after every axis.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="transformPad"}
     * @param name stable layer path
     * @param input exact input descriptor, of any dtype
     * @param before non-negative padding widths per axis; defensively copied
     * @param after non-negative padding widths per axis; defensively copied
     * @param value exact padding scalar matching the input dtype
     * @param policy model precision/autocast policy
     * @return stateless model with padded dimensions and unchanged dtype
     */
    public static Model pad(String name, TensorDescriptor input, long[] before, long[] after,
                            ScalarValue value, PrecisionPolicy policy) {
        long[] copiedBefore = Objects.requireNonNull(before, "before").clone();
        long[] copiedAfter = Objects.requireNonNull(after, "after").clone();
        Objects.requireNonNull(value, "value");
        return LayerModels.unary(name, input, policy, "pad",
                LayerState.metadata("before", Arrays.toString(copiedBefore), "after", Arrays.toString(copiedAfter), "value", value),
                x -> x.pad(copiedBefore, copiedAfter, value));
    }

    /**
     * Explicitly converts values to the requested logical dtype without changing shape.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="transformCast"}
     * @param name stable layer path
     * @param input exact input descriptor, of any dtype
     * @param targetType target dtype; frontend cast and differentiation rules apply
     * @param policy model precision/autocast policy
     * @return stateless model preserving shape and producing targetType
     */
    public static Model cast(String name, TensorDescriptor input, DataType targetType, PrecisionPolicy policy) {
        Objects.requireNonNull(targetType, "targetType");
        return LayerModels.unary(name, input, policy, "cast", LayerState.metadata("targetType", targetType), x -> x.cast(targetType));
    }
}
