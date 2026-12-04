package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Map;
import java.util.Objects;

/**
 * Stateless constant sources with an explicit reference input boundary, never a hidden input.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="constantFull"}
 */
public final class Constants {
    private Constants() {}

    /**
     * Produces a typed fill constant, ignoring the reference input's values, shape and dtype.
     * The explicit reference boundary permits composition with ordinary one-input Models.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="constantFull"}
     * @param name stable layer path
     * @param input exact descriptor of the required but ignored reference input
     * @param shape exact output shape, including scalar, empty or symbolic shapes
     * @param value exact typed fill scalar; determines the output dtype independently of input
     * @param policy model precision/autocast policy
     * @return stateless one-input model producing the fill constant
     */
    public static Model full(String name, TensorDescriptor input, Shape shape, ScalarValue value, PrecisionPolicy policy) {
        Objects.requireNonNull(shape, "shape");
        Objects.requireNonNull(value, "value");
        return LayerModels.unary(name, input, policy, "full", LayerState.metadata("shape", shape, "value", value),
                ignored -> Tensor.full(shape, value));
    }

    /**
     * Produces exact zeros with the reference descriptor, without depending on reference values.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="constantZerosLike"}
     * @param name stable layer path
     * @param input exact reference shape and dtype, including scalar, empty or symbolic shapes
     * @param policy model precision/autocast policy
     * @return stateless one-input model producing zeros of the reference shape and dtype
     */
    public static Model zerosLike(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "zerosLike", Map.of(), CreationOps::zerosLike);
    }

    /**
     * Produces exact ones with the reference descriptor, without depending on reference values.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="constantOnesLike"}
     * @param name stable layer path
     * @param input exact reference shape and dtype, including scalar, empty or symbolic shapes
     * @param policy model precision/autocast policy
     * @return stateless one-input model producing ones of the reference shape and dtype
     */
    public static Model onesLike(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "onesLike", Map.of(), CreationOps::onesLike);
    }

    /**
     * Produces coordinate indices along one output axis, ignoring the explicit reference input.
     * All ordinary frontend iota dtype, rank and axis admission rules apply.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="constantIota"}
     * @param name stable layer path
     * @param input exact descriptor of the required but ignored reference input
     * @param shape exact output shape; must have a valid coordinate axis
     * @param axis output coordinate axis; negative indices count from the final axis
     * @param type output coordinate dtype admitted by the frontend
     * @param policy model precision/autocast policy
     * @return stateless one-input model producing the coordinate tensor
     */
    public static Model iota(String name, TensorDescriptor input, Shape shape, int axis, DataType type, PrecisionPolicy policy) {
        Objects.requireNonNull(shape, "shape");
        Objects.requireNonNull(type, "type");
        return LayerModels.unary(name, input, policy, "iota",
                LayerState.metadata("shape", shape, "axis", axis, "type", type), ignored -> Tensor.iota(shape, axis, type));
    }
}
