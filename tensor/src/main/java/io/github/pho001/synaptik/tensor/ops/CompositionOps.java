package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * Ordered tensor composition; repeated inputs retain their separate argument positions.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConcat"}
 */
public final class CompositionOps {
    private CompositionOps() {}

    /**
     * Joins inputs along an existing axis; all other dimensions and input dtypes must match.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConcat"}
     * @param axis selected axis; negative values count from the end
     * @param inputs ordered non-null operands; repeated tensor identities retain separate positions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor concat(int axis, Tensor... inputs) {
        return new TensorProducer(new IndexOperation.Concat(axis), snapshot("concat", inputs)).output(0);
    }

    /**
     * Inserts a new axis containing the inputs in argument order; input shapes and dtypes must match.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opStack"}
     * @param axis selected axis; negative values count from the end
     * @param inputs ordered non-null operands; repeated tensor identities retain separate positions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor stack(int axis, Tensor... inputs) {
        return new TensorProducer(new IndexOperation.Stack(axis), snapshot("stack", inputs)).output(0);
    }

    /**
     * Removes an axis and returns its slices in ascending index order. The selected extent must be static and fit an int; a zero extent returns an empty immutable list.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnstack"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @return immutable ordered output expressions
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static List<Tensor> unstack(Tensor input, int axis) {
        Objects.requireNonNull(input, "input");
        var shape = input.descriptor().shape();
        long normalized = axis < 0 ? (long) axis + shape.rank() : axis;
        if (normalized < 0 || normalized >= shape.rank()) throw new IndexOutOfBoundsException("unstack axis " + axis + " is outside shape rank " + shape.rank());
        int selected = (int) normalized;
        if (!(shape.dimension(selected) instanceof StaticDimension s)) throw new IllegalArgumentException("unstack axis " + selected + " must have a statically known dimension");
        if (s.size() > Integer.MAX_VALUE) throw new IllegalArgumentException("unstack axis " + selected + " size " + s.size() + " exceeds maximum result count " + Integer.MAX_VALUE);
        if (s.size() == 0) return List.of();
        var outputs = new ArrayList<Tensor>((int) s.size());
        for (int i = 0; i < s.size(); i++) outputs.add(IndexOps.select(input, selected, i));
        return List.copyOf(outputs);
    }

    private static List<Tensor> snapshot(String name, Tensor[] inputs) {
        Objects.requireNonNull(inputs, "inputs");
        if (inputs.length == 0) throw new IllegalArgumentException(name + " requires at least one input");
        Tensor[] copy = inputs.clone();
        for (int i = 0; i < copy.length; i++) Objects.requireNonNull(copy[i], "inputs[" + i + "]");
        return List.copyOf(Arrays.asList(copy));
    }
}
