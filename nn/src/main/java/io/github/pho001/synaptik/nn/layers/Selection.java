package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.List;

/**
 * Stateless indexing boundaries; index tensors are explicit model inputs, never captured leaves.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="gather"}
 */
public final class Selection {
    private Selection() {}

    /**
     * Selects a coordinate and removes its axis; floating gradients scatter back to that coordinate.
     * Dtype and shape admission follow the corresponding {@link Tensor} operation.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="select"}
     * @param name layer inspection name
     * @param input complete input descriptor
     * @param axis selected axis, negative from the end
     * @param index selected coordinate, negative from the end
     * @param policy model precision/autocast policy
     * @return one-output stateless model
     */
    public static Model select(String name, TensorDescriptor input, int axis, long index, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "select",
                LayerState.metadata("axis", axis, "index", index), value -> value.select(axis, index));
    }

    /**
     * Appends a class axis of BOOL indicators to INT32/INT64 indices; no discrete gradient.
     * Dtype and shape admission follow the corresponding {@link Tensor} operation.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="oneHot"}
     * @param name layer inspection name
     * @param input complete input descriptor
     * @param depth positive class-axis extent
     * @param policy model precision/autocast policy
     * @return one-output stateless model
     */
    public static Model oneHot(String name, TensorDescriptor input, long depth, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "oneHot",
                LayerState.metadata("depth", depth), value -> value.oneHot(depth));
    }

    /**
     * Returns INT64 maximum indices, choosing the first tie; empty axes are rejected and indices are not differentiable.
     * Dtype and shape admission follow the corresponding {@link Tensor} operation.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="argMax"}
     * @param name layer inspection name
     * @param input complete input descriptor
     * @param axis selected axis, negative from the end
     * @param keepDimensions whether the selected axis remains singleton
     * @param policy model precision/autocast policy
     * @return one-output stateless model
     */
    public static Model argMax(String name, TensorDescriptor input, int axis, boolean keepDimensions, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "argMax",
                LayerState.metadata("axis", axis, "keepDimensions", keepDimensions), value -> value.argMax(axis, keepDimensions));
    }

    /**
     * Returns INT64 minimum indices, choosing the first tie; empty axes are rejected and indices are not differentiable.
     * Dtype and shape admission follow the corresponding {@link Tensor} operation.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="argMin"}
     * @param name layer inspection name
     * @param input complete input descriptor
     * @param axis selected axis, negative from the end
     * @param keepDimensions whether the selected axis remains singleton
     * @param policy model precision/autocast policy
     * @return one-output stateless model
     */
    public static Model argMin(String name, TensorDescriptor input, int axis, boolean keepDimensions, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "argMin",
                LayerState.metadata("axis", axis, "keepDimensions", keepDimensions), value -> value.argMin(axis, keepDimensions));
    }

    /**
     * Replaces the selected axis by the entire indices shape. Runtime input order is [data, indices].
     * Data dtype is retained; gradients accumulate at repeated floating data coordinates, never at integer indices.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="gather"}
     * @param name layer inspection name
     * @param input complete data descriptor
     * @param indices complete INT32 or INT64 runtime index descriptor; values are not read at construction
     * @param axis selected data axis, negative from the end
     * @param policy model precision/autocast policy
     * @return one-output stateless model with two explicit runtime inputs
     */
    public static Model gather(String name, TensorDescriptor input, TensorDescriptor indices,
                               int axis, PrecisionPolicy policy) {
        return LayerModels.create(name, List.of(input, indices), policy, "gather",
                LayerState.metadata("axis", axis),
                values -> List.of(values.get(0).gather(values.get(1), axis)));
    }

    /**
     * Returns the indices shape; indices have data rank and nonselected extents no larger than the data extents.
     * Runtime input order is [data, indices].
     * Data dtype is retained; gradients accumulate at repeated floating data coordinates, never at integer indices.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="gatherElements"}
     * @param name layer inspection name
     * @param input complete data descriptor
     * @param indices complete INT32 or INT64 runtime index descriptor; values are not read at construction
     * @param axis selected data axis, negative from the end
     * @param policy model precision/autocast policy
     * @return one-output stateless model with two explicit runtime inputs
     */
    public static Model gatherElements(String name, TensorDescriptor input, TensorDescriptor indices,
                               int axis, PrecisionPolicy policy) {
        return LayerModels.create(name, List.of(input, indices), policy, "gatherElements",
                LayerState.metadata("axis", axis),
                values -> List.of(values.get(0).gatherElements(values.get(1), axis)));
    }

    /**
     * Returns indices prefix plus unindexed data suffix, including shared batch dimensions once. Runtime input order is [data, indices].
     * Data dtype is retained; gradients accumulate at repeated floating data coordinates, never at integer indices.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="gatherNd"}
     * @param name layer inspection name
     * @param input complete data descriptor
     * @param indices complete INT32 or INT64 runtime index descriptor; values are not read at construction
     * @param batchDimensions number of shared leading data/index batch axes
     * @param policy model precision/autocast policy
     * @return one-output stateless model with two explicit runtime inputs
     */
    public static Model gatherNd(String name, TensorDescriptor input, TensorDescriptor indices,
                               int batchDimensions, PrecisionPolicy policy) {
        return LayerModels.create(name, List.of(input, indices), policy, "gatherNd",
                LayerState.metadata("batchDimensions", batchDimensions),
                values -> List.of(values.get(0).gatherNd(values.get(1), batchDimensions)));
    }

    /**
     * Selects largest values in sorted order, preserving BOTH values and original INT64 indices.
     * Both output shapes replace the selected extent with k. Only the floating values output carries gradients.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="topK"}
     * @param name layer inspection name
     * @param input complete numeric data descriptor
     * @param k selected count, from zero through the selected extent
     * @param axis selected axis, negative from the end
     * @param policy model precision/autocast policy
     * @return two-output model, ordered [values, indices], not a unary values-only adapter
     */
    public static Model topK(String name, TensorDescriptor input, long k, int axis, PrecisionPolicy policy) {
        return LayerModels.create(name, List.of(input), policy, "topK",
                LayerState.metadata("axis", axis, "k", k), values -> {
                    var result = values.getFirst().topK(k, axis);
                    return List.of(result.values(), result.indices());
                });
    }
}
