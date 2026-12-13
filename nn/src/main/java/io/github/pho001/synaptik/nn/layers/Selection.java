package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.UnaryStep;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.List;

/**
 * TopK selection with both values and indices as model outputs.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="topK"}
 */
public final class Selection {
    private Selection() {}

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
                UnaryStep.topKAttributes(k, axis), values -> {
                    var result = values.getFirst().topK(k, axis);
                    return List.of(result.values(), result.indices());
                });
    }
}
