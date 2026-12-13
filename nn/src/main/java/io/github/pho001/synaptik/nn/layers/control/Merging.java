package io.github.pho001.synaptik.nn.layers.control;

import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Cold fork-and-merge composition over a common, complete public input tuple.
 * Every branch runs symbolically in declaration order; this API creates no threads or runtime.
 * Shared state identities are canonicalized, and each branch sees preceding next-state updates.
 *
 * <p>See the branching manual and the initialized example:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BranchCompositionExamples" region="mergingAdd"}
 */
public final class Merging {
    private Merging() {}

    /**
     * One named use of a reusable model in an ordered fork.
     * Reusing a model, or another view retaining its state leaves, shares those identities.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BranchCompositionExamples" region="mergingBranch"}
     * @param name non-null, valid slash-separated state/layer path, distinct within the fork
     * @param model non-null child with the common complete input signature and exactly one output
     */
    public record Branch(String name, Model model) {
        /**
         * Validates the name and model reference; cross-branch descriptors are checked by the factory.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BranchCompositionExamples" region="mergingBranch"}
         * @param name non-null, valid slash-separated state/layer path, distinct within the fork
         * @param model non-null reusable child model; its state and initializers are not copied or evaluated
         * @throws NullPointerException if either argument is null
         * @throws IllegalArgumentException if the name is not a valid state/layer path
         */
        public Branch {
            StateEntry.validateName(Objects.requireNonNull(name, "name"));
            Objects.requireNonNull(model, "model");
        }
    }

    /**
     * Concatenates the single outputs in branch order along an existing axis.
     * Output dtypes and all non-concatenated dimensions must match, as for {@link Tensor#concat}.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BranchCompositionExamples" region="mergingConcat"}
     * @param name valid name for the composite and its inspection/state scope
     * @param axis existing output axis; negative values count from the end
     * @param branches at least two distinctly named children with identical full input descriptors,
     *                 identical precision policies and exactly one output each; copied in declaration order
     * @return immutable one-output model retaining child state identities, cold recipes and frozen selections
     * @throws NullPointerException if a required reference or branch is null
     * @throws IllegalArgumentException if names, boundaries, policies, state or output geometry conflict
     * @throws IndexOutOfBoundsException if the concatenation axis is outside the output rank
     */
    public static Model concat(String name, int axis, List<Branch> branches) {
        return merge(name, axis, branches, Operation.CONCAT);
    }

    /**
     * Stacks the single outputs in branch order along a new axis.
     * All output descriptors must match, as for {@link Tensor#stack}.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BranchCompositionExamples" region="mergingStack"}
     * @param name valid name for the composite and its inspection/state scope
     * @param axis insertion axis in the result rank; negative values count from the end
     * @param branches at least two distinctly named children with identical full input descriptors,
     *                 identical precision policies and exactly one output each; copied in declaration order
     * @return immutable one-output model retaining child state identities, cold recipes and frozen selections
     * @throws NullPointerException if a required reference or branch is null
     * @throws IllegalArgumentException if names, boundaries, policies, state or output descriptors conflict
     * @throws IndexOutOfBoundsException if the insertion axis is outside the supported range
     */
    public static Model stack(String name, int axis, List<Branch> branches) {
        return merge(name, axis, branches, Operation.STACK);
    }

    /**
     * Adds single branch outputs left to right. Exact output descriptors are required: no broadcasting.
     * Gradients from all uses of an input or shared parameter accumulate through ordinary tensor autodiff.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BranchCompositionExamples" region="mergingAdd"}
     * @param name valid name for the composite and its inspection/state scope
     * @param branches at least two distinctly named children with identical full input descriptors,
     *                 identical precision policies and exactly one descriptor-identical output each;
     *                 copied in declaration order
     * @return immutable one-output model retaining child state identities, cold recipes and frozen selections
     * @throws NullPointerException if a required reference or branch is null
     * @throws IllegalArgumentException if names, boundaries, policies, state or output descriptors conflict
     */
    public static Model add(String name, List<Branch> branches) {
        return merge(name, 0, branches, Operation.ADD);
    }

    /**
     * Multiplies single branch outputs left to right. Exact output descriptors are required: no broadcasting.
     * Uses ordinary tensor product-rule autodiff, including all paths to shared inputs and parameters.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BranchCompositionExamples" region="mergingMultiply"}
     * @param name valid name for the composite and its inspection/state scope
     * @param branches at least two distinctly named children with identical full input descriptors,
     *                 identical precision policies and exactly one descriptor-identical output each;
     *                 copied in declaration order
     * @return immutable one-output model retaining child state identities, cold recipes and frozen selections
     * @throws NullPointerException if a required reference or branch is null
     * @throws IllegalArgumentException if names, boundaries, policies, state or output descriptors conflict
     */
    public static Model multiply(String name, List<Branch> branches) {
        return merge(name, 0, branches, Operation.MULTIPLY);
    }

    private enum Operation { CONCAT, STACK, ADD, MULTIPLY }

    private static Model merge(String name, int axis, List<Branch> supplied, Operation operation) {
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        List<Branch> branches = List.copyOf(supplied);
        if (branches.size() < 2) throw new IllegalArgumentException("Merging requires at least two branches");
        Model first = branches.getFirst().model();
        var names = new HashSet<String>();
        // Validate complete boundaries before asking for any sole output descriptor.
        for (Branch branch : branches) {
            Model child = branch.model();
            if (!names.add(branch.name()))
                throw new IllegalArgumentException("Duplicate merge branch: " + branch.name());
            if (!first.inputDescriptors().equals(child.inputDescriptors()))
                throw new IllegalArgumentException("Merge branches must have identical complete input descriptors");
            if (first.precision() != child.precision())
                throw new IllegalArgumentException("Merge branch precision mismatch");
            if (child.outputDescriptors().size() != 1)
                throw new IllegalArgumentException("Merge branches must each have exactly one output");
        }
        if (operation == Operation.ADD || operation == Operation.MULTIPLY) {
            for (Branch branch : branches)
                if (!first.outputDescriptor().equals(branch.model().outputDescriptor()))
                    throw new IllegalArgumentException("Add/multiply merge outputs must have exactly equal descriptors");
        }
        var state = new LayerState(first.precision());
        for (Branch branch : branches) state.add(name + "/" + branch.name() + "/", branch.model());
        Model model = state.model(first.inputDescriptors(), (inputs, values, mode) -> {
            var updates = new LinkedHashMap<String, Tensor>();
            Tensor[] outputs = new Tensor[branches.size()];
            for (int i = 0; i < branches.size(); i++)
                outputs[i] = state.forward(branches.get(i).model(), inputs, values, mode, updates).output();
            Tensor output;
            if (operation == Operation.CONCAT) output = Tensor.concat(axis, outputs);
            else if (operation == Operation.STACK) output = Tensor.stack(axis, outputs);
            else {
                output = outputs[0];
                for (int i = 1; i < outputs.length; i++)
                    output = operation == Operation.ADD ? output.add(outputs[i]) : output.mul(outputs[i]);
            }
            return new ForwardResult(List.of(output), updates);
        });
        var rows = new ArrayList<LayerInfo>();
        var children = new ArrayList<ModelStructure>();
        for (int i = 0; i < branches.size(); i++) {
            Branch branch = branches.get(i);
            Model child = branch.model();
            String scope = name + "/" + branch.name();
            Map<String, String> canonical = state.names(child);
            ModelStructure rebased = child.structure().rebase(scope + "/", canonical);
            LayerInfo boundary = new LayerInfo(scope, "Branch", child.inputDescriptors(), child.outputDescriptors(),
                    child.schema().entries().stream().map(entry -> canonical.get(entry.name())).toList());
            children.add(new ModelStructure(boundary, List.of(rebased),
                    LayerState.metadata("name", branch.name(), "order", i)));
            for (LayerInfo row : child.layers())
                rows.add(new LayerInfo(scope + "/" + row.name(), row.kind(), row.inputs(), row.outputs(),
                        row.stateNames().stream().map(canonical::get).toList()));
        }
        Map<String, String> attributes = operation == Operation.CONCAT || operation == Operation.STACK
                ? LayerState.metadata("operation", operation.name(), "axis", axis)
                : LayerState.metadata("operation", operation.name());
        LayerInfo merge = new LayerInfo(name + "/merge", operation.name(),
                branches.stream().map(branch -> branch.model().outputDescriptor()).toList(),
                model.outputDescriptors(), List.of());
        rows.add(merge);
        children.add(new ModelStructure(merge, List.of(), attributes));
        LayerInfo boundary = new LayerInfo(name, "Merging", model.inputDescriptors(), model.outputDescriptors(),
                model.schema().entries().stream().map(StateEntry::name).toList());
        return model.withInspection(rows, new ModelStructure(boundary, children, attributes));
    }
}
