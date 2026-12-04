package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.state.StateEntry;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.function.Consumer;

/**
 * Caller-coordinated open fork over one activation; a merge returns the owning ModelBuilder.
 * Configured branches inherit the final outer precision, initialization defaults and named seed.
 * A fork executes all branches symbolically; it is not a conditional or Java thread scheduler.
 * Completed fork recipes are immutable snapshots; do not retain branch callback builders.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentFork"}
 */
public final class BranchBuilder {
    private final ModelBuilder owner;
    private final String name;
    private final List<Branch> branches = new ArrayList<>();
    private final Set<String> names = new HashSet<>();
    private boolean closed;

    BranchBuilder(ModelBuilder owner, String name) {
        this.owner = owner;
        this.name = name;
    }

    /**
     * Adds a fresh branch recipe; its pure callback runs once per outer build, not on each forward.
     * The callback receives the common activation descriptor and may append nested forks.
     * @param name distinct slash-separated branch name, scoped beneath the fork
     * @param configure pure branch configuration; must finish with one output and no unresolved fork
     * @return this open fork, in declaration order
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="branchConfigured"}
     */
    public BranchBuilder branch(String name, Consumer<ModelBuilder> configure) {
        Objects.requireNonNull(configure, "configure");
        reserve(name);
        branches.add(new Configured(name, configure));
        return this;
    }

    /**
     * Adds an existing one-input/one-output child; reusing a child shares its state identities.
     * Shared next-state values feed subsequent branches in declaration order.
     * @param name distinct slash-separated branch name, scoped beneath the fork
     * @param model reusable child with the exact common activation descriptor and outer precision
     * @return this open fork, in declaration order
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="branchExisting"}
     */
    public BranchBuilder branch(String name, Model model) {
        Objects.requireNonNull(model, "model");
        reserve(name);
        branches.add(new Existing(name, model));
        return this;
    }

    /**
     * Concatenates branch results along an existing axis; non-concatenated extents and dtype must match.
     * @param axis existing output axis, negative values counted from the end
     * @return the owning sequential builder after closing this fork
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentFork"}
     */
    public ModelBuilder concat(int axis) { return finish(Merge.CONCAT, axis); }

    /**
     * Sums branch results with exactly equal descriptors; broadcasting is intentionally rejected.
     * @return the owning sequential builder after closing this fork
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="branchAdd"}
     */
    public ModelBuilder add() { return finish(Merge.ADD, 0); }

    /**
     * Multiplies branch results with exactly equal descriptors; broadcasting is intentionally rejected.
     * @return the owning sequential builder after closing this fork
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="branchMultiply"}
     */
    public ModelBuilder multiply() { return finish(Merge.MULTIPLY, 0); }

    /**
     * Inserts an axis enumerating identically shaped, same-dtype branch results in declaration order.
     * @param axis new output axis, negative values counted relative to the resulting rank
     * @return the owning sequential builder after closing this fork
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="branchStack"}
     */
    public ModelBuilder stack(int axis) { return finish(Merge.STACK, axis); }

    private void reserve(String name) {
        requireOpen();
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        if (!names.add(name)) throw new IllegalArgumentException("Duplicate branch name: " + name);
    }

    private ModelBuilder finish(Merge merge, int axis) {
        requireOpen();
        if (branches.size() < 2) throw new IllegalStateException("A fork requires at least two branches");
        ModelBuilder result = owner.finishFork(this, name, List.copyOf(branches), merge, axis);
        closed = true;
        return result;
    }

    private void requireOpen() {
        if (closed) throw new IllegalStateException("Fork is already closed");
    }

    enum Merge { CONCAT, STACK, ADD, MULTIPLY }

    sealed interface Branch permits Configured, Existing { String name(); }
    record Configured(String name, Consumer<ModelBuilder> configure) implements Branch {}
    record Existing(String name, Model model) implements Branch {}
}
