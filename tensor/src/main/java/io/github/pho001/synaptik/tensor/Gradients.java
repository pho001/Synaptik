package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;

import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.Map;
import java.util.List;
import java.util.Objects;

/**
 * Immutable symbolic derivatives of one floating output, indexed by Tensor identity.
 * Retains the output and derivative roots for subsequent graph capture. Values are ordinary lazy
 * tensors; constructing or querying this result does not evaluate elements or update tensors.
 * <pre>{@code
 * var x = Tensor.scalar(io.github.pho001.synaptik.tensor.dtype.ScalarValue.float32(3));
 * var loss = x.mul(x); // Lazy FLOAT32 scalar, mathematical value 9.
 * Gradients gradients = loss.backward();
 * Tensor dx = gradients.get(x); // Lazy FLOAT32 scalar, mathematical value 6.
 * }</pre>
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportGradients"}
 *
 * @see Tensor#backward()
 */
public final class Gradients {
    private final Tensor output;
    private final Map<Tensor, Tensor> derivatives;
    private final List<PrimalBinding> primalBindings;

    /**
     * Positional private values of one primal recipe.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportGradients"}
     *
     * @param originals public primal outputs whose identities remain stable
     * @param replacements descriptor-identical private outputs in matching order
     * @param shared private expressions shared by the recipe
     */
    public record PrimalBinding(List<Tensor> originals, List<Tensor> replacements, List<Tensor> shared) {
        /**
         * Snapshots positional recipe bindings.
         * <p>Initialized call forms:</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportGradients"}
         *
         * @param originals nonempty public output identities
         * @param replacements same-length descriptor-identical replacements
         * @param shared additional private shared expressions
         * @throws NullPointerException if a list or element is null
         * @throws IllegalArgumentException if arities or paired descriptors differ
         */
        public PrimalBinding {
            originals = List.copyOf(originals);
            replacements = List.copyOf(replacements);
            shared = List.copyOf(shared);
            if (originals.isEmpty() || originals.size() != replacements.size())
                throw new IllegalArgumentException("Primal output arity mismatch");
            for (int i = 0; i < originals.size(); i++)
                if (!originals.get(i).descriptor().equals(replacements.get(i).descriptor()))
                    throw new IllegalArgumentException("Primal output descriptor mismatch");
        }
    }

    /**
     * Snapshots derivative bindings, including the output's seed.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportGradients"}
     *
     * @param output non-null floating output whose derivatives were constructed
     * @param derivatives non-null identity bindings with no null keys or values; each target must
     *                    be floating and its derivative must have the same descriptor
     * @throws NullPointerException if an argument, target or derivative is null
     * @throws IllegalArgumentException if the output or a target is not
     *                                  floating, descriptors differ, or the output binding is absent
     */
    public Gradients(Tensor output, Map<Tensor, Tensor> derivatives) {
        this(output, derivatives, List.of());
    }

    /**
     * Snapshots derivatives and request-local primal recipes for shared capture.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportGradients"}
     *
     * @param output floating differentiation root
     * @param derivatives identity bindings including output with matching floating descriptors
     * @param primalBindings capture recipes to snapshot
     * @throws NullPointerException if an argument, binding, target or derivative is null
     * @throws IllegalArgumentException if the output or a target is nonfloating,
     * descriptors differ, or the output binding is absent
     */
    public Gradients(Tensor output, Map<Tensor, Tensor> derivatives, List<PrimalBinding> primalBindings) {
        this.output = Objects.requireNonNull(output, "output");
        Objects.requireNonNull(derivatives, "derivatives");
        requireFloating(output);
        var snapshot = new IdentityHashMap<Tensor, Tensor>();
        derivatives.forEach((target, derivative) -> {
            Objects.requireNonNull(target, "target");
            Objects.requireNonNull(derivative, "derivative");
            requireFloating(target);
            if (!target.descriptor().equals(derivative.descriptor())) {
                throw new IllegalArgumentException("Gradient descriptor must match its target: target="
                        + target.descriptor() + ", gradient=" + derivative.descriptor());
            }
            snapshot.put(target, derivative);
        });
        if (!snapshot.containsKey(output)) {
            throw new IllegalArgumentException("Gradient bindings must include the output seed");
        }
        this.derivatives = Collections.unmodifiableMap(snapshot);
        this.primalBindings = List.copyOf(primalBindings);
    }

    /**
     * Returns the original differentiation root, independently of derivative dependencies.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportGradients"}
     *
     * @return the exact floating scalar output passed to backward
     */
    public Tensor output() {
        return output;
    }

    /**
     * Retrieves a constructed derivative without repeating differentiation.
     * Targets disconnected from the output or separated by a discrete cast receive a fresh
     * typed zero. Such queries do not add bindings to this immutable result.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportGradients"}
     *
     * @param target non-null floating tensor of any rank, including an intermediate value
     * @return the retained derivative, or a fresh zero with the target's descriptor
     * @throws NullPointerException if target is null
     * @throws IllegalArgumentException if target is not floating
     */
    public Tensor get(Tensor target) {
        Objects.requireNonNull(target, "target");
        requireFloating(target);
        Tensor derivative = derivatives.get(target);
        if (derivative != null) return derivative;
        return target.descriptor().shape().isRanked() ? CreationOps.zerosLike(target)
                : RuntimeShapeOps.full(RuntimeShapeOps.shape(target), ScalarValue.zero(target.descriptor().dataType()),
                        target.descriptor().shape());
    }

    /**
     * Exposes the retained target-to-derivative bindings for selection and future graph capture.
     * Includes the output seed and differentiably reached floating intermediates and inputs;
     * floating values behind discrete boundaries and disconnected targets are absent.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportGradients"}
     *
     * @return an unmodifiable map using Tensor identity, with unspecified iteration order
     */
    public Map<Tensor, Tensor> asMap() {
        return derivatives;
    }

    /**
     * Exposes recipes without changing public derivative keys or output identity.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportGradients"}
     *
     * @return immutable request-local recipe list
     */
    public List<PrimalBinding> primalBindings() {
        return primalBindings;
    }

    private static void requireFloating(Tensor tensor) {
        if (!tensor.descriptor().dataType().isFloating()) {
            throw new IllegalArgumentException("Gradient target must be floating: " + tensor.descriptor());
        }
    }
}
