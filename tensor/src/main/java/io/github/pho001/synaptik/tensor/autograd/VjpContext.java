package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Gradients;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Objects;

/**
 * Request-local identity substitutions that share primal working recipes across symbolic VJPs.
 * Structured operation bodies remain in their own lexical scope; this is not structural common
 * subexpression elimination and does not merge equal-looking independent producer occurrences.
 *
 * <p>Most consumers use {@link Autograd} and never need this bridge. Advanced capture clients
 * register descriptor-identical equivalent primal recipes with {@link #primal(List, List, List)},
 * carry the resulting {@link #primalBindings()} with a derivative publication, import them through
 * {@link #include(Gradients)}, and apply {@link #bind(Tensor)} to selected expression roots.
 * A fresh context is required for an independent request; instances are mutable and not thread-safe.</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="primalBridge"}
 *
 * @see Gradients#primalBindings()
 */
public final class VjpContext {
    private final IdentityHashMap<Tensor, Tensor> replacements = new IdentityHashMap<>();
    private final IdentityHashMap<Tensor, Gradients.PrimalBinding> canonical = new IdentityHashMap<>();
    private final IdentityHashMap<Tensor, Tensor> bound = new IdentityHashMap<>();
    private final List<Gradients.PrimalBinding> primals = new ArrayList<>();

    /**
     * Registers a single producer occurrence's public outputs and positional working trajectory.
     * Repeated registrations whose first original is identical reuse the first recipe. Public
     * output identities and private-slot counts must agree; equal descriptors alone do not establish
     * that two recipes describe the same occurrence.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="primalBridge"}
     * @see #include(Gradients)
     * @see #bind(Tensor)
     *
     * @param originals ordered canonical public outputs of the primal occurrence, nonempty
     * @param values replacement expressions paired positionally with {@code originals}, with matching descriptors
     * @param shared deterministic private working slots; repeated recipes must preserve slot meaning and descriptors
     * @throws IllegalArgumentException if binding validation fails, output identities disagree,
     *         trajectory arities disagree, or an aliased descriptor differs
     * @throws NullPointerException if a binding list or one of its elements is null
     */
    public void primal(List<Tensor> originals, List<Tensor> values, List<Tensor> shared) {
        var binding = new Gradients.PrimalBinding(originals, values, shared);
        Gradients.PrimalBinding first = canonical.get(binding.originals().getFirst());
        if (first == null) {
            first = binding;
            canonical.put(binding.originals().getFirst(), first);
            primals.add(first);
        } else {
            if (first.originals().size() != binding.originals().size()
                    || first.shared().size() != binding.shared().size())
                throw new IllegalArgumentException("Inconsistent primal trajectory arity");
            for (int i = 0; i < first.originals().size(); i++)
                if (first.originals().get(i) != binding.originals().get(i))
                    throw new IllegalArgumentException("Inconsistent primal output identities");
        }
        for (int i = 0; i < binding.originals().size(); i++) {
            alias(binding.originals().get(i), first.replacements().get(i));
            alias(binding.replacements().get(i), first.replacements().get(i));
        }
        for (int i = 0; i < binding.shared().size(); i++)
            alias(binding.shared().get(i), first.shared().get(i));
        bound.clear();
    }

    /**
     * Imports all explicit primal recipes from an independently prepared derivative result.
     * For example, importing derivatives of two losses sharing one recurrent occurrence allows their
     * subsequent bound publication roots to refer to the same canonical private trajectory.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="primalBridge"}
     * @see #primalBindings()
     *
     * @param gradients immutable derivative publication whose primal recipes enter this context
     * @throws NullPointerException if {@code gradients} is null
     * @throws IllegalArgumentException if an imported recipe conflicts with an existing registration
     */
    public void include(Gradients gradients) {
        for (var primal : gradients.primalBindings())
            primal(primal.originals(), primal.replacements(), primal.shared());
    }

    /**
     * Returns the registered recipes with substitutions applied to replacement and private roots.
     * Registration order is preserved; the resulting list is a snapshot, not the mutable registry.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="primalBridge"}
     * @see #include(Gradients)
     *
     * @return immutable primal bindings suitable for carrying alongside a {@link Gradients} result
     * @throws IllegalArgumentException if resolving registered substitutions discovers a cycle
     */
    public List<Gradients.PrimalBinding> primalBindings() {
        return primals.stream().map(primal -> new Gradients.PrimalBinding(primal.originals(),
                primal.replacements().stream().map(this::bind).toList(),
                primal.shared().stream().map(this::bind).toList())).toList();
    }

    private void alias(Tensor original, Tensor replacement) {
        if (!original.descriptor().equals(replacement.descriptor()))
            throw new IllegalArgumentException("Primal substitution descriptor mismatch");
        if (original != replacement) replacements.put(original, replacement);
    }

    /**
     * Applies registered identity substitutions to an expression DAG without inventing input leaves.
     * Unchanged producers are reused; changed producer inputs reconstruct their canonical sibling
     * outputs through ordinary descriptor inference. Template bodies are not rewritten as outer DAGs.
     * Calling this on an unregistered independent scalar returns that same scalar.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="primalBridge"}
     * @see #primal(List, List, List)
     *
     * @param root symbolic publication or gradient root to rebind in this request's sharing scope
     * @return canonical rebound expression, or {@code root} itself when no rewrite is needed
     * @throws NullPointerException if {@code root} is null
     * @throws IllegalArgumentException if substitution dependencies are cyclic
     */
    public Tensor bind(Tensor root) {
        Objects.requireNonNull(root, "root");
        if (replacements.isEmpty()) return root;
        var pending = new ArrayDeque<Visit>();
        var visiting = new IdentityHashMap<Tensor, Boolean>();
        pending.push(new Visit(root, false));
        while (!pending.isEmpty()) {
            Visit visit = pending.pop();
            Tensor value = visit.value();
            if (bound.containsKey(value)) continue;
            Tensor replacement = replacements.get(value);
            if (!visit.expanded()) {
                if (visiting.put(value, Boolean.TRUE) != null)
                    throw new IllegalArgumentException("Cyclic primal substitution");
                pending.push(new Visit(value, true));
                if (replacement != null) pending.push(new Visit(replacement, false));
                else if (value.provenance().isPresent()) {
                    List<Tensor> inputs = value.provenance().orElseThrow().producer().inputs();
                    for (int i = inputs.size() - 1; i >= 0; i--)
                        pending.push(new Visit(inputs.get(i), false));
                }
                continue;
            }
            visiting.remove(value);
            if (replacement != null) {
                bound.put(value, bound.get(replacement));
            } else if (value.provenance().isEmpty()) {
                bound.put(value, value);
            } else {
                TensorProducer producer = value.provenance().orElseThrow().producer();
                var inputs = new ArrayList<Tensor>(producer.inputs().size());
                boolean changed = false;
                for (Tensor input : producer.inputs()) {
                    Tensor resolved = Objects.requireNonNull(bound.get(input));
                    inputs.add(resolved);
                    changed |= resolved != input;
                }
                TensorProducer rebound = changed ? new TensorProducer(producer.operation(), inputs) : producer;
                for (int i = 0; i < producer.outputs().size(); i++) {
                    Tensor output = producer.output(i);
                    if (!replacements.containsKey(output)) bound.put(output, rebound.output(i));
                }
            }
        }
        return Objects.requireNonNull(bound.get(root));
    }

    private record Visit(Tensor value, boolean expanded) {}
}
