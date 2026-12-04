package io.github.pho001.synaptik.tensor;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Set;

/**
 * An immutable, closed symbolic function used by structured control flow.
 * Formals are distinct input leaves. Every other leaf must be passed explicitly;
 * constants are ordinary zero-input operations. No values are evaluated here.
 * Each distinct body template must own separate formal leaves and local expressions,
 * even when another branch or loop body has an identical signature.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportFunctionBody"}
 *
 */
public final class FunctionBody {
    private final List<Tensor> formals;
    private final List<Tensor> outputs;
    private final List<Tensor> retainedValues;
    private final List<Tensor> localValues;
    private final List<TensorProducer> producers;
    private final List<TensorDescriptor> inputDescriptors;
    private final List<TensorDescriptor> outputDescriptors;

    /**
     * Closes a DAG over explicit positional inputs and retains local AD values.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportFunctionBody"}
     *
     * @param formals distinct input leaves in call-operand order
     * @param outputs nonempty ordered result roots
     * @throws NullPointerException if a list or element is null
     * @throws IllegalArgumentException if the DAG is not closed or scopes overlap
     */
    public FunctionBody(List<Tensor> formals, List<Tensor> outputs) {
        this(formals, outputs, true);
    }

    /**
     * A closed branch that rematerializes intermediates during AD instead of publishing
     * residual ports. Generated reverse branches use this to avoid recursively retaining
     * every intermediate of all preceding derivatives.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportFunctionBody"}
     *
     * @param formals distinct explicit input leaves in operand order
     * @param outputs nonempty ordered result expressions
     * @return closed body without published retained-value ports
     * @throws IllegalArgumentException if the DAG is not closed over valid formals
     * @throws NullPointerException if a list or element is null
     */
    public static FunctionBody recomputing(List<Tensor> formals, List<Tensor> outputs) {
        return new FunctionBody(formals, outputs, false);
    }

    private FunctionBody(List<Tensor> formals, List<Tensor> outputs, boolean retain) {
        this.formals = List.copyOf(formals);
        this.outputs = List.copyOf(outputs);
        if (this.outputs.isEmpty()) {
            throw new IllegalArgumentException("function body requires at least one output");
        }
        Set<Tensor> declarations = identitySet();
        for (Tensor formal : this.formals) {
            if (formal.provenance().isPresent() || !declarations.add(formal)) {
                throw new IllegalArgumentException("function formals must be distinct input leaves");
            }
        }
        var ordered = new ArrayList<TensorProducer>();
        var retained = new ArrayList<Tensor>();
        Set<TensorProducer> visited = identitySet();
        var pending = new ArrayDeque<Visit>();
        for (Tensor root : this.outputs) {
            pending.addLast(new Visit(root, false));
            while (!pending.isEmpty()) {
                Visit visit = pending.removeLast();
                Tensor value = visit.value();
                if (declarations.contains(value)) {
                    continue;
                }
                TensorProvenance provenance = value.provenance().orElseThrow(
                        () -> new IllegalArgumentException("undeclared function body leaf"));
                TensorProducer producer = provenance.producer();
                if (producer.output(provenance.outputIndex()) != value) {
                    throw new IllegalArgumentException("noncanonical function body value");
                }
                if (visit.complete()) {
                    ordered.add(producer);
                    retained.addAll(producer.outputs());
                } else if (visited.add(producer)) {
                    pending.addLast(new Visit(value, true));
                    for (int i = producer.inputs().size() - 1; i >= 0; i--) {
                        pending.addLast(new Visit(producer.inputs().get(i), false));
                    }
                }
            }
        }
        this.producers = List.copyOf(ordered);
        this.localValues = List.copyOf(retained);
        this.retainedValues = retain ? localValues : List.of();
        this.inputDescriptors = this.formals.stream().map(Tensor::descriptor).toList();
        this.outputDescriptors = this.outputs.stream().map(Tensor::descriptor).toList();
        StructuredScopes.validateBody(this);
    }

    /**
     * {@return immutable positional input leaves}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportFunctionBody"}
     */
    public List<Tensor> formals() { return formals; }
    /**
     * {@return immutable ordered semantic result roots}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportFunctionBody"}
     */
    public List<Tensor> outputs() { return outputs; }
    /**
     * {@return local values retained for AD, or empty for a recomputing body}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportFunctionBody"}
     */
    public List<Tensor> retainedValues() { return retainedValues; }
    List<Tensor> localValues() { return localValues; }
    /**
     * {@return immutable dependency-ordered producer occurrences}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportFunctionBody"}
     */
    public List<TensorProducer> producers() { return producers; }
    /**
     * {@return logical descriptors in formal-input order}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportFunctionBody"}
     */
    public List<TensorDescriptor> inputDescriptors() { return inputDescriptors; }
    /**
     * {@return logical descriptors in result order}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportFunctionBody"}
     */
    public List<TensorDescriptor> outputDescriptors() { return outputDescriptors; }

    private static <T> Set<T> identitySet() {
        return Collections.newSetFromMap(new IdentityHashMap<>());
    }

    private record Visit(Tensor value, boolean complete) {}
}
