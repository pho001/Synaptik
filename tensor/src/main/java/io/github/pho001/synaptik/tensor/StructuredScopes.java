package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.operation.StructuredOperation;

import java.util.ArrayDeque;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Collective lexical validation without mutable owners or a global template registry.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
 */
public final class StructuredScopes {
    private StructuredScopes() {}

    /**
     * Checks that structured-template formals and local values do not escape lexical ownership.
     * This traverses symbolic dependencies only and does not execute a branch or loop.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
     *
     * @param roots expression roots to validate collectively
     * @throws NullPointerException if roots or an element is null
     * @throws IllegalArgumentException if a body-local value is shared across incompatible scopes
     */
    public static void validate(List<Tensor> roots) {
        validate(List.copyOf(roots), null, false);
    }

    /**
     * Checks lexical ownership for the static-shape AD dispatcher. Runtime AD checks lexical
     * ownership with {@link #validate(List)} and admits individual runtime regions separately.
     * @param roots outputs of the computation to differentiate
     * @throws UnsupportedOperationException if a runtime conditional or loop reaches static-shape AD
     */
    public static void validateForAutograd(List<Tensor> roots) {
        validate(List.copyOf(roots), null, true);
    }

    static void validateBody(FunctionBody body) {
        validate(body.outputs(), body, false);
    }

    static void validateBody(ScanBody body) {
        var roots = new java.util.ArrayList<>(body.nextCarry());
        roots.addAll(body.emissions());
        validate(roots, body, false);
    }

    private static void validate(List<Tensor> roots, Object rootScope, boolean differentiating) {
        Object outer = rootScope == null ? StructuredScopes.class : rootScope;
        var owners = new IdentityHashMap<Tensor, Object>();
        var uses = new IdentityHashMap<Tensor, Object>();
        var visited = new IdentityHashMap<Object, Set<TensorProducer>>();
        Set<Object> templates = identitySet();
        var pending = new ArrayDeque<Use>();
        if (rootScope != null) register(rootScope, owners, templates, pending);
        for (Tensor root : roots) pending.addLast(new Use(root, outer));
        while (!pending.isEmpty()) {
            Use use = pending.removeLast();
            markUse(use.value(), use.scope(), uses);
            TensorProvenance provenance = (differentiating ? use.value().provenance()
                    : use.value().graphProvenance()).orElse(null);
            if (provenance == null) continue;
            TensorProducer producer = provenance.producer();
            if (!visited.computeIfAbsent(use.scope(), ignored -> identitySet()).add(producer)) continue;
            for (Tensor output : producer.outputs()) {
                markUse(output, use.scope(), uses);
            }
            for (Tensor input : producer.inputs()) pending.addLast(new Use(input, use.scope()));
            switch (producer.operation()) {
                case StructuredOperation.Scan scan -> register(scan.body(), owners, templates, pending);
                case StructuredOperation.If conditional -> {
                    register(conditional.whenTrue(), owners, templates, pending);
                    register(conditional.whenFalse(), owners, templates, pending);
                }
                case StructuredOperation.While loop -> {
                    register(loop.condition(), owners, templates, pending);
                    register(loop.body(), owners, templates, pending);
                }
                case StructuredOperation.RuntimeIf conditional -> {
                    if (differentiating) throw inferenceOnly(producer);
                    register(conditional.whenTrue(), owners, templates, pending);
                    register(conditional.whenFalse(), owners, templates, pending);
                }
                case StructuredOperation.RuntimeLoop loop -> {
                    if (differentiating) throw inferenceOnly(producer);
                    register(loop.body(), owners, templates, pending);
                }
                default -> { }
            }
        }
        for (Map.Entry<Tensor, Object> entry : uses.entrySet()) {
            Object owner = owners.get(entry.getKey());
            if (owner != null && entry.getValue() != owner) {
                throw new IllegalArgumentException("structured body value escapes its lexical scope");
            }
        }
    }

    private static UnsupportedOperationException inferenceOnly(TensorProducer producer) {
        return new UnsupportedOperationException(producer.operation().getClass().getSimpleName()
                + " is inference-only and cannot be differentiated");
    }

    private static void markUse(Tensor value, Object scope, IdentityHashMap<Tensor, Object> uses) {
        Object previous = uses.putIfAbsent(value, scope);
        if (previous != null && previous != scope) uses.put(value, MultipleScopes.INSTANCE);
    }

    private enum MultipleScopes { INSTANCE }

    private static void register(Object template, IdentityHashMap<Tensor, Object> owners,
            Set<Object> templates, ArrayDeque<Use> pending) {
        if (!templates.add(template)) return;
        List<Tensor> formals;
        List<Tensor> retained;
        if (template instanceof FunctionBody body) {
            formals = body.formals();
            retained = body.localValues();
            for (Tensor root : body.outputs()) pending.addLast(new Use(root, body));
        } else {
            ScanBody body = (ScanBody) template;
            formals = body.formals();
            if (body.hasCompleteHistory()) retained = body.retainedValues();
            else {
                for (var producer : body.producers())
                    for (Tensor value : producer.outputs()) own(value, body, owners, pending);
                retained = List.of();
            }
            for (Tensor root : body.nextCarry()) pending.addLast(new Use(root, body));
            for (Tensor root : body.emissions()) pending.addLast(new Use(root, body));
        }
        for (Tensor value : formals) own(value, template, owners, pending);
        for (Tensor value : retained) own(value, template, owners, pending);
    }

    private static void own(Tensor value, Object owner, IdentityHashMap<Tensor, Object> owners,
            ArrayDeque<Use> pending) {
        Object previous = owners.putIfAbsent(value, owner);
        if (previous != null && previous != owner) {
            throw new IllegalArgumentException("value shared across structured body templates");
        }
        pending.addLast(new Use(value, owner));
    }

    private static <T> Set<T> identitySet() {
        return Collections.newSetFromMap(new IdentityHashMap<>());
    }

    private record Use(Tensor value, Object scope) {}
}
