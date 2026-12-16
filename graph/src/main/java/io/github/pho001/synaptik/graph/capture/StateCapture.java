package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.trace.TraceContext;

import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import java.util.function.Consumer;

/**
 * Resolves explicit named state into graph-local boundary metadata, then delegates
 * differentiation and capture to {@link GraphCapture} once. Roles do not request
 * gradients or reorder inputs. State inputs must be distinct explicitly declared
 * leaves. Updates append logical roles in schema order and can share physical
 * values; omitted updates retain previous state. No state mutation is executed here.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="stateCapture"}
 * @see CaptureRequest#withInputs(java.util.List)
 * @see StatefulGraph
 */
public final class StateCapture {
    private StateCapture() {}

    /**
     * Captures named state boundaries with diagnostics disabled.
     * Equivalent to the explicit-context overload with {@link TraceContext#disabled()}.
     * State bindings index the declared inputs and forward outputs, not gradient
     * publications. Original forward outputs remain an unchanged prefix; update roles
     * are appended in schema order. An omitted update has no output
     * index and means retain the previous state.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="stateCapture"}
     * @param request publications with a complete explicit input declaration
     * @param schema canonical state names and descriptors
     * @param stateInputs exact name-to-leaf coverage of schema entries
     * @param updates optional update per schema name; unknown names are rejected
     * @return captured graph with schema-ordered state bindings and original output prefix
     * @throws IllegalArgumentException if declarations, coverage, identities or descriptors are invalid
     * @throws NullPointerException if a required argument or named state/update tensor is null
     * @see #capture(CaptureRequest, StateSchema, Map, Map, TraceContext)
     * @see StatefulGraph
     */
    public static StatefulGraph capture(CaptureRequest request, StateSchema schema,
                                        Map<String, Tensor> stateInputs, Map<String, Tensor> updates) {
        return capture(request, schema, stateInputs, updates, TraceContext.disabled());
    }

    /**
     * Captures named state boundaries and emits capture diagnostics through an explicit context.
     * The request must declare every reachable leaf, including ordinary non-state inputs;
     * unused declared leaves remain in the input ABI. Each schema entry maps to a distinct
     * declared state leaf of exactly the schema descriptor. Each update has its own logical
     * forward-output index, even when it shares a tensor with an existing user output
     * or another entry's update. The graph stores such physical values only once.
     * <p>The returned bindings follow schema order. Each input index addresses the
     * request's declared-input list; each present update index addresses the captured
     * forward-output list. The original output-prefix length excludes appended updates
     * and gradient publications. Capturing does not apply updates to runtime state.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="stateCapture"}
     * @param request publications with a full explicit input declaration, including ordinary inputs
     * @param schema canonical named state descriptors
     * @param stateInputs exact schema-name coverage by distinct declared leaves
     * @param updates schema-name subset of descriptor-matching update expressions
     * @param trace diagnostic context passed to GraphCapture, not a computational trace
     * @return captured graph with canonical state bindings and original user output-prefix length
     * @throws IllegalArgumentException if declarations, schema coverage, identities or descriptors are invalid
     * @throws NullPointerException if a required argument or named state/update tensor is null
     * @see #capture(CaptureRequest, StateSchema, Map, Map)
     * @see CaptureRequest#withInputs(java.util.List)
     * @see StateBinding
     */
    public static StatefulGraph capture(CaptureRequest request, StateSchema schema,
                                        Map<String, Tensor> stateInputs, Map<String, Tensor> updates,
                                        TraceContext trace) {
        return capture(request.outputs(), request.gradients(), declaredInputs(request), schema, stateInputs, updates, trace, null);
    }

    /**
     * Captures a transition with no user outputs or derivatives and at least one named update.
     * Each present update publishes a separate logical role in schema order.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="captureUpdates"}
     * @param inputs complete declared input order, including all named state leaves
     * @param schema canonical named state descriptors
     * @param stateInputs exact schema-name coverage by distinct declared leaves
     * @param updates nonempty schema-name subset of descriptor-matching update expressions
     * @return captured graph with a zero-length user prefix
     * @throws IllegalArgumentException if boundaries, schema coverage or update descriptors are invalid
     */
    public static StatefulGraph captureUpdates(List<Tensor> inputs, StateSchema schema,
                                               Map<String, Tensor> stateInputs, Map<String, Tensor> updates) {
        return capture(List.of(), List.of(), inputs, schema, stateInputs, updates, TraceContext.disabled(), null);
    }

    /**
     * Captures named state and projects selected tensor identities onto root graph values.
     * Selection does not add dependencies or outputs: only identities already present
     * in the root graph are mapped, including declared inputs and canonical output slots
     * of captured producers. Values local to structured bodies are not mapped.
     * @param request forward publications with a full explicit input declaration
     * @param schema canonical named state descriptors
     * @param stateInputs exact schema-name coverage by distinct declared leaves
     * @param updates schema-name subset of descriptor-matching update expressions
     * @param selected tensor identities to look up in the captured graph
     * @return captured graph and an immutable identity-keyed projection
     * @throws IllegalArgumentException if the request includes gradients or capture validation fails
     * @throws NullPointerException if a required argument or named state/update tensor is null
     * @see #capture(CaptureRequest, StateSchema, Map, Map)
     */
    public static Mapped captureForwardWithValues(CaptureRequest request, StateSchema schema,
                                                  Map<String, Tensor> stateInputs, Map<String, Tensor> updates,
                                                  Set<Tensor> selected) {
        Objects.requireNonNull(request, "request");
        if (!request.gradients().isEmpty()) {
            throw new IllegalArgumentException("mapped state capture is forward-only");
        }
        return captureMapped(request.outputs(), declaredInputs(request), schema, stateInputs, updates, selected);
    }

    /**
     * Captures a transition with no user outputs and projects already captured tensor identities.
     * @param inputs complete declared input order, including all named state leaves
     * @param schema canonical named state descriptors
     * @param stateInputs exact schema-name coverage by distinct declared leaves
     * @param updates nonempty schema-name subset of descriptor-matching update expressions
     * @param selected tensor identities to look up in the captured root graph
     * @return captured update-only graph and an immutable identity-keyed projection
     * @see #captureUpdates(List, StateSchema, Map, Map)
     */
    public static Mapped captureUpdatesWithValues(List<Tensor> inputs, StateSchema schema,
                                                  Map<String, Tensor> stateInputs, Map<String, Tensor> updates,
                                                  Set<Tensor> selected) {
        return captureMapped(List.of(), inputs, schema, stateInputs, updates, selected);
    }

    private static Mapped captureMapped(List<Tensor> forward, List<Tensor> inputs, StateSchema schema,
                                        Map<String, Tensor> stateInputs, Map<String, Tensor> updates,
                                        Set<Tensor> selected) {
        Objects.requireNonNull(selected, "selected");
        var values = new IdentityHashMap<Tensor, ValueId>();
        StatefulGraph graph = capture(forward, List.of(), inputs, schema,
                stateInputs, updates, TraceContext.disabled(), captured -> {
            for (Tensor tensor : selected) {
                ValueId value = captured.get(tensor);
                if (value != null) values.put(tensor, value);
            }
        });
        return new Mapped(graph, values);
    }

    /**
     * A stateful capture with its optional tensor annotation identities kept outside the graph.
     * @param graph captured stateful graph
     * @param values selected tensor identities and their root graph value IDs
     */
    public record Mapped(StatefulGraph graph, Map<Tensor, ValueId> values) {
        /** Copies the projection into an unmodifiable identity-keyed map. */
        public Mapped {
            Objects.requireNonNull(graph, "graph");
            values = Collections.unmodifiableMap(new IdentityHashMap<>(values));
        }
    }

    private static List<Tensor> declaredInputs(CaptureRequest request) {
        return request.declaredInputs().orElseThrow(
                () -> new IllegalArgumentException("state capture requires full explicit input declarations"));
    }

    private static StatefulGraph capture(List<Tensor> forward, List<GradientRequest> gradients,
                                         List<Tensor> declaredInputs, StateSchema schema,
                                         Map<String, Tensor> stateInputs, Map<String, Tensor> updates,
                                         TraceContext trace, Consumer<Map<Tensor, ValueId>> projection) {
        Objects.requireNonNull(schema, "schema");
        Objects.requireNonNull(stateInputs, "stateInputs");
        Objects.requireNonNull(updates, "updates");
        Objects.requireNonNull(trace, "trace");
        if (stateInputs.size() != schema.entries().size()) {
            throw new IllegalArgumentException("state inputs must exactly cover the schema");
        }
        for (String name : updates.keySet()) schema.entry(name);

        var inputIndices = new IdentityHashMap<Tensor, Integer>();
        int port = 0;
        for (var input : declaredInputs) inputIndices.put(input, port++);
        var outputs = new ArrayList<>(forward);
        var bindings = new ArrayList<StateBinding>(schema.entries().size());
        for (var entry : schema.entries()) {
            String name = entry.name();
            if (!stateInputs.containsKey(name)) {
                throw new IllegalArgumentException("missing state input: " + name);
            }
            Tensor input = Objects.requireNonNull(stateInputs.get(name), "state input: " + name);
            if (input.provenance().isPresent()) {
                throw new IllegalArgumentException("state input must be a leaf: " + name);
            }
            if (!entry.descriptor().equals(input.descriptor())) {
                throw new IllegalArgumentException("state input descriptor differs from schema: " + name);
            }
            Integer inputIndex = inputIndices.remove(input);
            if (inputIndex == null) {
                throw new IllegalArgumentException("state inputs must be distinct explicitly declared leaves: " + name);
            }
            OptionalInt updateIndex = OptionalInt.empty();
            if (updates.containsKey(name)) {
                Tensor update = Objects.requireNonNull(updates.get(name), "state update: " + name);
                if (!entry.descriptor().equals(update.descriptor())) {
                    throw new IllegalArgumentException("state update descriptor differs from schema: " + name);
                }
                updateIndex = OptionalInt.of(outputs.size());
                outputs.add(update);
            }
            bindings.add(new StateBinding(inputIndex, updateIndex));
        }
        var combined = new CaptureRequest(outputs, gradients, Optional.of(declaredInputs));
        CapturedGraph graph = projection == null ? GraphCapture.capture(combined, trace)
                : GraphCapture.captureForward(combined, projection);
        return new StatefulGraph(graph, schema, bindings, forward.size());
    }
}
