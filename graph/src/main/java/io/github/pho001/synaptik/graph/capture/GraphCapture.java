package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.Gradients;
import io.github.pho001.synaptik.tensor.StructuredScopes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.autograd.VjpContext;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.trace.TraceSpan;

import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.function.Consumer;

/**
 * Converts symbolic provenance into tensor-free graph IR after preparing requested
 * derivatives and binding shared primal recipes. No backend compilation, numerical
 * execution or algebraic optimization occurs. Diagnostic {@link TraceContext} events
 * describe this conversion; they are not the captured computational graph.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="capture"}
 * @see CaptureRequest
 * @see CapturedGraph
 */
public final class GraphCapture {
    private GraphCapture() {}

    /**
     * Captures forward outputs with inferred inputs and diagnostics disabled.
     * @param outputs nonempty ordered logical forward publications, allowing aliases
     * @return closed immutable graph and publication metadata
     * @throws IllegalArgumentException if publications or provenance are invalid
     */
    public static CapturedGraph capture(List<Tensor> outputs) {
        return capture(outputs, TraceContext.disabled());
    }

    /**
     * Captures forward outputs and reports an optional diagnostic CAPTURE span.
     * @param outputs nonempty ordered logical forward publications, allowing aliases
     * @param trace explicit diagnostic context, including a disabled context
     * @return tensor-free graph with ordered forward roles
     * @throws IllegalArgumentException if publications or provenance are invalid
     * @throws NullPointerException if trace is null
     */
    public static CapturedGraph capture(List<Tensor> outputs, TraceContext trace) {
        return capture(CaptureRequest.forward(outputs), trace);
    }

    /**
     * Captures forward and derivative selections with diagnostics disabled.
     * @param request publication selections and optional complete input declaration
     * @return graph with forward and derivative publication roles
     * @throws IllegalArgumentException if provenance, scopes or declared inputs are invalid
     * @throws NullPointerException if request is null
     */
    public static CapturedGraph capture(CaptureRequest request) {
        return capture(request, TraceContext.disabled());
    }

    /**
     * Captures one shared DAG for all publications. Automatic requests for the same
     * loss identity share differentiation; disconnected target metadata adds no primal dependency.
     * @param request ordered forward and derivative requests plus optional input declarations
     * @param trace explicit diagnostics context; selected CAPTURE events report success or failure
     * @return tensor-free graph with stable request/target publication slots
     * @throws IllegalArgumentException if provenance, lexical scopes or declarations are invalid
     * @throws NullPointerException if request or trace is null
     */
    public static CapturedGraph capture(CaptureRequest request, TraceContext trace) {
        Objects.requireNonNull(trace, "trace");
        TraceSpan span = trace.start(TracePhase.CAPTURE);
        CapturedGraph captured;
        try {
            captured = captureRequested(request);
        } catch (RuntimeException | Error failure) {
            if (span != null) span.failure(failure);
            throw failure;
        }
        if (span != null) span.success(new TracePayload.Graph(captured.graph().inputs().size(),
                captured.graph().nodes().size(), captured.graph().outputs().size()));
        return captured;
    }

    private static CapturedGraph captureRequested(CaptureRequest request) {
        Objects.requireNonNull(request, "request");
        if (request.gradients().isEmpty()) return captureForward(request, null);

        var scopeRoots = new ArrayList<>(request.outputs());
        request.declaredInputs().ifPresent(scopeRoots::addAll);
        var automatic = new IdentityHashMap<Tensor, Gradients>();
        var materialized = new IdentityHashMap<Gradients, IdentityHashMap<Tensor, Tensor>>();
        var selections = new ArrayList<Selection>();
        var context = new VjpContext();
        for (int requestIndex = 0; requestIndex < request.gradients().size(); requestIndex++) {
            GradientRequest selection = request.gradients().get(requestIndex);
            Gradients gradients = switch (selection) {
                case GradientRequest.Automatic requested -> automatic.computeIfAbsent(requested.loss(), Autograd::backward);
                case GradientRequest.Prepared prepared -> prepared.gradients();
            };
            context.include(gradients);
            scopeRoots.add(gradients.output());
            var values = materialized.computeIfAbsent(gradients, ignored -> new IdentityHashMap<>());
            for (int targetIndex = 0; targetIndex < selection.targets().size(); targetIndex++) {
                Tensor target = selection.targets().get(targetIndex);
                Tensor gradient = values.computeIfAbsent(target, gradients::get);
                scopeRoots.add(target);
                scopeRoots.add(gradient);
                selections.add(new Selection(requestIndex, targetIndex, target, gradient));
            }
        }
        StructuredScopes.validate(scopeRoots);
        var roots = new ArrayList<Tensor>();
        var seenRoots = new IdentityHashMap<Tensor, Boolean>();
        for (Tensor output : request.outputs()) {
            Tensor physical = context.bind(output);
            if (seenRoots.put(physical, Boolean.TRUE) == null) roots.add(physical);
        }
        for (Selection selection : selections) {
            Tensor physical = context.bind(selection.gradient());
            if (seenRoots.put(physical, Boolean.TRUE) == null) roots.add(physical);
        }
        StructuredScopes.validate(roots);
        var captured = CaptureTraversal.capture(roots, request.declaredInputs());
        var forward = new ArrayList<ValueId>(request.outputs().size());
        for (Tensor output : request.outputs()) forward.add(resolve(captured, context.bind(output)));
        var publications = new ArrayList<GradientPublication>(selections.size());
        for (Selection selection : selections) {
            publications.add(new GradientPublication(selection.requestIndex(), selection.targetIndex(),
                    selection.target().descriptor(), Optional.ofNullable(captured.values().get(context.bind(selection.target()))),
                    resolve(captured, context.bind(selection.gradient()))));
        }
        return new CapturedGraph(captured.graph(), forward, publications);
    }

    static CapturedGraph captureForward(CaptureRequest request, Consumer<Map<Tensor, ValueId>> projection) {
        List<Tensor> scopeRoots = request.outputs();
        if (request.declaredInputs().isPresent()) {
            var combined = new ArrayList<>(scopeRoots);
            combined.addAll(request.declaredInputs().orElseThrow());
            scopeRoots = combined;
        }
        StructuredScopes.validate(scopeRoots);
        var captured = CaptureTraversal.capture(request.outputs(), request.declaredInputs());
        if (projection != null) projection.accept(captured.values());
        var forward = captured.graph().outputs();
        if (forward.size() != request.outputs().size()) {
            forward = request.outputs().stream().map(tensor -> resolve(captured, tensor)).toList();
        }
        return new CapturedGraph(captured.graph(), forward, List.of());
    }

    private static ValueId resolve(CaptureTraversal.Result captured, Tensor value) {
        return Objects.requireNonNull(captured.values().get(value), "captured publication value");
    }

    private record Selection(int requestIndex, int targetIndex, Tensor target, Tensor gradient) {}
}
