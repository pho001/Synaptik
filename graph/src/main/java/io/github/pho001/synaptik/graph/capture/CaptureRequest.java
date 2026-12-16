package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.tensor.Gradients;
import io.github.pho001.synaptik.tensor.Tensor;

import java.util.IdentityHashMap;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Immutable publication selection, not a compiler/runtime train or evaluation mode.
 * Tensor identity determines physical sharing, not descriptor or numerical equality.
 * Explicit declarations fix input order and retain unused leaves; otherwise inputs follow
 * deterministic first encounter in the requested DAG.
 * Multiple forward positions and gradient roles may share the same captured value.
 * Targets within each derivative request must be distinct.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="capture"}
 * @param outputs ordered logical forward publications, possibly empty for gradient-only capture
 * @param gradients ordered derivative requests, possibly empty for forward-only capture
 * @param declaredInputs optional complete ordered list of distinct leaf inputs
 */
public record CaptureRequest(List<Tensor> outputs, List<GradientRequest> gradients,
                             Optional<List<Tensor>> declaredInputs) {
    /**
     * Copies requests and checks that at least one publication is requested.
     * @param outputs logical forward roles, which may alias by tensor identity
     * @param gradients derivative selections in publication order
     * @param declaredInputs optional complete leaf declaration in ABI order
     * @throws IllegalArgumentException if publications are empty or input declarations are nonleaf/duplicate
     * @throws NullPointerException if required lists, optional or elements are null
     */
    public CaptureRequest {
        outputs = List.copyOf(outputs);
        gradients = List.copyOf(gradients);
        declaredInputs = Objects.requireNonNull(declaredInputs, "declaredInputs")
                .map(inputs -> distinctInputs(List.copyOf(inputs)));
        if (outputs.isEmpty() && gradients.isEmpty()) {
            throw new IllegalArgumentException("capture requires forward or gradient publications");
        }
    }

    /**
     * Selects forward publications with inferred inputs and no derivatives.
     * @param outputs nonempty ordered logical forward tensors, allowing aliases
     * @return immutable forward-only request
     * @throws IllegalArgumentException if outputs are empty
     */
    public static CaptureRequest forward(List<Tensor> outputs) {
        return new CaptureRequest(outputs, List.of(), Optional.empty());
    }

    /**
     * Publishes a scalar loss and its automatic derivatives with respect to targets.
     * @param loss floating scalar differentiated and published as the sole forward output
     * @param targets nonempty identity-distinct floating targets in derivative order
     * @return request deferring differentiation until capture
     * @throws IllegalArgumentException if loss or targets violate derivative requirements
     */
    public static CaptureRequest withGradients(Tensor loss, List<Tensor> targets) {
        return withGradients(List.of(loss), loss, targets);
    }

    /**
     * Selects arbitrary forward publications and automatic derivatives of a scalar loss.
     * @param outputs ordered logical forward publications, independent of the derivative loss
     * @param loss floating scalar differentiated during capture
     * @param targets nonempty identity-distinct floating differentiation targets
     * @return combined forward/derivative request
     * @throws IllegalArgumentException if derivative requirements fail
     */
    public static CaptureRequest withGradients(List<Tensor> outputs, Tensor loss, List<Tensor> targets) {
        return new CaptureRequest(outputs, List.of(new GradientRequest.Automatic(loss, targets)), Optional.empty());
    }

    /**
     * Selects existing symbolic derivatives without running automatic differentiation again.
     * Selection is deferred until {@link GraphCapture#capture(CaptureRequest)}: each target
     * is looked up through {@link Gradients#get(Tensor)} in target order. This factory
     * borrows the derivative set; it does not compute it or validate target membership.
     * Ordered forward publications precede derivative publications; multiple roles
     * can publish the same underlying tensor without duplicating it.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="preparedGradients"}
     * @param outputs ordered logical forward publications
     * @param gradients prepared derivatives, including possible higher derivatives
     * @param targets nonempty identity-distinct floating targets selected through Gradients.get
     * @return request with inferred inputs, selected forward outputs and one prepared derivative request
     * @throws IllegalArgumentException if targets are invalid
     * @throws NullPointerException if outputs, gradients, targets or a list element is null
     * @see GradientRequest.Prepared
     * @see GradientRequest.Automatic
     * @see GraphCapture#capture(CaptureRequest)
     */
    public static CaptureRequest fromGradients(List<Tensor> outputs, Gradients gradients, List<Tensor> targets) {
        return new CaptureRequest(outputs, List.of(new GradientRequest.Prepared(gradients, targets)), Optional.empty());
    }

    /**
     * Replaces input inference with a complete ordered declaration, preserving unused leaves.
     * Every leaf reached during capture must occur in this declaration.
     * @param inputs distinct leaf tensors in desired external port order
     * @return new request with unchanged publications and explicit input declarations
     * @throws IllegalArgumentException if declarations duplicate or contain computed tensors
     */
    public CaptureRequest withInputs(List<Tensor> inputs) {
        return new CaptureRequest(outputs, gradients, Optional.of(inputs));
    }

    private static List<Tensor> distinctInputs(List<Tensor> tensors) {
        var seen = new IdentityHashMap<Tensor, Boolean>();
        for (Tensor tensor : tensors) {
            if (tensor.provenance().isPresent()) {
                throw new IllegalArgumentException("declared capture inputs must be leaves");
            }
            if (seen.put(tensor, Boolean.TRUE) != null) {
                throw new IllegalArgumentException("duplicate declared input");
            }
        }
        return tensors;
    }
}
