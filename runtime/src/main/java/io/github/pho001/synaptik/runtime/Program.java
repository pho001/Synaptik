package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.List;
import java.util.Objects;
import java.util.OptionalInt;

/**
 * Immutable physical signature and checked publications, independent of code representation.
 * A backend may implement this with StableHLO or its own IR. Equality must distinguish executable
 * semantics because a live {@link DeviceRuntime} uses module equality to share native code.
 * Publication lists can alias the same physical output slot; they are not extra allocations.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="lowerWithoutRuntime"}
 */
public interface Program {
    /** {@return ordered static descriptors for physical arguments, in native invocation order} */
    List<TensorDescriptor> inputs();
    /** {@return ordered physical result descriptors, including final private status when present} */
    List<TensorDescriptor> outputs();
    /** {@return forward publication order as indices into outputs; aliases are permitted} */
    List<Integer> forwardResults();
    /** {@return gradient request/target mappings into physical outputs; no second differentiation} */
    List<GradientResult> gradients();
    /** {@return final scalar INT32 status slot, or empty when the program has no runtime checks} */
    OptionalInt errorResult();
    /** {@return checked-error messages; positive status n selects element n-1; zero means success} */
    List<String> runtimeChecks();

    /**
     * One logical gradient publication, which may share a physical slot with another role.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="physicalMetadata"}
     * @param requestIndex zero-based gradient-request index in the capture request
     * @param targetIndex zero-based target position within that request
     * @param resultIndex zero-based physical result slot, never the private status slot
     * @param targetDescriptor floating dtype and specialized shape expected for this target's gradient
     */
    record GradientResult(int requestIndex, int targetIndex, int resultIndex,
                          TensorDescriptor targetDescriptor) {
        /**
         * Maps one captured gradient publication to a physical output slot.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="physicalMetadata"}
         * @param requestIndex nonnegative captured gradient-request position
         * @param targetIndex nonnegative target position within that request
         * @param resultIndex nonnegative physical result slot; container validates its upper bound
         * @param targetDescriptor exact floating target descriptor, including static shape after specialization
         * @throws IllegalArgumentException if an index is negative or target dtype is not floating
         */
        public GradientResult {
            if (requestIndex < 0 || targetIndex < 0 || resultIndex < 0)
                throw new IllegalArgumentException("Negative gradient ABI slot");
            Objects.requireNonNull(targetDescriptor, "targetDescriptor");
            if (!targetDescriptor.dataType().isFloating())
                throw new IllegalArgumentException("Gradient publication must be floating");
        }
    }
}
