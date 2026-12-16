package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;

import java.util.List;
import java.util.Objects;
import java.util.OptionalInt;

/**
 * Specialized StableHLO and its physical ABI, without frontend tensors or mutable execution state.
 * Logical publication roles may alias a physical result. When present, the final INT32 status
 * result is private to the checked execution ABI: zero means success, positive values index
 * {@link #runtimeChecks()}. An external executor must check it before publishing any results.
 * <p>Produce a validated frontend-generated module without opening native resources:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="lowerWithoutRuntime"}
 * @param text complete textual MLIR module with the public main entrypoint
 * @param inputs ordered physical static argument descriptors
 * @param outputs physical static result descriptors, including final private status if present
 * @param forwardResults indices mapping logical forward publications to non-status physical outputs
 * @param gradients requested gradient publications; multiple roles may alias a physical output
 * @param errorResult optional final scalar INT32 result slot; zero success, positive first-error code
 * @param runtimeChecks ordered diagnostic messages; status n selects message n-1
 * @param target compilation target used for semantic lowering, or portable for target-neutral code
 * @see StableHloLowering
 */
public record StableHloModule(String text, List<TensorDescriptor> inputs,
                              List<TensorDescriptor> outputs, List<Integer> forwardResults,
                              List<GradientResult> gradients, OptionalInt errorResult,
                              List<String> runtimeChecks, StableHloTarget target) {
    /**
     * One logical gradient publication, which may alias another logical role's physical slot.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="physicalMetadata"}
     * @param requestIndex zero-based gradient-request index in the capture request
     * @param targetIndex zero-based target position within that request
     * @param resultIndex zero-based physical result slot, never the private status slot
     * @param targetDescriptor floating dtype and specialized shape expected for this target's gradient
     */
    public record GradientResult(int requestIndex, int targetIndex, int resultIndex,
                                 TensorDescriptor targetDescriptor) {
        /**
         * Maps one captured gradient publication to a physical output slot.
         * @param requestIndex nonnegative captured gradient-request position
         * @param targetIndex nonnegative target position within that request
         * @param resultIndex nonnegative physical result slot, whose upper bound is checked by StableHloModule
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

    /**
     * Copies metadata and validates static signatures, publication indices and final checked status.
     * This does not parse/compile text or prove that manually supplied text matches the metadata.
     * @param text complete textual MLIR module, normally produced by StableHloLowering
     * @param inputs physical argument descriptors in invocation order
     * @param outputs nonempty physical result descriptors, including any final scalar INT32 status
     * @param forwardResults logical forward order mapped into non-status physical results
     * @param gradients logical request/target mappings with exact physical descriptors
     * @param errorResult empty, or the final physical scalar INT32 slot when checks exist
     * @param runtimeChecks positive-code messages in code-minus-one order
     * @param target lowering target whose compatibility will be checked against the selected device
     * @throws IllegalArgumentException if shapes, mappings, gradients or checked status are inconsistent
     */
    public StableHloModule {
        Objects.requireNonNull(text, "text");
        Objects.requireNonNull(target, "target");
        inputs = List.copyOf(inputs);
        outputs = List.copyOf(outputs);
        forwardResults = List.copyOf(forwardResults);
        gradients = List.copyOf(gradients);
        Objects.requireNonNull(errorResult, "errorResult");
        runtimeChecks = List.copyOf(runtimeChecks);
        if (outputs.isEmpty()) throw new IllegalArgumentException("A module requires outputs");
        int publicCount = outputs.size();
        if (errorResult.isPresent()) {
            int status = errorResult.getAsInt();
            if (status != outputs.size() - 1 || runtimeChecks.isEmpty()
                    || outputs.get(status).dataType() != DataType.INT32
                    || outputs.get(status).shape().rank() != 0) {
                throw new IllegalArgumentException("Invalid checked StableHLO ABI");
            }
            publicCount--;
        } else if (!runtimeChecks.isEmpty()) {
            throw new IllegalArgumentException("Runtime checks require a status result");
        }
        for (TensorDescriptor input : inputs) requireStatic(input);
        for (TensorDescriptor output : outputs) requireStatic(output);
        for (int result : forwardResults) requireSlot(result, publicCount);
        for (GradientResult gradient : gradients) {
            requireSlot(gradient.resultIndex(), publicCount);
            if (!outputs.get(gradient.resultIndex()).equals(gradient.targetDescriptor())) {
                throw new IllegalArgumentException("Gradient descriptor differs from its ABI result");
            }
        }
    }

    private static void requireSlot(int slot, int count) {
        if (slot < 0 || slot >= count) throw new IllegalArgumentException("Publication outside ABI results");
    }

    private static void requireStatic(TensorDescriptor descriptor) {
        if (!descriptor.shape().isFullyStatic()) {
            throw new IllegalArgumentException("StableHLO ABI requires specialized static shapes");
        }
    }
}
