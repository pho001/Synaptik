package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import java.util.*;

/**
 * The validated producer-construction path for reusable scan bodies.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScanOpsApply"}
 */
public final class ScanOps {
    private ScanOps() {}
    /**
     * Binds a reusable time-major scan. Each body step receives carry, one slice per sequence, and invariants; it returns next carry and emissions. Final carry retains body carry descriptors. Emissions and retained histories prepend the shared time extent, which may be resolved at inference specialization.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScanOpsApply"}
     * @param initialCarry ordered initial carried tensors matching body carry descriptors
     * @param sequences time-major tensors sharing a leading time extent
     * @param invariants ordered loop-invariant bindings matching body formals
     * @param body captured body with explicit formals and validated output descriptors
     * @param reverse whether traversal runs from the final time/axis position toward the first
     * @return ordered final carry, stacked emissions and retained histories
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static ScanResult apply(List<Tensor> initialCarry, List<Tensor> sequences, List<Tensor> invariants, ScanBody body, boolean reverse) {
        initialCarry = List.copyOf(initialCarry); sequences = List.copyOf(sequences); invariants = List.copyOf(invariants);
        return bind(initialCarry, sequences, invariants, null, new StructuredOperation.Scan(body, reverse, false, 0, List.of()));
    }
    /**
     * Binds a reusable time-major scan. Each body step receives carry, one slice per sequence, and invariants; it returns next carry and emissions. Final carry retains body carry descriptors; emissions and retained histories prepend the static time extent. Row masks freeze inactive carried rows and mask emissions according to validLengths and declared row roles. Bindings must match formal cardinality and descriptors; body formals cannot be passed as actual inputs.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScanOpsApply"}
     * @param initialCarry ordered initial carried tensors matching body carry descriptors
     * @param sequences time-major tensors sharing a statically known leading time extent
     * @param invariants ordered loop-invariant bindings matching body formals
     * @param validLengths INT64 per-row valid prefix lengths
     * @param rowCarryCount number of leading carry tensors with row-wise masking
     * @param sequenceRowAxes optional row axis for each sequence step tensor
     * @param body captured body with explicit formals and validated output descriptors
     * @param reverse whether traversal runs from the final time/axis position toward the first
     * @return ordered final carry, stacked emissions and retained histories
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static ScanResult apply(List<Tensor> initialCarry, List<Tensor> sequences, List<Tensor> invariants,
                                   Tensor validLengths, int rowCarryCount, List<OptionalInt> sequenceRowAxes, ScanBody body, boolean reverse) {
        initialCarry = List.copyOf(initialCarry); sequences = List.copyOf(sequences); invariants = List.copyOf(invariants);
        Objects.requireNonNull(body, "body"); Objects.requireNonNull(validLengths, "validLengths");
        return bind(initialCarry, sequences, invariants, validLengths,
                new StructuredOperation.Scan(body, reverse, true, rowCarryCount, sequenceRowAxes));
    }
    private static ScanResult bind(List<Tensor> carry, List<Tensor> sequences, List<Tensor> invariants,
                                    Tensor lengths, StructuredOperation.Scan operation) {
        if (carry.size() != operation.body().carry().size() || sequences.size() != operation.body().step().size()
                || invariants.size() != operation.body().invariants().size())
            throw new IllegalArgumentException("scan binding cardinality mismatch");
        var inputs = new ArrayList<>(carry); inputs.addAll(sequences); inputs.addAll(invariants); if (lengths != null) inputs.add(lengths);
        Set<Tensor> formals = ScanBody.identitySet(); formals.addAll(operation.body().formals());
        for (Tensor input : inputs) if (formals.contains(input)) throw new IllegalArgumentException("scan actual is a body formal");
        if (lengths != null) {
            var roles = new IdentityHashMap<Tensor, Integer>(); int c = carry.size(), s = sequences.size();
            for (int i = 0; i < inputs.size() - 1; i++) {
                int role = i < operation.rowCarryCount() ? 0 : i >= c && i < c + s
                        ? operation.sequenceRowAxes().get(i - c).orElse(-2) + 1 : -1;
                Integer previous = roles.put(inputs.get(i), role);
                if (previous != null && previous != role) throw new IllegalArgumentException("tied scan actual has inconsistent row roles");
            }
        }
        var producer = new TensorProducer(operation, inputs); var ports = producer.outputs();
        int c = operation.body().carry().size(), e = c + operation.body().emissions().size();
        StructuredScopes.validate(List.of(ports.getFirst()));
        return new ScanResult(ports.subList(0, c), ports.subList(c, e), ports.subList(e, ports.size()));
    }
}
