package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.StructuredScopes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.RuntimeRandomResiduals;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import java.util.ArrayList;
import java.util.List;

/** Lazy control flow whose actual output shapes are selected at execution. */
public final class RuntimeControlOps {
    private RuntimeControlOps() {}

    /**
     * Creates a lazy conditional that executes only the selected body. Corresponding results must
     * have identical dtypes, but their ranks and extents may differ. Direct random values and dropout
     * residuals needed by a derivative are retained by the selected invocation, not returned here.
     * @param predicate scalar BOOL selecting the branch
     * @param actuals ordered operands bound to the formals of either branch
     * @param whenTrue branch selected when the predicate is true
     * @param whenFalse branch selected when the predicate is false
     * @return immutable ordered semantic results
     */
    public static List<Tensor> conditional(Tensor predicate, List<Tensor> actuals,
                                           FunctionBody whenTrue, FunctionBody whenFalse) {
        var inputs = new ArrayList<Tensor>(1 + actuals.size());
        inputs.add(predicate);
        inputs.addAll(actuals);
        return produce(new StructuredOperation.RuntimeIf(RuntimeRandomResiduals.forReplay(whenTrue),
                RuntimeRandomResiduals.forReplay(whenFalse)), inputs).subList(0, whenTrue.outputs().size());
    }

    /**
     * Returns all results of the exact runtime invocation, including the private values needed for its
     * pullback. Its semantic results come first. Use the returned tensors from that invocation when
     * materializing an observation boundary; do not interpret or reorder its internal slots.
     *
     * @param result a semantic result of one {@link #conditional} or {@link #loop} call
     * @return ordered semantic results and native residuals produced by that invocation
     */
    public static List<Tensor> primalResults(Tensor result) {
        var source = result.provenance()
                .orElseThrow(() -> new IllegalArgumentException("Runtime primal result has no producer"));
        var producer = source.producer();
        int count = switch (producer.operation()) {
            case StructuredOperation.RuntimeIf branch -> branch.whenTrue().outputs().size();
            case StructuredOperation.RuntimeLoop loop -> loop.body().outputs().size() - 1;
            default -> throw new IllegalArgumentException("Expected results of a runtime conditional or loop");
        };
        if (source.outputIndex() >= count) throw new IllegalArgumentException("Expected a semantic runtime result, not a residual");
        return producer.outputs();
    }

    /**
     * Creates a runtime loop. The body receives the iteration index, current condition,
     * carries and captures, in that order; it returns the next condition, new carries and emissions.
     * Carries keep their dtype; their rank can change when the body formal is unranked. Each history
     * stacks its corresponding emission along a new leading axis. The concrete emission shapes
     * must agree within an invocation and be inferable without executing the body for zero steps.
     * Runtime differentiation can retain direct samples, dropout masks and RNG state. Varying
     * residual shapes are packed with their actual extents and ranks. Internal tapes and nested
     * conditional choices are not returned here; reverse never draws again.
     * @param limit scalar INT64 maximum iteration count (zero placeholder when no limit is used)
     * @param initialCondition scalar BOOL pre-test condition (true placeholder when not used)
     * @param carry ordered initial carries, which replace the body's carried formals on entry
     * @param captures unchanged operands bound to the trailing formals of every iteration
     * @param body closed loop step
     * @param hasLimit whether execution is bounded by {@code limit}
     * @param usesCondition whether execution tests the initial and subsequent conditions
     * @return immutable ordered final carries, then histories
     */
    public static List<Tensor> loop(Tensor limit, Tensor initialCondition, List<Tensor> carry,
                                    List<Tensor> captures, FunctionBody body, boolean hasLimit,
                                    boolean usesCondition) {
        int carryCount = carry.size();
        var inputs = new ArrayList<Tensor>(2 + carryCount + captures.size());
        inputs.add(limit);
        inputs.add(initialCondition);
        inputs.addAll(carry);
        inputs.addAll(captures);
        return produce(new StructuredOperation.RuntimeLoop(RuntimeRandomResiduals.forReplay(body),
                carryCount, hasLimit, usesCondition), inputs).subList(0, body.outputs().size() - 1);
    }

    /**
     * Returns an INT64 scalar zero if every prefix length is in {@code [0,time]}, otherwise rejects the invocation.
     * Attach the witness to an initial carry to check lengths even when a scan executes no body steps.
     */
    public static Tensor scanLengthWitness(Tensor lengths, Tensor time) {
        var prefixes = lengths.descriptor();
        var extent = time.descriptor();
        if (prefixes.dataType() != DataType.INT64 || prefixes.hasLogicalFormat() || !prefixes.shape().isRanked()
                || prefixes.shape().rank() != 1 || extent.dataType() != DataType.INT64 || extent.hasLogicalFormat()
                || !extent.shape().isRanked() || extent.shape().rank() != 0)
            throw new IllegalArgumentException("Scan prefix lengths require INT64[B] and a scalar INT64 time extent");
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var invalid = lengths.lessThan(zero).logicalOr(lengths.greaterThan(time));
        return IndexOps.checkedZero(invalid.cast(DataType.INT64).sum().greaterThan(zero));
    }

    private static List<Tensor> produce(StructuredOperation operation, List<Tensor> inputs) {
        var outputs = new TensorProducer(operation, inputs).outputs();
        StructuredScopes.validate(outputs);
        return outputs;
    }
}
