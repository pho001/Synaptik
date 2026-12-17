package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.operation.ScanActivity;
import io.github.pho001.synaptik.tensor.shape.*;
import java.util.*;

/**
 * A closed immutable step DAG. Declared leaves are lexical, positional formals, never graph IDs.
 * Ordinary scans compose random operations, conditional/while regions and nested scans or recurrent
 * operations. RNG advancement is explicit: carry the returned state to advance between steps.
 * All producer outputs, including dropout masks and nested residuals, are retained for reverse AD.
 * Length-aware scans additionally require the unchanged ROW/SHARED proofs in ScanSemantics.
 * A separate step template requires fresh formal leaves and locally derived expressions;
 * bind shared outer values through actual carry, sequence or invariant operands instead.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
 *
 */
public final class ScanBody {
    private final List<Tensor> carry, step, invariants, nextCarry, emissions, retainedValues;
    private final List<TensorProducer> producers;
    private final Optional<ScanActivity> activity;
    private final boolean completeHistory;
    /**
     * Closes a scan step over carry, time-slice and invariant leaves.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     *
     * @param carry distinct initial-carry formals
     * @param step nonempty time-slice formals, with the sequence time axis removed
     * @param invariants unchanged operand formals
     * @param nextCarry next-step expressions matching carry descriptors positionally
     * @param emissions expressions stacked across time by the enclosing scan
     * @throws NullPointerException if a list or element is null
     * @throws IllegalArgumentException if formals, closure, descriptors or symbolic shapes are invalid
     */
    public ScanBody(List<Tensor> carry, List<Tensor> step, List<Tensor> invariants,
                    List<Tensor> nextCarry, List<Tensor> emissions) {
        this(carry, step, invariants, nextCarry, emissions, Optional.empty(), null);
    }
    /**
     * Closes a scan step with explicit lexical differentiation activity.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     *
     * @param carry distinct carry formals
     * @param step nonempty per-time-slice formals
     * @param invariants unchanged operand formals
     * @param nextCarry descriptor-identical carry successors
     * @param emissions per-step semantic outputs
     * @param activity activity channels closed over this body's producers
     * @throws NullPointerException if an argument or list element is null
     * @throws IllegalArgumentException if closure, descriptors, shapes or activity are invalid
     */
    public ScanBody(List<Tensor> carry, List<Tensor> step, List<Tensor> invariants,
                    List<Tensor> nextCarry, List<Tensor> emissions, ScanActivity activity) {
        this(carry, step, invariants, nextCarry, emissions, Optional.of(activity), null);
    }

    /**
     * Reconstructs a plain scan step from an existing history layout. A history may keep a
     * formerly reachable producer alive even when no semantic result uses it after an edit.
     *
     * @param carry distinct carry formals
     * @param step nonempty per-time-slice formals
     * @param invariants unchanged operand formals
     * @param nextCarry descriptor-identical carry successors
     * @param emissions per-step semantic outputs
     * @param histories exact ordered lexical history tensors; roles may repeat a tensor or omit
     *                  intermediate values, which differentiation then recomputes when needed
     * @return the step publishing histories in the supplied order
     * @throws IllegalArgumentException if the history or closed step is inconsistent
     */
    public static ScanBody replay(List<Tensor> carry, List<Tensor> step, List<Tensor> invariants,
                                  List<Tensor> nextCarry, List<Tensor> emissions, List<Tensor> histories) {
        return new ScanBody(carry, step, invariants, nextCarry, emissions, Optional.empty(), List.copyOf(histories));
    }

    private ScanBody(List<Tensor> carry, List<Tensor> step, List<Tensor> invariants,
                     List<Tensor> nextCarry, List<Tensor> emissions, Optional<ScanActivity> activity,
                     List<Tensor> histories) {
        this.activity = activity;
        this.carry = List.copyOf(carry);
        this.step = List.copyOf(step);
        this.invariants = List.copyOf(invariants);
        this.nextCarry = List.copyOf(nextCarry);
        this.emissions = List.copyOf(emissions);
        if (this.step.isEmpty() || this.carry.size() != this.nextCarry.size()
                || this.nextCarry.isEmpty() && this.emissions.isEmpty())
            throw new IllegalArgumentException("scan requires step formals, matching carry and semantic roots");
        Set<Tensor> declarations = identitySet();
        DynamicDimension batch = null;
        for (Tensor formal : formals()) for (Dimension dimension : formal.descriptor().shape().dimensions()) {
            if (dimension instanceof DynamicDimension named) {
                if (batch != null && !batch.equals(named)) throw new IllegalArgumentException("multiple scan batch symbols");
                batch = named;
            }
        }
        for (Tensor formal : formals()) {
            requireShape(formal.descriptor().shape(), batch);
            if (!declarations.add(formal) || formal.provenance().isPresent())
                throw new IllegalArgumentException("formals must be distinct leaves");
        }
        for (int i = 0; i < this.carry.size(); i++)
            if (!this.carry.get(i).descriptor().equals(this.nextCarry.get(i).descriptor()))
                throw new IllegalArgumentException("next carry shape/type mismatch at " + i);
        var retained = histories == null ? new ArrayList<Tensor>() : null;
        var ordered = new ArrayList<TensorProducer>();
        Set<Tensor> seen = identitySet();
        Set<TensorProducer> visited = identitySet();
        var roots = new ArrayList<>(this.nextCarry); roots.addAll(this.emissions);
        if (histories != null) roots.addAll(histories);
        for (Tensor root : roots) {
            var pending = new ArrayDeque<Visit>(); pending.add(new Visit(root, false));
            while (!pending.isEmpty()) {
                Visit visit = pending.removeLast(); Tensor value = visit.value();
                requireShape(value.descriptor().shape(), batch);
                if (declarations.contains(value)) {
                    if (this.carry.contains(value) && seen.add(value) && retained != null) retained.add(value);
                    continue;
                }
                TensorProvenance provenance = value.provenance().orElseThrow(
                        () -> new IllegalArgumentException("undeclared scan body leaf"));
                TensorProducer producer = provenance.producer();
                if (producer.output(provenance.outputIndex()) != value)
                    throw new IllegalArgumentException("noncanonical scan body value");
                if (!visit.complete()) {
                    if (!visited.add(producer)) continue;
                    pending.add(new Visit(value, true));
                    for (int i = producer.inputs().size() - 1; i >= 0; i--)
                        pending.add(new Visit(producer.inputs().get(i), false));
                } else {
                    if (producer.operation() instanceof StructuredOperation.RuntimeIf
                            || producer.operation() instanceof StructuredOperation.RuntimeLoop)
                        throw new IllegalArgumentException("Runtime control flow is not supported in a scan body");
                    if (!OperationInference.infer(producer.operation(), producer.inputs().stream()
                            .map(Tensor::descriptor).toList()).equals(producer.outputDescriptors()))
                        throw new IllegalArgumentException("noncanonical body descriptors");
                    for (Tensor output : producer.outputs()) {
                        requireShape(output.descriptor().shape(), batch);
                        if (seen.add(output) && retained != null) retained.add(output);
                    }
                    validateSymbolic(producer.operation(), producer.inputs(), producer.outputs(), batch);
                    ordered.add(producer);
                }
            }
        }
        for (Tensor formal : this.carry) if (seen.add(formal) && retained != null) retained.add(formal);
        if (histories != null) {
            // The selected roots shared the closure walk; check whether all canonical
            // history tensors were actually requested, regardless of their ordering.
            for (Tensor history : histories) seen.remove(history);
            completeHistory = seen.isEmpty();
            retainedValues = histories;
        } else {
            completeHistory = true;
            retainedValues = List.copyOf(retained);
        }
        producers = List.copyOf(ordered);
        activity.ifPresent(control -> {
            if (control.channelCount() > this.carry.size()
                    || !producers.containsAll(control.operations().keySet())
                    || !producers.containsAll(control.merges().keySet())
                    || !producers.containsAll(control.accumulators().keySet()))
                throw new IllegalArgumentException("activity must be closed over its containing scan body");
        });
        StructuredScopes.validateBody(this);
    }
    /**
     * {@return immutable carry formals in binding order}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     */
    public List<Tensor> carry() { return carry; }
    /**
     * {@return immutable time-slice formals in sequence order}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     */
    public List<Tensor> step() { return step; }
    /**
     * {@return immutable unchanged operand formals}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     */
    public List<Tensor> invariants() { return invariants; }
    /**
     * {@return next carry expressions in carry order}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     */
    public List<Tensor> nextCarry() { return nextCarry; }
    /**
     * {@return per-step expressions to stack in original time order}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     */
    public List<Tensor> emissions() { return emissions; }
    /**
     * {@return immutable canonical local values retained for reverse differentiation}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     */
    public List<Tensor> retainedValues() { return retainedValues; }
    /**
     * {@return whether the history stores every carry formal and local producer output}
     * A partial history can still be executed; differentiation recomputes missing primals.
     */
    public boolean hasCompleteHistory() { return completeHistory; }
    /**
     * {@return immutable dependency-ordered producer occurrences}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     */
    public List<TensorProducer> producers() { return producers; }
    /**
     * {@return optional lexical cotangent activity metadata}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     */
    public Optional<ScanActivity> activity() { return activity; }
    /**
     * {@return immutable formals ordered as carry, step inputs, then invariants}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     */
    public List<Tensor> formals() {
        var values = new ArrayList<>(carry); values.addAll(step); values.addAll(invariants); return List.copyOf(values);
    }
    private record Visit(Tensor value, boolean complete) {}
    /**
     * Creates a mutable identity-based set for symbolic DAG bookkeeping.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     *
     * @param <T> stored identity type
     * @return empty set comparing members by reference rather than equality
     */
    public static <T> Set<T> identitySet() { return Collections.newSetFromMap(new IdentityHashMap<>()); }
    /**
     * Validates fixed extents or at most one occurrence of the declared batch symbol.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     *
     * @param shape logical shape to admit into a scan body
     * @param batch allowed named batch dimension, or null for fully static shapes
     * @throws IllegalArgumentException if an undeclared or repeated symbolic dimension occurs
     * @throws ArithmeticException if a required static product overflows
     */
    public static void requireShape(Shape shape, DynamicDimension batch) {
        int named = 0;
        boolean empty = shape.dimensions().stream().anyMatch(d -> d.equals(new StaticDimension(0)));
        long features = 1;
        for (Dimension dimension : shape.dimensions()) {
            if (dimension instanceof StaticDimension fixed) {
                if (!empty) features = Math.multiplyExact(features, fixed.size());
            } else if (!(dimension instanceof DynamicDimension) || !dimension.equals(batch) || ++named > 1)
                throw new IllegalArgumentException("scan requires fixed extents or one declared named batch axis");
        }
        shape.knownElementCount();
    }
    private static void validateSymbolic(Operation operation, List<Tensor> inputs, List<Tensor> outputs, DynamicDimension batch) {
        if (operation instanceof StructuredOperation.If conditional) {
            validateNested(conditional.whenTrue().formals(), conditional.whenTrue().producers(), batch);
            validateNested(conditional.whenFalse().formals(), conditional.whenFalse().producers(), batch);
        } else if (operation instanceof StructuredOperation.While loop) {
            validateNested(loop.condition().formals(), loop.condition().producers(), batch);
            validateNested(loop.body().formals(), loop.body().producers(), batch);
        } else if (operation instanceof StructuredOperation.RuntimeIf
                || operation instanceof StructuredOperation.RuntimeLoop) {
            throw new IllegalArgumentException("Runtime control flow is not supported in a scan body");
        } else if (operation instanceof StructuredOperation.Scan scan) {
            validateNested(scan.body().formals(), scan.body().producers(), batch);
        }
        List<Shape> attributes = switch (operation) {
            case Operation.Full a -> List.of(a.shape());
            case StructuredOperation.RandomUniform a -> List.of(a.shape());
            case StructuredOperation.RandomNormal a -> List.of(a.shape());
            case StructuredOperation.RandomDraw a -> List.of(a.shape());
            case io.github.pho001.synaptik.tensor.operation.IndexOperation.Iota a -> List.of(a.shape());
            case io.github.pho001.synaptik.tensor.operation.IndexOperation.ExpandChecked a -> List.of(a.requested());
            case io.github.pho001.synaptik.tensor.operation.IndexOperation.ReshapeChecked a -> List.of(a.targetShape());
            case Operation.Reshape a -> List.of(a.targetShape());
            case Operation.Expand a -> List.of(a.targetShape());
            case Operation.SumToShape a -> List.of(a.targetShape());
            case io.github.pho001.synaptik.tensor.operation.IndexOperation.Crop a -> List.of(a.targetShape(), a.prefixShape());
            case io.github.pho001.synaptik.tensor.operation.IndexOperation.PrefixUpdate a -> List.of(a.prefixShape());
            case io.github.pho001.synaptik.tensor.operation.NeuralOperation.LayerNorm a -> List.of(a.normalizedShape());
            case io.github.pho001.synaptik.tensor.operation.NeuralOperation.AffineLayerNorm a -> List.of(a.normalizedShape());
            case io.github.pho001.synaptik.tensor.operation.NeuralOperation.RmsNorm a -> List.of(a.normalizedShape());
            case io.github.pho001.synaptik.tensor.operation.NeuralOperation.AffineRmsNorm a -> List.of(a.normalizedShape());
            case io.github.pho001.synaptik.tensor.operation.SpatialOperation.Fold2d a -> List.of(a.outputShape());
            case io.github.pho001.synaptik.tensor.operation.SpatialOperation.Fold3d a -> List.of(a.outputShape());
            case io.github.pho001.synaptik.tensor.operation.SpatialOperation.WindowSum2dTranspose a -> List.of(a.outputShape());
            case io.github.pho001.synaptik.tensor.operation.SpatialOperation.WindowSum3dTranspose a -> List.of(a.outputShape());
            default -> List.of();
        };
        for (Shape shape : attributes) requireShape(shape, batch);
        if (operation instanceof Operation.Reshape && !count(inputs.getFirst().descriptor().shape())
                .equals(count(outputs.getFirst().descriptor().shape())))
            throw new IllegalArgumentException("scan reshape requires proved element-count equality");
        if (operation instanceof io.github.pho001.synaptik.tensor.operation.LinearOperation.Matmul) {
            Shape left = inputs.get(0).descriptor().shape(), right = inputs.get(1).descriptor().shape();
            if (!left.dimension(-1).equals(right.dimension(right.rank() == 1 ? 0 : right.rank() - 2)))
                throw new IllegalArgumentException("scan matmul requires exact contraction dimensions");
        }
        if (operation instanceof io.github.pho001.synaptik.tensor.operation.LinearOperation.Contract contraction) {
            Shape left = inputs.get(0).descriptor().shape(), right = inputs.get(1).descriptor().shape();
            for (int axis = 0; axis < contraction.leftAxes().size(); axis++) {
                if (!left.dimension(left.normalizeAxis(contraction.leftAxes().get(axis)))
                        .equals(right.dimension(right.normalizeAxis(contraction.rightAxes().get(axis)))))
                    throw new IllegalArgumentException("scan contraction requires exact contraction dimensions");
            }
        }
        if (operation instanceof Operation.Expand || operation instanceof Operation.SumToShape) {
            Shape source = inputs.getFirst().descriptor().shape(), target = outputs.getFirst().descriptor().shape();
            if (operation instanceof Operation.SumToShape) { Shape temporary = source; source = target; target = temporary; }
            int offset = target.rank() - source.rank();
            for (int axis = 0; axis < source.rank(); axis++)
                if (!source.dimension(axis).equals(target.dimension(axis + offset))
                        && !source.dimension(axis).equals(new StaticDimension(1)))
                    throw new IllegalArgumentException("scan requires proved broadcast geometry");
        }
        if (!inputs.isEmpty()) {
            Shape source = inputs.getFirst().descriptor().shape();
            if (operation instanceof io.github.pho001.synaptik.tensor.operation.IndexOperation.Select select
                    && source.dimension(select.axis()).isDynamic())
                throw new IllegalArgumentException("scan cannot select an unbound batch coordinate");
            List<Integer> sliced = operation instanceof io.github.pho001.synaptik.tensor.operation.IndexOperation.Slice slice
                    ? slice.slice().axes() : operation instanceof io.github.pho001.synaptik.tensor.operation.IndexOperation.SliceUpdate slice
                    ? slice.slice().axes() : List.of();
            for (int axis : sliced) if (source.dimension(axis).isDynamic())
                throw new IllegalArgumentException("scan cannot slice an unbound batch coordinate");
            Shape target = null, prefix = null;
            if (operation instanceof io.github.pho001.synaptik.tensor.operation.IndexOperation.Crop crop) {
                target = crop.targetShape(); prefix = crop.prefixShape();
            } else if (operation instanceof io.github.pho001.synaptik.tensor.operation.IndexOperation.PrefixUpdate update) {
                target = inputs.get(1).descriptor().shape(); prefix = update.prefixShape();
            }
            if (target != null) for (int axis = 0; axis < source.rank(); axis++)
                if ((source.dimension(axis).isDynamic() || target.dimension(axis).isDynamic() || prefix.dimension(axis).isDynamic())
                        && (!source.dimension(axis).equals(target.dimension(axis)) || !prefix.dimension(axis).equals(new StaticDimension(0))))
                    throw new IllegalArgumentException("scan crop/update must preserve the complete named coordinate");
        }
    }
    private static void validateNested(List<Tensor> formals, List<TensorProducer> producers, DynamicDimension batch) {
        for (Tensor formal : formals) requireShape(formal.descriptor().shape(), batch);
        for (TensorProducer producer : producers) {
            for (Tensor output : producer.outputs()) requireShape(output.descriptor().shape(), batch);
            validateSymbolic(producer.operation(), producer.inputs(), producer.outputs(), batch);
        }
    }
    private static Dimension count(Shape shape) {
        for (Dimension dimension : shape.dimensions()) if (dimension.equals(new StaticDimension(0))) return dimension;
        Dimension count = new StaticDimension(1);
        for (Dimension d : shape.dimensions()) count = DimensionExpressions.multiply(count, d);
        return count;
    }
}
