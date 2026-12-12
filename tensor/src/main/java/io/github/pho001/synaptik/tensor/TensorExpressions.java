package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.internal.RuntimeRandomResiduals;
import io.github.pho001.synaptik.tensor.internal.RuntimeRegionBindings;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Pure expression rebinding; replacements are atomic and unchanged subgraphs retain identity.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
 */
public final class TensorExpressions {
    private TensorExpressions() {}

    /**
     * Rebinds matching tensor identities throughout the output DAG.
     * Replacement expressions are atomic: substitutions are not recursively applied inside them.
     * Unchanged producers retain identity; changed multi-output producers are recreated once.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
     *
     * @param outputs ordered roots to rebind
     * @param replacements original-to-replacement bindings; descriptors must match exactly
     * @return immutable rebound roots in the original order
     * @throws NullPointerException if a collection, root, key or replacement is null
     * @throws IllegalArgumentException if replacement descriptors differ
     */
    public static List<Tensor> substitute(List<Tensor> outputs, Map<Tensor, Tensor> replacements) {
        return rebind(outputs, replacements, Rebinding.SUBSTITUTE);
    }

    /**
     * Gives zero-input producers, such as constants, fresh identities for one lexical body.
     * Each producer is copied once per call, even when several roots use it. Input leaves
     * and expressions independent of the copied producers retain their identities.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
     * @param outputs ordered roots of the body being constructed
     * @return immutable roots in the same order, with the same descriptors
     * @throws NullPointerException if the list or any root is null
     */
    public static List<Tensor> isolate(List<Tensor> outputs) {
        return rebind(outputs, Map.of(), Rebinding.ISOLATE);
    }

    /**
     * Rebinds atomic operands of the same element type and re-infers the results of
     * shape-independent producers. Pointwise operations and matmul may consume operands
     * with different ranks or extents. A changed descriptor reaching a producer with
     * embedded geometry is rejected rather than reusing geometry from the old point.
     * Runtime branches are re-inferred over fresh formals. Runtime loops preserve unranked
     * carries and independently bound, same-rank varying carries with concrete entry shape
     * changes. Rebinding keeps a stable residual layout.
     * Rebind all observed ports together without replacing them with observations of the old point.
     * Geometry already erased into independent literals is not recoverable from the DAG.
     *
     * @throws IllegalArgumentException if replacement types, operation geometry, or
     *         runtime region signatures are incompatible
     */
    public static List<Tensor> reinfer(List<Tensor> outputs, Map<Tensor, Tensor> replacements) {
        return rebind(outputs, replacements, Rebinding.REINFER);
    }

    private enum Rebinding { SUBSTITUTE, ISOLATE, REINFER }

    private static List<Tensor> rebind(List<Tensor> outputs, Map<Tensor, Tensor> replacements, Rebinding mode) {
        var values = new IdentityHashMap<Tensor, Tensor>();
        boolean changedDescriptors = false;
        for (var entry : replacements.entrySet()) {
            Tensor original = Objects.requireNonNull(entry.getKey(), "original");
            Tensor replacement = Objects.requireNonNull(entry.getValue(), "replacement");
            if (!original.descriptor().equals(replacement.descriptor())) {
                if (mode != Rebinding.REINFER || !original.descriptor().hasSameElementType(replacement.descriptor()))
                    throw new IllegalArgumentException("Replacement descriptor mismatch");
                changedDescriptors = true;
            }
            values.put(original, replacement);
        }
        var pending = new ArrayDeque<Visit>();
        for (Tensor output : outputs) {
            pending.push(new Visit(Objects.requireNonNull(output, "output"), false));
            while (!pending.isEmpty()) {
                Visit visit = pending.pop();
                Tensor value = visit.value();
                if (values.containsKey(value)) continue;
                if (value.provenance().isEmpty()) {
                    values.put(value, value);
                    continue;
                }
                TensorProducer producer = value.provenance().orElseThrow().producer();
                if (!visit.complete()) {
                    pending.push(new Visit(value, true));
                    for (Tensor input : producer.inputs().reversed())
                        if (!values.containsKey(input)) pending.push(new Visit(input, false));
                    continue;
                }
                boolean changed = mode == Rebinding.ISOLATE && producer.inputs().isEmpty();
                boolean reshaped = false;
                for (Tensor input : producer.inputs()) {
                    var bound = values.get(input);
                    if (bound == input) continue;
                    changed = true;
                    if (changedDescriptors && !reshaped) reshaped = !bound.descriptor().equals(input.descriptor());
                }
                TensorProducer rebound = producer;
                if (changed) {
                    if (reshaped && (producer.operation() instanceof StructuredOperation.RuntimeIf
                            || producer.operation() instanceof StructuredOperation.RuntimeLoop)) {
                        for (var outputPort : producer.outputs())
                            if (values.containsKey(outputPort))
                                throw new IllegalArgumentException("Cannot re-infer runtime control with a replaced primal port");
                    }
                    var inputs = new ArrayList<Tensor>(producer.inputs().size());
                    for (Tensor input : producer.inputs()) inputs.add(values.get(input));
                    rebound = reshaped ? reinferProducer(producer, inputs)
                            : producer.rebindSameDescriptors(inputs);
                }
                for (int index = 0; index < producer.outputs().size(); index++)
                    values.putIfAbsent(producer.output(index), rebound.output(index));
            }
        }
        var result = new ArrayList<Tensor>(outputs.size());
        for (Tensor output : outputs) result.add(values.get(output));
        return List.copyOf(result);
    }

    private static TensorProducer reinferProducer(TensorProducer source, List<Tensor> inputs) {
        var rebound = switch (source.operation()) {
            case StructuredOperation.RuntimeIf branch -> {
                var yes = reinferBody(branch.whenTrue(), inputs.subList(1, inputs.size()), 0, null);
                var no = branch.whenTrue() == branch.whenFalse() ? yes
                        : reinferBody(branch.whenFalse(), inputs.subList(1, inputs.size()), 0, null);
                requireSameResiduals(yes, branch.whenTrue());
                if (no != yes) requireSameResiduals(no, branch.whenFalse());
                yield new StructuredOperation.RuntimeIf(yes.body(), no.body());
            }
            case StructuredOperation.RuntimeLoop loop -> reinferLoop(loop, source.inputs(), inputs);
            case StructuredOperation.RandomDraw draw when draw.like() -> RuntimeRegionBindings.rebind(draw, inputs);
            default -> {
                var operation = source.operation();
                if (!shapeIndependent(operation))
                    throw new IllegalArgumentException("Cannot re-infer shape through " + operation.getClass().getSimpleName());
                yield operation;
            }
        };
        var copy = new TensorProducer(rebound, inputs);
        if (copy.outputs().size() != source.outputs().size())
            throw new IllegalArgumentException("Re-inference changes the producer's output ports");
        return copy;
    }

    private static ReboundBody reinferBody(FunctionBody body, List<Tensor> actuals, int firstActual,
                                           boolean[] retainedCarries) {
        var descriptors = body.inputDescriptors();
        int changed = firstActual;
        while (changed < actuals.size()
                && descriptors.get(changed).equals(reboundFormal(descriptors, actuals, retainedCarries, changed))) changed++;
        if (changed == actuals.size()) return new ReboundBody(body, null);
        independentFormalExtents(descriptors);
        var formals = new ArrayList<Tensor>(actuals.size());
        var values = new IdentityHashMap<Tensor, Tensor>(actuals.size() + body.localValues().size());
        boolean retiresExtent = false;
        for (int i = 0; i < actuals.size(); i++) {
            var descriptor = i < changed ? descriptors.get(i) : reboundFormal(descriptors, actuals, retainedCarries, i);
            retiresExtent |= losesExtent(descriptors.get(i), descriptor);
            var formal = Tensor.input(descriptor);
            formals.add(formal);
            values.put(body.formals().get(i), formal);
        }
        for (var source : body.producers()) {
            // Even unchanged local producers belong to the new lexical scope. Preserve
            // their inferred descriptors so anonymous axes of invariant subgraphs stay put.
            var inputs = new ArrayList<Tensor>(source.inputs().size());
            boolean reshaped = false;
            for (var original : source.inputs()) {
                var value = values.get(original);
                inputs.add(value);
                reshaped |= !original.descriptor().equals(value.descriptor());
            }
            if (!reshaped && retiresExtent && !independentOfFormalGeometry(source.operation()))
                throw new IllegalArgumentException("Cannot re-infer runtime control with unbound embedded geometry");
            var copy = reshaped ? reinferProducer(source, inputs) : source.rebindSameDescriptors(inputs);
            for (int i = 0; i < copy.outputs().size(); i++) values.put(source.output(i), copy.output(i));
        }
        var roots = body.outputs().stream().map(values::get).toList();
        var copy = body.retainedValues().isEmpty() ? FunctionBody.recomputing(formals, roots) : new FunctionBody(formals, roots);
        return new ReboundBody(copy, values);
    }

    private static TensorDescriptor reboundFormal(List<TensorDescriptor> formals, List<Tensor> actuals,
                                                  boolean[] retainedCarries, int index) {
        int carry = index - 2;
        // A varying carry formal describes every step, not just the value on entry.
        return retainedCarries != null && carry >= 0 && carry < retainedCarries.length && retainedCarries[carry]
                ? formals.get(index) : actuals.get(index).descriptor();
    }

    private static boolean losesExtent(TensorDescriptor before, TensorDescriptor after) {
        var old = before.shape();
        var shape = after.shape();
        if (old.equals(shape) || !old.isRanked() || old.isFullyStatic()) return false;
        if (!shape.isRanked()) return true;
        for (var axis : old.dimensions())
            if (!(axis instanceof StaticDimension) && !shape.dimensions().contains(axis)) return true;
        return false;
    }

    private static boolean independentOfFormalGeometry(Operation operation) {
        // A constructor may embed a formal extent in its metadata without a DAG edge.
        return switch (operation) {
            case Operation.Full full -> full.shape().isFullyStatic();
            case StructuredOperation.RandomDraw draw -> draw.like() || draw.shape().isFullyStatic();
            case StructuredOperation.RandomUniform draw -> draw.shape().isFullyStatic();
            case StructuredOperation.RandomNormal draw -> draw.shape().isFullyStatic();
            case StructuredOperation.RngState ignored -> true;
            default -> shapeIndependent(operation);
        };
    }

    private static HashSet<Dimension> independentFormalExtents(List<TensorDescriptor> descriptors) {
        var seen = new HashSet<Dimension>();
        for (var descriptor : descriptors) requireIndependentExtents(descriptor, seen);
        return seen;
    }

    private static void requireIndependentExtents(TensorDescriptor descriptor, HashSet<Dimension> seen) {
        if (!descriptor.shape().isRanked()) return;
        for (var axis : descriptor.shape().dimensions()) {
            if (axis instanceof StaticDimension) continue;
            if (!(axis instanceof ExpressionDimension expression
                    && expression.expression() instanceof DimensionExpression.Unknown unknown
                    && unknown.minimum() == 0 && unknown.maximum().isEmpty() && seen.add(axis)))
                throw new IllegalArgumentException("Cannot re-infer runtime control with constrained formal extents");
        }
    }

    private static void requireSameResiduals(ReboundBody rebound, FunctionBody original) {
        if (rebound.body() == original) return;
        var oldSlots = RuntimeRandomResiduals.conditional(original);
        var slots = RuntimeRandomResiduals.conditional(rebound.body());
        if (oldSlots.size() != slots.size()) throw changedRuntimeTape();
        for (int i = 0; i < slots.size(); i++)
            if (rebound.values().get(oldSlots.get(i)) != slots.get(i)) throw changedRuntimeTape();
    }

    private static StructuredOperation.RuntimeLoop reinferLoop(StructuredOperation.RuntimeLoop loop,
                                                                List<Tensor> original, List<Tensor> inputs) {
        var formals = loop.body().inputDescriptors();
        boolean[] retainedCarries = null;
        boolean hasRankedVariation = false;
        for (int i = 0; i < loop.carryCount(); i++) {
            boolean ranked = formals.get(2 + i).shape().isRanked();
            if (ranked && invariantRankedCarry(loop.body(), original, i)) continue;
            if (retainedCarries == null) retainedCarries = new boolean[loop.carryCount()];
            retainedCarries[i] = true;
            if (!ranked) continue;
            hasRankedVariation = true;
            requireVaryingRankedCarry(loop.body(), original, i);
        }
        if (hasRankedVariation) {
            requireIndependentLoopEntries(formals, original, retainedCarries);
            requireStableEntryBindings(original, inputs, retainedCarries);
        }
        var rebound = reinferBody(loop.body(), inputs, 2, retainedCarries);
        for (int i = 0; i < loop.carryCount(); i++) {
            if (!formals.get(2 + i).shape().isRanked()) continue;
            if (retainedCarries != null && retainedCarries[i]) requireVaryingRankedCarry(rebound.body(), inputs, i);
            else if (!invariantRankedCarry(rebound.body(), inputs, i)) throw incompatibleCarry(i);
        }
        if (hasRankedVariation)
            requireIndependentLoopEntries(rebound.body().inputDescriptors(), inputs, retainedCarries);
        // The loop tape depends on the body and carry count, not the initial extents.
        if (rebound.body() == loop.body()) return loop;
        var emissions = rebound.body().outputDescriptors();
        for (int i = 1 + loop.carryCount(); i < emissions.size(); i++) {
            var emission = emissions.get(i);
            if (!emission.shape().isFullyStatic() && !emission.equals(loop.body().outputDescriptors().get(i)))
                throw new IllegalArgumentException("Cannot re-infer runtime loop with a changed symbolic history element");
        }
        var copy = new StructuredOperation.RuntimeLoop(rebound.body(), loop.carryCount(), loop.hasLimit(), loop.usesCondition());
        var oldSlots = RuntimeRandomResiduals.loop(loop);
        var slots = RuntimeRandomResiduals.loop(copy);
        if (oldSlots.size() != slots.size()) throw changedRuntimeTape();
        for (int i = 0; i < slots.size(); i++) {
            var old = oldSlots.get(i);
            var slot = slots.get(i);
            if (old.packed() != slot.packed() || rebound.values().get(old.value()) != slot.value()) throw changedRuntimeTape();
        }
        return copy;
    }

    private static boolean invariantRankedCarry(FunctionBody body, List<Tensor> inputs, int carry) {
        var initial = inputs.get(2 + carry).descriptor();
        return initial.shape().isRanked() && initial.equals(body.inputDescriptors().get(2 + carry))
                && initial.equals(body.outputDescriptors().get(1 + carry));
    }

    private static void requireVaryingRankedCarry(FunctionBody body, List<Tensor> inputs, int carry) {
        var formal = body.inputDescriptors().get(2 + carry).shape();
        var initial = inputs.get(2 + carry).descriptor().shape();
        var next = body.outputDescriptors().get(1 + carry).shape();
        if (!initial.isRanked() || !next.isRanked() || formal.rank() != initial.rank() || formal.rank() != next.rank())
            throw incompatibleCarry(carry);
        for (int axis = 0; axis < formal.rank(); axis++) {
            var extent = formal.dimension(axis);
            if (extent instanceof StaticDimension
                    && (!extent.equals(initial.dimension(axis)) || !extent.equals(next.dimension(axis))))
                throw incompatibleCarry(carry);
        }
    }

    private static void requireIndependentLoopEntries(List<TensorDescriptor> formals, List<Tensor> inputs,
                                                       boolean[] retainedCarries) {
        var seen = independentFormalExtents(formals);
        // The parent binds input extents before invoking the region. An entry must not pin
        // an extent that needs to be bound anew on later steps, or lose a linked constraint.
        for (int i = 0; i < retainedCarries.length; i++)
            if (retainedCarries[i])
                requireIndependentExtents(inputs.get(2 + i).descriptor(), seen);
    }

    private static void requireStableEntryBindings(List<Tensor> original, List<Tensor> inputs,
                                                   boolean[] retainedCarries) {
        for (int i = 0; i < retainedCarries.length; i++) {
            if (!retainedCarries[i]) continue;
            var before = original.get(2 + i).descriptor().shape();
            var after = inputs.get(2 + i).descriptor().shape();
            // Region metadata can read a parent binding without a formal tensor edge.
            if (!before.equals(after) && (before.isRanked() && !before.isFullyStatic()
                    || after.isRanked() && !after.isFullyStatic()))
                throw incompatibleCarry(i);
        }
    }

    private static IllegalArgumentException incompatibleCarry(int carry) {
        return new IllegalArgumentException("Cannot re-infer runtime loop with a shape-varying carry " + carry);
    }

    private static IllegalArgumentException changedRuntimeTape() {
        return new IllegalArgumentException("Re-inference changes the runtime control residual layout");
    }

    private record ReboundBody(FunctionBody body, IdentityHashMap<Tensor, Tensor> values) {}

    private static boolean shapeIndependent(Operation operation) {
        if (operation instanceof StructuredOperation.Dropout || operation instanceof StructuredOperation.DropoutWithMode)
            return true;
        return operation instanceof ElementwiseOperation || operation instanceof LinearOperation.Matmul
                || operation instanceof SpatialOperation.Convolution || operation instanceof SpatialOperation.SameConvolution
                || operation instanceof SpatialOperation.TransposedConvolution || operation instanceof SpatialOperation.DescriptorPool
                || operation instanceof SpatialOperation.IndexedMaxPool
                || operation instanceof IndexOperation.Contiguous || operation instanceof Operation.Add
                || operation instanceof Operation.Sub || operation instanceof Operation.Mul || operation instanceof Operation.Div
                || operation instanceof Operation.Neg || operation instanceof Operation.Reciprocal || operation instanceof Operation.Exp
                || operation instanceof Operation.Log || operation instanceof Operation.Sqrt || operation instanceof Operation.Cast;
    }

    /**
     * Inlines a closed tensor body at fresh operands, rebuilding its local producers even when
     * they have no operands. Unlike {@link #substitute}, descriptors are re-inferred from the
     * actual bindings and local values are not shared between lexical scopes.
     * Closed runtime regions are rebound to the actual capture descriptors.
     */
    public static List<Tensor> inline(FunctionBody body, List<Tensor> inputs) {
        if (body.formals().size() != inputs.size()) throw new IllegalArgumentException("Function body operand count differs");
        var values = new IdentityHashMap<Tensor, Tensor>(inputs.size() + body.producers().size());
        for (int i = 0; i < inputs.size(); i++)
            values.put(body.formals().get(i), Objects.requireNonNull(inputs.get(i), "operand"));
        for (var producer : body.producers()) {
            var actuals = producer.inputs().stream().map(values::get).toList();
            var copy = new TensorProducer(RuntimeRegionBindings.rebind(producer.operation(), actuals), actuals);
            for (int i = 0; i < copy.outputs().size(); i++) values.put(producer.output(i), copy.output(i));
        }
        return body.outputs().stream().map(values::get).toList();
    }

    private record Visit(Tensor value, boolean complete) {}
}
