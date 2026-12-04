package io.github.pho001.synaptik.tensor.internal;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Set;

/** Candidate tape values for RNG producers and the host-directed regions that enclose them. */
public final class RuntimeRandomResiduals {
    public static final int PACKED_WIDTH = 4;

    private RuntimeRandomResiduals() {}

    /**
     * A recomputing compiled If has no residual ABI. In a runtime scope, give random
     * branches a tape before the enclosing producer infers its result ports.
     * Compiled branches with explicit retained ports keep those ports unchanged.
     */
    public static FunctionBody forReplay(FunctionBody body) {
        IdentityHashMap<Tensor, Tensor> replacements = null;
        for (var producer : body.producers()) {
            Operation operation = producer.operation();
            if (operation instanceof StructuredOperation.If branch && branch.whenTrue().retainedValues().isEmpty()
                    && branch.whenFalse().retainedValues().isEmpty()) {
                var yes = forReplay(branch.whenTrue());
                var no = forReplay(branch.whenFalse());
                var effects = new IdentityHashMap<TensorProducer, Boolean>();
                if (hasRandom(yes, effects) || hasRandom(no, effects)) operation = new StructuredOperation.RuntimeIf(yes, no);
            }
            var inputs = producer.inputs();
            List<Tensor> rebound = null;
            if (replacements != null) {
                for (int i = 0; i < inputs.size(); i++) {
                    var replacement = replacements.get(inputs.get(i));
                    if (replacement == null) continue;
                    if (rebound == null) rebound = new ArrayList<>(inputs);
                    rebound.set(i, replacement);
                }
            }
            if (operation == producer.operation() && rebound == null) continue;
            var copy = new TensorProducer(operation, rebound == null ? inputs : rebound);
            if (replacements == null) replacements = new IdentityHashMap<>();
            for (int i = 0; i < producer.outputs().size(); i++) replacements.put(producer.output(i), copy.output(i));
        }
        if (replacements == null) return body;
        var outputs = new ArrayList<Tensor>(body.outputs().size());
        for (var value : body.outputs()) outputs.add(replacements.getOrDefault(value, value));
        return body.retainedValues().isEmpty() ? FunctionBody.recomputing(body.formals(), outputs)
                : new FunctionBody(body.formals(), outputs);
    }

    public static List<Tensor> conditional(FunctionBody body) {
        return missing(body, 0);
    }

    public record LoopSlot(Tensor value, int firstOutput, boolean packed) {
        public int width() { return packed ? PACKED_WIDTH : 1; }
    }

    public static List<LoopSlot> loop(StructuredOperation.RuntimeLoop loop) {
        var body = loop.body();
        // Final carries are not histories; only authored emissions can supply per-step residuals.
        var values = missing(body, 1 + loop.carryCount());
        if (values.isEmpty()) return List.of();
        // A changed evaluation point can bind captures with different descriptors. Never use
        // an accidentally static capture-derived shape to change the physical tape ABI.
        var dependsOnCapture = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
        dependsOnCapture.addAll(body.formals().subList(2 + loop.carryCount(), body.formals().size()));
        if (!dependsOnCapture.isEmpty()) {
            for (var producer : body.producers())
                if (producer.inputs().stream().anyMatch(dependsOnCapture::contains)) dependsOnCapture.addAll(producer.outputs());
        }
        var result = new ArrayList<LoopSlot>(values.size());
        var packed = new ArrayList<Tensor>();
        int first = body.outputs().size() - 1;
        for (var value : values) {
            if (value.descriptor().shape().isFullyStatic() && !dependsOnCapture.contains(value))
                result.add(new LoopSlot(value, first++, false));
            else packed.add(value);
        }
        for (var value : packed) {
            result.add(new LoopSlot(value, first, true));
            first += PACKED_WIDTH;
        }
        return List.copyOf(result);
    }

    private static List<Tensor> missing(FunctionBody body, int firstPublished) {
        var effects = new IdentityHashMap<TensorProducer, Boolean>();
        if (!hasRandom(body, effects)) return List.of();
        var known = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
        known.addAll(body.outputs().subList(firstPublished, body.outputs().size()));
        var missing = new ArrayList<Tensor>();
        for (var output : body.outputs()) retain(output, known, missing, effects);
        for (var producer : body.producers())
            for (var operand : producer.inputs()) retain(operand, known, missing, effects);
        return List.copyOf(missing);
    }

    private static void retain(Tensor value, Set<Tensor> known, List<Tensor> missing,
                               IdentityHashMap<TensorProducer, Boolean> effects) {
        var source = value.provenance().orElse(null);
        if (source == null) return;
        var producer = source.producer();
        if (isSource(producer)) {
            add(value, known, missing);
            if (source.outputIndex() == 0 && hasMask(producer)) add(producer.output(1), known, missing);
        } else if (isNestedRegion(producer, effects)) {
            if (producer.operation() instanceof StructuredOperation.RuntimeIf || producer.operation() instanceof StructuredOperation.If)
                add(producer.inputs().getFirst(), known, missing);
            // Only the VJP-selected slots are emitted by capture, in this ABI order.
            for (var output : producer.outputs()) add(output, known, missing);
        }
    }

    private static void add(Tensor value, Set<Tensor> known, List<Tensor> missing) {
        if (!value.descriptor().hasLogicalFormat() && known.add(value)) missing.add(value);
    }

    public static boolean isSource(TensorProducer producer) {
        var operation = producer.operation();
        return operation instanceof StructuredOperation.RandomUniform
                || operation instanceof StructuredOperation.RandomNormal
                || operation instanceof StructuredOperation.RandomDraw
                || hasMask(producer);
    }

    public static boolean isNestedRegion(TensorProducer producer) {
        var operation = producer.operation();
        return (operation instanceof StructuredOperation.RuntimeIf || operation instanceof StructuredOperation.RuntimeLoop
                || operation instanceof StructuredOperation.If || operation instanceof StructuredOperation.Scan)
                && isNestedRegion(producer, new IdentityHashMap<>());
    }

    private static boolean isNestedRegion(TensorProducer producer, IdentityHashMap<TensorProducer, Boolean> effects) {
        var found = effects.get(producer);
        if (found != null) return found;
        boolean value;
        if (producer.operation() instanceof StructuredOperation.RuntimeIf branch)
            value = hasRandom(branch.whenTrue(), effects) || hasRandom(branch.whenFalse(), effects);
        else if (producer.operation() instanceof StructuredOperation.RuntimeLoop loop)
            value = hasRandom(loop.body(), effects);
        else if (producer.operation() instanceof StructuredOperation.Scan scan)
            value = hasRandom(scan.body().producers(), effects);
        else if (producer.operation() instanceof StructuredOperation.If branch)
            value = (!branch.whenTrue().retainedValues().isEmpty() || !branch.whenFalse().retainedValues().isEmpty())
                    && (hasRandom(branch.whenTrue(), effects) || hasRandom(branch.whenFalse(), effects));
        else return false;
        effects.put(producer, value);
        return value;
    }

    private static boolean hasRandom(FunctionBody body, IdentityHashMap<TensorProducer, Boolean> effects) {
        return hasRandom(body.producers(), effects);
    }

    private static boolean hasRandom(List<TensorProducer> producers, IdentityHashMap<TensorProducer, Boolean> effects) {
        for (var producer : producers)
            if (isSource(producer) || isNestedRegion(producer, effects)) return true;
        return false;
    }

    /** Fixed slots can be stacked by an enclosing loop, even when the owning branch was inactive. */
    public static Shape inactiveShape(Tensor value) {
        var shape = value.descriptor().shape();
        return shape.isFullyStatic() ? shape : Shape.scalar();
    }

    public static boolean hasMask(TensorProducer producer) {
        return producer.operation() instanceof StructuredOperation.Dropout
                || producer.operation() instanceof StructuredOperation.DropoutWithMode;
    }
}
