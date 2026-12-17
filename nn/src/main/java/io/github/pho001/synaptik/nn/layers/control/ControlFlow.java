package io.github.pho001.synaptik.nn.layers.control;

import io.github.pho001.synaptik.nn.internal.EmptyRepeat;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.Function;
import java.util.function.IntFunction;

/**
 * Composes models with conditional execution, static repetition, while loops and scans.
 * Bodies can publish buffer and RNG updates. Parameters are read-only.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="structuredBlocks"}
 */
public final class ControlFlow {
    private ControlFlow() {}

    /**
     * Lazy selection of compatible output tuples; the predicate is a read-only scalar BOOL Model.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callControlFlowConditional0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param predicate read-only scalar BOOL condition with the branch input signature; it must not publish state updates
     * @param whenTrue model executed when the scalar predicate is true; its full output signature must match the false branch
     * @param whenFalse model executed when the scalar predicate is false; its full output signature must match the true branch
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model conditional(String name, Model predicate, Model whenTrue, Model whenFalse) {
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        Objects.requireNonNull(predicate, "predicate");
        Objects.requireNonNull(whenTrue, "whenTrue");
        Objects.requireNonNull(whenFalse, "whenFalse");
        if (!whenTrue.inputDescriptors().equals(whenFalse.inputDescriptors())
                || !whenTrue.outputDescriptors().equals(whenFalse.outputDescriptors()))
            throw new IllegalArgumentException("Conditional branches must have identical input/output descriptors");
        if (!predicate.inputDescriptors().equals(whenTrue.inputDescriptors()))
            throw new IllegalArgumentException("Conditional predicate inputs must match the branches");
        if (predicate.outputDescriptors().size() != 1
                || predicate.outputDescriptor().dataType() != DataType.BOOL
                || predicate.outputDescriptor().shape().rank() != 0)
            throw new IllegalArgumentException("Conditional predicate must return one scalar BOOL");
        var state = new ControlState(whenTrue.precision());
        state.add(name + "/predicate", predicate);
        state.add(name + "/true", whenTrue);
        state.add(name + "/false", whenFalse);
        Model.Definition definition = (inputs, bindings, mode) -> {
            var predicateUpdates = new LinkedHashMap<String, Tensor>();
            Tensor condition = state.forward(predicate, inputs, bindings, mode, predicateUpdates).output();
            if (!predicateUpdates.isEmpty())
                throw new IllegalArgumentException("Conditional predicate cannot publish state updates");
            Branch trueBranch = trace(state, whenTrue, mode);
            Branch falseBranch = trace(state, whenFalse, mode);
            var merged = new LinkedHashMap<>(trueBranch.updates());
            merged.putAll(falseBranch.updates());
            List<String> updated = state.updatedNames(merged);
            var operands = new ArrayList<>(inputs);
            for (StateEntry entry : state.entries()) operands.add(bindings.get(entry.name()));
            List<Tensor> results = If.apply(condition, operands,
                    trueBranch.body(updated), falseBranch.body(updated));
            int outputCount = whenTrue.outputDescriptors().size();
            var updates = new LinkedHashMap<String, Tensor>();
            for (int i = 0; i < updated.size(); i++) updates.put(updated.get(i), results.get(outputCount + i));
            return new ForwardResult(results.subList(0, outputCount), updates);
        };
        return state.finish(name, "Conditional", whenTrue.inputDescriptors(), definition,
                List.of(state.child(name + "/predicate", predicate), state.child(name + "/true", whenTrue),
                        state.child(name + "/false", whenFalse)), Map.of());
    }

    /**
     * Constructs a lazy scalar-BOOL branch with identical branch tuple descriptors and explicitly threaded state.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callControlFlowConditional1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param predicate read-only scalar BOOL condition with the branch input signature; it must not publish state updates
     * @param whenTrue model executed when the scalar predicate is true; its full output signature must match the false branch
     * @param whenFalse model executed when the scalar predicate is false; its full output signature must match the true branch
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model conditional(String name, Function<List<Tensor>, Tensor> predicate,
                                    Model whenTrue, Model whenFalse) {
        return conditional(name, ControlState.predicate(whenTrue, predicate), whenTrue, whenFalse);
    }

    /**
     * Statically repeats a tuple-preserving block with shared state, including the zero-count identity.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callControlFlowRepeat0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param count number of static repetitions; a shared block permits zero, while a factory requires a positive count
     * @param block tuple-preserving model reused at each repetition; shared state is threaded between invocations
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model repeat(String name, int count, Model block) {
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        Objects.requireNonNull(block, "block");
        if (count < 0) throw new IllegalArgumentException("Repeat count must be nonnegative");
        requireRepeatBoundary(name, block);
        if (count == 0) return EmptyRepeat.model(name, block.precision(), block.inputDescriptors());
        return repeat(name, Collections.nCopies(count, block), block, "shared");
    }

    /**
     * Constructs one block per index, once; count must be positive to determine the boundary.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callControlFlowRepeat1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param count number of static repetitions; a shared block permits zero, while a factory requires a positive count
     * @param factory construction-time callback invoked once per zero-based repetition index; fresh models give independent state
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model repeat(String name, int count, IntFunction<Model> factory) {
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        Objects.requireNonNull(factory, "factory");
        if (count <= 0) throw new IllegalArgumentException("Factory repeat count must be positive");
        var blocks = new ArrayList<Model>(count);
        for (int i = 0; i < count; i++) blocks.add(Objects.requireNonNull(factory.apply(i), "factory result"));
        return repeat(name, List.copyOf(blocks), blocks.getFirst(), "factory");
    }

    /**
     * Body inputs are carry followed by read-only invariants; outputs are the next carry.
     * Changed buffers/RNG are threaded internally. The condition must not publish updates.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callControlFlowWhileLoop0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param carryCount number of leading public carry ports; while requires at least one, scan permits zero
     * @param condition read-only scalar BOOL loop condition over carry followed by invariants; it must not publish updates
     * @param body closed loop body taking carry then invariants and returning exactly descriptor-matching next carry
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model whileLoop(String name, int carryCount, Model condition, Model body) {
        StateEntry.validateName(name);
        Objects.requireNonNull(condition, "condition");
        Objects.requireNonNull(body, "body");
        if (carryCount < 1 || carryCount > body.inputDescriptors().size()
                || body.outputDescriptors().size() != carryCount)
            throw new IllegalArgumentException("whileLoop requires at least one carry and exactly next-carry outputs");
        requireCarry(body, carryCount);
        if (!condition.inputDescriptors().equals(body.inputDescriptors()))
            throw new IllegalArgumentException("whileLoop condition and body inputs must match");
        if (!condition.outputDescriptors().equals(List.of(new TensorDescriptor(DataType.BOOL, Shape.scalar()))))
            throw new IllegalArgumentException("whileLoop condition must return exactly one scalar BOOL");

        var state = new ControlState(body.precision());
        state.add(name + "/body", body);
        state.add(name + "/condition", condition);
        return state.finish(name, "While", body.inputDescriptors(), (actualInputs, actualState, mode) -> {
            List<Tensor> inputs = ControlState.inputs(body.inputDescriptors());
            Map<String, Tensor> values = state.formals();
            List<Tensor> conditionInputs = ControlState.inputs(body.inputDescriptors());
            Map<String, Tensor> conditionValues = state.formals();
            var conditionUpdates = new LinkedHashMap<String, Tensor>();
            ForwardResult predicate = state.forward(condition, conditionInputs, conditionValues, mode, conditionUpdates);
            if (!conditionUpdates.isEmpty())
                throw new IllegalArgumentException("whileLoop condition must not publish state updates");
            var updates = new LinkedHashMap<String, Tensor>();
            ForwardResult next = state.forward(body, inputs, values, mode, updates);
            StatePartition partition = partition(state, updates);
            var formals = new ArrayList<>(inputs.subList(0, carryCount));
            appendState(formals, partition.updated(), values);
            formals.addAll(inputs.subList(carryCount, inputs.size()));
            appendState(formals, partition.invariant(), values);
            var outputs = new ArrayList<>(next.outputs());
            appendState(outputs, partition.updated(), updates);
            var conditionFormals = new ArrayList<>(conditionInputs.subList(0, carryCount));
            appendState(conditionFormals, partition.updated(), conditionValues);
            conditionFormals.addAll(conditionInputs.subList(carryCount, conditionInputs.size()));
            appendState(conditionFormals, partition.invariant(), conditionValues);
            FunctionBody conditionBody = new FunctionBody(conditionFormals, TensorExpressions.isolate(predicate.outputs()));
            FunctionBody loopBody = new FunctionBody(formals, TensorExpressions.isolate(outputs));
            var carry = new ArrayList<>(actualInputs.subList(0, carryCount));
            appendState(carry, partition.updated(), actualState);
            var invariants = new ArrayList<>(actualInputs.subList(carryCount, actualInputs.size()));
            appendState(invariants, partition.invariant(), actualState);
            List<Tensor> result = While.apply(carry, invariants, conditionBody, loopBody);
            return new ForwardResult(result.subList(0, carryCount),
                    finalUpdates(partition.updated(), result, carryCount));
        }, List.of(state.child(name + "/condition", condition), state.child(name + "/body", body)),
                Map.of("carryCount", Integer.toString(carryCount)));
    }

    /**
     * Constructs a closed loop over leading carry ports and read-only invariants, with explicit mutable-state carry.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callControlFlowWhileLoop1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param carryCount number of leading public carry ports; while requires at least one, scan permits zero
     * @param condition read-only scalar BOOL loop condition over carry followed by invariants; it must not publish updates
     * @param body closed loop body taking carry then invariants and returning exactly descriptor-matching next carry
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model whileLoop(String name, int carryCount, Function<List<Tensor>, Tensor> condition, Model body) {
        return whileLoop(name, carryCount, ControlState.predicate(body, condition), body);
    }

    /**
     * Step inputs: carry, sequence slices, read-only invariants. Step outputs: next carry, emissions.
     * The supplied descriptors describe full sequences with a common static time extent at
     * sequenceAxis. Returned outputs are final carry followed by time-major emitted sequences.
     * Reverse traversal preserves original time positions in emissions; zero steps preserve state.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callControlFlowScan0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param step scan body taking carry, sequence slices and invariants, returning next carry followed by emissions
     * @param carryCount number of leading public carry ports; while requires at least one, scan permits zero
     * @param sequences descriptors of full sequences, not slices; their selected static time extents must agree
     * @param sequenceAxis time axis of each full sequence, with negative axes normalized per rank; emissions are always time-major
     * @param reverse whether to traverse time backward while preserving original time positions in emitted sequences
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model scan(String name, Model step, int carryCount, List<TensorDescriptor> sequences,
                             int sequenceAxis, boolean reverse) {
        StateEntry.validateName(name);
        Objects.requireNonNull(step, "step");
        sequences = List.copyOf(sequences);
        if (carryCount < 0 || sequences.isEmpty()
                || carryCount > step.outputDescriptors().size()
                || carryCount > step.inputDescriptors().size() - sequences.size())
            throw new IllegalArgumentException("scan requires sequences and matching carry inputs/outputs");
        requireCarry(step, carryCount);
        var descriptors = new ArrayList<>(step.inputDescriptors());
        var permutations = new ArrayList<int[]>();
        long time = -1;
        for (int index = 0; index < sequences.size(); index++) {
            TensorDescriptor sequence = sequences.get(index);
            Shape shape = sequence.shape();
            if (sequenceAxis < -shape.rank() || sequenceAxis >= shape.rank())
                throw new IllegalArgumentException("scan time axis is outside sequence rank at " + index);
            int axis = shape.normalizeAxis(sequenceAxis);
            Dimension extent = shape.dimension(axis);
            if (!extent.isStatic()) throw new IllegalArgumentException("scan requires a static time extent");
            long size = extent.staticSize().orElseThrow();
            if (time != -1 && size != time)
                throw new IllegalArgumentException("scan sequences must have the same time extent");
            time = size;
            var dimensions = new ArrayList<>(shape.dimensions());
            dimensions.remove(axis);
            TensorDescriptor sliced = new TensorDescriptor(sequence.dataType(),
                    Shape.ofDimensions(dimensions.toArray(Dimension[]::new)));
            if (!sliced.equals(step.inputDescriptors().get(carryCount + index)))
                throw new IllegalArgumentException("scan sequence slice descriptor mismatch at " + index);
            descriptors.set(carryCount + index, sequence);
            int[] permutation = new int[shape.rank()];
            permutation[0] = axis;
            for (int source = 0, target = 1; source < shape.rank(); source++)
                if (source != axis) permutation[target++] = source;
            permutations.add(permutation);
        }
        int sequenceCount = sequences.size();
        int invariantStart = carryCount + sequenceCount;
        var state = new ControlState(step.precision());
        state.add(name + "/step", step);
        return state.finish(name, "Scan", List.copyOf(descriptors), (actualInputs, actualState, mode) -> {
            List<Tensor> inputs = ControlState.inputs(step.inputDescriptors());
            Map<String, Tensor> values = state.formals();
            var updates = new LinkedHashMap<String, Tensor>();
            ForwardResult next = state.forward(step, inputs, values, mode, updates);
            StatePartition partition = partition(state, updates);
            var carry = new ArrayList<>(inputs.subList(0, carryCount));
            appendState(carry, partition.updated(), values);
            var invariants = new ArrayList<>(inputs.subList(invariantStart, inputs.size()));
            appendState(invariants, partition.invariant(), values);
            var nextCarry = new ArrayList<>(next.outputs().subList(0, carryCount));
            appendState(nextCarry, partition.updated(), updates);
            var roots = new ArrayList<>(nextCarry);
            roots.addAll(next.outputs().subList(carryCount, next.outputs().size()));
            List<Tensor> isolated = TensorExpressions.isolate(roots);
            var body = new ScanBody(carry, inputs.subList(carryCount, invariantStart), invariants,
                    isolated.subList(0, nextCarry.size()), isolated.subList(nextCarry.size(), isolated.size()));
            var actualCarry = new ArrayList<>(actualInputs.subList(0, carryCount));
            appendState(actualCarry, partition.updated(), actualState);
            var fullSequences = new ArrayList<Tensor>(sequenceCount);
            for (int index = 0; index < sequenceCount; index++) {
                Tensor sequence = actualInputs.get(carryCount + index);
                int[] permutation = permutations.get(index);
                fullSequences.add(permutation[0] == 0 ? sequence : sequence.permute(permutation));
            }
            var actualInvariants = new ArrayList<>(actualInputs.subList(invariantStart, actualInputs.size()));
            appendState(actualInvariants, partition.invariant(), actualState);
            var result = Scan.apply(actualCarry, fullSequences, actualInvariants, body, reverse);
            var outputs = new ArrayList<>(result.finalCarry().subList(0, carryCount));
            outputs.addAll(result.outputs());
            return new ForwardResult(outputs,
                    finalUpdates(partition.updated(), result.finalCarry(), carryCount));
        }, List.of(state.child(name + "/step", step)), Map.of("carryCount", Integer.toString(carryCount),
                "sequenceCount", Integer.toString(sequenceCount), "sequenceAxis", Integer.toString(sequenceAxis),
                "reverse", Boolean.toString(reverse), "emissionAxis", "0"));
    }

    private static Model repeat(String name, List<Model> blocks, Model boundary, String sharing) {
        var state = new ControlState(boundary.precision());
        var children = new ArrayList<ModelStructure>();
        for (int i = 0; i < blocks.size(); i++) {
            Model block = blocks.get(i);
            requireRepeatBoundary(name, block);
            if (!block.inputDescriptors().equals(boundary.inputDescriptors()))
                throw new IllegalArgumentException("Repeat blocks must have identical tuple descriptors");
            String scope = name + "/" + i;
            state.add(scope, block);
            children.add(state.child(scope, block));
        }
        Model.Definition definition = (inputs, bindings, mode) -> {
            List<Tensor> values = inputs;
            var updates = new LinkedHashMap<String, Tensor>();
            for (Model block : blocks) values = state.forward(block, values, bindings, mode, updates).outputs();
            return new ForwardResult(values, updates);
        };
        return state.finish(name, "Repeat", boundary.inputDescriptors(), definition, children,
                Map.of("count", Integer.toString(blocks.size()), "sharing", sharing));
    }

    private static void requireRepeatBoundary(String name, Model block) {
        var inputs = block.inputDescriptors();
        var outputs = block.outputDescriptors();
        if (!inputs.equals(outputs))
            throw new IllegalArgumentException("Repeat " + name + " takes " + describePorts(inputs) + " and returns " + describePorts(outputs)
                    + ". The output must match the input for the next repetition.");
    }

    private static List<String> describePorts(List<TensorDescriptor> descriptors) {
        return descriptors.stream().map(port -> port.dataType() + " " + port.shape()).toList();
    }

    private static Branch trace(ControlState state, Model model, ForwardMode mode) {
        List<Tensor> inputs = ControlState.inputs(model.inputDescriptors());
        Map<String, Tensor> values = state.formals();
        var formals = new ArrayList<>(inputs);
        formals.addAll(values.values());
        var updates = new LinkedHashMap<String, Tensor>();
        ForwardResult result = state.forward(model, inputs, values, mode, updates);
        return new Branch(formals, values, result.outputs(), updates);
    }

    private record Branch(List<Tensor> formals, Map<String, Tensor> values, List<Tensor> outputs,
                          Map<String, Tensor> updates) {
        FunctionBody body(List<String> updated) {
            var results = new ArrayList<>(outputs);
            for (String name : updated) results.add(updates.getOrDefault(name, values.get(name)));
            return new FunctionBody(formals, TensorExpressions.isolate(results));
        }
    }

    private static void requireCarry(Model body, int carryCount) {
        for (int index = 0; index < carryCount; index++)
            if (!body.inputDescriptors().get(index).equals(body.outputDescriptors().get(index)))
                throw new IllegalArgumentException("Loop carry descriptor mismatch at " + index);
    }

    private static StatePartition partition(ControlState state, Map<String, Tensor> updates) {
        List<String> updated = state.updatedNames(updates);
        var changed = new HashSet<>(updated);
        List<String> invariant = state.entries().stream().map(StateEntry::name)
                .filter(name -> !changed.contains(name)).toList();
        return new StatePartition(updated, invariant);
    }

    private static void appendState(List<Tensor> target, List<String> names, Map<String, Tensor> values) {
        for (String name : names) target.add(Objects.requireNonNull(values.get(name), "Missing state: " + name));
    }

    private static Map<String, Tensor> finalUpdates(List<String> names, List<Tensor> result, int offset) {
        var updates = new LinkedHashMap<String, Tensor>();
        for (int index = 0; index < names.size(); index++) updates.put(names.get(index), result.get(offset + index));
        return updates;
    }

    private record StatePartition(List<String> updated, List<String> invariant) {}
}
