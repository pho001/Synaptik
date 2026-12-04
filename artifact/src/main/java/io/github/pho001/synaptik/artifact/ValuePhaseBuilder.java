package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateSchema;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/** Builds one structured phase using typed, phase-local publication references. */
public final class ValuePhaseBuilder {
    private final StateSchema schema;
    private final Map<String, StoredValue> stored;
    private final Map<String, StateEntry> reads = new LinkedHashMap<>();
    private final Map<String, ValueType> slotTypes;
    private final Map<String, StructuredGraph.Port> defined = new LinkedHashMap<>();
    private final List<StructuredGraph.Port> inputs = new ArrayList<>();
    private final List<StructuredGraph.Step> steps = new ArrayList<>();
    private final List<StructuredGraph.Port> outputs = new ArrayList<>();
    private final Map<String, StructuredGraph.Port> writes = new LinkedHashMap<>();
    private int defaults;
    private int serial;

    ValuePhaseBuilder(StateSchema schema, Map<String, StoredValue> stored, Map<String, ValueType> views) {
        this.schema = schema;
        this.stored = Map.copyOf(stored);
        this.slotTypes = new LinkedHashMap<>(views);
    }

    /** Adds a required argument in declaration order. */
    public StructuredGraph.Port input(String name, ValueType type) {
        var port = new StructuredGraph.Port(name, type);
        define(port);
        inputs.add(port);
        return port;
    }

    /** Reads a private state slot using its declared tensor, text or sparse type. */
    public StructuredGraph.Port state(String name, String slot) {
        return state(name, slot, storageType(slot));
    }

    /** Reads a private slot using an explicit logical view (for example, complex interleaved storage). */
    public StructuredGraph.Port state(String name, String slot, ValueType type) {
        return read(name, slot, type, -1);
    }

    /** Adds a named override; omitting it reads the current slot without implicitly writing it. */
    public StructuredGraph.Port defaultInput(String name, String slot) {
        return defaultInput(name, slot, storageType(slot));
    }

    /** Adds a named override with an explicit logical storage view. */
    public StructuredGraph.Port defaultInput(String name, String slot, ValueType type) {
        var port = read(name, slot, type, inputs.size() + defaults);
        defaults++;
        return port;
    }

    private ValueType storageType(String slot) {
        var declared = slotTypes.get(slot);
        if (declared != null) return declared;
        var value = stored.get(slot);
        return value == null ? new ValueType.Tensor(schema.entry(slot).descriptor()) : value.type();
    }

    private StructuredGraph.Port read(String name, String slot, ValueType type, int position) {
        var port = new StructuredGraph.Port(name, type);
        var value = stored.get(slot);
        if (value != null) {
            requireSlotType(slot, value.type(), type);
            operation(new StructuredGraph.StoredInput(port, slot, value.type(), position));
        } else {
            var entry = schema.entry(slot);
            StatefulTraining.requireStorageView(entry, type);
            var previous = slotTypes.get(slot);
            if (previous != null) requireSlotType(slot, previous, type);
            define(port);
            slotTypes.put(slot, type);
            reads.put(slot, entry);
            String literalName;
            do literalName = "training_storage_" + serial++; while (defined.containsKey(literalName));
            var literal = new StructuredGraph.Port(literalName, type);
            define(literal);
            steps.add(new StructuredGraph.ValueConstant(literal, List.of(), List.of(slot)));
            steps.add(new StructuredGraph.Builtin(position < 0 ? StructuredGraph.Kind.STATE_VALUE : StructuredGraph.Kind.DEFAULT_INPUT,
                    List.of(literalName), List.of(port), Math.max(position, 0), false));
        }
        return port;
    }

    /** Appends a native structured instruction; its returned ports are the exact SSA definitions. */
    public List<StructuredGraph.Port> operation(StructuredGraph.Step step) {
        step.outputs().forEach(this::define);
        collectState(step);
        steps.add(step);
        return step.outputs();
    }

    private void collectState(StructuredGraph.Step step) {
        switch (step) {
            case StructuredGraph.Annotated annotated -> collectState(annotated.operation());
            case StructuredGraph.Kernel kernel -> kernel.stateNames().values()
                    .forEach(slot -> reads.put(slot, schema.entry(slot)));
            case StructuredGraph.ValueConstant literal -> literal.stateNames()
                    .forEach(slot -> reads.put(slot, schema.entry(slot)));
            case StructuredGraph.If branch -> {
                branch.whenTrue().steps().forEach(this::collectState);
                branch.whenFalse().steps().forEach(this::collectState);
            }
            case StructuredGraph.Loop loop -> loop.body().steps().forEach(this::collectState);
            case StructuredGraph.Scan scan -> scan.body().steps().forEach(this::collectState);
            case StructuredGraph.SequenceMap map -> map.body().steps().forEach(this::collectState);
            default -> { }
        }
    }

    /** Publishes a phase-local value to the caller. */
    public ValuePhaseBuilder publish(StructuredGraph.Port value) {
        requireDefined(value);
        outputs.add(value);
        return this;
    }

    /** Binds a write to this exact phase-local definition, reusing a public result when possible. */
    public ValuePhaseBuilder write(String slot, StructuredGraph.Port value) {
        requireDefined(value);
        var expected = storageType(slot);
        if (expected instanceof ValueType.Tensor ? !expected.accepts(value.type()) : !expected.equals(value.type()))
            throw new IllegalArgumentException("Incompatible training result for " + slot + ": " + value.type());
        if (writes.putIfAbsent(slot, value) != null)
            throw new IllegalArgumentException("Duplicate state write: " + slot);
        return this;
    }

    /** Freezes the ordinary structured IR with private updates appended after public results. */
    public StatefulTraining.ValueStep build() {
        var publications = new ArrayList<>(outputs);
        var updates = new LinkedHashMap<String, Integer>();
        writes.forEach((slot, port) -> {
            int index = publications.indexOf(port);
            if (index < 0) {
                index = publications.size();
                publications.add(port);
            }
            updates.put(slot, index);
        });
        var root = new StructuredGraph.Block(inputs, steps, publications, Optional.empty());
        return new StatefulTraining.ValueStep(new StructuredGraph(root, new StateSchema(List.copyOf(reads.values()))),
                outputs.size(), Map.of(), updates);
    }

    private static void requireSlotType(String slot, ValueType expected, ValueType actual) {
        if (!expected.equals(actual))
            throw new IllegalArgumentException("State view for " + slot + " must be " + expected + ", not " + actual);
    }

    private void define(StructuredGraph.Port port) {
        if (defined.putIfAbsent(port.name(), port) != null)
            throw new IllegalArgumentException("Duplicate phase-local definition: " + port.name());
    }

    private void requireDefined(StructuredGraph.Port port) {
        if (defined.get(port.name()) != port)
            throw new IllegalArgumentException("Result is not a definition in this phase: " + port.name());
    }
}
