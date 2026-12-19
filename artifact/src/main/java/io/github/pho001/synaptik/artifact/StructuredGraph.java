package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.TreeMap;

/** Storage-free structured inference with lexical SSA regions and provider-compiled tensor kernels. */
public record StructuredGraph(Block root, StateSchema schema) {
    public StructuredGraph {
        Objects.requireNonNull(root, "root");
        Objects.requireNonNull(schema, "schema");
    }

    /**
     * Lists named public replacements of stored defaults; private initializers are excluded.
     * A sparse default feeding a dense port accepts the corresponding dense type and shape.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenModelPrograms"}
     * @return immutable map from override name to logical type, in public input position order
     */
    public Map<String, ValueType> overrideInputTypes() {
        if (root.steps().stream().noneMatch(step -> step instanceof Builtin input && input.kind() == Kind.DEFAULT_INPUT
                || step instanceof StoredInput stored && stored.position() >= 0)) return Map.of();
        var known = new HashMap<String, ValueType>();
        var indexed = new TreeMap<Integer, Port>();
        for (var declared : root.steps()) {
            var step = declared instanceof Annotated annotation ? annotation.operation() : declared;
            if (step instanceof Builtin input && input.kind() == Kind.DEFAULT_INPUT) {
                var output = input.outputs().getFirst();
                indexed.put(input.axis(), new Port(output.name(), overrideType(output.type(), known.get(input.inputs().getFirst()))));
            } else if (step instanceof StoredInput input && input.position() >= 0) {
                var output = input.output();
                indexed.put(input.position(), new Port(output.name(), overrideType(output.type(), input.storageType())));
            } else if (step instanceof ValueConstant literal) {
                known.put(literal.output().name(), literal.output().type());
            }
        }
        var types = new LinkedHashMap<String, ValueType>(indexed.size());
        indexed.values().forEach(port -> types.put(port.name(), port.type()));
        return Collections.unmodifiableMap(types);
    }

    private static ValueType overrideType(ValueType output, ValueType storage) {
        if (!(output instanceof ValueType.SparseTensor)) {
            if (storage instanceof ValueType.Sparse numeric) return new ValueType.Tensor(numeric.descriptor());
            if (storage instanceof ValueType.SparseSpecial special) return special.tensor();
        }
        return storage;
    }

    /** A typed name, either a definition or an ordered result reference. */
    public record Port(String name, ValueType type) {
        public Port {
            requireName(name);
            Objects.requireNonNull(type, "type");
        }
    }

    /** Formal inputs and ordered operations followed by references to region results. */
    public record Block(List<Port> inputs, List<Step> steps, List<Port> outputs,
                        Optional<GraphAnnotations.Region> description, List<GraphAnnotations.Quantization> quantization) {
        public Block {
            inputs = List.copyOf(inputs);
            steps = List.copyOf(steps);
            outputs = List.copyOf(outputs);
            Objects.requireNonNull(description, "description");
            quantization = List.copyOf(quantization);
            var annotated = new java.util.HashSet<String>();
            for (var binding : quantization)
                if (!annotated.add(binding.tensor())) throw new IllegalArgumentException("Duplicate quantization annotation: " + binding.tensor());
        }

        public Block(List<Port> inputs, List<Step> steps, List<Port> outputs, Optional<GraphAnnotations.Region> description) {
            this(inputs, steps, outputs, description, List.of());
        }

        public Block(List<Port> inputs, List<Step> steps, List<Port> outputs) {
            this(inputs, steps, outputs, Optional.empty());
        }
    }

    /** An instruction defines its outputs only after all inputs and nested regions have run. */
    public sealed interface Step permits Kernel, Builtin, If, Loop, Scan, SequenceMap, ValueConstant, ValueOperation,
            Annotated, StoredInput {
        List<Port> outputs();
    }

    /** Kernel node indices are local; a host instruction uses node 0 and named sharding ports. */
    public record Annotated(Step operation, GraphAnnotations descriptions, List<String> ports) implements Step {
        public Annotated {
            Objects.requireNonNull(operation, "operation");
            Objects.requireNonNull(descriptions, "descriptions");
            ports = names(ports);
            if (operation instanceof Annotated || operation instanceof StoredInput || operation instanceof Builtin b
                    && (b.kind() == Kind.DEFAULT_INPUT || b.kind() == Kind.STATE_VALUE)
                    || descriptions.nodes().isEmpty() || (operation instanceof Kernel
                    ? !ports.isEmpty() : descriptions.exportGraph().isPresent()
                            || !descriptions.nodes().keySet().equals(java.util.Set.of(0))))
                throw new IllegalArgumentException("Invalid structured instruction annotations");
        }

        @Override public List<Port> outputs() { return operation.outputs(); }
    }

    /** A tensor-only kernel; stateNames translates its state links, which may write only private RNG state.
     * Private forward roots may also bind axes of dimension validations without publishing their data.
     * A kernel may publish no values when its only result is a private RNG update. */
    public record Kernel(List<String> inputs, List<Port> outputs, StatefulGraph graph,
                         Map<Dimension, Long> dimensions, Map<String, String> stateNames) implements Step {
        public Kernel {
            inputs = names(inputs);
            outputs = List.copyOf(outputs);
            Objects.requireNonNull(graph, "graph");
            dimensions = freeze(dimensions);
            stateNames = freeze(stateNames);
        }
    }

    /** DEFAULT_INPUT uses axis as the public input position; STATE_VALUE uses axis zero. Both use flag false. */
    public record Builtin(Kind kind, List<String> inputs, List<Port> outputs, int axis, boolean flag) implements Step {
        public Builtin {
            Objects.requireNonNull(kind, "kind");
            inputs = names(inputs);
            outputs = List.copyOf(outputs);
        }
    }

    /** Host operations, with their ordered inputs and results declared by the enclosing step. */
    public enum Kind {
        IDENTITY, SEQUENCE_EMPTY, SEQUENCE_CONSTRUCT, SEQUENCE_INSERT, SEQUENCE_ERASE, SEQUENCE_AT,
        SEQUENCE_LENGTH, OPTIONAL, OPTIONAL_HAS_ELEMENT, OPTIONAL_GET_ELEMENT, CONCAT_FROM_SEQUENCE, SPLIT_TO_SEQUENCE,
        DEFAULT_INPUT, STATE_VALUE
    }

    /**
     * A literal with its exact logical shape. Text uses inline strings, complex uses one
     * interleaved numeric vector, and sparse uses an index vector then a stored-element vector.
     */
    public record ValueConstant(Port output, List<String> text, List<String> stateNames) implements Step {
        public ValueConstant {
            Objects.requireNonNull(output, "output");
            text = List.copyOf(text);
            stateNames = names(stateNames);
        }

        @Override public List<Port> outputs() { return List.of(output); }
    }

    /** Root input backed by stored state; a negative position denotes a private initializer. */
    public record StoredInput(Port output, String stateName, ValueType storageType, int position) implements Step {
        public StoredInput {
            Objects.requireNonNull(output, "output");
            StateEntry.validateName(stateName);
            var denseView = switch (Objects.requireNonNull(storageType, "storageType")) {
                case ValueType.Text text -> text;
                case ValueType.Sparse sparse -> new ValueType.Tensor(sparse.descriptor());
                case ValueType.SparseSpecial sparse -> sparse.tensor();
                default -> throw new IllegalArgumentException("Stored input requires text or sparse storage");
            };
            if (position < -1 || !(output.type().accepts(storageType) || output.type().accepts(denseView))) {
                throw new IllegalArgumentException("Incompatible stored input type or public position: " + stateName);
            }
            var shape = storageType instanceof ValueType.Text text ? text.shape() : ((ValueType.SparseTensor) storageType).shape();
            if (!shape.isFullyStatic()) throw new IllegalArgumentException("Stored input requires a concrete logical shape");
        }

        @Override public List<Port> outputs() { return List.of(output); }
    }

    /** Closed, typed native operations over non-device-buffer values. */
    public record ValueOperation(ValueKind kind, List<String> inputs, List<Port> outputs,
                                 List<Long> integers, List<String> text) implements Step {
        public ValueOperation {
            Objects.requireNonNull(kind, "kind");
            inputs = names(inputs);
            outputs = List.copyOf(outputs);
            integers = List.copyOf(integers);
            text = List.copyOf(text);
        }
    }

    /** Native operation identifiers, independent of ONNX domain or opset. */
    public enum ValueKind {
        TEXT_CONCAT, TEXT_SPLIT, TEXT_REGEX_FULL_MATCH, TEXT_EQUAL, TEXT_NORMALIZER,
        ML_ZIP_MAP, ML_DICT_VECTORIZER, ML_CAST_MAP, ML_CATEGORY_MAPPER, ML_LABEL_ENCODER,
        VALUE_TRANSPOSE, VALUE_WHERE, VALUE_RESHAPE, VALUE_CONCAT, VALUE_SHAPE, VALUE_SIZE,
        VALUE_NONZERO, VALUE_GATHER, VALUE_FLATTEN, VALUE_EXPAND, VALUE_SQUEEZE, VALUE_UNSQUEEZE,
        VALUE_SLICE, VALUE_GATHER_ELEMENTS, VALUE_GATHER_ND, VALUE_TILE, VALUE_COMPRESS, VALUE_REVERSE_SEQUENCE,
        VALUE_DEPTH_TO_SPACE, VALUE_SPACE_TO_DEPTH, VALUE_CAST, VALUE_CAST_LIKE, VALUE_BITCAST,
        ML_TEXT_FEATURE_EXTRACTOR, TEXT_TF_IDF, VALUE_SPLIT, VALUE_PAD, VALUE_SCATTER_ELEMENTS, VALUE_SCATTER_ND,
        VALUE_TRILU, VALUE_ONE_HOT, VALUE_CENTER_CROP_PAD, VALUE_TENSOR_SCATTER, VALUE_UNIQUE, VALUE_RESIZE,
        ML_TEXT_ONE_HOT_ENCODER, IMAGE_DECODE, COMPLEX_COL2IM, VALUE_GRID_SAMPLE,
        MAP_PACK, MAP_PROJECTION_INDICES, MAP_UNPACK_GRADIENT,
        SEQUENCE_PACK, SEQUENCE_ADDRESSES, SEQUENCE_UNPACK_GRADIENT, SEQUENCE_LAYOUT
    }

    /** Selects a lexical branch using a scalar boolean. Neither branch has formal inputs. */
    public record If(String condition, Block whenTrue, Block whenFalse, List<Port> outputs) implements Step {
        public If {
            requireName(condition);
            Objects.requireNonNull(whenTrue, "whenTrue");
            Objects.requireNonNull(whenFalse, "whenFalse");
            outputs = List.copyOf(outputs);
        }
    }

    /** Iterates a body with iteration, condition and carried formals; emits carried values then stacked or sequence histories. */
    public record Loop(Optional<String> tripCount, Optional<String> condition, List<String> initial, Block body,
                       List<Port> outputs) implements Step {
        public Loop {
            Objects.requireNonNull(tripCount, "tripCount").ifPresent(StructuredGraph::requireName);
            Objects.requireNonNull(condition, "condition").ifPresent(StructuredGraph::requireName);
            initial = names(initial);
            Objects.requireNonNull(body, "body");
            outputs = List.copyOf(outputs);
        }
    }

    /** Iterates equally long tensor axes with fixed-shape carries.
     * Dense emissions stack along an axis; unbatched sequence emissions collect whole values in traversal order.
     * Batched scans add a leading row axis. */
    public record Scan(Optional<String> lengths, boolean batched, List<String> inputs, List<Integer> inputAxes,
                       List<Boolean> reverseInputs, List<Integer> outputAxes, List<Boolean> reverseOutputs,
                       Block body, List<Port> outputs) implements Step {
        public Scan {
            Objects.requireNonNull(lengths, "lengths").ifPresent(StructuredGraph::requireName);
            inputs = names(inputs);
            inputAxes = List.copyOf(inputAxes);
            reverseInputs = List.copyOf(reverseInputs);
            outputAxes = List.copyOf(outputAxes);
            reverseOutputs = List.copyOf(reverseOutputs);
            Objects.requireNonNull(body, "body");
            outputs = List.copyOf(outputs);
        }

        public int carried() { return inputs.size() - inputAxes.size(); }
    }

    /** Maps corresponding elements of the sequence inputs; nonsequence inputs are reused unchanged. */
    public record SequenceMap(List<String> inputs, Block body, List<Port> outputs) implements Step {
        public SequenceMap {
            inputs = names(inputs);
            Objects.requireNonNull(body, "body");
            outputs = List.copyOf(outputs);
        }
    }

    private static List<String> names(List<String> names) {
        var copy = List.copyOf(names);
        copy.forEach(StructuredGraph::requireName);
        return copy;
    }

    private static void requireName(String name) {
        Objects.requireNonNull(name, "name");
        if (name.isBlank() || name.codePoints().anyMatch(Character::isISOControl)) {
            throw new IllegalArgumentException("Structured value names must be nonblank and contain no control characters");
        }
    }

    private static <K, V> Map<K, V> freeze(Map<K, V> entries) {
        var copy = new LinkedHashMap<>(entries);
        copy.forEach((key, value) -> {
            Objects.requireNonNull(key, "key");
            Objects.requireNonNull(value, "value");
        });
        return Collections.unmodifiableMap(copy);
    }
}
