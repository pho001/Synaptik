package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.CollectionAdjoints;
import io.github.pho001.synaptik.artifact.GraphAnnotations;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.graph.ir.*;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps;
import io.github.pho001.synaptik.tensor.shape.*;
import java.lang.foreign.ValueLayout;
import java.util.*;

/** Cold admission checks for Tensor-free logical programs; never invokes frontend capture or XLA. */
public final class ProgramValidation {
    private ProgramValidation() {}

    public static void validate(ModelProgram program) {
        validate(program, null, null);
    }

    public static void validate(ModelProgram program, StateSnapshot state, Map<String, StoredValue> storedValues) {
        Objects.requireNonNull(program, "program");
        program.structure().ifPresent(structure -> validateStructure(program, structure));
        var pending = new ArrayDeque<GraphVisit>();
        var visited = new IdentityHashMap<Graph, Boolean>();
        program.tensorInference().ifPresent(inference -> pending.push(new GraphVisit(inference.graph().graph(), false)));
        program.annotations().flatMap(GraphAnnotations::exportGraph).ifPresent(graph -> pending.push(new GraphVisit(graph, false)));
        program.evaluation().ifPresent(evaluation -> pending.push(new GraphVisit(evaluation.graph().graph().graph(), false)));
        program.training().ifPresent(training -> {
            pending.push(new GraphVisit(training.graph().graph().graph(), true));
            training.accumulationClear().ifPresent(clear -> pending.push(new GraphVisit(clear.graph().graph(), true)));
        });
        try {
            var storedTypes = new HashMap<String, ValueType>();
            program.statefulTraining().ifPresent(training ->
                    training.initialValues().forEach((name, value) -> storedTypes.put(name, value.type())));
            var configurations = program.annotations().map(GraphAnnotations::configurations).orElse(List.of());
            program.structuredInference().ifPresent(graph -> new StructuredValidator(graph.schema(), state, storedTypes, pending,
                    configurations, false).block(graph.root(), null));
            program.statefulTraining().ifPresent(training -> training.algorithms().forEach(algorithm -> {
                algorithm.initialization().ifPresent(phase -> validatePhase(phase, state, storedTypes, pending, configurations));
                algorithm.update().ifPresent(phase -> validatePhase(phase, state, storedTypes, pending, configurations));
            }));
            for (var entry : program.schema().entries()) {
                if (storedTypes.containsKey(entry.name()))
                    throw new IllegalArgumentException("Stored state name overlaps raw state: " + entry.name());
            }
            if (storedValues != null) {
                if (storedValues.size() != storedTypes.size())
                    throw new IllegalArgumentException("Current stored values must exactly cover the program's stored state");
                storedTypes.forEach((name, type) -> {
                    var value = storedValues.get(name);
                    if (value == null || !type.equals(value.type()))
                        throw new IllegalArgumentException("Missing or incompatible current stored value: " + name);
                });
            }
            while (!pending.isEmpty()) {
                GraphVisit visit = pending.pop();
                Graph graph = visit.graph();
                Boolean wasTraining = visited.get(graph);
                if (wasTraining != null && (wasTraining || !visit.training())) continue;
                visited.put(graph, visit.training());
                if (visit.training() && graph.values().stream().anyMatch(value -> !value.descriptor().shape().isRanked()))
                    throw new IllegalArgumentException("Unranked descriptors are inference-only");
                for (GraphNode node : graph.nodes()) {
                    List<TensorDescriptor> inputs = descriptors(graph, node.inputs());
                    List<TensorDescriptor> outputs = descriptors(graph, node.outputs());
                    switch (node.operation()) {
                        case GraphOperation.Primitive primitive -> {
                            if (!matchesPrimitive(primitive.operation(), inputs, outputs))
                                throw new IllegalArgumentException("Primitive descriptors differ from operation inference at " + node.id());
                        }
                        case GraphOperation.If conditional -> {
                            pending.push(new GraphVisit(conditional.whenTrue().graph(), visit.training()));
                            pending.push(new GraphVisit(conditional.whenFalse().graph(), visit.training()));
                        }
                        case GraphOperation.While loop -> {
                            pending.push(new GraphVisit(loop.condition().graph(), visit.training()));
                            pending.push(new GraphVisit(loop.body().graph(), visit.training()));
                        }
                        case GraphOperation.RuntimeIf conditional -> {
                            requireInference(visit);
                            pending.push(new GraphVisit(conditional.whenTrue().graph(), false));
                            pending.push(new GraphVisit(conditional.whenFalse().graph(), false));
                        }
                        case GraphOperation.RuntimeLoop loop -> {
                            requireInference(visit);
                            pending.push(new GraphVisit(loop.body().graph(), false));
                        }
                        case GraphOperation.Scan scan -> {
                            validateScan(scan, inputs, outputs);
                            pending.push(new GraphVisit(scan.body().graph(), visit.training()));
                        }
                    }
                }
            }
        } catch (IllegalArgumentException exception) {
            throw exception;
        } catch (StackOverflowError exception) {
            throw new IllegalArgumentException("Logical program semantic nesting exceeds available stack", exception);
        } catch (RuntimeException exception) {
            throw new IllegalArgumentException("Invalid logical program semantics", exception);
        }
    }

    /** Checks a native-authored stateless region against an explicit lexical environment. */
    public static void validateRegion(StructuredGraph.Block block, List<StructuredGraph.Port> captures, StateSchema schema) {
        var outer = new StructuredValidator.Scope(null, Set.of());
        captures.forEach(outer::define);
        var validator = new StructuredValidator(schema, null, new HashMap<>(), new ArrayDeque<>(), List.of(), false);
        validator.block(block, outer);
    }

    private record GraphVisit(Graph graph, boolean training) {}

    private static void validatePhase(StatefulTraining.Phase phase, StateSnapshot state, Map<String, ValueType> storedTypes,
                                      ArrayDeque<GraphVisit> pending,
                                      List<GraphAnnotations.DeviceConfiguration> configurations) {
        switch (phase) {
            case StatefulTraining.Step step -> {
                var graph = step.graph().graph().graph();
                var annotations = step.annotations().orElse(null);
                if (annotations != null) {
                    if (!configurations.equals(annotations.configurations()))
                        throw new IllegalArgumentException("Training phase topology differs from the model");
                    graph = annotations.exportGraph().orElse(graph);
                }
                pending.push(new GraphVisit(graph, false));
            }
            case StatefulTraining.ValueStep step -> {
                var graph = step.graph();
                new StructuredValidator(graph.schema(), state, storedTypes, pending, configurations, true).block(graph.root(), null);
            }
        }
    }

    /** Region formals have a separate scope; captures see only the owner's preceding definitions. */
    private static final class StructuredValidator {
        private static final ValueType.Tensor BOOLEAN = new ValueType.Tensor(new TensorDescriptor(DataType.BOOL, Shape.of()));
        private static final ValueType.Tensor INT64 = new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.of()));
        private static final ValueType.Tensor INT32 = new ValueType.Tensor(new TensorDescriptor(DataType.INT32, Shape.of()));
        private static final TensorDescriptor RNG_STATE = new TensorDescriptor(DataType.INT64, Shape.of(2));
        private final StateSchema schema;
        private final StateSnapshot state;
        private final Map<String, ValueType> storedTypes;
        private final ArrayDeque<GraphVisit> pending;
        private final List<GraphAnnotations.DeviceConfiguration> configurations;
        private final boolean trainingPhase;
        private final Map<StructuredGraph.Block, List<Map<String, ValueType>>> validated = new IdentityHashMap<>();

        StructuredValidator(StateSchema schema, StateSnapshot state, Map<String, ValueType> storedTypes,
                            ArrayDeque<GraphVisit> pending,
                            List<GraphAnnotations.DeviceConfiguration> configurations, boolean trainingPhase) {
            this.schema = schema;
            this.state = state;
            this.storedTypes = storedTypes;
            this.pending = pending;
            this.configurations = configurations;
            this.trainingPhase = trainingPhase;
        }

        private static final class Scope {
            private final Scope outer;
            private final Map<String, ValueType> locals = new HashMap<>();
            private final Map<String, ValueType> captures = new HashMap<>();
            private final Set<String> hidden;

            Scope(Scope outer, Set<String> hidden) {
                this.outer = outer;
                this.hidden = hidden;
            }

            void define(StructuredGraph.Port port) {
                if (locals.putIfAbsent(port.name(), port.type()) != null)
                    throw new IllegalArgumentException("Duplicate structured definition: " + port.name());
            }

            ValueType find(String name) {
                for (Scope scope = this; scope != null; scope = scope.outer) {
                    if (scope.hidden.contains(name)) return null;
                    ValueType found = scope.locals.get(name);
                    if (found != null) return found;
                }
                return null;
            }

            ValueType get(String name) {
                require(!hidden.contains(name), "Default storage is not a public value: " + name);
                ValueType found = locals.get(name);
                if (found != null) return found;
                if (outer == null) throw new IllegalArgumentException("Structured value is not defined in scope: " + name);
                found = outer.get(name);
                captures.putIfAbsent(name, found);
                return found;
            }
        }

        void block(StructuredGraph.Block block, Scope outer) {
            // A decoded DAG can share a region. Reuse admission only when the current
            // lexical environment supplies the same types to all of its free uses.
            var contexts = validated.computeIfAbsent(block, ignored -> new ArrayList<>());
            for (var captures : contexts) {
                if (outer == null ? !captures.isEmpty() : captures.entrySet().stream()
                        .anyMatch(entry -> !entry.getValue().equals(outer.find(entry.getKey())))) continue;
                if (outer != null) captures.keySet().forEach(outer::get);
                return;
            }
            var defaults = new HashMap<String, StructuredGraph.Kind>();
            var positions = new HashSet<Integer>();
            long count = block.steps().stream().filter(step -> step instanceof StructuredGraph.Builtin b
                    && b.kind() == StructuredGraph.Kind.DEFAULT_INPUT
                    || step instanceof StructuredGraph.StoredInput stored && stored.position() >= 0).count();
            for (var step : block.steps()) {
                if (step instanceof StructuredGraph.StoredInput stored) {
                    int position = stored.position();
                    require(outer == null && (position == -1
                                    || position < block.inputs().size() + count && positions.add(position)),
                            "Invalid or repeated stored input position: " + stored.output().name());
                    var previous = storedTypes.putIfAbsent(stored.stateName(), stored.storageType());
                    require(previous == null || previous.equals(stored.storageType()),
                            "Stored input type differs from its state declaration: " + stored.stateName());
                    continue;
                }
                if (!(step instanceof StructuredGraph.Builtin b)
                        || (b.kind() != StructuredGraph.Kind.DEFAULT_INPUT && b.kind() != StructuredGraph.Kind.STATE_VALUE)) continue;
                require(outer == null && b.inputs().size() == 1 && defaults.putIfAbsent(b.inputs().getFirst(), b.kind()) == null
                                && !b.flag() && (b.kind() == StructuredGraph.Kind.STATE_VALUE ? b.axis() == 0
                                : b.axis() >= 0 && b.axis() < block.inputs().size() + count && positions.add(b.axis())),
                        "Invalid or repeated structured input storage link");
            }
            var literals = new HashSet<String>();
            var scope = new Scope(outer, defaults.keySet());
            block.inputs().forEach(scope::define);
            for (var declared : block.steps()) {
                var step = declared instanceof StructuredGraph.Annotated annotation ? annotation.operation() : declared;
                if (declared instanceof StructuredGraph.Annotated annotation) placement(annotation, scope);
                switch (step) {
                    case StructuredGraph.Kernel kernel -> kernel(kernel, scope, declared instanceof StructuredGraph.Annotated
                            && kernel.outputs().isEmpty() && kernel.graph().forwardOutputCount() != 0);
                    case StructuredGraph.Builtin builtin -> builtin(builtin, scope);
                    case StructuredGraph.If conditional -> conditional(conditional, scope);
                    case StructuredGraph.Loop loop -> loop(loop, scope);
                    case StructuredGraph.Scan scan -> scan(scan, scope);
                    case StructuredGraph.SequenceMap map -> sequenceMap(map, scope);
                    case StructuredGraph.ValueConstant literal -> {
                        var kind = defaults.get(literal.output().name());
                        if (kind != null) literals.add(literal.output().name());
                        literal(literal, kind);
                    }
                    case StructuredGraph.ValueOperation op -> valueOperation(op, scope);
                    case StructuredGraph.StoredInput ignored -> { /* Checked with the other root inputs. */ }
                    case StructuredGraph.Annotated ignored -> throw new AssertionError("Nested instruction annotations");
                }
                step.outputs().forEach(scope::define);
                if (step instanceof StructuredGraph.Builtin b
                        && (b.kind() == StructuredGraph.Kind.DEFAULT_INPUT || b.kind() == StructuredGraph.Kind.STATE_VALUE))
                    require(literals.contains(b.inputs().getFirst()), "Structured input storage requires a preceding literal");
            }
            for (var output : block.outputs()) boundary(output.type(), scope.get(output.name()), "Block result");
            for (var quantization : block.quantization()) {
                quantizedTensor(scope, quantization.tensor());
                for (var parameter : quantization.parameters().values()) quantizedTensor(scope, parameter);
            }
            contexts.add(scope.captures);
        }

        private static void quantizedTensor(Scope scope, String name) {
            var type = scope.get(name);
            require(type instanceof ValueType.Tensor || type instanceof ValueType.Sparse,
                    "Quantization reference must name a numeric tensor: " + name);
        }

        private void placement(StructuredGraph.Annotated instruction, Scope scope) {
            var descriptions = instruction.descriptions();
            require(configurations.equals(descriptions.configurations()), "Structured placement topology differs from the model");
            if (instruction.operation() instanceof StructuredGraph.Kernel kernel) {
                descriptions.check(kernel.graph().graph().graph());
                descriptions.exportGraph().ifPresent(graph -> pending.push(new GraphVisit(graph, false)));
                return;
            }
            var ports = instruction.ports();
            var results = new HashMap<String, ValueType>();
            instruction.outputs().forEach(port -> results.put(port.name(), port.type()));
            GraphAnnotations.checkPlacement(descriptions.nodes().get(0), configurations, index -> {
                if (index >= ports.size()) return null;
                String name = ports.get(index);
                var type = results.get(name);
                if (type == null) type = scope.find(name);
                return switch (type) {
                    case ValueType.Tensor tensor -> tensor.descriptor().shape();
                    case ValueType.Text text -> text.shape();
                    case ValueType.Complex complex -> complex.shape();
                    case ValueType.SparseTensor sparse -> sparse.shape();
                    case null, default -> null;
                };
            });
        }

        private void literal(StructuredGraph.ValueConstant literal, StructuredGraph.Kind storage) {
            var links = literal.stateNames();
            var type = literal.output().type();
            boolean shared = storage == StructuredGraph.Kind.STATE_VALUE
                    || trainingPhase && storage == StructuredGraph.Kind.DEFAULT_INPUT;
            switch (type) {
                case ValueType.Text text -> {
                    require(links.isEmpty() && text.shape().isFullyStatic() && text.shape().elementCount() == literal.text().size(),
                            "A string literal needs the exact number of elements for a static shape");
                    for (var string : literal.text())
                        require(string.codePoints().noneMatch(cp -> cp >= 0xd800 && cp <= 0xdfff), "Invalid UTF-8 string literal");
                }
                case ValueType.Complex complex -> {
                    require(literal.text().isEmpty() && links.size() == 1 && complex.shape().isFullyStatic(),
                            "A complex literal needs one interleaved buffer and a static shape");
                    var dtype = complex.precision() == ValueType.ComplexPrecision.COMPLEX64 ? DataType.FLOAT32 : DataType.FLOAT64;
                    var backing = new TensorDescriptor(dtype, Shape.of(Math.multiplyExact(2, complex.shape().elementCount())));
                    require(entry(links.getFirst(), shared).equals(backing), "Complex literal buffer has an incompatible descriptor");
                }
                case ValueType.SparseTensor sparse -> sparseLiteral(literal, sparse);
                case ValueType.Tensor tensor -> require(storage != null && literal.text().isEmpty() && links.size() == 1
                                && tensor.descriptor().shape().isFullyStatic()
                                && entry(links.getFirst(), shared).equals(tensor.descriptor()),
                        "Numeric structured literals require a dedicated input storage buffer");
                default -> throw new IllegalArgumentException("Unsupported structured literal type: " + type);
            }
        }

        private void sparseLiteral(StructuredGraph.ValueConstant literal, ValueType.SparseTensor sparse) {
            var links = literal.stateNames();
            long extent = ValueType.SparseTensor.indexLimit(sparse.shape());
            var special = sparse instanceof ValueType.SparseSpecial value ? value.tensor() : null;
            boolean text = special instanceof ValueType.Text;
            require(links.size() == (text ? 1 : 2), "Sparse literal has an incompatible buffer count");
            var positions = entry(links.getFirst());
            var packed = positions.shape();
            require(packed.isFullyStatic() && packed.rank() == 1 && positions.hasSameElementType(INT64.descriptor()),
                    "Sparse literal indices must be a rank-one INT64 buffer");
            long count = packed.elementCount();
            require(extent < 0 || count <= extent, "Sparse literal stores more elements than its shape");
            if (text) {
                require(literal.text().size() == count, "Sparse string literal must match its index count");
                for (var string : literal.text())
                    require(string.codePoints().noneMatch(cp -> cp >= 0xd800 && cp <= 0xdfff), "Invalid UTF-8 string literal");
            } else {
                var expected = special instanceof ValueType.Complex complex
                        ? new TensorDescriptor(complex.precision() == ValueType.ComplexPrecision.COMPLEX64 ? DataType.FLOAT32 : DataType.FLOAT64,
                            Shape.of(Math.multiplyExact(2, count)))
                        : ((ValueType.Sparse) sparse).descriptor().withShape(packed);
                require(literal.text().isEmpty() && entry(links.get(1)).equals(expected),
                        "Sparse literal element buffer does not match its logical dtype");
            }
            if (state != null) {
                var data = state.data(links.getFirst());
                long previous = -1;
                for (long i = 0; i < count; i++) {
                    long index = data.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, i);
                    require(index > previous && (extent < 0 || index < extent), "Sparse literal indices must be strictly sorted and in bounds");
                    previous = index;
                }
            }
        }

        private TensorDescriptor entry(String link) {
            return entry(link, false);
        }

        private TensorDescriptor entry(String link, boolean shared) {
            var entry = schema.entry(link);
            require(shared ? entry.role() != StateRole.RNG : entry.role() == StateRole.BUFFER,
                    "Structured literal has an incompatible state role");
            return entry.descriptor();
        }

        private static void valueOperation(StructuredGraph.ValueOperation op, Scope scope) {
            int n = op.inputs().size();
            int max = switch (op.kind()) {
                case VALUE_SLICE -> 5;
                case VALUE_PAD -> 4;
                case VALUE_RESIZE -> 4;
                case VALUE_WHERE, VALUE_SCATTER_ELEMENTS, VALUE_SCATTER_ND, VALUE_ONE_HOT, VALUE_TENSOR_SCATTER, COMPLEX_COL2IM -> 3;
                case TEXT_CONCAT, TEXT_EQUAL, VALUE_RESHAPE, VALUE_GATHER, VALUE_EXPAND, VALUE_SQUEEZE,
                     VALUE_UNSQUEEZE, VALUE_GATHER_ELEMENTS, VALUE_GATHER_ND, VALUE_TILE, VALUE_COMPRESS,
                     VALUE_REVERSE_SEQUENCE, VALUE_CAST_LIKE, ML_TEXT_FEATURE_EXTRACTOR, VALUE_SPLIT, VALUE_TRILU,
                     VALUE_CENTER_CROP_PAD, VALUE_GRID_SAMPLE, MAP_UNPACK_GRADIENT,
                     SEQUENCE_ADDRESSES, SEQUENCE_UNPACK_GRADIENT -> 2;
                case VALUE_CONCAT -> Integer.MAX_VALUE;
                default -> 1;
            };
            int min = switch (op.kind()) {
                case VALUE_RESIZE, VALUE_GRID_SAMPLE, MAP_UNPACK_GRADIENT, SEQUENCE_ADDRESSES, SEQUENCE_UNPACK_GRADIENT -> 2;
                case VALUE_WHERE -> 3;
                case VALUE_SCATTER_ELEMENTS, VALUE_SCATTER_ND, VALUE_ONE_HOT, COMPLEX_COL2IM -> 3;
                case TEXT_CONCAT, TEXT_EQUAL, VALUE_RESHAPE, VALUE_GATHER, VALUE_EXPAND, VALUE_GATHER_ELEMENTS,
                     VALUE_GATHER_ND, VALUE_TILE, VALUE_COMPRESS, VALUE_REVERSE_SEQUENCE, VALUE_CAST_LIKE,
                     ML_TEXT_FEATURE_EXTRACTOR, VALUE_PAD, VALUE_CENTER_CROP_PAD, VALUE_TENSOR_SCATTER -> 2;
                default -> 1;
            };
            require(n >= min && n <= max, "Invalid " + op.kind() + " input arity: " + n);
            require(switch (op.kind()) {
                case VALUE_SPLIT -> !op.outputs().isEmpty();
                case TEXT_SPLIT -> op.outputs().size() == 2;
                case SEQUENCE_LAYOUT -> op.outputs().size() == 3;
                case VALUE_UNIQUE -> op.outputs().size() <= 4 && !op.outputs().isEmpty();
                default -> op.outputs().size() == 1;
            }, "Invalid " + op.kind() + " output arity");
            valueParameters(op);
            var argument = scope.get(op.inputs().getFirst());
            for (int i = 1; i < n; i++) scope.get(op.inputs().get(i));
            var output = op.outputs().getFirst().type();
            switch (op.kind()) {
                case TEXT_CONCAT, TEXT_SPLIT, TEXT_NORMALIZER -> require(argument instanceof ValueType.Text
                        && output instanceof ValueType.Text, "Text operation requires string tensor input and output");
                case TEXT_REGEX_FULL_MATCH, TEXT_EQUAL -> require(argument instanceof ValueType.Text
                        && tensor(output).hasSameElementType(BOOLEAN.descriptor()), "Expected string input and BOOL result");
                case ML_ZIP_MAP -> {
                    require(argument instanceof ValueType.Tensor && output instanceof ValueType.Sequence sequence
                            && sequence.element() instanceof ValueType.Associative, "ZipMap requires a tensor input and a sequence of maps");
                }
                case ML_DICT_VECTORIZER, ML_CAST_MAP -> require(argument instanceof ValueType.Associative
                        && (output instanceof ValueType.Tensor || output instanceof ValueType.Text),
                        "Map conversion requires map input and numeric or string tensor output");
                case MAP_PACK, MAP_PROJECTION_INDICES, MAP_UNPACK_GRADIENT ->
                        mapAdjoint(op, argument, output, scope);
                case SEQUENCE_PACK, SEQUENCE_ADDRESSES, SEQUENCE_UNPACK_GRADIENT, SEQUENCE_LAYOUT ->
                        sequenceAdjoint(op, argument, output, scope);
                case ML_CATEGORY_MAPPER, ML_LABEL_ENCODER -> require(argument instanceof ValueType.Text || output instanceof ValueType.Text,
                        "Text ML operator requires string input or output");
                case VALUE_CAST, VALUE_CAST_LIKE -> require(argument instanceof ValueType.Text || output instanceof ValueType.Text,
                        "Native cast requires a string source or target");
                case VALUE_BITCAST -> require(argument instanceof ValueType.Complex || output instanceof ValueType.Complex,
                        "Native bit cast requires a complex source or target");
                case ML_TEXT_FEATURE_EXTRACTOR -> require(argument instanceof ValueType.Text && output instanceof ValueType.Text,
                        "Native feature extraction requires string tensors");
                case ML_TEXT_ONE_HOT_ENCODER -> require(argument instanceof ValueType.Text
                                && tensor(output).hasSameElementType(new TensorDescriptor(DataType.FLOAT32, Shape.scalar())),
                        "Native OneHotEncoder requires string input and FLOAT32 result");
                case TEXT_TF_IDF -> {
                    boolean integer = argument instanceof ValueType.Tensor tokens && !tokens.descriptor().hasLogicalFormat()
                            && (tokens.descriptor().dataType() == DataType.INT32 || tokens.descriptor().dataType() == DataType.INT64);
                    require((op.text().size() > 1 ? argument instanceof ValueType.Text : integer)
                                    && tensor(output).hasSameElementType(new TensorDescriptor(DataType.FLOAT32, Shape.scalar())),
                            "Native TF-IDF requires a matching STRING or INT32/INT64 token pool and FLOAT32 result");
                }
                case IMAGE_DECODE -> {
                    var image = tensor(output);
                    long channels = op.text().getFirst().equals("Grayscale") ? 1 : 3;
                    require(tensor(argument).narrowInteger().orElse(null) == NarrowInteger.UINT8
                                    && image.narrowInteger().orElse(null) == NarrowInteger.UINT8 && image.shape().isRanked()
                                    && image.shape().rank() == 3
                                    && image.shape().dimension(2).equals(new StaticDimension(channels)),
                            "Image decoding requires UINT8 input and an HWC UINT8 result");
                }
                case COMPLEX_COL2IM -> {
                    require(argument instanceof ValueType.Complex input && output instanceof ValueType.Complex image
                                    && input.precision() == image.precision(),
                            "Complex Col2Im requires matching complex input and output element types");
                    for (int i = 1; i < n; i++) {
                        var geometry = tensor(scope.get(op.inputs().get(i)));
                        require(geometry.dataType() == DataType.INT64 && !geometry.hasLogicalFormat(),
                                "Complex Col2Im geometry requires INT64 tensors");
                    }
                }
                case VALUE_GRID_SAMPLE -> {
                    var grid = tensor(scope.get(op.inputs().get(1)));
                    require(!grid.hasLogicalFormat() && grid.dataType().isFloating(), "GridSample grid must be floating");
                    var padding = GridSampleOps.Padding.valueOf(op.text().get(1));
                    if (argument instanceof ValueType.Text input) {
                        var shape = GridSampleOps.outputShape(input.shape(), grid.shape(), padding);
                        require(op.text().getFirst().equals("NEAREST") && output instanceof ValueType.Text result
                                        && (!result.shape().isRanked() || result.shape().rank() >= 3)
                                        && new ValueType.Text(shape).accepts(result),
                                "GridSample requires nearest mode and a matching result for STRING");
                    } else {
                        require(argument instanceof ValueType.Complex, "GridSample requires STRING or complex data");
                        var input = (ValueType.Complex) argument;
                        var shape = GridSampleOps.outputShape(input.shape(), grid.shape(), padding);
                        require(output instanceof ValueType.Complex result
                                        && (!result.shape().isRanked() || result.shape().rank() >= 3)
                                        && new ValueType.Complex(input.precision(), shape).accepts(result),
                                "GridSample requires a matching complex output");
                    }
                }
                case VALUE_ONE_HOT -> {
                    var element = scope.get(op.inputs().get(2));
                    require(element instanceof ValueType.Text && output instanceof ValueType.Text
                                    || element instanceof ValueType.Complex complex && output instanceof ValueType.Complex result
                                            && complex.precision() == result.precision(),
                            "Native OneHot requires matching string or complex values and output");
                }
                case VALUE_SHAPE, VALUE_SIZE -> require(
                        (argument instanceof ValueType.Tensor || argument instanceof ValueType.Text
                                || argument instanceof ValueType.Complex || argument instanceof ValueType.SparseTensor)
                                && tensor(output).hasSameElementType(INT64.descriptor()),
                        "Shape and Size require a tensor input and an INT64 result");
                default -> {
                    if (op.kind() != StructuredGraph.ValueKind.VALUE_WHERE)
                        require(argument instanceof ValueType.Text || argument instanceof ValueType.Complex || argument instanceof ValueType.SparseTensor,
                                "Layout operation requires a string, complex, or sparse tensor");
                }
            }
        }

        private static void mapAdjoint(StructuredGraph.ValueOperation op, ValueType argument, ValueType output, Scope scope) {
            require(argument instanceof ValueType.Associative, "Map adjoint requires a map input");
            var map = (ValueType.Associative) argument;
            require(CollectionAdjoints.hasFloatingMapValues(map),
                    "Map adjoints require dense floating values without a logical format");
            var element = tensor(map.element());
            switch (op.kind()) {
                case MAP_PACK -> {
                    var packed = tensor(output);
                    require(packed.hasSameElementType(element) && packed.shape().isRanked() && packed.shape().rank() == 1,
                            "MapPack requires a rank-one output matching the map dtype");
                }
                case MAP_PROJECTION_INDICES -> {
                    require(!element.shape().isRanked() || element.shape().rank() == 0,
                            "Fitted map projections require scalar values");
                    var mode = op.text().getFirst();
                    boolean string = mode.equals("STRING");
                    require(map.key() == (string ? ValueType.KeyType.STRING : ValueType.KeyType.INT64),
                            "Map projection keys must match the map key type");
                    long count = switch (mode) {
                        case "STRING" -> op.text().size() - 1L;
                        case "INT64" -> op.integers().size();
                        default -> op.integers().getFirst();
                    };
                    if (mode.equals("TO_FLOAT")) require(element.dataType() == DataType.FLOAT32,
                            "CastMap projection requires FLOAT32 map values");
                    var indices = tensor(output);
                    require(indices.hasSameElementType(INT64.descriptor()) && indices.shape().equals(Shape.of(count, 1)),
                            "MapProjectionIndices requires INT64 [projection extent,1] output");
                }
                case MAP_UNPACK_GRADIENT -> {
                    var dense = new ValueType.Tensor(tensor(scope.get(op.inputs().get(1))));
                    var expected = CollectionAdjoints.mapCotangentType(map, dense);
                    require(expected.accepts(output), "MapUnpackGradient output must match the input keys, dtype and member cotangent axes");
                }
                default -> throw new AssertionError(op.kind());
            }
        }

        private static void sequenceAdjoint(StructuredGraph.ValueOperation op, ValueType argument, ValueType output, Scope scope) {
            var member = tensor(element(argument));
            if (op.kind() == StructuredGraph.ValueKind.SEQUENCE_ADDRESSES
                    || op.kind() == StructuredGraph.ValueKind.SEQUENCE_UNPACK_GRADIENT)
                require(member.dataType().isFloating() && !member.hasLogicalFormat(),
                        "Sequence adjoints require floating elements without a logical format");
            switch (op.kind()) {
                case SEQUENCE_PACK -> {
                    var packed = tensor(output);
                    require(packed.hasSameElementType(member) && packed.shape().isRanked() && packed.shape().rank() == 1,
                            "SequencePack requires a rank-one output matching the sequence dtype");
                }
                case SEQUENCE_LAYOUT -> {
                    for (var port : op.outputs()) {
                        var vector = tensor(port.type());
                        require(vector.hasSameElementType(INT64.descriptor()) && vector.shape().isRanked() && vector.shape().rank() == 1,
                                "SequenceLayout requires rank-one INT64 outputs");
                    }
                }
                case SEQUENCE_ADDRESSES -> {
                    var offset = tensor(scope.get(op.inputs().get(1)));
                    require(offset.hasSameElementType(INT64.descriptor()) && (!offset.shape().isRanked() || offset.shape().rank() == 0),
                            "SequenceAddresses requires a scalar INT64 offset");
                    var addresses = new ValueType.Tensor(INT64.descriptor().withShape(member.shape()));
                    require(addresses.accepts(element(output)), "SequenceAddresses requires matching INT64 output element shapes");
                }
                case SEQUENCE_UNPACK_GRADIENT -> {
                    var dense = tensor(scope.get(op.inputs().get(1)));
                    var packed = dense.shape();
                    var result = tensor(element(output));
                    require(dense.hasSameElementType(member) && (!packed.isRanked() || packed.rank() > 0)
                                    && result.hasSameElementType(member),
                            "SequenceUnpackGradient requires matching floating types and a trailing packed lane axis");
                    unpackedAxes(packed, member.shape(), result.shape());
                }
                default -> throw new AssertionError(op.kind());
            }
        }

        private static void unpackedAxes(Shape packed, Shape member, Shape result) {
            if (!result.isRanked()) return;
            int targetRank = packed.isRanked() ? packed.rank() - 1 : 0;
            int memberRank = member.isRanked() ? member.rank() : 0;
            int rank = Math.addExact(targetRank, memberRank);
            require(result.rank() >= rank && (!packed.isRanked() || !member.isRanked() || result.rank() == rank),
                    "SequenceUnpackGradient output rank differs from the target and member ranks");
            for (int axis = 0; axis < targetRank; axis++) {
                require(matchingSequenceExtent(packed.dimension(axis), result.dimension(axis)),
                        "SequenceUnpackGradient output must preserve target extents");
            }
            for (int axis = 0; axis < memberRank; axis++) {
                require(matchingSequenceExtent(member.dimension(axis), result.dimension(result.rank() - memberRank + axis)),
                        "SequenceUnpackGradient output must preserve member extents");
            }
        }

        private static boolean matchingSequenceExtent(Dimension left, Dimension right) {
            return !(left instanceof StaticDimension && right instanceof StaticDimension) || left.equals(right);
        }

        private static void valueParameters(StructuredGraph.ValueOperation op) {
            var ints = op.integers();
            var text = op.text();
            int n = op.inputs().size();
            boolean valid = switch (op.kind()) {
                case VALUE_SLICE -> !ints.isEmpty() && text.isEmpty() && (n == 1
                        ? ints.getFirst() >= 0 && ints.getFirst() <= 32
                            && (ints.size() == 1 + 2 * ints.getFirst() || ints.size() == 1 + 3 * ints.getFirst())
                        : ints.size() == 1 && optionalMask(ints.getFirst(), n - 3));
                case VALUE_GATHER_ELEMENTS, VALUE_ONE_HOT -> ints.size() == 1 && text.isEmpty();
                case VALUE_GATHER_ND -> ints.size() == 1 && ints.getFirst() >= 0 && text.isEmpty();
                case VALUE_TILE, VALUE_BITCAST, ML_TEXT_FEATURE_EXTRACTOR -> ints.isEmpty() && text.isEmpty();
                case MAP_PACK, MAP_UNPACK_GRADIENT, SEQUENCE_PACK, SEQUENCE_ADDRESSES, SEQUENCE_UNPACK_GRADIENT, SEQUENCE_LAYOUT ->
                        ints.isEmpty() && text.isEmpty();
                case MAP_PROJECTION_INDICES -> !text.isEmpty() && switch (text.getFirst()) {
                    case "STRING" -> ints.isEmpty() && new HashSet<>(text.subList(1, text.size())).size() == text.size() - 1
                            && text.stream().noneMatch(word -> word.codePoints().anyMatch(cp -> cp >= 0xd800 && cp <= 0xdfff));
                    case "INT64" -> text.size() == 1 && new HashSet<>(ints).size() == ints.size();
                    case "TO_FLOAT" -> text.size() == 1 && ints.size() == 1 && ints.getFirst() >= 0
                            && ints.getFirst() <= Integer.MAX_VALUE;
                    default -> false;
                };
                case ML_TEXT_ONE_HOT_ENCODER -> ints.size() == 1 && flag(ints.getFirst()) && !text.isEmpty()
                        && new HashSet<>(text).size() == text.size();
                case IMAGE_DECODE -> ints.isEmpty() && text.size() == 1
                        && oneOf(text.getFirst(), "RGB", "BGR", "Grayscale");
                case COMPLEX_COL2IM -> ints.size() >= 8 && ints.size() <= 120 && ints.size() % 4 == 0
                        && text.isEmpty() && ints.subList(0, ints.size() / 2).stream().allMatch(pad -> pad >= 0)
                        && ints.subList(ints.size() / 2, ints.size()).stream().allMatch(value -> value > 0);
                case VALUE_COMPRESS -> ints.size() <= 1 && text.isEmpty();
                case VALUE_REVERSE_SEQUENCE -> ints.size() == 2 && flag(ints.get(0)) && flag(ints.get(1))
                        && !ints.get(0).equals(ints.get(1)) && text.isEmpty();
                case VALUE_DEPTH_TO_SPACE, VALUE_SPACE_TO_DEPTH -> ints.size() == 2 && ints.getFirst() > 0
                        && flag(ints.get(1)) && text.isEmpty();
                case VALUE_CAST, VALUE_CAST_LIKE -> ints.size() == 2 && ints.getFirst() > 0
                        && ints.get(1) >= -1 && ints.get(1) <= 1 && (text.isEmpty()
                        || text.size() == 1 && oneOf(text.getFirst(), "up", "down", "nearest"));
                case TEXT_TF_IDF -> tfIdfParameters(ints, text);
                case VALUE_SPLIT -> ints.size() >= 2 && text.isEmpty() && switch (ints.get(1).intValue()) {
                    case 0, 2 -> n == 1 && ints.size() == 2;
                    case 1 -> n == 2 && ints.size() == 2;
                    case 3 -> n == 1 && ints.size() == 2L + op.outputs().size();
                    default -> false;
                };
                case VALUE_PAD -> ints.size() == 1 && optionalMask(ints.getFirst(), n - 2)
                        && text.size() == 1 && oneOf(text.getFirst(), "constant", "reflect", "edge", "wrap");
                case VALUE_SCATTER_ELEMENTS, VALUE_SCATTER_ND -> ints.size() == (op.kind() == StructuredGraph.ValueKind.VALUE_SCATTER_ELEMENTS ? 1 : 0)
                        && text.size() == 1 && oneOf(text.getFirst(), "none", "add", "mul", "min", "max");
                case VALUE_TRILU -> ints.size() == 1 && flag(ints.getFirst()) && text.isEmpty();
                case VALUE_CENTER_CROP_PAD -> (ints.isEmpty() || ints.size() <= 33 && ints.getFirst() == 1) && text.isEmpty();
                case VALUE_TENSOR_SCATTER -> ints.size() == 2 && flag(ints.get(1)) && text.isEmpty();
                case VALUE_UNIQUE -> (ints.size() == 2 || ints.size() == 3) && text.isEmpty()
                        && ints.getFirst() >= 1 && ints.getFirst() <= 15 && (ints.getFirst() & 1) == 1
                        && Long.bitCount(ints.getFirst()) == op.outputs().size() && flag(ints.get(1));
                case VALUE_RESIZE -> ints.size() >= 6 && text.size() == 4
                        && ints.getFirst() >= 0 && ints.getFirst() <= 7 && Long.bitCount(ints.getFirst()) == n - 1
                        && flag(ints.get(1)) && flag(ints.get(2)) && flag(ints.get(5))
                        && (ints.get(5) != 0 || ints.size() == 6) && ints.size() <= 38;
                case VALUE_GRID_SAMPLE -> ints.size() == 1 && flag(ints.getFirst()) && text.size() == 2
                        && oneOf(text.getFirst(), "NEAREST", "LINEAR", "CUBIC")
                        && oneOf(text.get(1), "ZEROS", "BORDER", "REFLECTION");
                default -> true;
            };
            require(valid, "Invalid " + op.kind() + " parameters");
        }

        private static boolean tfIdfParameters(List<Long> ints, List<String> text) {
            int size = ints.size();
            if (size < 5 || text.isEmpty() || !oneOf(text.getFirst(), "TF", "IDF", "TFIDF")
                    || ints.getFirst() < 1 || ints.get(1) < ints.getFirst() || ints.get(2) < 0) return false;
            long counts = ints.get(3), ngrams = ints.get(4);
            if (counts < 1 || counts > size - 5L || ngrams < 1 || ngrams > size - 5L - counts) return false;
            int countEnd = 5 + (int) counts;
            int indexEnd = countEnd + (int) ngrams;
            long poolSize = text.size() - 1L;
            int weightStart = indexEnd;
            if (poolSize == 0) {
                if (indexEnd == size) return false;
                poolSize = ints.get(indexEnd);
                if (poolSize < 1 || poolSize > size - indexEnd - 1L) return false;
                weightStart += 1 + (int) poolSize;
            }
            if (weightStart != size && size - weightStart != ngrams || ints.get(5) != 0) return false;
            long actualNgrams = 0;
            for (int i = 5; i < countEnd; i++) {
                long begin = ints.get(i), end = i + 1 == countEnd ? poolSize : ints.get(i + 1);
                long length = i - 4L;
                if (begin < 0 || end < begin || end > poolSize || (end - begin) % length != 0) return false;
                actualNgrams += (end - begin) / length;
            }
            if (actualNgrams != ngrams) return false;
            for (int i = countEnd; i < indexEnd; i++) {
                long index = ints.get(i);
                if (index < 0 || index == Long.MAX_VALUE) return false;
            }
            for (int i = weightStart; i < size; i++) {
                long bits = ints.get(i);
                if (bits != (int) bits) return false;
            }
            return true;
        }

        private static boolean flag(long value) { return value == 0 || value == 1; }

        private static boolean optionalMask(long mask, int optional) {
            return mask >= 0 && mask <= 3 && Long.bitCount(mask) == optional;
        }

        private static boolean oneOf(String value, String... candidates) {
            for (var candidate : candidates) if (candidate.equals(value)) return true;
            return false;
        }

        private void kernel(StructuredGraph.Kernel kernel, Scope scope, boolean exportOnly) {
            var captured = kernel.graph();
            var graph = captured.graph().graph();
            require(captured.graph().gradients().isEmpty(), "Structured kernels cannot publish gradients");
            require(kernel.inputs().size() == graph.inputs().size() - captured.bindings().size()
                            && (exportOnly ? captured.forwardOutputCount() == 1
                            : kernel.outputs().size() == captured.forwardOutputCount()
                            && (!kernel.outputs().isEmpty() || !captured.graph().forwardOutputs().isEmpty())),
                    "Structured kernel public ABI arity mismatch");
            var bound = new BitSet(graph.inputs().size());
            var publications = captured.graph().forwardOutputs();
            var publicOutputs = publications.subList(0, captured.forwardOutputCount());
            int privateCount = publications.size() - captured.forwardOutputCount();
            var privateUpdates = privateCount == 0 ? null : new BitSet(privateCount);
            var rngWrites = privateCount == 0 ? null : new HashSet<String>();
            var localState = captured.schema().entries();
            require(kernel.stateNames().size() == localState.size(),
                    "Structured kernel state links must exactly cover its local schema");
            for (int i = 0; i < localState.size(); i++) {
                var binding = captured.bindings().get(i);
                bound.set(binding.inputIndex());
                StateEntry entry = localState.get(i);
                String globalName = kernel.stateNames().get(entry.name());
                if (globalName == null) throw new IllegalArgumentException("Missing structured kernel state link: " + entry.name());
                StateEntry global = schema.entry(globalName);
                require(entry.role() == global.role() && entry.descriptor().equals(global.descriptor()),
                        "Structured kernel state link differs from the enclosing state schema");
                if (binding.updateIndex().isPresent()) {
                    int update = binding.updateIndex().getAsInt();
                    require(privateUpdates != null && entry.role() == StateRole.RNG && entry.descriptor().equals(RNG_STATE)
                                    && update >= captured.forwardOutputCount()
                                    && !publicOutputs.contains(publications.get(update))
                                    && !publicOutputs.contains(graph.inputs().get(binding.inputIndex()))
                                    && rngWrites.add(globalName),
                            "Structured kernels may only update private INT64[2] RNG state: " + globalName);
                    privateUpdates.set(update - captured.forwardOutputCount());
                }
            }
            if (privateUpdates != null && privateUpdates.cardinality() != privateCount) {
                var validationAxes = validationAxes(kernel.dimensions().keySet());
                for (int i = privateUpdates.nextClearBit(0); i < privateCount; i = privateUpdates.nextClearBit(i + 1)) {
                    var shape = descriptor(graph, publications.get(i + captured.forwardOutputCount())).shape();
                    require(shape.isRanked() && shape.dimensions().stream().anyMatch(validationAxes::contains),
                            "Structured kernel private publications must be bound RNG updates or dimension validation roots");
                }
            }
            if (!kernel.dimensions().isEmpty()) new ShapeBindings(kernel.dimensions());
            int input = 0;
            for (int i = 0; i < graph.inputs().size(); i++) {
                if (!bound.get(i)) compatible(new ValueType.Tensor(descriptor(graph, graph.inputs().get(i))),
                        scope.get(kernel.inputs().get(input++)), "Kernel input");
            }
            for (int i = 0; i < kernel.outputs().size(); i++) {
                compatible(kernel.outputs().get(i).type(),
                        new ValueType.Tensor(descriptor(graph, captured.graph().forwardOutputs().get(i))), "Kernel result");
            }
            pending.push(new GraphVisit(graph, false));
        }

        private static Set<Dimension> validationAxes(Set<Dimension> checks) {
            if (checks.isEmpty()) return Set.of();
            var dimensions = new HashSet<Dimension>();
            var work = new ArrayDeque<>(checks);
            while (!work.isEmpty()) {
                var axis = work.pop();
                if (axis instanceof StaticDimension || !dimensions.add(axis)
                        || !(axis instanceof ExpressionDimension expression)) continue;
                switch (expression.expression()) {
                    case DimensionExpression.LinearCombination sum -> work.addAll(sum.coefficients().keySet());
                    case DimensionExpression.Product product -> work.addAll(product.factors().keySet());
                    case DimensionExpression.FloorDivision division -> work.push(division.dividend());
                    case DimensionExpression.CeilingDivision division -> work.push(division.dividend());
                    case DimensionExpression.ClampedShift shift -> work.push(shift.input());
                    case DimensionExpression.Broadcast broadcast -> { work.push(broadcast.left()); work.push(broadcast.right()); }
                    case DimensionExpression.ExactQuotient quotient -> { work.push(quotient.dividend()); work.push(quotient.divisor()); }
                    case DimensionExpression.RangeLength length -> { work.push(length.start()); work.push(length.limit()); }
                    case DimensionExpression.EqualityCheck equality -> { work.push(equality.left()); work.push(equality.right()); }
                    case DimensionExpression.Unknown unknown -> unknown.maximum().ifPresent(work::push);
                }
            }
            return dimensions;
        }

        private void conditional(StructuredGraph.If conditional, Scope scope) {
            compatible(BOOLEAN, scope.get(conditional.condition()), "If condition");
            var whenTrue = conditional.whenTrue();
            var whenFalse = conditional.whenFalse();
            require(whenTrue.inputs().isEmpty() && whenFalse.inputs().isEmpty(), "If branches cannot declare formal inputs");
            require(whenTrue.outputs().size() == conditional.outputs().size()
                    && whenFalse.outputs().size() == conditional.outputs().size(), "If branch result arity mismatch");
            block(whenTrue, scope);
            if (whenTrue != whenFalse) block(whenFalse, scope);
            for (int i = 0; i < conditional.outputs().size(); i++) {
                ValueType expected = conditional.outputs().get(i).type();
                boundary(expected, whenTrue.outputs().get(i).type(), "If true result");
                boundary(expected, whenFalse.outputs().get(i).type(), "If false result");
            }
        }

        private void loop(StructuredGraph.Loop loop, Scope scope) {
            loop.tripCount().ifPresent(name -> compatible(INT64, scope.get(name), "Loop trip count"));
            loop.condition().ifPresent(name -> compatible(BOOLEAN, scope.get(name), "Loop initial condition"));
            int carried = loop.initial().size();
            var body = loop.body();
            require(body.inputs().size() == 2L + carried && body.outputs().size() == 1L + loop.outputs().size()
                    && loop.outputs().size() >= carried, "Loop body ABI arity mismatch");
            compatible(INT64, body.inputs().get(0).type(), "Loop iteration formal");
            compatible(BOOLEAN, body.inputs().get(1).type(), "Loop condition formal");
            compatible(BOOLEAN, body.outputs().getFirst().type(), "Loop body condition");
            for (int i = 0; i < carried; i++) {
                ValueType formal = body.inputs().get(i + 2).type();
                boundary(formal, scope.get(loop.initial().get(i)), "Loop initial carried value");
                boundary(formal, body.outputs().get(i + 1).type(), "Loop body carried result");
                boundary(loop.outputs().get(i).type(), formal, "Loop final carried result");
            }
            for (int i = carried; i < loop.outputs().size(); i++) {
                var output = loop.outputs().get(i).type();
                var element = body.outputs().get(i + 1).type();
                tensorAxis(output, element, 0, true);
            }
            block(body, scope);
        }

        private void scan(StructuredGraph.Scan scan, Scope scope) {
            int states = scan.carried(), streams = scan.inputAxes().size(), emissions = scan.outputAxes().size();
            var body = scan.body();
            require(states >= 0 && streams > 0 && scan.reverseInputs().size() == streams
                    && scan.reverseOutputs().size() == emissions && scan.outputs().size() == states + emissions
                    && !scan.outputs().isEmpty() && body.inputs().size() == scan.inputs().size()
                    && body.outputs().size() == scan.outputs().size(), "Scan ABI arity mismatch");
            if (scan.batched()) {
                require(scan.inputAxes().stream().allMatch(axis -> axis == 1)
                        && scan.outputAxes().stream().allMatch(axis -> axis == 1)
                        && scan.reverseOutputs().stream().noneMatch(Boolean::booleanValue),
                        "Batched Scan must use leading batch and time axes");
            } else require(scan.lengths().isEmpty(), "Only batched Scan accepts sequence lengths");
            long batch = -1;
            if (scan.lengths().isPresent()) {
                var lengths = tensor(scope.get(scan.lengths().orElseThrow()));
                require(lengths.hasSameElementType(INT64.descriptor())
                        && (!lengths.shape().isRanked() || lengths.shape().rank() == 1), "Scan lengths must be INT64[B]");
                batch = scanExtent(batch, lengths.shape(), 0);
            }
            long time = -1;
            for (int i = 0; i < scan.inputs().size(); i++) {
                var source = scope.get(scan.inputs().get(i));
                var formal = body.inputs().get(i).type();
                if (scan.batched()) batch = scanExtent(batch, denseShape(source), 0);
                if (i < states) {
                    var output = scan.outputs().get(i).type();
                    var carried = body.outputs().get(i).type();
                    if (scan.batched()) {
                        tensorAxis(source, formal, 0, true);
                        tensorAxis(output, carried, 0, true);
                        batch = scanExtent(batch, denseShape(output), 0);
                    } else {
                        denseShape(formal);
                        compatible(formal, source, "Scan initial state");
                        compatible(output, carried, "Scan final state");
                    }
                    compatible(formal, carried, "Scan body state");
                    compatible(source, output, "Scan carried state");
                } else {
                    int axis = scan.inputAxes().get(i - states);
                    tensorAxis(source, formal, axis, true, scan.batched());
                    time = scanExtent(time, denseShape(source), axis);
                }
            }
            for (int i = 0; i < emissions; i++) {
                var output = scan.outputs().get(states + i).type();
                int axis = scan.outputAxes().get(i);
                tensorAxis(output, body.outputs().get(states + i).type(), axis, true, scan.batched());
                time = scanExtent(time, denseShape(output), axis);
                if (scan.batched()) batch = scanExtent(batch, denseShape(output), 0);
            }
            block(body, scope);
        }

        private static long scanExtent(long expected, Shape shape, int axis) {
            if (shape.isRanked() && shape.dimension(axis) instanceof StaticDimension size) {
                require(expected < 0 || expected == size.size(), "Scan axis extents differ");
                return size.size();
            }
            return expected;
        }

        private void sequenceMap(StructuredGraph.SequenceMap map, Scope scope) {
            var body = map.body();
            require(!map.inputs().isEmpty() && scope.get(map.inputs().getFirst()) instanceof ValueType.Sequence,
                    "SequenceMap first input must be a sequence");
            require(!map.outputs().isEmpty() && body.inputs().size() == map.inputs().size()
                            && body.outputs().size() == map.outputs().size(), "SequenceMap body ABI arity mismatch");
            for (int i = 0; i < map.inputs().size(); i++) {
                ValueType actual = scope.get(map.inputs().get(i));
                if (actual instanceof ValueType.Sequence sequence) actual = sequence.element();
                boundary(body.inputs().get(i).type(), actual, "SequenceMap formal");
            }
            for (int i = 0; i < map.outputs().size(); i++) {
                boundary(element(map.outputs().get(i).type()), body.outputs().get(i).type(), "SequenceMap result");
            }
            block(body, scope);
        }

        private void builtin(StructuredGraph.Builtin builtin, Scope scope) {
            var inputs = builtin.inputs();
            var kind = builtin.kind();
            require(builtin.outputs().size() == 1, "Structured builtins produce exactly one result");
            ValueType output = builtin.outputs().getFirst().type();
            int n = inputs.size();
            switch (kind) {
                case IDENTITY -> {
                    arity(kind, n, 1, 1);
                    compatible(output, scope.get(inputs.getFirst()), "Identity result");
                }
                case DEFAULT_INPUT, STATE_VALUE -> {
                    arity(kind, n, 1, 1);
                    var fallback = scope.locals.get(inputs.getFirst());
                    if (fallback instanceof ValueType.Sparse sparse && !(output instanceof ValueType.SparseTensor))
                        fallback = new ValueType.Tensor(sparse.descriptor());
                    if (fallback instanceof ValueType.SparseSpecial sparse && !(output instanceof ValueType.SparseTensor))
                        fallback = sparse.tensor();
                    require(fallback != null && output.accepts(fallback), "Incompatible structured input storage value");
                }
                case SEQUENCE_EMPTY -> {
                    arity(kind, n, 0, 0);
                    element(output);
                }
                case SEQUENCE_CONSTRUCT -> {
                    arity(kind, n, 1, Integer.MAX_VALUE);
                    ValueType member = element(output);
                    for (String input : inputs) compatible(member, scope.get(input), "SequenceConstruct element");
                }
                case SEQUENCE_INSERT -> {
                    arity(kind, n, 2, 3);
                    ValueType member = element(output);
                    compatible(member, element(scope.get(inputs.getFirst())), "SequenceInsert existing elements");
                    compatible(member, scope.get(inputs.get(1)), "SequenceInsert new element");
                    if (n == 3) index(scope.get(inputs.get(2)));
                }
                case SEQUENCE_ERASE -> {
                    arity(kind, n, 1, 2);
                    compatible(element(output), element(scope.get(inputs.getFirst())), "SequenceErase result");
                    if (n == 2) index(scope.get(inputs.get(1)));
                }
                case SEQUENCE_AT -> {
                    arity(kind, n, 2, 2);
                    compatible(output, element(scope.get(inputs.getFirst())), "SequenceAt result");
                    index(scope.get(inputs.get(1)));
                }
                case SEQUENCE_LENGTH -> {
                    arity(kind, n, 1, 1);
                    element(scope.get(inputs.getFirst()));
                    compatible(INT64, output, "SequenceLength result");
                }
                case OPTIONAL -> {
                    arity(kind, n, 0, 1);
                    if (!(output instanceof ValueType.OptionalValue optional))
                        throw new IllegalArgumentException("Optional requires an optional result");
                    if (n == 1) compatible(optional.element(), scope.get(inputs.getFirst()), "Optional element");
                }
                case OPTIONAL_HAS_ELEMENT -> {
                    arity(kind, n, 0, 1);
                    if (n == 1) scope.get(inputs.getFirst());
                    compatible(BOOLEAN, output, "OptionalHasElement result");
                }
                case OPTIONAL_GET_ELEMENT -> {
                    arity(kind, n, 1, 1);
                    compatible(output, unwrap(scope.get(inputs.getFirst())), "OptionalGetElement result");
                }
                case CONCAT_FROM_SEQUENCE -> {
                    arity(kind, n, 1, 1);
                    var member = element(scope.get(inputs.getFirst()));
                    var target = output;
                    if (builtin.flag()) tensorAxis(target, member, builtin.axis(), true);
                    else tensorAxis(member, target, builtin.axis(), false);
                }
                case SPLIT_TO_SEQUENCE -> {
                    arity(kind, n, 1, 2);
                    if (n == 2) {
                        var sizes = tensor(scope.get(inputs.get(1)));
                        require((sizes.hasSameElementType(INT32.descriptor()) || sizes.hasSameElementType(INT64.descriptor()))
                                && (!sizes.shape().isRanked() || sizes.shape().rank() <= 1),
                                "SplitToSequence split must be a scalar or vector of INT32 or INT64");
                    }
                    tensorAxis(scope.get(inputs.getFirst()), element(output), builtin.axis(),
                            n == 1 && !builtin.flag());
                }
            }
        }

        private static void arity(StructuredGraph.Kind kind, int count, int minimum, int maximum) {
            if (count < minimum || count > maximum)
                throw new IllegalArgumentException("Invalid " + kind + " input arity: " + count);
        }

        private static void index(ValueType type) {
            var descriptor = tensor(type);
            var shape = descriptor.shape();
            require((descriptor.hasSameElementType(INT32.descriptor()) || descriptor.hasSameElementType(INT64.descriptor()))
                            && (!shape.isRanked() || shape.rank() == 0 || shape.rank() == 1
                                && (!(shape.dimension(0) instanceof StaticDimension extent) || extent.size() == 1)),
                    "Sequence index must be an INT32 or INT64 scalar or one-element vector");
        }

        private static ValueType element(ValueType type) {
            if (type instanceof ValueType.Sequence sequence) return sequence.element();
            throw new IllegalArgumentException("Structured operation requires a sequence, got " + type);
        }

        private static TensorDescriptor tensor(ValueType type) {
            if (type instanceof ValueType.Tensor tensor) return tensor.descriptor();
            throw new IllegalArgumentException("Structured operation requires a tensor, got " + type);
        }

        private static ValueType unwrap(ValueType type) {
            return type instanceof ValueType.OptionalValue optional ? optional.element() : type;
        }

        private static void compatible(ValueType expected, ValueType actual, String where) {
            if (!expected.accepts(actual))
                throw new IllegalArgumentException(where + " type mismatch: expected " + expected + ", got " + actual);
        }

        private static void boundary(ValueType expected, ValueType actual, String where) {
            if ((expected instanceof ValueType.OptionalValue) == (actual instanceof ValueType.OptionalValue))
                compatible(expected, actual, where);
            else compatible(unwrap(expected), unwrap(actual), where);
        }

        /** Compares the unaffected axes. The source rank includes the operated axis. */
        private static void tensorAxis(ValueType source, ValueType target, int axis, boolean remove) {
            tensorAxis(source, target, axis, remove, false);
        }

        private static void tensorAxis(ValueType source, ValueType target, int axis, boolean remove, boolean dropBatch) {
            boolean same = switch (source) {
                case ValueType.Tensor a -> target instanceof ValueType.Tensor b && a.descriptor().hasSameElementType(b.descriptor());
                case ValueType.Text ignored -> target instanceof ValueType.Text;
                case ValueType.Complex a -> target instanceof ValueType.Complex b && a.precision() == b.precision();
                default -> false;
            };
            require(same, "Structured tensor axis element type mismatch");
            Shape from = denseShape(source), to = denseShape(target);
            int removed = (remove ? 1 : 0) + (dropBatch ? 1 : 0);
            if (!from.isRanked() && !to.isRanked()) return;
            int rank = from.isRanked() ? from.rank() : to.rank() + removed;
            require(axis >= -rank && axis < rank, "Structured tensor axis is out of range");
            int normalized = axis < 0 ? rank + axis : axis;
            require(!dropBatch || normalized != 0, "Structured tensor time and batch axes must differ");
            if (!from.isRanked() || !to.isRanked()) return;
            require(to.rank() == rank - removed, "Structured tensor axis rank mismatch");
            int toAxis = 0;
            for (int i = dropBatch ? 1 : 0; i < rank; i++) {
                if (i == normalized) {
                    if (!remove) toAxis++;
                    continue;
                }
                if (from.dimension(i) instanceof StaticDimension a && to.dimension(toAxis) instanceof StaticDimension b)
                    require(a.size() == b.size(), "Structured tensor extent differs outside the operated axis");
                toAxis++;
            }
        }

        private static Shape denseShape(ValueType value) {
            return switch (value) {
                case ValueType.Tensor tensor -> tensor.descriptor().shape();
                case ValueType.Text text -> text.shape();
                case ValueType.Complex complex -> complex.shape();
                default -> throw new IllegalArgumentException("Expected dense data, got " + value);
            };
        }

        private static void require(boolean condition, String message) {
            if (!condition) throw new IllegalArgumentException(message);
        }
    }

    private static void requireInference(GraphVisit visit) {
        if (visit.training())
            throw new IllegalArgumentException("Runtime control flow is inference-only");
    }

    private static void validateStructure(ModelProgram program, ModelStructure structure) {
        var inference = program.inference();
        Graph graph = inference.graph().graph();
        var stateInputs = new BitSet(graph.inputs().size());
        for (var binding : inference.bindings()) stateInputs.set(binding.inputIndex());
        var inputs = new ArrayList<TensorDescriptor>(graph.inputs().size() - stateInputs.cardinality());
        for (int i = 0; i < graph.inputs().size(); i++) {
            if (!stateInputs.get(i)) inputs.add(descriptor(graph, graph.inputs().get(i)));
        }
        if (!structure.layer().inputs().equals(inputs)) {
            throw new IllegalArgumentException("Structure root inputs differ from public inference inputs");
        }
        var outputs = descriptors(graph, inference.graph().forwardOutputs()
                .subList(0, inference.forwardOutputCount()));
        if (!structure.layer().outputs().equals(outputs)) {
            throw new IllegalArgumentException("Structure root outputs differ from public inference outputs");
        }
        var schema = program.schema();
        var pending = new ArrayDeque<ModelStructure>();
        var visited = Collections.newSetFromMap(new IdentityHashMap<ModelStructure, Boolean>());
        pending.push(structure);
        while (!pending.isEmpty()) {
            ModelStructure current = pending.pop();
            if (!visited.add(current)) continue;
            for (String name : current.layer().stateNames()) schema.entry(name);
            for (ModelStructure child : current.children()) pending.push(child);
        }
    }

    public static ModelStructure projectStructure(ModelStructure root, StateSchema schema) {
        var names = new HashSet<>(schema.entries().stream().map(StateEntry::name).toList());
        return projectStructure(root, names, new IdentityHashMap<>());
    }

    private static ModelStructure projectStructure(ModelStructure root, Set<String> names,
                                                   Map<ModelStructure, ModelStructure> projected) {
        var existing = projected.get(root);
        if (existing != null) return existing;
        var layer = root.layer();
        var state = layer.stateNames().stream().filter(names::contains).toList();
        var children = new ArrayList<ModelStructure>(root.children().size());
        boolean changed = state.size() != layer.stateNames().size();
        for (var child : root.children()) {
            var next = projectStructure(child, names, projected);
            children.add(next);
            changed |= next != child;
        }
        var result = changed ? new ModelStructure(new LayerInfo(layer.name(), layer.kind(),
                layer.inputs(), layer.outputs(), state), children, root.attributes()) : root;
        projected.put(root, result);
        return result;
    }

    private static boolean matchesPrimitive(Operation operation, List<TensorDescriptor> inputs,
                                            List<TensorDescriptor> outputs) {
        var expected = OperationInference.infer(operation, inputs);
        if (expected.equals(outputs)) return true;
        // These operations introduce fresh extent identities on every inference when their
        // input rank is unknown; existing operand extents must still compare by identity.
        if (!(operation instanceof IndexOperation.ShapeOf || operation instanceof IndexOperation.Permute)
                || inputs.getFirst().shape().isRanked() || outputs.size() != 1) return false;
        TensorDescriptor inferred = expected.getFirst(), actual = outputs.getFirst();
        Shape shape = inferred.shape(), actualShape = actual.shape();
        if (!inferred.hasSameElementType(actual)
                || !shape.isRanked() || !actualShape.isRanked()
                || shape.rank() != actualShape.rank()) return false;
        var fresh = new HashSet<DimensionExpression.Unknown>();
        for (int axis = 0; axis < shape.rank(); axis++) {
            if (!(shape.dimension(axis) instanceof ExpressionDimension inferredDimension)
                    || !(inferredDimension.expression() instanceof DimensionExpression.Unknown a)
                    || !(actualShape.dimension(axis) instanceof ExpressionDimension actualDimension)
                    || !(actualDimension.expression() instanceof DimensionExpression.Unknown b)
                    || a.minimum() != b.minimum() || !a.maximum().equals(b.maximum()) || !fresh.add(b)) return false;
        }
        return true;
    }

    private static List<TensorDescriptor> descriptors(Graph graph, List<ValueId> values) {
        return values.stream().map(id -> graph.value(id).descriptor()).toList();
    }

    private static TensorDescriptor descriptor(Graph graph, ValueId value) {
        return graph.value(value).descriptor();
    }

    private static void validateScan(GraphOperation.Scan scan, List<TensorDescriptor> inputs,
                                     List<TensorDescriptor> outputs) {
        Graph body = scan.body().graph();
        Shape sequence = inputs.get(scan.carryCount()).shape();
        if (!sequence.isRanked() || sequence.rank() == 0)
            throw new IllegalArgumentException("Scan sequence requires a known time axis");
        Dimension time = sequence.dimension(0);
        for (int i = 0; i < body.inputs().size(); i++) {
            TensorDescriptor actual = inputs.get(i);
            Shape shape = actual.shape();
            if (i >= scan.carryCount() && i < (long) scan.carryCount() + scan.sequenceCount()) {
                if (!shape.isRanked() || shape.rank() == 0 || !shape.dimension(0).equals(time))
                    throw new IllegalArgumentException("Scan sequence time dimensions differ");
                shape = StructuredInference.sliceShape(shape);
            }
            if (!actual.withShape(shape).equals(descriptor(body, body.inputs().get(i))))
                throw new IllegalArgumentException("Scan slice/formal descriptor mismatch");
            actual.shape().knownElementCount();
        }
        int output = scan.carryCount();
        for (int i = scan.carryCount(); i < scan.body().results().size(); i++)
            requireStacked(descriptor(body, scan.body().results().get(i)), time, outputs.get(output++));
        for (ValueId residual : scan.body().residuals())
            requireStacked(descriptor(body, residual), time, outputs.get(output++));
        if (scan.lengthAware()) validateRows(scan, inputs.getLast());
    }

    private static void requireStacked(TensorDescriptor slice, Dimension time, TensorDescriptor actual) {
        if (!slice.shape().isRanked()) throw new IllegalArgumentException("Scan history requires ranked emissions and residuals");
        Dimension[] dimensions = new Dimension[slice.shape().rank() + 1];
        dimensions[0] = time;
        for (int i = 1; i < dimensions.length; i++) dimensions[i] = slice.shape().dimension(i - 1);
        Shape stacked = Shape.ofDimensions(dimensions);
        stacked.knownElementCount();
        if (!slice.withShape(stacked).equals(actual))
            throw new IllegalArgumentException("Scan stacked emission/residual descriptor mismatch");
    }

    private static IllegalArgumentException rowFailure() {
        return new IllegalArgumentException("Unproved scan row coordinate or shared-state isolation");
    }

    /** The same public descriptor algebra as ScanSemantics, with graph-local IDs in place of Tensors. */
    private static void validateRows(GraphOperation.Scan scan, TensorDescriptor lengths) {
        if (lengths.dataType() != DataType.INT64 || lengths.hasLogicalFormat()
                || !lengths.shape().isRanked() || lengths.shape().rank() != 1) throw rowFailure();
        Dimension batch = lengths.shape().dimension(0);
        Graph graph = scan.body().graph();
        Scan.ValueSemantics[] facts = new Scan.ValueSemantics[graph.values().size()];
        boolean[] dependent = new boolean[facts.length];
        ValueId[] sharedRoots = new ValueId[facts.length];
        GraphNode[] producers = new GraphNode[facts.length];
        int carry = scan.carryCount();
        for (int i = 0; i < graph.inputs().size(); i++) {
            ValueId formal = graph.inputs().get(i);
            OptionalInt axis = OptionalInt.empty();
            if (i < carry) {
                if (i < scan.rowCarryCount()) axis = OptionalInt.of(0);
                else {
                    sharedRoots[formal.value()] = scan.body().results().get(i);
                    dependent[formal.value()] = true;
                }
            } else if (i < (long) carry + scan.sequenceCount()) axis = scan.sequenceRowAxes().get(i - carry);
            facts[formal.value()] = ScanSemantics.declared(descriptor(graph, formal), axis, batch);
        }
        for (GraphNode node : graph.nodes()) {
            for (int i = 0; i < node.inputs().size(); i++) {
                ValueId input = node.inputs().get(i);
                if (dependent[input.value()] && (i != 0 || !isAdd(node)
                        || !node.outputs().getFirst().equals(sharedRoots[input.value()]))) throw rowFailure();
            }
            var local = ordinary(graph, node, facts, batch);
            for (int i = 0; i < local.size(); i++) {
                int index = node.outputs().get(i).value();
                facts[index] = local.get(i);
                producers[index] = node;
                for (int input : local.get(i).directInputs())
                    dependent[index] |= dependent[node.inputs().get(input).value()];
            }
        }
        for (int i = 0; i < carry; i++) {
            ValueId root = scan.body().results().get(i);
            Scan.ValueSemantics fact = facts[root.value()];
            if (i < scan.rowCarryCount()) {
                if (fact.rowAxis().orElse(-1) != 0 || fact.terminal()) throw rowFailure();
            } else {
                GraphNode producer = producers[root.value()];
                if (producer == null || !isAdd(producer)
                        || !producer.inputs().getFirst().equals(graph.inputs().get(i))) throw rowFailure();
                ValueId increment = producer.inputs().get(1);
                if (fact.rowAxis().isPresent() || facts[increment.value()].rowAxis().isPresent()
                        || !descriptor(graph, increment).equals(descriptor(graph, graph.inputs().get(i)))
                        || dependent[increment.value()]) throw rowFailure();
            }
        }
        for (int i = carry; i < scan.body().results().size(); i++) {
            Scan.ValueSemantics fact = facts[scan.body().results().get(i).value()];
            if (fact.rowAxis().orElse(-1) != 0 || fact.terminal()) throw rowFailure();
        }
    }

    private static boolean isAdd(GraphNode node) {
        return node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof Operation.Add;
    }

    private static List<Scan.ValueSemantics> ordinary(Graph graph, GraphNode node,
                                                      Scan.ValueSemantics[] facts, Dimension batch) {
        var inputs = node.inputs().stream().map(id -> facts[id.value()]).toList();
        return switch (node.operation()) {
            case GraphOperation.Primitive primitive -> ScanSemantics.ordinary(primitive.operation(),
                    descriptors(graph, node.inputs()), inputs, descriptors(graph, node.outputs()), batch);
            case GraphOperation.If conditional -> conditional(conditional, inputs, batch);
            case GraphOperation.While loop -> loop(loop, inputs, batch);
            case GraphOperation.RuntimeIf _, GraphOperation.RuntimeLoop _ ->
                    throw new IllegalArgumentException("Runtime control flow is not supported in a scan body");
            // The current frontend ScanSemantics likewise disallows a scan within a length-aware proof.
            case GraphOperation.Scan ignored -> throw rowFailure();
        };
    }

    /** Contributor routes returned by a region are relative to that region's formals. */
    private static Scan.ValueSemantics[] prove(Graph graph, List<Scan.ValueSemantics> inputs, Dimension batch) {
        var facts = new Scan.ValueSemantics[graph.values().size()];
        for (int i = 0; i < inputs.size(); i++) {
            Scan.ValueSemantics input = inputs.get(i);
            ScanSemantics.declared(descriptor(graph, graph.inputs().get(i)), input.rowAxis(), batch);
            facts[graph.inputs().get(i).value()] = new Scan.ValueSemantics(input.rowAxis(), input.terminal(), List.of(i));
        }
        for (GraphNode node : graph.nodes()) {
            var local = ordinary(graph, node, facts, batch);
            for (int i = 0; i < local.size(); i++) {
                Scan.ValueSemantics output = local.get(i);
                var routes = new BitSet();
                for (int input : output.directInputs())
                    add(routes, facts[node.inputs().get(input).value()].directInputs());
                facts[node.outputs().get(i).value()] = new Scan.ValueSemantics(output.rowAxis(), output.terminal(), indices(routes));
            }
        }
        return facts;
    }

    private static List<Scan.ValueSemantics> conditional(GraphOperation.If operation,
                                                         List<Scan.ValueSemantics> inputs, Dimension batch) {
        Scan.ValueSemantics predicate = inputs.getFirst();
        if (predicate.rowAxis().isPresent()) throw rowFailure();
        var operands = inputs.subList(1, inputs.size());
        var left = prove(operation.whenTrue().graph(), operands, batch);
        var right = prove(operation.whenFalse().graph(), operands, batch);
        var result = new ArrayList<Scan.ValueSemantics>();
        for (int i = 0; i < operation.whenTrue().results().size(); i++) {
            var a = left[operation.whenTrue().results().get(i).value()];
            var b = right[operation.whenFalse().results().get(i).value()];
            if (!a.rowAxis().equals(b.rowAxis())) throw rowFailure();
            var routes = new BitSet();
            add(routes, a.directInputs());
            add(routes, b.directInputs());
            result.add(selected(a, a.terminal() || b.terminal(), routes, predicate));
        }
        for (ValueId value : operation.whenTrue().residuals()) {
            var fact = left[value.value()];
            var routes = new BitSet();
            add(routes, fact.directInputs());
            result.add(selected(fact, fact.terminal(), routes, predicate));
        }
        for (ValueId value : operation.whenFalse().residuals()) {
            var fact = right[value.value()];
            var routes = new BitSet();
            add(routes, fact.directInputs());
            result.add(selected(fact, fact.terminal(), routes, predicate));
        }
        return result;
    }

    private static Scan.ValueSemantics selected(Scan.ValueSemantics value, boolean terminal,
                                                BitSet operandRoutes, Scan.ValueSemantics predicate) {
        terminal |= predicate.terminal();
        if (value.rowAxis().isPresent() && terminal) throw rowFailure();
        var routes = new ArrayList<Integer>();
        routes.add(0);
        operandRoutes.stream().forEach(index -> routes.add(index + 1));
        return new Scan.ValueSemantics(value.rowAxis(), terminal, routes);
    }

    private static List<Scan.ValueSemantics> loop(GraphOperation.While operation,
                                                  List<Scan.ValueSemantics> inputs, Dimension batch) {
        var condition = prove(operation.condition().graph(), inputs, batch)[operation.condition().results().getFirst().value()];
        if (condition.rowAxis().isPresent() || condition.terminal()) throw rowFailure();
        var body = prove(operation.body().graph(), inputs, batch);
        var updates = new ArrayList<Scan.ValueSemantics>();
        var closure = new ArrayList<BitSet>();
        for (int i = 0; i < operation.carryCount(); i++) {
            Scan.ValueSemantics next = body[operation.body().results().get(i).value()];
            if (!inputs.get(i).rowAxis().equals(next.rowAxis()) || inputs.get(i).terminal() || next.terminal())
                throw rowFailure();
            updates.add(next);
            var initial = new BitSet();
            initial.set(i);
            closure.add(initial);
        }
        boolean changed;
        do {
            changed = false;
            for (int i = 0; i < closure.size(); i++) {
                BitSet expanded = (BitSet) closure.get(i).clone();
                expand(expanded, updates.get(i).directInputs(), closure);
                expand(expanded, condition.directInputs(), closure);
                if (!expanded.equals(closure.get(i))) {
                    closure.set(i, expanded);
                    changed = true;
                }
            }
        } while (changed);
        var result = new ArrayList<Scan.ValueSemantics>();
        for (int i = 0; i < closure.size(); i++)
            result.add(new Scan.ValueSemantics(inputs.get(i).rowAxis(), false, indices(closure.get(i))));
        return result;
    }

    private static void expand(BitSet target, List<Integer> routes, List<BitSet> carry) {
        for (int input : routes) {
            if (input < carry.size()) target.or(carry.get(input));
            else target.set(input);
        }
    }

    private static void add(BitSet target, List<Integer> routes) {
        for (int input : routes) target.set(input);
    }

    private static List<Integer> indices(BitSet routes) {
        return routes.stream().boxed().toList();
    }
}
