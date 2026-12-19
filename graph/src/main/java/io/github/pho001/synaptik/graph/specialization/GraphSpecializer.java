package io.github.pho001.synaptik.graph.specialization;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.GradientPublication;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphDependencies;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphScanRows;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexInference;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.operation.ScanSemantics;
import io.github.pho001.synaptik.tensor.operation.SliceSpec;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredInference;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeBroadcast;
import io.github.pho001.synaptik.tensor.shape.ShapeTransforms;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.OptionalInt;
import java.util.stream.IntStream;

/**
 * Resolves graph shapes without constructing frontend tensors or changing local IDs.
 * Produces static descriptors throughout nested regions and rechecks operation/shape
 * consistency without executing or compiling the graph.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="shapeBindings"}
 *
 * @see ShapeBindings
 */
public final class GraphSpecializer {
    private ShapeBindings.Resolver dimensions;
    private ShapeBindings bindings;
    private final Graph root;
    private final Map<ValueId, List<Long>> shapeValues;
    private final GraphDependencies preludeNodes;
    private final Map<Shape, Shape> shapes = new HashMap<>();
    private final IdentityHashMap<Graph, Graph> graphs = new IdentityHashMap<>();
    private Map<ValueId, ShapeRead> shapeReads;

    private record ShapeRead(ValueId input, IndexOperation.ShapeOf interval) {}

    private GraphSpecializer(ShapeBindings bindings, Graph root, Map<ValueId, List<Long>> shapeValues,
                             GraphDependencies preludeNodes) {
        dimensions = new ShapeBindings.Resolver(bindings.dimensions());
        this.bindings = bindings;
        this.root = root;
        this.shapeValues = shapeValues;
        this.preludeNodes = preludeNodes;
    }

    /**
     * Specializes all graph regions and derivative target descriptors with one binding set.
     * Node/value IDs and publication roles are preserved; descriptor-based operands can be resolved
     * or composed into concrete operations.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="shapeBindings"}
     *
     * @param captured symbolic tensor-free graph and publication metadata
     * @param bindings explicit dimension assignments sufficient for static resolution
     * @return specialized graph with concrete shapes and preserved publication identities
     * @throws IllegalArgumentException if dimensions remain unbound, violate bounds or produce inconsistent descriptors
     * @throws ArithmeticException if exact dimension arithmetic exceeds long range
     * @throws NullPointerException if captured or bindings is null
     */
    public static CapturedGraph specialize(CapturedGraph captured, ShapeBindings bindings) {
        return resolve(captured, bindings, Map.of(), null).graph();
    }

    /**
     * Lists the operands read before specialization to determine output shapes.
     * @param captured graph whose top-level operations may use runtime shape, axes or slice vectors
     * @return distinct operand IDs in graph encounter order
     */
    public static List<ValueId> shapeValueInputs(CapturedGraph captured) {
        return List.copyOf(shapeValueInputLimits(captured).keySet());
    }

    /**
     * Lists top-level shape operands and their tightest consumer length limits without reading values.
     * @param captured graph whose operations may consume dimension, axes or slice vectors
     * @return maximum accepted length per operand, in graph encounter order
     */
    public static Map<ValueId, Integer> shapeValueInputLimits(CapturedGraph captured) {
        LinkedHashMap<ValueId, Integer> limits = null;
        for (var node : captured.graph().nodes()) {
            int first = firstShapeOperand(node.operation());
            if (first < 0) continue;
            if (limits == null) limits = new LinkedHashMap<>();
            int maximum = maximumShapeOperandLength(((GraphOperation.Primitive) node.operation()).operation());
            for (int i = first; i < node.inputs().size(); i++) limits.merge(node.inputs().get(i), maximum, Math::min);
        }
        return limits == null ? Map.of() : Collections.unmodifiableMap(limits);
    }

    /**
     * Returns the maximum length of a shape vector consumed by this operation.
     * Result-rank discovery has a smaller bound than general shape operands such as padding widths.
     * @param operation operation that consumes the vector
     * @return maximum accepted number of entries
     */
    public static int maximumShapeOperandLength(Operation operation) {
        return switch (operation) {
            case Operation.ReshapeFromShape _ -> 32;
            case Operation.ExpandFromShape op when !op.outputShape().isRanked() -> 32;
            case Operation.FullFromShape op when !op.outputShape().isRanked() -> 32;
            case Operation.ShapeTransformFrom op when !op.outputShape().isRanked()
                    && (op.kind() == Operation.ShapeTransform.SQUEEZE || op.kind() == Operation.ShapeTransform.UNSQUEEZE) -> 32;
            default -> 64;
        };
    }

    /**
     * Validates the concrete descriptor of a runtime shape operand without reading its values.
     * @param descriptor concrete operand descriptor
     * @param maximum maximum accepted vector length
     * @return the number of entries
     * @throws IllegalArgumentException if the operand is not a plain INT64 vector of the allowed length
     */
    public static int shapeOperandLength(TensorDescriptor descriptor, int maximum) {
        var shape = descriptor.shape();
        if (descriptor.dataType() == DataType.INT64 && !descriptor.hasLogicalFormat() && shape.rank() == 1) {
            long length = shape.elementCount();
            if (length <= maximum) return (int) length;
        }
        throw new IllegalArgumentException("Runtime shape operands require an INT64 vector of at most " + maximum + " entries");
    }

    /**
     * Reports whether the graph requires deferred execution rather than a descriptor-only specialization.
     * @param captured logical graph to inspect
     * @return whether a runtime shape operand, rank or region requires staged execution
     */
    public static boolean requiresRuntime(CapturedGraph captured) {
        return captured.graph().values().stream().anyMatch(value -> !value.descriptor().shape().isRanked())
                || captured.graph().nodes().stream().anyMatch(node -> firstShapeOperand(node.operation()) >= 0
                        || node.operation() instanceof GraphOperation.Primitive p
                        && (p.operation() instanceof Operation.RuntimeGridSample || p.operation() instanceof Operation.RuntimeGridSampleVjp)
                        || node.operation() instanceof GraphOperation.RuntimeIf
                        || node.operation() instanceof GraphOperation.RuntimeLoop);
    }

    /**
     * Extracts the computations that produce the requested operands while preserving input order.
     * @param captured original graph with shape-dependent operations
     * @param operands nonempty, distinct IDs returned by {@link #shapeValueInputs}
     * @return graph publishing those operands in the requested order
     * @throws IllegalArgumentException if an operand is not a bounded INT64 vector
     */
    public static CapturedGraph shapeValueGraph(CapturedGraph captured, List<ValueId> operands) {
        return prelude(captured.graph(), operands, shapeValueNodes(captured, operands));
    }

    /**
     * Partitions a graph at its computed shape operands, keeping shared computations in the prelude.
     * @param captured original graph with shape-dependent operations
     * @param operands nonempty, distinct shape operand IDs to read from the prelude
     * @return prelude and a recipe for specializing the remainder
     * @throws IllegalArgumentException if the operands cannot be extracted by {@link #shapeValueGraph}
     */
    public static ShapeValueStage stageShapeValues(CapturedGraph captured, List<ValueId> operands) {
        var preludeNodes = shapeValueNodes(captured, operands);
        var source = captured.graph();
        var used = new boolean[source.values().size()];
        for (var id : source.outputs()) used[id.value()] = true;
        for (var gradient : captured.gradients())
            gradient.primal().ifPresent(id -> used[id.value()] = true);
        var controls = new LinkedHashMap<ValueId, ValueId>();
        for (var node : source.nodes()) {
            if (preludeNodes.includes(node.id())) continue;
            int first = firstShapeOperand(node.operation());
            int dataArity = first < 0 ? node.inputs().size() : first;
            // Specialization removes shape operand edges, but preserves checked non-prelude nodes.
            for (int i = 0; i < dataArity; i++) used[node.inputs().get(i).value()] = true;
            if (first >= 0)
                for (int i = first; i < node.inputs().size(); i++) controls.put(node.inputs().get(i), null);
        }
        var outputs = new ArrayList<>(operands);
        var indices = new HashMap<ValueId, Integer>();
        for (int i = 0; i < operands.size(); i++) indices.put(operands.get(i), i);
        var mainInputs = new ArrayList<>(source.inputs());
        var argumentIndices = new ArrayList<Integer>();
        var controlInputs = new ArrayList<ValueId>();
        for (var node : source.nodes()) {
            if (!preludeNodes.includes(node.id())) continue;
            for (var id : node.outputs()) {
                if (!used[id.value()]) {
                    if (controls.containsKey(id)) controlInputs.add(id);
                    continue;
                }
                Integer index = indices.get(id);
                if (index == null) {
                    index = outputs.size();
                    outputs.add(id);
                }
                mainInputs.add(id);
                argumentIndices.add(index);
            }
        }
        var formals = new ArrayList<>(mainInputs);
        formals.addAll(controlInputs);
        var subset = remap(source, formals, source.outputs(), preludeNodes, false);
        controls.replaceAll((id, ignored) -> subset.value(id));
        var remainder = publications(captured, subset);
        var staged = formals.subList(source.inputs().size(), formals.size()).stream()
                .map(id -> source.value(id).descriptor()).toList();
        return new ShapeValueStage(captured, prelude(source, outputs, preludeNodes), preludeNodes,
                List.copyOf(mainInputs), List.copyOf(argumentIndices), remainder,
                Map.copyOf(controls), List.copyOf(controls.keySet()), staged);
    }

    /** Read-only prelude and continuations for one phase of runtime shape specialization. */
    public static final class ShapeValueStage {
        private final CapturedGraph source;
        private final CapturedGraph prelude;
        private final GraphDependencies preludeNodes;
        private final List<ValueId> mainInputs;
        private final List<Integer> argumentIndices;
        private final CapturedGraph remainder;
        private final Map<ValueId, ValueId> controls;
        private final List<ValueId> shapeValueInputs;
        private final List<TensorDescriptor> stagedDescriptors;

        private ShapeValueStage(CapturedGraph source, CapturedGraph prelude, GraphDependencies preludeNodes,
                                List<ValueId> mainInputs, List<Integer> argumentIndices, CapturedGraph remainder,
                                Map<ValueId, ValueId> controls, List<ValueId> shapeValueInputs,
                                List<TensorDescriptor> stagedDescriptors) {
            this.source = source;
            this.prelude = prelude;
            this.preludeNodes = preludeNodes;
            this.mainInputs = mainInputs;
            this.argumentIndices = argumentIndices;
            this.remainder = remainder;
            this.controls = controls;
            this.shapeValueInputs = shapeValueInputs;
            this.stagedDescriptors = stagedDescriptors;
        }

        /** {@return prelude with original input order, publishing shape operands before other shared values} */
        public CapturedGraph prelude() { return prelude; }

        /**
         * {@return prelude forward output indices to pass after the original main graph inputs}
         * An operand also used as data refers to its original slot in the shape operand prefix.
         */
        public List<Integer> argumentIndices() { return argumentIndices; }

        /** {@return original operand IDs read by the remainder, in its node encounter order} */
        public List<ValueId> shapeValueInputs() { return shapeValueInputs; }

        /**
         * Resolves the graph and substitutes staged inputs for the shared computations.
         * @param bindings descriptor-derived dimension assignments
         * @param shapeValues exact INT64 vectors for all original runtime shape operands
         * @return specialized remainder, with original graph inputs followed by borrowed prelude inputs
         * @throws IllegalArgumentException if shapes or operand values are inconsistent
         */
        public CapturedGraph specialize(ShapeBindings bindings, Map<ValueId, List<Long>> shapeValues) {
            var specialized = specializeShapeValues(source, bindings, shapeValues, preludeNodes).graph();
            var graph = specialized.graph();
            return publications(specialized, remap(graph, mainInputs, graph.outputs(), preludeNodes, false));
        }

        /**
         * Specializes only the remaining computations, using the actual descriptors of staged arguments.
         * @param bindings input dimension assignments, including any dimensions inferred by the prelude
         * @param shapeValues exact INT64 vectors keyed by {@link #shapeValueInputs()}
         * @param arguments concrete staged argument descriptors in {@link #argumentIndices()} order
         * @return concrete remainder and the accumulated dimension bindings
         * @throws IllegalArgumentException if shapes or operand values are inconsistent
         */
        public ShapeResolution resolve(ShapeBindings bindings, Map<ValueId, List<Long>> shapeValues,
                                       List<TensorDescriptor> arguments) {
            if (arguments.size() != argumentIndices.size() || !controls.keySet().equals(shapeValues.keySet()))
                throw new IllegalArgumentException("Shape specialization requires the staged descriptors and runtime shape operands");
            var values = new HashMap<ValueId, List<Long>>();
            controls.forEach((old, id) -> values.put(id, List.copyOf(shapeValues.get(old))));
            var formals = remainder.graph().inputs();
            List<TensorDescriptor> actual = arguments;
            if (stagedDescriptors.size() > arguments.size()) {
                var withControls = new ArrayList<>(arguments);
                for (int i = mainInputs.size(); i < formals.size(); i++)
                    withControls.add(new TensorDescriptor(DataType.INT64, Shape.of(values.get(formals.get(i)).size())));
                actual = withControls;
            }
            if (!actual.isEmpty()) bindings = ShapeBindings.infer(stagedDescriptors, actual, bindings);
            var resolved = GraphSpecializer.resolve(remainder, bindings, values, null);
            if (formals.size() == mainInputs.size()) return resolved;
            // Specialization removed the control edges. These temporary formals are not part of the device ABI.
            var graph = resolved.graph().graph();
            var main = remap(graph, formals.subList(0, mainInputs.size()), graph.outputs(), null, false);
            return new ShapeResolution(publications(resolved.graph(), main), resolved.bindings());
        }
    }

    private static CapturedGraph publications(CapturedGraph captured, RemappedGraph target) {
        var gradients = captured.gradients().stream().map(publication -> new GradientPublication(
                publication.requestIndex(), publication.targetIndex(), publication.targetDescriptor(),
                publication.primal().map(target::value), target.value(publication.value()))).toList();
        return new CapturedGraph(target.graph(), target.values(captured.forwardOutputs()), gradients);
    }

    private static GraphDependencies shapeValueNodes(CapturedGraph captured, List<ValueId> operands) {
        var source = captured.graph();
        var distinct = new HashSet<>(operands);
        if (operands.isEmpty() || distinct.size() != operands.size() || !new HashSet<>(shapeValueInputs(captured)).containsAll(distinct))
            throw new IllegalArgumentException("Expected shape operands from the original graph");
        for (var id : operands) checkShapeOperand(source, id);
        var retained = GraphDependencies.from(source, operands);
        for (var node : source.nodes().reversed()) {
            if (!retained.includes(node.id())) continue;
            int first = firstShapeOperand(node.operation());
            if (first >= 0)
                for (int i = first; i < node.inputs().size(); i++) checkShapeOperand(source, node.inputs().get(i));
        }
        return retained;
    }

    private static void checkShapeOperand(Graph source, ValueId id) {
        var descriptor = source.value(id).descriptor();
        var shape = descriptor.shape();
        if (descriptor.dataType() != DataType.INT64 || descriptor.hasLogicalFormat() || shape.isRanked() && (shape.rank() != 1
                || shape.isFullyStatic() && shape.elementCount() > 64))
            throw new IllegalArgumentException("Computed shape operands must be INT64 vectors of at most 64 entries");
    }

    private static CapturedGraph prelude(Graph source, List<ValueId> outputs, GraphDependencies retained) {
        var graph = remap(source, source.inputs(), outputs, retained, true).graph();
        return new CapturedGraph(graph, graph.outputs(), List.of());
    }

    private record RemappedGraph(Graph graph, ValueId[] ids) {
        ValueId value(ValueId id) { return ids[id.value()]; }
        List<ValueId> values(List<ValueId> old) { return old.stream().map(this::value).toList(); }
    }

    private static RemappedGraph remap(Graph source, List<ValueId> formals, List<ValueId> outputs,
                                       GraphDependencies retained, boolean prelude) {
        var ids = new ValueId[source.values().size()];
        var values = new ArrayList<GraphValue>();
        var inputs = formals.stream().map(id -> append(source, id, ids, values)).toList();
        var nodes = new ArrayList<GraphNode>();
        for (var node : source.nodes()) {
            if (retained != null && retained.includes(node.id()) != prelude) continue;
            var results = node.outputs().stream().map(id -> append(source, id, ids, values)).toList();
            nodes.add(new GraphNode(new NodeId(nodes.size()), node.operation(),
                    node.inputs().stream().map(id -> ids[id.value()]).toList(), results));
        }
        return new RemappedGraph(new Graph(values, nodes, inputs,
                outputs.stream().map(id -> ids[id.value()]).toList()), ids);
    }

    private static ValueId append(Graph source, ValueId old, ValueId[] ids, List<GraphValue> values) {
        var id = new ValueId(values.size());
        values.add(new GraphValue(id, source.value(old).descriptor()));
        ids[old.value()] = id;
        return id;
    }

    private static int firstShapeOperand(GraphOperation operation) {
        if (!(operation instanceof GraphOperation.Primitive primitive)) return -1;
        return switch (primitive.operation()) {
            case Operation.SumWithAxes _, Operation.ReduceWithAxes _, Operation.CumulativeWithAxis _,
                    Operation.ReshapeFromShape _, Operation.ExpandFromShape _,
                    Operation.SliceFromBounds _, Operation.TopKFromK _ -> 1;
            case Operation.ShapeTransformFrom transform -> transform.kind() == Operation.ShapeTransform.SQUEEZE_ALL ? -1 : 1;
            case Operation.PadFromSizes pad -> pad.mode() == IndexOperation.PadMode.CONSTANT ? 2 : 1;
            case Operation.FullFromShape _, Operation.IotaFromSize _ -> 0;
            default -> -1;
        };
    }

    /**
     * Specializes a graph using concrete dimensions and the integer values of shape inputs.
     * @param captured symbolic graph and its publication metadata
     * @param bindings descriptor-derived dimension assignments
     * @param shapeValues exact INT64 vectors keyed by IDs returned by {@link #shapeValueInputs}
     * @return specialized graph with concrete operations and preserved input and publication IDs
     * @throws IllegalArgumentException if shapes are inconsistent or operand values are missing or invalid
     */
    public static CapturedGraph specialize(CapturedGraph captured, ShapeBindings bindings, Map<ValueId, List<Long>> shapeValues) {
        return resolveShapeValues(captured, bindings, shapeValues).graph();
    }

    /**
     * Resolves a graph and retains inferred dimension assignments for dependent specializations.
     * @param captured symbolic graph and its publication metadata
     * @param bindings descriptor-derived dimension assignments
     * @param shapeValues exact INT64 vectors keyed by IDs returned by {@link #shapeValueInputs}
     * @return concrete graph and the accumulated dimension bindings
     * @throws IllegalArgumentException if shapes are inconsistent or operand values are missing or invalid
     */
    public static ShapeResolution resolveShapeValues(CapturedGraph captured, ShapeBindings bindings,
                                                     Map<ValueId, List<Long>> shapeValues) {
        return specializeShapeValues(captured, bindings, shapeValues, null);
    }

    /**
     * Concrete graph and the dimension bindings established during its specialization.
     * @param graph specialized graph with its publication metadata
     * @param bindings input and inferred result dimension assignments
     */
    public record ShapeResolution(CapturedGraph graph, ShapeBindings bindings) {}

    private static ShapeResolution specializeShapeValues(CapturedGraph captured, ShapeBindings bindings,
                                                         Map<ValueId, List<Long>> shapeValues, GraphDependencies preludeNodes) {
        if (!new HashSet<>(shapeValueInputs(captured)).equals(shapeValues.keySet()))
            throw new IllegalArgumentException("Shape specialization requires all runtime shape operands");
        var frozen = new HashMap<ValueId, List<Long>>();
        shapeValues.forEach((id, axes) -> frozen.put(id, List.copyOf(axes)));
        return resolve(captured, bindings, frozen, preludeNodes);
    }

    private static ShapeResolution resolve(CapturedGraph captured, ShapeBindings bindings, Map<ValueId, List<Long>> values,
                                           GraphDependencies preludeNodes) {
        var specializer = new GraphSpecializer(Objects.requireNonNull(bindings, "bindings"),
                Objects.requireNonNull(captured, "graph").graph(), values, preludeNodes);
        Graph graph = specializer.graph(captured.graph());
        var publications = new ArrayList<GradientPublication>(captured.gradients().size());
        for (GradientPublication publication : captured.gradients()) {
            publications.add(new GradientPublication(publication.requestIndex(), publication.targetIndex(),
                    specializer.descriptor(publication.targetDescriptor()), publication.primal(), publication.value()));
        }
        return new ShapeResolution(new CapturedGraph(graph, captured.forwardOutputs(), publications), specializer.bindings);
    }

    private record Visit(Graph graph, boolean childrenReady) {}

    private Graph graph(Graph root) {
        var pending = new ArrayDeque<Visit>();
        pending.push(new Visit(root, false));
        while (!pending.isEmpty()) {
            Visit visit = pending.pop();
            Graph source = visit.graph();
            if (graphs.containsKey(source)) continue;
            if (!visit.childrenReady()) {
                inferResults(source);
                pending.push(new Visit(source, true));
                for (GraphNode node : source.nodes()) {
                    switch (node.operation()) {
                        case GraphOperation.Primitive ignored -> { }
                        case GraphOperation.Alias ignored -> throw new IllegalArgumentException("Bind authored aliases before specialization");
                        case GraphOperation.If conditional -> {
                            pending.push(new Visit(conditional.whenFalse().graph(), false));
                            pending.push(new Visit(conditional.whenTrue().graph(), false));
                        }
                        case GraphOperation.While loop -> {
                            pending.push(new Visit(loop.body().graph(), false));
                            pending.push(new Visit(loop.condition().graph(), false));
                        }
                        case GraphOperation.Scan scan -> pending.push(new Visit(scan.body().graph(), false));
                        case GraphOperation.RuntimeIf _, GraphOperation.RuntimeLoop _ ->
                                throw new IllegalArgumentException("Runtime-directed regions require staged execution");
                    }
                }
                continue;
            }
            var values = new ArrayList<GraphValue>(source.values().size());
            for (GraphValue value : source.values()) {
                values.add(new GraphValue(value.id(), descriptor(value.descriptor())));
            }
            var nodes = new ArrayList<GraphNode>(source.nodes().size());
            Map<ValueId, GraphNode> slices = null;
            for (GraphNode node : source.nodes()) {
                if (node.operation() instanceof GraphOperation.Primitive primitive) {
                    var concrete = primitive(source, node, primitive.operation());
                    var operation = ((GraphOperation.Primitive) concrete.operation()).operation();
                    var inferred = OperationInference.infer(operation, descriptors(values, concrete.inputs()));
                    if (!inferred.equals(descriptors(values, concrete.outputs()))) {
                        throw new IllegalArgumentException("Concrete primitive result descriptors differ from inference at "
                                + node.id() + " (" + operation.getClass().getSimpleName() + ")");
                    }
                    // Do not compose through a slice whose result will arrive as a staged input.
                    if (operation instanceof IndexOperation.Slice slice
                            && (source != root || preludeNodes == null || !preludeNodes.includes(node.id()))) {
                        if (slices == null) slices = new HashMap<>();
                        var previous = slices.get(concrete.inputs().getFirst());
                        if (previous != null) {
                            var outer = (IndexOperation.Slice) ((GraphOperation.Primitive) previous.operation()).operation();
                            var output = values.get(concrete.outputs().getFirst().value()).descriptor().shape();
                            var composed = composeSlices(outer.slice(), slice.slice(), output);
                            concrete = new GraphNode(concrete.id(), new GraphOperation.Primitive(new IndexOperation.Slice(composed)),
                                    previous.inputs(), concrete.outputs());
                        }
                        slices.put(concrete.outputs().getFirst(), concrete);
                    }
                    nodes.add(concrete);
                    continue;
                }
                GraphOperation operation = switch (node.operation()) {
                    case GraphOperation.Primitive _, GraphOperation.Alias _,
                         GraphOperation.RuntimeIf _, GraphOperation.RuntimeLoop _ -> throw new AssertionError();
                    case GraphOperation.If conditional -> new GraphOperation.If(
                            region(conditional.whenTrue()), region(conditional.whenFalse()));
                    case GraphOperation.While loop -> new GraphOperation.While(
                            region(loop.condition()), region(loop.body()), loop.carryCount());
                    case GraphOperation.Scan scan -> new GraphOperation.Scan(region(scan.body()),
                            scan.carryCount(), scan.sequenceCount(), scan.invariantCount(), scan.emissionCount(),
                            scan.reverse(), scan.lengthAware(), scan.rowCarryCount(), scan.sequenceRowAxes(), scan.activity());
                };
                var concrete = new GraphNode(node.id(), operation, node.inputs(), node.outputs());
                if (operation instanceof GraphOperation.Scan scan) validateScan(values, concrete, scan);
                nodes.add(concrete);
            }
            // Reuses the graph IR's full If/While/carry/invariant/residual interface validation
            // after both sides have been specialized, rather than maintaining parallel rules.
            graphs.put(source, new Graph(values, nodes, source.inputs(), source.outputs()));
        }
        return graphs.get(root);
    }

    // Compose normalized coordinates, so reversing a strided view needs neither
    // an intermediate materialization nor a reverse kernel on that view.
    private static SliceSpec composeSlices(SliceSpec first, SliceSpec second, Shape output) {
        int rank = output.rank();
        var axes = new ArrayList<Integer>(rank);
        var starts = new ArrayList<Long>(rank);
        var lengths = new ArrayList<Long>(rank);
        var steps = new ArrayList<Long>(rank);
        for (int axis = 0; axis < rank; axis++) {
            int a = first.axes().indexOf(axis), b = second.axes().indexOf(axis);
            if (a < 0 && b < 0) continue;
            long length = ((StaticDimension) output.dimension(axis)).size();
            long firstStep = a < 0 ? 1 : first.steps().get(a);
            long start = length == 0 ? 0 : Math.addExact(a < 0 ? 0 : first.starts().get(a),
                    Math.multiplyExact(b < 0 ? 0 : second.starts().get(b), firstStep));
            long step = length <= 1 ? 1 : Math.multiplyExact(firstStep, b < 0 ? 1 : second.steps().get(b));
            axes.add(axis);
            starts.add(start);
            lengths.add(length);
            steps.add(step);
        }
        return new SliceSpec(starts, lengths, axes, steps);
    }

    /** Derives identity-based result unknowns from concrete primitive semantics, never frontend recapture. */
    private void inferResults(Graph source) {
        for (GraphNode node : source.nodes()) {
            if (!(node.operation() instanceof GraphOperation.Primitive primitive)) continue;
            boolean unresolved = false;
            for (ValueId output : node.outputs()) {
                for (var dimension : source.value(output).descriptor().shape().dimensions()) {
                    if (dimensions.find(dimension, false).isEmpty()) { unresolved = true; break; }
                }
                if (unresolved) break;
            }
            if (!unresolved) continue;
            var expected = node.outputs().stream().map(value -> source.value(value).descriptor()).toList();
            var concrete = primitive(source, node, primitive.operation());
            var actualInputs = concrete.inputs().stream().map(value -> descriptor(source.value(value).descriptor())).toList();
            var inferred = OperationInference.infer(((GraphOperation.Primitive) concrete.operation()).operation(), actualInputs);
            bindings = ShapeBindings.inferResults(expected, inferred, bindings);
            dimensions = new ShapeBindings.Resolver(bindings.dimensions());
        }
    }

    private GraphNode primitive(Graph source, GraphNode node, Operation symbolic) {
        if (symbolic instanceof Operation.SliceByDescriptor slice) {
            var input = source.value(node.inputs().getFirst()).descriptor();
            var concrete = specializeDescriptorSlice(descriptor(input).shape(), slice);
            return new GraphNode(node.id(), new GraphOperation.Primitive(concrete), List.of(node.inputs().getFirst()), node.outputs());
        }
        if (symbolic instanceof Operation.ShapeTransformFrom transform && transform.kind() == Operation.ShapeTransform.SQUEEZE_ALL) {
            var input = descriptor(source.value(node.inputs().getFirst()).descriptor());
            var shape = input.shape();
            var axes = IntStream.range(0, shape.rank()).filter(i -> shape.dimension(i).staticSize().orElseThrow() == 1)
                    .mapToLong(i -> i).boxed().toList();
            var concrete = specializeTransform(shape, transform, axes);
            return new GraphNode(node.id(), new GraphOperation.Primitive(concrete), node.inputs(), node.outputs());
        }
        int parameter = firstShapeOperand(node.operation());
        if (parameter < 0)
            return new GraphNode(node.id(), new GraphOperation.Primitive(operation(symbolic)), node.inputs(), node.outputs());
        if (source != root) throw new IllegalArgumentException("Runtime shape operands require a top-level graph operation");
        var values = shapeOperand(source, node.inputs().get(parameter));
        var input = parameter > 0 ? descriptor(source.value(node.inputs().getFirst()).descriptor()) : null;
        var concrete = switch (symbolic) {
            case Operation.SumWithAxes sum -> specializeSum(sum, input.shape().rank(), values);
            case Operation.ReduceWithAxes reduce -> new ReductionOperation.Reduce(
                    reductionAxes(input.shape().rank(), values, reduce.noopWithEmptyAxes()),
                    reduce.kind(), reduce.keepDimensions());
            case Operation.CumulativeWithAxis cumulative -> {
                int rank = input.shape().rank();
                long raw = values.getFirst();
                if (raw < -rank || raw >= rank)
                    throw new IllegalArgumentException("Cumulative axis outside data rank: " + raw);
                int axis = (int) (raw < 0 ? raw + rank : raw);
                yield cumulative.product() ? new ReductionOperation.CumProd(axis, cumulative.exclusive(), cumulative.reverse())
                        : new ReductionOperation.CumSum(axis, cumulative.exclusive(), cumulative.reverse());
            }
            case Operation.ReshapeFromShape reshape -> {
                int maximum = maximumShapeOperandLength(reshape);
                if (values.size() > maximum) throw new IllegalArgumentException("Reshape rank must not exceed " + maximum);
                var target = ShapeTransforms.resolveReshape(input.shape(), reshape.allowZero(),
                        values.stream().mapToLong(Long::longValue).toArray());
                checkDenseShape(target, input.dataType());
                yield new Operation.Reshape(target);
            }
            case Operation.ExpandFromShape _ -> {
                var target = ShapeBroadcast.broadcast(input.shape(), Shape.of(values.stream().mapToLong(Long::longValue).toArray()));
                checkDenseShape(target, input.dataType());
                yield new Operation.Expand(target);
            }
            case Operation.FullFromShape full -> {
                var target = Shape.of(values.stream().mapToLong(Long::longValue).toArray());
                checkDenseShape(target, full.value().dataType());
                yield new Operation.Full(target, full.value());
            }
            case Operation.IotaFromSize _ -> {
                var target = Shape.of(values.getFirst());
                checkDenseShape(target, DataType.INT64);
                yield new IndexOperation.Iota(target, 0, DataType.INT64);
            }
            case Operation.SliceFromBounds slice -> specializeSlice(source, node, input.shape(), slice, values);
            case Operation.PadFromSizes pad -> {
                var shape = input.shape();
                var before = new Long[shape.rank()];
                var after = new Long[shape.rank()];
                Arrays.fill(before, 0L);
                Arrays.fill(after, 0L);
                var axes = pad.hasAxes() ? shapeOperand(source, node.inputs().getLast())
                        : IntStream.range(0, shape.rank()).mapToLong(i -> i).boxed().toList();
                if (values.size() != 2 * axes.size()) throw new IllegalArgumentException("Invalid Pad widths length");
                var selected = selectedAxes(shape.rank(), axes);
                for (int i = 0; i < selected.length; i++) {
                    before[selected[i]] = values.get(i);
                    after[selected[i]] = values.get(i + selected.length);
                }
                yield new IndexOperation.BoundaryPad(List.of(before), List.of(after), pad.mode());
            }
            case Operation.ShapeTransformFrom transform -> specializeTransform(input.shape(), transform, values);
            case Operation.TopKFromK top -> {
                long k = values.getFirst();
                if (k <= 0) throw new IllegalArgumentException("TopK K must be positive");
                yield new ReductionOperation.TopK(top.axis(), k, top.largest(), top.sorted());
            }
            default -> throw new AssertionError(symbolic);
        };
        if (symbolic instanceof Operation.PadFromSizes || symbolic instanceof Operation.ShapeTransformFrom) {
            var operands = node.inputs().subList(0, parameter).stream()
                    .map(id -> descriptor(source.value(id).descriptor())).toList();
            var result = OperationInference.infer(concrete, operands);
            checkDenseShape(result.getFirst().shape(), result.getFirst().dataType());
        }
        return new GraphNode(node.id(), new GraphOperation.Primitive(concrete), node.inputs().subList(0, parameter), node.outputs());
    }

    private List<Long> shapeOperand(Graph source, ValueId id) {
        var values = shapeValues.get(id);
        if (values == null) values = descriptorShapeOperand(id);
        var shape = descriptor(source.value(id).descriptor()).shape();
        if (!shape.isRanked() || shape.rank() != 1 || values.size() > 64
                || values.size() != shape.dimension(0).staticSize().orElseThrow())
            throw new IllegalArgumentException("Runtime shape operand must be a vector of the expected length");
        return values;
    }

    private List<Long> descriptorShapeOperand(ValueId id) {
        if (shapeReads == null) {
            shapeReads = new HashMap<>();
            for (var node : root.nodes()) {
                if (node.operation() instanceof GraphOperation.Primitive primitive
                        && primitive.operation() instanceof IndexOperation.ShapeOf interval) {
                    shapeReads.put(node.outputs().getFirst(), new ShapeRead(node.inputs().getFirst(), interval));
                }
            }
        }
        var read = shapeReads.get(id);
        if (read == null) throw new IllegalArgumentException("Shape specialization requires all runtime shape operands");
        var input = descriptor(root.value(read.input()).descriptor()).shape();
        int start = read.interval().start();
        int end = read.interval().end();
        if (start < 0 || end < start || end > input.rank())
            throw new IllegalArgumentException("Invalid shape axis range: " + start + ".." + end);
        return input.dimensions().subList(start, end).stream().map(d -> d.staticSize().orElseThrow()).toList();
    }

    private static int[] selectedAxes(int rank, List<Long> axes) {
        var selected = new int[axes.size()];
        var used = new boolean[rank];
        for (int i = 0; i < selected.length; i++) {
            long raw = axes.get(i);
            if (raw < -rank || raw >= rank) throw new IllegalArgumentException("Axis outside rank " + rank + ": " + raw);
            int axis = (int) (raw < 0 ? raw + rank : raw);
            if (used[axis]) throw new IllegalArgumentException("Duplicate axis: " + raw);
            selected[i] = axis;
            used[axis] = true;
        }
        return selected;
    }

    private static Operation specializeTransform(Shape input, Operation.ShapeTransformFrom transform, List<Long> values) {
        var kind = transform.kind();
        if (kind == Operation.ShapeTransform.TILE) return new IndexOperation.Tile(values);
        boolean squeeze = kind != Operation.ShapeTransform.UNSQUEEZE;
        int resultRank = input.rank() + (squeeze ? -values.size() : values.size());
        if (transform.outputShape().rank() != resultRank)
            throw new IllegalArgumentException(kind + " runtime axes produce rank " + resultRank
                    + ", expected " + transform.outputShape().rank());
        int rank = squeeze ? input.rank() : input.rank() + values.size();
        var selected = new boolean[rank];
        for (int axis : selectedAxes(rank, values)) selected[axis] = true;
        var target = new long[squeeze ? rank - values.size() : rank];
        for (int axis = 0, cursor = 0; axis < rank; axis++) {
            if (squeeze && selected[axis]) {
                if (input.dimension(axis).staticSize().orElseThrow() != 1)
                    throw new IllegalArgumentException("Cannot squeeze non-singleton axis " + axis);
            } else if (squeeze) {
                target[cursor++] = input.dimension(axis).staticSize().orElseThrow();
            } else {
                target[axis] = selected[axis] ? 1 : input.dimension(cursor++).staticSize().orElseThrow();
            }
        }
        return new Operation.Reshape(Shape.of(target));
    }

    private IndexOperation.Slice specializeSlice(Graph source, GraphNode node, Shape shape, Operation.SliceFromBounds slice,
                                                  List<Long> starts) {
        var inputs = node.inputs();
        var ends = shapeOperand(source, inputs.get(2));
        int count = starts.size();
        if (count > shape.rank() || ends.size() != count)
            throw new IllegalArgumentException("Slice starts and ends must have the same length within the data rank");
        var rawAxes = slice.hasAxes() ? shapeOperand(source, inputs.get(3)) : null;
        var rawSteps = slice.hasSteps() ? shapeOperand(source, inputs.getLast()) : null;
        if (rawAxes != null && rawAxes.size() != count || rawSteps != null && rawSteps.size() != count)
            throw new IllegalArgumentException("Slice axes and steps must match the bounds length");
        int[] axes = rawAxes == null ? new int[count] : selectedAxes(shape.rank(), rawAxes);
        long[] steps = new long[count];
        for (int i = 0; i < count; i++) {
            if (rawAxes == null) axes[i] = i;
            steps[i] = rawSteps == null ? 1 : rawSteps.get(i);
        }
        return new IndexOperation.Slice(IndexInference.slice(shape, starts.stream().mapToLong(Long::longValue).toArray(),
                ends.stream().mapToLong(Long::longValue).toArray(), axes, steps));
    }

    private IndexOperation.Slice specializeDescriptorSlice(Shape shape, Operation.SliceByDescriptor slice) {
        int count = slice.axes().size();
        var starts = new long[count];
        var ends = new long[count];
        var axes = new int[count];
        var steps = new long[count];
        for (int i = 0; i < count; i++) {
            var selection = slice.axes().get(i);
            starts[i] = sliceBound(selection.start());
            ends[i] = sliceBound(selection.end());
            axes[i] = selection.axis();
            steps[i] = selection.step();
        }
        return new IndexOperation.Slice(IndexInference.slice(shape, starts, ends, axes, steps));
    }

    private long sliceBound(Operation.SliceBound bound) {
        return bound.extent().isEmpty() ? bound.offset()
                : Math.addExact(dimensions.resolve(bound.extent().get()), bound.offset());
    }

    private static Operation specializeSum(Operation.SumWithAxes sum, int rank, List<Long> axes) {
        return new Operation.Sum(reductionAxes(rank, axes, sum.noopWithEmptyAxes()), sum.keepDimensions());
    }

    private static List<Integer> reductionAxes(int rank, List<Long> axes, boolean noopWithEmptyAxes) {
        if (axes.size() > rank)
            throw new IllegalArgumentException("Reduction axis count does not match the input or exceeds the data rank");
        var selected = new boolean[rank];
        if (axes.isEmpty() && !noopWithEmptyAxes) Arrays.fill(selected, true);
        for (long axis : axes) {
            if (axis < -rank || axis >= rank) throw new IllegalArgumentException("Reduction axis outside data rank: " + axis);
            int normalized = (int) (axis < 0 ? axis + rank : axis);
            if (selected[normalized]) throw new IllegalArgumentException("Duplicate reduction axis: " + axis);
            selected[normalized] = true;
        }
        return IntStream.range(0, rank).filter(axis -> selected[axis]).boxed().toList();
    }

    private static void checkDenseShape(Shape target, DataType type) {
        long remaining = (Integer.MAX_VALUE - 8L) / Math.max(1, (type.bitWidth() + 7) / 8);
        for (long size : target.toLongArray()) {
            if (size > remaining) throw new IllegalArgumentException("Runtime shape exceeds the dense value size limit: " + target);
            remaining /= Math.max(1, size);
        }
    }

    private GraphRegion region(GraphRegion source) {
        return new GraphRegion(Objects.requireNonNull(graphs.get(source.graph()), "specialized region"),
                source.results(), source.residuals());
    }

    private TensorDescriptor descriptor(TensorDescriptor descriptor) {
        return descriptor.withShape(shape(descriptor.shape()));
    }

    private Shape shape(Shape source) {
        if (!source.isRanked()) throw new IllegalArgumentException("Unknown rank requires staged execution");
        Shape cached = shapes.get(source);
        if (cached != null) return cached;
        Shape concrete;
        if (source.isFullyStatic()) {
            concrete = source;
        } else {
            long[] sizes = new long[source.rank()];
            for (int axis = 0; axis < sizes.length; axis++) sizes[axis] = dimensions.resolve(source.dimension(axis));
            concrete = Shape.of(sizes);
        }
        concrete.elementCount();
        shapes.put(source, concrete);
        return concrete;
    }

    private Operation operation(Operation operation) {
        return switch (operation) {
            case Operation.Full full -> new Operation.Full(shape(full.shape()), full.value());
            case IndexOperation.Iota iota -> new IndexOperation.Iota(shape(iota.shape()), iota.axis(), iota.dataType());
            case IndexOperation.DescriptorRange range -> new IndexOperation.DescriptorRange(shape(range.shape()), range.step());
            case IndexOperation.ExpandChecked expand -> new IndexOperation.ExpandChecked(shape(expand.requested()));
            case IndexOperation.ReshapeChecked reshape -> new IndexOperation.ReshapeChecked(shape(reshape.targetShape()), reshape.inferredAxis());
            case StructuredOperation.RandomUniform random -> new StructuredOperation.RandomUniform(shape(random.shape()), random.dataType());
            case StructuredOperation.RandomNormal random -> new StructuredOperation.RandomNormal(shape(random.shape()), random.dataType());
            case StructuredOperation.RandomDraw draw -> new StructuredOperation.RandomDraw(shape(draw.shape()),
                    draw.dataType(), draw.normal(), draw.first(), draw.second(), draw.seed(), draw.like());
            case Operation.Reshape reshape -> new Operation.Reshape(shape(reshape.targetShape()));
            case Operation.Expand expand -> new Operation.Expand(shape(expand.targetShape()));
            case Operation.SumToShape sum -> new Operation.SumToShape(shape(sum.targetShape()));
            case IndexOperation.Crop crop -> new IndexOperation.Crop(shape(crop.targetShape()), shape(crop.prefixShape()));
            case IndexOperation.PrefixUpdate update -> new IndexOperation.PrefixUpdate(shape(update.prefixShape()));
            case NeuralOperation.LayerNorm norm -> new NeuralOperation.LayerNorm(shape(norm.normalizedShape()), norm.epsilon());
            case NeuralOperation.AffineLayerNorm norm -> new NeuralOperation.AffineLayerNorm(shape(norm.normalizedShape()), norm.epsilon());
            case NeuralOperation.RmsNorm norm -> new NeuralOperation.RmsNorm(shape(norm.normalizedShape()), norm.epsilon());
            case NeuralOperation.AffineRmsNorm norm -> new NeuralOperation.AffineRmsNorm(shape(norm.normalizedShape()), norm.epsilon());
            case SpatialOperation.Fold2d fold -> new SpatialOperation.Fold2d(shape(fold.outputShape()), fold.window());
            case SpatialOperation.Fold3d fold -> new SpatialOperation.Fold3d(shape(fold.outputShape()), fold.window());
            case SpatialOperation.WindowSum2dTranspose sum ->
                    new SpatialOperation.WindowSum2dTranspose(shape(sum.outputShape()), sum.window());
            case SpatialOperation.WindowSum3dTranspose sum ->
                    new SpatialOperation.WindowSum3dTranspose(shape(sum.outputShape()), sum.window());
            case SpatialOperation.Conv2dInputGrad gradient ->
                    new SpatialOperation.Conv2dInputGrad(shape(gradient.inputShape()), gradient.geometry());
            case SpatialOperation.Conv2dWeightGrad gradient ->
                    new SpatialOperation.Conv2dWeightGrad(shape(gradient.weightShape()), gradient.geometry());
            case SpatialOperation.Conv3dInputGrad gradient ->
                    new SpatialOperation.Conv3dInputGrad(shape(gradient.inputShape()), gradient.geometry());
            case SpatialOperation.Conv3dWeightGrad gradient ->
                    new SpatialOperation.Conv3dWeightGrad(shape(gradient.weightShape()), gradient.geometry());
            default -> operation;
        };
    }

    private static List<TensorDescriptor> descriptors(List<GraphValue> values, List<ValueId> ids) {
        return ids.stream().map(id -> values.get(id.value()).descriptor()).toList();
    }

    /** Graph IR intentionally leaves the time-stacked scan ABI to this lowering boundary. */
    private static void validateScan(List<GraphValue> values, GraphNode node, GraphOperation.Scan scan) {
        List<TensorDescriptor> inputs = descriptors(values, node.inputs());
        List<TensorDescriptor> outputs = descriptors(values, node.outputs());
        Graph body = scan.body().graph();
        List<TensorDescriptor> formals = descriptors(body.values(), body.inputs());
        int carries = scan.carryCount(), sequences = scan.sequenceCount();
        Shape firstSequence = inputs.get(carries).shape();
        if (firstSequence.rank() == 0) throw new IllegalArgumentException("Scan sequence requires a time axis");
        long time = ((StaticDimension) firstSequence.dimension(0)).size();
        for (int i = 0; i < sequences; i++) {
            TensorDescriptor sequence = inputs.get(carries + i);
            Shape shape = sequence.shape();
            if (shape.rank() == 0 || !shape.dimension(0).equals(firstSequence.dimension(0))) {
                throw new IllegalArgumentException("Scan sequence time mismatch at " + i);
            }
            requireSame(sequence.withShape(StructuredInference.sliceShape(shape)),
                    formals.get(carries + i), "Scan sequence slice " + i);
        }
        int output = carries;
        for (int i = 0; i < scan.emissionCount(); i++) {
            requireStacked(outputs.get(output++), body.value(scan.body().results().get(carries + i)).descriptor(), time);
        }
        for (ValueId residual : scan.body().residuals()) {
            requireStacked(outputs.get(output++), body.value(residual).descriptor(), time);
        }
        if (scan.lengthAware()) {
            TensorDescriptor lengths = inputs.getLast();
            if (lengths.dataType() != DataType.INT64 || lengths.hasLogicalFormat() || lengths.shape().rank() != 1) {
                throw new IllegalArgumentException("Scan lengths must be a rank-one INT64 tensor");
            }
            var batch = lengths.shape().dimension(0);
            for (int i = 0; i < formals.size(); i++) GraphScanRows.formal(scan, i, batch);
            for (int i = 0; i < scan.emissionCount(); i++) {
                ScanSemantics.declared(body.value(scan.body().results().get(carries + i)).descriptor(),
                        OptionalInt.of(0), batch);
            }
        }
    }

    private static void requireStacked(TensorDescriptor actual, TensorDescriptor step, long time) {
        requireSame(actual, step.withShape(StructuredInference.stacked(step.shape(), time)),
                "Scan stacked result/residual");
    }

    private static void requireSame(TensorDescriptor actual, TensorDescriptor expected, String role) {
        if (!actual.equals(expected)) {
            throw new IllegalArgumentException(role + " descriptor mismatch: " + actual + " != " + expected);
        }
    }
}
