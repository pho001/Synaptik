package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredAdjoints.DenseRow;
import io.github.pho001.synaptik.artifact.StructuredGraph.Annotated;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.If;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
import io.github.pho001.synaptik.artifact.StructuredGraph.Loop;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphScanActivity;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.graph.specialization.ExtentEquivalence;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.autograd.ScanReplayVjp;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.RuntimeRandomResiduals;
import io.github.pho001.synaptik.tensor.internal.RuntimeRegionBindings;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.operation.ScanActivity;
import io.github.pho001.synaptik.tensor.operation.StructuredInference;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BiFunction;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.stream.IntStream;

import static io.github.pho001.synaptik.tensor.Scan.applyRuntimeFixed;
import static io.github.pho001.synaptik.tensor.Scan.fromTimeMajor;
import static io.github.pho001.synaptik.tensor.Scan.toTimeMajor;

/** Reifies a typed dense row with no implicit effects, independently of its source format. */
final class DenseRowReplay {
    private DenseRowReplay() {}

    static Optional<DenseRow> close(Block row, List<String> formalOrder) {
        var names = new ArrayList<>(formalOrder);
        var formals = new HashSet<>(names);
        if (formals.size() != names.size() || row.inputs().size() != names.size()
                || row.inputs().stream().anyMatch(port -> !formals.contains(port.name())))
            throw new IllegalArgumentException("Dense row formal order must name every explicit input exactly once");
        var plan = plan(row);
        if (plan == null) return Optional.empty();
        var lexical = plan.captures().stream().filter(Lexical.class::isInstance).map(Lexical.class::cast).toList();
        var stored = plan.captures().stream().filter(Stored.class::isInstance).map(Stored.class::cast).toList();
        var operands = new ArrayList<Operand>(names(names));
        operands.addAll(lexical);
        operands.addAll(stored);
        return Optional.of(new BoundRow(plan, List.copyOf(operands), lexical.stream().map(Lexical::name).toList(),
                stored.stream().map(Stored::slot).toList()));
    }

    private record BoundRow(Plan plan, List<Operand> names, List<String> captures, List<StateEntry> stored) implements DenseRow {
        @Override public Optional<Kernel> readState(Supplier<String> outputName) {
            return stored.isEmpty() ? Optional.empty() : Optional.of(StructuredOps.readState(stored, outputName));
        }
        @Override public FunctionBody bind(List<TensorDescriptor> arguments) { return plan.bind(names, arguments); }
    }

    private sealed interface Operand permits Lexical, Stored {}
    private record Lexical(String name) implements Operand {}
    private record Stored(StateEntry slot) implements Operand {}

    private static List<Operand> names(List<String> lexical) {
        return lexical.stream().<Operand>map(Lexical::new).toList();
    }

    private record Instruction(List<Operand> inputs, List<Port> outputs, Function<List<Tensor>, List<Tensor>> evaluate,
                               Pins pins, Pins publications, boolean validatesRegion) {
        Instruction(List<Operand> inputs, List<Port> outputs, Function<List<Tensor>, List<Tensor>> evaluate) {
            this(inputs, outputs, evaluate, null, null, false);
        }

        Instruction(List<Operand> inputs, List<Port> outputs, Function<List<Tensor>, List<Tensor>> evaluate,
                    boolean validatesRegion) {
            this(inputs, outputs, evaluate, null, null, validatesRegion);
        }

        boolean validates() {
            return validatesRegion || publications != null || pins != null && !pins.observations().isEmpty();
        }
    }

    private record Plan(Block block, List<Instruction> steps, List<Operand> captures, boolean validates) {
        FunctionBody bind(List<Operand> names, List<TensorDescriptor> descriptors) {
            if (descriptors.size() != names.size()) throw new IllegalArgumentException("Dense row argument count differs");
            var scope = new HashMap<Operand, Tensor>();
            var formals = descriptors.stream().map(Tensor::input).toList();
            for (int i = 0; i < names.size(); i++) scope.put(names.get(i), formals.get(i));
            for (var port : block.inputs()) {
                if (!port.type().accepts(new ValueType.Tensor(scope.get(new Lexical(port.name())).descriptor())))
                    throw new IllegalArgumentException("Dense row argument type differs: " + port.name());
            }
            Tensor proof = null;
            for (var step : steps) {
                var args = step.inputs().stream().map(scope::get).toList();
                var outputs = step.evaluate().apply(args);
                var pins = step.pins();
                if (step.validatesRegion() || pins != null && !pins.observations().isEmpty() && pins.needsProof(args)) {
                    var check = pins == null
                            // Keep a validating nested invocation live even when none of its results is used.
                            ? RuntimeShapeOps.shape(outputs.getFirst()).lessThan(Tensor.scalar(ScalarValue.int64(0))).any().logicalNot()
                            : pins.prove(args);
                    proof = proof == null ? check : proof.logicalAnd(check);
                }
                if (step.publications() != null && step.publications().needsProof(outputs)) {
                    var check = step.publications().prove(outputs);
                    proof = proof == null ? check : proof.logicalAnd(check);
                }
                for (int i = 0; i < outputs.size(); i++) scope.put(new Lexical(step.outputs().get(i).name()), outputs.get(i));
            }
            var outputs = block.outputs().stream().map(port -> scope.get(new Lexical(port.name()))).toList();
            return FunctionBody.recomputing(formals, proof == null ? outputs : requireProof(outputs, proof));
        }
    }

    private static List<Tensor> requireProof(List<Tensor> outputs, Tensor proof) {
        // Selection is bit-preserving, and its pullback also depends on the proof.
        return outputs.stream().map(value -> Tensor.where(proof, value, value)).toList();
    }

    private static Plan plan(Block row) {
        var defined = new HashSet<String>();
        for (var input : row.inputs()) if (!dense(input.type()) || !defined.add(input.name())) return null;
        var captures = new LinkedHashSet<Operand>();
        var steps = new ArrayList<Instruction>(row.steps().size());
        boolean validates = false;
        for (var step : row.steps()) {
            var operation = step instanceof Annotated annotated ? annotated.operation() : step;
            // A free shape-query operand might be a host text/complex value, not one
            // tensor field. Only local dense inputs and definitions establish its ABI.
            if (operation instanceof ValueOperation value && !defined.containsAll(value.inputs())) return null;
            var instruction = operation instanceof Kernel kernel && row.steps().size() == 1
                    && !row.outputs().isEmpty() && row.outputs().size() < kernel.outputs().size()
                    && kernel.outputs().containsAll(row.outputs())
                    ? kernel(kernel, row.outputs()) : instruction(operation);
            if (instruction == null) return null;
            if (instruction.validates() && instruction.outputs().isEmpty()) return null;
            validates |= instruction.validates();
            for (var input : instruction.inputs())
                if (!(input instanceof Lexical lexical) || !defined.contains(lexical.name())) captures.add(input);
            for (var port : step.outputs()) if (!dense(port.type()) || !defined.add(port.name())) return null;
            steps.add(instruction);
        }
        for (var output : row.outputs()) {
            if (!dense(output.type())) return null;
            if (!defined.contains(output.name())) captures.add(new Lexical(output.name()));
        }
        if (validates && row.outputs().isEmpty()) return null;
        return new Plan(row, List.copyOf(steps), List.copyOf(captures), validates);
    }

    private static boolean dense(ValueType type) {
        return type instanceof ValueType.Tensor;
    }

    static boolean shapeQuery(ValueOperation operation) {
        return operation.kind() == ValueKind.VALUE_SHAPE || operation.kind() == ValueKind.VALUE_SIZE;
    }

    private static Instruction instruction(Step step) {
        return switch (step) {
            case Kernel kernel -> kernel(kernel, kernel.outputs());
            case Builtin builtin when builtin.kind() == Kind.IDENTITY ->
                    new Instruction(names(builtin.inputs()), builtin.outputs(), arguments -> arguments);
            case ValueOperation value when shapeQuery(value) -> new Instruction(names(value.inputs()), value.outputs(), args -> {
                var input = args.getFirst();
                if (value.kind() == ValueKind.VALUE_SIZE) return List.of(RuntimeShapeOps.shape(input).prod());
                var bounds = value.integers();
                int start = Math.clamp(bounds.getFirst(), Integer.MIN_VALUE, Integer.MAX_VALUE);
                int end = Math.clamp(bounds.getLast(), Integer.MIN_VALUE, Integer.MAX_VALUE);
                return List.of(RuntimeShapeOps.shape(input, start, end));
            });
            case If branch -> conditional(branch);
            case Loop loop -> recurrence(loop);
            case Scan scan -> traversal(scan);
            default -> null;
        };
    }

    private static Instruction kernel(Kernel kernel, List<Port> outputs) {
        var state = kernel.graph();
        var captured = state.graph();
        var graph = captured.graph();
        if (state.forwardOutputCount() != kernel.outputs().size()
                || kernel.inputs().size() + state.bindings().size() != graph.inputs().size()
                || !readOnly(kernel) || !supported(graph)) return null;
        var pins = Pins.plan(graph, graph.inputs(), kernel.dimensions());
        var forward = captured.forwardOutputs();
        var selected = outputs == kernel.outputs() ? forward.subList(0, outputs.size())
                : outputs.stream().map(port -> forward.get(kernel.outputs().indexOf(port))).toList();
        var publications = Pins.publications(graph, outputs, selected);
        var staged = pins == null && !kernel.dimensions().isEmpty()
                ? ValidationRoots.plan(graph, selected, forward.subList(kernel.outputs().size(), forward.size()),
                        kernel.dimensions()) : null;
        if (pins == null && staged == null && !kernel.dimensions().isEmpty()) return null;
        var arguments = new Operand[graph.inputs().size()];
        for (int i = 0; i < state.bindings().size(); i++) {
            var binding = state.bindings().get(i);
            var entry = state.schema().entries().get(i);
            var link = kernel.stateNames().get(entry.name());
            arguments[binding.inputIndex()] = new Stored(new StateEntry(link, entry.role(), entry.descriptor()));
        }
        for (int i = 0, lexical = 0; i < arguments.length; i++)
            if (arguments[i] == null) arguments[i] = new Lexical(kernel.inputs().get(lexical++));
        return new Instruction(List.of(arguments), outputs, actuals -> {
            var values = evaluate(graph, actuals);
            var results = selected.stream().map(id -> values[id.value()]).toList();
            return staged == null ? results : requireProof(results, staged.prove(values));
        }, pins, publications, staged != null);
    }

    static boolean readOnly(Kernel kernel) {
        var state = kernel.graph();
        for (int i = 0; i < state.bindings().size(); i++) {
            var entry = state.schema().entries().get(i);
            if (state.bindings().get(i).updateIndex().isPresent() || entry.role() == StateRole.RNG
                    || !kernel.stateNames().containsKey(entry.name())) return false;
        }
        return true;
    }

    static Step reinfer(Kernel kernel, Annotated annotation, List<Port> operands, List<String> outputs) {
        var state = kernel.graph();
        var captured = state.graph();
        var graph = captured.graph();
        if (state.forwardOutputCount() != outputs.size()
                || !captured.gradients().isEmpty()
                || operands.size() + state.bindings().size() != graph.inputs().size()
                || operands.stream().anyMatch(port -> !dense(port.type()))) return null;

        var descriptors = new TensorDescriptor[graph.inputs().size()];
        for (var binding : state.bindings())
            descriptors[binding.inputIndex()] = graph.value(graph.inputs().get(binding.inputIndex())).descriptor();
        boolean changed = false;
        for (int i = 0, lexical = 0; i < descriptors.length; i++) {
            if (descriptors[i] != null) continue;
            var actual = ((ValueType.Tensor) operands.get(lexical++).type()).descriptor();
            var formal = graph.value(graph.inputs().get(i)).descriptor();
            if (!formal.hasSameElementType(actual)) return null;
            descriptors[i] = actual;
            changed |= !formal.equals(actual);
        }

        var descriptions = annotation == null ? null : annotation.descriptions();
        if (changed) {
            var retired = independentInputs(graph, descriptors);
            if (retired == null || !retired.isEmpty()
                    && kernel.dimensions().keySet().stream().anyMatch(pin -> !portableExtent(pin, retired))) return null;
            var original = graph;
            var export = descriptions == null ? Optional.<Graph>empty() : descriptions.exportGraph();
            if (export.isPresent()) descriptions.check(original);
            var rebound = reinferGraph(export.orElse(original), descriptors, retired);
            if (rebound == null) return null;
            if (export.isPresent()) {
                graph = new Graph(rebound.values().subList(0, original.values().size()),
                        rebound.nodes().subList(0, original.nodes().size()), original.inputs(), original.outputs());
                descriptions = new GraphAnnotations(descriptions.nodes(), descriptions.configurations(), Optional.of(rebound));
            } else graph = rebound;
            // Private forward roots supply actual extents during specialization. Keep
            // their captured roles and reject changes to the descriptors they validate.
            for (int i = state.forwardOutputCount(); i < captured.forwardOutputs().size(); i++) {
                var root = captured.forwardOutputs().get(i);
                if (!original.value(root).descriptor().equals(graph.value(root).descriptor())) return null;
            }
            if (!keepsPinnedExtents(original, graph, kernel.dimensions().keySet())) return null;
            if (descriptions != null) descriptions.check(graph);
            var publication = new CapturedGraph(graph, captured.forwardOutputs(), List.of());
            state = new StatefulGraph(publication, state.schema(), state.bindings(), state.forwardOutputCount());
        }
        var ports = new ArrayList<Port>(outputs.size());
        for (int i = 0; i < outputs.size(); i++) {
            var type = kernel.outputs().get(i).type();
            if (changed) {
                var rebound = state.graph();
                var inferred = new ValueType.Tensor(rebound.graph().value(rebound.forwardOutputs().get(i)).descriptor());
                if (type.equals(new ValueType.Tensor(captured.graph().value(captured.forwardOutputs().get(i)).descriptor())))
                    type = inferred;
                else if (!type.accepts(inferred)) return null;
                // A separate publication declaration remains checked by the structured executor.
            }
            ports.add(new Port(outputs.get(i), type));
        }
        var rebound = new Kernel(operands.stream().map(Port::name).toList(), ports, state, kernel.dimensions(), kernel.stateNames());
        return descriptions == null ? rebound : new Annotated(rebound, descriptions, annotation.ports());
    }

    private static boolean keepsPinnedExtents(Graph original, Graph rebound, Set<Dimension> pins) {
        if (pins.isEmpty()) return true;
        var removed = new HashSet<Dimension>();
        for (var value : original.values()) {
            var current = rebound.value(value.id());
            if (value == current) continue;
            var before = value.descriptor().shape();
            var after = current.descriptor().shape();
            if (!before.isRanked()) continue;
            var sameRank = after.isRanked() && before.rank() == after.rank();
            for (int axis = 0; axis < before.rank(); axis++) {
                var extent = before.dimension(axis);
                if (!(extent instanceof StaticDimension) && (!sameRank || !extent.equals(after.dimension(axis))))
                    removed.add(extent);
            }
        }
        return pins.stream().allMatch(pin -> portableExtent(pin, removed));
    }

    /** Re-infers in local ID order; both published and private boundaries stay in place. */
    private static Graph reinferGraph(Graph graph, TensorDescriptor[] descriptors, Set<Dimension> retired) {
        var values = new ArrayList<>(graph.values());
        List<GraphNode> nodes = graph.nodes();
        boolean changed = false;
        for (int i = 0; i < descriptors.length; i++) {
            var id = graph.inputs().get(i);
            if (!graph.value(id).descriptor().equals(descriptors[i])) {
                values.set(id.value(), new GraphValue(id, descriptors[i]));
                changed = true;
            }
        }
        for (var node : graph.nodes()) {
            var operation = node.operation();
            boolean newInputs = node.inputs().stream().anyMatch(id -> graph.value(id) != values.get(id.value()));
            List<TensorDescriptor> outputs;
            switch (operation) {
                case GraphOperation.Primitive primitive -> {
                    if (!newInputs) continue;
                    var rebound = reinferPrimitive(primitive.operation(), graph, values, node);
                    if (rebound == null) return null;
                    if (!primitive.operation().equals(rebound.operation()))
                        operation = new GraphOperation.Primitive(rebound.operation());
                    outputs = rebound.outputs();
                }
                case GraphOperation.If branch -> {
                    if (!newInputs && retired.isEmpty()) continue;
                    var yes = reinferBranch(branch.whenTrue(), node, values, retired);
                    var no = branch.whenTrue() == branch.whenFalse() ? yes
                            : reinferBranch(branch.whenFalse(), node, values, retired);
                    if (yes == null || no == null) return null;
                    if (yes == branch.whenTrue() && no == branch.whenFalse()) continue;
                    operation = new GraphOperation.If(yes, no);
                    var slots = new ArrayList<TensorDescriptor>(node.outputs().size());
                    for (var id : yes.results()) slots.add(yes.graph().value(id).descriptor());
                    for (var id : yes.residuals()) slots.add(yes.graph().value(id).descriptor());
                    for (var id : no.residuals()) slots.add(no.graph().value(id).descriptor());
                    outputs = slots;
                }
                case GraphOperation.RuntimeIf branch -> {
                    if (!newInputs && retired.isEmpty()) continue;
                    var yes = reinferBranch(branch.whenTrue(), node, values, retired);
                    var no = branch.whenTrue() == branch.whenFalse() ? yes
                            : reinferBranch(branch.whenFalse(), node, values, retired);
                    if (yes == null || no == null) return null;
                    if (yes == branch.whenTrue() && no == branch.whenFalse()) continue;
                    operation = new GraphOperation.RuntimeIf(yes, no);
                    var slots = new ArrayList<TensorDescriptor>(node.outputs().size());
                    for (int i = 0; i < node.outputs().size(); i++) {
                        var before = graph.value(node.outputs().get(i)).descriptor();
                        var a = branchResult(yes, i);
                        var b = branchResult(no, i);
                        slots.add(rejoin(before, branchResult(branch.whenTrue(), i), branchResult(branch.whenFalse(), i), a, b));
                    }
                    outputs = slots;
                }
                default -> { return null; }
            }
            if (outputs.size() != node.outputs().size()) return null;
            if (operation != node.operation()) {
                if (nodes == graph.nodes()) nodes = new ArrayList<>(nodes);
                nodes.set(node.id().value(), new GraphNode(node.id(), operation, node.inputs(), node.outputs()));
            }
            for (int i = 0; i < outputs.size(); i++) {
                var id = node.outputs().get(i);
                var descriptor = outputs.get(i);
                if (!graph.value(id).descriptor().equals(descriptor)) {
                    values.set(id.value(), new GraphValue(id, descriptor));
                    changed = true;
                }
            }
        }
        if (!retired.isEmpty()) for (var value : values)
            for (var dimension : value.descriptor().shape().dimensions())
                if (!portableExtent(dimension, retired)) return null;
        return changed || nodes != graph.nodes() ? new Graph(values, nodes, graph.inputs(), graph.outputs()) : graph;
    }

    private static GraphRegion reinferBranch(GraphRegion region, GraphNode call, List<GraphValue> values,
                                             Set<Dimension> retired) {
        var descriptors = new TensorDescriptor[region.graph().inputs().size()];
        for (int i = 0; i < descriptors.length; i++)
            descriptors[i] = values.get(call.inputs().get(i + 1).value()).descriptor();
        var graph = reinferGraph(region.graph(), descriptors, retired);
        return graph == null ? null : graph == region.graph() ? region : new GraphRegion(graph, region.results(), region.residuals());
    }

    private static TensorDescriptor branchResult(GraphRegion region, int slot) {
        return region.graph().value(region.results().get(slot)).descriptor();
    }

    private static TensorDescriptor rejoin(TensorDescriptor before, TensorDescriptor oldYes, TensorDescriptor oldNo,
                                           TensorDescriptor yes, TensorDescriptor no) {
        if (yes.equals(oldYes) && no.equals(oldNo)) return before;
        var joined = ((ValueType.Tensor) ValueTypes.join(new ValueType.Tensor(yes), new ValueType.Tensor(no))).descriptor();
        if (!before.shape().isRanked()) return joined;
        Dimension[] result = null;
        var shape = joined.shape();
        var sameRank = shape.isRanked() && shape.rank() == before.shape().rank();
        for (int axis = 0; axis < before.shape().rank(); axis++) {
            if (oldYes.shape().dimension(axis).equals(oldNo.shape().dimension(axis))) continue;
            // An axis still joined by this call binds the same runtime extent as before.
            var prior = before.shape().dimension(axis);
            if (sameRank && !yes.shape().dimension(axis).equals(no.shape().dimension(axis))) {
                if (result == null) result = shape.dimensions().toArray(Dimension[]::new);
                result[axis] = prior;
            } else if (prior instanceof ExpressionDimension dim && dim.expression() instanceof DimensionExpression.Unknown unknown
                    && (unknown.minimum() != 0 || unknown.maximum().isPresent())) {
                throw new IllegalArgumentException("Rebinding would discard a constrained conditional extent");
            }
        }
        return result == null ? joined : joined.withShape(Shape.ofDimensions(result));
    }

    private record ReboundPrimitive(Operation operation, List<TensorDescriptor> outputs) {}

    private static ReboundPrimitive reinferPrimitive(Operation operation, Graph graph,
                                                      List<GraphValue> values, GraphNode node) {
        List<Tensor> rebound;
        if (operation instanceof IndexOperation.ShapeOf bounds) {
            var id = node.inputs().getFirst();
            var formal = graph.value(id).descriptor().shape();
            var actual = values.get(id.value()).descriptor();
            // Ranked ShapeOf stores already-normalized bounds; the original bounds
            // cannot be recovered across a rank change.
            if (formal.isRanked() && (!actual.shape().isRanked() || formal.rank() != actual.shape().rank())) return null;
            rebound = List.of(RuntimeShapeOps.shape(Tensor.input(actual), bounds.start(), bounds.end()));
        } else if (operation instanceof Operation.Reshape reshape) {
            var id = node.inputs().getFirst();
            var actual = Tensor.input(values.get(id.value()).descriptor());
            rebound = new TensorProducer(rebindReshape(reshape, graph.value(id).descriptor().shape(), actual),
                    List.of(actual)).outputs();
        } else if (operation instanceof Operation.Sum) {
            var id = node.inputs().getFirst();
            var formal = graph.value(id).descriptor().shape();
            var actual = values.get(id.value()).descriptor();
            // Sum's normalized axes are portable across extent changes, not rank changes.
            if (!formal.isRanked() || !actual.shape().isRanked() || formal.rank() != actual.shape().rank()) return null;
            return new ReboundPrimitive(operation, OperationInference.infer(operation, List.of(actual)));
        } else {
            var formals = new ArrayList<Tensor>(node.inputs().size());
            var replacements = new IdentityHashMap<Tensor, Tensor>(node.inputs().size());
            for (var id : node.inputs()) {
                var original = graph.value(id);
                var actual = values.get(id.value());
                var formal = Tensor.input(original.descriptor());
                formals.add(formal);
                if (original != actual) replacements.put(formal, Tensor.input(actual.descriptor()));
            }
            rebound = TensorExpressions.reinfer(new TensorProducer(operation, formals).outputs(), replacements);
        }
        return new ReboundPrimitive(rebound.getFirst().provenance().orElseThrow().producer().operation(),
                rebound.stream().map(Tensor::descriptor).toList());
    }

    private static boolean portableExtent(Dimension dimension, Set<Dimension> retired) {
        return ExtentEquivalence.descriptorDerivable(dimension, axis -> axis instanceof DynamicDimension
                || axis instanceof ExpressionDimension expression && expression.expression() instanceof DimensionExpression.Unknown unknown
                    && (unknown.maximum().isEmpty() || portableExtent(unknown.maximum().orElseThrow(), retired)), retired);
    }

    private static Set<Dimension> independentInputs(Graph graph, TensorDescriptor[] descriptors) {
        var retired = new HashSet<Dimension>();
        for (int i = 0; i < descriptors.length; i++) {
            var formal = graph.value(graph.inputs().get(i)).descriptor().shape();
            var actual = descriptors[i].shape();
            if (formal.equals(actual) || !formal.isRanked()) continue;
            if (!actual.isRanked() || formal.rank() != actual.rank()) return null;
            for (int axis = 0; axis < formal.rank(); axis++) {
                var previous = formal.dimension(axis);
                var replacement = actual.dimension(axis);
                if (previous.equals(replacement)) continue;
                if (!(previous instanceof ExpressionDimension expression
                        && expression.expression() instanceof DimensionExpression.Unknown unknown
                        && unknown.minimum() == 0 && unknown.maximum().isEmpty() && retired.add(previous))) {
                    // Shape constraints on changed formal axes are part of the kernel ABI.
                    return null;
                }
            }
        }
        return retired;
    }

    /** Selected publications and internal validation roots can bind runtime dimensions. */
    private record ValidationRoots(List<ValueId> sources, Pins pins) {
        static ValidationRoots plan(Graph graph, List<ValueId> selected, List<ValueId> validation, Map<Dimension, Long> fixed) {
            var sources = new ArrayList<>(graph.inputs());
            sources.addAll(selected);
            sources.addAll(validation);
            var pins = Pins.plan(graph, sources, fixed);
            return pins == null ? null : new ValidationRoots(List.copyOf(sources), pins);
        }

        Tensor prove(Tensor[] values) {
            return pins.prove(sources.stream().map(id -> values[id.value()]).toList());
        }
    }

    private record Axis(int position, Dimension extent) {}
    private record Observation(int input, int rank, List<Axis> axes) {}

    /** Validates shape requirements the original kernel imposed independently of its primitive inference. */
    private record Pins(List<Observation> observations, Dimension assertion, boolean descriptorProof) {
        static Pins plan(Graph graph, List<ValueId> sources, Map<Dimension, Long> fixed) {
            if (!fixed.isEmpty()) new ShapeBindings(fixed);
            var available = new LinkedHashSet<Dimension>();
            var shared = new HashSet<Dimension>();
            for (var input : sources) {
                var shape = graph.value(input).descriptor().shape();
                if (shape.isRanked()) for (var axis : shape.dimensions()) {
                    if (axis instanceof DynamicDimension symbol) {
                        if (!available.add(symbol)) shared.add(symbol);
                    } else if (axis instanceof ExpressionDimension expression
                            && expression.expression() instanceof DimensionExpression.Unknown) available.add(axis);
                }
            }
            boolean sharedOnly = fixed.isEmpty();
            if (sharedOnly && shared.isEmpty()) return null;
            // Do not turn a fixed extent into a source of shape information. An input
            // or an explicitly captured validation root must supply its real extent.
            var named = new HashMap<Dimension, Dimension>();
            Dimension assertion = new StaticDimension(0);
            for (var pin : fixed.entrySet()) {
                if (!ExtentEquivalence.descriptorDerivable(pin.getKey(), available::contains, Set.of())) return null;
                var actual = rebind(pin.getKey(), named);
                assertion = DimensionExpressions.add(assertion,
                        DimensionExpressions.equalityCheck(actual, new StaticDimension(pin.getValue())));
            }
            if (named.isEmpty() && shared.isEmpty()) return new Pins(List.of(), assertion, false);
            var observations = new ArrayList<Observation>();
            for (int i = 0; i < sources.size(); i++) {
                var shape = graph.value(sources.get(i)).descriptor().shape();
                if (!shape.isRanked()) continue;
                var axes = new ArrayList<Axis>();
                for (int axis = 0; axis < shape.rank(); axis++) {
                    var dimension = shape.dimension(axis);
                    if (sharedOnly && !shared.contains(dimension)) continue;
                    if (!ExtentEquivalence.descriptorDerivable(dimension, available::contains, Set.of())) return null;
                    axes.add(new Axis(axis, rebind(dimension, named)));
                }
                if (!sharedOnly || !axes.isEmpty()) observations.add(new Observation(i, shape.rank(), List.copyOf(axes)));
            }
            var zero = new StaticDimension(0);
            if (!sharedOnly) for (var axis : available) {
                if (!(axis instanceof ExpressionDimension expression
                        && expression.expression() instanceof DimensionExpression.Unknown unknown
                        && unknown.maximum().isPresent())) continue;
                var maximum = unknown.maximum().orElseThrow();
                if (!ExtentEquivalence.descriptorDerivable(maximum, available::contains, Set.of())) return null;
                // Defer this check until all observed axes have been bound.
                var excess = DimensionExpressions.rangeLength(rebind(maximum, named), 0, rebind(axis, named), 0, 1);
                assertion = DimensionExpressions.add(assertion, DimensionExpressions.equalityCheck(excess, zero));
            }
            return new Pins(List.copyOf(observations), assertion, sharedOnly);
        }

        static Pins publications(Graph graph, List<Port> outputs, List<ValueId> selected) {
            ArrayList<Observation> observations = null;
            for (int i = 0; i < outputs.size(); i++) {
                if (!(outputs.get(i).type() instanceof ValueType.Tensor tensor)) continue;
                var published = tensor.descriptor().shape();
                if (!published.isRanked()) continue;
                var inferred = graph.value(selected.get(i)).descriptor().shape();
                boolean sameRank = inferred.isRanked() && published.rank() == inferred.rank();
                ArrayList<Axis> axes = null;
                for (int axis = 0; axis < published.rank(); axis++) {
                    var extent = published.dimension(axis);
                    if (extent instanceof StaticDimension && (!sameRank || !extent.equals(inferred.dimension(axis)))) {
                        if (axes == null) axes = new ArrayList<>();
                        axes.add(new Axis(axis, extent));
                    }
                }
                if (sameRank && axes == null) continue;
                if (observations == null) observations = new ArrayList<>();
                observations.add(new Observation(i, published.rank(), axes == null ? List.of() : List.copyOf(axes)));
            }
            return observations == null ? null : new Pins(List.copyOf(observations), new StaticDimension(0), true);
        }

        boolean needsProof(List<Tensor> args) {
            if (!descriptorProof) return true;
            Map<Dimension, Dimension> actuals = null;
            for (var observation : observations) {
                var shape = args.get(observation.input()).descriptor().shape();
                if (!shape.isRanked() || shape.rank() != observation.rank()) return true;
                for (var axis : observation.axes()) {
                    var actual = shape.dimension(axis.position());
                    if (axis.extent() instanceof StaticDimension) {
                        if (!axis.extent().equals(actual)) return true;
                        continue;
                    }
                    if (actuals == null) actuals = new HashMap<>();
                    var previous = actuals.putIfAbsent(axis.extent(), actual);
                    if (previous != null && !previous.equals(actual)) return true;
                }
            }
            return false;
        }

        Tensor prove(List<Tensor> args) {
            var sizes = observations.stream().map(source -> RuntimeShapeOps.shape(args.get(source.input()))).toList();
            var formals = sizes.stream().map(value -> Tensor.input(value.descriptor())).toList();
            var unusedFormals = sizes.stream().map(value -> Tensor.input(value.descriptor())).toList();
            var zero = Tensor.scalar(ScalarValue.int64(0));
            var falseLane = ScalarValue.bool(false);
            var empty = Shape.of(0);
            var observedAxes = new ArrayList<Tensor>();
            for (int i = 0; i < observations.size(); i++) {
                var source = observations.get(i);
                var extents = formals.get(i);
                var rankShape = Shape.of(source.rank());
                if (!extents.descriptor().shape().equals(rankShape)) {
                    if (source.axes().isEmpty()) {
                        var rank = RuntimeShapeOps.extent(extents, 0);
                        observedAxes.add(RuntimeShapeOps.full(Tensor.stack(0, zero, rank),
                                falseLane, Shape.of(0, source.rank())).reshape(empty));
                        continue;
                    }
                    extents = RuntimeShapeOps.reshape(extents,
                            Tensor.full(Shape.of(1), ScalarValue.int64(source.rank())), true, rankShape);
                }
                for (var axis : source.axes()) {
                    // This scratch has no lanes. Specialization binds the fresh dimension to
                    // the observed extent and requires repeated occurrences to agree.
                    var observed = RuntimeShapeOps.full(Tensor.stack(0, zero, extents.select(0, axis.position())),
                            falseLane, Shape.ofDimensions(new StaticDimension(0), axis.extent()));
                    observedAxes.add(observed.reshape(empty));
                }
            }
            // The final empty descriptor depends on all of the observed dimensions.
            // The host-directed region keeps those bindings local and defers even a statically
            // incompatible replacement until this row is actually invoked.
            var observed = observedAxes.size() == 1 ? observedAxes.getFirst()
                    : Tensor.concat(0, observedAxes.toArray(Tensor[]::new));
            var proof = observed.reshape(Shape.ofDimensions(assertion)).any().logicalNot();
            var yes = FunctionBody.recomputing(formals, List.of(proof));
            var no = FunctionBody.recomputing(unusedFormals, List.of(Tensor.scalar(falseLane)));
            return RuntimeControlOps.conditional(Tensor.scalar(ScalarValue.bool(true)), sizes, yes, no).getFirst();
        }

        private static Dimension rebind(Dimension dimension, Map<Dimension, Dimension> named) {
            return rewriteExtent(dimension, extent -> switch (extent) {
                case DynamicDimension symbol -> named.computeIfAbsent(symbol,
                        ignored -> DimensionExpressions.unknown(0, Optional.empty()));
                case ExpressionDimension expression when expression.expression() instanceof DimensionExpression.Unknown unknown ->
                        named.computeIfAbsent(expression, ignored -> DimensionExpressions.unknown(unknown.minimum(), Optional.empty()));
                default -> null;
            });
        }
    }

    private static Dimension rewriteExtent(Dimension dimension, Function<Dimension, Dimension> replace) {
        var rebound = replace.apply(dimension);
        if (rebound != null) return rebound;
        if (!(dimension instanceof ExpressionDimension formula)) return dimension;
        return switch (formula.expression()) {
            case DimensionExpression.Unknown ignored -> dimension;
            case DimensionExpression.LinearCombination sum -> {
                Dimension total = new StaticDimension(0);
                for (var term : sum.coefficients().entrySet())
                    total = DimensionExpressions.add(total, DimensionExpressions.multiply(rewriteExtent(term.getKey(), replace), term.getValue()));
                yield DimensionExpressions.addConstant(total, sum.offset());
            }
            case DimensionExpression.Product product -> {
                Dimension total = new StaticDimension(product.coefficient());
                for (var term : product.factors().entrySet()) {
                    var base = rewriteExtent(term.getKey(), replace);
                    for (long exponent = term.getValue(); exponent != 0; exponent >>>= 1) {
                        if ((exponent & 1) != 0) total = DimensionExpressions.multiply(total, base);
                        if (exponent > 1) base = DimensionExpressions.multiply(base, base);
                    }
                }
                yield total;
            }
            case DimensionExpression.FloorDivision d -> DimensionExpressions.floorDivide(rewriteExtent(d.dividend(), replace), d.divisor());
            case DimensionExpression.CeilingDivision d -> DimensionExpressions.ceilingDivide(rewriteExtent(d.dividend(), replace), d.divisor());
            case DimensionExpression.ClampedShift d -> DimensionExpressions.clampedShift(rewriteExtent(d.input(), replace), d.offset());
            case DimensionExpression.Broadcast d -> DimensionExpressions.broadcast(rewriteExtent(d.left(), replace), rewriteExtent(d.right(), replace));
            case DimensionExpression.ExactQuotient d -> DimensionExpressions.exactDivide(rewriteExtent(d.dividend(), replace), rewriteExtent(d.divisor(), replace));
            case DimensionExpression.EqualityCheck d -> DimensionExpressions.equalityCheck(rewriteExtent(d.left(), replace), rewriteExtent(d.right(), replace));
            case DimensionExpression.RangeLength d -> DimensionExpressions.rangeLength(
                    rewriteExtent(d.start(), replace), d.startOffset(), rewriteExtent(d.limit(), replace), d.limitOffset(), d.step());
        };
    }

    private static Instruction conditional(If branch) {
        if (!branch.whenTrue().inputs().isEmpty() || !branch.whenFalse().inputs().isEmpty()) return null;
        var yes = plan(branch.whenTrue());
        var no = plan(branch.whenFalse());
        if (yes == null || no == null) return null;
        var union = new LinkedHashSet<>(yes.captures());
        union.addAll(no.captures());
        var captures = List.copyOf(union);
        var operands = new ArrayList<Operand>(captures.size() + 1);
        operands.add(new Lexical(branch.condition()));
        operands.addAll(captures);
        return new Instruction(List.copyOf(operands), branch.outputs(), args -> {
            var actuals = args.subList(1, args.size());
            var types = actuals.stream().map(Tensor::descriptor).toList();
            return RuntimeControlOps.conditional(args.getFirst(), actuals, yes.bind(captures, types), no.bind(captures, types));
        }, yes.validates() || no.validates());
    }

    private static Instruction recurrence(Loop loop) {
        var body = plan(loop.body());
        if (body == null) return null;
        var names = new ArrayList<>(names(loop.body().inputs().stream().map(Port::name).toList()));
        names.addAll(body.captures());
        var formals = loop.body().inputs().stream().map(port -> ((ValueType.Tensor) port.type()).descriptor()).toList();
        boolean hasLimit = loop.tripCount().isPresent(), conditional = loop.condition().isPresent();
        var operands = new ArrayList<Operand>();
        loop.tripCount().ifPresent(name -> operands.add(new Lexical(name)));
        loop.condition().ifPresent(name -> operands.add(new Lexical(name)));
        int firstCarry = operands.size();
        operands.addAll(names(loop.initial()));
        int firstCapture = operands.size();
        operands.addAll(body.captures());
        return new Instruction(List.copyOf(operands), loop.outputs(), args -> {
            var limit = hasLimit ? args.getFirst() : Tensor.scalar(ScalarValue.int64(0));
            var condition = conditional ? args.get(firstCarry - 1) : Tensor.scalar(ScalarValue.bool(true));
            var carries = args.subList(firstCarry, firstCapture);
            var captures = args.subList(firstCapture, args.size());
            var signature = new ArrayList<>(formals);
            for (var actual : captures) signature.add(actual.descriptor());
            return RuntimeControlOps.loop(limit, condition, carries, captures, body.bind(names, signature), hasLimit, conditional);
        }, body.validates());
    }

    private static Instruction traversal(Scan scan) {
        var body = plan(scan.body());
        if (body == null) return null;
        if (scan.batched()) return batchedTraversal(scan, body);
        if (scan.lengths().isPresent()) return null;
        var names = new ArrayList<>(names(scan.body().inputs().stream().map(Port::name).toList()));
        names.addAll(body.captures());
        var operands = new ArrayList<>(names(scan.inputs()));
        operands.addAll(body.captures());
        int carries = scan.carried(), streamEnd = scan.inputs().size();
        return new Instruction(List.copyOf(operands), scan.outputs(), args -> {
            var initial = args.subList(0, carries);
            var captures = args.subList(streamEnd, args.size());
            var streams = new ArrayList<Tensor>(streamEnd - carries);
            var signature = new ArrayList<TensorDescriptor>(args.size());
            for (var carry : initial) signature.add(carry.descriptor());
            for (int i = 0; i < streamEnd - carries; i++) {
                var stream = toTimeMajor(args.get(carries + i),
                        scan.inputAxes().get(i), scan.reverseInputs().get(i));
                streams.add(stream);
                var type = stream.descriptor();
                signature.add(type.shape().isRanked() ? type.withShape(StructuredInference.sliceShape(type.shape())) : type);
            }
            for (var capture : captures) signature.add(capture.descriptor());
            var row = body.bind(names, signature);
            var outputs = new ArrayList<>(applyRuntimeFixed(initial, streams, captures, row));
            for (int i = 0; i < scan.outputAxes().size(); i++)
                outputs.set(carries + i, fromTimeMajor(outputs.get(carries + i),
                        scan.outputAxes().get(i), scan.reverseOutputs().get(i)));
            return outputs;
        }, body.validates());
    }

    private static Instruction batchedTraversal(Scan scan, Plan body) {
        var usedOperands = new LinkedHashSet<>(names(scan.inputs()));
        scan.lengths().ifPresent(name -> usedOperands.add(new Lexical(name)));
        usedOperands.addAll(body.captures());
        var operands = List.copyOf(usedOperands);
        return new Instruction(operands, scan.outputs(), args -> {
            var inputs = new ArrayList<Port>(args.size());
            var names = new HashSet<String>();
            for (int i = 0; i < args.size(); i++) if (operands.get(i) instanceof Lexical value) {
                names.add(value.name());
                inputs.add(new Port(value.name(), new ValueType.Tensor(args.get(i).descriptor())));
            }
            scan.outputs().forEach(port -> names.add(port.name()));
            var next = new AtomicInteger();
            var lowered = StructuredOps.lowerBatchedScan(scan, inputs, () -> {
                String name;
                do name = "scan_adjoint_" + next.getAndIncrement(); while (!names.add(name));
                return name;
            });
            var recipe = plan(lowered);
            if (recipe == null) throw new IllegalArgumentException("Batched scan does not lower to pure dense steps");
            return TensorExpressions.inline(recipe.bind(operands, args.stream().map(Tensor::descriptor).toList()), args);
        }, body.validates());
    }

    private static boolean supported(Graph graph) {
        for (var node : graph.nodes()) {
            int results = node.outputs().size();
            boolean accepted = switch (node.operation()) {
                case GraphOperation.Primitive ignored -> true; // Random primitives have explicit cursor operands.
                case GraphOperation.Alias ignored -> false;
                case GraphOperation.If branch -> retainedBranch(branch.whenTrue()) && retainedBranch(branch.whenFalse());
                case GraphOperation.RuntimeIf branch -> region(branch.whenTrue()) && region(branch.whenFalse())
                        && results == branch.whenTrue().results().size();
                case GraphOperation.While loop -> region(loop.condition()) && region(loop.body());
                case GraphOperation.RuntimeLoop loop -> supported(loop.body().graph());
                case GraphOperation.Scan scan -> supported(scan.body().graph())
                        && results == scan.body().results().size() + scan.body().residuals().size();
            };
            if (!accepted) return false;
        }
        return true;
    }

    private static boolean region(GraphRegion region) {
        return region.residuals().isEmpty() && supported(region.graph());
    }

    private static boolean retainedBranch(GraphRegion region) {
        var graph = region.graph();
        if (!supported(graph)) return false;
        if (region.residuals().isEmpty()) return true;
        // A tensor branch retains outputs of every producer reachable from its
        // semantic results. A graph may also declare unrelated residual roots.
        var needed = new BitSet(graph.values().size());
        var retained = new BitSet(graph.values().size());
        for (var id : region.results()) needed.set(id.value());
        for (var node : graph.nodes().reversed()) {
            if (node.outputs().stream().noneMatch(id -> needed.get(id.value()))) continue;
            for (var id : node.outputs()) retained.set(id.value());
            for (var id : node.inputs()) needed.set(id.value());
        }
        return region.residuals().stream().allMatch(id -> retained.get(id.value()));
    }

    private static Tensor[] evaluate(Graph graph, List<Tensor> formals) {
        return evaluate(graph, formals, null);
    }

    static Tensor[] evaluate(Graph graph, List<Tensor> formals,
                             BiFunction<GraphNode, List<Tensor>, List<Tensor>> replacement) {
        var values = new Tensor[graph.values().size()];
        for (int i = 0; i < formals.size(); i++) values[graph.inputs().get(i).value()] = formals.get(i);
        for (var node : graph.nodes()) {
            var args = node.inputs().stream().map(id -> values[id.value()]).toList();
            var replaced = replacement == null ? null : replacement.apply(node, args);
            if (replaced != null) {
                for (int i = 0; i < node.outputs().size(); i++) values[node.outputs().get(i).value()] = replaced.get(i);
                continue;
            }
            if (node.operation() instanceof GraphOperation.If branch
                    && (!branch.whenTrue().residuals().isEmpty() || !branch.whenFalse().residuals().isEmpty())) {
                conditional(branch, args, node.outputs(), values);
                continue;
            }
            if (node.operation() instanceof GraphOperation.Scan scan) {
                scan(scan, args, node.outputs(), values);
                continue;
            }
            if (node.operation() instanceof GraphOperation.RuntimeLoop loop) {
                loop(loop, args, node.outputs(), values);
                continue;
            }
            var op = switch (node.operation()) {
                case GraphOperation.Primitive primitive when primitive.operation() instanceof Operation.Reshape reshape ->
                        rebindReshape(reshape, graph.value(node.inputs().getFirst()).descriptor().shape(), args.getFirst());
                case GraphOperation.Primitive primitive -> RuntimeRegionBindings.rebind(primitive.operation(), args);
                case GraphOperation.Alias ignored -> throw new IllegalStateException("Unexpected authored alias in replay");
                case GraphOperation.If branch -> new StructuredOperation.If(
                        branch(branch.whenTrue(), args), branch(branch.whenFalse(), args));
                case GraphOperation.RuntimeIf branch -> new StructuredOperation.RuntimeIf(
                        branch(branch.whenTrue(), args), branch(branch.whenFalse(), args));
                case GraphOperation.While loop -> {
                    var types = args.stream().map(Tensor::descriptor).toList();
                    yield new StructuredOperation.While(body(loop.condition(), types), body(loop.body(), types), loop.carryCount());
                }
                case GraphOperation.RuntimeLoop ignored -> throw new AssertionError(node.operation());
                case GraphOperation.Scan ignored -> throw new AssertionError(node.operation());
            };
            var producer = new TensorProducer(op, args);
            for (int i = 0; i < node.outputs().size(); i++) values[node.outputs().get(i).value()] = producer.output(i);
        }
        return values;
    }

    private static Operation.Reshape rebindReshape(Operation.Reshape reshape, Shape original, Tensor input) {
        var target = reshape.targetShape();
        var point = input.descriptor().shape();
        if (!target.isRanked() || target.isFullyStatic() || original.equals(point)
                || !original.isRanked() || !point.isRanked() || original.rank() != point.rank()) return reshape;
        var bindings = new HashMap<Dimension, Dimension>();
        for (int i = 0; i < original.rank(); i++) {
            var formal = original.dimension(i);
            if (formal instanceof StaticDimension) continue; // Equal constants do not establish shape dependencies.
            var actual = point.dimension(i);
            var previous = bindings.putIfAbsent(formal, actual);
            if (previous != null && !previous.equals(actual)) return reshape;
        }
        Dimension[] result = null;
        for (int i = 0; i < target.rank(); i++) {
            var axis = target.dimension(i);
            var rebound = rewriteExtent(axis, bindings::get);
            if (rebound.equals(axis)) continue;
            if (result == null) result = target.dimensions().toArray(Dimension[]::new);
            result[i] = rebound;
        }
        return result == null ? reshape : new Operation.Reshape(Shape.ofDimensions(result));
    }

    private record RetainedBranch(FunctionBody body, int[] slots) {}

    private static RetainedBranch retainedBranch(GraphRegion region, List<TensorDescriptor> types) {
        var formals = types.stream().map(Tensor::input).toList();
        var values = evaluate(region.graph(), formals);
        var results = region.results().stream().map(id -> values[id.value()]).toList();
        if (region.residuals().isEmpty()) return new RetainedBranch(FunctionBody.recomputing(formals, results), new int[0]);
        var body = new FunctionBody(formals, results);
        var positions = new IdentityHashMap<Tensor, Integer>();
        for (int i = 0; i < body.retainedValues().size(); i++) positions.put(body.retainedValues().get(i), i);
        var slots = region.residuals().stream().mapToInt(id -> positions.get(values[id.value()])).toArray();
        return new RetainedBranch(body, slots);
    }

    private static void conditional(GraphOperation.If branch, List<Tensor> args, List<ValueId> outputs, Tensor[] outer) {
        var types = args.subList(1, args.size()).stream().map(Tensor::descriptor).toList();
        var yes = retainedBranch(branch.whenTrue(), types);
        var no = retainedBranch(branch.whenFalse(), types);
        var replay = new TensorProducer(new StructuredOperation.If(yes.body(), no.body()), args);
        int semantic = yes.body().outputs().size();
        for (int i = 0; i < semantic; i++) outer[outputs.get(i).value()] = replay.output(i);
        int at = semantic;
        for (int slot : yes.slots()) outer[outputs.get(at++).value()] = replay.output(semantic + slot);
        int noOffset = semantic + yes.body().retainedValues().size();
        for (int slot : no.slots()) outer[outputs.get(at++).value()] = replay.output(noOffset + slot);
    }

    private static void loop(GraphOperation.RuntimeLoop loop, List<Tensor> args, List<ValueId> outputs, Tensor[] outer) {
        var region = loop.body();
        var graph = region.graph();
        var formals = new ArrayList<Tensor>(args.size());
        int captureStart = 2 + loop.carryCount();
        for (int i = 0; i < args.size(); i++)
            formals.add(Tensor.input(i < captureStart ? graph.value(graph.inputs().get(i)).descriptor() : args.get(i).descriptor()));
        var values = evaluate(graph, formals);
        // Fixed-size saved histories are explicit emissions after capture. Keep them in
        // the body results; only the separately stored packed histories need slot lookup.
        var semantic = region.results().stream().map(id -> values[id.value()]).toList();
        var operation = new StructuredOperation.RuntimeLoop(FunctionBody.recomputing(formals, semantic),
                loop.carryCount(), loop.hasLimit(), loop.usesCondition());
        var replay = new TensorProducer(operation, args);
        int count = semantic.size() - 1;
        for (int i = 0; i < count; i++) outer[outputs.get(i).value()] = replay.output(i);
        if (region.residuals().isEmpty()) return;
        var slots = new IdentityHashMap<Tensor, Integer>();
        for (var slot : RuntimeRandomResiduals.loop(operation))
            if (slot.packed()) slots.put(slot.value(), slot.firstOutput());
        int at = count;
        for (var id : region.residuals()) {
            var first = slots.get(values[id.value()]);
            if (first == null) throw new IllegalArgumentException("Runtime loop replay cannot recover a packed residual outside its body");
            for (int field = 0; field < RuntimeRandomResiduals.PACKED_WIDTH; field++)
                outer[outputs.get(at++).value()] = replay.output(first + field);
        }
    }

    static CapturedGraph stageScan(GraphOperation.Scan scan, List<TensorDescriptor> inputs, List<Integer> outputs) {
        var args = inputs.stream().map(Tensor::input).toList();
        return GraphCapture.capture(CaptureRequest.forward(scanValues(scan, args, outputs, true)).withInputs(args));
    }

    private static void scan(GraphOperation.Scan scan, List<Tensor> args, List<ValueId> outputs, Tensor[] outer) {
        var values = scanValues(scan, args, IntStream.range(0, outputs.size()).boxed().toList(), false);
        for (int i = 0; i < outputs.size(); i++) outer[outputs.get(i).value()] = values.get(i);
    }

    private static List<Tensor> scanValues(GraphOperation.Scan scan, List<Tensor> args, List<Integer> requested, boolean staged) {
        var region = scan.body();
        int carries = scan.carryCount(), stepsEnd = carries + scan.sequenceCount();
        var formals = new ArrayList<Tensor>(region.graph().inputs().size());
        for (int i = 0; i < region.graph().inputs().size(); i++) {
            var actual = args.get(i).descriptor();
            if (i >= carries && i < stepsEnd) actual = actual.withShape(StructuredInference.sliceShape(actual.shape()));
            formals.add(Tensor.input(actual));
        }
        var values = evaluate(region.graph(), formals);
        var semantic = region.results().stream().map(id -> values[id.value()]).toList();
        var next = semantic.subList(0, carries);
        var emissions = semantic.subList(carries, semantic.size());
        var carry = formals.subList(0, carries);
        var slices = formals.subList(carries, stepsEnd);
        var invariants = formals.subList(stepsEnd, formals.size());
        var control = scan.activity();
        ScanBody body;
        List<Integer> slots;
        if (!scan.lengthAware() && control.isEmpty()) {
            // Plain scan histories are ordered roles and can root producers outside the semantic results.
            var histories = region.residuals().stream().map(id -> values[id.value()]).toList();
            body = ScanBody.replay(carry, slices, invariants, next, emissions, histories);
            slots = requested;
        } else {
            body = control.isEmpty() ? new ScanBody(carry, slices, invariants, next, emissions)
                    : new ScanBody(carry, slices, invariants, next, emissions, activity(control.orElseThrow(), region.graph(), values));
            slots = remapScanSlots(region, values, body, requested);
        }
        var op = new StructuredOperation.Scan(body, scan.reverse(), scan.lengthAware(), scan.rowCarryCount(), scan.sequenceRowAxes());
        if (staged) {
            var types = OperationInference.infer(op, args.stream().map(Tensor::descriptor).toList());
            return ScanReplayVjp.staged(op, args, types, slots);
        }
        var replay = new TensorProducer(op, args);
        return slots.stream().map(replay::output).toList();
    }

    private static List<Integer> remapScanSlots(GraphRegion region, Tensor[] values, ScanBody body,
                                                List<Integer> requested) {
        int semantic = region.results().size();
        var slots = new ArrayList<Integer>(requested.size());
        var positions = new IdentityHashMap<Tensor, Integer>();
        var residuals = body.retainedValues();
        for (int i = 0; i < residuals.size(); i++) positions.put(residuals.get(i), semantic + i);
        for (int slot : requested) {
            if (slot < semantic) {
                slots.add(slot);
                continue;
            }
            var position = positions.get(values[region.residuals().get(slot - semantic).value()]);
            if (position == null) throw new IllegalArgumentException("Scan replay cannot recover a residual outside the body");
            slots.add(position);
        }
        return slots;
    }

    private static ScanActivity activity(GraphScanActivity activity, Graph graph, Tensor[] values) {
        var operations = new IdentityHashMap<TensorProducer, List<Integer>>();
        var merges = new IdentityHashMap<TensorProducer, ScanActivity.Merge>();
        var accumulators = new IdentityHashMap<TensorProducer, List<Integer>>();
        activity.operations().forEach((id, scope) -> operations.put(producer(graph, values, id), scope));
        activity.merges().forEach((id, merge) ->
                merges.put(producer(graph, values, id), new ScanActivity.Merge(merge.left(), merge.right())));
        activity.accumulators().forEach((id, scope) -> accumulators.put(producer(graph, values, id), scope));
        return new ScanActivity(activity.channelCount(), activity.initialPresence(), activity.nextCarryScopes(),
                activity.emissionSeed(), operations, merges, accumulators);
    }

    private static TensorProducer producer(Graph graph, Tensor[] values, NodeId id) {
        var first = graph.node(id).outputs().getFirst();
        return values[first.value()].provenance().orElseThrow().producer();
    }

    private static FunctionBody branch(GraphRegion region, List<Tensor> args) {
        return body(region, args.subList(1, args.size()).stream().map(Tensor::descriptor).toList());
    }

    private static FunctionBody body(GraphRegion region, List<TensorDescriptor> types) {
        var formals = types.stream().map(Tensor::input).toList();
        var values = evaluate(region.graph(), formals);
        return FunctionBody.recomputing(formals, region.results().stream().map(ValueId::value).map(id -> values[id]).toList());
    }
}
