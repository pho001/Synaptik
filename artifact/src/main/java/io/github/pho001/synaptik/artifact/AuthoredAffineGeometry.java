package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphEdit;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.nn.model.ModelStructure.RegionStep;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/** Plans input-slot changes by following the captured operations, not the inspection order. */
final class AuthoredAffineGeometry {
    private AuthoredAffineGeometry() {}

    static Model.Source resize(Model.Source source, ModelStructure use, long outFeatures) {
        if (outFeatures < 1) throw new IllegalArgumentException("outFeatures must be positive");
        var graph = source.graph();
        var ports = new AuthoredPorts(graph);
        var affine = AuthoredHead.inspect(source, use, ports);
        var weight = affine.slots().get("weight");
        var shape = weight.entry().descriptor().shape();
        if (shape.dimension(0).staticSize().orElseThrow() == outFeatures) return source;
        var inputs = new ArrayList<>(descriptors(graph, graph.inputs()));
        var entries = new ArrayList<>(source.computation().schema().entries());
        AuthoredHead.requirePrivate(source, affine, Set.copyOf(affine.slots().values()));
        change(weight, Shape.of(outFeatures, featureWidth(shape)), entries, inputs);
        var bias = affine.slots().get("bias");
        if (bias != null) change(bias, Shape.of(outFeatures), entries, inputs);
        return retype(source, ports, inputs, entries, affine, outFeatures, List.of(affine.result()));
    }

    static Model.Source retypePublicInputs(Model.Source source, List<Shape> shapes) {
        var ports = source.inputs();
        if (shapes.size() != ports.size())
            throw new IllegalArgumentException("Expected " + ports.size() + " public input shapes, got " + shapes.size());
        var graph = source.graph();
        var inputs = new ArrayList<>(descriptors(graph, graph.inputs()));
        var changed = new ArrayList<ValueId>();
        for (int i = 0; i < ports.size(); i++) {
            int port = ports.get(i).graphInputIndex();
            var prior = inputs.get(port);
            var shape = shapes.get(i);
            if (!shape.equals(prior.shape())) {
                inputs.set(port, prior.withShape(shape));
                changed.add(graph.inputs().get(port));
            }
        }
        if (changed.isEmpty()) return source;
        return retype(source, new AuthoredPorts(graph), inputs, new ArrayList<>(source.computation().schema().entries()),
                null, 0, changed);
    }

    private static Model.Source retype(Model.Source source, AuthoredPorts ports, List<TensorDescriptor> inputs,
                                       List<StateEntry> entries, AuthoredHead.Affine selected, long outFeatures,
                                       List<ValueId> changedInlets) {
        var graph = source.graph();
        var resized = selected == null ? null : selected.use();
        var scopes = new HashMap<List<GraphEdit.Region>, AffineScope>();
        scopes.put(List.of(), new AffineScope(graph, ports, null, null, null));
        var data = new IdentityHashMap<ModelStructure, ValueId>();
        if (selected != null) data.put(resized, selected.data());
        var recipes = DescriptorConstants.index(source);
        if (indexProducts(source.structure(), resized, scopes))
            GraphEdit.planInputRetype(graph, inputs, recipes, (path, node, operands) ->
                    planWeight(source, scopes.get(path), node, operands, inputs, entries, data));
        var edited = GraphEdit.retypeInputs(graph, inputs, recipes, List.of());

        var publications = source.computation().graph().forwardOutputs();
        var outputs = descriptors(edited, publications.subList(0, source.computation().forwardOutputCount()));
        var formals = source.inputs().stream().map(input -> edited.inputs().get(input.graphInputIndex())).toList();
        var remap = new StructureEdit(graph, edited, resized, changedInlets, outFeatures, descriptors(edited, formals),
                outputs, data, recipes.getOrDefault(List.of(), Map.of()));
        var primary = resized == null && source.structure().layer().kind().equals("Sequential")
                ? new Anchor(List.of(), formals.getFirst()) : null;
        var tree = remap.apply(source.structure(),
                new Window(publications, resized == null ? formals : List.of(), primary, false), true);
        var result = AuthoredHead.revised(source, edited, tree, entries, source.stateSlots());
        return recipes.isEmpty() ? result : DescriptorConstants.compact(source, result, new HashMap<>());
    }

    private static boolean indexProducts(ModelStructure use, ModelStructure selected, Map<List<GraphEdit.Region>, AffineScope> scopes) {
        var anchor = use.anchor().orElse(null);
        boolean indexed = false;
        if (use != selected && use.layer().kind().equals("Linear") && anchor != null) {
            var scope = scope(scopes, DescriptorConstants.scope(anchor.region()));
            var product = AuthoredHead.product(scope.ports, anchor.result());
            if (product != null) {
                scope.products.computeIfAbsent(product.id(), ignored -> new ArrayList<>()).add(use);
                indexed = true;
            }
        }
        for (var child : use.children()) indexed |= indexProducts(child, selected, scopes);
        return indexed;
    }

    private static AffineScope scope(Map<List<GraphEdit.Region>, AffineScope> scopes, List<GraphEdit.Region> path) {
        var scope = scopes.get(path);
        if (scope != null) return scope;
        var parent = scope(scopes, path.subList(0, path.size() - 1));
        var step = path.getLast();
        var call = parent.graph.node(step.node());
        var graph = call.operation().region(step.name()).graph();
        scope = new AffineScope(graph, new AuthoredPorts(graph), parent, call, step.name());
        scopes.put(path, scope);
        return scope;
    }

    private static List<TensorDescriptor> planWeight(Model.Source source, AffineScope scope, NodeId node,
                                                      List<TensorDescriptor> operands, List<TensorDescriptor> inputs,
                                                      List<StateEntry> entries, Map<ModelStructure, ValueId> data) {
        if (scope == null) return operands;
        var candidates = scope.products.get(node);
        if (candidates == null) return operands;
        var prior = scope.graph.value(scope.graph.node(node).inputs().getFirst()).descriptor().shape();
        var revised = operands.getFirst().shape();
        if (prior.equals(revised)) return operands;
        long inFeatures = featureWidth(revised);
        if (inFeatures == featureWidth(prior)) return operands;
        if (inFeatures < 1) throw new IllegalArgumentException("Linear requires a positive feature width");
        if (candidates.size() != 1)
            throw new IllegalArgumentException("Multiple Linear uses share a changing matrix product at " + node);
        var dependent = AuthoredHead.inspect(source, candidates.getFirst(), scope.graph, scope.ports, scope::localBinding);
        var weight = dependent.slots().get("weight");
        scope.requirePrivateBinding(weight.value(), dependent.use().layer().name());
        AuthoredHead.requirePrivate(source.structure(), scope.graph, dependent, Set.of(weight), scope::isPublished);
        long outFeatures = weight.entry().descriptor().shape().dimension(0).staticSize().orElseThrow();
        change(weight, Shape.of(outFeatures, inFeatures), entries, inputs);
        data.put(dependent.use(), dependent.data());
        // The real weight path is retyped from the schema port after this preview.
        var matrix = operands.get(1);
        return List.of(operands.getFirst(), matrix.withShape(Shape.of(inFeatures, outFeatures)));
    }

    private static final class AffineScope {
        private final Graph graph;
        private final AuthoredPorts ports;
        private final AffineScope parent;
        private final GraphNode call;
        private final String region;
        private final Map<NodeId, List<ModelStructure>> products = new HashMap<>();

        AffineScope(Graph graph, AuthoredPorts ports, AffineScope parent, GraphNode call, String region) {
            this.graph = graph;
            this.ports = ports;
            this.parent = parent;
            this.call = call;
            this.region = region;
        }

        ValueId localBinding(ValueId rootValue) {
            if (parent == null) return rootValue;
            var outer = parent.localBinding(rootValue);
            if (outer == null) return null;
            int index = call.inputs().indexOf(outer);
            if (index < 0 || index != call.inputs().lastIndexOf(outer)) return null;
            int formal = switch (call.operation()) {
                case GraphOperation.Scan scan when index >= scan.carryCount() + scan.sequenceCount() -> index;
                case GraphOperation.While loop when index >= loop.carryCount() -> index;
                case GraphOperation.If ignored when index > 0 -> index - 1;
                default -> -1;
            };
            return formal < 0 ? null : graph.inputs().get(formal);
        }

        void requirePrivateBinding(ValueId local, String use) {
            if (parent == null) return;
            int formal = graph.inputs().indexOf(local);
            var outer = call.inputs().get(formal + (call.operation() instanceof GraphOperation.If ? 1 : 0));
            if (parent.graph.outputs().contains(outer) || parent.graph.nodes().stream()
                    .anyMatch(node -> node != call && node.inputs().contains(outer)))
                throw shared(use);
            var sibling = switch (call.operation()) {
                case GraphOperation.If branch -> region.equals("whenTrue") ? branch.whenFalse() : branch.whenTrue();
                case GraphOperation.While loop -> region.equals("body") ? loop.condition() : loop.body();
                default -> null;
            };
            if (sibling != null) {
                var other = sibling.graph();
                var input = other.inputs().get(formal);
                if (other.outputs().contains(input) || other.nodes().stream().anyMatch(node -> node.inputs().contains(input)))
                    throw shared(use);
            }
            parent.requirePrivateBinding(outer, use);
        }

        boolean isPublished(ValueId value) {
            if (parent == null) return graph.outputs().contains(value);
            var boundary = call.operation().region(region);
            if (boundary.results().contains(value)) return true;
            if (!boundary.residuals().contains(value)) return false;
            // A plain Scan retains private intermediates for differentiation. A history is
            // not a user result unless its enclosing value is consumed or published.
            int offset = switch (call.operation()) {
                case GraphOperation.Scan scan -> scan.carryCount() + scan.emissionCount();
                case GraphOperation.If branch -> branch.whenTrue().results().size()
                        + (region.equals("whenTrue") ? 0 : branch.whenTrue().residuals().size());
                default -> -1;
            };
            if (offset < 0) return true;
            for (int i = 0; i < boundary.residuals().size(); i++) {
                if (!boundary.residuals().get(i).equals(value)) continue;
                var history = call.outputs().get(offset + i);
                if (parent.isPublished(history) || parent.graph.nodes().stream().anyMatch(node -> node.inputs().contains(history)))
                    return true;
            }
            return false;
        }

        private static IllegalArgumentException shared(String use) {
            return new IllegalArgumentException("Shared Linear state binding at " + use);
        }
    }

    private static long featureWidth(Shape shape) {
        if (!shape.isRanked() || shape.rank() == 0)
            throw new IllegalArgumentException("Linear requires a ranked feature operand");
        return shape.dimension(shape.rank() - 1).staticSize()
                .orElseThrow(() -> new IllegalArgumentException("Linear requires a static feature width"));
    }

    private static void change(AuthoredHead.Slot slot, Shape shape, List<StateEntry> entries, List<TensorDescriptor> inputs) {
        var descriptor = slot.entry().descriptor().withShape(shape);
        entries.set(slot.index(), slot.withDescriptor(descriptor));
        inputs.set(slot.port(), descriptor);
    }

    private static List<TensorDescriptor> descriptors(Graph graph, List<ValueId> ids) {
        return ids.stream().map(id -> graph.value(id).descriptor()).toList();
    }

    /** Root-region bounds, plus the actual preceding declaration's result in its own lexical region. */
    private record Window(List<ValueId> ends, List<ValueId> stops, Anchor predecessor, boolean unorderedWiring) {}

    /** Keeps anchored boundaries at their actual values, and updates only known enclosing boundaries. */
    private static final class StructureEdit {
        private final Graph before;
        private final Graph after;
        private final RegionGraphs rootGraphs;
        private final ModelStructure resized;
        private final long width;
        private final List<TensorDescriptor> formals;
        private final List<TensorDescriptor> outputs;
        private final Map<ModelStructure, ValueId> data;
        private final Map<Graph, AuthoredPorts> ports = new IdentityHashMap<>();
        private final BitSet changedData = new BitSet();

        StructureEdit(Graph before, Graph after, ModelStructure resized, List<ValueId> changedInlets, long width,
                      List<TensorDescriptor> formals, List<TensorDescriptor> outputs, Map<ModelStructure, ValueId> data,
                      Map<NodeId, GraphEdit.DescriptorRecipe> recipes) {
            this.before = before;
            this.after = after;
            this.rootGraphs = new RegionGraphs(before, after, List.of());
            this.resized = resized;
            this.width = width;
            this.formals = formals;
            this.outputs = outputs;
            this.data = data;
            // Private weight and bias paths do not locate an unanchored frontend boundary.
            var downstream = new BitSet();
            for (var inlet : changedInlets) downstream.set(inlet.value());
            for (var node : GraphEdit.inDependencyOrder(before, recipes)) {
                var recipe = recipes.get(node.id());
                if (recipe != null && downstream.get(recipe.reference().value())
                        || node.inputs().stream().anyMatch(id -> downstream.get(id.value())))
                    for (var id : node.outputs()) downstream.set(id.value());
            }
            for (int id = downstream.nextSetBit(0); id >= 0; id = downstream.nextSetBit(id + 1)) {
                if (!before.values().get(id).descriptor().equals(after.values().get(id).descriptor())) changedData.set(id);
            }
        }

        ModelStructure apply(ModelStructure use, Window window, boolean root) {
            var layer = use.layer();
            var children = children(use, window);
            var in = layer.inputs();
            var out = layer.outputs();
            var anchor = use.anchor().orElse(null);
            boolean repeating = layer.kind().equals("Repeat") && !"0".equals(use.attributes().get("count")) && !children.isEmpty();
            boolean carryBoundary = AuthoredRepeat.carryBoundary(use);
            if (anchor == null && loopTuple(layer.kind())) {
                var scope = boundaryScope(use);
                var graphs = regionGraphs(scope);
                var inlets = scopePorts(use, in, true, scope, graphs.before());
                if (root) in = formals;
                else if (!inlets.isEmpty()) in = descriptors(graphs.after(), inlets);
                else requireUnchanged(use, window, in, "inputs");
                if (!in.equals(layer.inputs()))
                    AuthoredModelEdit.validateChangedInputs(use, graphs.after(), ports.computeIfAbsent(graphs.after(), AuthoredPorts::new),
                            inlets, in);
                if (!root) out = scopedBoundary(use, window, out, false, scope, graphs);
            } else if (layer.kind().equals("Wired")) {
                // A Wired result alias names a publication, not an incoming operand.
                var scope = anchor == null ? boundaryScope(use) : anchor.region();
                var graphs = regionGraphs(scope);
                if (!root) {
                    in = scopedBoundary(use, window, in, true, scope, graphs);
                    out = anchor == null ? scopedBoundary(use, window, out, false, scope, graphs)
                            : List.of(graphs.after().value(anchor.result()).descriptor());
                }
                if (anchor != null && !scope.isEmpty()) anchor = new Anchor(graphs.path(), anchor.result());
            } else if (anchor != null) {
                var scope = anchor.region();
                var graphs = regionGraphs(scope);
                var original = graphs.before();
                var revised = graphs.after();
                if (!scope.isEmpty()) anchor = new Anchor(graphs.path(), anchor.result());
                // A Java callback may bake its input shape into a constant without consuming the input value.
                boolean opaque = layer.kind().equals("Opaque") || resized == null && layer.kind().equals("OpaqueOutput");
                if (original != revised) {
                    var ids = inputs(original, use);
                    if (DescriptorConstants.isFill(use)) {
                        in = DescriptorConstants.inputs(use, revised);
                    } else if (ids.isEmpty() && layer.kind().equals("Sequential") && !children.isEmpty()
                            && use.children().stream().noneMatch(StructureEdit::scopeInput)) {
                        if (!root || resized != null)
                            in = boundary(use, window, in, use.children().getFirst().layer().inputs(),
                                    children.getFirst().layer().inputs(), "inputs");
                    } else {
                        var former = descriptors(original, ids);
                        var current = descriptors(revised, ids);
                        if (!former.equals(current)) {
                            if (opaque || !former.equals(in)) throw unknown(use, "inputs");
                            if (!carryBoundary)
                                AuthoredModelEdit.validateChangedInputs(use, revised, ports.computeIfAbsent(revised, AuthoredPorts::new),
                                        ids, current);
                            in = current;
                        } else if (ids.isEmpty() && !in.isEmpty()
                                && ((opaque && changedInlet(window, scope, graphs, layer))
                                    || changedAncestor(original, revised, anchor.result(), in))) {
                            throw unknown(use, "inputs");
                        }
                    }
                    out = List.of(revised.value(anchor.result()).descriptor());
                }
            } else if (!root && repeating) {
                var scope = boundaryScope(use);
                var graphs = regionGraphs(scope);
                in = repeatBoundaryPorts(use, window, children, true, scope, graphs);
                out = repeatBoundaryPorts(use, window, children, false, scope, graphs);
            } else if (!root && AuthoredModelEdit.zeroSharedRepeat(use) && hasRepeatPorts(use)) {
                var tuple = AuthoredModelEdit.repeatTuple(layer, children);
                in = tuple.inputs();
                out = tuple.outputs();
            } else if (!root && AuthoredTopK.isTuple(use)) {
                var tuple = AuthoredTopK.tupleLayer(layer, children);
                in = tuple.inputs();
                out = tuple.outputs();
            } else if (!root && AuthoredModelEdit.blockTuple(use)) {
                var tuple = AuthoredModelEdit.blockTupleLayer(use, children);
                in = tuple.inputs();
                out = tuple.outputs();
            } else if (!root && !children.isEmpty()) {
                switch (layer.kind()) {
                    case "Sequential", "Branch" -> {
                        var scope = boundaryScope(use);
                        var graphs = regionGraphs(scope);
                        var inlets = scopePorts(use, in, true, scope, graphs.before());
                        var publications = scopePorts(use, out, false, scope, graphs.before());
                        in = !inlets.isEmpty() ? descriptors(graphs.after(), inlets) : boundary(use, window, in,
                                use.children().getFirst().layer().inputs(), children.getFirst().layer().inputs(), "inputs");
                        out = !publications.isEmpty() ? descriptors(graphs.after(), publications) : unanchoredOutputs(use, window, children);
                    }
                    case "Merging" -> {
                        var merge = use.children().getLast();
                        if (merge.anchor().isPresent() && (!AuthoredModelEdit.mergeOperation(merge).isEmpty()
                                || merge.layer().kind().equalsIgnoreCase("concat"))) {
                            var proposed = children.getFirst().layer().inputs();
                            if (use.children().size() > 1 && use.children().subList(0, use.children().size() - 1).stream()
                                    .allMatch(branch -> branch.layer().inputs().equals(layer.inputs()))
                                    && children.subList(0, children.size() - 1).stream()
                                    .allMatch(branch -> branch.layer().inputs().equals(proposed))) in = proposed;
                            else requireUnchanged(use, window, in, "inputs");
                            out = boundary(use, window, out, merge.layer().outputs(), children.getLast().layer().outputs(), "outputs");
                        } else {
                            requireUnchanged(use, window, in, "inputs");
                            requireUnchanged(use, window, out, "outputs");
                        }
                    }
                    default -> {
                        requireUnchanged(use, window, in, "inputs");
                        requireUnchanged(use, window, out, "outputs");
                    }
                }
            } else if (!root) {
                requireUnchanged(use, window, in, "inputs");
                requireUnchanged(use, window, out, "outputs");
            }
            if (root) {
                in = formals;
                out = outputs;
            }
            if ((repeating || carryBoundary) && !in.equals(out)) throw repeatBoundary(use, null);
            if (repeating) {
                for (var child : children)
                    if (!scopeMarker(child) && (!in.equals(child.layer().inputs()) || !in.equals(child.layer().outputs())))
                        throw repeatBoundary(use, child);
            }
            var attributes = use.attributes();
            if (use == resized && attributes.containsKey("outFeatures")) {
                attributes = new HashMap<>(attributes);
                attributes.put("outFeatures", Long.toString(width));
            }
            var mapped = Optional.ofNullable(anchor);
            if (in.equals(layer.inputs()) && out.equals(layer.outputs()) && attributes == use.attributes()
                    && children.equals(use.children()) && mapped.equals(use.anchor())) return use;
            return new ModelStructure(new LayerInfo(layer.name(), layer.kind(), in, out, layer.stateNames()),
                    children, attributes, use.useId(), use.stateUses(), mapped);
        }

        private List<ModelStructure> children(ModelStructure use, Window window) {
            var children = use.children();
            if (children.isEmpty()) return children;
            var revised = new ArrayList<ModelStructure>(children.size());
            switch (use.layer().kind()) {
                case "Sequential", "Branch" -> {
                    var ends = new ArrayList<List<ValueId>>(children.size());
                    var end = window.ends();
                    for (var child : children.reversed()) {
                        ends.add(end);
                        if (scopeInput(child)) continue;
                        var next = entry(child);
                        if (!next.isEmpty()) end = next;
                    }
                    var stops = window.stops();
                    var predecessor = window.predecessor();
                    if (window.unorderedWiring() && use.layer().inputs().size() == 1) {
                        var scope = boundaryScope(use);
                        var inlets = scopePorts(use, use.layer().inputs(), true, scope, regionGraphs(scope).before());
                        if (!inlets.isEmpty()) predecessor = new Anchor(scope, inlets.getFirst());
                    }
                    for (int i = 0; i < children.size(); i++) {
                        var child = children.get(i);
                        revised.add(apply(child, new Window(ends.get(children.size() - i - 1), stops, predecessor,
                                window.unorderedWiring()), false));
                        if (scopeInput(child)) continue;
                        var result = resultAnchor(child);
                        if (result != null && result.region().isEmpty()) stops = List.of(result.result());
                        predecessor = child.layer().outputs().size() == 1 ? result : null;
                    }
                }
                case "Merging" -> {
                    var merge = children.getLast();
                    var anchor = merge.anchor().orElse(null);
                    var operands = anchor != null && anchor.region().isEmpty() ? inputs(before, merge) : List.<ValueId>of();
                    for (int i = 0; i < children.size(); i++) {
                        var branch = i < operands.size() && operands.size() == children.size() - 1
                                ? new Window(List.of(operands.get(i)), window.stops(), window.predecessor(), window.unorderedWiring()) : window;
                        revised.add(apply(children.get(i), branch, false));
                    }
                }
                case "Wired" -> {
                    var branch = new Window(window.ends(), window.stops(), null, true);
                    for (var child : children) revised.add(apply(child, branch, false));
                }
                default -> {
                    for (var child : children) revised.add(apply(child, window, false));
                }
            }
            return revised;
        }

        private List<ValueId> entry(ModelStructure use) {
            if (use.layer().kind().equals("Wired") || loopTuple(use.layer().kind())) {
                var inlets = scopePorts(use, use.layer().inputs(), true, List.of(), before);
                if (!inlets.isEmpty()) return inlets;
            }
            var anchor = use.anchor().orElse(null);
            if (anchor != null && anchor.region().isEmpty()) {
                var in = inputs(before, use);
                if (!in.isEmpty()) return in;
                if (!use.layer().kind().equals("Sequential")) return List.of(anchor.result());
            }
            if (use.layer().kind().equals("Sequential") || use.layer().kind().equals("Branch")) {
                for (var child : use.children()) {
                    if (scopeInput(child)) continue;
                    var in = entry(child);
                    if (!in.isEmpty()) return in;
                }
            }
            return List.of();
        }

        private static boolean loopTuple(String kind) {
            return kind.equals("Scan") || kind.equals("While");
        }

        private static boolean scopeInput(ModelStructure use) {
            return use.layer().kind().equals("ScopeInput");
        }

        private static boolean scopeMarker(ModelStructure use) {
            return scopeInput(use) || use.layer().kind().equals("ScopeOutput");
        }

        private boolean hasRepeatPorts(ModelStructure use) {
            int index = 0;
            for (var port : use.children()) {
                if (!AuthoredModelEdit.repeatPort(port)) continue;
                var anchor = port.anchor().orElse(null);
                if (port.layer().inputs().size() != 1
                        || !Integer.toString(index).equals(port.attributes().get("outputIndex")) || anchor == null) return false;
                var region = AuthoredModelEdit.region(before, anchor.region());
                var producer = ports.computeIfAbsent(region, AuthoredPorts::new).producer(anchor.result());
                if (producer == null || !(producer.operation() instanceof GraphOperation.Alias)) return false;
                index++;
            }
            return index > 0 && index == use.layer().inputs().size() && index == use.layer().outputs().size();
        }

        private static Anchor resultAnchor(ModelStructure use) {
            var anchor = use.anchor().orElse(null);
            if (anchor != null) return anchor;
            return !use.children().isEmpty() && switch (use.layer().kind()) {
                case "Sequential", "Branch", "Merging" -> true;
                default -> false;
            } ? resultAnchor(use.children().getLast()) : null;
        }

        private List<ValueId> inputs(Graph graph, ModelStructure use) {
            var operand = data.get(use);
            return operand == null ? ports.computeIfAbsent(graph, AuthoredPorts::new).inputs(use) : List.of(operand);
        }

        private record RegionGraphs(Graph before, Graph after, List<RegionStep> path) {}

        private RegionGraphs regionGraphs(List<RegionStep> scope) {
            if (scope.isEmpty()) return rootGraphs;
            var original = before;
            var revised = after;
            var path = new ArrayList<RegionStep>(scope.size());
            for (var step : scope) {
                var id = AuthoredModelEdit.mappedNode(original, revised, step.enclosingNode(), ports);
                path.add(new RegionStep(id, step.regionName()));
                original = original.node(step.enclosingNode()).operation().region(step.regionName()).graph();
                revised = revised.node(id).operation().region(step.regionName()).graph();
            }
            return new RegionGraphs(original, revised, path);
        }

        private static List<RegionStep> boundaryScope(ModelStructure use) {
            for (var child : use.children()) {
                var anchor = child.anchor().orElse(null);
                if (anchor != null && scopeMarker(child)) return anchor.region();
            }
            return List.of();
        }

        private List<TensorDescriptor> repeatBoundaryPorts(ModelStructure use, Window window, List<ModelStructure> children,
                                                            boolean input, List<RegionStep> scope, RegionGraphs graphs) {
            var declared = input ? use.layer().inputs() : use.layer().outputs();
            var ids = scopePorts(use, declared, input, scope, graphs.before());
            if (!ids.isEmpty()) return descriptors(graphs.after(), ids);
            // Without markers, the first block's inlet and the last block's publication
            // are the Repeat boundary. Scope markers aren't blocks of their own.
            for (int i = 0; i < children.size(); i++) {
                int index = input ? i : children.size() - i - 1;
                var child = children.get(index);
                if (scopeMarker(child)) continue;
                var former = use.children().get(index).layer();
                var current = child.layer();
                return input ? boundary(use, window, declared, former.inputs(), current.inputs(), "inputs")
                        : boundary(use, window, declared, former.outputs(), current.outputs(), "outputs");
            }
            throw repeatBoundary(use, null);
        }

        private List<TensorDescriptor> scopedBoundary(ModelStructure use, Window window, List<TensorDescriptor> declared,
                                                       boolean input, List<RegionStep> scope, RegionGraphs graphs) {
            var ids = scopePorts(use, declared, input, scope, graphs.before());
            if (!ids.isEmpty()) return descriptors(graphs.after(), ids);
            requireUnchanged(use, window, declared, input ? "inputs" : "outputs");
            return declared;
        }

        private List<ValueId> scopePorts(ModelStructure use, List<TensorDescriptor> declared, boolean input,
                                         List<RegionStep> scope, Graph original) {
            var markerKind = input ? "ScopeInput" : "ScopeOutput";
            var ids = new ArrayList<ValueId>(declared.size());
            for (var marker : use.children()) {
                if (!marker.layer().kind().equals(markerKind)) continue;
                var anchor = marker.anchor().orElse(null);
                if (ids.size() == declared.size() || anchor == null || !anchor.region().equals(scope)) return List.of();
                var alias = ports.computeIfAbsent(original, AuthoredPorts::new).producer(anchor.result());
                if (alias == null || !(alias.operation() instanceof GraphOperation.Alias)) return List.of();
                var id = input ? alias.inputs().getFirst() : anchor.result();
                if (!original.value(id).descriptor().equals(declared.get(ids.size()))) return List.of();
                ids.add(id);
            }
            return ids.size() == declared.size() ? ids : List.of();
        }

        private List<TensorDescriptor> unanchoredOutputs(ModelStructure use, Window window, List<ModelStructure> children) {
            var declared = use.layer().outputs();
            var anchor = resultAnchor(use);
            if (anchor != null && anchor.region().isEmpty() && window.ends().contains(anchor.result())
                    && declared.equals(List.of(before.value(anchor.result()).descriptor())))
                return List.of(after.value(anchor.result()).descriptor());
            if (!use.children().getLast().layer().outputs().equals(children.getLast().layer().outputs()))
                throw unknown(use, "outputs");
            requireUnchanged(use, window, declared, "outputs");
            return declared;
        }

        private List<TensorDescriptor> boundary(ModelStructure use, Window window, List<TensorDescriptor> prior,
                                                List<TensorDescriptor> former, List<TensorDescriptor> current, String role) {
            if (prior.equals(former)) return current;
            requireUnchanged(use, window, prior, role);
            return prior;
        }

        private void requireUnchanged(ModelStructure use, Window window, List<TensorDescriptor> declared, String role) {
            if (declared.isEmpty()) return;
            var needed = new BitSet();
            for (var id : window.ends()) needed.set(id.value());
            // Rewiring a later use can hide this boundary from all known outgoing paths.
            // Its preceding authored value is still a possible inlet.
            for (var id : window.stops()) needed.set(id.value());
            for (var node : before.nodes().reversed()) {
                if (node.outputs().stream().anyMatch(id -> needed.get(id.value()) && !window.stops().contains(id)))
                    for (var id : node.inputs()) needed.set(id.value());
            }
            needed.and(changedData);
            for (int id = needed.nextSetBit(0); id >= 0; id = needed.nextSetBit(id + 1)) {
                if (declared.contains(before.values().get(id).descriptor())) throw unknown(use, role);
            }
        }

        private static IllegalArgumentException repeatBoundary(ModelStructure repeat, ModelStructure child) {
            var scope = "Repeat " + repeat.layer().name();
            if (child != null) scope += " block " + child.layer().name();
            return new IllegalArgumentException(scope + ": input and output descriptors must preserve the Repeat tuple");
        }

        private static IllegalArgumentException unknown(ModelStructure use, String role) {
            return new IllegalArgumentException("Cannot verify the changed " + role + " of " + use.layer().name());
        }

        private boolean changedInlet(Window window, List<RegionStep> scope, RegionGraphs graphs, LayerInfo layer) {
            var predecessor = window.predecessor();
            if (predecessor != null && layer.inputs().size() == 1 && predecessor.region().equals(scope)) {
                var id = predecessor.result();
                var prior = graphs.before().value(id).descriptor();
                if (inletMatches(layer, prior))
                    return !prior.equals(graphs.after().value(id).descriptor());
            }
            if (window.unorderedWiring()) {
                // In a Wired scope declaration order says nothing about the inlet. If the callback
                // has no graph edge and no proven predecessor, rule out changed matching values
                // in its lexical graph rather than guessing which block fed it.
                for (var value : graphs.before().values())
                    if (!value.descriptor().equals(graphs.after().value(value.id()).descriptor())
                            && inletMatches(layer, value.descriptor())) return true;
                return false;
            }
            if (scope.isEmpty()) return window.stops().stream()
                    .anyMatch(id -> changedData.get(id.value()) && inletMatches(layer, before.value(id).descriptor()));
            for (var id : graphs.before().inputs()) {
                var prior = graphs.before().value(id).descriptor();
                if (!prior.equals(graphs.after().value(id).descriptor()) && inletMatches(layer, prior)) return true;
            }
            return false;
        }

        private boolean inletMatches(LayerInfo layer, TensorDescriptor prior) {
            // A public input policy may cast before an inline callback with no graph inlet.
            return resized == null ? layer.inputs().stream().anyMatch(input -> input.shape().equals(prior.shape()))
                    : layer.inputs().contains(prior);
        }

        private static boolean changedAncestor(Graph before, Graph after, ValueId boundary, List<TensorDescriptor> declared) {
            var needed = new BitSet();
            for (var node : before.nodes().reversed()) {
                if (!node.outputs().contains(boundary) && node.outputs().stream().noneMatch(id -> needed.get(id.value()))) continue;
                for (var id : node.inputs()) {
                    var prior = before.value(id).descriptor();
                    if (!prior.equals(after.value(id).descriptor()) && declared.contains(prior)) return true;
                    needed.set(id.value());
                }
            }
            return false;
        }
    }
}
