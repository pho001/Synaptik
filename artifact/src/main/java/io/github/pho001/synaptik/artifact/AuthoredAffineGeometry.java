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
import io.github.pho001.synaptik.tensor.operation.OperationInference;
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

        var products = new HashMap<NodeId, List<ModelStructure>>();
        indexProducts(source.structure(), use, ports, products);
        var data = new IdentityHashMap<ModelStructure, ValueId>();
        data.put(use, affine.data());
        var recipes = DescriptorConstants.index(source);
        plan(source, ports, products, inputs, entries, data, recipes);
        var edited = GraphEdit.retypeInputs(graph, inputs, recipes, List.of());

        var publications = source.computation().graph().forwardOutputs();
        var outputs = descriptors(edited, publications.subList(0, source.computation().forwardOutputCount()));
        var remap = new StructureEdit(graph, edited, use, affine.result(), outFeatures, source.inputs(), outputs, data,
                recipes.getOrDefault(List.of(), Map.of()));
        var tree = remap.apply(source.structure(), new Window(publications, List.of()), true);
        var result = AuthoredHead.revised(source, edited, tree, entries, source.stateSlots());
        return recipes.isEmpty() ? result : DescriptorConstants.compact(source, result, new HashMap<>());
    }

    private static void indexProducts(ModelStructure use, ModelStructure selected, AuthoredPorts ports,
                                      Map<NodeId, List<ModelStructure>> products) {
        var anchor = use.anchor().orElse(null);
        if (use != selected && use.layer().kind().equals("Linear") && anchor != null && anchor.region().isEmpty()) {
            var product = AuthoredHead.product(ports, anchor.result());
            if (product != null) products.computeIfAbsent(product.id(), ignored -> new ArrayList<>()).add(use);
        }
        for (var child : use.children()) indexProducts(child, selected, ports, products);
    }

    private static void plan(Model.Source source, AuthoredPorts ports, Map<NodeId, List<ModelStructure>> products,
                             List<TensorDescriptor> inputs, List<StateEntry> entries, Map<ModelStructure, ValueId> data,
                             Map<List<GraphEdit.Region>, Map<NodeId, GraphEdit.DescriptorRecipe>> recipes) {
        var graph = source.graph();
        var local = recipes.getOrDefault(List.of(), Map.of());
        // Missing descriptors mean the original value geometry still applies.
        var changed = new TensorDescriptor[graph.values().size()];
        for (int i = 0; i < inputs.size(); i++) {
            var id = graph.inputs().get(i);
            if (!inputs.get(i).equals(graph.value(id).descriptor())) changed[id.value()] = inputs.get(i);
        }
        for (var node : GraphEdit.inDependencyOrder(graph, local)) {
            var recipe = local.get(node.id());
            if (recipe != null && changed[recipe.reference().value()] != null) {
                var out = node.outputs().getFirst();
                // A Like fill preserves the exact logical descriptor of its reference.
                var next = changed[recipe.reference().value()];
                if (!next.equals(graph.value(out).descriptor())) changed[out.value()] = next;
                continue;
            }
            if (node.inputs().stream().noneMatch(id -> changed[id.value()] != null)) continue;
            var operands = new ArrayList<TensorDescriptor>(node.inputs().size());
            for (var id : node.inputs()) {
                var next = changed[id.value()];
                operands.add(next == null ? graph.value(id).descriptor() : next);
            }
            var candidates = products.get(node.id());
            if (candidates != null && changed[node.inputs().getFirst().value()] != null) {
                long inFeatures = featureWidth(operands.getFirst().shape());
                var prior = graph.value(node.inputs().getFirst()).descriptor();
                if (inFeatures != featureWidth(prior.shape())) {
                    if (candidates.size() != 1)
                        throw new IllegalArgumentException("Multiple Linear uses share a changing matrix product at " + node.id());
                    var dependent = AuthoredHead.inspect(source, candidates.getFirst(), ports);
                    var weight = dependent.slots().get("weight");
                    AuthoredHead.requirePrivate(source, dependent, Set.of(weight));
                    long outFeatures = weight.entry().descriptor().shape().dimension(0).staticSize().orElseThrow();
                    change(weight, Shape.of(outFeatures, inFeatures), entries, inputs);
                    data.put(dependent.use(), dependent.data());
                    // The private weight transform may precede the data operand in graph order.
                    // Plan with the reshaped transpose here; GraphEdit retypes the real weight path.
                    var matrix = operands.get(1);
                    operands.set(1, matrix.withShape(Shape.of(inFeatures, outFeatures)));
                }
            }
            var results = infer(node, operands, recipes);
            for (int i = 0; i < results.size(); i++) {
                var id = node.outputs().get(i);
                var next = results.get(i);
                if (!next.equals(graph.value(id).descriptor())) changed[id.value()] = next;
            }
        }
    }

    private static List<TensorDescriptor> infer(GraphNode node, List<TensorDescriptor> operands,
                                                Map<List<GraphEdit.Region>, Map<NodeId, GraphEdit.DescriptorRecipe>> recipes) {
        try {
            return switch (node.operation()) {
                case GraphOperation.Primitive primitive -> OperationInference.infer(primitive.operation(), operands);
                case GraphOperation.Alias ignored -> operands;
                case GraphOperation.If branch -> {
                    // Authored If regions have no residual ports. The final retype verifies both branches.
                    var yes = branch.whenTrue();
                    yield descriptors(GraphEdit.retypeInputs(yes.graph(), operands.subList(1, operands.size()), recipes,
                            List.of(new GraphEdit.Region(node.id(), "whenTrue"))), yes.results());
                }
                default -> throw new IllegalArgumentException("Cannot infer " + node.operation());
            };
        } catch (IllegalArgumentException | IndexOutOfBoundsException | ArithmeticException error) {
            throw new IllegalArgumentException(node.id() + ": " + error.getMessage(), error);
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

    /** Bounds enclosing an unanchored use in the root region, if the authored hierarchy can locate them. */
    private record Window(List<ValueId> ends, List<ValueId> stops) {}

    /** Keeps anchored boundaries at their actual values, and updates only known enclosing boundaries. */
    private static final class StructureEdit {
        private final Graph before;
        private final Graph after;
        private final ModelStructure resized;
        private final long width;
        private final List<Model.DataInput> formals;
        private final List<TensorDescriptor> outputs;
        private final Map<ModelStructure, ValueId> data;
        private final Map<Graph, AuthoredPorts> ports = new IdentityHashMap<>();
        private final BitSet changedData = new BitSet();

        StructureEdit(Graph before, Graph after, ModelStructure resized, ValueId result, long width,
                      List<Model.DataInput> formals, List<TensorDescriptor> outputs, Map<ModelStructure, ValueId> data,
                      Map<NodeId, GraphEdit.DescriptorRecipe> recipes) {
            this.before = before;
            this.after = after;
            this.resized = resized;
            this.width = width;
            this.formals = formals;
            this.outputs = outputs;
            this.data = data;
            // Only follow changed data downstream from the resized result; private weight
            // and bias paths do not locate an unanchored frontend boundary.
            var downstream = new BitSet();
            downstream.set(result.value());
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
            if (layer.kind().equals("Wired") && (anchor == null || anchor.region().isEmpty())) {
                // A Wired result alias names a publication, not an incoming operand.
                in = root ? formals.stream().map(input -> after.value(after.inputs().get(input.graphInputIndex())).descriptor()).toList()
                        : wiredBoundary(use, window, in, true);
                if (!root) out = anchor == null ? wiredBoundary(use, window, out, false)
                        : List.of(after.value(anchor.result()).descriptor());
            } else if (anchor != null) {
                var original = before;
                var revised = after;
                if (!anchor.region().isEmpty()) {
                    var path = new ArrayList<RegionStep>(anchor.region().size());
                    for (var step : anchor.region()) {
                        var id = AuthoredModelEdit.mappedNode(original, revised, step.enclosingNode(), ports);
                        path.add(new RegionStep(id, step.regionName()));
                        original = original.node(step.enclosingNode()).operation().region(step.regionName()).graph();
                        revised = revised.node(id).operation().region(step.regionName()).graph();
                    }
                    anchor = new Anchor(path, anchor.result());
                }
                // A Java callback may bake its input shape into a constant without consuming
                // the input value. The enclosing inlet still matters when no graph port proves it.
                boolean changedOpaqueInlet = layer.kind().equals("Opaque") && window.stops().stream()
                        .anyMatch(id -> changedData.get(id.value()) && layer.inputs().contains(before.value(id).descriptor()));
                if (original != revised || changedOpaqueInlet) {
                    var ids = inputs(original, use);
                    if (DescriptorConstants.isFill(use)) {
                        in = DescriptorConstants.inputs(use, revised);
                    } else if (ids.isEmpty() && layer.kind().equals("Sequential") && !children.isEmpty()
                            && use.children().stream().noneMatch(StructureEdit::scopeInput)) {
                        in = boundary(use, window, in, use.children().getFirst().layer().inputs(),
                                children.getFirst().layer().inputs(), "inputs");
                    } else {
                        var former = descriptors(original, ids);
                        var current = descriptors(revised, ids);
                        if (!former.equals(current)) {
                            if (layer.kind().equals("Opaque") || !former.equals(in)) throw unknown(use, "inputs");
                            AuthoredModelEdit.validateChangedInputs(use, revised, ports.computeIfAbsent(revised, AuthoredPorts::new),
                                    ids, current);
                            in = current;
                        } else if (ids.isEmpty() && !in.isEmpty()
                                && (changedOpaqueInlet || changedAncestor(original, revised, anchor.result(), in))) {
                            throw unknown(use, "inputs");
                        }
                    }
                    out = List.of(revised.value(anchor.result()).descriptor());
                }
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
                        in = boundary(use, window, in, use.children().getFirst().layer().inputs(), children.getFirst().layer().inputs(), "inputs");
                        out = unanchoredOutputs(use, window, children);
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
            if (root) out = outputs;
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
                    for (int i = 0; i < children.size(); i++) {
                        var child = children.get(i);
                        revised.add(apply(child, new Window(ends.get(children.size() - i - 1), stops), false));
                        if (scopeInput(child)) continue;
                        var result = result(child);
                        if (result != null) stops = List.of(result);
                    }
                }
                case "Merging" -> {
                    var merge = children.getLast();
                    var anchor = merge.anchor().orElse(null);
                    var operands = anchor != null && anchor.region().isEmpty() ? inputs(before, merge) : List.<ValueId>of();
                    for (int i = 0; i < children.size(); i++) {
                        var branch = i < operands.size() && operands.size() == children.size() - 1
                                ? new Window(List.of(operands.get(i)), window.stops()) : window;
                        revised.add(apply(children.get(i), branch, false));
                    }
                }
                default -> {
                    for (var child : children) revised.add(apply(child, window, false));
                }
            }
            return revised;
        }

        private List<ValueId> entry(ModelStructure use) {
            if (use.layer().kind().equals("Wired")) {
                var inlets = wiredPorts(use, use.layer().inputs(), true);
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

        private static boolean scopeInput(ModelStructure use) {
            return use.layer().kind().equals("ScopeInput");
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

        private static ValueId result(ModelStructure use) {
            var anchor = use.anchor().orElse(null);
            if (anchor != null) return anchor.region().isEmpty() ? anchor.result() : null;
            return !use.children().isEmpty() && switch (use.layer().kind()) {
                case "Sequential", "Branch", "Merging" -> true;
                default -> false;
            } ? result(use.children().getLast()) : null;
        }

        private List<ValueId> inputs(Graph graph, ModelStructure use) {
            var operand = data.get(use);
            return operand == null ? ports.computeIfAbsent(graph, AuthoredPorts::new).inputs(use) : List.of(operand);
        }

        private List<TensorDescriptor> wiredBoundary(ModelStructure use, Window window,
                                                      List<TensorDescriptor> declared, boolean input) {
            var ids = wiredPorts(use, declared, input);
            if (!ids.isEmpty()) return descriptors(after, ids);
            requireUnchanged(use, window, declared, input ? "inputs" : "outputs");
            return declared;
        }

        private List<ValueId> wiredPorts(ModelStructure use, List<TensorDescriptor> declared, boolean input) {
            var markerKind = input ? "ScopeInput" : "ScopeOutput";
            var ids = new ArrayList<ValueId>(declared.size());
            for (var marker : use.children()) {
                if (!marker.layer().kind().equals(markerKind)) continue;
                var anchor = marker.anchor().orElse(null);
                if (ids.size() == declared.size() || anchor == null || !anchor.region().isEmpty()) return List.of();
                var alias = ports.computeIfAbsent(before, AuthoredPorts::new).producer(anchor.result());
                if (alias == null || !(alias.operation() instanceof GraphOperation.Alias)) return List.of();
                var id = input ? alias.inputs().getFirst() : anchor.result();
                if (!before.value(id).descriptor().equals(declared.get(ids.size()))) return List.of();
                ids.add(id);
            }
            return ids.size() == declared.size() ? ids : List.of();
        }

        private List<TensorDescriptor> unanchoredOutputs(ModelStructure use, Window window, List<ModelStructure> children) {
            var declared = use.layer().outputs();
            var value = result(use);
            if (value != null && window.ends().contains(value) && declared.equals(List.of(before.value(value).descriptor())))
                return List.of(after.value(value).descriptor());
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

        private static IllegalArgumentException unknown(ModelStructure use, String role) {
            return new IllegalArgumentException("Cannot verify the changed " + role + " of " + use.layer().name());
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
