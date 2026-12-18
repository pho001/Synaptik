package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphEdit;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.nn.model.ModelStructure.RegionStep;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.function.UnaryOperator;

/** Keeps NN metadata aligned with the actual graph on either side of an edit. */
final class AuthoredModelEdit {
    private AuthoredModelEdit() {}

    record Use(ModelStructure declaration, GraphNode node) {
        List<RegionStep> region() { return declaration.anchor().orElseThrow().region(); }
    }

    static Use find(Model.Source source, UUID id) {
        return find(source, declaration(source, id));
    }

    private static Use find(Model.Source source, ModelStructure use) {
        var anchor = use.anchor().orElseThrow(() -> new IllegalArgumentException("Use has no graph result: " + use.layer().name()));
        var graph = region(source.graph(), anchor.region());
        for (var node : graph.nodes())
            if (node.outputs().contains(anchor.result())) return new Use(use, node);
        throw new IllegalArgumentException("Use has no editable producer: " + use.layer().name());
    }

    static ModelStructure declaration(Model.Source source, UUID id) {
        Objects.requireNonNull(id, "use ID");
        var pending = new ArrayDeque<ModelStructure>();
        pending.add(source.structure());
        while (!pending.isEmpty()) {
            var use = pending.removeFirst();
            if (use.useId().filter(id::equals).isPresent()) return use;
            pending.addAll(use.children());
        }
        throw new IllegalArgumentException("Unknown authored use: " + id);
    }

    static Model.Source reconnectMarkerPort(Model.Source source, ModelStructure use, int operand, Anchor from) {
        var port = markerInlet(source, use, operand, from);
        var node = port.node();
        return node.inputs().getFirst().equals(from.result()) ? source : replace(source, port, node.operation(), List.of(from.result()));
    }

    static Use markerInlet(Model.Source source, ModelStructure use, int operand) {
        return markerInlet(source, use, operand, null);
    }

    private static Use markerInlet(Model.Source source, ModelStructure use, int operand, Anchor from) {
        if (operand < 0 || operand >= use.layer().inputs().size()) throw new IllegalArgumentException("operand is outside the port range");
        var owner = blockGroup(source.structure(), use);
        var declaration = owner == null ? use : owner.children().getFirst();
        var inlets = declaration.children().stream().filter(child -> child.layer().kind().equals("ScopeInput")).toList();
        if (inlets.isEmpty() || inlets.size() != declaration.layer().inputs().size())
            throw new IllegalArgumentException("Missing native input aliases in the selected region");
        var marker = inlets.get(operand);
        var anchor = declaration.anchor().orElse(null);
        var path = anchor == null
                ? marker.anchor().orElseThrow(() -> new IllegalArgumentException("Missing native input alias")).region()
                : anchor.region();
        var local = region(source.graph(), path);
        var ports = new AuthoredPorts(local);
        for (var inlet : inlets) {
            var inletAnchor = inlet.anchor().orElseThrow(() -> new IllegalArgumentException("Missing native input alias"));
            var producer = inletAnchor.region().equals(path) ? ports.producer(inletAnchor.result()) : null;
            if (producer == null || !(producer.operation() instanceof GraphOperation.Alias))
                throw new IllegalArgumentException("Missing native input aliases in the selected region");
        }
        var port = find(source, marker);
        if (from != null) {
            if (!from.region().equals(path))
                throw new IllegalArgumentException("source belongs to a different region");
            if (!declaration.layer().inputs().get(operand).equals(local.value(from.result()).descriptor()))
                throw new IllegalArgumentException("port requires the same logical descriptor");
        }
        var publications = new HashSet<ValueId>();
        if (anchor != null) addBlockOutput(anchor, path, publications);
        var block = owner == null ? declaration : owner;
        for (var child : block.children()) {
            var kind = child.layer().kind();
            if (kind.equals("ScopeOutput") || kind.equals("BlockOutput")) {
                var output = child.anchor().orElseThrow(() -> new IllegalArgumentException("Missing the native block result"));
                addBlockOutput(output, path, publications);
            }
        }
        if (publications.isEmpty() || (anchor == null && publications.size() != block.layer().outputs().size()))
            throw new IllegalArgumentException("Missing native block output aliases in the selected region");
        var resultNode = anchor == null ? null : ports.producer(anchor.result());
        var privateUse = anchor == null || (resultNode != null && resultNode.operation() instanceof GraphOperation.Alias)
                ? block : marker;
        if (!UnaryFragmentPrivacy.requireConnectedBoundary(source, local, path, inlets, marker, publications, ports, privateUse))
            throw new IllegalArgumentException("The selected inlet does not feed a block result");
        return port;
    }

    private static void addBlockOutput(Anchor output, List<RegionStep> path, Set<ValueId> publications) {
        if (!output.region().equals(path)) throw new IllegalArgumentException("Invalid block output scope");
        publications.add(output.result());
    }

    private static ModelStructure blockGroup(ModelStructure current, ModelStructure use) {
        if (blockTuple(current) && !current.children().isEmpty() && (current == use || current.children().getFirst() == use))
            return current;
        for (var child : current.children()) {
            var owner = blockGroup(child, use);
            if (owner != null) return owner;
        }
        return null;
    }

    static ModelStructure editUse(ModelStructure tree, UUID id, UnaryOperator<ModelStructure> change) {
        if (tree.useId().filter(id::equals).isPresent()) return change.apply(tree);
        for (int i = 0; i < tree.children().size(); i++) {
            var child = tree.children().get(i);
            var revised = editUse(child, id, change);
            if (revised != child) {
                var children = new ArrayList<>(tree.children());
                children.set(i, revised);
                return new ModelStructure(tree.layer(), children, tree.attributes(), tree.useId(), tree.stateUses(), tree.anchor());
            }
        }
        return tree;
    }

    static String mergeOperation(ModelStructure use) {
        String operation = use.attributes().getOrDefault("operation", "");
        return operation.equals(use.layer().kind()) ? operation : "";
    }

    static void validateChangedInputs(ModelStructure use, Graph graph, AuthoredPorts ports,
                                      List<ValueId> inlets, List<TensorDescriptor> inputs) {
        validateScanSequenceAxes(use, inputs);
        AuthoredActivation.requireCompatibleRetype(use, graph, ports);
        AuthoredReduction.requireCompatibleRetype(use, graph, ports);
        AuthoredTransform.requireCompatibleRetype(use, graph, ports);
        AuthoredTopK.validateChangedInput(use, ports, inputs);
        AuthoredPooling.requireCompatibleRetype(use, graph, ports);
        AuthoredConvolution.validateChangedInput(use, inputs);
        AuthoredNormalization.validateChangedInput(use, inputs);
        if ((AuthoredPosition.supports(use) || use.attributes().containsKey("blockBoundary")) && !use.layer().inputs().equals(inputs))
            throw new IllegalArgumentException("Retyping " + use.layer().name() + " would change its declared block boundary");
        if (use.layer().kind().equals("LastTimeStep")) {
            var shape = inputs.getFirst().shape();
            if (!shape.isRanked() || shape.rank() != 3 || shape.dimension(0).staticSize().orElse(0) <= 0)
                throw new IllegalArgumentException("LastTimeStep requires a time-major input with a positive static time extent at "
                        + use.layer().name());
        }
        if (recurrentBoundary(use)) {
            var original = use.layer().inputs();
            for (int i = 0; i < original.size(); i++) {
                if (!original.get(i).hasSameElementType(inputs.get(i)))
                    throw new IllegalArgumentException("Cannot change the input dtype of recurrence " + use.layer().name());
            }
            var before = original.getFirst().shape();
            var after = inputs.getFirst().shape();
            if (!after.isRanked() || after.rank() != 3 || after.dimension(0).staticSize().orElse(0) <= 0
                    || after.dimension(1).staticSize().orElse(0) <= 0 || after.dimension(2).staticSize().orElse(0) <= 0)
                throw new IllegalArgumentException("Recurrence requires positive static time, batch and feature extents at "
                        + use.layer().name());
            boolean sameTime = before.dimension(0).equals(after.dimension(0));
            if (Boolean.parseBoolean(use.attributes().get("lengthAware"))) {
                if (!sameTime || !before.dimension(1).equals(after.dimension(1)))
                    validateSharedLengths(graph, inlets.get(1), after, use.layer().name());
            } else if (!sameTime) {
                throw new IllegalArgumentException("Cannot change the time extent of FULL recurrence " + use.layer().name());
            }
        }
        var operation = mergeOperation(use);
        if (("ADD".equals(operation) || "MULTIPLY".equals(operation) || "STACK".equals(operation))
                && inputs.stream().anyMatch(input -> !input.equals(inputs.getFirst())))
            throw new IllegalArgumentException("Merge inputs must have exactly equal descriptors at " + use.layer().name());
    }

    private static void validateScanSequenceAxes(ModelStructure use, List<TensorDescriptor> inputs) {
        var layer = use.layer();
        if (!layer.kind().equals("Scan")) return;
        var original = layer.inputs();
        var attributes = use.attributes();
        int carries, sequences, declaredAxis;
        try {
            carries = Integer.parseInt(attributes.get("carryCount"));
            sequences = Integer.parseInt(attributes.get("sequenceCount"));
            declaredAxis = Integer.parseInt(attributes.get("sequenceAxis"));
        } catch (NumberFormatException invalid) {
            throw new IllegalArgumentException("Invalid Scan sequence axis metadata at " + layer.name(), invalid);
        }
        if (inputs.size() != original.size() || carries < 0 || sequences <= 0 || carries > inputs.size() - sequences)
            throw new IllegalArgumentException("Invalid Scan operand counts at " + layer.name());
        // GraphEdit keeps the captured time-major layout, including any existing Permute.
        for (int i = carries; i < carries + sequences; i++) {
            var before = original.get(i).shape();
            var after = inputs.get(i).shape();
            if (before.equals(after)) continue;
            int oldAxis = normalizedAxis(before, declaredAxis);
            int newAxis = normalizedAxis(after, declaredAxis);
            String port = "Scan " + layer.name() + " sequence input " + i;
            if (oldAxis < 0)
                throw new IllegalArgumentException(port + ": invalid original sequenceAxis " + declaredAxis);
            if (newAxis < 0)
                throw new IllegalArgumentException(port + ": sequenceAxis " + declaredAxis + " is not valid for new shape " + after);
            if (oldAxis != newAxis)
                throw new IllegalArgumentException(port + ": sequenceAxis " + declaredAxis
                        + " would move from physical axis " + oldAxis + " to " + newAxis);
            if (!after.dimension(newAxis).isStatic())
                throw new IllegalArgumentException(port + ": scan requires a static time extent");
        }
    }

    private static int normalizedAxis(Shape shape, int axis) {
        if (!shape.isRanked() || axis < -shape.rank() || axis >= shape.rank()) return -1;
        return shape.normalizeAxis(axis);
    }

    private static void validateSharedLengths(Graph graph, ValueId lengths, Shape shape, String name) {
        for (var node : graph.nodes()) {
            if (!(node.operation() instanceof GraphOperation.Primitive primitive)
                    || !(primitive.operation() instanceof StructuredOperation.Rnn
                        || primitive.operation() instanceof StructuredOperation.Gru
                        || primitive.operation() instanceof StructuredOperation.Lstm)
                    || !node.inputs().get(1).equals(lengths)) continue;
            var sibling = graph.value(node.inputs().getFirst()).descriptor().shape();
            if (!shape.dimension(0).equals(sibling.dimension(0)) || !shape.dimension(1).equals(sibling.dimension(1)))
                throw new IllegalArgumentException("Recurrent uses that share lengths must share time and batch extents at " + name);
        }
    }

    private static boolean recurrentBoundary(ModelStructure use) {
        return "sequence".equals(use.attributes().get("outputRole"));
    }

    static Model.Source withStructure(Model.Source source, ModelStructure structure) {
        return new Model.Source(source.computation(), structure, source.precision(), source.inputs(), source.outputNames(),
                source.modeInputIndex(), source.stateSlots());
    }

    static Graph region(Graph graph, List<RegionStep> path) {
        for (var step : path) graph = scopedGraph(graph, step);
        return graph;
    }

    static Model.Source insertPublicationLayer(Model.Source source, int index, Model layer) {
        var publication = publicationUse(source, index);
        requireTerminalPublication(source, index, publication);
        var block = layer.source().orElseThrow(() -> new IllegalArgumentException("Expected a native authored layer"));
        var graph = block.graph();
        var root = block.structure();
        if (block.precision() != source.precision() || !block.stateSlots().isEmpty() || block.modeInputIndex().isPresent()
                || graph.inputs().size() != 1 || block.outputNames().size() != 1)
            throw new IllegalArgumentException("Insert one stateless authored layer with matching precision");
        var child = root;
        if (root.layer().kind().equals("Sequential")) {
            if (root.children().size() != 1)
                throw new IllegalArgumentException("Insert one authored layer, not a sequence of layers");
            child = root.children().getFirst();
        }
        if (child.layer().inputs().size() != 1 || block.inputs().getFirst().policy() != Model.InputPolicy.EXACT)
            throw new IllegalArgumentException("The inserted layer requires one exact data inlet");
        var result = child.anchor().filter(candidate -> candidate.region().isEmpty()).map(Anchor::result).orElse(null);
        var published = block.computation().graph().forwardOutputs().getFirst();
        var ports = new AuthoredPorts(graph);
        if (result == null || graph.inputs().contains(result) || !isAliasOf(ports, published, result))
            throw new IllegalArgumentException("The layer must directly publish an anchored result");
        var inputs = ports.inputs(child);
        var formal = graph.inputs().getFirst();
        var host = source.graph();
        var operand = publication.node().inputs().getFirst();
        var descriptor = host.value(operand).descriptor();
        if (inputs.size() != 1 || !isAliasOf(ports, inputs.getFirst(), formal)
                || !descriptor.equals(graph.value(formal).descriptor()) || !descriptor.equals(child.layer().inputs().getFirst()))
            throw new IllegalArgumentException("The layer inlet must directly match the current publication source descriptor");
        var inlet = child.children().stream().filter(use -> use.layer().kind().equals("ScopeInput"))
                .flatMap(use -> use.anchor().stream()).map(Anchor::result).findFirst().orElse(inputs.getFirst());
        if (!dependsOnInlet(ports, result, inlet, formal))
            throw new IllegalArgumentException("The layer result must consume its verified inlet without bypassing it");
        var name = child.layer().name();
        if (source.structure().children().stream().anyMatch(use -> use.layer().name().equals(name)))
            throw new IllegalArgumentException("There is already a root use named " + name);
        var appended = UnaryFragmentEdit.appendUse(host, operand, graph, child);
        var inserted = appended.use();
        var anchor = inserted.anchor().orElseThrow();
        var container = source.structure();
        var children = new ArrayList<>(container.children());
        // Keep the new use after its producer but before the input and publication decorations.
        int position = children.size();
        while (position > 0) {
            var kind = children.get(position - 1).layer().kind();
            if (!kind.equals("ScopeInput") && !kind.equals("ScopeOutput")) break;
            position--;
        }
        children.add(position, inserted);
        var tree = new ModelStructure(container.layer(), children, container.attributes(),
                container.useId(), container.stateUses(), container.anchor());
        var original = source.computation();
        var computation = new StatefulGraph(new CapturedGraph(appended.graph(), original.graph().forwardOutputs(), List.of()),
                original.schema(), original.bindings(), original.forwardOutputCount());
        var extended = new Model.Source(computation, tree, source.precision(), source.inputs(), source.outputNames(),
                source.modeInputIndex(), source.stateSlots());
        return replacePublication(extended, publication, anchor.result());
    }

    private static boolean dependsOnInlet(AuthoredPorts ports, ValueId result, ValueId inlet, ValueId formal) {
        var seen = new BitSet();
        var pending = new ArrayDeque<ValueId>();
        pending.push(result);
        boolean connected = false;
        while (!pending.isEmpty()) {
            var value = pending.pop();
            if (value.equals(inlet)) {
                connected = true;
                continue;
            }
            if (value.equals(formal)) return false;
            if (seen.get(value.value())) continue;
            seen.set(value.value());
            var producer = ports.producer(value);
            if (producer != null) pending.addAll(producer.inputs());
        }
        return connected;
    }

    static boolean isAliasOf(AuthoredPorts ports, ValueId value, ValueId target) {
        while (!value.equals(target)) {
            var alias = ports.producer(value);
            if (alias == null || !(alias.operation() instanceof GraphOperation.Alias)) return false;
            value = alias.inputs().getFirst();
        }
        return true;
    }

    static Use publicationInlet(Model.Source source, int index) {
        var use = publicationUse(source, index);
        requireTerminalPublication(source, index, use);
        return use;
    }

    static Model.Source reconnectPublication(Model.Source source, int index, Anchor from) {
        var use = publicationUse(source, index);
        var graph = source.graph();
        var value = from.result();
        var root = source.structure();
        var publications = source.computation().graph().forwardOutputs();
        if (!from.region().isEmpty() || publications.subList(0, source.outputNames().size()).contains(value)
                || !(source.inputs().stream().anyMatch(input -> graph.inputs().get(input.graphInputIndex()).equals(value))
                        || declaredResult(root, from)))
            throw new IllegalArgumentException("Connect a data input or named result in the root scope");
        if (use.node().inputs().getFirst().equals(value)) return source;
        requireTerminalPublication(source, index, use);
        return replacePublication(source, use, value);
    }

    static List<Integer> editablePublications(Model.Source source) {
        var root = source.structure();
        if (!root.layer().kind().equals("Wired")) return List.of();
        var boundaries = new BitSet();
        markRootBoundary(root, boundaries);
        for (var child : root.children())
            if (child.layer().kind().equals("ScopeOutput")) markRootBoundary(child, boundaries);
        if (boundaries.isEmpty()) return List.of();
        Map<NodeId, GraphEdit.DescriptorRecipe> recipes;
        try {
            recipes = publicationRecipes(source);
        } catch (IllegalArgumentException | NoSuchElementException invalidBoundary) {
            // Frozen inference may be valid even when optional source markers cannot prove an edit safe.
            return List.of();
        }
        var blocked = blockedPublications(source, recipes);
        var ports = new AuthoredPorts(source.graph());
        var publications = source.computation().graph().forwardOutputs();
        var editable = new ArrayList<Integer>();
        for (int i = 0; i < source.outputNames().size(); i++) {
            var value = publications.get(i);
            if (!boundaries.get(value.value()) || blocked.get(value.value())) continue;
            var node = ports.producer(value);
            if (node != null && node.operation() instanceof GraphOperation.Alias) editable.add(i);
        }
        return List.copyOf(editable);
    }

    private static void markRootBoundary(ModelStructure declaration, BitSet boundaries) {
        var anchor = declaration.anchor().orElse(null);
        if (anchor != null && anchor.region().isEmpty()) boundaries.set(anchor.result().value());
    }

    private static Use publicationUse(Model.Source source, int index) {
        var root = source.structure();
        if (!root.layer().kind().equals("Wired") || index < 0 || index >= source.outputNames().size())
            throw new IllegalArgumentException("Expected an editable Wired output at index " + index);
        var declaration = publicationBoundary(root, source.computation().graph().forwardOutputs().get(index));
        if (declaration == null) throw new IllegalArgumentException("Missing Wired output boundary at index " + index);
        var use = find(source, declaration);
        if (!(use.node().operation() instanceof GraphOperation.Alias))
            throw new IllegalArgumentException("Expected an alias at Wired output " + index);
        return use;
    }

    private static ModelStructure publicationBoundary(ModelStructure root, ValueId result) {
        var publication = new Anchor(List.of(), result);
        if (root.anchor().filter(publication::equals).isPresent()) return root;
        for (var child : root.children()) {
            if (child.layer().kind().equals("ScopeOutput") && child.anchor().filter(publication::equals).isPresent()) return child;
        }
        return null;
    }

    private static void requireTerminalPublication(Model.Source source, int index, Use use) {
        if (blockedPublications(source, publicationRecipes(source)).get(use.node().outputs().getFirst().value()))
            throw new IllegalArgumentException("Wired output " + index + " does not have an independent publication alias");
    }

    private static Map<NodeId, GraphEdit.DescriptorRecipe> publicationRecipes(Model.Source source) {
        return DescriptorConstants.index(source).getOrDefault(List.of(), Map.of());
    }

    private static BitSet blockedPublications(Model.Source source, Map<NodeId, GraphEdit.DescriptorRecipe> recipes) {
        var blocked = new BitSet();
        var seen = new BitSet();
        for (var value : source.computation().graph().forwardOutputs()) markShared(value, seen, blocked);
        for (var node : source.graph().nodes()) for (var operand : node.inputs()) blocked.set(operand.value());
        for (var recipe : recipes.values())
            blocked.set(recipe.reference().value());
        seen.clear();
        markSharedRootAnchors(source.structure(), seen, blocked);
        return blocked;
    }

    private static void markSharedRootAnchors(ModelStructure use, BitSet seen, BitSet blocked) {
        var anchor = use.anchor().orElse(null);
        if (anchor != null && anchor.region().isEmpty()) markShared(anchor.result(), seen, blocked);
        for (var child : use.children()) markSharedRootAnchors(child, seen, blocked);
    }

    private static void markShared(ValueId value, BitSet seen, BitSet blocked) {
        int id = value.value();
        if (seen.get(id)) blocked.set(id);
        else seen.set(id);
    }

    static Model.Source replacePublication(Model.Source source, Use use, ValueId value) {
        var edit = GraphEdit.replace(source.graph(), use.node().id(), use.node().operation(), List.of(value));
        // Only the terminal marker's descriptor changes. Unrelated groups may use that same old descriptor.
        return remapSource(source, source.structure(), new ScopeEdit(edit, null, null), false);
    }

    static boolean declaredResult(ModelStructure scope, Anchor value) {
        for (var child : scope.children()) {
            if (child.anchor().filter(value::equals).isPresent() || declaredResult(child, value)) return true;
        }
        return false;
    }

    static Model.Source selectRepeatOutput(Model.Source source, ModelStructure projection, int outputIndex) {
        if (!projection.layer().kind().equals("Projection") || projection.children().isEmpty()
                || !zeroSharedRepeat(projection.children().getFirst()))
            throw new IllegalArgumentException("Expected a Projection of an authored zero-iteration shared Repeat");
        var ports = projection.children().getFirst().children();
        if (outputIndex < 0 || outputIndex >= ports.size())
            throw new IllegalArgumentException("Repeat output index is outside the port range: " + outputIndex);

        var use = find(source, projection);
        var port = ports.get(outputIndex);
        String index = Integer.toString(outputIndex);
        if (!repeatPort(port) || !index.equals(port.attributes().get("outputIndex")))
            throw new IllegalArgumentException("Expected RepeatPort at output index " + index);
        var target = find(source, port);
        if (!target.region().equals(use.region()))
            throw new IllegalArgumentException("RepeatPort belongs to a different region");
        if (!(use.node().operation() instanceof GraphOperation.Alias) || use.node().inputs().size() != 1
                || !(target.node().operation() instanceof GraphOperation.Alias) || target.node().inputs().size() != 1)
            throw new IllegalArgumentException("Projection and RepeatPort must each have one Alias operand");
        var result = port.anchor().orElseThrow().result();
        if (use.node().inputs().getFirst().equals(result) && index.equals(projection.attributes().get("outputIndex")))
            return source;

        var attributes = new HashMap<>(projection.attributes());
        attributes.put("outputIndex", index);
        var tree = editUse(source.structure(), projection.useId().orElseThrow(),
                current -> new ModelStructure(current.layer(), current.children(), attributes,
                        current.useId(), current.stateUses(), current.anchor()));
        return replace(source, tree, use, use.node().operation(), List.of(result));
    }

    static boolean zeroSharedRepeat(ModelStructure use) {
        return use.layer().kind().equals("Repeat") && "0".equals(use.attributes().get("count"))
                && "shared".equals(use.attributes().get("sharing"));
    }

    static boolean repeatPort(ModelStructure use) {
        return use.layer().kind().equals("RepeatPort");
    }

    record RepeatTuple(List<TensorDescriptor> inputs, List<TensorDescriptor> outputs) {}

    static RepeatTuple repeatTuple(LayerInfo layer, List<ModelStructure> children) {
        var inputs = new ArrayList<TensorDescriptor>(layer.inputs().size());
        var outputs = new ArrayList<TensorDescriptor>(layer.outputs().size());
        for (var child : children) {
            if (!repeatPort(child)) continue;
            inputs.add(child.layer().inputs().getFirst());
            outputs.add(child.layer().outputs().getFirst());
        }
        return new RepeatTuple(inputs, outputs);
    }

    static Model.Source replace(Model.Source source, Use use, GraphOperation operation, List<ValueId> inputs) {
        return replace(source, source.structure(), use, operation, inputs);
    }

    static Model.Source replace(Model.Source source, ModelStructure tree, Use use,
                                GraphOperation operation, List<ValueId> inputs) {
        return replace(source, tree, use, (graph, node, rewrite) -> rewrite.replace(graph, node.id(), operation, inputs), null);
    }

    @FunctionalInterface
    interface EditAt {
        GraphEdit.Result apply(Graph graph, GraphNode node, EditGraph rewrite);
    }

    @FunctionalInterface
    interface EditGraph {
        GraphEdit.Result replace(Graph graph, NodeId node, GraphOperation operation, List<ValueId> inputs);
    }

    static Model.Source replace(Model.Source source, ModelStructure tree, Use use,
                                EditAt operation, BitSet removed) {
        requireUniqueAnchor(source.structure(), use.declaration());
        var recipes = DescriptorConstants.index(source);
        var edit = rewrite(source.graph(), use.region(), 0, use.node(), operation, recipes);
        var edited = remapSource(source, tree, edit, true);
        if (recipes.isEmpty() && (removed == null || removed.isEmpty())) return edited;
        var stale = new HashMap<List<RegionStep>, BitSet>();
        if (removed != null && !removed.isEmpty()) {
            var next = declaration(edited, use.declaration().useId().orElseThrow());
            var path = next.anchor().orElseThrow().region();
            if (recipes.isEmpty()) return UnaryFragmentEdit.prune(edited, path, removed);
            stale.put(path, removed);
        }
        return DescriptorConstants.compact(source, edited, stale);
    }

    private static Model.Source remapSource(Model.Source source, ModelStructure tree, ScopeEdit edit, boolean retypeUnanchored) {
        var graph = edit.result().graph();
        var original = source.computation();
        var publications = original.graph().forwardOutputs();
        var computation = new StatefulGraph(new CapturedGraph(graph, publications, List.of()), original.schema(),
                original.bindings(), original.forwardOutputCount());
        var retyped = new HashMap<List<RegionStep>, Set<TensorDescriptor>>();
        Map<Graph, AuthoredPorts> producerIndexes = new IdentityHashMap<>();
        if (retypeUnanchored) collectRetyped(source.graph(), graph, edit, new ArrayList<>(), retyped, producerIndexes);
        var groupScopes = new IdentityHashMap<ModelStructure, List<RegionStep>>();
        if (!retyped.isEmpty()) indexGroupScopes(tree, groupScopes);
        var structure = remap(tree, source.graph(), graph, edit, producerIndexes,
                retyped, groupScopes, List.of(), true);
        var publicResults = descriptors(graph, publications.subList(0, original.forwardOutputCount()));
        var root = structure.layer();
        var publicInputs = source.structure().layer().inputs();
        if (!root.inputs().equals(publicInputs) || !root.outputs().equals(publicResults)) {
            structure = new ModelStructure(new LayerInfo(root.name(), root.kind(), publicInputs, publicResults,
                    root.stateNames()), structure.children(), structure.attributes(), structure.useId(), structure.stateUses(), structure.anchor());
        }
        return new Model.Source(computation, structure, source.precision(), source.inputs(), source.outputNames(),
                source.modeInputIndex(), source.stateSlots());
    }

    static void requireUniqueAnchor(ModelStructure scope, ModelStructure use) {
        if (scope != use && scope.anchor().equals(use.anchor()))
            throw new IllegalArgumentException("The graph result is also anchored at " + scope.layer().name());
        for (var child : scope.children()) requireUniqueAnchor(child, use);
    }

    private record ScopeEdit(GraphEdit.Result result, RegionStep step, ScopeEdit child) {}

    private static ScopeEdit rewrite(Graph graph, List<RegionStep> path, int depth, GraphNode node,
                                     EditAt operation, Map<List<GraphEdit.Region>, Map<NodeId, GraphEdit.DescriptorRecipe>> recipes) {
        var scope = recipes.isEmpty() ? List.<GraphEdit.Region>of() : DescriptorConstants.scope(path.subList(0, depth));
        if (depth == path.size()) return new ScopeEdit(operation.apply(graph, node,
                (local, id, replacement, inputs) -> GraphEdit.replace(local, id, replacement, inputs, recipes, scope)), null, null);
        var step = path.get(depth);
        var owner = graph.node(step.enclosingNode());
        var original = owner.operation().region(step.regionName());
        var child = rewrite(original.graph(), path, depth + 1, node, operation, recipes);
        var next = new GraphRegion(child.result().graph(), original.results(), original.residuals());
        var replacement = owner.operation().withRegion(step.regionName(), next);
        return new ScopeEdit(GraphEdit.replace(graph, owner.id(), replacement, owner.inputs(), recipes, scope), step, child);
    }

    // An unanchored group belongs to the common lexical scope of its anchored descendants.
    // No evidence is distinct from an empty prefix (the graph root).
    private static List<RegionStep> indexGroupScopes(ModelStructure use, Map<ModelStructure, List<RegionStep>> groups) {
        var anchor = use.anchor();
        List<RegionStep> scope = anchor.map(Anchor::region).orElse(null);
        for (var child : use.children()) {
            var next = indexGroupScopes(child, groups);
            if (next == null) continue;
            if (scope == null) {
                scope = next;
            } else {
                int shared = 0;
                int limit = Math.min(scope.size(), next.size());
                while (shared < limit && scope.get(shared).equals(next.get(shared))) shared++;
                if (shared < scope.size()) scope = scope.subList(0, shared);
            }
        }
        if (anchor.isEmpty() && scope != null) groups.put(use, scope);
        return scope;
    }

    private static ModelStructure remap(ModelStructure use, Graph before, Graph graph, ScopeEdit edit,
                                        Map<Graph, AuthoredPorts> ports,
                                        Map<List<RegionStep>, Set<TensorDescriptor>> retyped,
                                        Map<ModelStructure, List<RegionStep>> groupScopes,
                                        List<RegionStep> inheritedScope, boolean root) {
        var anchor = use.anchor();
        var scope = anchor.isPresent() ? anchor.orElseThrow().region() : groupScopes.getOrDefault(use, inheritedScope);
        var localRetyped = retyped.getOrDefault(scope, Set.of());
        var children = new ArrayList<ModelStructure>(use.children().size());
        boolean changed = false;
        for (var child : use.children()) {
            var next = remap(child, before, graph, edit, ports, retyped, groupScopes, scope, false);
            children.add(next);
            changed |= child != next;
        }
        var layer = use.layer();
        if (anchor.isPresent()) {
            var original = anchor.orElseThrow();
            var region = graph;
            var prior = before;
            var mapping = edit;
            var path = new ArrayList<RegionStep>(original.region().size());
            for (var step : original.region()) {
                var id = mapping == null ? mappedNode(prior, region, step.enclosingNode(), ports)
                        : mapping.result().node(step.enclosingNode());
                var next = new RegionStep(id, step.regionName());
                region = scopedGraph(region, next);
                prior = scopedGraph(prior, step);
                path.add(next);
                mapping = mapping != null && step.equals(mapping.step()) ? mapping.child() : null;
            }
            var result = mapping == null ? original.result() : mapping.result().value(original.result());
            var next = new Anchor(path, result);
            // A retyped recurrent input can outgrow its original autocast chain. Its logical
            // inlets still refer to the same ValueIds, since the recurrence itself cannot be reconnected.
            var inletGraph = recurrentBoundary(use) ? prior : region;
            var operands = ports.computeIfAbsent(inletGraph, AuthoredPorts::new).inputs(use);
            List<TensorDescriptor> inputs;
            if (DescriptorConstants.isFill(use)) {
                inputs = DescriptorConstants.inputs(use, region);
            } else if (operands.isEmpty() && !layer.inputs().isEmpty()) {
                if (layer.inputs().stream().anyMatch(localRetyped::contains)
                        && couldRetypeUnknownInputs(prior, region, original.result(), layer.inputs()))
                    throw new IllegalArgumentException("Cannot verify the changed input shapes of " + layer.kind() + " use " + layer.name());
                inputs = layer.inputs();
            } else {
                inputs = descriptors(region, operands);
            }
            requireOpaqueInputShape(layer, inputs);
            if (!inputs.equals(layer.inputs()))
                validateChangedInputs(use, region, ports.computeIfAbsent(region, AuthoredPorts::new), operands, inputs);
            var outputs = List.of(region.value(result).descriptor());
            if (!inputs.equals(layer.inputs()) || !outputs.equals(layer.outputs())) {
                layer = new LayerInfo(layer.name(), layer.kind(), inputs, outputs, layer.stateNames());
                changed = true;
            }
            if (!next.equals(original)) {
                anchor = Optional.of(next);
                changed = true;
            }
        } else if (!root && zeroSharedRepeat(use)) {
            if (changed) {
                var tuple = repeatTuple(layer, children);
                if (!tuple.inputs().equals(layer.inputs()) || !tuple.outputs().equals(layer.outputs()))
                    layer = new LayerInfo(layer.name(), layer.kind(), tuple.inputs(), tuple.outputs(), layer.stateNames());
            }
        } else if (!root && AuthoredTopK.isTuple(use)) {
            if (changed) layer = AuthoredTopK.tupleLayer(layer, children);
        } else if (!root && blockTuple(use)) {
            if (changed) layer = blockTupleLayer(use, children);
        } else if (!root && !localRetyped.isEmpty()) {
            var next = unanchoredLayer(use, children, localRetyped);
            changed |= next != layer;
            layer = next;
        }
        return changed ? new ModelStructure(layer, children, use.attributes(), use.useId(), use.stateUses(), anchor) : use;
    }

    static boolean blockTuple(ModelStructure use) {
        return use.anchor().isEmpty() && use.layer().outputs().size() > 1 && use.attributes().containsKey("blockBoundary");
    }

    static LayerInfo blockTupleLayer(ModelStructure use, List<ModelStructure> children) {
        var layer = use.layer();
        int count = layer.outputs().size();
        if (count < 2 || children.size() < count)
            throw new IllegalArgumentException("Missing named result ports for " + layer.name());
        var primary = children.getFirst().layer();
        var outputs = new ArrayList<TensorDescriptor>(count);
        for (int i = 0; i < count; i++) {
            var port = children.get(i);
            if (port.anchor().isEmpty() || port.layer().outputs().size() != 1
                    || i != 0 && !port.layer().kind().equals("BlockOutput"))
                throw new IllegalArgumentException("Invalid named result port for " + layer.name());
            outputs.add(port.layer().outputs().getFirst());
        }
        return primary.inputs().equals(layer.inputs()) && outputs.equals(layer.outputs()) ? layer
                : new LayerInfo(layer.name(), layer.kind(), primary.inputs(), outputs, layer.stateNames());
    }

    private static LayerInfo unanchoredLayer(ModelStructure use, List<ModelStructure> children, Set<TensorDescriptor> retyped) {
        var layer = use.layer();
        boolean inputsRetyped = layer.inputs().stream().anyMatch(retyped::contains);
        if (!inputsRetyped && layer.outputs().stream().noneMatch(retyped::contains)) return layer;

        // A region group exposes only its semantic ports, not the extra state or mode values.
        var inputs = scopeBoundary(use.children(), children, layer.inputs(), true);
        if (inputs != null) {
            var outputs = scopeBoundary(use.children(), children, layer.outputs(), false);
            if (outputs != null) {
                requireOpaqueInputShape(layer, inputs);
                boolean inputsChanged = !inputs.equals(layer.inputs());
                if (inputsChanged) validateScanSequenceAxes(use, inputs);
                return !inputsChanged && outputs.equals(layer.outputs()) ? layer
                        : new LayerInfo(layer.name(), layer.kind(), inputs, outputs, layer.stateNames());
            }
        }

        if (!inputsRetyped) {
            // An authored Concat fork's result is its explicit merge child, not a reconstruction of its branches.
            if (layer.kind().equals("Merging") && !children.isEmpty()) {
                var merge = use.children().getLast();
                if (merge.anchor().isPresent() && merge.layer().kind().equalsIgnoreCase("concat")
                        && merge.layer().outputs().equals(layer.outputs())) {
                    var outputs = children.getLast().layer().outputs();
                    return outputs.equals(layer.outputs()) ? layer
                            : new LayerInfo(layer.name(), layer.kind(), layer.inputs(), outputs, layer.stateNames());
                }
            }
        }
        throw new IllegalArgumentException("Cannot verify the changed port shapes of unanchored use " + layer.name());
    }

    private static void requireOpaqueInputShape(LayerInfo layer, List<TensorDescriptor> inputs) {
        if ((layer.kind().equals("Opaque") || layer.kind().equals("OpaqueOutput")) && !inputs.equals(layer.inputs()))
            throw new IllegalArgumentException("Cannot verify the changed input shapes of Opaque use " + layer.name());
    }

    private static List<TensorDescriptor> scopeBoundary(List<ModelStructure> before, List<ModelStructure> after,
                                                        List<TensorDescriptor> expected, boolean input) {
        String kind = input ? "ScopeInput" : "ScopeOutput";
        ArrayList<TensorDescriptor> ports = null;
        for (int i = 0; i < before.size(); i++) {
            var marker = before.get(i);
            if (!marker.layer().kind().equals(kind)) continue;
            var revised = after.get(i);
            var prior = input ? marker.layer().inputs() : marker.layer().outputs();
            var next = input ? revised.layer().inputs() : revised.layer().outputs();
            if (marker.anchor().isEmpty() || prior.size() != 1 || next.size() != 1) return null;
            if (ports == null) ports = new ArrayList<>(expected.size());
            int port = ports.size();
            if (port == expected.size() || !prior.getFirst().equals(expected.get(port))) return null;
            ports.add(next.getFirst());
        }
        return ports != null && ports.size() == expected.size() ? ports : null;
    }

    private static void collectRetyped(Graph before, Graph after, ScopeEdit edit, ArrayList<RegionStep> path,
                                       Map<List<RegionStep>, Set<TensorDescriptor>> retyped, Map<Graph, AuthoredPorts> ports) {
        if (before == after) return;
        Set<TensorDescriptor> local = null;
        for (var value : before.values()) {
            if (value.descriptor().equals(after.value(value.id()).descriptor())) continue;
            if (local == null) local = new HashSet<>();
            local.add(value.descriptor());
        }
        // Graph instances can be shared by sibling regions. Geometry belongs to the old lexical path.
        if (local != null) retyped.put(List.copyOf(path), local);
        for (var node : before.nodes()) {
            var original = node.operation();
            if (!(original instanceof GraphOperation.If || original instanceof GraphOperation.While
                    || original instanceof GraphOperation.Scan)) continue;
            var id = edit == null ? mappedNode(before, after, node.id(), ports) : edit.result().node(node.id());
            var next = after.node(id).operation();
            if (original == next) continue;
            var step = edit == null ? null : edit.step();
            var ownerEdit = step != null && step.enclosingNode().equals(node.id()) ? edit : null;
            if (original instanceof GraphOperation.If) {
                collectRetyped(original, next, node.id(), "whenTrue", ownerEdit, path, retyped, ports);
                collectRetyped(original, next, node.id(), "whenFalse", ownerEdit, path, retyped, ports);
            } else {
                if (original instanceof GraphOperation.While)
                    collectRetyped(original, next, node.id(), "condition", ownerEdit, path, retyped, ports);
                collectRetyped(original, next, node.id(), "body", ownerEdit, path, retyped, ports);
            }
        }
    }

    private static void collectRetyped(GraphOperation before, GraphOperation after, NodeId owner, String name,
                                       ScopeEdit ownerEdit, ArrayList<RegionStep> path,
                                       Map<List<RegionStep>, Set<TensorDescriptor>> retyped, Map<Graph, AuthoredPorts> ports) {
        var prior = before.region(name).graph();
        var next = after.region(name).graph();
        if (prior == next) return;
        var child = ownerEdit != null && name.equals(ownerEdit.step().regionName()) ? ownerEdit.child() : null;
        path.add(new RegionStep(owner, name));
        collectRetyped(prior, next, child, path, retyped, ports);
        path.removeLast();
    }

    private static boolean couldRetypeUnknownInputs(Graph before, Graph after, ValueId boundary, List<TensorDescriptor> inputs) {
        if (before.values().equals(after.values())) return false;
        // An opaque callback or a branch may only anchor its result. Do not invent a data inlet.
        // Changes downstream of that result cannot affect its input boundary.
        var downstream = new BitSet();
        downstream.set(boundary.value());
        for (var input : before.inputs()) if (changedCandidate(before, after, input, inputs)) return true;
        for (var node : before.nodes()) {
            boolean followsBoundary = node.inputs().stream().anyMatch(value -> downstream.get(value.value()));
            for (var result : node.outputs()) {
                if (followsBoundary) downstream.set(result.value());
                else if (!downstream.get(result.value()) && changedCandidate(before, after, result, inputs)) return true;
            }
        }
        return false;
    }

    private static boolean changedCandidate(Graph before, Graph after, ValueId value, List<TensorDescriptor> inputs) {
        var prior = before.value(value).descriptor();
        return !prior.equals(after.value(value).descriptor()) && inputs.contains(prior);
    }

    static NodeId mappedNode(Graph prior, Graph revised, NodeId id, Map<Graph, AuthoredPorts> ports) {
        if (prior == revised) return id;
        var output = prior.node(id).outputs().getFirst();
        if (id.value() < revised.nodes().size() && revised.node(id).outputs().contains(output)) return id;
        return ports.computeIfAbsent(revised, AuthoredPorts::new).producer(output).id();
    }

    private static Graph scopedGraph(Graph graph, RegionStep step) {
        return graph.node(step.enclosingNode()).operation().region(step.regionName()).graph();
    }

    private static List<TensorDescriptor> descriptors(Graph graph, List<ValueId> ids) {
        return ids.stream().map(id -> graph.value(id).descriptor()).toList();
    }
}
