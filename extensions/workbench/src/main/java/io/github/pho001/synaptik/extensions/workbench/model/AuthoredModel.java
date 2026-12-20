package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.ArtifactPaths;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.extensions.workbench.model.AuthoredRegion.Inlet;
import io.github.pho001.synaptik.extensions.workbench.model.InputShapes.FeatureBinding;
import io.github.pho001.synaptik.extensions.workbench.model.InputShapes.InputEdit;
import io.github.pho001.synaptik.extensions.workbench.ui.SwingControls;
import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.CatalogDrag;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.nn.model.ModelStructure.RegionStep;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.awt.BorderLayout;
import java.awt.Font;
import java.awt.KeyboardFocusManager;
import java.awt.Point;
import java.awt.event.MouseEvent;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.function.DoubleFunction;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.stream.Collectors;
import javax.swing.BoxLayout;
import javax.swing.DefaultComboBoxModel;
import javax.swing.DefaultListCellRenderer;
import javax.swing.JButton;
import javax.swing.JCheckBox;
import javax.swing.JComboBox;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTextField;
import javax.swing.SwingUtilities;
import javax.swing.undo.AbstractUndoableEdit;
import org.eclipse.elk.core.options.Direction;

/** Authored graph commands plus document-only placement and incomplete connections. */
final class AuthoredModel implements ModelEditor.GraphContent {
    private static final String INITIALIZER = "synaptik.init.";
    private static final String ROOT_INPUTS = "model-inputs";
    private static final int FOCUS_INLET_LIMIT = 16;
    private static final List<String> POOLING_AXES = List.of("Depth", "Height", "Width");

    private record Transfer(List<StateEntry> retained, List<StateEntry> initialized) {
        static Transfer from(ModelRevision.Built built, Transfer previous) {
            if (previous == null || previous.initialized.isEmpty()) return new Transfer(built.retained(), built.initialized());
            var originalInitializations = previous.initialized.stream().map(StateEntry::name).collect(Collectors.toSet());
            var retained = new ArrayList<StateEntry>();
            var initialized = new ArrayList<>(built.initialized());
            for (var entry : built.retained())
                (originalInitializations.contains(entry.name()) ? initialized : retained).add(entry);
            return new Transfer(List.copyOf(retained), List.copyOf(initialized));
        }

        String summary() { return "Model valid · " + retained.size() + " state entries retained · " + initialized.size() + " initialized"; }
    }
    private record Draft(ModelArtifact artifact, ModelRevision revision, ModelLayout layout,
                         Map<Integer, FeatureBinding> inputBindings, Set<Inlet> disconnected, Transfer transfer) {}
    private record FocusView(String use, int operand) {}
    private record View(Draft draft, String selection, List<RegionStep> scope, FocusView focus, UUID enclosingBlock) {}

    private final Set<String> marked = new LinkedHashSet<>();
    private final ModelEditor editor;
    private final Map<Integer, ModelEditor.InputFeatures> inputSources;
    private final ModelEditor.Loaded opened;
    private final JPanel view = new JPanel(new BorderLayout());
    private final JScrollPane viewport = new JScrollPane();
    private final JComboBox<AuthoredRegion> scopes = new JComboBox<>();
    private final JComboBox<FocusedUse> focusUses = new JComboBox<>();
    private final JComboBox<String> focusOperands = new JComboBox<>();
    private final JComboBox<FocusedUse> enclosingBlocks = new JComboBox<>();
    private final JButton modelInputs = SwingControls.button("Model inputs", this::showModelInputs);
    private final JButton deleteEnclosingBlock = SwingControls.button("Delete block", () -> {
        if (enclosingBlocks.getSelectedItem() instanceof FocusedUse choice) delete(choice.use());
    });
    private final JPanel scopeRow = SwingControls.row(new JLabel("Scope"), scopes);
    private final JPanel focusRow = SwingControls.row(new JLabel("Focus large scope"), focusUses);
    private final JPanel operandRow = SwingControls.row(new JLabel("Focus input"), focusOperands);
    private final JPanel enclosingBlockRow = SwingControls.row(new JLabel("Enclosing block"), enclosingBlocks, deleteEnclosingBlock);
    private final JComboBox<CatalogOutput> catalogOutput = new JComboBox<>();
    private final JPanel catalogOutputRow = SwingControls.row(new JLabel("Output"), catalogOutput);
    private final JComboBox<CatalogOutput> catalogResult = new JComboBox<>();
    private final JPanel catalogResultRow = SwingControls.row(new JLabel("Layer result"), catalogResult);
    private final Map<TensorDescriptor, Optional<Model>> candidateLayers = new LinkedHashMap<>();
    private ModelRevision candidateRevision;
    private final Map<Inlet, Boolean> insertableInlets = new LinkedHashMap<>();
    private ModelRevision inletRevision;
    private ModelLayerCatalog candidateBlock;
    private String candidateName;
    private ModelRevision enclosingRevision;
    private ModelRevision outputRevision;
    private List<Integer> outputSlots = List.of();
    private List<CatalogOutput> catalogOutputs = List.of();
    private List<String> catalogResults = List.of();
    private ModelLayerCatalog resultBlock;
    private Draft saved;
    private Draft draft;
    private ModelFile.Origin publication;
    private ModelFile.Origin originalPublication;
    private RunCheckpoint checkpoint;
    private Path path;
    private String selection;
    private List<RegionStep> scope = List.of();
    private List<AuthoredRegion> regions = List.of();
    private ModelRevision projected;
    private AuthoredRegion region;
    private AuthoredRegion focusedRegion;
    private AuthoredRegion displayedRegion;
    private FocusView focusView;
    private int displayedOperand = -1;
    private List<SourceChoice> focusedSources;
    private Map<Inlet, Inlet> catalogInletOwners;
    private AuthoredPorts ports;
    private boolean projecting;
    private boolean advancedShape;

    AuthoredModel(ModelEditor editor, ModelEditor.Loaded loaded, Map<Integer, ModelEditor.InputFeatures> inputSources) {
        this.editor = editor;
        this.inputSources = Map.copyOf(inputSources);
        opened = loaded;
        checkpoint = loaded.checkpoint();
        var artifact = loaded.artifact();
        path = loaded.origin() == null || hasTraining(artifact) ? null : editor.source();
        draft = new Draft(artifact, loaded.revision(), layoutOf(artifact), inputBindings(artifact), Set.of(), null);
        if (loaded.origin() != null) {
            saved = draft;
            publication = originalPublication = loaded.origin();
        }
        viewport.getAccessibleContext().setAccessibleName("Model canvas");
        viewport.getVerticalScrollBar().setUnitIncrement(24);
        viewport.getHorizontalScrollBar().setUnitIncrement(24);
        scopes.getAccessibleContext().setAccessibleName("Authored region");
        scopes.addActionListener(event -> {
            if (projecting || !(scopes.getSelectedItem() instanceof AuthoredRegion next)) return;
            scope = next.path();
            selection = null;
            focusView = null;
            refresh();
            editor.updateControls();
        });
        focusRow.setVisible(false);
        modelInputs.getAccessibleContext().setAccessibleName("Model inputs");
        focusUses.getAccessibleContext().setAccessibleName("Authored use");
        focusUses.addActionListener(event -> {
            if (projecting || !(focusUses.getSelectedItem() instanceof FocusedUse choice)) return;
            selection = key(choice.use());
            refresh();
            editor.updateControls();
        });
        operandRow.setVisible(false);
        focusOperands.getAccessibleContext().setAccessibleName("Focused input");
        focusOperands.addActionListener(event -> {
            int operand = focusOperands.getSelectedIndex();
            if (!projecting && operand >= 0) {
                focusView = new FocusView(focusView.use(), operand);
                refresh();
                editor.updateControls();
            }
        });
        enclosingBlocks.getAccessibleContext().setAccessibleName("Enclosing block");
        enclosingBlocks.setRenderer(literalLabels());
        enclosingBlocks.addActionListener(event -> {
            if (!projecting) updateEnclosingBlockAction();
        });
        var header = new JPanel();
        header.setLayout(new BoxLayout(header, BoxLayout.Y_AXIS));
        header.add(scopeRow);
        header.add(focusRow);
        header.add(operandRow);
        header.add(enclosingBlockRow);
        view.add(header, BorderLayout.NORTH);
        view.add(viewport, BorderLayout.CENTER);
        refresh();
    }

    @Override public JComponent canvas() { return view; }
    String catalogHint() {
        return "Drop on empty canvas to place before wiring, or on a connection to insert. "
                + "Insertion can add named model inputs for extra layer ports.";
    }

    @Override public ModelEditor.InputSignature inputSignature() {
        var source = draft.revision().authoredSource().orElseThrow();
        var publishedNames = draft.artifact().program().inputNames();
        var inputs = new ArrayList<TensorDescriptor>(source.inputs().size());
        var names = new ArrayList<String>(source.inputs().size());
        for (var input : source.inputs()) {
            int position = inputs.size();
            inputs.add(source.graph().value(source.graph().inputs().get(input.graphInputIndex())).descriptor());
            names.add(position < publishedNames.size() ? publishedNames.get(position) : input.name());
        }
        return new ModelEditor.InputSignature(List.copyOf(inputs), List.copyOf(names), source.precision());
    }

    private record CatalogOutput(int index, String name) {
        @Override public String toString() { return name; }
    }

    static DefaultListCellRenderer literalLabels() {
        var renderer = new DefaultListCellRenderer();
        renderer.putClientProperty("html.disable", true);
        return renderer;
    }

    void catalogActions(JPanel toolbar, JPanel actions) {
        catalogOutput.setRenderer(literalLabels());
        catalogOutput.getAccessibleContext().setAccessibleName("Catalog output");
        catalogOutputRow.setVisible(false);
        catalogResult.setRenderer(literalLabels());
        catalogResult.getAccessibleContext().setAccessibleName("Catalog layer result");
        catalogResultRow.setVisible(false);
        catalogOutput.addActionListener(event -> updateCatalogResult());
        actions.add(catalogOutputRow, 0);
        actions.add(catalogResultRow, 1);
    }

    void updateCatalogActions() {
        var block = editor.catalogSelection();
        var next = !canDrag(block) ? List.<CatalogOutput>of() : editableOutputSlots().stream()
                .filter(slot -> eligiblePublication(block, slot)).map(slot -> new CatalogOutput(slot, outputName(slot))).toList();
        if (!next.equals(catalogOutputs)) {
            var previous = (CatalogOutput) catalogOutput.getSelectedItem();
            catalogOutputs = next;
            catalogOutput.setModel(new DefaultComboBoxModel<>(next.toArray(CatalogOutput[]::new)));
            if (previous != null && next.contains(previous)) catalogOutput.setSelectedItem(previous);
            catalogOutputRow.setVisible(next.size() > 1);
        }
        updateCatalogResult();
    }

    private void updateCatalogResult() {
        var block = editor.catalogSelection();
        var layer = canDrag(block) ? resultChoiceLayer(block) : null;
        var names = layer == null ? List.<String>of() : layer.source().orElseThrow().outputNames();
        if (resultBlock != block || !names.equals(catalogResults)) {
            var previous = resultBlock == block ? (CatalogOutput) catalogResult.getSelectedItem() : null;
            resultBlock = block;
            catalogResults = names;
            if (names.size() < 2) {
                catalogResult.setModel(new DefaultComboBoxModel<>());
            } else {
                var results = new CatalogOutput[names.size() + 1];
                results[0] = new CatalogOutput(-1, "Choose a result…");
                for (int i = 0; i < names.size(); i++) results[i + 1] = new CatalogOutput(i, names.get(i));
                catalogResult.setModel(new DefaultComboBoxModel<>(results));
                if (previous != null && names.indexOf(previous.name()) == previous.index() && previous.index() >= 0)
                    catalogResult.setSelectedItem(previous);
            }
            catalogResultRow.setVisible(names.size() > 1);
        }
    }

    private Model resultChoiceLayer(ModelLayerCatalog block) {
        if (catalogOutput.getSelectedItem() instanceof CatalogOutput target)
            return publicationLayer(block, target.index());
        if (viewport.getViewport().getView() instanceof NetworkCanvas canvas) {
            var port = canvas.findCatalogInlet(candidate -> {
                if (editablePublication(candidate) || disconnected(candidate)) return false;
                var consumer = catalogConsumer(candidate);
                if (consumer == null) return false;
                var layer = candidate(block, candidate.descriptor());
                return layer != null && compatibleResult(layer, candidate.descriptor()) == AMBIGUOUS_RESULT
                        && canInsertBeforeUse(consumer);
            });
            if (port != null) return candidate(block, port.descriptor());
        }
        return null;
    }

    boolean canAdd(ModelLayerCatalog block) {
        if (!canDrag(block)) return false;
        for (int index : editableOutputSlots()) if (eligiblePublication(block, index)) return true;
        return false;
    }

    boolean canDrag(ModelLayerCatalog block) {
        return block != null && editableTopologyRoot();
    }

    void addLayer(ModelLayerCatalog block) {
        if (catalogOutput.getSelectedItem() instanceof CatalogOutput target) {
            var layer = publicationLayer(block, target.index());
            if (layer == null) return;
            int result = catalogResult(block, layer, null);
            if (result == AMBIGUOUS_RESULT) message("Choose a layer result before adding this block.");
            else insertCatalogLayer(block, layer, result, target.index(), null);
        }
    }

    private List<Integer> editableOutputSlots() {
        var revision = draft.revision();
        if (outputRevision != revision) {
            outputSlots = revision.editablePublications();
            outputRevision = revision;
        }
        return outputSlots;
    }

    private boolean eligiblePublication(ModelLayerCatalog block, int index) {
        return publicationLayer(block, index) != null;
    }

    private Model publicationLayer(ModelLayerCatalog block, int index) {
        if (draft.disconnected().contains(Inlet.publication(index))) return null;
        return candidate(block, draft.revision().definition().layer().outputs().get(index));
    }

    private Model candidate(ModelLayerCatalog block, TensorDescriptor input) {
        var revision = draft.revision();
        if (candidateRevision != revision || candidateBlock != block) {
            candidateLayers.clear();
            candidateRevision = revision;
            candidateBlock = block;
            candidateName = catalogName(block);
        }
        return candidateLayers.computeIfAbsent(input, descriptor -> {
            try {
                var layer = block.nativeLayer(candidateName, descriptor, revision.authoredSource().orElseThrow().precision());
                return layer.source().isPresent() ? Optional.of(layer) : Optional.empty();
            } catch (IllegalArgumentException | IllegalStateException | IndexOutOfBoundsException | UnsupportedOperationException incompatible) {
                return Optional.empty();
            }
        }).orElse(null);
    }

    CatalogDrag.Target dropTarget(ModelLayerCatalog block, MouseEvent event) {
        if (!canDrag(block)) return null;
        var canvas = CatalogDrag.canvasAt(viewport, event, NetworkCanvas.class);
        if (canvas == null) return null;
        var point = CatalogDrag.point(canvas, event);
        var port = canvas.catalogInletAt(point);
        if (port == null) return canvas.getComponentAt(point) == canvas
                ? new CatalogDrag.Target(false, () -> {}, () -> {}, () -> placeCatalogLayer(block, canvas, point)) : null;
        int publication = editablePublication(port) ? port.index() : -1;
        var consumer = publication < 0 && !disconnected(port) ? catalogConsumer(port) : null;
        if (publication < 0 && consumer == null) return null;
        var input = port.descriptor();
        var layer = candidate(block, input);
        if (layer == null) return null;
        if (consumer != null && !canInsertBeforeUse(consumer)) return null;
        int result = catalogResult(block, layer, consumer == null ? null : input);
        if (result == INCOMPATIBLE_RESULT) return null;
        var preview = result >= 0 ? port : null;
        return new CatalogDrag.Target(preview != null, () -> canvas.previewCatalogInlet(preview),
                () -> canvas.previewCatalogInlet(null), result == AMBIGUOUS_RESULT
                ? () -> message("Select the catalog block and choose a layer result before dropping it.")
                : () -> insertCatalogLayer(block, layer, result, publication, consumer));
    }

    private String outputName(int slot) {
        var savedNames = draft.artifact().program().outputNames();
        return slot < savedNames.size() ? savedNames.get(slot) : region.outputNames().get(slot);
    }

    private void placeCatalogLayer(ModelLayerCatalog block, NetworkCanvas canvas, Point point) {
        var root = draft.revision().definition();
        var origins = new LinkedHashMap<TensorDescriptor, Anchor>();
        for (var use : displayedRegion.uses()) {
            if (key(use).equals(selection)) {
                addCatalogOrigin(canvas, root, use, origins);
                break;
            }
        }
        for (var value : displayedRegion.inputs())
            origins.putIfAbsent(region.graph().value(value).descriptor(), new Anchor(List.of(), value));
        for (var use : displayedRegion.uses()) addCatalogOrigin(canvas, root, use, origins);

        String missingRole = null;
        for (var descriptor : origins.keySet()) {
            var layer = candidate(block, descriptor);
            if (layer == null) continue;
            var inputs = layer.inputDescriptors();
            if (inputs.isEmpty() || !inputs.getFirst().equals(descriptor)) continue;
            var provisional = new ArrayList<Anchor>(inputs.size());
            for (int i = 0; i < inputs.size(); i++) {
                var origin = origins.get(inputs.get(i));
                if (origin == null) {
                    if (missingRole == null) missingRole = layer.source().orElseThrow().inputs().get(i).name();
                    break;
                }
                provisional.add(origin);
            }
            if (provisional.size() != inputs.size()) continue;
            try {
                placeUnwiredBlock(candidateName, layer, provisional, point);
            } catch (IllegalArgumentException | IllegalStateException error) { message(error.getMessage()); }
            return;
        }
        message(missingRole == null ? block + ": No compatible data input or result is visible."
                : block + ": No visible source has the required descriptor for " + missingRole + ".");
    }

    private void addCatalogOrigin(NetworkCanvas canvas, ModelStructure root, ModelStructure use,
                                  Map<TensorDescriptor, Anchor> origins) {
        if (use == root || use.layer().kind().equals("ScopeInput") || canvas.nodeFor(use) == null
                || pendingCatalogOutput(use)) return;
        var anchor = use.anchor().orElseThrow();
        // An internal block result can be a source, but a publication is a destination.
        if (region.outputs().contains(anchor.result())
                || use.layer().kind().equals("ScopeOutput") && !region.blockResults().contains(anchor.result())) return;
        origins.putIfAbsent(region.graph().value(anchor.result()).descriptor(), anchor);
    }

    private void placeUnwiredBlock(String name, Model layer, List<Anchor> provisional, Point point) {
        // A native preview still needs typed operands. These only specialize the block's geometry;
        // disconnected inlets have no visible wire and the draft cannot be saved with these bindings.
        var revision = draft.revision().withBlock(name, layer, provisional);
        var use = revision.definition().children().stream().filter(child -> child.layer().name().equals(name))
                .findFirst().orElseThrow();
        var localPorts = new AuthoredPorts(revision.authoredSource().orElseThrow().graph());
        if (use.anchor().isEmpty() || AuthoredRegion.hiddenBoundary(use, localPorts))
            throw new IllegalArgumentException(name + ": Drop onto a connection; this block has no editable whole-block inlets on the canvas.");
        var operands = AuthoredRegion.explicitOperands(use, localPorts);
        var visible = localPorts.inputs(use);
        if (operands.size() != provisional.size() || !visible.isEmpty() && visible.size() != operands.size())
            throw new IllegalArgumentException(name + ": Drop onto a connection; the block's inlets cannot be verified.");
        var id = use.useId().orElseThrow();
        var missing = new LinkedHashSet<>(draft.disconnected());
        for (int i = 0; i < operands.size(); i++) {
            // Validate the same boundary a later wire will change even if it restores this operand.
            revision.withOperand(id, i, new Anchor(List.of(), operands.get(i)));
            missing.add(new Inlet(id, i));
        }
        var placements = new LinkedHashMap<>(draft.layout().positions());
        placements.put(key(use), NetworkCanvas.bounded(point));
        editor.inspector.setSelectedIndex(0);
        change(new Draft(draft.artifact(), revision, draft.layout().withPositions(placements), draft.inputBindings(),
                Set.copyOf(missing), draft.transfer()), key(use));
    }

    private Inlet catalogConsumer(NetworkCanvas.Port port) {
        var visible = inlet(port);
        if (visible == null) return null;
        if (catalogInletOwners == null) catalogInletOwners = catalogInletOwners();
        return catalogInletOwners.getOrDefault(visible, visible);
    }

    private Map<Inlet, Inlet> catalogInletOwners() {
        var owners = new LinkedHashMap<Inlet, Inlet>();
        for (var block : draft.revision().definition().children()) {
            if (block.anchor().isPresent() || block.useId().isEmpty()) continue;
            var markers = block.children().stream().filter(child -> child.layer().kind().equals("ScopeInput")).toList();
            if (markers.isEmpty() || markers.size() != block.layer().inputs().size()) continue;
            var inlets = new LinkedHashMap<ValueId, Inlet>();
            for (int i = 0; i < markers.size(); i++) {
                var anchor = markers.get(i).anchor().filter(port -> port.region().isEmpty()).orElse(null);
                if (anchor == null) break;
                var producer = ports.producer(anchor.result());
                if (producer == null || !(producer.operation() instanceof GraphOperation.Alias)) break;
                inlets.put(anchor.result(), new Inlet(block.useId().orElseThrow(), i));
            }
            if (inlets.size() != markers.size()) continue;
            // Only result projections represent the whole block's inlet, not ordinary nested consumers.
            for (var projection : block.children()) {
                var kind = projection.layer().kind();
                if (!(kind.equals("TopKOutput") || kind.equals("BlockOutput")) || projection.useId().isEmpty()
                        || projection.anchor().filter(anchor -> anchor.region().isEmpty()).isEmpty()) continue;
                var operands = region.operands(projection, ports);
                for (int i = 0; i < operands.size(); i++) {
                    var value = operands.get(i);
                    var owner = inlets.get(value);
                    while (owner == null) {
                        var producer = ports.producer(value);
                        if (producer == null || !(producer.operation() instanceof GraphOperation.Alias)) break;
                        value = producer.inputs().getFirst();
                        owner = inlets.get(value);
                    }
                    if (owner != null) owners.put(new Inlet(projection.useId().orElseThrow(), i), owner);
                }
            }
        }
        return owners;
    }

    private boolean canInsertBeforeUse(Inlet consumer) {
        var revision = draft.revision();
        if (revision != inletRevision) {
            insertableInlets.clear();
            inletRevision = revision;
        }
        return insertableInlets.computeIfAbsent(consumer,
                inlet -> revision.canInsertBeforeUse(inlet.use(), inlet.operand()));
    }

    private static final int INCOMPATIBLE_RESULT = -1;
    private static final int AMBIGUOUS_RESULT = -2;

    private int catalogResult(ModelLayerCatalog block, Model layer, TensorDescriptor required) {
        if (editor.catalogSelection() == block && catalogResult.getSelectedItem() instanceof CatalogOutput selected
                && selected.index() >= 0 && selected.index() < layer.outputDescriptors().size()
                && selected.name().equals(layer.source().orElseThrow().outputNames().get(selected.index()))) {
            return required == null || required.equals(layer.outputDescriptors().get(selected.index()))
                    ? selected.index() : INCOMPATIBLE_RESULT;
        }
        return compatibleResult(layer, required);
    }

    private static int compatibleResult(Model layer, TensorDescriptor required) {
        int result = INCOMPATIBLE_RESULT;
        var outputs = layer.outputDescriptors();
        for (int i = 0; i < outputs.size(); i++) {
            if (required != null && !required.equals(outputs.get(i))) continue;
            if (result >= 0) return AMBIGUOUS_RESULT;
            result = i;
        }
        return result;
    }

    private void insertCatalogLayer(ModelLayerCatalog block, Model layer, int result, int publication, Inlet consumer) {
        if (layer == null || result < 0) return;
        edit(() -> {
            var revision = draft.revision();
            var source = revision.authoredSource().orElseThrow();
            String name = catalogName(block);
            var auxiliaries = new ArrayList<Anchor>();
            var layerInputs = layer.source().orElseThrow().inputs();
            if (layerInputs.size() > 1) {
                var program = draft.artifact().program();
                var requiredNames = program.inputNames();
                var inputNames = new LinkedHashSet<>(requiredNames);
                for (int i = requiredNames.size(); i < source.inputs().size(); i++) inputNames.add(source.inputs().get(i).name());
                program.inputDefaults().forEach(input -> inputNames.add(input.name()));
                var additions = new ArrayList<String>(layerInputs.size() - 1);
                for (int i = 1; i < layerInputs.size(); i++) {
                    var inputName = unusedName(inputNames, name + "-" + layerInputs.get(i).name(), 0);
                    inputNames.add(inputName);
                    additions.add(inputName);
                    revision = revision.withDataInput(inputName, layer.inputDescriptors().get(i));
                }
                var updated = revision.authoredSource().orElseThrow();
                var graphInputs = updated.graph().inputs();
                for (var inputName : additions) {
                    var input = updated.inputs().stream().filter(port -> port.name().equals(inputName)).findFirst().orElseThrow();
                    auxiliaries.add(new Anchor(List.of(), graphInputs.get(input.graphInputIndex())));
                }
            }
            return consumer == null ? revision.withBlockAtPublication(publication, name, layer, result, auxiliaries)
                    : revision.withBlockBeforeUse(consumer.use(), consumer.operand(), name, layer, result, auxiliaries);
        }, null, null, false);
    }

    private String catalogName(ModelLayerCatalog block) {
        var names = draft.revision().definition().children().stream().map(use -> use.layer().name()).collect(Collectors.toSet());
        for (var entry : draft.artifact().state().schema().entries()) {
            var name = entry.name();
            int slash = name.indexOf('/');
            names.add(slash < 0 ? name : name.substring(0, slash));
        }
        return unusedName(names, block.name().toLowerCase(Locale.ROOT).replace('_', '-'), 1);
    }

    private static String unusedName(Set<String> names, String stem, int suffix) {
        if (suffix == 0 && !names.contains(stem)) return stem;
        suffix = Math.max(1, suffix);
        String name;
        do { name = stem + "-" + suffix++; } while (names.contains(name));
        return name;
    }

    ModelArtifact artifact() { return draft.artifact(); }

    Set<String> convertibleBuffers() {
        return draft.disconnected().isEmpty() ? draft.revision().convertibleBuffers() : Set.of();
    }

    void convertParameter(String name, boolean trainable) {
        edit(() -> draft.revision().withParameters(Map.of(name, trainable)), null, null, false);
    }

    @Override public Direction direction() { return draft.layout().direction(); }
    @Override public Path path() { return path; }
    @Override public boolean needsSave() { return !draft.equals(saved); }

    @Override public void arrange(Direction direction) { place(new ModelLayout(direction, Map.of(), draft.layout().groups())); }

    @Override public void showLayerDetails(boolean show) {
        if (viewport.getViewport().getView() instanceof NetworkCanvas canvas) canvas.showLayerDetails(show);
    }

    private static ModelLayout layoutOf(ModelArtifact artifact) {
        return ModelLayout.read(artifact.program().metadata().map(metadata -> metadata.applicationProperties()).orElseGet(Map::of));
    }

    private void updateRegion() {
        if (projected != draft.revision()) {
            projected = draft.revision();
            regions = AuthoredRegion.from(projected.authoredSource().orElseThrow(), projected.definition());
            // Graph-local IDs may have changed; follow the selected use's UUID into its new region.
            if (selection != null && selection.startsWith("use/")) {
                regions.stream().filter(candidate -> candidate.uses().stream()
                        .anyMatch(use -> selection.equals(key(use)))).findFirst().ifPresent(candidate -> scope = candidate.path());
            }
            projecting = true;
            try {
                scopes.setModel(new DefaultComboBoxModel<>(regions.toArray(AuthoredRegion[]::new)));
                scopeRow.setVisible(regions.size() > 1);
            } finally { projecting = false; }
        }
        var next = regions.stream().filter(candidate -> candidate.path().equals(scope)).findFirst().orElse(regions.getFirst());
        if (next != region) {
            region = next;
            ports = new AuthoredPorts(region.graph());
            catalogInletOwners = null;
            focusedRegion = null;
            focusedSources = null;
            focusRow.remove(modelInputs);
            focusRow.setVisible(false);
            operandRow.setVisible(false);
        }
        scope = region.path();
        projecting = true;
        try { scopes.setSelectedItem(region); }
        finally { projecting = false; }
    }

    private void updateEnclosingBlocks() {
        var previous = selectedEnclosingBlock();
        // These aliases are intentionally absent from the wiring projection, even in Focus.
        var choices = draft.revision().definition().children().stream()
                .filter(use -> use.useId().isPresent() && use.layer().inputs().size() == 1 && use.layer().outputs().size() == 1
                        && use.anchor().filter(anchor -> anchor.region().isEmpty()).isPresent()
                        && (use.layer().kind().equals("Wired") || use.layer().kind().equals("Sequential"))
                        && AuthoredRegion.hiddenBoundary(use, ports))
                .map(FocusedUse::new).toArray(FocusedUse[]::new);
        enclosingRevision = draft.revision();
        projecting = true;
        try {
            enclosingBlocks.setModel(new DefaultComboBoxModel<>(choices));
            selectEnclosingBlock(previous);
        } finally { projecting = false; }
    }

    private UUID selectedEnclosingBlock() {
        return enclosingBlocks.getSelectedItem() instanceof FocusedUse choice ? choice.use().useId().orElseThrow() : null;
    }

    private void selectEnclosingBlock(UUID id) {
        if (id != null) {
            for (int i = 0; i < enclosingBlocks.getItemCount(); i++)
                if (enclosingBlocks.getItemAt(i).use().useId().filter(id::equals).isPresent()) {
                    enclosingBlocks.setSelectedIndex(i);
                    return;
                }
        }
        if (enclosingBlocks.getItemCount() > 0) enclosingBlocks.setSelectedIndex(0);
    }

    private void updateEnclosingBlockAction() {
        if (scope.isEmpty() && enclosingRevision != draft.revision()) updateEnclosingBlocks();
        enclosingBlockRow.setVisible(scope.isEmpty() && enclosingBlocks.getItemCount() > 0);
        if (enclosingBlockRow.isVisible() && enclosingBlocks.getSelectedItem() instanceof FocusedUse choice && canDelete(choice.use())) {
            deleteEnclosingBlock.setText("Delete " + choice.use().layer().name());
            deleteEnclosingBlock.setVisible(true);
        } else deleteEnclosingBlock.setVisible(false);
    }

    private void refresh() {
        message(!draft.disconnected().isEmpty() ? missingInput() : needsSave() && draft.transfer() != null
                ? draft.transfer().summary() : "Ready");
        updateRegion();
        updateEnclosingBlockAction();
        try {
            var result = layout();
            var selected = ROOT_INPUTS.equals(selection) ? null
                    : result.nodes().stream().filter(node -> NetworkCanvas.id(node).equals(selection)).findFirst()
                            .orElseGet(() -> result.nodes().stream().filter(node -> node.structure() != null).findFirst()
                                    .orElse(result.nodes().getFirst()));
            if (selected != null) selection = NetworkCanvas.id(selected);
            var position = viewport.getViewport().getViewPosition();
            var oldCanvas = viewport.getViewport().getView();
            var focus = KeyboardFocusManager.getCurrentKeyboardFocusManager().getFocusOwner();
            boolean retainFocus = oldCanvas != null && focus != null && SwingUtilities.isDescendingFrom(focus, oldCanvas);
            var placements = new LinkedHashMap<String, Point>();
            for (var node : result.nodes()) {
                var id = NetworkCanvas.id(node);
                var point = draft.layout().positions().get(id);
                if (point != null) placements.put(id, point);
            }
            var canvas = new NetworkCanvas(result, selected, node -> {
                selection = node == null ? null : NetworkCanvas.id(node);
                if (viewport.getViewport().getView() instanceof NetworkCanvas current) showInspector(current, node);
            }, placements, new NetworkCanvas.Editing((from, into) -> connect(result, from, into), this::disconnect,
                    node -> delete(node.structure()), this::place,
                    (from, into) -> canConnect(result, from, into),
                    this::disconnected, node -> node.structure() != null, this::editableInlet));
            if (scope.isEmpty() && focusView == null) {
                if (!marked.isEmpty() || !draft.layout().groups().isEmpty()) {
                    var edges = canvas.layerEdges();
                    marked.retainAll(edges.keySet());
                    if (draft.disconnected().isEmpty()) {
                        var previous = oldCanvas instanceof NetworkCanvas prior ? prior.layerEdges().keySet() : Set.<String>of();
                        var groups = LayerGroups.reconcile(draft.layout().groups(), edges, previous);
                        if (!groups.equals(draft.layout().groups())) {
                            var layout = new ModelLayout(direction(), draft.layout().positions(), groups);
                            boolean clean = draft == saved;
                            draft = new Draft(draft.artifact(), draft.revision(), layout, draft.inputBindings(),
                                    draft.disconnected(), draft.transfer());
                            if (clean) saved = draft;
                        }
                    }
                }
                canvas.showGroups(draft.layout().groups());
                canvas.markLayers(marked, List.of());
            }
            canvas.showLayerDetails(editor.layerDetails.isSelected());
            viewport.setViewportView(canvas);
            viewport.getViewport().setViewPosition(position);
            if (retainFocus) canvas.requestFocusInWindow();
            showInspector(canvas, selected);
        } catch (RuntimeException error) {
            viewport.setViewportView(null);
            message(error.getMessage());
            showInspector(null, null);
        }
    }

    private record FocusedUse(ModelStructure use) {
        @Override public String toString() { return use.layer().name(); }
    }

    private NetworkLayout.Result layout() {
        if (focusedRegion != region) {
            try {
                displayedRegion = region;
                displayedOperand = -1;
                var result = NetworkLayout.compute(region, direction(), draft.disconnected(), null, -1, ports);
                focusView = null;
                return result;
            } catch (NetworkLayout.ScopeLimit exceeded) {
                var choices = region.uses().stream().filter(use -> !region.isHidden(use, ports))
                        .map(FocusedUse::new).toArray(FocusedUse[]::new);
                if (choices.length == 0) throw exceeded;
                projecting = true;
                try { focusUses.setModel(new DefaultComboBoxModel<>(choices)); }
                finally { projecting = false; }
                focusedRegion = region;
                if (region.path().isEmpty() && !region.inputs().isEmpty()) focusRow.add(modelInputs);
                focusRow.setVisible(true);
            }
        }
        var entries = focusUses.getModel();
        var focus = (FocusedUse) focusUses.getSelectedItem();
        String useKey = key(focus.use());
        String requested = selection != null && selection.startsWith("use/") ? selection
                : focusView == null ? null : focusView.use();
        if (requested != null && !requested.equals(useKey)) {
            var selectedId = UUID.fromString(requested.substring(4));
            for (int i = 0; i < entries.getSize(); i++) {
                var current = entries.getElementAt(i);
                if (selectedId.equals(current.use().useId().orElseThrow())) {
                    focus = current;
                    useKey = requested;
                    break;
                }
            }
        }
        projecting = true;
        try { focusUses.setSelectedItem(focus); }
        finally { projecting = false; }
        if (!"input".equals(selection) && !ROOT_INPUTS.equals(selection)) selection = useKey;
        displayedOperand = focusedOperand(useKey, focus.use().layer().inputs().size());
        focusView = new FocusView(useKey, displayedOperand);
        displayedRegion = region.focus(focus.use(), ports, displayedOperand);
        return NetworkLayout.compute(displayedRegion, direction(), draft.disconnected(), focus.use(), displayedOperand, ports);
    }

    private int focusedOperand(String use, int count) {
        operandRow.setVisible(count > FOCUS_INLET_LIMIT);
        if (!operandRow.isVisible()) return -1;
        int selected = focusView != null && use.equals(focusView.use()) ? Math.clamp(focusView.operand(), 0, count - 1) : 0;
        projecting = true;
        try {
            if (focusOperands.getItemCount() != count) {
                var names = new String[count];
                for (int i = 0; i < count; i++) names[i] = "Input " + (i + 1);
                focusOperands.setModel(new DefaultComboBoxModel<>(names));
            }
            focusOperands.setSelectedIndex(selected);
        } finally { projecting = false; }
        return selected;
    }

    private int operandIndex(int visible) {
        return displayedOperand < 0 ? visible : displayedOperand;
    }

    private void showModelInputs() {
        selection = ROOT_INPUTS;
        if (viewport.getViewport().getView() instanceof NetworkCanvas canvas) canvas.select(null);
        showInspector(null, null);
        editor.inspector.setSelectedComponent(editor.inspector.getComponentAt(0));
    }

    private void showInspector(NetworkCanvas canvas, NetworkLayout.Node node) {
        editor.parameters.removeAll();
        editor.connections.removeAll();
        if (ROOT_INPUTS.equals(selection)) {
            inspectorHeading("Model inputs");
            showInputs(null, null);
        } else if (node != null) showSelection(canvas, node);
        editor.parameters.revalidate();
        editor.parameters.repaint();
        editor.connections.revalidate();
        editor.connections.repaint();
    }

    private void showSelection(NetworkCanvas canvas, NetworkLayout.Node node) {
        var use = node.structure();
        boolean input = use == null && node.title().equals("Input");
        boolean output = use == null && node.title().equals("Output");
        inspectorHeading(input ? "Model inputs" : output ? "Model outputs"
                : use == null ? node.title() : use.layer().name() + " · " + node.kind());
        if (use != null) {
            parameters(use);
            if (canDelete(use)) button("Delete layer", () -> delete(use));
            if (scope.isEmpty() && focusView == null && use.useId().isPresent() && canvas != null)
                groupControls(canvas, key(use));
        }
        if (draft.transfer() != null && use != null) {
            showTransfer("Retained", draft.transfer().retained());
            showTransfer("Initialized", draft.transfer().initialized());
        }
        if (input) showInputs(canvas, node);
        if (editableTopologyRoot()) showPublishOutput(node);
        for (int i = 0; i < node.inputs().size(); i++) {
            int operand = use == null ? i : operandIndex(i);
            String name = output ? displayedRegion.outputNames().get(i) : node.portName(false, i);
            if (use != null && positionUse(use)) {
                name = switch (AuthoredPorts.inputRole(use, operand)) {
                    case "data" -> "Data";
                    case "positions" -> "Positions";
                    case "mask" -> "Mask";
                    default -> name;
                };
            } else if (use != null && markerPortUse(use)) {
                var role = AuthoredPorts.inputRole(use, operand);
                if (!role.equals("input/" + operand)) name = role;
            } else if (use != null && operand < 2 && AuthoredPorts.inputRole(use, 1).equals("indices")) {
                name = operand == 0 ? "Data" : "Indices";
            }
            editor.connections.add(SwingControls.row(label(name + " · " + descriptor(node.inputs().get(i)))));
            var from = canvas.sourceOf(node, i);
            if (from != null) {
                boolean boundary = from.node().structure() == null && from.node().title().equals("Input");
                String source = boundary ? displayedRegion.inputNames().get(from.index()) : from.node().name();
                if (!boundary && from.node().outputs().size() > 1)
                    source += " · Output " + (from.index() + 1);
                var connection = label("← " + source);
                connection.setToolTipText(connection.getText());
                editor.connections.add(SwingControls.row(connection));
            } else if (use != null && draft.disconnected().contains(new Inlet(use.useId().orElseThrow(), operand))
                    || output && scope.isEmpty() && displayedRegion == region && draft.disconnected().contains(Inlet.publication(i))) {
                editor.connections.add(SwingControls.row(label("Disconnected")));
            }
            if (focusedRegion == region && use != null && editableInlet(use, operand)) sourceChooser(use, operand, name);
        }
        if (!input) for (int i = 0; i < node.outputs().size(); i++)
            editor.connections.add(SwingControls.row(label(node.portName(true, i) + " · " + descriptor(node.outputs().get(i)))));
    }

    private void inspectorHeading(String title) {
        var heading = label(title);
        WorkbenchTheme.heading(heading, 15f);
        editor.parameters.add(SwingControls.row(heading));
    }

    private void groupControls(NetworkCanvas canvas, String key) {
        var check = new JCheckBox("Select for group", marked.contains(key));
        check.addActionListener(event -> {
            if (check.isSelected()) marked.add(key);
            else marked.remove(key);
            canvas.markLayers(marked, List.of());
        });
        editor.parameters.add(SwingControls.row(check));
        var name = field("Group name", "", 16);
        button("Create group", () -> {
            var group = name.getText().strip();
            if (draft.layout().groups().containsKey(group)) message("Choose a different group name.");
            else editGroup(canvas, group, marked);
        });
        var groups = draft.layout().groups();
        if (groups.isEmpty()) return;
        var choices = new JComboBox<>(groups.keySet().stream().sorted().toArray(String[]::new));
        choices.setRenderer(literalLabels());
        choices.getAccessibleContext().setAccessibleName("Layer group");
        groups.entrySet().stream().filter(entry -> entry.getValue().contains(key))
                .reduce((outer, inner) -> inner)
                .ifPresent(entry -> choices.setSelectedItem(entry.getKey()));
        editor.parameters.add(SwingControls.row(choices));
        button("Select group", () -> {
            marked.clear();
            marked.addAll(groups.get(choices.getSelectedItem()));
            check.setSelected(marked.contains(key));
            canvas.markLayers(marked, List.of());
        });
        for (boolean into : List.of(true, false)) button(into ? "Move into group" : "Move out of group", () -> {
            var group = (String) choices.getSelectedItem();
            var members = new LinkedHashSet<>(groups.get(group));
            var selected = marked.isEmpty() ? Set.of(key) : marked;
            if (into) members.addAll(selected);
            else members.removeAll(selected);
            if (members.equals(groups.get(group))) return;
            editGroup(canvas, group, members.isEmpty() ? null : members);
        });
        button("Dissolve group", () -> editGroup(canvas, (String) choices.getSelectedItem(), null));
    }

    private void editGroup(NetworkCanvas canvas, String name, Set<String> members) {
        var layout = draft.layout();
        var groups = new LinkedHashMap<>(layout.groups());
        if (members == null) groups.remove(name);
        else groups.put(name, Set.copyOf(members));
        try {
            LayerGroups.check(groups, canvas.layerEdges(), name);
            marked.clear();
            place(new ModelLayout(direction(), layout.positions(), groups));
        } catch (LayerGroups.Cycle cycle) {
            canvas.markLayers(marked, List.copyOf(cycle.layers));
            message(cycle.describe(canvas::layerName));
        } catch (IllegalArgumentException invalid) {
            message(invalid.getMessage());
        }
    }

    private void showInputs(NetworkCanvas canvas, NetworkLayout.Node node) {
        boolean editable = region.path().isEmpty() && (ROOT_INPUTS.equals(selection) || displayedRegion == region
                || displayedRegion.inputs().stream().anyMatch(region.inputs()::contains));
        // Focus may render only a subset. The edit always uses public root bindings in source order.
        var signature = editable ? region : displayedRegion;
        var inputs = signature.inputs();
        var graph = signature.graph();
        if (editable && inputs.stream().anyMatch(value -> InputShapes.hasFeatureAxis(graph.value(value).descriptor().shape()))) {
            var advanced = new JCheckBox("Advanced shape", advancedShape);
            advanced.addActionListener(event -> {
                advancedShape = advanced.isSelected();
                showInspector(canvas, node);
            });
            editor.parameters.add(SwingControls.row(advanced));
        }
        var edits = editable ? new ArrayList<Supplier<InputEdit>>(inputs.size()) : null;
        for (int i = 0; i < inputs.size(); i++) {
            var port = graph.value(inputs.get(i)).descriptor();
            editor.parameters.add(SwingControls.row(label(signature.inputNames().get(i) + " · " + descriptor(port))));
            if (!editable) continue;
            var source = inputSources.get(i);
            if (source != null) {
                editor.parameters.add(SwingControls.row(label("Source · " + source.source())));
                if (source.shape() != null)
                    editor.parameters.add(SwingControls.row(label("Workflow shape  " + InputShapes.describe(source.shape()))));
            }
            var shape = port.shape();
            var binding = InputShapes.hasFeatureAxis(shape) ? draft.inputBindings().get(i) : null;
            if (!advancedShape && InputShapes.hasFeatureAxis(shape)) {
                edits.add(InputShapes.featureAxes(editor.parameters, shape, binding, source,
                        inputs.size() == 1 ? "features" : "features" + (i + 1)));
            } else {
                var field = inputShapeField(shape, i);
                edits.add(() -> {
                    var edited = field.get();
                    return new InputEdit(edited, edited.equals(shape) ? binding : null);
                });
            }
        }
        if (editable) button("Apply input shapes", () -> applyInputEdits(edits));
        if (editableTopologyRoot()) showAddInput();
    }

    private void showAddInput() {
        var name = new JTextField(12);
        var type = new JComboBox<>(DataType.values());
        type.setSelectedItem(DataType.FLOAT32);
        var shape = new JTextField("batch 16", 12);
        editor.parameters.add(inputRow("New input name", name));
        editor.parameters.add(inputRow("New input type", type));
        editor.parameters.add(inputRow("New input shape", shape));
        button("Add model input", () -> edit(() -> draft.revision().withDataInput(name.getText().strip(),
                new TensorDescriptor((DataType) type.getSelectedItem(), InputShapes.parseInputShape(shape.getText()))),
                null, null, false));
    }

    private record PublishSource(String name, Anchor anchor) {
        @Override public String toString() { return name; }
    }

    private void showPublishOutput(NetworkLayout.Node node) {
        List<PublishSource> sources;
        if (node.structure() != null) {
            var use = node.structure();
            if (pendingCatalogOutput(use)) return;
            sources = List.of(new PublishSource(use.layer().name(), use.anchor().orElseThrow()));
        } else if (node.title().equals("Input")) {
            var names = draft.artifact().program().inputNames();
            sources = java.util.stream.IntStream.range(0, displayedRegion.inputs().size()).mapToObj(i -> {
                var value = displayedRegion.inputs().get(i);
                int input = displayedRegion == region ? i : region.inputs().indexOf(value);
                return new PublishSource(input < names.size() ? names.get(input) : region.inputNames().get(input),
                        new Anchor(List.of(), value));
            }).toList();
        } else return;
        if (sources.isEmpty()) return;
        var name = new JTextField(12);
        var source = new JComboBox<>(sources.toArray(PublishSource[]::new));
        source.setRenderer(literalLabels());
        if (sources.size() > 1) editor.parameters.add(inputRow("Publish from", source));
        editor.parameters.add(inputRow("New output name", name));
        button("Publish as output", () -> edit(() -> draft.revision().withOutput(name.getText().strip(),
                ((PublishSource) source.getSelectedItem()).anchor()), null, null, false));
    }

    private Supplier<Shape> inputShapeField(Shape shape, int index) {
        var current = InputShapes.shapeText(shape);
        var field = field("Input " + (index + 1) + " shape", current, 14);
        field.setEnabled(InputShapes.canEdit(shape));
        field.setToolTipText("Enter extents using spaces or commas, e.g. batch 16. Use scalar for rank zero.");
        return () -> !field.isEnabled() || field.getText().strip().equals(current)
                ? shape : InputShapes.parseInputShape(field.getText());
    }

    private static Map<Integer, FeatureBinding> inputBindings(ModelArtifact artifact) {
        var program = artifact.program();
        if (program.metadata().isEmpty()) return Map.of();
        var properties = program.metadata().orElseThrow().applicationProperties();
        var bindings = new LinkedHashMap<Integer, FeatureBinding>();
        for (int i = 0; i < program.inputNames().size(); i++) {
            var binding = InputShapes.featureBinding(properties, i);
            if (binding != null) bindings.put(i, binding);
        }
        return Map.copyOf(bindings);
    }

    private void applyInputEdits(List<Supplier<InputEdit>> edits) {
        try {
            var values = edits.stream().map(Supplier::get).toList();
            InputShapes.validateBindings(values);
            var revision = draft.revision().withInputShapes(values.stream().map(InputEdit::shape).toList());
            var bindings = new LinkedHashMap<Integer, FeatureBinding>();
            for (int i = 0; i < values.size(); i++) {
                var binding = values.get(i).binding();
                if (binding != null) bindings.put(i, binding);
            }
            if (revision == draft.revision() && bindings.equals(draft.inputBindings())) return;
            var next = rebuild(revision, draft.layout(), draft.disconnected());
            next = new Draft(next.artifact(), next.revision(), next.layout(), Map.copyOf(bindings), next.disconnected(), next.transfer());
            change(next, selection);
        } catch (IllegalArgumentException | IllegalStateException error) { message(error.getMessage()); }
    }

    private static JPanel inputRow(String name, JComponent field) {
        var label = label(name);
        label.setLabelFor(field);
        field.getAccessibleContext().setAccessibleName(name);
        return SwingControls.row(label, field);
    }

    private record SourceChoice(ValueId value, String label) {
        @Override public String toString() { return label; }
    }

    private Set<ValueId> pendingFocusedValues() {
        if (draft.disconnected().isEmpty()) return Set.of();
        var committed = draft.artifact().program().source().orElseThrow().structure();
        var definition = draft.revision().definition();
        var pendingUses = new LinkedHashSet<UUID>();
        var pending = new LinkedHashSet<ValueId>();
        for (var inlet : draft.disconnected()) {
            if (inlet.publication() || !pendingUses.add(inlet.use()) || find(committed, inlet.use()) != null) continue;
            var use = find(definition, inlet.use());
            var retained = use.anchor().filter(anchor -> anchor.region().equals(region.path()))
                    .map(anchor -> AuthoredRegion.explicitOperands(use, ports)).orElseGet(List::of);
            collectPendingFocusedValues(use, retained, pending);
        }
        if (pending.isEmpty()) return pending;
        pending.removeAll(region.graph().inputs());
        // A result does not become an available source just because it is seen through an unnamed alias.
        for (var node : region.graph().nodes()) {
            for (var operand : node.inputs()) {
                if (!pending.contains(operand)) continue;
                pending.addAll(node.outputs());
                break;
            }
        }
        return pending;
    }

    private void collectPendingFocusedValues(ModelStructure use, List<ValueId> retained, Set<ValueId> pending) {
        var anchor = use.anchor().orElse(null);
        if (anchor != null && anchor.region().equals(region.path()) && !retained.contains(anchor.result()))
            pending.add(anchor.result());
        for (var child : use.children()) collectPendingFocusedValues(child, retained, pending);
    }

    private List<SourceChoice> focusedSources(Set<ValueId> pending) {
        if (pending.isEmpty() && focusedSources != null) return focusedSources;
        var choices = new LinkedHashMap<ValueId, SourceChoice>();
        for (int i = 0; i < region.inputs().size(); i++) {
            var value = region.inputs().get(i);
            choices.put(value, new SourceChoice(value, region.inputNames().get(i)));
        }
        for (var use : region.uses()) if (!region.isHidden(use, ports)) {
            var value = use.anchor().orElseThrow().result();
            if (!pending.contains(value)) choices.putIfAbsent(value, new SourceChoice(value, use.layer().name()));
        }
        for (var use : region.uses()) if (!region.isHidden(use, ports))
            for (var value : region.operands(use, ports)) addAnonymousSource(choices, value, pending);
        for (var value : region.outputs()) addAnonymousSource(choices, value, pending);
        var available = List.copyOf(choices.values());
        if (pending.isEmpty()) focusedSources = available;
        return available;
    }

    private void addAnonymousSource(Map<ValueId, SourceChoice> choices, ValueId value, Set<ValueId> pending) {
        if (!pending.contains(value))
            choices.computeIfAbsent(value, id -> new SourceChoice(id, region.internalInputs().getOrDefault(id, "Graph value #" + id.value())));
    }

    private void sourceChooser(ModelStructure use, int operand, String name) {
        var key = new Inlet(use.useId().orElseThrow(), operand);
        var previous = draft.disconnected().contains(key) ? null
                : (markerPortUse(use) ? reconnectOperands(use) : ports.inputs(use)).get(operand);
        var target = use.anchor().orElseThrow().result();
        var current = region;
        var pending = pendingFocusedValues();
        var sources = focusedSources(pending);
        var available = new ArrayList<SourceChoice>(sources.size() + 1);
        SourceChoice selected = null;
        for (var candidate : sources) {
            if (candidate.value().equals(target)) continue;
            available.add(candidate);
            if (candidate.value().equals(previous)) selected = candidate;
        }
        if (selected == null && previous != null && !pending.contains(previous)) {
            selected = new SourceChoice(previous, "Graph value #" + previous.value());
            available.add(selected);
        }
        var choices = new JComboBox<>(available.toArray(SourceChoice[]::new));
        choices.getAccessibleContext().setAccessibleName("Source for " + name);
        choices.setSelectedItem(selected);
        editor.connections.add(SwingControls.row(choices));
        editor.connections.add(SwingControls.row(SwingControls.button("Connect " + name, () -> {
            if (region != current || !(choices.getSelectedItem() instanceof SourceChoice chosen)) return;
            if (pendingFocusedValues().contains(chosen.value())) {
                message("Connect the block's inputs before using its result.");
                return;
            }
            edit(() -> draft.revision().withOperand(key.use(), key.operand(), new Anchor(current.path(), chosen.value())),
                    use, key, false);
        })));
    }

    private void parameters(ModelStructure use) {
        var id = use.useId().orElseThrow();
        var uuid = field("Use ID", id.toString(), 36);
        uuid.setEditable(false);
        uuid.setFont(new Font(Font.MONOSPACED, Font.PLAIN, 10));
        uuid.setToolTipText(id.toString());
        var name = field("Use name", use.layer().name(), 16);
        button("Rename use", () -> edit(() -> draft.revision().withUseName(id, name.getText().strip()), use, null, false));
        for (var role : use.stateUses()) {
            field("State " + role.role(), role.slot(), 20).setEditable(false);
            if (draft.disconnected().isEmpty() && draft.revision().canChangeScalarOperand(id, role.role())) {
                var state = draft.artifact().state();
                var value = ValueInspector.scalar(state.schema().entry(role.slot()).descriptor(), state.data(role.slot()));
                var operand = field("Scalar " + role.role(), value, 16);
                button("Apply " + role.role(), () -> edit(() -> draft.revision().withScalarOperand(id, role.role(),
                        Double.parseDouble(operand.getText().strip())), use, null, false));
            }
        }
        var kind = use.layer().kind();
        var axis = kind.equalsIgnoreCase("gather") || kind.equalsIgnoreCase("gatherElements") ? use.attributes().get("axis") : null;
        if (axis != null) {
            var signed = field("Axis", axis, 8);
            button("Apply axis", () -> edit(() -> draft.revision().withGatherAxis(id,
                    signedAxis(signed.getText(), use.layer().name())), use, null, false));
        }
        if (kind.equalsIgnoreCase("gatherNd") && use.attributes().containsKey("batchDimensions")) {
            var batches = field("Batch dimensions", use.attributes().get("batchDimensions"), 8);
            button("Apply batch dimensions", () -> edit(() -> draft.revision().withGatherBatchDimensions(id,
                    signedAxis(batches.getText(), use.layer().name())), use, null, false));
        }
        if (use.anchor().isPresent()) activationParameters(use, id);
        if (use.attributes().containsKey("reductionPrecision")) reductionParameters(use, id);
        if (positionUse(use)) {
            switch (kind) {
                case "RotaryPositions" ->
                        decimalParameter(use, "Base", "base", value -> draft.revision().withRotaryBase(id, value));
                case "LearnedPositions" -> {
                    var capacity = field("Position capacity", use.attributes().get("maxLength"), 8);
                    boolean editable = use.anchor().orElseThrow().region().isEmpty();
                    capacity.setEditable(editable);
                    if (editable) button("Apply position capacity", () -> edit(() -> {
                        long length;
                        try { length = Long.parseLong(capacity.getText().strip()); }
                        catch (NumberFormatException error) {
                            throw new IllegalArgumentException(use.layer().name() + ".maxLength: Enter a positive integer.");
                        }
                        return draft.revision().withPositionCapacity(id, length);
                    }, use, null, false));
                }
                default -> {}
            }
        }
        if (use.anchor().isPresent()) {
            if (use.attributes().containsKey("normalizationPrecision")) {
                decimalParameter(use, "Epsilon", "epsilon", value -> draft.revision().withNormalizationEpsilon(id, value));
                if (kind.equals("BatchNorm"))
                    decimalParameter(use, "Momentum", "momentum", value -> draft.revision().withBatchNormMomentum(id, value));
            }
            if (use.attributes().containsKey("poolingPrecision") && use.attributes().containsKey("strideWidth")) {
                var strides = POOLING_AXES.stream().filter(spatial -> use.attributes().containsKey("stride" + spatial))
                        .map(spatial -> StrideField.spatial(spatial, use.attributes().get("stride" + spatial))).toList();
                strideParameters(use, strides, values -> draft.revision().withPoolingStride(id, values));
            } else {
                var strides = convolutionStrides(use);
                if (!strides.isEmpty())
                    strideParameters(use, strides, values -> draft.revision().withConvolutionStride(id, values));
            }
        }
        if (use.layer().kind().equals("Projection") && use.children().size() == 1
                && use.children().getFirst().layer().kind().equals("Repeat")
                && "0".equals(use.children().getFirst().attributes().get("count"))) {
            var results = use.children().getFirst().children();
            var options = new JComboBox<RepeatOutput>();
            options.getAccessibleContext().setAccessibleName("Repeat output");
            var operand = ports.inputs(use).getFirst();
            for (int i = 0; i < results.size(); i++) {
                var port = results.get(i);
                options.addItem(new RepeatOutput(i, port.layer().name()));
                if (port.anchor().orElseThrow().result().equals(operand)) options.setSelectedIndex(i);
            }
            var output = label("Repeat output");
            output.setLabelFor(options);
            editor.parameters.add(SwingControls.row(output));
            editor.parameters.add(SwingControls.row(options));
            button("Select output", () -> {
                if (options.getSelectedItem() instanceof RepeatOutput selected)
                    edit(() -> draft.revision().withOutputSelection(id, selected.index()), use, null, false);
            });
        }
        // Canvas uses come from revision.definition(), which derives Dropout probability from the graph.
        var probability = use.attributes().get("probability");
        if (probability != null) {
            if (draft.revision().canChangeDropoutProbability(id))
                decimalParameter(use, "Probability", "probability", value -> draft.revision().withDropoutProbability(id, value));
            else field("Probability", probability, 8).setEditable(false);
            if (draft.disconnected().isEmpty() && draft.revision().canReplaceWithTrainingDropout(id)) {
                var rate = field("Training probability", probability, 8);
                var seed = field("Dropout seed", "0", 12);
                button("Replace with training Dropout", () -> edit(() -> draft.revision().withTrainingDropout(id,
                        Double.parseDouble(rate.getText().strip()), Long.parseLong(seed.getText().strip())), use, null, true));
            }
        }
        use.attributes().entrySet().stream().filter(entry -> entry.getKey().startsWith(INITIALIZER))
                .sorted(Map.Entry.comparingByKey()).forEach(entry -> {
                    var recipe = entry.getKey().substring(INITIALIZER.length()).replace('_', ' ');
                    field("Saved " + recipe + " seed", entry.getValue(), 12).setEditable(false);
                });
        if (draft.revision().isTerminalLinear(id)) {
            var shape = use.layer().outputs().getFirst().shape();
            if (!shape.isRanked() || shape.rank() == 0 || !shape.dimension(-1).isStatic()) return;
            var width = field("New output features", Long.toString(shape.dimension(-1).staticSize().orElseThrow()), 8);
            var seed = field("Replacement seed", "0", 12);
            button("Replace Linear head", () -> edit(() -> draft.revision().withLinearHead(id,
                    Long.parseLong(width.getText().strip()), Long.parseLong(seed.getText().strip())), use, null, true));
        }
    }

    private void activationParameters(ModelStructure use, UUID id) {
        switch (use.layer().kind()) {
            case "leakyRelu", "elu" -> {
                boolean leaky = use.layer().kind().equals("leakyRelu");
                String option = leaky ? "negativeSlope" : "alpha";
                decimalParameter(use, leaky ? "Negative slope" : "Alpha", option,
                        value -> draft.revision().withActivationParameter(id, value));
            }
            case "softmax", "logSoftmax" -> {
                var axis = field("Axis", use.attributes().get("axis"), 8);
                button("Apply axis", () -> edit(() -> draft.revision().withActivationAxis(id,
                        signedAxis(axis.getText(), use.layer().name())), use, null, false));
            }
            case "gelu", "geluTanhApproximation" -> {
                var approximation = new JComboBox<>(new String[]{"Exact", "Tanh approximation"});
                approximation.setSelectedIndex(use.layer().kind().equals("gelu") ? 0 : 1);
                approximation.getAccessibleContext().setAccessibleName("GELU approximation");
                var label = label("GELU approximation");
                label.setLabelFor(approximation);
                editor.parameters.add(SwingControls.row(label));
                editor.parameters.add(SwingControls.row(approximation));
                button("Apply approximation", () -> edit(() ->
                        draft.revision().withGeluApproximation(id, approximation.getSelectedIndex() == 1),
                        use, null, false));
            }
            default -> {}
        }
    }

    private void reductionParameters(ModelStructure use, UUID id) {
        var axes = field("Axes", use.attributes().get("axes"), 16);
        var keepDimensions = new JCheckBox("Keep dimensions",
                Boolean.parseBoolean(use.attributes().get("keepDimensions")));
        editor.parameters.add(SwingControls.row(keepDimensions));
        button("Apply reduction", () -> edit(() -> draft.revision().withReductionAxes(id,
                reductionAxes(axes.getText(), use.layer().name()), keepDimensions.isSelected()), use, null, false));
    }

    private record StrideField(String axis, String key, String value) {
        static StrideField spatial(String axis, String value) {
            return new StrideField(axis.toLowerCase(Locale.ROOT), "stride" + axis, value);
        }

        static StrideField spatial(String axis, long value) {
            return spatial(axis, Long.toString(value));
        }
    }

    private List<StrideField> convolutionStrides(ModelStructure use) {
        if (use.stateUses().stream().noneMatch(role -> role.role().equals("weight"))) return List.of();
        var kind = use.layer().kind();
        var node = ports.producer(use.anchor().orElseThrow().result());
        if (kind.equals("Conv1d") && node != null && node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof Operation.Squeeze) {
            // Conv1d lifts the input and filters through a unit height and squeezes it again.
            node = ports.producer(node.inputs().getFirst());
        }
        if (node == null || !(node.operation() instanceof GraphOperation.Primitive primitive)) return List.of();
        return switch (primitive.operation()) {
            case SpatialOperation.Conv2d conv when kind.equals("Conv1d") ->
                    List.of(new StrideField("width", "stride", Long.toString(conv.geometry().strideWidth())));
            case SpatialOperation.Conv2d conv when kind.equals("Conv2d") ->
                    List.of(StrideField.spatial("Height", conv.geometry().strideHeight()),
                            StrideField.spatial("Width", conv.geometry().strideWidth()));
            case SpatialOperation.Conv3d conv when kind.equals("Conv3d") ->
                    List.of(StrideField.spatial("Depth", conv.geometry().strideDepth()),
                            StrideField.spatial("Height", conv.geometry().strideHeight()),
                            StrideField.spatial("Width", conv.geometry().strideWidth()));
            case SpatialOperation.TransposedConvolution conv when kind.equals("ConvTranspose") -> {
                int rank = conv.axes().size();
                var strides = new ArrayList<StrideField>(rank);
                for (int i = 0; i < rank; i++) {
                    var axis = rank <= POOLING_AXES.size() ? POOLING_AXES.get(POOLING_AXES.size() - rank + i).toLowerCase(Locale.ROOT)
                            : "axis " + i;
                    strides.add(new StrideField(axis, "axis." + i + ".stride", Long.toString(conv.axes().get(i).stride())));
                }
                yield strides;
            }
            default -> List.of();
        };
    }

    private void strideParameters(ModelStructure use, List<StrideField> axes, Function<long[], ModelRevision> revise) {
        var fields = axes.stream().map(axis -> field("Stride " + axis.axis(), axis.value(), 8)).toList();
        button("Apply strides", () -> edit(() -> {
            var strides = new long[fields.size()];
            for (int i = 0; i < strides.length; i++) {
                try { strides[i] = Long.parseLong(fields.get(i).getText().strip()); }
                catch (NumberFormatException error) {
                    throw new IllegalArgumentException(use.layer().name() + "." + axes.get(i).key()
                            + ": Enter a positive integer.");
                }
            }
            return revise.apply(strides);
        }, use, null, false));
    }

    private static int[] reductionAxes(String text, String use) {
        text = text.strip();
        if (text.startsWith("[") && text.endsWith("]")) text = text.substring(1, text.length() - 1).strip();
        if (text.isEmpty()) return new int[0];
        var parts = text.split(",", -1);
        var axes = new int[parts.length];
        try {
            for (int i = 0; i < parts.length; i++) axes[i] = Integer.parseInt(parts[i].strip());
        } catch (NumberFormatException error) {
            throw new IllegalArgumentException(use + ".axes: Enter comma-separated signed integers or an empty list.");
        }
        return axes;
    }

    private void decimalParameter(ModelStructure use, String title, String option, DoubleFunction<ModelRevision> revise) {
        var field = field(title, use.attributes().get(option), 16);
        button("Apply " + title.toLowerCase(Locale.ROOT), () -> edit(() -> {
            double value;
            try { value = Double.parseDouble(field.getText().strip()); }
            catch (NumberFormatException error) {
                throw new IllegalArgumentException(use.layer().name() + "." + option + ": Enter a number.");
            }
            return revise.apply(value);
        }, use, null, false));
    }

    private record RepeatOutput(int index, String name) {
        @Override public String toString() { return (index + 1) + " · " + name; }
    }

    private void showTransfer(String name, List<StateEntry> entries) {
        if (entries.isEmpty()) return;
        editor.parameters.add(SwingControls.row(label(name + " state")));
        for (var entry : entries) editor.parameters.add(SwingControls.row(label(entry.name())));
    }

    private JTextField field(String name, String content, int columns) {
        var field = new JTextField(content, columns);
        field.getAccessibleContext().setAccessibleName(name);
        var label = label(name);
        label.setLabelFor(field);
        editor.parameters.add(SwingControls.row(label));
        editor.parameters.add(SwingControls.row(field));
        return field;
    }

    private void button(String name, Runnable action) { editor.parameters.add(SwingControls.row(SwingControls.button(name, action))); }

    private static int signedAxis(String text, String use) {
        try { return Integer.parseInt(text.strip()); }
        catch (NumberFormatException error) { throw new IllegalArgumentException(use + ".axis: Enter a signed integer."); }
    }

    private static JLabel label(String content) {
        var label = new JLabel(content);
        label.putClientProperty("html.disable", true);
        return label;
    }

    private static String descriptor(TensorDescriptor port) {
        return port.dataType() + " " + port.shape();
    }

    private Inlet inlet(NetworkCanvas.Port port) {
        if (editablePublication(port)) return Inlet.publication(port.index());
        return port.output() || port.node().structure() == null ? null
                : new Inlet(port.node().structure().useId().orElseThrow(), operandIndex(port.index()));
    }

    private boolean disconnected(NetworkCanvas.Port port) {
        var key = inlet(port);
        return key != null && draft.disconnected().contains(key);
    }

    private boolean editableInlet(NetworkCanvas.Port port) {
        var inlet = inlet(port);
        return inlet != null && (inlet.publication() || editableInlet(port.node().structure(), inlet.operand()));
    }

    private static boolean positionUse(ModelStructure use) {
        return use.anchor().isPresent() && use.attributes().containsKey("positionPrecision");
    }

    private boolean markerPortUse(ModelStructure use) {
        return use.anchor().isPresent() && (AuthoredPorts.hasReconnectableMarkerPorts(use)
                || editableTopologyRoot() && draft.revision().definition().children().contains(use)
                && !AuthoredRegion.explicitOperands(use, ports).isEmpty());
    }

    private List<ValueId> reconnectOperands(ModelStructure use) {
        return AuthoredPorts.hasReconnectableMarkerPorts(use) ? ports.inputs(use) : AuthoredRegion.explicitOperands(use, ports);
    }

    private boolean editableInlet(ModelStructure use, int operand) {
        if (markerPortUse(use)) return operand < reconnectOperands(use).size();
        var producer = ports.producer(use.anchor().orElseThrow().result());
        if (producer == null || operand >= producer.inputs().size()) return false;
        return switch (producer.operation()) {
            case GraphOperation.Alias ignored -> use.layer().kind().equalsIgnoreCase("Identity")
                    || use.layer().kind().equals("RepeatPort");
            case GraphOperation.Primitive primitive -> switch (primitive.operation()) {
                case IndexOperation.Gather ignored -> use.layer().kind().equalsIgnoreCase("Gather");
                case IndexOperation.GatherElements ignored -> use.layer().kind().equalsIgnoreCase("GatherElements");
                case IndexOperation.GatherNd ignored -> use.layer().kind().equalsIgnoreCase("GatherNd");
                case IndexOperation.Concat ignored -> use.layer().kind().equalsIgnoreCase("Concat");
                default -> editableTopologyRoot() && canInsertBeforeUse(new Inlet(use.useId().orElseThrow(), operand));
            };
            default -> false;
        };
    }

    private boolean canConnect(NetworkLayout.Result layout, NetworkCanvas.Port from, NetworkCanvas.Port into) {
        var value = layout.authoredOutlets().get(from.geometry());
        return value != null && !pendingCatalogOutput(from.node().structure())
                && editableInlet(into) && (!editablePublication(into)
                || from.node().structure() != null || region.inputs().contains(value));
    }

    private boolean editableTopologyRoot() {
        return scope.isEmpty() && region != null
                && (draft.revision().definition().layer().kind().equals("Wired") || !editableOutputSlots().isEmpty());
    }

    private boolean editablePublication(NetworkCanvas.Port port) {
        return !port.output() && port.node().structure() == null && port.node().title().equals("Output")
                && displayedRegion == region && editableTopologyRoot() && editableOutputSlots().contains(port.index());
    }

    private void connect(NetworkLayout.Result layout, NetworkCanvas.Port from, NetworkCanvas.Port into) {
        if (editablePublication(into)) {
            if (into.geometry().getIncomingEdges().stream().anyMatch(edge -> edge.getSources().contains(from.geometry()))) return;
            int index = into.index();
            var previous = region.outputs().get(index);
            var value = layout.operand(from.geometry(), previous);
            editor.inspector.setSelectedComponent(editor.inspector.getComponentAt(1));
            edit(() -> value.equals(previous) ? draft.revision()
                    : draft.revision().withPublication(index, new Anchor(scope, value)), null, Inlet.publication(index), false);
            return;
        }
        var key = inlet(into);
        var use = into.node().structure();
        var operands = markerPortUse(use) ? reconnectOperands(use)
                : ports.producer(use.anchor().orElseThrow().result()).inputs();
        var reference = new Anchor(scope, layout.operand(from.geometry(), operands.get(key.operand())));
        editor.inspector.setSelectedComponent(editor.inspector.getComponentAt(1));
        edit(() -> draft.revision().withOperand(key.use(), key.operand(), reference), use, key, false);
    }

    private void disconnect(NetworkCanvas.Port port) {
        if (!editableInlet(port) || disconnected(port)) return;
        var missing = new LinkedHashSet<>(draft.disconnected());
        missing.add(inlet(port));
        change(new Draft(draft.artifact(), draft.revision(), draft.layout(), draft.inputBindings(), Set.copyOf(missing), draft.transfer()),
                NetworkCanvas.id(port.node()));
    }

    private boolean canDelete(ModelStructure use) {
        return removable(use) && (!hasDisconnectedInput(use) || pendingCatalogOutput(use));
    }

    private boolean removable(ModelStructure use) {
        return scope.isEmpty() && use.useId().filter(draft.revision()::canRemoveUse).isPresent();
    }

    private boolean hasDisconnectedInput(ModelStructure use) {
        return draft.disconnected().stream().anyMatch(port -> find(use, port.use()) != null);
    }

    private boolean pendingCatalogOutput(ModelStructure use) {
        if (use == null || draft.disconnected().isEmpty()) return false;
        var id = use.useId().orElseThrow();
        if (find(draft.artifact().program().source().orElseThrow().structure(), id) != null) return false;
        return draft.revision().definition().children().stream()
                .anyMatch(block -> find(block, id) != null && hasDisconnectedInput(block));
    }

    private void delete(ModelStructure use) {
        if (!removable(use)) return;
        if (hasDisconnectedInput(use) && !pendingCatalogOutput(use)) {
            message("Reconnect disconnected inputs before deleting " + use.layer().name() + ".");
            return;
        }
        try {
            var revision = draft.revision().withoutUse(use.useId().orElseThrow());
            var layout = draft.layout();
            if (!layout.positions().isEmpty()) {
                var positions = new LinkedHashMap<>(layout.positions());
                removePlacement(use, positions);
                layout = layout.withPositions(positions);
            }
            var missing = draft.disconnected();
            if (hasDisconnectedInput(use)) {
                var remaining = new LinkedHashSet<>(missing);
                remaining.removeIf(port -> find(use, port.use()) != null);
                missing = Set.copyOf(remaining);
            }
            change(rebuild(revision, layout, missing), selection);
        } catch (IllegalArgumentException | IllegalStateException error) { message(error.getMessage()); }
    }

    private static void removePlacement(ModelStructure use, Map<String, Point> positions) {
        use.useId().ifPresent(id -> positions.remove("use/" + id));
        for (var child : use.children()) removePlacement(child, positions);
    }

    private String missingInput() {
        var missing = draft.disconnected().stream().map(port -> {
            if (port.publication()) return "Output " + (port.operand() + 1);
            var use = find(draft.revision().definition(), port.use());
            return use.layer().name() + "." + AuthoredPorts.inputRole(use, port.operand());
        }).sorted().collect(Collectors.joining(", "));
        return "Disconnected input: " + missing;
    }

    private static ModelStructure find(ModelStructure structure, UUID use) {
        if (use == null) return null;
        if (structure.useId().filter(use::equals).isPresent()) return structure;
        for (var child : structure.children()) {
            var found = find(child, use);
            if (found != null) return found;
        }
        return null;
    }

    private static ModelStructure find(ModelStructure structure, Anchor anchor) {
        if (structure.anchor().filter(anchor::equals).isPresent()) return structure;
        for (var child : structure.children()) {
            var found = find(child, anchor);
            if (found != null) return found;
        }
        return null;
    }

    private void edit(Supplier<ModelRevision> command, ModelStructure use, Inlet connected, boolean replace) {
        try {
            var revision = command.get();
            var missing = draft.disconnected();
            if (connected != null && missing.contains(connected)) {
                var remaining = new LinkedHashSet<>(missing);
                remaining.remove(connected);
                missing = Set.copyOf(remaining);
            }
            if (revision == draft.revision() && missing == draft.disconnected()) return;
            var next = rebuild(revision, draft.layout(), missing);
            String focus = use == null ? selection : key(use);
            if (replace && revision != draft.revision()) {
                String prior = focus;
                var definition = next.revision().definition();
                if (use.attributes().containsKey("probability")) {
                    // Inserting the training computation renumbers local graph results.
                    var old = draft.revision().definition().children().stream().map(ModelStructure::useId).collect(Collectors.toSet());
                    focus = definition.children().stream().filter(child -> !old.contains(child.useId()))
                            .map(AuthoredModel::key).findFirst().orElseThrow(() -> new IllegalStateException("Missing replacement Dropout"));
                } else focus = key(find(definition, use.anchor().orElseThrow()));
                next = new Draft(next.artifact(), next.revision(), next.layout().replaceUse(prior, focus),
                        next.inputBindings(), next.disconnected(), next.transfer());
            }
            change(next, focus);
        } catch (IllegalArgumentException | IllegalStateException error) { message(error.getMessage()); }
    }

    private Draft rebuild(ModelRevision revision, ModelLayout layout, Set<Inlet> missing) {
        var committed = draft.artifact().program().source().orElseThrow();
        // Do not materialize a block or initialize its state while any of its operands are only preview context.
        if (revision.authoredSource().orElseThrow() == committed
                || missing.stream().anyMatch(port -> find(committed.structure(), port.use()) == null))
            return new Draft(draft.artifact(), revision, layout, draft.inputBindings(), missing, draft.transfer());
        var built = revision.build(true);
        var artifact = built.artifact();
        return new Draft(artifact, ModelRevision.open(artifact), layout, draft.inputBindings(), missing, Transfer.from(built, draft.transfer()));
    }

    private static String key(ModelStructure use) { return "use/" + use.useId().orElseThrow(); }

    private void place(Map<String, Point> points) {
        var placed = new LinkedHashMap<>(draft.layout().positions());
        placed.putAll(points);
        place(draft.layout().withPositions(placed));
    }

    private void place(ModelLayout layout) {
        change(new Draft(draft.artifact(), draft.revision(), layout, draft.inputBindings(), draft.disconnected(), draft.transfer()), selection);
    }

    private void change(Draft next, String focus) {
        if (next.equals(draft)) return;
        if (next.disconnected().stream().anyMatch(Inlet::publication)) {
            var root = AuthoredRegion.from(next.revision().authoredSource().orElseThrow(), next.revision().definition()).getFirst();
            if (!NetworkLayout.fits(root, direction())) {
                message("Keep all model outputs connected when switching to Focus.");
                return;
            }
        }
        var enclosing = selectedEnclosingBlock();
        var before = new View(draft, selection, scope, focusView, enclosing);
        var after = new View(next, focus, scope, focusView, enclosing);
        editor.history.addEdit(new AbstractUndoableEdit() {
            @Override public void undo() { super.undo(); restore(before); }
            @Override public void redo() { super.redo(); restore(after); }
        });
        restore(after);
    }

    private void restore(View restored) {
        draft = restored.draft();
        selection = restored.selection();
        scope = restored.scope();
        focusView = restored.focus();
        refresh();
        selectEnclosingBlock(restored.enclosingBlock());
        editor.modelChanged();
    }

    private void message(String text) { editor.status.setText(text); editor.status.setCaretPosition(0); }

    private static boolean hasTraining(ModelArtifact artifact) {
        var program = artifact.program();
        return artifact.runSection().isPresent() || program.training().isPresent()
                || program.statefulTraining().isPresent() || program.evaluation().isPresent();
    }

    @Override public void save(Path target) throws IOException {
        if (!draft.disconnected().isEmpty()) throw new IOException(missingInput());
        var destination = ModelFile.documentPath(target);
        var artifact = draft.artifact();
        var original = originalPublication;
        boolean replacesOriginal = original != null && ArtifactPaths.sameTarget(original.path(), destination);
        boolean replacesCurrent = publication == originalPublication ? replacesOriginal
                : ArtifactPaths.sameTarget(publication.path(), destination);
        if (replacesCurrent) protectState(publication, artifact);
        if (replacesOriginal && originalPublication != publication) protectState(originalPublication, artifact);
        var priorBindings = inputBindings(artifact);
        boolean layoutChanged = !draft.layout().equals(layoutOf(artifact));
        boolean bindingsChanged = !draft.inputBindings().equals(priorBindings);
        if (layoutChanged || bindingsChanged) artifact = ModelProperties.update(artifact, properties -> {
            if (layoutChanged) draft.layout().write(properties);
            if (bindingsChanged) {
                priorBindings.keySet().forEach(input -> InputShapes.bindFeatures(properties, input, null));
                draft.inputBindings().forEach((input, binding) -> InputShapes.bindFeatures(properties, input, binding));
            }
        });
        var runSave = ModelFile.prepareSave(artifact, checkpoint, destination,
                artifact != opened.artifact() || !Objects.equals(original, opened.origin()));
        boolean writesOriginalEntry = replacesOriginal && ArtifactPaths.samePublicationPath(original.path(), destination);
        var expected = replacesOriginal ? original : replacesCurrent ? publication : null;
        // Don't probe the alias again: an atomic competing publication can have split a hard link.
        var version = expected == null && publication != null ? Artifacts.save(destination, runSave.artifact())
                : Artifacts.replace(destination, expected == null ? null : expected.version(), runSave.artifact());
        publication = new ModelFile.Origin(destination, version, runSave.artifact());
        if (originalPublication == null || writesOriginalEntry) originalPublication = publication;
        if (runSave.updatesBest()) checkpoint = checkpoint.withOpeningVersion(version);
        path = target;
        saved = draft;
        message("Ready");
        editor.modelChanged();
    }

    private static void protectState(ModelFile.Origin publication, ModelArtifact after) throws IOException {
        var before = publication.artifact();
        if ((hasTraining(before) && !hasTraining(after)) || !retainsState(before, after))
            throw new IOException("Save As a new .synmodel to keep the original model and its state: " + publication.path());
    }

    private static boolean retainsState(ModelArtifact before, ModelArtifact after) {
        var oldSlots = before.program().source().orElseThrow().stateSlots();
        var newSlots = after.program().source().orElseThrow().stateSlots();
        if (!newSlots.entrySet().containsAll(oldSlots.entrySet())) return false;
        var oldState = before.state();
        var newState = after.state();
        if (oldState == newState) return true;
        var revisedEntries = newState.schema().entries();
        int slot = 0;
        for (var entry : oldState.schema().entries()) {
            var name = entry.name();
            while (slot < revisedEntries.size() && revisedEntries.get(slot).name().compareTo(name) < 0) slot++;
            if (slot == revisedEntries.size() || !entry.equals(revisedEntries.get(slot++))) return false;
            var original = oldState.data(name);
            var revised = newState.data(name);
            if (!original.equals(revised) && original.mismatch(revised) != -1) return false;
        }
        return true;
    }
}
