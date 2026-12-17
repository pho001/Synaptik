package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.extensions.workbench.model.ModelGraph.FeatureBinding;
import io.github.pho001.synaptik.extensions.workbench.model.ModelGraph.FeatureKind;
import io.github.pho001.synaptik.extensions.workbench.ui.SwingControls;
import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.CatalogDrag;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.awt.BorderLayout;
import java.awt.Font;
import java.awt.KeyboardFocusManager;
import java.awt.Point;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.TreeMap;
import java.util.function.Supplier;
import javax.swing.JCheckBox;
import javax.swing.JComboBox;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTextField;
import javax.swing.SwingUtilities;
import javax.swing.event.DocumentEvent;
import javax.swing.event.DocumentListener;
import javax.swing.undo.AbstractUndoableEdit;
import org.eclipse.elk.core.options.Direction;

final class SynaptikModel implements ModelEditor.Content {
    private static final List<String> INTERNAL = List.of("configuration", "lengthAware", "skipInput", "order", "name", "precision");
    private final ModelEditor editor;
    private final String readOnly;
    private final Map<Integer, ModelEditor.InputFeatures> inputSources;
    private final JScrollPane viewport = new JScrollPane();
    private final JComponent canvasView;
    private final AuthoredRegion authoredRoot;
    private AuthoredRegion authoredRegion;
    private ModelArtifact stored;
    private ModelRevision baseline;
    private ModelArtifact verified;
    private ModelStructure saved;
    private ModelStructure draft;
    private Path path;
    private ModelFile.Origin origin;
    private Selection selected;
    private NetworkLayout.Node authoredSelection;
    private Direction direction;
    private boolean advancedShape;

    private record Selection(String layer, boolean output) {
        static Selection of(NetworkLayout.Node node) {
            return node.structure() == null ? new Selection(null, node.outputs().isEmpty())
                    : new Selection(node.structure().layer().name(), false);
        }
    }

    SynaptikModel(ModelEditor editor, ModelEditor.Loaded loaded, Map<Integer, ModelEditor.InputFeatures> inputSources) {
        this.editor = editor;
        this.inputSources = Map.copyOf(inputSources);
        stored = loaded.artifact();
        baseline = loaded.revision();
        saved = draft = loaded.definition();
        direction = ModelGraph.direction(draft);
        readOnly = loaded.readOnly();
        var program = stored.program();
        var regions = program.source().map(source -> AuthoredRegion.from(source, draft)).orElse(List.of());
        authoredRoot = regions.isEmpty() ? null : regions.getFirst();
        authoredRegion = authoredRoot;
        if (regions.size() < 2) canvasView = viewport;
        else {
            var selector = new JComboBox<>(regions.toArray(AuthoredRegion[]::new));
            selector.getAccessibleContext().setAccessibleName("Authored region");
            selector.addActionListener(event -> {
                authoredRegion = (AuthoredRegion) selector.getSelectedItem();
                authoredSelection = null;
                refresh();
            });
            var panel = new JPanel(new BorderLayout());
            panel.add(SwingControls.row(new JLabel("Scope"), selector), BorderLayout.NORTH);
            panel.add(viewport, BorderLayout.CENTER);
            canvasView = panel;
        }
        if (editable() && program.training().isEmpty() && program.statefulTraining().isEmpty() && program.evaluation().isEmpty())
            path = editor.source();
        origin = loaded.origin();
        if (authoredRegion == null && !draft.children().isEmpty())
            selected = new Selection(draft.children().getFirst().layer().name(), false);
        viewport.getAccessibleContext().setAccessibleName("Model canvas");
        viewport.getVerticalScrollBar().setUnitIncrement(24);
        viewport.getHorizontalScrollBar().setUnitIncrement(24);
        refresh();
    }

    @Override public JComponent canvas() { return canvasView; }
    @Override public boolean editable() { return readOnly.isEmpty(); }
    @Override public Direction direction() { return direction; }

    @Override public void arrange(Direction next) {
        if (editable()) change(ModelGraph.place(draft, next, Map.of()));
        else {
            direction = next;
            refresh();
        }
    }

    @Override public void showLayerDetails(boolean show) {
        if (viewport.getViewport().getView() instanceof NetworkCanvas canvas) canvas.showLayerDetails(show);
    }

    @Override public CatalogDrag.Target dropTarget(ModelLayerCatalog layer, java.awt.event.MouseEvent event) {
        var canvas = CatalogDrag.canvasAt(viewport, event, NetworkCanvas.class);
        if (canvas == null) return null;
        var point = CatalogDrag.point(canvas, event);
        var inlet = canvas.catalogInletAt(point);
        return new CatalogDrag.Target(inlet != null, () -> canvas.previewCatalogInlet(inlet),
                () -> canvas.previewCatalogInlet(null), () -> placeLayer(canvas, layer, point));
    }

    private void showGraph() {
        try {
            var result = authoredRegion == null ? NetworkLayout.compute(draft, direction)
                    : NetworkLayout.compute(authoredRegion, direction);
            var node = authoredRegion == null
                    ? result.nodes().stream().filter(candidate -> Selection.of(candidate).equals(selected)).findFirst().orElse(null)
                    : selectAuthored(result);
            var position = viewport.getViewport().getViewPosition();
            var oldCanvas = viewport.getViewport().getView();
            var focus = KeyboardFocusManager.getCurrentKeyboardFocusManager().getFocusOwner();
            boolean retainFocus = oldCanvas != null && focus != null && SwingUtilities.isDescendingFrom(focus, oldCanvas);
            var placements = new LinkedHashMap<String, Point>();
            for (var item : result.nodes()) {
                var id = NetworkCanvas.id(item);
                var fixed = ModelGraph.position(draft, id);
                if (fixed != null) placements.put(id, fixed);
            }
            var canvas = new NetworkCanvas(result, node, item -> {
                if (authoredRegion == null) selected = item == null ? null : Selection.of(item);
                else authoredSelection = item;
                showInspector();
            }, placements, editable() ? new NetworkCanvas.Editing(this::connect, this::disconnect,
                    item -> deleteLayer(item.structure().layer().name()), points -> change(ModelGraph.place(draft, direction, points))) : null);
            canvas.showLayerDetails(editor.layerDetails.isSelected());
            viewport.setViewportView(canvas);
            if (authoredRegion != null) authoredSelection = node;
            viewport.getViewport().setViewPosition(position);
            if (retainFocus) canvas.requestFocusInWindow();
        } catch (RuntimeException error) {
            if (authoredRegion != null) {
                authoredSelection = null;
                viewport.setViewportView(null);
            }
            message(error.getMessage());
        }
    }

    private NetworkLayout.Node selectAuthored(NetworkLayout.Result result) {
        if (authoredSelection == null)
            return result.nodes().stream().filter(node -> node.structure() != null).findFirst()
                    .orElse(result.nodes().getFirst());
        String id = NetworkCanvas.id(authoredSelection);
        return result.nodes().stream().filter(node -> NetworkCanvas.id(node).equals(id)).findFirst()
                .orElse(result.nodes().getFirst());
    }

    private void showInspector() {
        editor.parameters.removeAll();
        editor.connections.removeAll();
        if (authoredRegion != null) showAuthoredInspector();
        else if (selected == null || selected.layer() == null) {
            var title = new JLabel(selected != null && selected.output() ? "Model outputs" : "Model inputs");
            WorkbenchTheme.heading(title, 15f);
            editor.parameters.add(SwingControls.row(title));
            if (selected != null && !selected.output() && editable()) showInputShapes();
            else {
                var ports = selected != null && selected.output() ? draft.layer().outputs() : draft.layer().inputs();
                for (int i = 0; i < ports.size(); i++) {
                    editor.parameters.add(SwingControls.row(new JLabel((i + 1) + " · " + descriptor(ports.get(i)))));
                    if (selected != null && selected.output()) showConnection(null, i, ports.get(i));
                    else showInputSource(inputSources.get(i));
                }
            }
        } else {
            var layer = draft.children().stream().filter(child -> child.layer().name().equals(selected.layer())).findFirst().orElse(draft);
            var title = new JLabel(layer.layer().name() + " · " + layer.layer().kind());
            title.putClientProperty("html.disable", true);
            WorkbenchTheme.heading(title, 15f);
            editor.parameters.add(SwingControls.row(title));
            showParameters(layer);
            for (int i = 0; i < layer.layer().inputs().size(); i++) showConnection(selected.layer(), i, layer.layer().inputs().get(i));
            for (int i = 0; i < layer.layer().outputs().size(); i++)
                editor.connections.add(SwingControls.row(new JLabel("Output " + (i + 1) + " · " + descriptor(layer.layer().outputs().get(i)))));
        }
        editor.parameters.revalidate();
        editor.parameters.repaint();
        editor.connections.revalidate();
        editor.connections.repaint();
    }

    private void showAuthoredInspector() {
        if (authoredSelection == null || !(viewport.getViewport().getView() instanceof NetworkCanvas canvas)) return;
        var node = authoredSelection;
        var use = node.structure();
        boolean input = use == null && node.title().equals("Input");
        boolean output = use == null && node.title().equals("Output");
        var title = new JLabel(input ? "Model inputs" : output ? "Model outputs"
                : use == null ? node.title() : use.layer().name() + " · " + node.kind());
        title.putClientProperty("html.disable", true);
        WorkbenchTheme.heading(title, 15f);
        editor.parameters.add(SwingControls.row(title));
        if (use != null) {
            String id = use.useId().orElseThrow().toString();
            var value = new JTextField(id, id.length());
            value.setEditable(false);
            value.setFont(new Font(Font.MONOSPACED, Font.PLAIN, 10));
            value.setToolTipText(id);
            value.getAccessibleContext().setAccessibleName("Use ID");
            var label = new JLabel("Use ID");
            label.setLabelFor(value);
            editor.parameters.add(SwingControls.row(label));
            editor.parameters.add(SwingControls.row(value));
            showParameters(use);
        }
        if (input) {
            for (int i = 0; i < node.outputs().size(); i++) {
                editor.parameters.add(SwingControls.row(authoredLabel(authoredRegion.inputNames().get(i)
                        + " · " + descriptor(node.outputs().get(i)))));
                if (authoredRegion == authoredRoot) showInputSource(inputSources.get(i));
            }
        }
        for (int i = 0; i < node.inputs().size(); i++) {
            String name = output ? authoredRegion.outputNames().get(i) : "Input " + (i + 1);
            if (use != null && use.layer().kind().equalsIgnoreCase("gather") && i < 2)
                name = i == 0 ? "Data" : "Indices";
            var from = canvas.sourceOf(node, i);
            editor.connections.add(SwingControls.row(authoredLabel(name + " · " + descriptor(node.inputs().get(i)))));
            if (from != null) {
                String origin = from.node().structure() == null && from.node().title().equals("Input")
                        ? authoredRegion.inputNames().get(from.index()) : from.node().name();
                if (!from.node().title().equals("Input") && from.node().outputs().size() > 1)
                    origin += " · Output " + (from.index() + 1);
                var label = authoredLabel("← " + origin);
                label.setToolTipText("← " + origin);
                editor.connections.add(SwingControls.row(label));
            }
        }
        if (!input) {
            for (int i = 0; i < node.outputs().size(); i++)
                editor.connections.add(SwingControls.row(new JLabel("Output " + (i + 1) + " · " + descriptor(node.outputs().get(i)))));
        }
    }

    private static JLabel authoredLabel(String text) {
        var label = new JLabel(text);
        label.putClientProperty("html.disable", true);
        return label;
    }

    private record InputEdit(Shape shape, FeatureBinding binding) {}

    private void showInputShapes() {
        var ports = draft.layer().inputs();
        var edits = new ArrayList<Supplier<InputEdit>>();
        var bindingSummary = ModelFile.inputBinding(stored);
        if (!bindingSummary.isBlank() && ports.equals(saved.layer().inputs())) {
            var label = new JLabel("Bound in Train · " + bindingSummary);
            label.putClientProperty("html.disable", true);
            editor.parameters.add(SwingControls.row(label));
        }
        if (ports.stream().anyMatch(port -> hasFeatureAxis(port.shape()))) {
            var advanced = new JCheckBox("Advanced shape", advancedShape);
            advanced.addActionListener(event -> {
                advancedShape = advanced.isSelected();
                showInspector();
            });
            editor.parameters.add(SwingControls.row(advanced));
        }
        for (int i = 0; i < ports.size(); i++) {
            if (i > 0) editor.parameters.add(javax.swing.Box.createVerticalStrut(8));
            var port = ports.get(i);
            var shape = port.shape();
            var binding = hasFeatureAxis(shape) ? ModelGraph.featureBinding(draft, i) : null;
            var title = new JLabel("Input " + (i + 1) + " · " + stored.program().inputNames().get(i) + " · " + port.dataType());
            title.putClientProperty("html.disable", true);
            WorkbenchTheme.heading(title, 13f);
            editor.parameters.add(SwingControls.row(title));
            String reference = "in:" + i;
            var consumers = draft.children().stream().filter(child -> child.attributes().entrySet().stream()
                    .anyMatch(entry -> entry.getKey().startsWith("input/") && entry.getValue().equals(reference)))
                    .map(child -> child.layer().name()).toList();
            if (consumers.size() == 1) editor.parameters.add(SwingControls.row(new JLabel("Feeds " + consumers.getFirst())));
            var source = inputSources.get(i);
            showInputSource(source);
            if (!advancedShape && hasFeatureAxis(shape)) {
                edits.add(featureAxes(shape, binding, source, ports.size() == 1 ? "features" : "features" + (i + 1)));
                continue;
            }
            var field = new JTextField(shapeText(shape), 14);
            field.setEnabled(shape.isRanked() && shape.dimensions().stream().allMatch(dimension ->
                    dimension.isStatic() || dimension.dynamicSymbol().filter(SynaptikModel::axisName).isPresent()));
            field.setToolTipText("Enter extents using spaces or commas, e.g. batch 16. Use scalar for rank zero.");
            var label = new JLabel("Input " + (i + 1) + " shape");
            label.setLabelFor(field);
            field.getAccessibleContext().setAccessibleName(label.getText());
            editor.parameters.add(SwingControls.row(label));
            editor.parameters.add(SwingControls.row(field));
            edits.add(() -> {
                var edited = !field.isEnabled() || field.getText().strip().equals(shapeText(shape)) ? shape : parseInputShape(field.getText());
                return new InputEdit(edited, edited.equals(shape) ? binding : null);
            });
        }
        editor.parameters.add(SwingControls.row(SwingControls.button("Apply input shapes", () -> {
            try {
                var values = edits.stream().map(Supplier::get).toList();
                var bindings = new LinkedHashMap<String, Long>();
                for (var edit : values) {
                    if (edit.binding() == null || edit.binding().symbol().isEmpty()) continue;
                    var symbol = edit.binding().symbol();
                    long extent = edit.shape().dimension(-1).staticSize().orElseThrow();
                    var previous = bindings.putIfAbsent(symbol, extent);
                    if (previous != null && previous != extent)
                        throw new IllegalArgumentException("Use one value for feature symbol " + symbol + ".");
                }
                for (var edit : values) {
                    if (!edit.shape().isRanked()) continue;
                    for (var axis : edit.shape().dimensions())
                        if (axis.dynamicSymbol().filter(bindings::containsKey).isPresent())
                            throw new IllegalArgumentException("Use a different name for the feature and dynamic axis symbols.");
                }
                var edited = ModelGraph.inputShapes(draft, values.stream().map(InputEdit::shape).toList());
                for (int i = 0; i < values.size(); i++) edited = ModelGraph.bindFeatures(edited, i, values.get(i).binding());
                change(edited);
            } catch (IllegalArgumentException error) { message(error.getMessage()); }
        })));
    }

    private static boolean hasFeatureAxis(Shape shape) {
        return shape.isRanked() && shape.rank() >= 2 && shape.dimension(-1).isStatic()
                && shape.dimensions().stream().allMatch(axis -> axis.isStatic() || axis.dynamicSymbol().filter(SynaptikModel::axisName).isPresent());
    }

    private void showInputSource(ModelEditor.InputFeatures source) {
        if (source == null) return;
        var origin = new JLabel("Source · " + source.source());
        origin.putClientProperty("html.disable", true);
        editor.parameters.add(SwingControls.row(origin));
        if (source.shape() != null)
            editor.parameters.add(SwingControls.row(new JLabel("Workflow shape  [" + shapeText(source.shape()).replace(" ", ", ") + "]")));
    }

    private Supplier<InputEdit> featureAxes(Shape shape, FeatureBinding savedBinding, ModelEditor.InputFeatures source, String defaultSymbol) {
        var batchAxis = shape.dimension(0);
        int last = shape.rank() - 1;
        long currentWidth = shape.dimension(last).staticSize().orElseThrow();
        var observedShape = source == null ? null : source.shape();
        var observed = observedShape == null || !observedShape.isRanked() || observedShape.rank() != shape.rank()
                ? java.util.OptionalLong.empty() : observedShape.dimension(last).staticSize();
        var batchMode = new JComboBox<>(new String[]{"Dynamic", "Fixed"});
        batchMode.setSelectedIndex(batchAxis.isStatic() ? 1 : 0);
        var batchSize = new JTextField(Long.toString(batchAxis.staticSize().orElse(1)), 5);
        var batchRow = fieldRow("Batch size", batchMode, batchSize);
        editor.parameters.add(batchRow);
        var middle = new ArrayList<JTextField>();
        for (int i = 1; i < last; i++) {
            var axis = shape.dimension(i);
            var field = new JTextField(axis.dynamicSymbol().orElseGet(() -> Long.toString(axis.staticSize().orElseThrow())), 7);
            middle.add(field);
            editor.parameters.add(fieldRow("Axis " + (i + 1), field));
        }

        boolean allowWorkflow = source != null || savedBinding != null && savedBinding.kind() == FeatureKind.WORKFLOW;
        var choices = allowWorkflow ? FeatureKind.values() : new FeatureKind[]{FeatureKind.FIXED, FeatureKind.SYMBOLIC};
        var mode = new JComboBox<>(choices);
        mode.setSelectedItem(savedBinding != null ? savedBinding.kind() : observed.isEmpty() ? FeatureKind.FIXED : FeatureKind.WORKFLOW);
        editor.parameters.add(fieldRow("Features", mode));
        var symbol = new JTextField(savedBinding == null || savedBinding.symbol().isEmpty() ? defaultSymbol : savedBinding.symbol(), 11);
        var symbolRow = fieldRow("Symbol", symbol);
        var value = new JTextField(Long.toString(currentWidth), 7);
        var valueRow = fieldRow("Feature count", value);
        var derived = new JLabel();
        var derivedRow = SwingControls.row(new JLabel("Derived value"), derived);
        var origin = new JLabel();
        origin.putClientProperty("html.disable", true);
        var originRow = SwingControls.row(new JLabel("Source"), origin);
        var symbolic = new JLabel();
        symbolic.putClientProperty("html.disable", true);
        var symbolicRow = SwingControls.row(symbolic);
        var impact = new JLabel();
        WorkbenchTheme.style(impact, theme -> impact.setForeground(theme.muted));
        editor.parameters.add(symbolRow);
        editor.parameters.add(valueRow);
        editor.parameters.add(derivedRow);
        editor.parameters.add(originRow);
        editor.parameters.add(SwingControls.row(new JLabel("Current input shape  [" + shapeText(shape).replace(" ", ", ") + "]")));
        editor.parameters.add(symbolicRow);
        editor.parameters.add(SwingControls.row(impact));
        batchSize.getAccessibleContext().setAccessibleName("Fixed batch size");
        Runnable refreshSymbolicShape = () -> {
            boolean symbolicFeatures = mode.getSelectedItem() != FeatureKind.FIXED;
            boolean dynamicBatch = batchMode.getSelectedIndex() == 0;
            symbolicRow.setVisible(symbolicFeatures || dynamicBatch || middle.stream().anyMatch(field -> axisName(field.getText().strip())));
            var axes = new ArrayList<String>();
            axes.add(dynamicBatch ? batchAxis.dynamicSymbol().orElse("batch") : batchSize.getText().strip());
            middle.forEach(field -> axes.add(field.getText().strip()));
            axes.add((symbolicFeatures ? symbol : value).getText().strip());
            symbolic.setText("Symbolic shape  [" + String.join(", ", axes) + "]");
        };
        var axisFields = new ArrayList<>(middle);
        axisFields.addAll(List.of(batchSize, value, symbol));
        for (var field : axisFields) field.getDocument().addDocumentListener(new DocumentListener() {
            @Override public void insertUpdate(DocumentEvent event) { refreshSymbolicShape.run(); }
            @Override public void removeUpdate(DocumentEvent event) { refreshSymbolicShape.run(); }
            @Override public void changedUpdate(DocumentEvent event) { refreshSymbolicShape.run(); }
        });
        Runnable refreshControls = () -> {
            var selected = (FeatureKind) mode.getSelectedItem();
            boolean fromWorkflow = selected == FeatureKind.WORKFLOW;
            batchSize.setVisible(batchMode.getSelectedIndex() == 1);
            symbolRow.setVisible(selected != FeatureKind.FIXED);
            valueRow.setVisible(!fromWorkflow);
            derivedRow.setVisible(fromWorkflow);
            originRow.setVisible(selected == FeatureKind.SYMBOLIC || fromWorkflow && source == null);
            derived.setText(observed.isPresent() ? Long.toString(observed.getAsLong())
                    : savedBinding != null && savedBinding.kind() == FeatureKind.WORKFLOW ? currentWidth + " (last applied)" : "—");
            origin.setText(fromWorkflow ? (source == null ? "Workflow (unavailable here)" : source.source()) : "Manual binding");
            impact.setText(fromWorkflow && observed.isEmpty() ? "A matching workflow shape is needed."
                    : fromWorkflow && observed.orElse(currentWidth) != currentWidth ? "Applying may reinitialize weights."
                    : " ");
            refreshSymbolicShape.run();
            editor.parameters.revalidate();
        };
        batchMode.addActionListener(event -> refreshControls.run());
        mode.addActionListener(event -> refreshControls.run());
        refreshControls.run();
        return () -> {
            var selected = (FeatureKind) mode.getSelectedItem();
            String name = selected == FeatureKind.FIXED ? "" : symbol.getText().strip();
            if (selected != FeatureKind.FIXED && !axisName(name)) throw new IllegalArgumentException("Enter a valid feature symbol.");
            long width;
            if (selected != FeatureKind.WORKFLOW) width = extent(value.getText(), "Features");
            else if (observed.isPresent()) width = observed.getAsLong();
            else if (savedBinding != null && savedBinding.kind() == FeatureKind.WORKFLOW) width = currentWidth;
            else throw new IllegalArgumentException("Run the workflow to derive the feature count.");
            Dimension batch = batchMode.getSelectedIndex() == 0 ? new DynamicDimension(batchAxis.dynamicSymbol().orElse("batch"))
                    : new StaticDimension(extent(batchSize.getText(), "Batch size"));
            var axes = shape.dimensions().toArray(Dimension[]::new);
            axes[0] = batch;
            for (int i = 1; i < last; i++) axes[i] = parseAxis(middle.get(i - 1).getText().strip());
            axes[last] = new StaticDimension(width);
            var binding = selected == FeatureKind.FIXED && savedBinding == null && observed.isEmpty() && width == currentWidth
                    ? null : new FeatureBinding(selected, name);
            return new InputEdit(Shape.ofDimensions(axes), binding);
        };
    }

    private static JPanel fieldRow(String name, JComponent field, JComponent... extras) {
        var label = new JLabel(name);
        label.setLabelFor(field);
        field.getAccessibleContext().setAccessibleName(name);
        var controls = new JComponent[extras.length + 2];
        controls[0] = label;
        controls[1] = field;
        System.arraycopy(extras, 0, controls, 2, extras.length);
        return SwingControls.row(controls);
    }

    private static long extent(String text, String label) {
        try {
            long value = Long.parseLong(text.strip());
            if (value >= 0) return value;
        } catch (NumberFormatException ignored) {}
        throw new IllegalArgumentException(label + " must be a non-negative integer.");
    }

    private static String shapeText(Shape shape) {
        if (!shape.isRanked()) return shape.toString();
        if (shape.rank() == 0) return "scalar";
        return shape.dimensions().stream().map(axis -> axis instanceof StaticDimension extent ? Long.toString(extent.size())
                : axis.dynamicSymbol().orElseGet(axis::toString)).collect(java.util.stream.Collectors.joining(" "));
    }

    private static Shape parseInputShape(String text) {
        var value = text.strip();
        if (value.equals("scalar")) return Shape.of();
        Dimension[] dimensions = Arrays.stream(value.split("[ ,]+")).map(SynaptikModel::parseAxis).toArray(Dimension[]::new);
        if (dimensions.length == 0) throw new IllegalArgumentException("Enter a shape or scalar.");
        return Shape.ofDimensions(dimensions);
    }

    private static Dimension parseAxis(String axis) {
        if (axis.matches("[0-9]+")) return new StaticDimension(Long.parseLong(axis));
        if (axisName(axis)) return new DynamicDimension(axis);
        throw new IllegalArgumentException("Enter non-negative extents or named axes, e.g. batch 16.");
    }

    private static boolean axisName(String name) { return name.matches("[\\p{L}_][\\p{L}\\p{N}_.-]*"); }

    private void showParameters(ModelStructure layer) {
        var fields = new LinkedHashMap<String, Supplier<String>>();
        new TreeMap<>(layer.attributes()).forEach((key, value) -> {
            if (key.contains("/") || key.startsWith("studio.") || INTERNAL.contains(key)) return;
            var label = new JLabel(label(key));
            JComponent field;
            if (value.equals("true") || value.equals("false")) {
                var check = new JCheckBox();
                check.setSelected(Boolean.parseBoolean(value));
                fields.put(key, () -> Boolean.toString(check.isSelected()));
                field = check;
            } else {
                var text = new JTextField(value, 12);
                fields.put(key, () -> text.getText().strip());
                field = text;
            }
            field.setEnabled(editable());
            label.setLabelFor(field);
            field.getAccessibleContext().setAccessibleName(label.getText());
            editor.parameters.add(SwingControls.row(label));
            editor.parameters.add(SwingControls.row(field));
        });
        if (!fields.isEmpty() && editable()) editor.parameters.add(SwingControls.row(SwingControls.button("Apply parameters", () -> {
            var values = new LinkedHashMap<String, String>();
            fields.forEach((key, value) -> values.put(key, value.get()));
            change(ModelGraph.parameters(draft, layer.layer().name(), values));
        })));
        if (editable()) editor.parameters.add(SwingControls.row(SwingControls.button("Delete layer", () -> deleteLayer(layer.layer().name()))));
    }

    private void showConnection(String layer, int index, TensorDescriptor input) {
        var name = (layer == null ? "Model output " : "Input ") + (index + 1);
        var label = new JLabel(name + " · " + descriptor(input));
        editor.connections.add(SwingControls.row(label));
        if (!editable()) return;
        var sources = new ArrayList<ModelGraph.Source>();
        sources.add(new ModelGraph.Source(null, "Unconnected", null));
        var incoming = ModelGraph.input(draft, layer, index);
        String prefix = layer == null ? null : ":" + layer;
        for (var source : ModelGraph.sources(draft)) {
            if (source.reference().equals(incoming) || ((layer == null || source.descriptor().dataType() == input.dataType())
                    && (prefix == null || !source.reference().endsWith(prefix)))) sources.add(source);
        }
        var choices = new JComboBox<>(sources.toArray(ModelGraph.Source[]::new));
        choices.setSelectedItem(sources.stream().filter(source -> java.util.Objects.equals(source.reference(), incoming)).findFirst().orElse(sources.getFirst()));
        choices.getAccessibleContext().setAccessibleName(name + " source");
        choices.setPrototypeDisplayValue(new ModelGraph.Source(null, "Layer output · many features", null));
        label.setLabelFor(choices);
        choices.addActionListener(event -> {
            var source = (ModelGraph.Source) choices.getSelectedItem();
            if (source != null) connect(layer, index, source.reference());
        });
        editor.connections.add(SwingControls.row(choices));
    }

    private void connect(NetworkCanvas.Port from, NetworkCanvas.Port into) {
        var destination = Selection.of(into.node());
        selected = destination;
        editor.inspector.setSelectedComponent(editor.inspector.getComponentAt(1));
        connect(destination.layer(), into.index(), ModelGraph.output(Selection.of(from.node()).layer(), from.index()));
    }

    private void connect(String layer, int index, String source) {
        try { changeLayout(ModelGraph.connect(draft, layer, index, source)); }
        catch (IllegalArgumentException error) { showInspector(); message(error.getMessage()); }
    }

    private void disconnect(NetworkCanvas.Port port) {
        connect(Selection.of(port.node()).layer(), port.index(), null);
    }

    private void deleteLayer(String layer) {
        selected = null;
        changeLayout(ModelGraph.remove(draft, layer));
    }

    private void changeLayout(ModelStructure next) {
        if (next.equals(draft)) return;
        if (viewport.getViewport().getView() instanceof NetworkCanvas canvas) {
            var positions = canvas.placements();
            var layers = next.children().stream().map(child -> "layer/" + child.layer().name()).collect(java.util.stream.Collectors.toSet());
            positions.keySet().removeIf(id -> id.startsWith("layer/") && !layers.contains(id));
            next = ModelGraph.place(next, direction, positions);
        }
        change(next);
    }

    @Override public void addLayer(ModelLayerCatalog layer) {
        if (editable() && layer != null && viewport.getViewport().getView() instanceof NetworkCanvas canvas)
            placeLayer(canvas, layer, null);
    }

    boolean placeLayer(NetworkCanvas canvas, ModelLayerCatalog layer, Point drop) {
        if (!editable()) return false;
        try {
            var inlet = drop == null ? null : canvas.catalogInletAt(drop);
            var preferred = selected != null && selected.layer() != null
                    ? ModelGraph.layer(draft, selected.layer()).layer().outputs() : draft.layer().inputs();
            var result = inlet == null ? ModelGraph.add(draft, layer, preferred.getFirst())
                    : ModelGraph.insert(draft, Selection.of(inlet.node()).layer(), inlet.index(), layer);
            var positions = canvas.placements();
            Point location = drop == null ? canvas.freePosition() : NetworkCanvas.bounded(drop);
            if (inlet != null) location = canvas.insertionPosition(location);
            positions.put("layer/" + result.layer(), location);
            selected = new Selection(result.layer(), false);
            editor.inspector.setSelectedIndex(0);
            change(ModelGraph.place(result.definition(), direction, positions));
            if (viewport.getViewport().getView() instanceof NetworkCanvas updated) updated.requestFocusInWindow();
            return true;
        } catch (IllegalArgumentException | IllegalStateException error) {
            message(error.getMessage());
            return false;
        }
    }

    private void change(ModelStructure next) {
        if (!editable() || next.equals(draft)) return;
        var before = draft;
        restore(next);
        var after = draft;
        editor.history.addEdit(new AbstractUndoableEdit() {
            @Override public void undo() { super.undo(); restore(before); }
            @Override public void redo() { super.redo(); restore(after); }
        });
        editor.updateControls();
    }

    private void restore(ModelStructure next) {
        draft = next;
        direction = ModelGraph.direction(draft);
        if (selected != null && selected.layer() != null
                && draft.children().stream().noneMatch(layer -> layer.layer().name().equals(selected.layer()))) selected = null;
        refresh();
        editor.modelChanged();
    }

    private void refresh() {
        verified = null;
        if (!editable()) message(readOnly + " · Save As creates a .synmodel copy.");
        else if (!needsSave()) message("Ready");
        else if (ModelGraph.sameDeclaration(draft, saved)) {
            var program = stored.program();
            var layout = ModelGraph.withLayout(program.structure().orElseThrow(), draft);
            var described = new ModelProgram(program.tensorInference(), program.training(), program.dimensions(),
                    program.evaluation(), Optional.of(layout), program.portNames(), program.metadata(), program.inputDefaults(),
                    program.annotations(), program.structuredInference(), program.statefulTraining());
            verified = new ModelArtifact(described, stored.state(), stored.storedValues(), stored.runSection());
            message("Model valid · layout changed");
        } else {
            try {
                var built = baseline.withDefinition(draft).build(true);
                verified = built.artifact();
                draft = verified.program().structure().orElseThrow();
                message("Model valid · " + built.retained().size() + " state entries retained · " + built.initialized().size() + " initialized");
            } catch (IllegalArgumentException | IllegalStateException error) { message(error.getMessage()); }
        }
        showGraph();
        showInspector();
    }

    private void message(String text) { editor.status.setText(text); editor.status.setCaretPosition(0); }

    private static String label(String key) { return Character.toUpperCase(key.charAt(0)) + key.substring(1).replaceAll("([a-z])([A-Z])", "$1 $2").toLowerCase(java.util.Locale.ROOT); }
    private static String descriptor(TensorDescriptor port) { return port.dataType() + " " + port.shape(); }

    @Override public Path path() { return path; }
    @Override public boolean needsSave() { return !draft.equals(saved); }

    @Override public void save(Path target) throws IOException {
        if (needsSave() && verified == null) throw new IOException("Resolve the model validation error before saving. " + editor.status.getText());
        var artifact = needsSave() ? verified : stored;
        if (!draft.layer().inputs().equals(saved.layer().inputs()) && !ModelFile.inputBinding(artifact).isBlank())
            artifact = ModelFile.withInputBinding(artifact, "");
        var destination = ModelFile.documentPath(target);
        artifact = ModelFile.forSaveAs(artifact, origin, destination);
        var version = ModelFile.publish(path == null ? editor.source() : path, origin.version(), destination, artifact);
        origin = new ModelFile.Origin(destination, version);
        if (editable() && artifact != stored) baseline = ModelRevision.open(artifact);
        stored = artifact;
        path = target;
        saved = draft;
        editor.modelChanged();
    }
}
