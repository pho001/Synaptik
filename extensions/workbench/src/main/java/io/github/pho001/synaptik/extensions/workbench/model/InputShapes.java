package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.extensions.workbench.ui.SwingControls;
import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.OptionalLong;
import java.util.function.Supplier;
import java.util.stream.Collectors;
import javax.swing.JComboBox;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JTextField;
import javax.swing.event.DocumentEvent;
import javax.swing.event.DocumentListener;

final class InputShapes {
    private static final String FEATURES = "workbench.features/";

    private InputShapes() {}

    enum FeatureKind {
        FIXED("Fixed value"), SYMBOLIC("Symbolic"), WORKFLOW("From workflow");

        private final String label;

        FeatureKind(String label) { this.label = label; }
        @Override public String toString() { return label; }
    }

    record FeatureBinding(FeatureKind kind, String symbol) {}

    record InputEdit(Shape shape, FeatureBinding binding) {}

    static FeatureBinding featureBinding(Map<String, String> properties, int index) {
        var stored = properties.get(FEATURES + index);
        if (stored == null) return null;
        var parts = stored.split(" ", 2);
        try { return new FeatureBinding(FeatureKind.valueOf(parts[0]), parts.length == 1 ? "" : parts[1]); }
        catch (IllegalArgumentException ignored) { return null; }
    }

    static void bindFeatures(Map<String, String> properties, int index, FeatureBinding binding) {
        if (binding == null) properties.remove(FEATURES + index);
        else properties.put(FEATURES + index, binding.kind().name()
                + (binding.symbol().isBlank() ? "" : " " + binding.symbol()));
    }

    static void validateBindings(List<InputEdit> values) {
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
    }

    static boolean hasFeatureAxis(Shape shape) {
        return shape.isRanked() && shape.rank() >= 2 && shape.dimension(-1).isStatic();
    }

    static Supplier<InputEdit> featureAxes(JPanel parameters, Shape shape, FeatureBinding savedBinding,
                                          ModelEditor.InputFeatures source, String defaultSymbol) {
        var batchAxis = shape.dimension(0);
        int last = shape.rank() - 1;
        long currentWidth = shape.dimension(last).staticSize().orElseThrow();
        var observed = InputShapes.workflowWidth(shape, source == null ? null : source.shape());
        var batchMode = new JComboBox<>(new String[]{"Dynamic", "Fixed"});
        batchMode.setSelectedIndex(batchAxis.isStatic() ? 1 : 0);
        var batchSize = new JTextField(Long.toString(batchAxis.staticSize().orElse(1)), 5);
        var batchRow = fieldRow("Batch size", batchMode, batchSize);
        parameters.add(batchRow);
        var middle = new ArrayList<JTextField>();
        for (int i = 1; i < last; i++) {
            var axis = shape.dimension(i);
            var field = new JTextField(axisText(axis), 7);
            field.setEnabled(canEdit(axis));
            middle.add(field);
            parameters.add(fieldRow("Axis " + (i + 1), field));
        }

        boolean allowWorkflow = source != null || savedBinding != null && savedBinding.kind() == FeatureKind.WORKFLOW;
        var choices = allowWorkflow ? FeatureKind.values() : new FeatureKind[]{FeatureKind.FIXED, FeatureKind.SYMBOLIC};
        var mode = new JComboBox<>(choices);
        // Show a matching workflow binding by default, but require an explicit choice to resize features.
        var defaultMode = observed.orElse(-1) == currentWidth ? FeatureKind.WORKFLOW : FeatureKind.FIXED;
        mode.setSelectedItem(savedBinding == null ? defaultMode : savedBinding.kind());
        parameters.add(fieldRow("Features", mode));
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
        parameters.add(symbolRow);
        parameters.add(valueRow);
        parameters.add(derivedRow);
        parameters.add(originRow);
        parameters.add(SwingControls.row(new JLabel("Current input shape  " + InputShapes.describe(shape))));
        parameters.add(symbolicRow);
        parameters.add(SwingControls.row(impact));
        batchSize.getAccessibleContext().setAccessibleName("Fixed batch size");
        var dynamicBatchText = batchAxis.isStatic() ? "batch" : axisText(batchAxis);
        Runnable refreshSymbolicShape = () -> {
            boolean symbolicFeatures = mode.getSelectedItem() != FeatureKind.FIXED;
            boolean dynamicBatch = batchMode.getSelectedIndex() == 0;
            symbolicRow.setVisible(symbolicFeatures || dynamicBatch || middle.stream().anyMatch(field -> InputShapes.axisName(field.getText().strip())));
            var axes = new ArrayList<String>();
            axes.add(dynamicBatch ? dynamicBatchText : batchSize.getText().strip());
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
            parameters.revalidate();
        };
        batchMode.addActionListener(event -> refreshControls.run());
        mode.addActionListener(event -> refreshControls.run());
        refreshControls.run();
        return () -> {
            var selected = (FeatureKind) mode.getSelectedItem();
            String name = selected == FeatureKind.FIXED ? "" : symbol.getText().strip();
            if (selected != FeatureKind.FIXED && !InputShapes.axisName(name)) throw new IllegalArgumentException("Enter a valid feature symbol.");
            long width;
            if (selected != FeatureKind.WORKFLOW) width = InputShapes.extent(value.getText(), "Features");
            else if (observed.isPresent()) width = observed.getAsLong();
            else if (savedBinding != null && savedBinding.kind() == FeatureKind.WORKFLOW) width = currentWidth;
            else throw new IllegalArgumentException("Run the workflow to derive the feature count.");
            Dimension batch = batchMode.getSelectedIndex() == 0
                    ? (batchAxis.isStatic() ? new DynamicDimension("batch") : batchAxis)
                    : new StaticDimension(InputShapes.extent(batchSize.getText(), "Batch size"));
            Dimension[] axes = null;
            if (!batch.equals(batchAxis) || width != currentWidth) {
                axes = shape.dimensions().toArray(Dimension[]::new);
                axes[0] = batch;
                axes[last] = new StaticDimension(width);
            }
            for (int i = 1; i < last; i++) {
                var field = middle.get(i - 1);
                if (!field.isEnabled()) continue;
                var text = field.getText().strip();
                var current = shape.dimension(i);
                if (text.equals(axisText(current))) continue;
                var axis = InputShapes.parseAxis(text);
                if (!axis.equals(current)) {
                    if (axes == null) axes = shape.dimensions().toArray(Dimension[]::new);
                    axes[i] = axis;
                }
            }
            var binding = selected == FeatureKind.FIXED && savedBinding == null && observed.isEmpty() && width == currentWidth
                    ? null : new FeatureBinding(selected, name);
            return new InputEdit(axes == null ? shape : Shape.ofDimensions(axes), binding);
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

    static boolean canEdit(Shape shape) {
        return shape.isRanked() && shape.dimensions().stream().allMatch(InputShapes::canEdit);
    }

    private static boolean canEdit(Dimension axis) {
        return axis.isStatic() || axis.dynamicSymbol().filter(InputShapes::axisName).isPresent();
    }

    static OptionalLong workflowWidth(Shape input, Shape observed) {
        return observed == null || !observed.isRanked() || observed.rank() != input.rank()
                ? OptionalLong.empty() : observed.dimension(-1).staticSize();
    }

    static String describe(Shape shape) { return "[" + shapeText(shape, ", ") + "]"; }

    static String shapeText(Shape shape) { return shapeText(shape, " "); }

    private static String shapeText(Shape shape, String delimiter) {
        if (!shape.isRanked()) return shape.toString();
        if (shape.rank() == 0) return "scalar";
        return shape.dimensions().stream().map(InputShapes::axisText).collect(Collectors.joining(delimiter));
    }

    private static String axisText(Dimension axis) {
        return axis instanceof StaticDimension extent ? Long.toString(extent.size())
                : axis.dynamicSymbol().orElseGet(axis::toString);
    }

    static Shape parseInputShape(String text) {
        var value = text.strip();
        if (value.equals("scalar")) return Shape.scalar();
        Dimension[] dimensions = Arrays.stream(value.split("[ ,]+")).map(InputShapes::parseAxis).toArray(Dimension[]::new);
        if (dimensions.length == 0) throw new IllegalArgumentException("Enter a shape or scalar.");
        return Shape.ofDimensions(dimensions);
    }

    static Dimension parseAxis(String axis) {
        if (axis.matches("[0-9]+")) return new StaticDimension(Long.parseLong(axis));
        if (axisName(axis)) return new DynamicDimension(axis);
        throw new IllegalArgumentException("Enter non-negative extents or named axes, e.g. batch 16.");
    }

    static boolean axisName(String name) { return name.matches("[\\p{L}_][\\p{L}\\p{N}_.-]*"); }

    static long extent(String text, String label) {
        try {
            long value = Long.parseLong(text.strip());
            if (value >= 0) return value;
        } catch (NumberFormatException ignored) {}
        throw new IllegalArgumentException(label + " must be a non-negative integer.");
    }
}
