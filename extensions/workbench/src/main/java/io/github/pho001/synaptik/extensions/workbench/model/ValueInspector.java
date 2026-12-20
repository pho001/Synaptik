package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E4M3Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E5M2Bits;
import java.awt.BorderLayout;
import java.lang.foreign.MemorySegment;
import java.nio.ByteOrder;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.function.IntFunction;
import javax.swing.DefaultComboBoxModel;
import javax.swing.JButton;
import javax.swing.JCheckBox;
import javax.swing.JComboBox;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTextArea;

import static java.lang.foreign.ValueLayout.*;

/** Reads a small prefix of the current immutable state directly on selection. */
final class ValueInspector {
    private static final int LIMIT = 16;
    final JPanel view = new JPanel(new BorderLayout());
    private final JComboBox<String> slots = new JComboBox<>();
    private final JTextArea preview = new JTextArea();
    private final JCheckBox buffers = new JCheckBox("Show buffers and constants", true);
    private final JCheckBox uses = new JCheckBox("Show uses");
    private final JCheckBox trainable = new JCheckBox("Trainable", true);
    private final JButton convert = new JButton("Convert to parameter");
    private final JPanel conversion = new JPanel();
    private java.util.Set<String> eligible = java.util.Set.of();
    private AuthoredModel editing;
    private String selected;
    private ModelArtifact model;

    ValueInspector() {
        var controls = new JPanel(new BorderLayout());
        controls.add(buffers, BorderLayout.NORTH);
        controls.add(slots, BorderLayout.CENTER);
        controls.add(uses, BorderLayout.SOUTH);
        slots.setRenderer(AuthoredModel.literalLabels());
        slots.getAccessibleContext().setAccessibleName("State slot");
        preview.getAccessibleContext().setAccessibleName("Value preview");
        preview.setEditable(false);
        preview.setLineWrap(true);
        view.add(controls, BorderLayout.NORTH);
        conversion.add(trainable);
        conversion.add(convert);
        convert.addActionListener(event -> editing.convertParameter((String) slots.getSelectedItem(), trainable.isSelected()));
        view.add(conversion, BorderLayout.SOUTH);
        view.add(new JScrollPane(preview), BorderLayout.CENTER);
        buffers.addActionListener(event -> populate());
        uses.addActionListener(event -> refresh());
        slots.addActionListener(event -> {
            selected = (String) slots.getSelectedItem();
            refresh();
        });
    }

    void show(ModelArtifact artifact, AuthoredModel editing) {
        this.editing = editing;
        eligible = editing == null ? java.util.Set.of() : editing.convertibleBuffers();
        if (model == artifact) {
            refresh();
            return;
        }
        model = artifact;
        populate();
    }

    private void populate() {
        var names = new ArrayList<String>();
        for (var entry : model.state().schema().entries())
            if (buffers.isSelected() || entry.role() != StateRole.BUFFER) names.add(entry.name());
        if (buffers.isSelected()) names.addAll(model.storedValues().keySet());
        var choices = new DefaultComboBoxModel<>(names.toArray(String[]::new));
        if (names.contains(selected)) choices.setSelectedItem(selected);
        slots.setModel(choices);
        if (buffers.isSelected()) selected = (String) choices.getSelectedItem();
        refresh();
    }

    private void refresh() {
        String name = (String) slots.getSelectedItem();
        conversion.setVisible(name != null && eligible.contains(name));
        if (name == null) {
            preview.setText("No visible values");
            return;
        }
        var text = new StringBuilder();
        var stored = model.storedValues().get(name);
        if (stored != null) text.append(stored(stored));
        else {
            var entry = model.state().schema().entry(name);
            text.append(entry.role()).append(" · ").append(dense(entry.descriptor(), model.state().data(name)));
        }
        if (uses.isSelected()) model.program().source().ifPresent(source -> {
            var pending = new ArrayDeque<ModelStructure>();
            pending.add(source.structure());
            while (!pending.isEmpty()) {
                var use = pending.remove();
                for (var role : use.stateUses()) if (role.slot().equals(name))
                    text.append("\n").append(use.layer().name()).append(" · ").append(role.role());
                pending.addAll(use.children());
            }
        });
        preview.setText(text.toString());
        preview.setCaretPosition(0);
    }

    static String scalar(TensorDescriptor type, MemorySegment data) {
        return lane(type, data, 0, ByteOrder.nativeOrder());
    }

    static String dense(TensorDescriptor type, MemorySegment data) {
        return type + "\n" + prefix(type.shape().elementCount(), i -> lane(type, data, i, ByteOrder.nativeOrder()));
    }

    static String stored(StoredValue value) {
        if (value instanceof StoredValue.Text text)
            return "STRING " + text.type().shape() + "\n" + prefix(text.strings().size(), i -> string(text.strings().get(i)));
        var sparse = (StoredValue.Sparse) value;
        var shape = sparse.type().shape();
        var order = ByteOrder.LITTLE_ENDIAN;
        var data = sparse.data().data();
        var indices = sparse.indices().data();
        return sparse.type() + "\n" + prefix(indices.byteSize() / Long.BYTES, i -> {
            long index = indices.getAtIndex(JAVA_LONG_UNALIGNED.withOrder(order), i);
            var coordinate = shape.toLongArray();
            for (int d = coordinate.length - 1; d >= 0; d--) {
                long extent = coordinate[d];
                coordinate[d] = index % extent;
                index /= extent;
            }
            String element;
            if (sparse.type() instanceof ValueType.Sparse numeric)
                element = lane(numeric.descriptor(), data, i, order);
            else if (((ValueType.SparseSpecial) sparse.type()).tensor() instanceof ValueType.Complex complex)
                element = complex.precision() == ValueType.ComplexPrecision.COMPLEX64
                        ? "(" + data.getAtIndex(JAVA_FLOAT_UNALIGNED.withOrder(order), 2 * i) + ", "
                              + data.getAtIndex(JAVA_FLOAT_UNALIGNED.withOrder(order), 2 * i + 1) + ")"
                        : "(" + data.getAtIndex(JAVA_DOUBLE_UNALIGNED.withOrder(order), 2 * i) + ", "
                              + data.getAtIndex(JAVA_DOUBLE_UNALIGNED.withOrder(order), 2 * i + 1) + ")";
            else element = string(sparse.text().get(i));
            return Arrays.toString(coordinate) + " = " + element;
        });
    }

    private static String string(String value) {
        var out = new StringBuilder("\"");
        int offset = 0;
        for (int i = 0; i < 100 && offset < value.length(); i++) {
            int cp = value.codePointAt(offset);
            offset += Character.charCount(cp);
            switch (cp) {
                case '"', '\\' -> out.append('\\').appendCodePoint(cp);
                case '\n' -> out.append("\\n");
                case '\r' -> out.append("\\r");
                case '\t' -> out.append("\\t");
                default -> {
                    if (Character.isISOControl(cp)) out.append("\\u%04x".formatted(cp));
                    else out.appendCodePoint(cp);
                }
            }
        }
        if (offset < value.length()) out.append('…');
        return out.append('"').toString();
    }

    private static String prefix(long size, IntFunction<String> element) {
        var values = new ArrayList<String>();
        for (int i = 0; i < Math.min(size, LIMIT); i++) values.add(element.apply(i));
        if (size > LIMIT) values.add("…");
        return values.toString();
    }

    private static String lane(TensorDescriptor type, MemorySegment data, int index, ByteOrder order) {
        return switch (type.dataType()) {
            case FLOAT64 -> Double.toString(data.getAtIndex(JAVA_DOUBLE_UNALIGNED.withOrder(order), index));
            case FLOAT32 -> Float.toString(data.getAtIndex(JAVA_FLOAT_UNALIGNED.withOrder(order), index));
            case FLOAT16 -> Float.toString(Float.float16ToFloat(data.getAtIndex(JAVA_SHORT_UNALIGNED.withOrder(order), index)));
            case BFLOAT16 -> Float.toString(BFloat16Bits.toFloat(data.getAtIndex(JAVA_SHORT_UNALIGNED.withOrder(order), index)));
            case FLOAT8_E4M3 -> Float.toString(Float8E4M3Bits.toFloat(data.get(JAVA_BYTE, index)));
            case FLOAT8_E5M2 -> Float.toString(Float8E5M2Bits.toFloat(data.get(JAVA_BYTE, index)));
            case BOOL -> Boolean.toString(data.get(JAVA_BYTE, index) != 0);
            case INT32 -> {
                int lane = data.getAtIndex(JAVA_INT_UNALIGNED.withOrder(order), index);
                yield type.encodedDataType().isPresent() ? "0x" + Integer.toHexString(lane) : Integer.toString(lane);
            }
            case INT64 -> {
                long lane = data.getAtIndex(JAVA_LONG_UNALIGNED.withOrder(order), index);
                yield type.encodedDataType().isPresent() ? Long.toUnsignedString(lane) : Long.toString(lane);
            }
        };
    }
}
