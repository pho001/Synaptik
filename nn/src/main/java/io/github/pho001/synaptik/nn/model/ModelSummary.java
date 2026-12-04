package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.StringJoiner;

/**
 * A metadata-only snapshot of a model; constructing or printing it never invokes its definition.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
 */
public final class ModelSummary {
    /**
     * Counts belong to the first row mentioning a canonical state, not to every shared use.
     *
     * <p>Logical counts are charged once per canonical state identity, not once per shared layer invocation.</p>
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
     * @param layer captured layer boundary metadata; inspection never invokes the symbolic definition
     * @param parameterCount number of logical parameter elements charged to this row, counting a shared canonical entry only once
     * @param parameterBytes logical parameter byte count, excluding buffers, RNG and backend workspace
     * @param stateBytes logical bytes of all declared roles, including parameters, buffers and RNG, without device allocation overhead
     */
    public record Row(LayerInfo layer, long parameterCount, long parameterBytes, long stateBytes) {
        /**
         * Validates and snapshots the immutable configuration; numerical state initialization remains explicit.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
         */
        public Row {
            Objects.requireNonNull(layer, "layer");
        }
    }

    private final List<Row> rows;
    private final ModelStructure structure;
    private final long parameterCount;
    private final long parameterBytes;
    private final long stateBytes;

    private ModelSummary(List<Row> rows, ModelStructure structure,
                         long parameterCount, long parameterBytes, long stateBytes) {
        this.rows = List.copyOf(rows);
        this.structure = structure;
        this.parameterCount = parameterCount;
        this.parameterBytes = parameterBytes;
        this.stateBytes = stateBytes;
    }

    /**
     * Uses only captured descriptors and canonical schema entries, including unassigned state.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
     * @param model immutable symbolic model whose captured descriptors/schema are inspected without executing its definition
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public static ModelSummary from(Model model) {
        Objects.requireNonNull(model, "model");
        long parameterCount = 0;
        long parameterBytes = 0;
        long stateBytes = 0;
        for (StateEntry entry : model.schema().entries()) {
            long bytes = entry.byteSize();
            stateBytes = Math.addExact(stateBytes, bytes);
            if (entry.role() == StateRole.PARAMETER) {
                parameterCount = Math.addExact(parameterCount, entry.descriptor().shape().elementCount());
                parameterBytes = Math.addExact(parameterBytes, bytes);
            }
        }
        var rows = new ArrayList<Row>();
        var assigned = new HashSet<String>();
        for (LayerInfo layer : model.layers()) {
            long count = 0;
            long bytes = 0;
            long allBytes = 0;
            for (String name : layer.stateNames()) {
                StateEntry entry = model.schema().entry(name);
                if (!assigned.add(name)) continue;
                long size = entry.byteSize();
                allBytes = Math.addExact(allBytes, size);
                if (entry.role() == StateRole.PARAMETER) {
                    count = Math.addExact(count, entry.descriptor().shape().elementCount());
                    bytes = Math.addExact(bytes, size);
                }
            }
            rows.add(new Row(layer, count, bytes, allBytes));
        }
        return new ModelSummary(rows, model.structure(), parameterCount, parameterBytes, stateBytes);
    }

    /**
     * Returns ordered summary rows; shared canonical state is charged only to its first mentioning row.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public List<Row> rows() { return rows; }
    /**
     * Returns the ordered declared inspection hierarchy, not an inferred execution graph.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public ModelStructure structure() { return structure; }
    /**
     * Returns the number of unique logical parameter elements, including frozen parameters.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public long parameterCount() { return parameterCount; }
    /**
     * Returns unique logical parameter bytes, excluding runtime workspace and nonparameter state.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public long parameterBytes() { return parameterBytes; }
    /**
     * Returns unique logical bytes of all declared state roles, excluding device/runtime allocation overhead.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public long stateBytes() { return stateBytes; }

    /**
     * Formats captured inspection rows and unique totals without executing the model or measuring device allocation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    @Override
    public String toString() {
        var table = new StringBuilder("Layer | Kind | Inputs | Outputs | Parameters | Parameter bytes | State bytes | States\n");
        table.append("--- | --- | --- | --- | --- | --- | --- | ---\n");
        for (Row row : rows) {
            LayerInfo layer = row.layer();
            table.append(layer.name()).append(" | ").append(layer.kind()).append(" | ")
                    .append(descriptors(layer.inputs())).append(" | ")
                    .append(descriptors(layer.outputs())).append(" | ")
                    .append(row.parameterCount()).append(" | ").append(row.parameterBytes()).append(" | ")
                    .append(row.stateBytes()).append(" | ").append(String.join(", ", layer.stateNames()))
                    .append('\n');
        }
        return table.append("Total (unique): ").append(parameterCount).append(" parameters, ")
                .append(parameterBytes).append(" parameter bytes, ").append(stateBytes)
                .append(" state bytes\nCounts are assigned to the first row using each canonical state.")
                .toString();
    }

    private static String descriptors(List<TensorDescriptor> descriptors) {
        var result = new StringJoiner(", ");
        for (TensorDescriptor descriptor : descriptors) {
            result.add(descriptor.shape() + " " + descriptor.dataType());
        }
        return result.toString();
    }
}
