package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;

/** Iteration metadata from declared sequence ports; never evaluates a condition or runtime lengths. */
record RecurrentInfo(String label, String count, boolean lengthAware) {
    static Optional<RecurrentInfo> of(ModelStructure block) {
        String kind = block.layer().kind().toLowerCase(Locale.ROOT);
        return switch (kind) {
            case "rnn", "gru", "lstm", "rnnscan", "gruscan", "lstmscan" -> Optional.of(
                    time(block.layer().inputs(), 0, 0, kind.endsWith("scan")
                            || Boolean.parseBoolean(block.attributes().get("lengthAware"))));
            case "scan" -> Optional.of(time(block.layer().inputs(), integer(block.attributes(), "carryCount"),
                    integer(block.attributes(), "sequenceAxis"), Boolean.parseBoolean(block.attributes().get("lengthAware"))));
            case "while" -> Optional.of(new RecurrentInfo("Iterations", "dynamic (condition)", false));
            case "rnncell", "grucell", "lstmcell" -> Optional.of(new RecurrentInfo("Time steps", "1", false));
            case "bidirectionalrnn", "bidirectionalgru", "bidirectionallstm" -> Optional.of(time(block.layer().inputs(), 0, 0,
                    Boolean.parseBoolean(block.attributes().get("lengthAware"))));
            default -> Optional.empty();
        };
    }

    static Optional<RecurrentInfo> of(ArtifactInspection.Region region, int index) {
        var node = region.graph().nodes().get(index);
        if (node.operation() instanceof GraphOperation.While)
            return Optional.of(new RecurrentInfo("Iterations", "dynamic (condition)", false));
        int sequence;
        boolean lengthAware;
        if (node.operation() instanceof GraphOperation.Scan scan) {
            // Captured Scan sequences are time-major, after all carry operands (including state).
            sequence = scan.carryCount();
            lengthAware = scan.lengthAware();
        } else if (node.operation() instanceof GraphOperation.Primitive primitive
                && (primitive.operation() instanceof StructuredOperation.Rnn
                || primitive.operation() instanceof StructuredOperation.Gru
                || primitive.operation() instanceof StructuredOperation.Lstm)) {
            sequence = 0;
            lengthAware = true; // These primitives explicitly take per-sample validLengths.
        } else return Optional.empty();
        return Optional.of(time(node.inputs().stream().map(value -> region.graph().value(value).descriptor()).toList(),
                sequence, 0, lengthAware));
    }

    String value() { return count + (lengthAware ? " (max)" : ""); }
    String cardLine() { return label.toLowerCase(Locale.ROOT) + ": " + value(); }

    List<InspectorContent.Field> fields() {
        var steps = new InspectorContent.Field(label, value());
        return lengthAware ? List.of(steps, new InspectorContent.Field("Active steps", "Runtime lengths per sample")) : List.of(steps);
    }

    private static RecurrentInfo time(List<TensorDescriptor> inputs, int sequence, int axis, boolean lengthAware) {
        String count = "unknown";
        if (sequence >= 0 && sequence < inputs.size()) {
            var shape = inputs.get(sequence).shape();
            if (axis >= -shape.rank() && axis < shape.rank()) {
                var dimension = shape.dimension(axis);
                String text = Shape.ofDimensions(dimension).toString();
                count = text.substring("Shape[".length(), text.length() - 1) + (dimension.isDynamic() ? " (runtime)" : "");
            }
        }
        return new RecurrentInfo("Time steps", count, lengthAware);
    }

    private static int integer(Map<String, String> attributes, String name) {
        try { return Integer.parseInt(attributes.get(name)); }
        catch (NumberFormatException ignored) { return Integer.MIN_VALUE; }
    }
}
