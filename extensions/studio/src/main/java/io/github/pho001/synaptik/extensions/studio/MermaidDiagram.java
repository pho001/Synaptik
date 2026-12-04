package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.state.StateEntry;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/** Detached graph metadata. List position is the dense, stable node ID. */
record MermaidDiagram(String title, String note, List<Node> nodes, List<Edge> edges) {
    enum Shape { BOX, DECISION }

    record Node(String label, Shape shape, Target target) {
        Node {
            label = text(label, 112);
            Objects.requireNonNull(shape, "shape");
            Objects.requireNonNull(target, "target");
        }
    }

    record Edge(int from, int to, String label, boolean dotted, boolean feedback, int outputPort) {
        Edge {
            label = text(label, 96);
            if (outputPort < 0) throw new IllegalArgumentException("negative output port");
        }
        Edge(int from, int to, String label, boolean dotted, boolean feedback) { this(from, to, label, dotted, feedback, 0); }
        Edge(int from, int to, String label, boolean dotted) { this(from, to, label, dotted, false); }
    }

    sealed interface Target {}

    record Block(ModelStructure structure, List<StateEntry> state, String caption) implements Target {
        Block { Objects.requireNonNull(structure, "structure"); state = List.copyOf(state); Objects.requireNonNull(caption, "caption"); }
        Block(ModelStructure structure, List<StateEntry> state) { this(structure, state, ""); }
        Block(ModelStructure structure) { this(structure, List.of(), ""); }
    }
    record Operation(ArtifactInspection.Region region, int nodeIndex) implements Target {
        Operation {
            Objects.requireNonNull(region, "region");
            if (nodeIndex < 0 || nodeIndex >= region.graph().nodes().size())
                throw new IllegalArgumentException("operation outside region");
        }
    }
    record Port(ArtifactInspection.Region region, ValueId value, String role,
                Optional<String> stateName) implements Target {
        Port {
            Objects.requireNonNull(region, "region");
            Objects.requireNonNull(value, "value");
            Objects.requireNonNull(role, "role");
            Objects.requireNonNull(stateName, "stateName");
            region.graph().value(value);
        }
    }
    record State(String name) implements Target {
        State { Objects.requireNonNull(name, "name"); }
    }
    /** A logical operation in a supported layer's equations, separate from stored NN/IR nodes. */
    record Computation(String kind, String name, String equation, String shape, String context,
                       Optional<ModelStructure> detail) implements Target {
        Computation { Objects.requireNonNull(detail, "detail"); }
        Computation(String kind, String name, String equation, String shape, String context) {
            this(kind, name, equation, shape, context, Optional.empty());
        }
    }
    record Boundary(String name, List<TensorDescriptor> descriptors, int firstInput) implements Target {
        Boundary {
            Objects.requireNonNull(name, "name");
            descriptors = List.copyOf(descriptors);
        }
        Boundary(String name, List<TensorDescriptor> descriptors) { this(name, descriptors, -1); }
    }

    MermaidDiagram {
        title = text(title, 160);
        note = text(note, 400);
        if (nodes.size() > 256 || edges.size() > 1024)
            throw new IllegalArgumentException("Diagram exceeds 256 boxes or 1024 edges; select a smaller scope or operation window. No dependencies were omitted.");
        nodes = List.copyOf(nodes);
        edges = List.copyOf(edges);
        for (Edge edge : edges) {
            if (edge.from() < 0 || edge.from() >= nodes.size() || edge.to() < 0 || edge.to() >= nodes.size())
                throw new IllegalArgumentException("Mermaid edge endpoint outside node list");
        }
    }

    String source(boolean horizontal) {
        var source = new StringBuilder(horizontal ? "flowchart LR\n" : "flowchart TD\n");
        for (int i = 0; i < nodes.size(); i++) {
            Node node = nodes.get(i);
            source.append("  n").append(i).append(node.shape() == Shape.DECISION ? "{\"" : "[\"")
                    .append('N').append(i).append(": ").append(node.label())
                    .append(node.shape() == Shape.DECISION ? "\"}\n" : "\"]\n");
        }
        for (Edge edge : edges) {
            source.append("  n").append(edge.from()).append(edge.dotted() ? " -.->" : " -->");
            if (!edge.label().isEmpty()) source.append("|\"").append(edge.label()).append("\"|");
            source.append(" n").append(edge.to()).append('\n');
        }
        if (source.length() > 128 * 1024)
            throw new IllegalArgumentException("Diagram source exceeds 128 KiB; select a smaller scope or operation window. No dependencies were omitted.");
        return source.toString();
    }

    /** ASCII cells only; metadata cannot terminate a quoted Mermaid label or create entities/markup. */
    private static String text(String input, int limit) {
        Objects.requireNonNull(input, "text");
        var result = new StringBuilder(Math.min(input.length(), limit));
        int offset = 0;
        while (offset < input.length()) {
            int code = input.codePointAt(offset);
            boolean badge = false;
            if (code == ':' && offset > 1) {
                int before = offset - 1;
                while (before >= 0 && input.charAt(before) >= '0' && input.charAt(before) <= '9') before--;
                badge = before < offset - 1 && before >= 0 && input.charAt(before) == 'N';
            }
            boolean literal = !badge && code >= 32 && code <= 126 && "\"[]{}|<>&\\`#".indexOf(code) < 0;
            String hex = literal ? null : Integer.toHexString(code).toUpperCase(java.util.Locale.ROOT);
            int cells = literal ? 1 : 2 + Math.max(4, hex.length());
            if (result.length() + cells > limit - 25) break;
            if (literal) result.append((char) code);
            else {
                result.append("U+");
                for (int padding = hex.length(); padding < 4; padding++) result.append('0');
                result.append(hex);
            }
            offset += Character.charCount(code);
        }
        if (offset < input.length()) result.append("... (shortened; details)");
        return result.toString();
    }
}
