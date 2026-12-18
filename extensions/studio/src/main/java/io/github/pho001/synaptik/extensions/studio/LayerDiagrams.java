package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Logical layer equations, not fabricated stored children or a backend execution graph. */
final class LayerDiagrams {
    private LayerDiagrams() {}

    static boolean terminal(ModelStructure block) {
        var layer = block.layer();
        return (block.attributes().containsKey("blockBoundary") || block.children().stream().allMatch(LayerDiagrams::boundaryPort))
                && (StandardLayerDiagrams.supports(block) || supported(layer.kind(), layer.inputs(), layer.outputs()));
    }

    private static boolean boundaryPort(ModelStructure node) {
        return switch (node.layer().kind()) {
            case "ScopeInput", "ScopeOutput" -> true;
            default -> false;
        };
    }

    static boolean supports(ModelStructure block) {
        if (terminal(block)) return true;
        // Authored recurrent children name result ports; they are not a decomposition of the cell.
        return "sequence".equals(block.attributes().get("outputRole"))
                && block.children().stream().allMatch(child -> child.layer().kind().equals("RecurrentOutput"))
                && supported(block.layer().kind(), block.layer().inputs(), block.layer().outputs());
    }

    static boolean supports(ArtifactInspection.Region region, int index) {
        return !recurrentKind(region.graph().nodes().get(index).operation()).isEmpty()
                || StandardLayerDiagrams.operation(region, index).isPresent();
    }

    static MermaidDiagram of(ModelStructure block) {
        if (!supports(block)) throw new IllegalArgumentException("No internal diagram for this declared layer");
        if (StandardLayerDiagrams.supports(block)) return StandardLayerDiagrams.of(block);
        boolean bias;
        if ("sequence".equals(block.attributes().get("outputRole"))
                || block.anchor().isPresent() && block.attributes().containsKey("blockBoundary"))
            bias = block.stateUses().stream().anyMatch(use -> use.role().equals("bias"));
        else if (block.attributes().containsKey("bias")) bias = Boolean.parseBoolean(block.attributes().get("bias"));
        else bias = block.layer().stateNames().stream().anyMatch(name -> name.equals(block.layer().name() + "/bias"));
        return new Builder(block.layer().kind(), block.layer().name(), block.layer().inputs(), block.layer().outputs(),
                bias, RecurrentInfo.of(block).map(RecurrentInfo::cardLine).orElse(""),
                block.attributes().getOrDefault("direction", "FORWARD")).build();
    }

    static MermaidDiagram of(ArtifactInspection.Region region, int index) {
        var node = region.graph().nodes().get(index);
        String kind = recurrentKind(node.operation());
        if (kind.isEmpty()) return StandardLayerDiagrams.of(StandardLayerDiagrams.operation(region, index)
                .orElseThrow(() -> new IllegalArgumentException("No internal diagram for this IR operation")));
        var inputs = node.inputs().stream().map(value -> region.graph().value(value).descriptor()).toList();
        var outputs = node.outputs().stream().map(value -> region.graph().value(value).descriptor()).toList();
        if (!supported(kind, inputs, outputs)) throw new IllegalArgumentException("Missing recurrent sequence geometry");
        var operation = ((GraphOperation.Primitive) node.operation()).operation();
        String direction = switch (operation) {
            case StructuredOperation.Lstm value -> value.direction().name();
            case StructuredOperation.Gru value -> value.direction().name();
            case StructuredOperation.Rnn value -> value.direction().name();
            default -> throw new IllegalArgumentException("Not a recurrent operation");
        };
        return new Builder(kind, region.path() + "/node/" + index, inputs, outputs,
                inputs.size() > (kind.equals("LSTM") ? 6 : 5),
                RecurrentInfo.of(region, index).orElseThrow().cardLine(), direction).build();
    }

    private static boolean supported(String kind, List<TensorDescriptor> inputs, List<TensorDescriptor> outputs) {
        if (inputs.isEmpty() || outputs.isEmpty()) return false;
        return switch (kind.toUpperCase(Locale.ROOT)) {
            case "LINEAR" -> inputs.getFirst().shape().rank() > 0 && outputs.getFirst().shape().rank() > 0;
            case "LSTM", "LSTMSCAN", "GRU", "GRUSCAN", "RNN", "RNNSCAN" ->
                    inputs.getFirst().shape().rank() == 3 && outputs.getFirst().shape().rank() == 3
                            && outputs.getFirst().shape().dimension(2).isStatic();
            case "RNNCELL", "GRUCELL", "LSTMCELL" -> inputs.getFirst().shape().rank() == 2
                    && outputs.getFirst().shape().rank() == 2 && outputs.getFirst().shape().dimension(1).isStatic();
            default -> false;
        };
    }

    private static String recurrentKind(GraphOperation operation) {
        if (operation instanceof GraphOperation.Primitive primitive) return switch (primitive.operation()) {
            case StructuredOperation.Lstm ignored -> "LSTM";
            case StructuredOperation.Gru ignored -> "GRU";
            case StructuredOperation.Rnn ignored -> "RNN";
            default -> "";
        };
        return "";
    }

    private static final class Builder {
        private final String kind, name, context;
        private final List<TensorDescriptor> inputs, outputs;
        private final boolean bias;
        private final List<MermaidDiagram.Node> nodes = new ArrayList<>();
        private final List<MermaidDiagram.Edge> edges = new ArrayList<>();

        Builder(String kind, String name, List<TensorDescriptor> inputs, List<TensorDescriptor> outputs,
                boolean bias, String steps, String direction) {
            this.kind = kind.toUpperCase(Locale.ROOT).replace("SCAN", "").replace("CELL", "");
            this.name = name; this.inputs = inputs; this.outputs = outputs; this.bias = bias;
            context = this.kind.equals("LINEAR") ? "Logical layer equations. Weights use [output,input] layout."
                    : "Logical cell equations for one active time step; " + steps + "; direction " + direction
                            + ". Shared weights across time. Inactive rows keep state and emit zero outside this cell.";
        }

        MermaidDiagram build() {
            if (kind.equals("LINEAR")) linear();
            else recurrent();
            return new MermaidDiagram("Internal: " + kind + " / " + name, context, nodes, edges);
        }

        private void linear() {
            var input = inputs.getFirst().shape();
            var output = outputs.getFirst().shape();
            int x = node("Input", "x", "layer input", shape(input));
            int w = node("Parameter", "W", "shared weight matrix", shape(output.dimension(-1), input.dimension(-1)));
            int product = op("MatMul", "projection", "p = x @ transpose(W)", shape(output), x, w);
            if (bias) {
                int b = node("Parameter", "bias", "shared bias vector", shape(output.dimension(-1)));
                product = op("Add", "bias", "y = p + bias", shape(output), product, b);
            }
            op("Output", "y", "layer result", shape(output), product);
        }

        private void recurrent() {
            var input = inputs.getFirst().shape();
            var output = outputs.getFirst().shape();
            boolean singleStep = input.rank() == 2;
            Dimension batch = input.dimension(singleStep ? 0 : 1), features = input.dimension(singleStep ? 1 : 2), hidden = output.dimension(singleStep ? 1 : 2);
            String state = shape(batch, hidden);
            int gates = kind.equals("LSTM") ? 4 : kind.equals("GRU") ? 3 : 1;
            var packed = Shape.of(Math.multiplyExact(gates, hidden.staticSize().orElseThrow())).dimension(0);
            String projection = shape(batch, packed);
            int x = node("Input", "x_t", "input slice at time t", shape(batch, features));
            int previous = node("Input", "h_prev", "hidden state from previous iteration", state);
            int previousCell = kind.equals("LSTM") ? node("Input", "c_prev", "cell state from previous iteration", state) : -1;
            int wx = node("Parameter", "W_x", "input weights; packed gates", shape(packed, features));
            int wh = node("Parameter", "W_h", "recurrent weights; packed gates", shape(packed, hidden));
            int xp = op("MatMul", "input projection", "xp = x_t @ transpose(W_x)", projection, x, wx);
            if (bias) {
                int b = node("Parameter", "bias", "input projection bias", shape(packed));
                xp = op("Add", "input bias", "xp = xp + bias", projection, xp, b);
            }
            int hp = op("MatMul", "hidden projection", "hp = h_prev @ transpose(W_h)", projection, previous, wh);
            int next;
            if (kind.equals("RNN")) {
                int sum = op("Add", "preactivation", "z = xp + hp", state, xp, hp);
                next = op("Tanh", "hidden activation", "h = tanh(z)", state, sum);
            } else if (kind.equals("LSTM")) {
                int sum = op("Add", "packed preactivations", "z = xp + hp; gate order i,f,g,o", projection, xp, hp);
                int i = gate("Sigmoid", "input gate i", "i", 0, state, sum);
                int f = gate("Sigmoid", "forget gate f", "f", 1, state, sum);
                int g = gate("Tanh", "candidate g", "g", 2, state, sum);
                int o = gate("Sigmoid", "output gate o", "o", 3, state, sum);
                int forget = op("Multiply", "retained memory", "retained = f * c_prev", state, f, previousCell);
                int update = op("Multiply", "new memory", "update = i * g", state, i, g);
                int cell = op("Add", "cell update", "c_t = retained + update", state, forget, update);
                int activation = op("Tanh", "cell activation", "a = tanh(c_t)", state, cell);
                next = op("Multiply", "hidden update", "h = o * a", state, o, activation);
                op("Output", "c_t", "cell carry to the next iteration", state, cell);
            } else {
                int reset = gruGate("reset r", "r = sigmoid(xp_r + hp_r)", "0", state, xp, hp);
                int update = gruGate("update z", "z = sigmoid(xp_z + hp_z)", "1", state, xp, hp);
                int xCandidate = op("Slice", "candidate input", "x_n = " + slice("xp", 2), state, xp);
                int hCandidate = op("Slice", "candidate recurrent", "h_n = " + slice("hp", 2), state, hp);
                int resetHidden = op("Multiply", "reset after projection", "r_h = r * h_n", state, reset, hCandidate);
                int sum = op("Add", "candidate preactivation", "n_in = x_n + r_h", state, xCandidate, resetHidden);
                int candidate = op("Tanh", "candidate n", "n = tanh(n_in)", state, sum);
                int difference = op("Subtract", "hidden difference", "delta = h_prev - n", state, previous, candidate);
                int retained = op("Multiply", "update weighting", "weighted = z * delta", state, update, difference);
                next = op("Add", "hidden update", "h = n + weighted", state, candidate, retained);
            }
            op("Output", "h_t", "hidden carry and emission for this step", state, next);
        }

        private int gate(String kind, String name, String symbol, int index, String shape, int packed) {
            int part = op("Slice", name + " input", "z_" + symbol + " = " + slice("z", index), shape, packed);
            return op(kind, name, symbol + " = " + kind.toLowerCase(Locale.ROOT) + "(z_" + symbol + ")", shape, part);
        }

        private int gruGate(String name, String equation, String index, String shape, int xp, int hp) {
            int x = op("Slice", name + " input", slice("xp", Integer.parseInt(index)), shape, xp);
            int h = op("Slice", name + " recurrent", slice("hp", Integer.parseInt(index)), shape, hp);
            int sum = op("Add", name + " preactivation", "input slice + recurrent slice", shape, x, h);
            return op("Sigmoid", name, equation, shape, sum);
        }

        private int op(String kind, String name, String equation, String shape, int... sources) {
            int id = node(kind, name, equation, shape);
            for (int i = 0; i < sources.length; i++) edges.add(new MermaidDiagram.Edge(sources[i], id, "operand " + i, false));
            return id;
        }

        private int node(String kind, String name, String equation, String shape) {
            int id = nodes.size();
            nodes.add(new MermaidDiagram.Node(name + " : " + kind, MermaidDiagram.Shape.BOX,
                    new MermaidDiagram.Computation(kind, name, equation, shape, context)));
            return id;
        }

        private String slice(String source, int gate) {
            long width = outputs.getFirst().shape().dimension(-1).staticSize().orElseThrow();
            return source + "[:," + gate * width + ":" + (gate + 1L) * width + "]";
        }
    }

    private static String shape(Shape shape) { return shape.toString().substring("Shape".length()).replace(", ", ","); }
    private static String shape(Dimension... dimensions) { return shape(Shape.ofDimensions(dimensions)); }
}
