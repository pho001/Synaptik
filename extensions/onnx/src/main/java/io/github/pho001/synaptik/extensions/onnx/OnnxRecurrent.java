package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.Cell;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.Direction;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.EmptyPrefix;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.Layout;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.Output;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.ResetMode;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.floatAttribute;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.stringAttribute;
import static io.github.pho001.synaptik.extensions.onnx.OnnxReduction.flag;

final class OnnxRecurrent {
    private OnnxRecurrent() {}

    enum Kind {
        RNN(List.of(0), List.of("Tanh")),
        GRU(List.of(1, 0, 2), List.of("Sigmoid", "Tanh")), // z,r,h -> r,z,h
        LSTM(List.of(0, 2, 3, 1), List.of("Sigmoid", "Tanh", "Tanh")); // i,o,f,c -> i,f,g,o

        final List<Integer> gates;
        final List<String> defaults;

        Kind(List<Integer> gates, List<String> defaults) {
            this.gates = gates;
            this.defaults = defaults;
        }

        static boolean supports(String op) {
            return op.equals("RNN") || op.equals("GRU") || op.equals("LSTM");
        }
    }

    static Plan decode(Kind kind, List<String> names, Map<String, AttributeProto> attrs, long opset) {
        require(names.size() <= (kind == Kind.LSTM ? 3 : 2), "Invalid " + kind + " output count");
        boolean emit = named(names, 0), finalH = named(names, 1), finalC = named(names, 2);
        require(!flag(attrs, "output_sequence", 0) || emit, "Legacy output_sequence=1 requires Y");
        require(kind != Kind.GRU || opset >= 3 || finalH, "GRU@1 requires Y_h at output 1");

        long layout = integerAttribute(attrs.get("layout"), 0);
        require(layout == 0 || layout == 1, "Invalid " + kind + " layout");
        String directionName = stringAttribute(attrs.get("direction"), "forward");
        var direction = switch (directionName) {
            case "forward" -> Direction.FORWARD;
            case "reverse" -> Direction.REVERSE;
            case "bidirectional" -> Direction.BIDIRECTIONAL;
            case "foward" -> {
                require(kind == Kind.GRU && opset < 3, "Invalid " + kind + " direction");
                yield Direction.FORWARD;
            }
            default -> throw new IllegalArgumentException("Invalid " + kind + " direction");
        };
        int directions = direction == Direction.BIDIRECTIONAL ? 2 : 1;
        int perDirection = kind.defaults.size();
        var activations = OnnxRecurrentActivation.parse(attrs, kind.defaults, directions);
        boolean variant = switch (kind) {
            case RNN -> false;
            case GRU -> flag(attrs, "linear_before_reset", 0);
            case LSTM -> flag(attrs, "input_forget", 0);
        };

        float threshold = floatAttribute(attrs.get("clip"), Float.POSITIVE_INFINITY);
        require(threshold >= 0, kind + " clip must be nonnegative");
        long hidden = integerAttribute(attrs.get("hidden_size"), 0);
        require(!attrs.containsKey("hidden_size") || hidden > 0, kind + " hidden_size must be positive");

        var cells = new ArrayList<Cell>(directions);
        for (int d = 0; d < directions; d++) {
            int i = d * perDirection;
            cells.add(switch (kind) {
                case RNN -> new ConfiguredRecurrentScan.Rnn(activations.get(i));
                case GRU -> new ConfiguredRecurrentScan.Gru(activations.get(i), activations.get(i + 1),
                        variant ? ResetMode.AFTER_LINEAR : ResetMode.BEFORE_LINEAR);
                case LSTM -> new ConfiguredRecurrentScan.Lstm(activations.get(i), activations.get(i + 1),
                        activations.get(i + 2), variant);
            });
        }
        var outputs = EnumSet.noneOf(Output.class);
        if (emit) outputs.add(Output.SEQUENCE);
        if (finalH) outputs.add(Output.FINAL_HIDDEN);
        if (finalC) outputs.add(Output.FINAL_CELL);
        var options = new ConfiguredRecurrentScan.Options(layout == 1 ? Layout.BATCH_MAJOR : Layout.TIME_MAJOR,
                direction, cells, threshold, outputs, EmptyPrefix.ZERO);
        return new Plan(kind, opset, hidden, names.size(), options);
    }

    record Plan(Kind kind, long opset, long hidden, int slots, ConfiguredRecurrentScan.Options options)
            implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> inputs, OnnxImport.Regions regions) {
            boolean lstm = kind == Kind.LSTM;
            require(inputs.size() >= 3 && inputs.size() <= (lstm ? 8 : 6)
                            && inputs.getFirst() != null && inputs.get(1) != null && inputs.get(2) != null,
                    kind + " requires X, W and R with positional optional inputs");
            var x = inputs.getFirst();
            var type = x.descriptor().dataType();
            require(type == DataType.FLOAT16 || type == DataType.FLOAT32 || type == DataType.FLOAT64
                            || type == DataType.BFLOAT16 && opset >= 22, "Unsupported " + kind + " dtype");
            var lengths = optional(inputs, 4);
            if (lengths != null) {
                require(lengths.descriptor().dataType() == DataType.INT32 && !lengths.descriptor().hasLogicalFormat(),
                        kind + " sequence_lens must have dtype INT32");
                lengths = lengths.cast(DataType.INT64);
            }
            var weights = new ConfiguredRecurrentScan.PackedWeights(inputs.get(1), inputs.get(2), optional(inputs, 3),
                    optional(inputs, 7), hidden, kind.gates, lstm ? List.of(0, 2, 1) : List.of());
            var scan = ConfiguredRecurrentScan.applyPacked(x, lengths, optional(inputs, 5), optional(inputs, 6), weights, options);
            var result = new Tensor[slots];
            var outputs = options.outputs();
            if (outputs.contains(Output.SEQUENCE)) result[0] = scan.sequence();
            if (outputs.contains(Output.FINAL_HIDDEN)) result[1] = scan.finalHidden();
            if (outputs.contains(Output.FINAL_CELL)) result[2] = scan.finalCell();
            return Arrays.asList(result);
        }
    }

    private static boolean named(List<String> names, int position) {
        return position < names.size() && !names.get(position).isEmpty();
    }

    private static Tensor optional(List<Tensor> inputs, int position) {
        return position < inputs.size() ? inputs.get(position) : null;
    }
}
