package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Heatmap;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.ValuesTable;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Context;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.TimeFrequency;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.image.Image;
import io.github.pho001.synaptik.ml.FittedModels;
import io.github.pho001.synaptik.signal.Signal;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.math.BigDecimal;
import java.math.MathContext;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.stream.IntStream;

import static io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowBasic.integer;
import static io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowBasic.number;

final class WorkflowFeatures {
    private static final MathContext TABLE_PRECISION = new MathContext(6);

    private WorkflowFeatures() {}

    static Node scale(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var host = WorkflowModels.tensor(inputs.get(0));
        var x = Tensor.input(host.descriptor());
        var bindings = new HashMap<>(Map.of(x, host));
        var selected = x;
        var parameters = block.parameters();
        if (!parameters.get("indices").isBlank()) {
            var indices = Arrays.stream(parameters.get("indices").strip().split("[ ,]+")).mapToLong(Long::parseLong).toArray();
            int width = extent(host.descriptor().shape(), -1);
            if (Arrays.stream(indices).anyMatch(index -> index < 0 || index >= width))
                throw new IllegalArgumentException("Feature index must be within the last axis.");
            var keys = HostValue.longs(Shape.of(indices.length), indices);
            var input = Tensor.input(keys.descriptor());
            bindings.put(input, keys);
            selected = FittedModels.extractFeatures(x, input);
        }
        var type = scalingType(WorkflowDTypes.logicalType(host.descriptor()));
        if (type == null) throw new IllegalArgumentException("Scaling requires FLOAT32, FLOAT64, INT32, or INT64 features.");
        var offsets = WorkflowParameters.numbers(parameters.get("offsets"));
        var scales = WorkflowParameters.numbers(parameters.get("scales"));
        if (offsets.length != 0 && scales.length != 0 && offsets.length != scales.length)
            throw new IllegalArgumentException("Offsets and multipliers must have equal lengths.");
        var result = selected.descriptor().dataType() == type ? selected : selected.cast(type);
        if (offsets.length != 0) result = result.sub(featureParameter(result, offsets, bindings));
        if (scales.length != 0) result = result.mul(featureParameter(result, scales, bindings));
        return WorkflowData.tensor(context.execution().compute(result, bindings), "Selected and scaled features");
    }

    static DataType scalingType(Enum<?> input) {
        if (input == DataType.FLOAT64) return DataType.FLOAT64;
        if (input == DataType.FLOAT32 || input == DataType.INT32 || input == DataType.INT64) return DataType.FLOAT32;
        return null;
    }

    private static Tensor featureParameter(Tensor input, double[] values, Map<Tensor, HostValue> bindings) {
        if (values.length == 1) return Tensor.scalar(WorkflowSignal.scalar(input, values[0]));
        var shape = input.descriptor().shape();
        if (shape.rank() == 0 || extent(shape, -1) != values.length)
            throw new IllegalArgumentException("Enter one value or one per selected feature.");
        var host = HostValue.fromNestedArray(input.descriptor().dataType(), values);
        var parameter = Tensor.input(host.descriptor());
        bindings.put(parameter, host);
        return parameter;
    }

    static Node mel(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var frames = (TimeFrequency) inputs.get(0);
        int rate = Math.round(frames.sampleRate());
        if (rate != frames.sampleRate()) throw new IllegalArgumentException("Mel features require a whole-number sample rate.");
        double low = number(block, "lower"), high = number(block, "upper");
        if (high == 0) high = rate / 2.0;
        if (!(high > low && high <= rate / 2.0)) throw new IllegalArgumentException("Mel limits must increase and stay below Nyquist.");
        var host = frames.coefficients();
        var x = Tensor.input(host.descriptor());
        var weights = Signal.melWeightMatrix(i64(integer(block, "bands")), i64(frames.windowSize()), i64(rate),
                f64(low), f64(high), x.descriptor().dataType());
        var mel = x.mul(x).sum(-1).matmul(weights);
        if (block.parameters().get("log").equals("Log power")) mel = mel.add(WorkflowSignal.scalar(mel, 1e-12)).log();
        return WorkflowData.tensor(context.execution().compute(mel, Map.of(x, host)), "Mel features");
    }

    static Node predictions(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var host = WorkflowModels.tensor(inputs.get(0));
        var mode = block.parameters().get("mode");
        if (mode.equals("Mask")) return mask(host);
        if (mode.equals("Detections")) {
            if (inputs.get(1) == null) throw new IllegalArgumentException("Connect the bounding boxes for detection.");
            return detections(block, context, host, WorkflowModels.tensor(inputs.get(1)));
        }
        if (mode.equals("Regression") && inputs.get(2) != null)
            return regressionWithInputs(block, WorkflowModels.tensor(inputs.get(2)), host);
        if (mode.equals("Logits")) {
            var x = Tensor.input(host.descriptor());
            host = context.execution().compute(x.softmax(-1), Map.of(x, host));
        }
        var shape = host.descriptor().shape();
        var values = WorkflowData.asFloats(host);
        int width = shape.rank() == 0 ? 1 : extent(shape, -1);
        if (width == 0) throw new IllegalArgumentException("Prediction tensor is empty.");
        int examples = Math.min(values.length / width, 50), top = Math.min(width, integer(block, "top"));
        var labels = labels(block);
        boolean regression = mode.equals("Regression");
        var rows = new ArrayList<List<String>>();
        for (int i = 0; i < examples; i++) {
            int offset = i * width;
            var order = IntStream.range(0, width).boxed();
            if (!regression) order = order.sorted(Comparator.<Integer>comparingDouble(index -> values[offset + index]).reversed());
            int sample = i + 1;
            order.limit(top).forEach(index -> rows.add(List.of("" + sample, label(labels, index),
                    WorkflowBasic.format(values[offset + index]))));
        }
        return report(mode, List.of("Example", regression ? "Output" : "Class", mode.equals("Logits") ? "Probability" : "Value"), rows);
    }

    private static Node regressionWithInputs(Workflow.Block block, HostValue features, HostValue predictions) {
        var x = features.descriptor().shape();
        var y = predictions.descriptor().shape();
        if (x.rank() != 2 || y.rank() > 2)
            throw new IllegalArgumentException("Inputs and predictions must be tabular tensors.");
        int examples = extent(x, 0), featureCount = extent(x, 1);
        int predictionRows = y.rank() == 0 ? 1 : extent(y, 0);
        int predictionCount = y.rank() < 2 ? 1 : extent(y, 1);
        if (examples == 1 && y.rank() == 1 && predictionRows > 1) {
            predictionCount = predictionRows;
            predictionRows = 1;
        }
        if (examples == 0 || predictionRows != examples || predictionCount == 0)
            throw new IllegalArgumentException("Connect input values and predictions for the same nonempty batch.");
        if (featureCount + (long) predictionCount > 256)
            throw new IllegalArgumentException("The comparison table supports at most 256 input and prediction columns.");

        var featureCells = numericCells(features);
        var predictionCells = numericCells(predictions);
        var featureLabels = block.parameters().get("featureLabels").split(",", -1);
        var predictionLabels = labels(block);
        var columns = new ArrayList<>(List.of("Sample"));
        for (int i = 0; i < featureCount; i++) columns.add(tableLabel(featureLabels, i, "Input"));
        for (int i = 0; i < predictionCount; i++) columns.add(tableLabel(predictionLabels, i, "Prediction"));
        var rows = new ArrayList<List<String>>();
        for (int i = 0; i < Math.min(examples, 50); i++) {
            var row = new ArrayList<>(List.of(Integer.toString(i + 1)));
            for (int j = 0; j < featureCount; j++) row.add(featureCells.apply(i * featureCount + j));
            for (int j = 0; j < predictionCount; j++) row.add(predictionCells.apply(i * predictionCount + j));
            rows.add(row);
        }
        var title = "Inputs and predictions" + (examples > rows.size() ? " · first 50 of " + examples : "");
        return new Node(null, null, List.of(new ValuesTable(title, columns, rows, true)), null);
    }

    private static java.util.function.IntFunction<String> numericCells(HostValue value) {
        return switch (value.descriptor().dataType()) {
            case FLOAT32 -> { var data = value.toFloatArray(); yield i -> formatCell(data[i]); }
            case FLOAT64 -> { var data = value.toDoubleArray(); yield i -> formatCell(data[i]); }
            case INT32 -> { var data = value.toIntArray(); yield i -> Integer.toString(data[i]); }
            case INT64 -> { var data = value.toLongArray(); yield i -> Long.toString(data[i]); }
            default -> throw new IllegalArgumentException("Use FLOAT32, FLOAT64, INT32 or INT64 for the comparison table.");
        };
    }

    private static String formatCell(double value) {
        if (!Double.isFinite(value)) return Double.toString(value);
        var decimal = BigDecimal.valueOf(value).round(TABLE_PRECISION).stripTrailingZeros();
        double magnitude = Math.abs(value);
        return (magnitude == 0 || magnitude >= 1e-4 && magnitude < 1e6) ? decimal.toPlainString() : decimal.toString();
    }

    private static String tableLabel(String[] labels, int i, String fallback) {
        return i < labels.length && !labels[i].isBlank() ? labels[i].strip() : fallback + " " + (i + 1);
    }

    private static Node mask(HostValue host) {
        var shape = host.descriptor().shape();
        if (shape.rank() < 2) throw new IllegalArgumentException("A mask requires height and width.");
        int height = extent(shape, -2), width = extent(shape, -1);
        if (height < 1 || width < 1 || shape.elementCount() != (long) height * width)
            throw new IllegalArgumentException("Connect one mask plane.");
        var values = WorkflowData.asFloats(host);
        var levels = new double[values.length];
        for (int v = 0; v < height; v++) for (int x = 0; x < width; x++) levels[x * height + height - 1 - v] = values[v * width + x];
        return new Node(null, null, List.of(new Heatmap("Prediction mask", "X", "Y", "Probability",
                0, 0, 1, 1, height, levels, 0, 1)), null);
    }

    private static Node detections(Workflow.Block block, Context context, HostValue scores, HostValue boxes) {
        var shape = boxes.descriptor().shape();
        var scoreShape = scores.descriptor().shape();
        if (shape.rank() != 2 || extent(shape, 1) != 4 || (scoreShape.rank() != 1 && scoreShape.rank() != 2))
            throw new IllegalArgumentException("Use [N, 4] boxes and [N] or [N, classes] scores.");
        int n = extent(shape, 0), classes = scoreShape.rank() == 1 ? 1 : extent(scoreShape, 1);
        if (n != extent(scoreShape, 0) || n == 0 || classes == 0) throw new IllegalArgumentException("Scores must match the boxes.");
        var boxHost = HostValue.floats(Shape.of(1, n, 4), WorkflowData.asFloats(boxes));
        var scoreHost = HostValue.floats(Shape.of(1, n, classes), WorkflowData.asFloats(scores));
        var b = Tensor.input(boxHost.descriptor());
        var s = Tensor.input(scoreHost.descriptor());
        double iou = number(block, "iou");
        if (iou > 1) throw new IllegalArgumentException("IoU must be between zero and one.");
        var count = HostValue.longs(Shape.scalar(), integer(block, "top"));
        var overlap = HostValue.floats(Shape.scalar(), (float) iou);
        var cutoff = HostValue.floats(Shape.scalar(), (float) number(block, "threshold"));
        var max = Tensor.input(count.descriptor());
        var threshold = Tensor.input(overlap.descriptor());
        var scoreFloor = Tensor.input(cutoff.descriptor());
        var result = Image.nonMaxSuppression(b, s.permute(0, 2, 1), max, threshold, Optional.of(scoreFloor), false);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(result)).withInputs(List.of(b, s, max, threshold, scoreFloor)),
                schema, Map.of(), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        long[] selected;
        try (var session = context.execution().load(artifact).compileInference()) {
            selected = session.run(List.of(boxHost, scoreHost, count, overlap, cutoff)).getFirst().toLongArray();
        }
        var lanes = scoreHost.toFloatArray();
        var labels = labels(block);
        var rows = new ArrayList<List<String>>();
        for (int i = 0; i < selected.length; i += 3) {
            int c = Math.toIntExact(selected[i + 1]), box = Math.toIntExact(selected[i + 2]);
            rows.add(List.of(label(labels, c), Integer.toString(box + 1), WorkflowBasic.format(lanes[box * classes + c])));
        }
        return report("Detections after NMS", List.of("Class", "Box", "Score"), rows);
    }

    private static Node report(String title, List<String> columns, List<List<String>> rows) {
        return new Node(null, null, List.of(new ValuesTable(title, columns, rows)), null);
    }

    private static int extent(Shape shape, int axis) { return Math.toIntExact(((StaticDimension) shape.dimension(axis)).size()); }
    private static String[] labels(Workflow.Block block) { return block.parameters().get("labels").split(",", -1); }
    private static String label(String[] labels, int i) { return i < labels.length && !labels[i].isBlank() ? labels[i].strip() : "" + i; }
    private static Tensor i64(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
    private static Tensor f64(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
}
