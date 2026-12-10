package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.text.TextReaders;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.workbench.io.AtomicFiles;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.FileOutput;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.ValuesTable;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Context;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.AudioDataset;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.DatasetValue;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.Sample;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.Table;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.TensorValue;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.TreeMap;
import java.util.stream.IntStream;

import static io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowBasic.integer;

final class WorkflowData {
    private WorkflowData() {}

    static Node csv(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) throws IOException {
        var path = context.source(block);
        var text = TextReaders.read(path);
        if (text.startsWith("\uFEFF")) text = text.substring(1);
        var rows = parseCsv(text, separator(block));
        if (rows.isEmpty()) throw new IllegalArgumentException("CSV is empty.");
        int width = rows.getFirst().size();
        if (rows.stream().anyMatch(row -> row.size() != width)) throw new IllegalArgumentException("CSV rows have different numbers of columns.");
        var columns = block.parameters().get("header").equals("Yes") ? rows.removeFirst()
                : IntStream.rangeClosed(1, width).mapToObj(i -> "Column " + i).toList();
        var table = new Table(columns, rows);
        return new Node(table, null, List.of(new ValuesTable("Rows · " + rows.size(), columns, rows.stream().limit(100).toList())), null);
    }

    private static ArrayList<List<String>> parseCsv(String text, char delimiter) {
        var rows = new ArrayList<List<String>>();
        var row = new ArrayList<String>();
        var field = new StringBuilder();
        boolean quoted = false, closed = false, pending = false;
        for (int i = 0; i < text.length(); i++) {
            char current = text.charAt(i);
            if (quoted) {
                if (current != '"') field.append(current);
                else if (i + 1 < text.length() && text.charAt(i + 1) == '"') { field.append('"'); i++; }
                else { quoted = false; closed = true; }
            } else if (current == delimiter || current == '\r' || current == '\n') {
                row.add(field.toString());
                field.setLength(0);
                closed = false;
                pending = current == delimiter;
                if (!pending) {
                    if (current == '\r' && i + 1 < text.length() && text.charAt(i + 1) == '\n') i++;
                    rows.add(row);
                    row = new ArrayList<>();
                }
            } else if (current == '"' && field.isEmpty() && !closed) {
                quoted = true;
                pending = true;
            } else {
                if (closed || current == '"') throw new IllegalArgumentException("Invalid quoted CSV field.");
                field.append(current);
                pending = true;
            }
        }
        if (quoted) throw new IllegalArgumentException("Unclosed quoted CSV field.");
        if (pending) {
            row.add(field.toString());
            rows.add(row);
        }
        return rows;
    }

    static Node csvExport(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var value = inputs.get(0);
        if (!(value instanceof Table || value instanceof WorkflowRun.SignalOutput))
            throw new IllegalArgumentException("Connect a table or sampled signal.");
        char delimiter = separator(block);
        var file = new FileOutput("Export CSV…", "data.csv", path -> AtomicFiles.replace(path, temp -> {
            try (var writer = Files.newBufferedWriter(temp)) {
                if (value instanceof Table table) {
                    writeRow(writer, delimiter, table.columns());
                    for (var row : table.rows()) writeRow(writer, delimiter, row);
                } else {
                    var signal = ((WorkflowRun.SignalOutput) value).signal();
                    var row = new ArrayList<>(List.of("time"));
                    row.addAll(signal.channelNames());
                    writeRow(writer, delimiter, row);
                    for (int i = 0; i < signal.frames(); i++) {
                        row.set(0, Double.toString(i / (double) signal.sampleRate()));
                        for (int channel = 0; channel < signal.channels(); channel++)
                            row.set(channel + 1, Double.toString(signal.sampleAt(i * signal.channels() + channel)));
                        writeRow(writer, delimiter, row);
                    }
                }
            }
        }));
        return new Node(null, null, List.of(file), null);
    }

    private static void writeRow(java.io.BufferedWriter writer, char delimiter, List<String> row) throws IOException {
        for (int i = 0; i < row.size(); i++) {
            if (i > 0) writer.write(delimiter);
            var cell = row.get(i);
            if (cell.indexOf(delimiter) >= 0 || cell.indexOf('"') >= 0 || cell.contains("\n") || cell.contains("\r"))
                cell = '"' + cell.replace("\"", "\"\"") + '"';
            writer.write(cell);
        }
        writer.newLine();
    }

    private static char separator(Workflow.Block block) {
        return switch (block.parameters().get("separator")) {
            case "Semicolon" -> ';';
            case "Tab" -> '\t';
            default -> ',';
        };
    }

    static Node signal(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var table = (Table) inputs.get(0);
        var settings = block.parameters();
        int left = column(table, settings.get("left")), right = column(table, settings.get("right"));
        int time = column(table, settings.get("time"));
        int count = table.rows().size(), channels = right < 0 ? 1 : 2;
        if (count < 1 || left < 0 || count > WorkflowSignal.maxAudioFrames(channels))
            throw new IllegalArgumentException("Choose a signal column with a supported number of samples.");
        float rate = integer(block, "rate");
        if (time >= 0) {
            if (count < 2) throw new IllegalArgumentException("Select at least two timestamps.");
            double first = number(table.rows().get(0).get(time));
            double step = (number(table.rows().getLast().get(time)) - first) / (count - 1);
            if (!(step > 0)) throw new IllegalArgumentException("Timestamps must increase.");
            for (int i = 0; i < count; i++) {
                double actual = number(table.rows().get(i).get(time));
                if (Math.abs((actual - first) - i * step) > 1e-4 * step + 4 * Math.ulp(actual))
                    throw new IllegalArgumentException("Timestamps are not uniformly spaced.");
            }
            rate = (float) (1 / step);
        }
        var values = new double[count * channels];
        for (int i = 0; i < count; i++) {
            values[i * channels] = number(table.rows().get(i).get(left));
            if (channels == 2) values[2 * i + 1] = number(table.rows().get(i).get(right));
        }
        return WorkflowRun.stream(new WorkflowSignal.Samples(Set.of(), rate, channels, values));
    }

    static Node tensorFromTable(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var table = (Table) inputs.get(0);
        var columns = columns(table, block.parameters().get("columns"), -1);
        var values = new float[Math.multiplyExact(columns.length, table.rows().size())];
        for (int i = 0; i < table.rows().size(); i++) {
            var row = features(table.rows().get(i), columns);
            System.arraycopy(row, 0, values, i * columns.length, row.length);
        }
        return tensor(HostValue.floats(Shape.of(table.rows().size(), columns.length), values), "Table tensor");
    }

    static Node audioDataset(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) throws IOException {
        var root = context.source(block);
        if (!Files.isDirectory(root)) throw new IllegalArgumentException("Choose a directory with one subfolder per class.");
        List<Path> clips;
        try (var paths = Files.walk(root, 2)) {
            clips = paths.filter(path -> !path.getParent().equals(root) && Files.isRegularFile(path)
                    && path.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".wav")).sorted().toList();
        }
        if (clips.isEmpty()) throw new IllegalArgumentException("Put WAV files in subfolders named after their classes.");
        var counts = new TreeMap<String, Integer>();
        for (var clip : clips) counts.merge(AudioDataset.label(clip), 1, Integer::sum);
        var labels = List.copyOf(counts.keySet());
        var rows = counts.entrySet().stream().map(entry -> List.of(entry.getKey(), entry.getValue().toString())).toList();
        return new Node(new AudioDataset(clips, labels), null,
                List.of(new ValuesTable("Audio dataset", List.of("Class", "WAV files"), rows)), null);
    }

    static Node dataset(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) throws IOException {
        var options = block.parameters();
        DatasetValue value;
        if (inputs.get(0) != null && !options.get("mode").equals("CSV"))
            throw new IllegalArgumentException("Select CSV to use a connected table.");
        if (options.get("mode").equals("CSV")) {
            var table = inputs.get(0) == null ? (Table) csv(block, context, inputs).value() : (Table) inputs.get(0);
            int target = column(table, options.get("target"));
            int[] columns = columns(table, options.get("columns"), target);
            int classes = integer(block, "classes");
            var labels = target < 0 || classes == 0 ? List.<String>of()
                    : table.rows().stream().map(row -> row.get(target)).distinct().sorted().toList();
            if (labels.size() > classes) throw new IllegalArgumentException("Increase the number of one-hot classes.");
            var data = table.rows().stream().map(row -> new Sample(
                    HostValue.floats(Shape.of(columns.length), features(row, columns)),
                    target < 0 ? null : classes == 0 ? HostValue.floats(Shape.of(1), (float) number(row.get(target)))
                            : categorical(labels.indexOf(row.get(target)), classes))).toList();
            value = new DatasetValue(Datasets.memory(data), labels);
        } else {
            var path = context.source(block);
            value = options.get("mode").equals("Images") ? imageDataset(path, integer(block, "width"), integer(block, "height"), integer(block, "classes"))
                    : textDataset(path, options.get("textLabel").equals("Label + tab + text"), integer(block, "classes"));
        }
        return datasetNode(value, "Samples");
    }

    private static DatasetValue imageDataset(Path root, int width, int height, int classes) throws IOException {
        List<Path> images;
        try (var paths = Files.walk(root, 2)) {
            images = paths.filter(Files::isRegularFile).filter(path -> path.getFileName().toString()
                    .toLowerCase(Locale.ROOT).matches(".*\\.(png|jpe?g|bmp|gif|webp)$")).sorted().toList();
        }
        if (images.isEmpty()) throw new IllegalArgumentException("Choose a directory with supported image files.");
        var labels = images.stream().map(path -> path.getParent().getFileName().toString()).distinct().sorted().toList();
        if (classes != 0 && labels.size() > classes) throw new IllegalArgumentException("Increase the number of one-hot classes.");
        var imagesSource = Datasets.images(images);
        var samples = imagesSource.map("workflow-rgb-v1-" + width + "x" + height, (image, context) -> new Sample(
                WorkflowImages.datasetTensor(image, width, height),
                imageTarget(images.get(context.index()), labels, classes)));
        return new DatasetValue(samples, labels);
    }

    private static HostValue imageTarget(Path image, List<String> labels, int classes) {
        int index = labels.indexOf(image.getParent().getFileName().toString());
        return classes == 0 ? HostValue.floats(Shape.of(1), index) : categorical(index, classes);
    }

    static HostValue categorical(int index, int classes) {
        var encoded = new float[classes];
        encoded[index] = 1;
        return HostValue.floats(Shape.of(classes), encoded);
    }

    private static DatasetValue textDataset(Path input, boolean labelled, int classes) throws IOException {
        var lines = new ArrayList<String>();
        if (Files.isDirectory(input)) {
            List<Path> files;
            try (var stream = Files.list(input)) { files = stream.filter(Files::isRegularFile).sorted().toList(); }
            for (var file : files) lines.addAll(TextReaders.lines(file));
        } else lines.addAll(TextReaders.lines(input));
        lines.removeIf(String::isBlank);
        var labels = labelled ? lines.stream().map(WorkflowData::textLabel).distinct().sorted().toList() : List.<String>of();
        if (classes != 0 && labels.size() > classes) throw new IllegalArgumentException("Increase the number of one-hot classes.");
        var dictionary = new LinkedHashMap<String, Integer>();
        var rows = lines.stream().map(line -> {
            String text = labelled ? line.substring(line.indexOf('\t') + 1) : line;
            var words = text.strip().split("\\s+");
            var tokens = new float[words.length];
            for (int i = 0; i < words.length; i++) tokens[i] = dictionary.computeIfAbsent(words[i], ignored -> dictionary.size() + 1);
            int index = labelled ? labels.indexOf(textLabel(line)) : -1;
            var target = index < 0 ? null : classes == 0 ? HostValue.floats(Shape.of(1), index) : categorical(index, classes);
            return new Sample(HostValue.floats(Shape.of(tokens.length), tokens), target);
        }).toList();
        return new DatasetValue(Datasets.memory(rows), 16, 0, labels, List.copyOf(dictionary.keySet()));
    }

    private static String textLabel(String line) {
        int tab = line.indexOf('\t');
        if (tab < 1 || line.substring(0, tab).isBlank() || line.substring(tab + 1).isBlank())
            throw new IllegalArgumentException("Each labelled text line needs a label, a tab and text.");
        return line.substring(0, tab).strip();
    }

    static Node split(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = (DatasetValue) inputs.get(0);
        int training = integer(block, "train"), validation = integer(block, "validation");
        if (training + validation > 100) throw new IllegalArgumentException("Train and validation percentages must total at most 100.");
        int count = source.dataset().size();
        int[] order = IntStream.range(0, count).toArray();
        var random = new Random(integer(block, "seed"));
        for (int i = count - 1; i > 0; i--) {
            int j = random.nextInt(i + 1), value = order[i];
            order[i] = order[j];
            order[j] = value;
        }
        int a = (int) (count * (long) training / 100), b = (int) (count * (long) validation / 100);
        var train = selection(source, order, 0, a);
        var valid = selection(source, order, a, a + b);
        var test = selection(source, order, a + b, count);
        return new Node(null, null, List.of(new ValuesTable("Dataset split", List.of("Partition", "Samples"),
                List.of(List.of("Train", "" + a), List.of("Validation", "" + b), List.of("Test", "" + (count - a - b))))),
                null, Map.of("train", train, "validation", valid, "test", test));
    }

    private static DatasetValue selection(DatasetValue data, int[] order, int first, int end) {
        return new DatasetValue(data.dataset().select(Arrays.copyOfRange(order, first, end)), data.batchSize(), data.padding(), data.labels(), data.words());
    }

    static Node batch(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) throws IOException {
        var source = (DatasetValue) inputs.get(0);
        int size = integer(block, "size"), index = integer(block, "batch");
        int padding = 0;
        if (block.parameters().get("padding").equals("Zero pad")) {
            int length = integer(block, "padLength");
            padding = length == 0 ? sequenceWidth(source) : length;
        }
        var data = new DatasetValue(source.dataset(), size, padding, source.labels(), source.words());
        long start = (long) index * size;
        if (start >= data.dataset().size()) throw new IllegalArgumentException("Batch index is outside the dataset.");
        var first = data.dataset().get((int) start);
        var batch = batch(data, (int) start, false);
        var figures = new ArrayList<Figure>();
        var outputs = new LinkedHashMap<String, WorkflowValue>();
        var previews = new LinkedHashMap<String, List<Figure>>();
        outputs.put("dataset", data);
        var shapes = new ArrayList<List<String>>();
        for (int i = 0; i < first.inputs().size(); i++) {
            var value = batch.get(i);
            String title = i == 0 && first.inputs().size() == 1 ? "Features" : "Input " + (i + 1);
            shapes.add(List.of(title, value.descriptor().toString()));
            if (i < 3) {
                var input = tensor(value, "Batch " + title);
                String port = i == 0 ? "features" : "features" + (i + 1);
                outputs.put(port, new TensorValue(value, data.words()));
                previews.put(port, input.figures());
                figures.addAll(input.figures());
            }
        }
        if (batch.size() > first.inputs().size()) {
            var target = tensor(batch.getLast(), "Batch targets");
            outputs.put("targets", new TensorValue(batch.getLast(), List.of(), data.labels()));
            shapes.add(List.of("Target", batch.getLast().descriptor().toString()));
            previews.put("targets", target.figures());
            figures.addAll(target.figures());
        }
        if (first.inputs().size() > 1)
            figures.addFirst(new ValuesTable("Batch signature", List.of("Tensor", "Type and shape"), shapes));
        return Node.withPreviews("features", outputs, figures, previews);
    }

    static List<HostValue> batch(DatasetValue data, int start, boolean requireTarget) throws IOException {
        int count = Math.min(data.batchSize(), data.dataset().size() - start);
        var columns = new ArrayList<List<HostValue>>();
        var targets = new ArrayList<HostValue>(count);
        for (int i = 0; i < count; i++) {
            var row = data.dataset().get(start + i);
            var features = modelInputs(row, data.padding());
            if (i == 0) features.forEach(value -> columns.add(new ArrayList<>(count)));
            if (features.size() != columns.size())
                throw new IllegalArgumentException("Samples need the same ordered model inputs.");
            for (int input = 0; input < features.size(); input++) columns.get(input).add(features.get(input));
            if (row.target() != null) targets.add(row.target());
        }
        if ((requireTarget && targets.size() != count) || (!targets.isEmpty() && targets.size() != count))
            throw new IllegalArgumentException("Each example in a labelled batch needs a target.");
        var result = new ArrayList<HostValue>(columns.size() + 1);
        columns.forEach(column -> result.add(HostValue.stack(column)));
        if (!targets.isEmpty()) result.add(HostValue.stack(targets));
        return List.copyOf(result);
    }

    static List<HostValue> modelInputs(Sample row, int padding) {
        if (padding == 0) return row.inputs();
        if (row.inputs().size() != 1)
            throw new IllegalArgumentException("Zero padding in Dataset Batch requires a single sequence input.");
        return List.of(pad(row.features(), padding));
    }

    private static int sequenceWidth(DatasetValue data) throws IOException {
        int result = 0;
        for (int i = 0; i < data.dataset().size(); i++) {
            var value = data.dataset().get(i).features();
            if (value.descriptor().shape().rank() != 1) throw new IllegalArgumentException("Zero padding requires rank-one sequences.");
            result = Math.max(result, Math.toIntExact(value.descriptor().shape().elementCount()));
        }
        return result;
    }

    static HostValue pad(HostValue value, int width) {
        if (value.descriptor().shape().rank() != 1 || value.descriptor().dataType() != DataType.FLOAT32)
            throw new IllegalArgumentException("Zero padding requires rank-one FLOAT32 sequences.");
        if (value.descriptor().shape().elementCount() > width)
            throw new IllegalArgumentException("Padded length is shorter than a sample.");
        if (value.descriptor().shape().elementCount() == width) return value;
        return HostValue.floats(Shape.of(width), Arrays.copyOf(value.toFloatArray(), width));
    }

    static String tensorTransformSummary(Workflow.Block block) {
        var options = block.parameters();
        var steps = new ArrayList<String>();
        if (!options.get("axes").isBlank()) steps.add("Permute " + options.get("axes"));
        if (!options.get("meanAxes").isBlank()) steps.add("Mean axes " + options.get("meanAxes"));
        if (!options.get("shape").isBlank()) steps.add("Reshape " + options.get("shape"));
        return String.join(" · ", steps);
    }

    static Node tensorTransform(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = ((TensorValue) inputs.get(0)).tensor();
        var input = Tensor.input(source.descriptor());
        var result = input;
        var options = block.parameters();
        if (!options.get("axes").isBlank()) {
            var axes = Arrays.stream(options.get("axes").split("[ ,]+")).mapToInt(Integer::parseInt).toArray();
            result = result.permute(axes);
        }
        if (!options.get("meanAxes").isBlank()) {
            var axes = Arrays.stream(options.get("meanAxes").strip().split("[ ,]+")).mapToInt(Integer::parseInt).toArray();
            result = result.mean(axes);
        }
        if (!options.get("shape").isBlank()) {
            var shape = Arrays.stream(options.get("shape").split("[ ,]+")).mapToLong(Long::parseLong).toArray();
            result = result.reshape(shape);
        }
        if (!options.get("dtype").equals("Keep")) result = result.cast(DataType.valueOf(options.get("dtype")));
        var value = result == input ? source : context.execution().compute(result, Map.of(input, source));
        var preview = tensor(value, "Tensor");
        var supplied = (TensorValue) inputs.get(0);
        return new Node(new TensorValue(value, supplied.words(), supplied.labels()), null, preview.figures(), null);
    }

    static Node tensor(HostValue value, String title) {
        var shape = value.descriptor().shape();
        int count = (int) Math.min(20, shape.elementCount());
        var type = value.descriptor().dataType();
        if (!(type == DataType.FLOAT32 || type == DataType.FLOAT64 || type == DataType.INT32 || type == DataType.INT64))
            return new Node(new TensorValue(value), null, List.of(), null);
        int width = type.bitWidth() / Byte.SIZE;
        var bytes = value.data().asSlice(0, (long) count * width);
        var preview = HostValue.copyOf(value.descriptor().withShape(Shape.of(count)), bytes);
        var rows = IntStream.range(0, count).mapToObj(i -> List.of(Integer.toString(i), cell(preview, i))).toList();
        return new Node(new TensorValue(value), null, List.of(new ValuesTable(title, List.of("Index", "Value"), rows)), null);
    }

    private static String cell(HostValue value, int i) {
        return switch (value.descriptor().dataType()) {
            case FLOAT32 -> WorkflowBasic.format(value.toFloatArray()[i]);
            case FLOAT64 -> WorkflowBasic.format(value.toDoubleArray()[i]);
            case INT32 -> Integer.toString(value.toIntArray()[i]);
            case INT64 -> Long.toString(value.toLongArray()[i]);
            default -> "—";
        };
    }

    static Node datasetNode(DatasetValue data, String label) {
        var figures = new ArrayList<Figure>();
        figures.add(new ValuesTable("Dataset", List.of(label), List.of(List.of("" + data.dataset().size()))));
        if (!data.labels().isEmpty()) figures.add(new ValuesTable("Class labels", List.of("Index", "Label"),
                IntStream.range(0, data.labels().size()).mapToObj(i -> List.of("" + i, data.labels().get(i))).toList()));
        return new Node(data, null, figures, null);
    }

    private static int[] columns(Table table, String keys, int excluded) {
        var selected = keys.isBlank() ? IntStream.range(0, table.columns().size()).filter(i -> i != excluded).toArray()
                : Arrays.stream(keys.split(",")).map(String::strip).mapToInt(name -> column(table, name)).toArray();
        if (selected.length == 0 || Arrays.stream(selected).anyMatch(i -> i < 0 || i == excluded))
            throw new IllegalArgumentException("Select nonempty feature columns separate from the target.");
        return selected;
    }

    private static int column(Table table, String name) {
        if (name.isBlank()) return -1;
        int index = table.columns().indexOf(name);
        if (index >= 0) return index;
        try { index = Integer.parseInt(name) - 1; }
        catch (NumberFormatException ignored) { index = -1; }
        if (index < 0 || index >= table.columns().size()) throw new IllegalArgumentException("Unknown column " + name);
        return index;
    }

    private static float[] features(List<String> row, int[] columns) {
        var values = new float[columns.length];
        for (int i = 0; i < values.length; i++) values[i] = (float) number(row.get(columns[i]));
        return values;
    }

    static float[] floats(String text, int count) {
        var fields = text.strip().split("[ ,]+");
        if (fields.length != count) throw new IllegalArgumentException("Expected " + count + " values.");
        var result = new float[count];
        for (int i = 0; i < count; i++) result[i] = (float) number(fields[i]);
        return result;
    }

    static float[] asFloats(HostValue value) {
        if (value.descriptor().dataType() == DataType.FLOAT32) return value.toFloatArray();
        if (value.descriptor().dataType() == DataType.FLOAT64) {
            var source = value.toDoubleArray();
            var result = new float[source.length];
            for (int i = 0; i < source.length; i++) result[i] = (float) source[i];
            return result;
        }
        throw new IllegalArgumentException("Connect a float32 or float64 tensor.");
    }

    private static double number(String text) {
        double value = Double.parseDouble(text.strip());
        if (!Double.isFinite(value)) throw new IllegalArgumentException("Expected a finite numeric cell.");
        return value;
    }
}
