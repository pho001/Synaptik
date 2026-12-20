package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.run.data.BatchSource;
import io.github.pho001.synaptik.execution.run.data.BatchSourceState;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** Detached preview built entirely on a worker-owned source, never the runner's source. */
final class DataPreview {
    private DataPreview() {}

    record Preview(List<String> lines, List<String> source, List<String> schema,
                   List<String> values, List<String> pipeline) {
        Preview {
            lines = List.copyOf(lines); source = List.copyOf(source); schema = List.copyOf(schema);
            values = List.copyOf(values); pipeline = List.copyOf(pipeline);
        }
        Preview(List<String> lines) { this(lines, lines, List.of(), List.of(), List.of()); }
    }

    static Preview load(Path data, Path pipeline, Path model, Path run, boolean validation,
                        long seed, boolean shuffle, int maxValues) throws IOException {
        return load(data, pipeline, model, run, validation, seed, shuffle, maxValues, false);
    }

    static Preview load(Path data, Path pipeline, Path model, Path run, boolean validation,
                        long seed, boolean shuffle, int maxValues, boolean showVocabularyOnMismatch) throws IOException {
        return load(data, pipeline, model, run, validation, seed, shuffle, maxValues, showVocabularyOnMismatch, null);
    }

    static Preview load(Path data, Path pipeline, Path model, Path run, boolean validation,
                        long seed, boolean shuffle, int maxValues, boolean showVocabularyOnMismatch, ModelArtifact pendingModel) throws IOException {
        checkLimit(maxValues);
        if ((data == null) == (pipeline == null)) {
            throw new IllegalArgumentException("Specify exactly one batch data file or pipeline configuration");
        }
        if (model != null && run != null) throw new IllegalArgumentException("Specify at most one model or saved run");
        RunCheckpoint saved = run == null ? null : TrainingConfiguration.load(run);
        ModelArtifact artifact = saved != null ? saved.model() : pendingModel != null ? pendingModel : model == null ? null : StudioArtifact.loadModel(model);
        PipelineConfig config = pipeline == null ? null : PipelineConfig.load(pipeline);
        try (var opened = config == null
                ? DataSources.open(data, null, saved != null || validation, validation ? 0 : seed, !validation && shuffle)
                : DataSources.open(config)) {
            var source = new ArrayList<>(opened.description());
            source.add(validation ? "Validation preview" : "Training preview");
            if (config == null) reportVocabulary(data, source);
            var schema = new ArrayList<String>();
            if (artifact == null) schema.add("Model compatibility has not been checked; no model or saved run was selected.");
            else {
                try { schema.addAll(RunPreparation.checkInputs(artifact, opened.source(), validation)); }
                catch (IllegalArgumentException mismatch) {
                    if (!showVocabularyOnMismatch) throw mismatch;
                    schema.add("Error: " + mismatch.getMessage());
                }
            }
            if (saved != null) {
                BatchSourceState cursor = validation ? saved.validationSource().orElseThrow(
                        () -> new IllegalArgumentException("Saved run has no validation source cursor")) : saved.source();
                restore(opened.source(), cursor);
                source.add("Restored saved " + (validation ? "validation" : "training") + " source cursor");
            }
            List<String> names = config == null ? List.of() : config.inputNames();
            var peek = peek(opened.source(), names, maxValues);
            source.addAll(peek.source()); schema.addAll(peek.schema());
            var pipelineLines = config == null ? serializedBatchDetails(opened.source())
                    : pipelineDetails(config);
            var lines = new ArrayList<>(source);
            lines.addAll(schema); lines.addAll(peek.values()); lines.addAll(pipelineLines);
            return new Preview(lines, source, schema, peek.values(), pipelineLines);
        }
    }

    static Preview loadPrediction(CliOptions options) throws IOException {
        checkLimit(options.view().limit());
        var model = ArtifactInspection.open(options.model()).document().model();
        try (var opened = DataSources.open(options.data(), null, false, 0, false)) {
            var source = new ArrayList<>(opened.description());
            source.add("Prediction input preview");
            reportVocabulary(options.data(), source);
            var schema = new ArrayList<String>();
            var signatures = opened.source().inputSignatures();
            try {
                Workflow.checkPredictionSignatures(model, signatures);
                schema.add(signatures.size() == 1 ? "Input signature matches the model's inference ports."
                        : "All input signatures match the model's inference ports.");
            } catch (IllegalArgumentException mismatch) {
                schema.add("Error: " + mismatch.getMessage());
            }
            var peek = peek(opened.source(), List.of(), options.view().limit());
            source.addAll(peek.source());
            schema.addAll(peek.schema());
            var pipelineLines = serializedBatchDetails(opened.source());
            var lines = new ArrayList<>(source);
            lines.addAll(schema);
            lines.addAll(peek.values());
            lines.addAll(pipelineLines);
            return new Preview(lines, source, schema, peek.values(), pipelineLines);
        }
    }

    private static boolean reportVocabulary(Path batches, List<String> source) {
        try {
            var size = TextSequences.vocabularySize(batches);
            size.ifPresent(value -> source.add("Vocabulary size: " + value + " (includes PAD and UNK)"));
            return size.isPresent();
        } catch (IOException failure) {
            source.add("Vocabulary size: unavailable (" + TuiView.diagnostic(failure) + ")");
            return false;
        }
    }

    private static List<String> serializedBatchDetails(BatchSource source) {
        return List.of(source.inputSignatures().size() == 1 ? "Fixed serialized batches." : "Variable-signature serialized batches.",
                "Tensor types, shapes and batch sizes are stored in the file.",
                "No reader, tokenizer or transformation pipeline is declared.");
    }

    private static List<String> pipelineDetails(PipelineConfig config) throws IOException {
        var lines = new ArrayList<String>();
        lines.add("Pipeline: " + config.summary());
        lines.add("Configured input order: " + config.inputNames());
        lines.add("Batch size, sampler, tokenizer and transforms are defined by the pipeline configuration.");
        var manifest = config.sampleRows();
        int count = Math.min(2, manifest.size());
        // Numeric lanes already come from the current batch. Listing other
        // manifest rows must not decode them or reject a valid current batch.
        var decoded = "numeric".equals(config.configuration().get("reader"))
                ? List.<PipelineConfig.PreviewSample>of() : config.previewSamples(count, 256);
        lines.add("Source examples in manifest order (not current-batch membership):");
        for (int i = 0; i < count; i++) {
            lines.add("sample[" + i + "] " + manifest.get(i).path());
            if (decoded.isEmpty()) continue;
            switch (decoded.get(i)) {
                case PipelineConfig.TextPreview text -> {
                    lines.add("  raw text: \"" + escapeText(text.prefix()) + "\"" + (text.truncated() ? " (truncated)" : ""));
                    lines.add("  tokenizer=whitespace; Values shows token IDs for the current batch, not these manifest examples");
                }
                case PipelineConfig.ImagePreview image -> {
                    lines.add("  decoded image: " + image.sourceWidth() + "x" + image.sourceHeight()
                            + "; channels=4 ARGB8 sRGB; pipeline channels=3 RGB");
                    lines.add("  output: " + image.outputWidth() + "x" + image.outputHeight() + "; layout=" + image.layout()
                            + "; resize=" + image.resize() + "; scale=" + image.scale() + "; offset=" + image.offset()
                            + "; horizontal flip probability=" + image.horizontalFlipProbability());
                }
                case PipelineConfig.NumericPreview ignored -> {} // Numeric lanes are displayed for the current batch.
            }
        }
        if (manifest.size() > count) lines.add("Further source examples omitted (" + manifest.size() + " total)");
        return List.copyOf(lines);
    }

    private static String escapeText(String text) {
        var escaped = new StringBuilder(text.length());
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            switch (c) {
                case '\\', '"' -> escaped.append('\\').append(c);
                case '\n' -> escaped.append("\\n");
                case '\r' -> escaped.append("\\r");
                case '\t' -> escaped.append("\\t");
                default -> {
                    if (Character.isISOControl(c)) escaped.append(String.format("\\u%04x", (int) c));
                    else escaped.append(c);
                }
            }
        }
        return escaped.toString();
    }

    /** Complete provider admission before replacing this independently owned source's cursor. */
    private static void restore(BatchSource source, BatchSourceState cursor) {
        try {
            source.prepareRestore(cursor).run();
        } catch (IllegalArgumentException | UnsupportedOperationException failure) {
            throw new IllegalArgumentException("Cannot restore saved preview source: " + failure.getMessage(), failure);
        }
    }

    /** Owner-thread primitive; no advance, nextEpoch, cursor mutation or source ownership transfer. */
    static Preview peek(BatchSource source, List<String> names, int maxValues) throws IOException {
        checkLimit(maxValues);
        var before = source.snapshot();
        var sourceLines = new ArrayList<String>();
        var schemaLines = new ArrayList<String>();
        var valueLines = new ArrayList<String>();
        sourceLines.add("Source kind: " + before.kind());
        sourceLines.add("Source identity: " + before.identity());
        sourceLines.add("Cursor: epoch=" + before.epoch() + "; batch=" + before.position()
                + "/" + source.batchesPerEpoch() + "; examples/epoch=" + source.examplesPerEpoch());
        var signatures = source.inputSignatures();
        for (int signature = 0; signature < signatures.size(); signature++) {
            var inputs = signatures.get(signature);
            schemaLines.add("Signature " + signature + ":");
            for (int input = 0; input < inputs.size(); input++) {
                schemaLines.add("  " + name(input, names) + ": " + inputs.get(input));
            }
        }
        try {
            var batch = source.peek();
            if (batch == null) {
                valueLines.add("EOF: current epoch is exhausted; preview does not start the next epoch");
            } else {
                var descriptors = batch.inputs().stream().map(io.github.pho001.synaptik.execution.HostValue::descriptor).toList();
                if (!signatures.contains(descriptors)) {
                    throw new IOException("Preview batch descriptors differ from every declared source signature");
                }
                valueLines.add("Current batch: examples=" + batch.examples());
                for (int input = 0; input < batch.inputs().size(); input++) {
                    valueLines.addAll(TensorValues.preview(name(input, names), batch.inputs().get(input), maxValues));
                }
            }
        } finally {
            if (!before.equals(source.snapshot())) {
                throw new IOException("Data source changed its cursor or sampler state during non-consuming preview");
            }
        }
        sourceLines.add("Cursor and sampler state unchanged");
        var lines = new ArrayList<>(sourceLines);
        lines.addAll(schemaLines); lines.addAll(valueLines);
        return new Preview(lines, sourceLines, schemaLines, valueLines, List.of());
    }

    private static String name(int input, List<String> names) {
        return "input[" + input + "]" + (input < names.size() ? " " + names.get(input) : "");
    }

    private static void checkLimit(int maxValues) {
        if (maxValues < 0 || maxValues > 256) throw new IllegalArgumentException("Preview value limit must be in [0,256]");
    }
}
