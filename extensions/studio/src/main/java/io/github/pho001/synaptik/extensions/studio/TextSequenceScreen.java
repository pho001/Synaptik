package io.github.pho001.synaptik.extensions.studio;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** Reviews next-character examples and connects the confirmed output as a training source. */
final class TextSequenceScreen {
    private enum Setting { REVIEW, SOURCE, COLUMN, HEADER, CONTEXT, BATCH_SIZE, DESTINATION, VALIDATION, END_OF_WORD }

    private TextSequenceScreen() {}

    static TextSequences.Result show(TuiConsole console, String suggestedSource) throws IOException {
        return show(console, suggestedSource, null, false);
    }

    static TextSequences.Result show(TuiConsole console, String suggestedSource, Path vocabulary, boolean validation) throws IOException {
        String file = TuiScreens.promptTextSource(console, "Text or TSV source (UTF-8, F2 browses)", suggestedSource);
        if (file == null || file.isBlank()) return null;
        Path source = Path.of(file).toAbsolutePath().normalize();
        Path destination = source.resolveSibling(source.getFileName().toString().replaceFirst("\\.[^.]+$", "")
                + (validation ? "-validation-sequences" : "-sequences"));
        int column = 1, context = 8, batchSize = 64;
        int percent = 0;
        boolean header = false, endOfWord = false;
        for (;;) {
            var labels = List.of("Review text sequences", "Source file · " + source, "Word column · " + column,
                    "Header row · " + (header ? "Yes" : "No"), "Context length · " + context,
                    "Batch size · " + batchSize, "Output directory · " + destination, "Validation by word (%) · " + percent,
                    "End-of-word token (<EOS>) · " + (endOfWord ? "On" : "Off"));
            var settings = List.of(Setting.values()).stream().filter(setting ->
                    (!validation || setting != Setting.VALIDATION) && (vocabulary == null || setting != Setting.END_OF_WORD)).toList();
            var field = TuiScreens.choose(console, "PREPARE TEXT SEQUENCES / Next character",
                    settings, setting -> labels.get(setting.ordinal()),
                    setting -> setting == Setting.SOURCE ? TuiTheme.Role.TRAINING_DATA : TuiTheme.Role.ACCENT);
            if (field == null) return null;
            switch (field) {
                case SOURCE -> {
                    String value = TuiScreens.promptTextSource(console, "Text or TSV source (UTF-8, F2 browses)", source.toString());
                    if (value != null && !value.isBlank()) source = Path.of(value).toAbsolutePath().normalize();
                }
                case COLUMN -> column = positive(console, "Word column (1-based)", column);
                case HEADER -> header = !header;
                case END_OF_WORD -> endOfWord = !endOfWord;
                case CONTEXT -> context = positive(console, "Context length", context);
                case BATCH_SIZE -> batchSize = positive(console, "Batch size", batchSize);
                case VALIDATION -> {
                    Integer selected = TuiScreens.prompt(console, "Validation by word (0–99%, 0 disables)", Integer.toString(percent), text -> {
                        int value = Integer.parseInt(text.strip());
                        if (value < 0 || value > 99) throw new IllegalArgumentException("Enter a percentage from 0 to 99.");
                        return value;
                    });
                    if (selected != null) percent = selected;
                }
                case DESTINATION -> {
                    String value = TuiScreens.prompt(console, "New output directory (F2 browses)", destination.toString(), true);
                    if (value != null && !value.isBlank()) destination = Path.of(value).toAbsolutePath().normalize();
                }
                case REVIEW -> {
                    try {
                        var request = new TextSequences.Request(source, column, header, context, batchSize, destination, vocabulary, percent, false, endOfWord);
                        var split = ExperimentScreen.prepareFiles(console, "READING TEXT DATA", destination, "Bytes read", (cancelled, progress) -> {
                            if (!Files.isRegularFile(request.source())) throw new IOException("Choose a UTF-8 text or TSV file.");
                            long total = Files.size(request.source());
                            return TextSequences.planSplit(request, cancelled, bytes ->
                                    progress.accept(new ExperimentData.Progress(bytes, total, "Finding characters and counting examples")));
                        });
                        if (split == null || !review(console, split, validation)) continue;
                        long totalBytes = split.training().tensorBytes() + (split.validation() == null ? 0 : split.validation().tensorBytes());
                        var prepared = ExperimentScreen.prepareFiles(console, "CREATING TEXT SEQUENCES", destination, "Tensor bytes prepared",
                                (cancelled, progress) -> TextSequences.create(split, cancelled, bytes ->
                                        progress.accept(new ExperimentData.Progress(bytes, totalBytes, "Writing character batches")), validation));
                        if (prepared != null) return prepared;
                    } catch (IOException | IllegalArgumentException failure) {
                        TuiScreens.text(console, "TEXT SEQUENCES / Check settings", List.of(TuiView.diagnostic(failure)));
                    }
                }
            }
        }
    }

    private static int positive(TuiConsole console, String label, int current) throws IOException {
        Integer next = TuiScreens.prompt(console, label, Integer.toString(current), text -> {
            int value = Integer.parseInt(text.strip());
            if (value < 1) throw new IllegalArgumentException("Enter a positive integer.");
            return value;
        });
        return next == null ? current : next;
    }

    private static boolean review(TuiConsole console, TextSequences.Split split, boolean validation) throws IOException {
        var plan = split.training();
        var request = plan.request();
        var windows = new ArrayList<InspectorContent.Item>();
        plan.preview().forEach(row -> windows.add(new InspectorContent.Note(row)));
        windows.add(new InspectorContent.Note("Dots show left padding (ID 0). Each arrow points to the next character."));
        var content = new InspectorContent.Builder()
                .section("Example windows", windows)
                .section(validation ? "Validation data" : "Training data", List.of(
                        new InspectorContent.Field("Source words", Long.toString(plan.words())),
                        new InspectorContent.Field("Examples", plan.examples() + " · " + plan.batches() + " full batches"),
                        new InspectorContent.Field("Dropped to keep full batches", Long.toString(plan.dropped())),
                        new InspectorContent.Field("Vocabulary size", plan.vocabularySize() + (plan.endOfWord()
                                ? " (includes PAD, UNK and EOS)" : " (includes PAD and UNK)")),
                        new InspectorContent.Field("Inputs", "int32[" + request.batchSize() + "," + request.context() + "]"),
                        new InspectorContent.Field("Targets", "int32[" + request.batchSize() + "]"),
                        new InspectorContent.Field("New directory", request.destination().toString()),
                        new InspectorContent.Note(request.vocabulary() == null ? "Builds a vocabulary from this source."
                                : "Uses training vocabulary " + request.vocabulary() + ". Unknown characters use ID 1 (UNK).")));
        if (split.validation() != null) content.section("Validation data", List.of(
                new InspectorContent.Field("Source words", Long.toString(split.validation().words())),
                new InspectorContent.Field("Examples", split.validation().examples() + " · " + split.validation().batches() + " full batches"),
                new InspectorContent.Field("Dropped to keep full batches", Long.toString(split.validation().dropped())),
                new InspectorContent.Note("Whole words stay in one set. Both files use the training vocabulary. Unknown characters use ID 1 (UNK).")));
        return ExperimentScreen.review(console, "REVIEW TEXT SEQUENCES", content.build(), split.validation() != null
                ? "Create and attach training and validation data" : validation ? "Create and attach validation data" : "Create and attach training data");
    }
}
