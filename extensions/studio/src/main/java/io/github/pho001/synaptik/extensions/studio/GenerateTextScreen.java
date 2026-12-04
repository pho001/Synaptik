package io.github.pho001.synaptik.extensions.studio;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

/** Setup and results for next-character models using a prepared Studio vocabulary. */
final class GenerateTextScreen {
    private enum Field { GENERATE, PREFIX, VOCABULARY, SAMPLES, MAXIMUM, SELECTION, TEMPERATURE, SEED }

    private GenerateTextScreen() {}

    static void show(TuiConsole console, ArtifactInspection.Opened opened, InteractiveInference.Device device,
                     Path suggestedVocabulary) throws IOException {
        Path vocabulary = suggestedVocabulary;
        String prefix = "";
        int samples = 10, maximum = 16;
        var selection = TextGeneration.Selection.SAMPLE;
        double temperature = 1;
        long seed = 0;
        for (;;) {
            var labels = List.of("Generate", "Prefix · " + (prefix.isEmpty() ? "(empty)" : prefix),
                    "Vocabulary · " + (vocabulary == null ? "Choose a vocabulary.tsv" : vocabulary),
                    "Samples · " + samples, "Max new characters · " + maximum, "Selection · " + mode(selection),
                    "Temperature · " + temperature, "Random seed · " + seed);
            var fields = selection == TextGeneration.Selection.SAMPLE ? List.of(Field.values())
                    : List.of(Field.GENERATE, Field.PREFIX, Field.VOCABULARY, Field.SAMPLES, Field.MAXIMUM, Field.SELECTION);
            var field = TuiScreens.choose(console, "PREDICT / Generate text", fields, value -> labels.get(value.ordinal()));
            if (field == null) return;
            switch (field) {
                case PREFIX -> {
                    String value = TuiScreens.prompt(console, "Prefix (empty starts with padding)", prefix, false);
                    if (value != null) prefix = value;
                }
                case VOCABULARY -> {
                    Path value = TuiFiles.choose(console, vocabulary == null ? "" : vocabulary.toString(), false);
                    if (value != null) vocabulary = value;
                }
                case SAMPLES -> samples = number(console, "Samples (1–256)", samples, 256);
                case MAXIMUM -> maximum = number(console, "Max new characters (1–512)", maximum, 512);
                case SELECTION -> {
                    var value = TuiScreens.choose(console, "Character selection", List.of(TextGeneration.Selection.values()), GenerateTextScreen::mode);
                    if (value != null) selection = value;
                }
                case TEMPERATURE -> {
                    Double value = TuiScreens.prompt(console, "Temperature", Double.toString(temperature), text -> {
                        double parsed = Double.parseDouble(text.strip());
                        if (!Double.isFinite(parsed) || parsed <= 0) throw new IllegalArgumentException("Enter a positive, finite temperature.");
                        return parsed;
                    });
                    if (value != null) temperature = value;
                }
                case SEED -> {
                    Long value = TuiScreens.prompt(console, "Random seed", Long.toString(seed), text -> Long.parseLong(text.strip()));
                    if (value != null) seed = value;
                }
                case GENERATE -> {
                    if (vocabulary == null) {
                        Path value = TuiFiles.choose(console, "", false);
                        if (value == null) continue;
                        vocabulary = value;
                    }
                    var settings = new TextGeneration.Settings(prefix, samples, maximum, selection, temperature, seed);
                    try { generate(console, opened, device, vocabulary, settings); }
                    catch (IOException | IllegalArgumentException | IllegalStateException failure) {
                        TuiScreens.text(console, "GENERATE TEXT / Check setup", List.of(TuiView.diagnostic(failure)));
                    }
                }
            }
        }
    }

    private static void generate(TuiConsole console, ArtifactInspection.Opened opened, InteractiveInference.Device device,
                                 Path vocabulary, TextGeneration.Settings settings) throws IOException {
        var result = InteractiveInference.run(console, "PREDICT / Generating text", (cancelled, progress) -> {
            var inference = Workflow.inferenceGraph(opened.document().model());
            var generator = new TextGeneration(ArtifactInspection.publicInputs(inference), TextSequences.readVocabulary(vocabulary), settings);
            if (inference.forwardOutputCount() == 0) throw new IllegalArgumentException("Text generation requires a model output with character logits.");
            var graph = inference.graph();
            generator.checkOutput(graph.graph().value(graph.forwardOutputs().getFirst()).descriptor());
            return InteractiveInference.infer(opened, device, generator.example(), generator.batch(), "studio.generate-text.v1",
                    cancelled, progress, session -> generator.generate(input -> session.run(List.of(input)).getFirst(), cancelled, progress));
        });
        if (result == null) return;
        var rows = new java.util.ArrayList<List<String>>();
        for (int i = 0; i < result.size(); i++) {
            var sample = result.get(i);
            rows.add(List.of(Integer.toString(i + 1), sample.text(), sample.ended() ? "End of word" : "Character limit"));
        }
        var content = new InspectorContent.Builder().section("Generated text", List.of(
                new InspectorContent.Table(List.of("Sample", "Text", "Stopped at"), rows))).build();
        TuiScreens.structured(console, "PREDICT / Text result", content);
    }

    private static int number(TuiConsole console, String title, int current, int max) throws IOException {
        Integer value = TuiScreens.prompt(console, title, Integer.toString(current), text -> {
            int parsed = Integer.parseInt(text.strip());
            if (parsed < 1 || parsed > max) throw new IllegalArgumentException("Enter a value from 1 to " + max + ".");
            return parsed;
        });
        return value == null ? current : value;
    }

    private static String mode(TextGeneration.Selection selection) {
        return selection == TextGeneration.Selection.SAMPLE ? "Sample" : "Greedy";
    }
}
