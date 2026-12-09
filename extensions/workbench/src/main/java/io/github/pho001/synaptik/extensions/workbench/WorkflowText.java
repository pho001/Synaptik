package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.data.text.TextReadLimits;
import io.github.pho001.synaptik.data.text.TextReaders;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.InferenceSession;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.ValuesTable;
import io.github.pho001.synaptik.extensions.workbench.WorkflowRun.Context;
import io.github.pho001.synaptik.extensions.workbench.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.WorkflowValue.Table;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ThreadLocalRandom;
import java.util.function.Consumer;

final class WorkflowText {
    static final List<String> RESERVED = List.of("<PAD>", "<BOS>", "<EOS>", "<UNK>");
    static final int PAD = 0, BOS = 1, EOS = 2, UNK = 3;
    static final long MAX_LOGITS = 4_194_304;
    private static final String VOCABULARY = "workbench.characterVocabulary";

    private WorkflowText() {}

    static Node generate(Workflow.Block block, Context context, Node[] inputs) throws IOException {
        if (inputs[1] == null && block.file().isBlank()) throw new IllegalArgumentException("Connect or choose a character vocabulary.");
        var vocabulary = inputs[1] == null ? vocabulary(WorkflowFiles.source(block, context))
                : ((WorkflowValue.Vocabulary) inputs[1].value()).tokens();
        var model = WorkflowModels.model(inputs[0]).model();
        checkVocabulary(model, vocabulary, inputs[1] != null);
        var generation = new Generation(model, vocabulary, WorkflowBasic.integer(block, "seed"));
        return generate(block, context.execution(), generation, context.progress());
    }

    record Generation(ModelArtifact model, List<String> vocabulary, int seed) {
        Generation { vocabulary = List.copyOf(vocabulary); }
    }

    static Node regenerate(Workflow.Block block, Generation previous, Consumer<String> progress) {
        int seed = ThreadLocalRandom.current().nextInt(Integer.MAX_VALUE);
        if (seed >= previous.seed()) seed++;
        try (var runtime = Runtimes.open()) {
            return generate(block, Execution.on(runtime), new Generation(previous.model(), previous.vocabulary(), seed), progress);
        }
    }

    private static Node generate(Workflow.Block block, Execution execution, Generation generation, Consumer<String> progress) {
        var vocabulary = generation.vocabulary();
        var prefix = normalize(block.parameters().get("prefix"));
        try (var session = execution.load(generation.model()).polymorphic().compileInference()) {
            var arguments = session.inputTypes();
            if (arguments.size() != 2 || !(arguments.getFirst() instanceof ValueType.Tensor tokens)
                    || !(arguments.getLast() instanceof ValueType.Tensor mask))
                throw new IllegalArgumentException("Text generation requires token IDs and a validity mask.");
            var shape = tokens.descriptor().shape();
            if (tokens.descriptor().dataType() != DataType.INT64 || !shape.isFullyStatic() || shape.rank() != 2
                    || !mask.descriptor().equals(new TensorDescriptor(DataType.BOOL, shape)))
                throw new IllegalArgumentException("Use an INT64 [batch, context] input and a matching BOOL validity mask.");
            var dimensions = shape.toLongArray();
            if (dimensions[0] == 0 || dimensions[1] < 2 || shape.elementCount() > MAX_LOGITS / vocabulary.size())
                throw new IllegalArgumentException("Model batch, context or vocabulary exceeds the text generation limit.");
            int batch = (int) dimensions[0], window = (int) dimensions[1];
            var logits = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.of(batch, window, vocabulary.size())));
            if (session.outputTypes().isEmpty() || !session.outputTypes().getFirst().equals(logits))
                throw new IllegalArgumentException("The first model output must be FLOAT32 [batch, context, vocabulary] with the selected vocabulary size.");
            if (prefix.codePointCount(0, prefix.length()) >= window - 1)
                throw new IllegalArgumentException("Prefix is too long for the model's context.");
            var ids = prefix.codePoints().mapToLong(character -> {
                var token = Character.toString(character);
                int id = vocabulary.indexOf(token);
                if (id == -1) throw new IllegalArgumentException("Prefix character is missing from the vocabulary: " + token);
                return id;
            }).toArray();
            var rows = words(block, session, generation, shape, batch, window, prefix, ids, progress);
            var columns = List.of("Word", "Stopped at");
            var table = new Table(columns, rows);
            return new Node(table, null, List.of(new ValuesTable("Generated words", columns, rows, true)), null,
                    Map.of(), false, generation);
        }
    }

    static ModelArtifact bindVocabulary(ModelArtifact model, List<String> vocabulary) {
        var metadata = model.program().metadata().orElseGet(() -> new ModelMetadata("", "", "", "", 0, "", Map.of(), "", Map.of()));
        var properties = new HashMap<>(metadata.properties());
        properties.put(VOCABULARY, vocabularyOrder(vocabulary));
        var updated = new ModelMetadata(metadata.graphName(), metadata.producerName(), metadata.producerVersion(),
                metadata.sourceDomain(), metadata.sourceVersion(), metadata.document(), properties, metadata.graphDocument(), metadata.graphProperties());
        return new ModelArtifact(model.program().withMetadata(updated), model.state(), model.storedValues());
    }

    static void checkVocabulary(ModelArtifact model, List<String> vocabulary, boolean required) {
        var saved = model.program().metadata().map(metadata -> metadata.properties().get(VOCABULARY)).orElse(null);
        if (saved == null && required)
            throw new IllegalArgumentException("The model has no saved character vocabulary to verify.");
        if (saved != null && !saved.equals(vocabularyOrder(vocabulary)))
            throw new IllegalArgumentException("The character vocabulary must match the model's tokens in the same order.");
    }

    private static String vocabularyOrder(List<String> vocabulary) {
        // The reserved IDs are fixed, and each remaining ID contains exactly one code point.
        return String.join("", vocabulary.subList(RESERVED.size(), vocabulary.size()));
    }

    static String normalize(String text) {
        return Normalizer.normalize(text.strip().toLowerCase(Locale.ROOT), Normalizer.Form.NFC);
    }

    static List<String> vocabulary(Path path) throws IOException {
        var text = TextReaders.read(path, StandardCharsets.UTF_8, new TextReadLimits(65_536, 65_536));
        var tokens = text.lines().toList();
        if (tokens.size() <= RESERVED.size() || !tokens.subList(0, RESERVED.size()).equals(RESERVED))
            throw new IllegalArgumentException("Choose the model's character vocabulary starting with <PAD>, <BOS>, <EOS> and <UNK>.");
        var seen = new HashSet<String>();
        for (var token : tokens.subList(RESERVED.size(), tokens.size())) {
            if (token.codePointCount(0, token.length()) != 1 || !seen.add(token))
                throw new IllegalArgumentException("The vocabulary must contain one unique character per line after the reserved tokens.");
        }
        return tokens;
    }

    private static List<List<String>> words(Workflow.Block block, InferenceSession session, Generation generation,
                                           Shape shape, int batch, int window, String prefix, long[] prefixIds, Consumer<String> progress) {
        var vocabulary = generation.vocabulary();
        var rows = new ArrayList<List<String>>();
        var random = new Random(generation.seed());
        int samples = WorkflowBasic.integer(block, "samples");
        int end = prefixIds.length + Math.min(WorkflowBasic.integer(block, "characters"), window - 1 - prefixIds.length);
        double temperature = WorkflowBasic.number(block, "temperature");
        int classes = vocabulary.size();
        while (rows.size() < samples) {
            int count = Math.min(batch, samples - rows.size());
            var ids = new long[batch * window];
            var mask = new boolean[batch][window];
            var words = new StringBuilder[count];
            var ended = new boolean[count];
            for (int row = 0; row < batch; row++) {
                int start = row * window;
                ids[start] = BOS;
                System.arraycopy(prefixIds, 0, ids, start + 1, prefixIds.length);
                Arrays.fill(mask[row], 0, prefixIds.length + 1, true);
                if (row < count) words[row] = new StringBuilder(prefix);
            }
            int remaining = count;
            for (int position = prefixIds.length; position < end && remaining != 0; position++) {
                progress.accept("Generating words " + (rows.size() + 1) + "–" + (rows.size() + count) + " of " + samples + "…");
                var logits = session.run(List.of(HostValue.longs(shape, ids), HostValue.fromNestedArray(mask))).getFirst().toFloatArray();
                for (int row = 0; row < count; row++) {
                    if (ended[row]) continue;
                    int slot = row * window + position;
                    int next = sample(logits, slot * classes, classes, position != 0, temperature, random);
                    if (next == EOS) {
                        ended[row] = true;
                        remaining--;
                    } else {
                        words[row].append(vocabulary.get(next));
                        ids[slot + 1] = next;
                        mask[row][position + 1] = true;
                    }
                }
            }
            for (int row = 0; row < count; row++) rows.add(List.of(words[row].toString(), ended[row] ? "End of word" : "Character limit"));
        }
        return rows;
    }

    private static int sample(float[] logits, int offset, int classes, boolean allowEnd, double temperature, Random random) {
        int best = -1;
        double maximum = Double.NEGATIVE_INFINITY;
        // Gumbel-max samples the temperature-scaled softmax directly from its logits.
        for (int id = allowEnd ? EOS : RESERVED.size(); id < classes; id++) {
            if (id == UNK) continue;
            double logit = logits[offset + id];
            if (!Double.isFinite(logit)) throw new IllegalArgumentException("The model returned a non-finite character score.");
            double score = logit / temperature - Math.log(-Math.log(random.nextDouble(Double.MIN_VALUE, 1.0)));
            if (score > maximum) {
                best = id;
                maximum = score;
            }
        }
        return best;
    }
}
