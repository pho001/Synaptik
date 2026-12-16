package io.github.pho001.synaptik.examples;

import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.data.sequence.PaddingSide;
import io.github.pho001.synaptik.data.sequence.SequenceAxisOrder;
import io.github.pho001.synaptik.data.text.TextReaders;
import io.github.pho001.synaptik.data.text.TextSequenceBatcher;
import io.github.pho001.synaptik.data.text.WhitespaceTokenizer;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.embedding.EmbeddingRow;
import io.github.pho001.synaptik.execution.embedding.EmbeddingSources;
import io.github.pho001.synaptik.execution.embedding.MissingTokens;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.RunCheckpoints;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunTrace;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.data.BatchSources;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.layers.EmbeddingWeights;
import io.github.pho001.synaptik.nn.layers.Layers;
import io.github.pho001.synaptik.nn.layers.transformer.Positions;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerEncoder;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.training.Adam;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Properties;
import java.util.Set;
import java.util.TreeSet;

/** Small supervised demonstration, not an accuracy benchmark. No network or synthetic vectors. */
public final class TextClassifier {
    private static final String DEMO = "/text-classification/demo.tsv";
    private static final String CONFIG = "config.properties";
    private static final String RUN = "training.synrun";
    private static final String MODEL = "training.synmodel";
    private static final String INFERENCE = "inference.synmodel";

    private TextClassifier() {}

    public static void main(String[] args) throws Exception {
        if (args.length == 0 || List.of(args).contains("--help")) {
            help();
            return;
        }
        Arguments options = new Arguments(args);
        switch (args[0]) {
            case "train" -> train(options);
            case "resume" -> resume(options);
            case "infer" -> infer(options);
            default -> throw new IllegalArgumentException("Unknown command: " + args[0] + "; use --help");
        }
    }

    private static void train(Arguments args) throws Exception {
        args.allow("embeddings", "output", "data", "epochs", "batch-size", "max-length", "seed",
                "learning-rate", "dropout", "positions", "precision", "fine-tune-embeddings", "stop-after-batches");
        Path vectors = args.requiredPath("embeddings");
        Path output = args.requiredPath("output");
        if (Files.exists(output.resolve(CONFIG)))
            throw new IllegalArgumentException("Output already contains a run; use resume or a new directory");
        List<String> lines;
        if (args.has("data")) lines = TextReaders.lines(args.requiredPath("data"));
        else try (var input = TextClassifier.class.getResourceAsStream(DEMO)) {
            if (input == null) throw new IOException("Missing bundled demo corpus");
            lines = TextReaders.lines(input);
        }
        List<Example> examples = parseExamples(lines);
        List<String> labels = examples.stream().map(Example::label).distinct().sorted().toList();
        if (labels.size() < 2) throw new IllegalArgumentException("Classification requires at least two labels");
        var words = new TreeSet<String>();
        for (Example example : examples) words.addAll(List.of(example.text().strip().split("\\p{javaWhitespace}+")));
        WhitespaceTokenizer tokenizer = WhitespaceTokenizer.of(List.copyOf(words));
        Properties config = new Properties();
        config.setProperty("format", "synaptik-text-classifier-v1");
        config.setProperty("epochs", args.value("epochs", "30"));
        config.setProperty("batch-size", args.value("batch-size", "8"));
        config.setProperty("max-length", args.value("max-length", "16"));
        config.setProperty("seed", args.value("seed", "42"));
        config.setProperty("learning-rate", args.value("learning-rate", "0.003"));
        config.setProperty("dropout", args.value("dropout", "0.1"));
        config.setProperty("positions", args.value("positions", "learned"));
        config.setProperty("precision", args.value("precision", "FLOAT32").toUpperCase(Locale.ROOT));
        config.setProperty("fine-tune-embeddings", args.value("fine-tune-embeddings", "false"));
        validate(config);
        System.out.println("Loading external GloVe text: " + vectors);
        EmbeddingWeights weights = EmbeddingSources.glove(vectors).alignTo(tokenizer)
                .padding(EmbeddingRow.zero()).unknown(EmbeddingRow.mean())
                .missingTokens(MissingTokens.USE_UNKNOWN).load();
        config.setProperty("embedding-width", Integer.toString(weights.embeddingSize()));
        Model model = classifier(weights, labels.size(), config);
        // Validate the complete source before writing assets or starting native execution.
        try (var source = source(examples, tokenizer, labels, config, args.stopAfter())) {
            Files.createDirectories(output);
            Files.write(output.resolve("vocabulary.txt"), tokenizer.ordinaryTokens(), StandardCharsets.UTF_8);
            Files.write(output.resolve("labels.txt"), labels, StandardCharsets.UTF_8);
            Files.write(output.resolve("train.tsv"), lines, StandardCharsets.UTF_8);
            try (var stream = Files.newOutputStream(output.resolve(CONFIG))) {
                config.store(stream, "Exact whitespace tokenizer; labelled demo, not a benchmark");
            }
            System.out.printf(Locale.ROOT, "examples=%d labels=%s vocabulary=%d embedding-width=%d trainable=%d/%d%n",
                    examples.size(), labels, tokenizer.vocabularySize(), weights.embeddingSize(),
                    model.trainableParameters().size(), model.parameters().size());
            // Explicit demo hyperparameters stay representable in pure F16 and BF16 too.
            try (var runtime = Runtimes.open(RuntimeConfiguration.defaults())) {
                var training = Execution.on(runtime).training(model)
                        .objective(model.outputDescriptor(), (p, y) -> losses(p, y).mean())
                        .metric("cross-entropy", (p, y) -> MetricValue.mean(losses(p, y)))
                        .optimizer(new Adam(decimal(config, "learning-rate"), .9, .99, 1e-4, 0));
                try (var runner = TrainingRunner.create(training, source, RunOptions.epochs(integer(config, "epochs")))) {
                    execute(runner, source, output);
                }
            }
        }
    }

    private static void resume(Arguments args) throws Exception {
        args.allow("run", "stop-after-batches");
        Path output = args.requiredPath("run");
        Properties config = loadConfig(output);
        var tokenizer = WhitespaceTokenizer.of(TextReaders.lines(output.resolve("vocabulary.txt")));
        List<String> labels = TextReaders.lines(output.resolve("labels.txt"));
        var checkpoint = RunCheckpoints.load(output.resolve(RUN));
        try (var source = source(parseExamples(TextReaders.lines(output.resolve("train.tsv"))), tokenizer,
                labels, config, args.stopAfter());
             var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var runner = TrainingRunner.resume(runtime, checkpoint, source, new RunTrace())) {
            execute(runner, source, output);
        }
    }

    private static void execute(TrainingRunner runner, ControlledSource source, Path output) throws IOException {
        source.stop = runner::requestStop;
        source.epochFinished = () -> printMetrics(runner);
        runner.run();
        printMetrics(runner);
        RunCheckpoints.save(output.resolve(RUN), runner.checkpoint());
        Artifacts.save(output.resolve(MODEL), runner.modelArtifact());
        Artifacts.save(output.resolve(INFERENCE), runner.inferenceArtifact());
        var snapshot = runner.snapshot();
        System.out.printf(Locale.ROOT, "phase=%s epoch=%d next-batch=%d/%d%n", snapshot.phase(),
                snapshot.epoch(), snapshot.position(), snapshot.batchesPerEpoch());
        System.out.println("Saved " + output.resolve(RUN) + ", " + output.resolve(MODEL)
                + ", " + output.resolve(INFERENCE));
    }

    private static void printMetrics(TrainingRunner runner) {
        // During nextEpoch(), the previous publication still includes its final training totals.
        var snapshot = runner.snapshot();
        for (var metric : snapshot.metrics().training().totals()) {
            if (metric.count() > 0) System.out.printf(Locale.ROOT, "epoch=%d %s=%.8f examples=%d%n",
                    snapshot.epoch(), metric.name(), metric.value().orElseThrow(), metric.count());
        }
    }

    private static void infer(Arguments args) throws Exception {
        args.allow("run", "text", "input");
        Path output = args.requiredPath("run");
        Properties config = loadConfig(output);
        if (args.has("text") == args.has("input"))
            throw new IllegalArgumentException("Supply exactly one of --text or --input");
        List<String> texts = args.has("text") ? List.of(args.value("text", ""))
                : TextReaders.lines(args.requiredPath("input"));
        if (texts.isEmpty()) throw new IllegalArgumentException("No inference texts");
        var tokenizer = WhitespaceTokenizer.of(TextReaders.lines(output.resolve("vocabulary.txt")));
        List<String> labels = TextReaders.lines(output.resolve("labels.txt"));
        int width = 1;
        for (String text : texts) width = Math.max(width, tokenizer.encode(text).length);
        if (width > integer(config, "max-length"))
            throw new IllegalArgumentException("Text exceeds saved --max-length; no implicit truncation");
        var padded = batcher(tokenizer, width).batch(texts);
        var shape = Shape.of(texts.size(), width);
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var session = Execution.on(runtime).load(output.resolve(INFERENCE)).compileInference()) {
            HostValue logits = session.run(List.of(HostValue.longs(shape, padded.tokens()),
                    HostValue.copyOf(new TensorDescriptor(DataType.BOOL, shape),
                            HostValue.fromNestedArray(padded.validMask()).data()))).getFirst();
            float[] values = logits.toFloatArray();
            for (int row = 0; row < texts.size(); row++) {
                int best = 0;
                double max = Double.NEGATIVE_INFINITY;
                for (int col = 0; col < labels.size(); col++) {
                    double value = values[row * labels.size() + col];
                    if (!Double.isFinite(value)) throw new IllegalStateException("Nonfinite model prediction");
                    if (value > max) { max = value; best = col; }
                }
                double denominator = 0;
                for (int col = 0; col < labels.size(); col++) denominator += Math.exp(values[row * labels.size() + col] - max);
                var probabilities = new StringBuilder();
                for (int col = 0; col < labels.size(); col++) {
                    if (col != 0) probabilities.append(' ');
                    probabilities.append(labels.get(col)).append('=')
                            .append(String.format(Locale.ROOT, "%.6f", Math.exp(values[row * labels.size() + col] - max) / denominator));
                }
                System.out.println(labels.get(best) + "\t" + probabilities + "\t" + texts.get(row));
            }
        }
    }

    private static Tensor losses(Tensor logits, Tensor targets) {
        return logits.cast(DataType.FLOAT32).logSoftmax(-1).mul(targets).sum(-1).neg();
    }

    private static Model classifier(EmbeddingWeights weights, int classes, Properties config) {
        var batch = new DynamicDimension("batch");
        var time = new DynamicDimension("time");
        Shape bt = Shape.ofDimensions(batch, time);
        var ids = new TensorDescriptor(DataType.INT64, bt);
        var valid = new TensorDescriptor(DataType.BOOL, bt);
        PrecisionPolicy policy = PrecisionPolicy.valueOf(config.getProperty("precision"));
        long seed = Long.parseLong(config.getProperty("seed"));
        Model embedding = Layers.embedding("tokens", ids).pretrained(weights).precision(policy)
                .trainable(Boolean.parseBoolean(config.getProperty("fine-tune-embeddings"))).build();
        Model projection = Model.builder().input(embedding.outputDescriptor()).precision(policy).seed(seed)
                .named("projection").linear(16).build();
        Model positions = config.getProperty("positions").equals("learned")
                ? Positions.learned("positions", projection.outputDescriptor(), integer(config, "max-length"),
                        false, true, policy, InitializationOptions.defaults(seed + 1)) : null;
        Model encoder = TransformerEncoder.create("encoder", projection.outputDescriptor(),
                TransformerEncoder.Options.defaults(2, 32, policy, seed + 2)
                        .paddingMask(true).rotary(positions == null)
                        .dropout(decimal(config, "dropout")).attentionDropout(decimal(config, "dropout")));
        // Mixed reductions publish F32; pure policies retain their declared dtype.
        TensorDescriptor pooled = new TensorDescriptor(policy.parameterType(),
                Shape.ofDimensions(batch, new StaticDimension(16)));
        Model head = Model.builder().input(pooled).precision(policy).seed(seed + 3).named("head").linear(classes).build();
        var children = new ArrayList<>(List.of(embedding, projection));
        if (positions != null) children.add(positions);
        children.add(encoder);
        children.add(head);
        var entries = new ArrayList<StateEntry>();
        var leaves = new LinkedHashMap<String, Tensor>();
        var recipes = new LinkedHashMap<String, Model.Initialization>();
        var trainable = new ArrayList<String>();
        for (Model child : children) {
            entries.addAll(child.schema().entries());
            leaves.putAll(child.stateInputs());
            recipes.putAll(child.initializations());
            trainable.addAll(child.trainableParameters());
        }
        return Model.define(policy, List.of(ids, valid), new StateSchema(entries), leaves, recipes,
                (inputs, state, mode) -> {
                    var updates = new LinkedHashMap<String, Tensor>();
                    Tensor x = forward(embedding, List.of(inputs.getFirst()), state, mode, updates);
                    x = forward(projection, List.of(x), state, mode, updates);
                    Tensor mask = inputs.get(1);
                    if (positions != null) x = forward(positions, List.of(x, mask), state, mode, updates);
                    x = forward(encoder, List.of(x, mask), state, mode, updates);
                    Shape maskShape = Shape.ofDimensions(batch, time, new StaticDimension(1));
                    Tensor expandedMask = mask.reshape(maskShape);
                    Tensor zero = Tensor.scalar(ScalarValue.zero(x.descriptor().dataType()));
                    Tensor sum = Tensor.where(expandedMask, x, zero).sum(1);
                    Tensor count = expandedMask.cast(x.descriptor().dataType()).sum(1);
                    count = count.maximum(ScalarValue.one(count.descriptor().dataType()));
                    Tensor prediction = forward(head, List.of(sum.div(count)), state, mode, updates);
                    return new ForwardResult(List.of(prediction.cast(DataType.FLOAT32)), updates);
                }).withTrainableParameters(trainable);
    }

    private static Tensor forward(Model child, List<Tensor> inputs, Map<String, Tensor> state,
                                  ForwardMode mode, Map<String, Tensor> updates) {
        var selected = new LinkedHashMap<String, Tensor>();
        for (String name : child.stateInputs().keySet()) selected.put(name, updates.getOrDefault(name, state.get(name)));
        ForwardResult result = child.forward(inputs, selected, mode);
        updates.putAll(result.updates());
        return result.output();
    }

    private static ControlledSource source(List<Example> examples, WhitespaceTokenizer tokenizer,
                                           List<String> labels, Properties config, long stopAfter) throws IOException {
        int width = integer(config, "max-length");
        var batcher = batcher(tokenizer, width);
        var rows = new ArrayList<List<HostValue>>();
        for (Example example : examples) {
            var padded = batcher.batch(List.of(example.text()));
            float[] target = new float[labels.size()];
            int label = labels.indexOf(example.label());
            if (label < 0) throw new IllegalArgumentException("Unknown label: " + example.label());
            target[label] = 1;
            rows.add(List.of(HostValue.longs(Shape.of(width), padded.tokens()),
                    HostValue.fromNestedArray(padded.validMask()), HostValue.floats(Shape.of(labels.size()), target)));
        }
        return new ControlledSource(BatchSources.from(Datasets.memory(rows))
                .batchSize(integer(config, "batch-size")).lastBatch(LastBatch.REQUIRE_FULL)
                .shuffle(Long.parseLong(config.getProperty("seed"))).build(), stopAfter);
    }

    private static TextSequenceBatcher batcher(WhitespaceTokenizer tokenizer, int width) {
        return TextSequenceBatcher.builder(tokenizer).paddingSide(PaddingSide.RIGHT)
                .axisOrder(SequenceAxisOrder.BATCH_MAJOR).length(width).build();
    }

    private static List<Example> parseExamples(List<String> lines) {
        var result = new ArrayList<Example>();
        int number = 0;
        for (String line : lines) {
            number++;
            int tab = line.indexOf('\t');
            if (tab < 1 || line.substring(tab + 1).isBlank() || line.indexOf('\t', tab + 1) >= 0)
                throw new IllegalArgumentException("Expected label<TAB>nonempty text at line " + number);
            result.add(new Example(line.substring(0, tab), line.substring(tab + 1)));
        }
        if (result.isEmpty()) throw new IllegalArgumentException("Empty training data");
        return List.copyOf(result);
    }

    private static Properties loadConfig(Path output) throws IOException {
        var config = new Properties();
        try (var stream = Files.newInputStream(output.resolve(CONFIG))) { config.load(stream); }
        if (!"synaptik-text-classifier-v1".equals(config.getProperty("format")))
            throw new IllegalArgumentException("Unsupported example configuration");
        validate(config);
        return config;
    }

    private static void validate(Properties config) {
        for (String key : List.of("epochs", "batch-size", "max-length")) {
            if (integer(config, key) < 1) throw new IllegalArgumentException(key + " must be positive");
        }
        Long.parseLong(config.getProperty("seed"));
        double rate = decimal(config, "learning-rate");
        double dropout = decimal(config, "dropout");
        if (!Double.isFinite(rate) || rate <= 0) throw new IllegalArgumentException("Invalid learning rate");
        if (!Double.isFinite(dropout) || dropout < 0 || dropout >= 1) throw new IllegalArgumentException("Invalid dropout");
        if (!Set.of("learned", "rope").contains(config.getProperty("positions")))
            throw new IllegalArgumentException("--positions must be learned or rope");
        PrecisionPolicy.valueOf(config.getProperty("precision"));
        if (!Set.of("true", "false").contains(config.getProperty("fine-tune-embeddings")))
            throw new IllegalArgumentException("--fine-tune-embeddings must be true or false");
    }

    private static int integer(Properties config, String key) { return Integer.parseInt(config.getProperty(key)); }
    private static double decimal(Properties config, String key) { return Double.parseDouble(config.getProperty(key)); }
    private record Example(String label, String text) {}

    /** Only deterministic boundary control; all persisted sampler state belongs to the framework source. */
    private static final class ControlledSource implements BatchSource {
        private final BatchSource delegate;
        private final long stopAfter;
        private long batches;
        private Runnable stop;
        private Runnable epochFinished;

        ControlledSource(BatchSource delegate, long stopAfter) { this.delegate = delegate; this.stopAfter = stopAfter; }
        @Override public List<TensorDescriptor> inputDescriptors() { return delegate.inputDescriptors(); }
        @Override public List<List<TensorDescriptor>> inputSignatures() { return delegate.inputSignatures(); }
        @Override public long batchesPerEpoch() { return delegate.batchesPerEpoch(); }
        @Override public long examplesPerEpoch() { return delegate.examplesPerEpoch(); }
        @Override public TrainingBatch peek() throws IOException { return delegate.peek(); }
        @Override public void advance() {
            delegate.advance();
            if (++batches == stopAfter) stop.run();
        }
        @Override public void nextEpoch() { epochFinished.run(); delegate.nextEpoch(); }
        @Override public BatchSourceState snapshot() { return delegate.snapshot(); }
        @Override public void validateRestore(BatchSourceState state) { delegate.validateRestore(state); }
        @Override public void restore(BatchSourceState state) { delegate.restore(state); }
        @Override public void close() throws IOException { delegate.close(); }
    }

    private static final class Arguments {
        private final Map<String, String> values = new HashMap<>();
        Arguments(String[] args) {
            for (int index = 1; index < args.length; index += 2) {
                if (!args[index].startsWith("--") || index + 1 == args.length || args[index + 1].startsWith("--"))
                    throw new IllegalArgumentException("Expected --option value; use --help");
                String key = args[index].substring(2);
                if (values.putIfAbsent(key, args[index + 1]) != null)
                    throw new IllegalArgumentException("Duplicate option: --" + key);
            }
        }
        void allow(String... options) {
            Set<String> allowed = Set.of(options);
            for (String key : values.keySet()) if (!allowed.contains(key))
                throw new IllegalArgumentException("Unknown option: --" + key);
        }
        boolean has(String key) { return values.containsKey(key); }
        String value(String key, String fallback) { return values.getOrDefault(key, fallback); }
        Path requiredPath(String key) {
            if (!has(key) || values.get(key).isBlank()) throw new IllegalArgumentException("Missing --" + key);
            return Path.of(values.get(key));
        }
        long stopAfter() {
            long value = Long.parseLong(value("stop-after-batches", Long.toString(Long.MAX_VALUE)));
            if (value <= 0) throw new IllegalArgumentException("--stop-after-batches must be positive");
            return value;
        }
    }

    private static void help() {
        System.out.println("""
                Text classification with external pretrained GloVe, masked positions and Transformer.
                Bundled sentiment sentences are a tiny supervised demo, NOT an accuracy benchmark.
                No network downloads. All tokenization is exact case-sensitive whitespace splitting.

                train --embeddings GLOVE.txt --output DIR [options]
                  --data FILE                 UTF-8 label<TAB>text rows; default bundled demo (32 rows)
                  --epochs N                  total epochs, default 30
                  --batch-size N              default 8; must divide the dataset size (no dropped rows)
                  --max-length N              default 16; reject longer texts, never silently truncate
                  --seed N                    initialization and resumable source shuffle, default 42
                  --learning-rate R           Adam rate, default 0.003
                  --dropout P                 encoder residual/attention dropout, default 0.1
                  --positions learned|rope    default learned; RoPE uses adjacent head-dimension pairs
                  --precision POLICY          FLOAT32 (default), FLOAT64, FLOAT16, BFLOAT16,
                                              MIXED_FLOAT16 or MIXED_BFLOAT16 (backend support required)
                  --fine-tune-embeddings BOOL  true|false; default false (pretrained table stays frozen)
                  --stop-after-batches N      stop after exactly N committed batches in this invocation
                  GLOVE.txt must contain genuine externally obtained GloVe text, e.g. 6B 50d.
                  PAD is zero; missing words use the mean of found vocabulary vectors, not random rows.

                resume --run DIR [--stop-after-batches N]
                  Restore complete training/RNG/Adam/sampler state and original total epoch target.
                  Requires only saved DIR assets, never the original data or embedding source.

                infer --run DIR (--text 'some text' | --input FILE)
                  FILE is UTF-8 with one text per line. Prints predicted label and model probabilities.
                  Uses saved inference artifact and vocabulary, no pretrained source or training recapture.
                  Batch/time dimensions specialize dynamically; input must fit saved max-length.

                Saved DIR files: config.properties, vocabulary.txt, labels.txt, train.tsv,
                  training.synrun (exact run resume), training.synmodel (full training state),
                  inference.synmodel (inference graph/state). Training output reports actual cross-entropy.
                Run through Gradle: ./gradlew :examples:run --args='train --embeddings /path/glove.txt --output /path/run'
                """);
    }
}
