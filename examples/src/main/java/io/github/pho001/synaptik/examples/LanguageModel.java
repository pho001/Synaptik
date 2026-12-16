package io.github.pho001.synaptik.examples;

import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.data.text.TextReaders;
import io.github.pho001.synaptik.data.text.WhitespaceTokenizer;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.RunCheckpoints;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunTrace;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.data.BatchSources;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.transformer.FeedForward;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerNormalization;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.Adam;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Properties;
import java.util.Set;

/** Actual next-token training over supplied text; whitespace tokens, not a pretrained chat model. */
public final class LanguageModel {
    private static final String CONFIG = "config.properties";
    private static final String RUN = "training.synrun";
    private static final String MODEL = "training.synmodel";
    private static final String INFERENCE = "inference.synmodel";

    private LanguageModel() {}

    public static void main(String[] args) throws Exception {
        if (args.length == 0 || List.of(args).contains("--help")) { help(); return; }
        var options = new Arguments(args);
        switch (args[0]) {
            case "train" -> train(options);
            case "resume" -> resume(options);
            case "generate" -> generate(options);
            default -> throw new IllegalArgumentException("Unknown command: " + args[0] + "; use --help");
        }
    }

    private static void train(Arguments args) throws Exception {
        args.allow("data", "output", "epochs", "batch-size", "sequence-length", "width", "heads",
                "feed-forward", "layers", "seed", "learning-rate", "dropout", "positions", "precision", "stop-after-batches");
        Path output = args.path("output");
        if (Files.exists(output.resolve(CONFIG))) throw new IllegalArgumentException("Run already exists; use resume or a new output directory");
        Properties config = configuration(args);
        String text = TextReaders.read(args.path("data"));
        WhitespaceTokenizer tokenizer = LanguageModelData.fit(text);
        var windows = LanguageModelData.windows(text, tokenizer, integer(config, "sequence-length"), integer(config, "batch-size"));
        Model model = model(tokenizer, config);
        var target = new TensorDescriptor(DataType.INT64, model.inputDescriptors().getFirst().shape());
        try (var source = source(windows, config, args.stopAfter())) {
            Files.createDirectories(output);
            Files.writeString(output.resolve("corpus.txt"), text, StandardCharsets.UTF_8);
            Files.write(output.resolve("vocabulary.txt"), tokenizer.ordinaryTokens(), StandardCharsets.UTF_8);
            try (var stream = Files.newOutputStream(output.resolve(CONFIG))) { config.store(stream, "Whitespace next-token model; input/output embedding is tied"); }
            System.out.printf(Locale.ROOT, "transitions=%d sequences=%d padded-sequences=%d vocabulary=%d parameters=%d tied=tokens/weight%n",
                    windows.transitions(), windows.sequences(), windows.rows().size(), tokenizer.vocabularySize(), model.parameters().size());
            try (var runtime = Runtimes.open(RuntimeConfiguration.defaults())) {
                var training = Execution.on(runtime).training(model)
                        .objective(target, LanguageModel::meanLoss)
                        .metric("cross-entropy", (p, y) -> MetricValue.mean(tokenLosses(p, y), validTargets(y)))
                        // These explicit demo values remain representable in pure F16/BF16 too.
                        .optimizer(new Adam(decimal(config, "learning-rate"), .9, .99, 1e-4, 0));
                try (var runner = TrainingRunner.create(training, source, RunOptions.epochs(integer(config, "epochs")))) {
                    execute(runner, source, output);
                }
            }
        }
    }

    static Model model(WhitespaceTokenizer tokenizer, Properties config) {
        PrecisionPolicy policy = PrecisionPolicy.valueOf(config.getProperty("precision"));
        long seed = Long.parseLong(config.getProperty("seed"));
        int width = integer(config, "width"), heads = integer(config, "heads");
        int hidden = integer(config, "feed-forward"), capacity = integer(config, "sequence-length");
        double dropout = decimal(config, "dropout");
        boolean rotary = config.getProperty("positions").equals("rope");
        var shape = Shape.ofDimensions(new DynamicDimension("batch"), new DynamicDimension("time"));
        var ids = new TensorDescriptor(DataType.INT64, shape);
        var valid = new TensorDescriptor(DataType.BOOL, shape);
        Model embedding = Model.builder().input(ids).precision(policy).seed(seed).named("tokens")
                .embedding(tokenizer.vocabularySize(), width).build();
        Tensor table = embedding.stateInputs().get("tokens/weight");
        var builder = Model.builder().input(ids).input("valid", valid).precision(policy).seed(seed)
                .initialState(embedding.initialState()).named("tokens").embedding(table);
        if (!rotary) builder.named("positions").learnedPositions(capacity, "valid");
        for (int layer = 0; layer < integer(config, "layers"); layer++) {
            builder.named("decoder/" + layer).transformerDecoder(heads, hidden,
                    options -> options.normalization(TransformerNormalization.RMS_NORM)
                            .feedForward(FeedForward.Activation.SWIGLU).paddingMask(true).rotary(rotary)
                            .dropout(dropout).attentionDropout(dropout), "valid");
        }
        // The SAME table identity is used by gather and the output projection; there is no second copy.
        return builder.named("finalNorm").rmsNorm(width).named("head").linear(table)
                .then(value -> value.cast(DataType.FLOAT32)).build();
    }

    static Tensor tokenLosses(Tensor logits, Tensor targets) {
        return logits.cast(DataType.FLOAT32).categoricalCrossEntropyWithLogits(targets, -1,
                LossReduction.NONE, ScalarValue.int64(0));
    }

    static Tensor meanLoss(Tensor logits, Tensor targets) {
        // A fully masked training window contributes zero, rather than the undefined empty mean.
        Tensor total = logits.cast(DataType.FLOAT32).categoricalCrossEntropyWithLogits(targets, -1,
                LossReduction.SUM, ScalarValue.int64(0));
        Tensor count = validTargets(targets).cast(DataType.FLOAT32).sum().maximum(ScalarValue.float32(1));
        return total.div(count);
    }

    private static Tensor validTargets(Tensor targets) { return targets.notEqualTo(Tensor.scalar(ScalarValue.int64(0))); }

    private static void resume(Arguments args) throws Exception {
        args.allow("run", "stop-after-batches");
        Path output = args.path("run");
        Properties config = loadConfig(output);
        WhitespaceTokenizer tokenizer = WhitespaceTokenizer.of(TextReaders.lines(output.resolve("vocabulary.txt")));
        var windows = LanguageModelData.windows(TextReaders.read(output.resolve("corpus.txt")), tokenizer,
                integer(config, "sequence-length"), integer(config, "batch-size"));
        var checkpoint = RunCheckpoints.load(output.resolve(RUN));
        try (var source = source(windows, config, args.stopAfter());
             var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var runner = TrainingRunner.resume(runtime, checkpoint, source, new RunTrace())) {
            execute(runner, source, output);
        }
    }

    private static ControlledSource source(LanguageModelData.Windows windows, Properties config, long stopAfter) throws IOException {
        return new ControlledSource(BatchSources.from(Datasets.memory(windows.rows()))
                .batchSize(integer(config, "batch-size")).lastBatch(LastBatch.REQUIRE_FULL)
                .shuffle(Long.parseLong(config.getProperty("seed"))).build(), stopAfter);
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
        System.out.printf(Locale.ROOT, "phase=%s epoch=%d next-batch=%d/%d%n", snapshot.phase(), snapshot.epoch(), snapshot.position(), snapshot.batchesPerEpoch());
        System.out.println("Saved " + output.resolve(RUN) + ", " + output.resolve(MODEL) + ", " + output.resolve(INFERENCE));
    }

    private static void printMetrics(TrainingRunner runner) {
        var snapshot = runner.snapshot();
        for (var metric : snapshot.metrics().training().totals()) {
            if (metric.count() > 0) {
                double loss = metric.value().orElseThrow();
                if (!Double.isFinite(loss)) throw new IllegalStateException("Nonfinite training loss");
                System.out.printf(Locale.ROOT, "epoch=%d %s=%.8f tokens=%d perplexity=%.5f%n",
                        snapshot.epoch(), metric.name(), loss, metric.count(), Math.exp(loss));
            }
        }
    }

    private static void generate(Arguments args) throws Exception {
        args.allow("run", "prompt", "tokens");
        Path output = args.path("run");
        Properties config = loadConfig(output);
        var tokenizer = WhitespaceTokenizer.of(TextReaders.lines(output.resolve("vocabulary.txt")));
        String prompt = args.required("prompt");
        long[] initial = tokenizer.encode(prompt);
        int requested = Integer.parseInt(args.value("tokens", "16"));
        int capacity = integer(config, "sequence-length");
        if (requested < 1 || initial.length < 1 || (long) initial.length + requested > capacity)
            throw new IllegalArgumentException("Nonempty prompt and positive --tokens must fit saved sequence-length; no implicit truncation");
        long[] context = Arrays.copyOf(initial, capacity);
        byte[] valid = new byte[capacity];
        Arrays.fill(valid, 0, initial.length, (byte) 1);
        Shape shape = Shape.of(1, capacity);
        var maskDescriptor = new TensorDescriptor(DataType.BOOL, shape);
        var generated = new StringBuilder(prompt.strip());
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var session = Execution.on(runtime).load(output.resolve(INFERENCE)).compileInference()) {
            int length = initial.length;
            for (int step = 0; step < requested; step++) {
                // Fixed padded window reuses one XLA specialization; there is intentionally no KV cache.
                float[] logits = session.run(List.of(HostValue.longs(shape, context),
                        HostValue.copyOf(maskDescriptor, valid))).getFirst().toFloatArray();
                int vocabulary = tokenizer.vocabularySize();
                int offset = (length - 1) * vocabulary;
                int best = 1; // PAD is a training sentinel, never an emitted token; UNK remains a real vocabulary ID.
                for (int token = 1; token < vocabulary; token++) {
                    float score = logits[offset + token];
                    if (!Float.isFinite(score)) throw new IllegalStateException("Nonfinite next-token logits");
                    if (score > logits[offset + best]) best = token;
                }
                context[length] = best;
                valid[length++] = 1;
                generated.append(' ').append(best == tokenizer.unknownId() ? "<UNK>" : tokenizer.ordinaryTokens().get(best - 2));
            }
        }
        System.out.println(generated);
    }

    private static Properties configuration(Arguments args) {
        var config = new Properties();
        config.setProperty("format", "synaptik-language-model-v1");
        config.setProperty("epochs", args.value("epochs", "10"));
        config.setProperty("batch-size", args.value("batch-size", "4"));
        config.setProperty("sequence-length", args.value("sequence-length", "32"));
        config.setProperty("width", args.value("width", "32"));
        config.setProperty("heads", args.value("heads", "4"));
        config.setProperty("feed-forward", args.value("feed-forward", "64"));
        config.setProperty("layers", args.value("layers", "2"));
        config.setProperty("seed", args.value("seed", "42"));
        config.setProperty("learning-rate", args.value("learning-rate", "0.003"));
        config.setProperty("dropout", args.value("dropout", "0.1"));
        config.setProperty("positions", args.value("positions", "rope"));
        config.setProperty("precision", args.value("precision", "FLOAT32").toUpperCase(Locale.ROOT));
        validate(config);
        return config;
    }

    private static Properties loadConfig(Path output) throws IOException {
        var config = new Properties();
        try (var stream = Files.newInputStream(output.resolve(CONFIG))) { config.load(stream); }
        if (!"synaptik-language-model-v1".equals(config.getProperty("format"))) throw new IllegalArgumentException("Unsupported language model configuration");
        validate(config);
        return config;
    }

    private static void validate(Properties config) {
        for (String key : List.of("epochs", "batch-size", "sequence-length", "width", "heads", "feed-forward", "layers"))
            if (integer(config, key) < 1) throw new IllegalArgumentException(key + " must be positive");
        Long.parseLong(config.getProperty("seed"));
        double rate = decimal(config, "learning-rate"), dropout = decimal(config, "dropout");
        if (!Double.isFinite(rate) || rate <= 0 || !Double.isFinite(dropout) || dropout < 0 || dropout >= 1)
            throw new IllegalArgumentException("Finite positive learning rate and dropout in [0,1) required");
        if (!Set.of("rope", "learned").contains(config.getProperty("positions"))) throw new IllegalArgumentException("--positions must be rope or learned");
        PrecisionPolicy.valueOf(config.getProperty("precision"));
    }

    private static int integer(Properties config, String name) { return Integer.parseInt(config.getProperty(name)); }
    private static double decimal(Properties config, String name) { return Double.parseDouble(config.getProperty(name)); }

    private static final class ControlledSource implements BatchSource {
        private final BatchSource delegate;
        private final long stopAfter;
        private long batches;
        private Runnable stop, epochFinished;
        ControlledSource(BatchSource delegate, long stopAfter) { this.delegate = delegate; this.stopAfter = stopAfter; }
        @Override public List<TensorDescriptor> inputDescriptors() { return delegate.inputDescriptors(); }
        @Override public List<List<TensorDescriptor>> inputSignatures() { return delegate.inputSignatures(); }
        @Override public long batchesPerEpoch() { return delegate.batchesPerEpoch(); }
        @Override public long examplesPerEpoch() { return delegate.examplesPerEpoch(); }
        @Override public TrainingBatch peek() throws IOException { return delegate.peek(); }
        @Override public void advance() { delegate.advance(); if (++batches == stopAfter) stop.run(); }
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
                if (values.putIfAbsent(args[index].substring(2), args[index + 1]) != null)
                    throw new IllegalArgumentException("Duplicate option: " + args[index]);
            }
        }
        void allow(String... names) {
            Set<String> allowed = Set.of(names);
            for (String name : values.keySet()) if (!allowed.contains(name)) throw new IllegalArgumentException("Unknown option: --" + name);
        }
        String value(String name, String fallback) { return values.getOrDefault(name, fallback); }
        String required(String name) {
            String value = values.get(name);
            if (value == null || value.isBlank()) throw new IllegalArgumentException("Missing --" + name);
            return value;
        }
        Path path(String name) { return Path.of(required(name)); }
        long stopAfter() {
            long count = Long.parseLong(value("stop-after-batches", Long.toString(Long.MAX_VALUE)));
            if (count < 1) throw new IllegalArgumentException("--stop-after-batches must be positive");
            return count;
        }
    }

    private static void help() {
        System.out.println("""
                Small actual next-token language model; exact case-sensitive whitespace vocabulary.
                Requires supplied UTF-8 text, no hidden network download or pretrained model.
                The corpus is one continuous token stream. Every transition is used once per epoch.
                Short sequence/batch tails are padded and ignored by attention, loss and token metrics.

                train --data CORPUS.txt --output DIR [options]
                  --epochs N             total epochs, default 10
                  --batch-size N         default 4; final batch gets fully masked padding rows
                  --sequence-length N    training window / generation capacity, default 32
                  --width N              embedding/decoder width, default 32
                  --heads N              default 4; divides width; RoPE needs even head depth
                  --feed-forward N       SwiGLU hidden width, default 64
                  --layers N             pre-norm RMSNorm decoder blocks, default 2
                  --positions rope|learned  default rope
                  --precision POLICY     FLOAT32 (default), FLOAT64, FLOAT16, BFLOAT16,
                                         MIXED_FLOAT16 or MIXED_BFLOAT16
                  --dropout P            residual/hidden/probability dropout, default 0.1
                  --learning-rate R      Adam rate, default 0.003; beta1=.9 beta2=.99 epsilon=1e-4
                  --seed N               initialization and source shuffle, default 42
                  --stop-after-batches N  stop at an acknowledged batch boundary
                  Input embedding and output projection share ONE trainable table.
                  Logits/loss are explicitly F32; reported perplexity is on the training corpus.

                resume --run DIR [--stop-after-batches N]
                  Restore all model/Adam/RNG/sampler state, using only saved DIR assets.
                generate --run DIR --prompt 'some text' [--tokens N]
                  Greedy continuation, default 16 new tokens; PAD is never emitted.
                  Prompt + requested tokens must fit saved sequence-length; no silent truncation.
                  No EOS or KV cache: one padded context window is recomputed per emitted token.

                Saved: corpus.txt, vocabulary.txt, config.properties, training.synrun,
                  training.synmodel, inference.synmodel. No original corpus is needed after saving.
                Run: ./gradlew :examples:languageModel --args='train --data /path/corpus.txt --output /path/run'
                """);
    }
}
