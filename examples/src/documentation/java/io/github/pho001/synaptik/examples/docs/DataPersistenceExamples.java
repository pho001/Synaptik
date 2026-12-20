package io.github.pho001.synaptik.examples.docs;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
import io.github.pho001.synaptik.artifact.checkpoint.CheckpointLimits;
import io.github.pho001.synaptik.data.Dataset;
import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.SampleContext;
import io.github.pho001.synaptik.data.embedding.GloveReader;
import io.github.pho001.synaptik.data.image.ImageData;
import io.github.pho001.synaptik.data.image.ImageReaders;
import io.github.pho001.synaptik.data.image.ImageReadLimits;
import io.github.pho001.synaptik.data.sampling.BatchSampler;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.data.sequence.LongSequenceBatcher;
import io.github.pho001.synaptik.data.sequence.LengthBuckets;
import io.github.pho001.synaptik.data.sequence.PaddingSide;
import io.github.pho001.synaptik.data.sequence.SequenceAxisOrder;
import io.github.pho001.synaptik.data.sequence.TruncationSide;
import io.github.pho001.synaptik.data.text.TextReaders;
import io.github.pho001.synaptik.data.text.TextReadLimits;
import io.github.pho001.synaptik.data.text.WhitespaceTokenizer;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.BatchSources;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.optimizer.ParameterGroup;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import javax.imageio.ImageIO;

/** Backend-free, generated-data examples of deterministic preprocessing and exact persistence. */
public final class DataPersistenceExamples {
    private DataPersistenceExamples() {}

    /** Builds an editable supervised model without opening a compiler or a dataset. */
    public static void modelRevision() {
        // @start region="modelRevision"
        var model = Model.builder().input(DataType.FLOAT32, 2, 4).named("head").linear(2).build();
        var original = ModelPreparation.inference(model, model.initialState());
        var revision = ModelRevision.open(original);
        var built = revision.withInputShapes(List.of(Shape.of(3, 4))).build(true);
        var prediction = built.model().orElseThrow().outputDescriptor();
        var training = built.prepareTraining(0, prediction,
                (actual, target) -> actual.meanSquaredError(target, LossReduction.NONE), new Sgd(.01));
        var reopened = ModelRevision.open(training);
        var output = reopened.definition().layer().outputs().getFirst();
        if (reopened.authoredSource().isEmpty() || !output.shape().equals(Shape.of(3, 2)) || !built.initialized().isEmpty())
            throw new AssertionError("the editable source kept its weights and adopted the new batch size");
        // @end region="modelRevision"
    }

    /** Edits a native definition without the optional importer on the classpath. */
    public static void editActivation() throws IOException {
        var data = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var relu = Model.builder().inputExact(data).relu().build();
        var source = ModelRevision.createNative(List.of(data), PrecisionPolicy.FLOAT32)
                .withBlockAtPublication(0, "activation", relu, 0, List.of()).build(true).artifact();
        var input = Files.createTempFile("original", ".synmodel");
        var output = Files.createTempFile("edited", ".synmodel");
        try {
            Artifacts.save(input, source);
            // @start region="editActivation"
            var original = Artifacts.load(input);
            var revision = ModelRevision.open(original);
            var activation = revision.definition().children().stream()
                    .filter(use -> use.layer().name().equals("activation"))
                    .findFirst().orElseThrow();
            var id = activation.useId().orElseThrow();
            var tanh = Model.builder().precision(revision.authoredSource().orElseThrow().precision())
                    .inputExact(activation.layer().inputs().getFirst()).tanh().build();
            var edited = revision.withUseName(id, "rectify")
                    .withBlockBeforeUse(id, 0, "smooth", tanh, 0, List.of())
                    .build(true).artifact();
            Artifacts.save(output, edited);
            // @end region="editActivation"
            var blocks = ModelRevision.open(Artifacts.load(output)).definition().children();
            var renamed = blocks.stream().filter(use -> use.useId().equals(activation.useId())).findFirst().orElseThrow();
            if (!renamed.layer().name().equals("rectify") || blocks.stream().noneMatch(use ->
                    use.layer().name().equals("smooth") && use.layer().kind().equals("Tanh")))
                throw new AssertionError("expected Tanh and the renamed original activation");
        } finally {
            Files.deleteIfExists(input);
            Files.deleteIfExists(output);
        }
    }

    /** Demonstrates stage-local selection coordinates and a repeatable augmentation stream. */
    public static void deterministicTransforms() throws IOException {
        // @start region="deterministicTransforms"
        io.github.pho001.synaptik.data.SampleReader<Integer> reader = (index, context) -> index + 10;
        io.github.pho001.synaptik.data.SampleTransform<Integer, Integer> twice = (sample, context) -> sample * 2;
        var coordinates = new SampleContext(42, 3, 0);
        if (twice.apply(reader.read(0, coordinates), coordinates) != 20)
            throw new AssertionError("explicit reader and transform");
        var values = Datasets.indexed(3, "tiny-integers-v1", (index, context) -> index + 10);
        var transformed = values.map("multiply-by-two-v1", (sample, context) -> sample * 2)
                .select(new int[] {2, 0});
        // CPU integers before [10,11,12]; transformed selected view [24,20]. No tensor allocation.
        int first = transformed.get(0, new SampleContext(42, 3, 0)); // 24
        var context = new SampleContext(42, 3, 2); // run seed, epoch, stage-local sample index
        long noise = context.random(7).nextLong(); // stream 7 starts afresh on every call
        if (first != 24 || transformed.get(1) != 20) throw new AssertionError("map/select values");
        if (noise != context.random(7).nextLong()) throw new AssertionError("deterministic augmentation stream");
        // @end region="deterministicTransforms"
    }

    /** Shows exact token IDs, explicit truncation, padding and positional validity. */
    public static void tokenPadding() {
        // @start region="tokenPadding"
        var left = LongSequenceBatcher.builder().paddingValue(0).paddingSide(PaddingSide.LEFT)
                .axisOrder(SequenceAxisOrder.TIME_MAJOR).length(2).truncate(TruncationSide.LEFT).build();
        // Before rows [[2,3,4],[7]]; after TIME_MAJOR tokens [3,0,4,7].
        if (!Arrays.equals(left.batch(List.of(new long[] {2,3,4}, new long[] {7})).tokens(),
                new long[] {3,0,4,7})) throw new AssertionError("left padding/truncation and time-major order");
        var tokenizer = WhitespaceTokenizer.of(List.of("red", "blue")); // PAD=0, UNK=1, red=2, blue=3
        long[] redUnknown = tokenizer.encode("red green"); // [2,1], signed-long CPU storage
        var batcher = LongSequenceBatcher.builder().paddingValue(0)
                .paddingSide(PaddingSide.RIGHT).axisOrder(SequenceAxisOrder.BATCH_MAJOR)
                .length(3).truncate(TruncationSide.RIGHT).build();
        var batch = batcher.batch(List.of(redUnknown, tokenizer.encode("blue")));
        // INT64-compatible [batch=2,time=3]: [[2,1,0],[3,0,0]].
        // lengths=[2,1], validMask=[[true,true,false],[true,false,false]], validCount=3.
        if (!Arrays.equals(batch.tokens(), new long[] {2, 1, 0, 3, 0, 0})) throw new AssertionError("padded tokens");
        if (!Arrays.equals(batch.lengths(), new long[] {2, 1})) throw new AssertionError("retained lengths");
        if (!Arrays.equals(batch.validMask(), new boolean[] {true, true, false, true, false, false}))
            throw new AssertionError("position-derived mask");
        // @end region="tokenPadding"
    }

    /** Uses generated files only; no downloaded dataset or machine-specific path is needed. */
    public static void tinyReaders() throws IOException {
        // @start region="tinyReaders"
        var directory = Files.createTempDirectory("synaptik-readers-");
        var text = directory.resolve("sample.txt");
        var image = directory.resolve("pixel.png");
        var vectors = directory.resolve("vectors.txt");
        try {
            Files.writeString(text, "red\r\nblue\n", StandardCharsets.UTF_8);
            if (!TextReaders.lines(text).equals(List.of("red", "blue"))) throw new AssertionError("strict text lines");
            Dataset<String> files = Datasets.texts(List.of(text)); // hashes bytes now; decodes on get
            if (!files.get(0).equals("red\r\nblue\n")) throw new AssertionError("untrimmed text");
            var pixel = new BufferedImage(1, 1, BufferedImage.TYPE_INT_ARGB);
            pixel.setRGB(0, 0, 0xff123456);
            if (!ImageIO.write(pixel, "PNG", image.toFile())) throw new IOException("PNG writer unavailable");
            Dataset<ImageData> imageDataset = Datasets.images(List.of(image));
            if (imageDataset.get(0).argb(0, 0) != 0xff123456) throw new AssertionError("image dataset");
            int[] rgb = ImageReaders.read(image).rgb(); // HWC [1,1,3] components [18,52,86]
            if (!Arrays.equals(rgb, new int[] {18, 52, 86})) throw new AssertionError("ARGB to RGB channels");
            Files.writeString(vectors, "red 1.0 2.0\nblue 3.0 4.0\n", StandardCharsets.UTF_8);
            var selected = GloveReader.read(vectors, List.of("blue", "absent"));
            float[] row = new float[2];
            selected.copyRowTo(0, row, 0); // [3,4]; requested row 1 is missing, not a zero embedding
            if (!Arrays.equals(row, new float[] {3, 4}) || selected.contains(1))
                throw new AssertionError("selected embeddings");
        } finally {
            Files.deleteIfExists(vectors);
            Files.deleteIfExists(image);
            Files.deleteIfExists(text);
            Files.deleteIfExists(directory);
        }
        // @end region="tinyReaders"
    }

    /** Saves exact named host bytes and reloads against an independently declared schema. */
    public static void stateRoundTrip() throws IOException {
        // @start region="stateRoundTrip"
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        StateEntry.validateName("encoder/weight");
        var declaration = new StateEntry("encoder/weight", StateRole.PARAMETER, descriptor);
        if (declaration.byteSize() != 8) throw new AssertionError("two FLOAT32 lanes");
        var schema = new StateSchema(List.of(declaration));
        float[] source = {1.25f, -2.5f}; // FLOAT32 [2], native-order lanes
        var snapshot = StateSnapshot.copyOf(schema, Map.of("encoder/weight", MemorySegment.ofArray(source)));
        source[0] = 99; // snapshot still contains [1.25,-2.5]; factories detach caller storage
        var path = Files.createTempFile("synaptik-state-", ".bin");
        try {
            Checkpoint.save(path, snapshot); // SYNSTATE V1; atomic replacement, not Java serialization
            var restored = Checkpoint.load(path, schema); // exact names, roles, dtype and extents required
            var limits = new CheckpointLimits(1, 1, 64, 8, 1024);
            Checkpoint.save(path, restored, limits); // same format with an explicit bounded policy
            var bounded = Checkpoint.load(path, schema, limits);
            if (snapshot.data("encoder/weight").mismatch(bounded.data("encoder/weight")) != -1)
                throw new AssertionError("bounded checkpoint contents");
            float[] values = restored.data("encoder/weight").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED);
            if (!Arrays.equals(values, new float[] {1.25f, -2.5f})) throw new AssertionError("restored float values");
            if (snapshot.data("encoder/weight").mismatch(restored.data("encoder/weight")) != -1)
                throw new AssertionError("exact checkpoint bytes");
        } finally {
            Files.deleteIfExists(path);
        }
        // @end region="stateRoundTrip"
    }

    /** Builds a small genuine read-only graph whose output is its single persisted weight. */
    public static void artifactRoundTrip() throws IOException {
        // @start region="artifactRoundTrip"
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, descriptor)));
        var id = new ValueId(0);
        var graph = new Graph(List.of(new GraphValue(id, descriptor)), List.of(), List.of(id), List.of(id));
        var inference = new StatefulGraph(new CapturedGraph(graph, List.of(id), List.of()), schema,
                List.of(new StateBinding(0, OptionalInt.empty())), 1);
        var program = new ModelProgram(inference, Optional.empty(), Map.of()); // no training/evaluation
        var state = StateSnapshot.copyOf(schema, Map.of("weight", MemorySegment.ofArray(new float[] {2, 5})));
        var artifact = new ModelArtifact(program, state); // logical identity output FLOAT32 [2] = [2,5]
        var path = Files.createTempFile("synaptik-model-", ".bin");
        try {
            Artifacts.save(path, artifact);
            if (!Artifacts.hasHeader(path)) throw new AssertionError("artifact magic");
            var restored = Artifacts.load(path); // no native runtime is needed for persistence
            var limits = new ArtifactLimits(65_536, 128, 512, 1024, 8192, 64, 4,
                    new CheckpointLimits(1, 4, 64, 64, 4096));
            Artifacts.save(path, restored, limits); // explicit bounded save/load overloads
            var bounded = Artifacts.load(path, limits);
            var encoded = new ByteArrayOutputStream();
            Artifacts.writeTo(encoded, bounded, limits); // borrows and flushes output
            byte[] wire = encoded.toByteArray();
            var streamed = Artifacts.readFrom(new ByteArrayInputStream(wire), wire.length, limits);
            if (!streamed.program().equals(program)
                    || streamed.state().data("weight").mismatch(state.data("weight")) != -1)
                throw new AssertionError("bounded artifact stream graph and raw values");
            if (!restored.program().equals(program)) throw new AssertionError("restored logical graph");
            if (restored.state().data("weight").mismatch(state.data("weight")) != -1)
                throw new AssertionError("restored model bytes");
            if (!Artifacts.programFingerprint(program).equals(Artifacts.programFingerprint(restored.program())))
                throw new AssertionError("logical program fingerprint");
        } finally {
            Files.deleteIfExists(path);
        }
        // @end region="artifactRoundTrip"
    }

    /** Shows that sampler snapshots identify the next batch, not a completed batch. */
    public static void samplerCursor() {
        // @start region="samplerCursor"
        var sampler = new BatchSampler(5, 2, LastBatch.DROP, 17, false);
        if (sampler.sampleCount() != 5 || sampler.batchSize() != 2 || sampler.lastBatch() != LastBatch.DROP
                || sampler.batchesPerEpoch() != 2 || sampler.examplesPerEpoch() != 4
                || sampler.epoch() != 0 || sampler.position() != 0 || sampler.sampleIndex(1L, 0) != 2)
            throw new AssertionError("sampler plan and coordinates");
        // Ordered full batches [0,1], [2,3]; sample 4 is explicitly dropped.
        if (sampler.sampleIndex(0) != 0 || sampler.sampleIndex(1) != 1) throw new AssertionError("first batch");
        sampler.advance();
        var saved = sampler.snapshot(); // epoch=0, position=1 => next batch [2,3]
        sampler.advance(); // EOF; no current batch, nextEpoch is now permitted
        sampler.restore(saved);
        if (sampler.sampleIndex(0) != 2 || sampler.sampleIndex(1) != 3) throw new AssertionError("restored next batch");
        sampler.advance(); // restored batch [2,3] is now acknowledged; cursor reaches EOF
        sampler.nextEpoch(); // epoch=1, position=0; ordered indices restart at [0,1]
        var initial = new BatchSampler.State(17, false, 0, 0);
        sampler.restore(initial);
        if (sampler.epoch() != 0 || sampler.position() != 0) throw new AssertionError("explicit cursor state");
        // @end region="samplerCursor"
    }

    /** Demonstrates default/explicit decoding and path/borrowed-stream overload equivalence. */
    public static void readerOverloads() throws IOException {
        textReadOverloads();
        textLineOverloads();
        imageReadOverloads();
        // @start region="readerOverloads"
        // UTF_16 consumes FE FF as byte-order metadata; exactly one decoded UTF-16 unit remains.
        byte[] utf16 = {(byte) 0xfe, (byte) 0xff, 0, 65};
        String decoded = TextReaders.read(new ByteArrayInputStream(utf16), StandardCharsets.UTF_16,
                new TextReadLimits(4, 1)); // encoded bytes=4, emitted UTF-16 units=1
        if (!decoded.equals("A")) throw new AssertionError("charset-defined BOM handling");
        // @end region="readerOverloads"
    }

    /** Exercises each complete-text overload with independently initialized input. */
    public static void textReadOverloads() throws IOException {
        // @start region="textReadOverloads"
        io.github.pho001.synaptik.data.FileDecoder<String> decoder = input -> TextReaders.read(input);
        if (!decoder.decode(new ByteArrayInputStream(new byte[] {65})).equals("A"))
            throw new AssertionError("borrowed decoder stream");
        String expected = "red\r\nblue\n";
        byte[] bytes = expected.getBytes(StandardCharsets.UTF_8);
        var limits = new TextReadLimits(128, 128); // encoded bytes and decoder-emitted UTF-16 units
        var path = Files.createTempFile("synaptik-read-", ".txt");
        try {
            Files.write(path, bytes);
            String defaultPath = TextReaders.read(path);
            String boundedPath = TextReaders.read(path, StandardCharsets.UTF_8, limits);
            String defaultStream = TextReaders.read(new ByteArrayInputStream(bytes));
            String boundedStream = TextReaders.read(new ByteArrayInputStream(bytes), StandardCharsets.UTF_8, limits);
            // Every result is exactly "red\\r\\nblue\\n", without trimming or line-ending normalization.
            if (!defaultPath.equals(expected) || !boundedPath.equals(expected)
                    || !defaultStream.equals(expected) || !boundedStream.equals(expected))
                throw new AssertionError("text read overload equivalence");
            Dataset<String> custom = Datasets.files(List.of(path), "strict-utf8-128bytes-128units-v1",
                    input -> TextReaders.read(input, StandardCharsets.UTF_8, limits));
            if (!custom.get(0).equals(expected)) throw new AssertionError("custom bounded file decoder");
        } finally {
            Files.deleteIfExists(path); // Path readers own handles; stream readers only borrow inputs
        }
        // @end region="textReadOverloads"
    }

    /** Exercises each line overload; limits include terminators before splitting. */
    public static void textLineOverloads() throws IOException {
        // @start region="textLineOverloads"
        byte[] bytes = "red\r\nblue\n".getBytes(StandardCharsets.UTF_8);
        var expected = List.of("red", "blue");
        var limits = new TextReadLimits(128, 128);
        var path = Files.createTempFile("synaptik-lines-", ".txt");
        try {
            Files.write(path, bytes);
            var defaultPath = TextReaders.lines(path);
            var boundedPath = TextReaders.lines(path, StandardCharsets.UTF_8, limits);
            var defaultStream = TextReaders.lines(new ByteArrayInputStream(bytes));
            var boundedStream = TextReaders.lines(new ByteArrayInputStream(bytes), StandardCharsets.UTF_8, limits);
            // Every result is ["red","blue"]; final LF does not add a third empty line.
            if (!defaultPath.equals(expected) || !boundedPath.equals(expected)
                    || !defaultStream.equals(expected) || !boundedStream.equals(expected))
                throw new AssertionError("text line overload equivalence");
        } finally {
            Files.deleteIfExists(path);
        }
        // @end region="textLineOverloads"
    }

    /** Exercises every image-reader overload on a generated one-pixel PNG. */
    public static void imageReadOverloads() throws IOException {
        // @start region="imageReadOverloads"
        var pixel = new BufferedImage(1, 1, BufferedImage.TYPE_INT_ARGB);
        pixel.setRGB(0, 0, 0xff123456); // opaque RGB channels [18,52,86]
        var path = Files.createTempFile("synaptik-image-", ".png");
        var limits = new ImageReadLimits(1024, 1); // encoded-byte ceiling and first-frame area
        try {
            if (!ImageIO.write(pixel, "PNG", path.toFile())) throw new IOException("PNG writer unavailable");
            byte[] png = Files.readAllBytes(path);
            var defaultPath = ImageReaders.read(path);
            var boundedPath = ImageReaders.read(path, limits);
            var defaultStream = ImageReaders.read(new ByteArrayInputStream(png));
            var boundedStream = ImageReaders.read(new ByteArrayInputStream(png), limits);
            // Each result is a detached 1x1 ARGB8/sRGB image; no normalization/resize was requested.
            if (defaultPath.argb(0, 0) != 0xff123456 || boundedPath.argb(0, 0) != 0xff123456
                    || defaultStream.argb(0, 0) != 0xff123456 || boundedStream.argb(0, 0) != 0xff123456)
                throw new AssertionError("image path/stream default/bounded overload equality");
        } finally {
            Files.deleteIfExists(path);
        }
        // @end region="imageReadOverloads"
    }

    /** Compares defaults with explicit small resource budgets; no heap is reserved. */
    public static void resourcePolicies() {
        // @start region="resourcePolicies"
        var checkpointDefaults = CheckpointLimits.defaults();
        var checkpoint = new CheckpointLimits(1, 2, 64, 8, 4096);
        var artifactDefaults = ArtifactLimits.defaults();
        var artifact = new ArtifactLimits(65536, 128, 512, 1024, 8192, 64, 4, checkpoint);
        var textDefaults = TextReadLimits.defaults();
        var text = new TextReadLimits(128, 128);
        var imageDefaults = ImageReadLimits.defaults();
        var image = new ImageReadLimits(1024, 1);
        // Before: default broad ceilings. After: independent tiny-data ceilings, still no payload allocation.
        if (checkpoint.maxEntries() != 1 || artifact.stateLimits() != checkpoint
                || text.maxBytes() != 128 || image.maxPixels() != 1
                || checkpointDefaults.maxEntries() < 1 || artifactDefaults.maxFileBytes() < 65536
                || textDefaults.maxBytes() < 128 || imageDefaults.maxPixels() < 1)
            throw new AssertionError("resource policies");
        // @end region="resourcePolicies"
    }

    /** Produces a repeatable permutation and a detached in-memory dataset. */
    public static void shuffleAndMemory() throws IOException {
        // @start region="shuffleAndMemory"
        int[] permutation = io.github.pho001.synaptik.data.sampling.Shuffles.permutation(8, 42, 0);
        int[] repeated = io.github.pho001.synaptik.data.sampling.Shuffles.permutation(8, 42, 0);
        var memory = Datasets.memory(List.of("red", "blue"));
        // Before indices [0..7]; after each occurs once in repeatable shuffled order. Samples remain [red,blue].
        int[] sorted = permutation.clone();
        Arrays.sort(sorted);
        if (!Arrays.equals(permutation, repeated) || !Arrays.equals(sorted, new int[] {0,1,2,3,4,5,6,7})
                || memory.size() != 2 || !memory.get(1).equals("blue")) throw new AssertionError("shuffle/memory");
        // @end region="shuffleAndMemory"
    }

    /** Exercises deterministic values, decoding and exact graph/state round trips without a backend. */
    public static void verify() throws IOException {
        modelRevision();
        editActivation();
        resourcePolicies();
        shuffleAndMemory();
        deterministicTransforms();
        tokenPadding();
        tinyReaders();
        readerOverloads();
        samplerCursor();
        stateRoundTrip();
        stateProjectionAndStreams();
        lazySource();
        artifactRoundTrip();
        textSequenceBatching();
        lengthBucketPlans();
        rawSnapshotProjection();
        frozenTrainingPrograms();
        hostTrainingPreparation();
        frozenEvaluationProgram();
        frozenModelPrograms();
        artifactStateTransforms();
    }

    /** Exercises bounded stream framing, exact INT64 contents and schema projection. */
    public static void stateProjectionAndStreams() throws IOException {
        // @start region="stateProjectionAndStreams"
        var entry = new StateEntry("training/step", StateRole.BUFFER,
                new TensorDescriptor(DataType.INT64, Shape.scalar()));
        var schema = new StateSchema(List.of(entry));
        long exact = 9_007_199_254_740_993L; // cannot be represented exactly by double
        var state = StateSnapshot.copyOf(schema,
                Map.of(entry.name(), MemorySegment.ofArray(new long[] {exact})));
        var limits = new CheckpointLimits(1, 0, 64, 8, 1024); // entries, rank, name, value, whole block
        var output = new ByteArrayOutputStream(); // caller owns enclosing framing/publication
        Checkpoint.writeTo(output, state, limits); // flushes but does not close output
        byte[] encoded = output.toByteArray();
        var input = new ByteArrayInputStream(encoded);
        var restored = Checkpoint.readFrom(input, encoded.length, schema, limits);
        long actual = restored.data(entry.name()).get(ValueLayout.JAVA_LONG_UNALIGNED, 0);
        if (actual != exact) throw new AssertionError("exact INT64 stream round trip");
        if (state.data(entry.name()).mismatch(restored.data(entry.name())) != -1)
            throw new AssertionError("stream raw equality");
        var emptyProjection = restored.project(new StateSchema(List.of()));
        if (!emptyProjection.schema().entries().isEmpty()) throw new AssertionError("empty exact state projection");
        // @end region="stateProjectionAndStreams"
    }

    /** Verifies lazy source acknowledgment and restored values independently of prefetch depth. */
    public static void lazySource() throws IOException {
        // @start region="lazySource"
        var scalar = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var samples = Datasets.indexed(4, "four-floats-v1", (index, context) ->
                List.of(HostValue.floats(Shape.scalar(), index + 1)));
        try (var source = BatchSources.lazy(samples).sampleDescriptors(List.of(scalar))
                .batchSize(2).lastBatch(LastBatch.REQUIRE_FULL).ordered().seed(42).prefetch(1).build()) {
            // Per-sample FLOAT32 scalar -> batch FLOAT32 [2]; first [1,2], second [3,4].
            var first = source.peek();
            if (!Arrays.equals(first.inputs().getFirst().toFloatArray(), new float[] {1, 2}))
                throw new AssertionError("lazy first values");
            if (source.snapshot().position() != 0) throw new AssertionError("peek does not acknowledge");
            source.advance();
            var saved = source.snapshot(); // acknowledged position=1, independent of queued reads
            try (var reopened = BatchSources.lazy(samples).sampleDescriptors(List.of(scalar))
                    .batchSize(2).lastBatch(LastBatch.REQUIRE_FULL).ordered().prefetch(0).build()) {
                reopened.restore(saved); // saved seed/order override opener defaults
                if (!Arrays.equals(reopened.peek().inputs().getFirst().toFloatArray(), new float[] {3, 4}))
                    throw new AssertionError("restored lazy contents");
                if (!reopened.snapshot().equals(saved)) throw new AssertionError("restored acknowledged cursor");
            }
        }
        // @end region="lazySource"
    }

    /** Initializes text collation with explicit side, layout, width and truncation. */
    public static void textSequenceBatching() {
        // @start region="textSequenceBatching"
        var tokenizer = WhitespaceTokenizer.of(List.of("red", "blue")); // PAD=0, UNK=1, red=2, blue=3
        var batcher = LongSequenceBatcher.builder().paddingValue(tokenizer.paddingId()).paddingSide(PaddingSide.LEFT)
                .axisOrder(SequenceAxisOrder.TIME_MAJOR).length(2).truncate(TruncationSide.LEFT).build();
        var encoded = List.of("red blue red", "blue").stream().map(tokenizer::encode).toList();
        var batch = batcher.batch(encoded);
        // Retain [3,2] and [3]; left-padded rows [3,2],[0,3].
        // INT64-compatible [time=2,batch=2] flat tokens=[3,0,2,3], lengths=[2,1].
        if (!Arrays.equals(batch.tokens(), new long[] {3, 0, 2, 3})
                || !Arrays.equals(batch.lengths(), new long[] {2, 1})
                || !Arrays.equals(batch.validMask(), new boolean[] {true, false, true, true})
                || batch.validCount() != 3)
            throw new AssertionError("text padding, truncation and time-major mask");
        // @end region="textSequenceBatching"
    }

    /** Plans widths from explicit metadata and uses an actual selected dataset view. */
    public static void lengthBucketPlans() throws IOException {
        // @start region="lengthBucketPlans"
        var dataset = Datasets.memory(List.of(
                new long[] {2, 3, 4}, new long[] {5}, new long[] {6, 7, 8, 9, 10}, new long[] {11, 12}));
        int[] lengths = {3, 1, 5, 2}; // known metadata; partition does not read sample payloads
        var buckets = LengthBuckets.partition(lengths, 2, 4, 8);
        var first = buckets.getFirst(); // LengthBucket width=2, size=2, original indices=[1,3]
        var selected = dataset.select(first.indices());
        var batcher = LongSequenceBatcher.builder().paddingValue(0).paddingSide(PaddingSide.RIGHT)
                .axisOrder(SequenceAxisOrder.BATCH_MAJOR).length(first.length()).build();
        var batch = batcher.batch(List.of(selected.get(0), selected.get(1)));
        // [batch=2,time=2] tokens=[[5,0],[11,12]]; all samples appear in exactly one plan.
        if (first.length() != 2 || first.size() != 2 || !Arrays.equals(first.indices(), new int[] {1, 3})
                || !Arrays.equals(buckets.get(1).indices(), new int[] {0})
                || !Arrays.equals(buckets.get(2).indices(), new int[] {2})
                || !Arrays.equals(batch.tokens(), new long[] {5, 0, 11, 12}))
            throw new AssertionError("metadata bucket indices and selected values");
        // @end region="lengthBucketPlans"
    }

    /** Copies native-order raw arrays and projects an exact nonempty declaration subset. */
    public static void rawSnapshotProjection() {
        // @start region="rawSnapshotProjection"
        var weight = new StateEntry("weight", StateRole.PARAMETER,
                new TensorDescriptor(DataType.FLOAT64, Shape.scalar()));
        var count = new StateEntry("count", StateRole.BUFFER,
                new TensorDescriptor(DataType.INT64, Shape.scalar()));
        var schema = new StateSchema(List.of(weight, count)); // sorted by name, not insertion order
        byte[] weightBytes = ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putDouble(2.5).array();
        byte[] countBytes = ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putLong(7).array();
        var snapshot = StateSnapshot.of(schema, Map.of("weight", weightBytes, "count", countBytes));
        Arrays.fill(weightBytes, (byte) 0); // caller mutation does not change detached snapshot
        var modelOnly = snapshot.project(new StateSchema(List.of(weight)));
        // Before: {count: INT64 scalar 7, weight: FLOAT64 scalar 2.5}; after: {weight: 2.5}.
        if (snapshot.data("count").get(ValueLayout.JAVA_LONG_UNALIGNED, 0) != 7
                || modelOnly.data("weight").get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0) != 2.5
                || !modelOnly.schema().entries().equals(List.of(weight))
                || modelOnly.data("weight").mismatch(snapshot.data("weight")) != -1)
            throw new AssertionError("raw-array copy and exact projection");
        // @end region="rawSnapshotProjection"
    }

    /** Prepares executable phases and initial state without opening a device. */
    public static void hostTrainingPreparation() {
        // @start region="hostTrainingPreparation"
        Model model = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT64, Shape.of(2, 1)))
                .precision(PrecisionPolicy.FLOAT64).named("projection").linear(1, false).build();
        var values = model.initialState(Map.of("projection/weight",
                HostValue.doubles(Shape.of(1, 1), 2).toByteArray()));
        var optimizer = new Sgd(.125);
        var objective = new ModelPreparation.Objective(0, model.outputDescriptor(), (prediction, target) -> {
            var error = prediction.sub(target);
            return error.mul(error).mean();
        }, Map.of());
        var mask = new TensorDescriptor(DataType.BOOL, model.outputDescriptor().shape());
        var evaluation = new ModelPreparation.Evaluation(0, mask,
                Map.of("kept", MetricValue::mean));
        var inference = ModelPreparation.inference(model, values);
        var training = ModelPreparation.training(model, values, objective, Optional.of(evaluation),
                optimizer, false, Optional.empty());
        // The only supplied model value is w=2; cold preparation does not update it.
        if (training.state().data("projection/weight").mismatch(inference.state().data("projection/weight")) != -1
                || training.state().data("optimizer/sgd/step").get(ValueLayout.JAVA_LONG_UNALIGNED, 0) != 0
                || !training.program().evaluation().orElseThrow().metrics().equals(List.of("kept")))
            throw new AssertionError("host model preparation");
        // @end region="hostTrainingPreparation"
    }

    /** Reconstitutes a validated TrainingStep from its already captured components. */
    public static void frozenTrainingPrograms() {
        // @start region="frozenTrainingPrograms"
        var weight = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var modelSchema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, weight.descriptor())));
        var optimizer = new Sgd(0.1, 0.9, 0); // learning rate, momentum, coupled weight decay
        var request = new TrainingRequest(weight.mul(weight), List.of(), modelSchema,
                Map.of("weight", weight), List.of("weight"));
        var capture = TrainingStep.capture(request
                .withMetrics(Map.of("squared_weight", MetricValue.mean(request.loss())))
                .withLearningRate(LearningRateSchedule.warmupCosine(2, 8))
                .withLossScaling(LossScaling.dynamic()).withGradientAccumulation()
                .withParameterGroups(List.of(new ParameterGroup(List.of("weight"), new Sgd(0.05, 0.8, 0)))), optimizer);
        // ModelProgram accepts capture directly. A decoder uses the constructor to validate the frozen fields.
        var restored = new TrainingStep(capture.graph(), capture.modelSchema(), capture.optimizer(), capture.parameters(),
                capture.lossScaling(), capture.metrics(), capture.learningRate(),
                capture.parameterGroups(), capture.accumulationClear());
        // At weight=2 the pre-update loss and metric total are 4, with count 1. Neither path executes an update.
        if (!restored.equals(capture) || !restored.metrics().equals(List.of("squared_weight"))
                || restored.accumulationClear().isEmpty())
            throw new AssertionError("frozen training step");
        // @end region="frozenTrainingPrograms"
    }

    /** Captures a real read-only floating-total/INT64-count evaluation ABI. */
    public static void frozenEvaluationProgram() {
        // @start region="frozenEvaluationProgram"
        var weight = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, weight.descriptor())));
        var total = weight.mul(weight);
        var count = Tensor.scalar(ScalarValue.int64(1));
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(total, count)).withInputs(List.of(weight)),
                schema, Map.of("weight", weight), Map.of()); // no state updates or gradient publications
        var evaluation = new EvaluationProgram(graph, List.of("squared_weight"));
        // With weight=2: symbolic FLOAT64 scalar total=4, INT64 scalar count=1; mean=4/1.
        if (!evaluation.metrics().equals(List.of("squared_weight")) || evaluation.graph().forwardOutputCount() != 2
                || !evaluation.graph().graph().gradients().isEmpty())
            throw new AssertionError("evaluation metric publication ABI");
        // @end region="frozenEvaluationProgram"
    }

    /** Declares frozen inference, training and evaluation and inspects a projected signature. */
    public static void frozenModelPrograms() {
        // @start region="frozenModelPrograms"
        var weight = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, weight.descriptor())));
        var stateInputs = Map.of("weight", weight);
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(weight)).withInputs(List.of(weight)),
                schema, stateInputs, Map.of());
        var optimizer = new Sgd(0.1);
        var step = TrainingStep.capture(new TrainingRequest(weight.mul(weight), List.of(), schema,
                stateInputs, List.of("weight")), optimizer);
        var evaluationGraph = StateCapture.capture(CaptureRequest.forward(
                List.of(weight.mul(weight), Tensor.scalar(ScalarValue.int64(1)))).withInputs(List.of(weight)),
                schema, stateInputs, Map.of());
        var evaluation = new EvaluationProgram(evaluationGraph, List.of("squared_weight"));
        var training = new ModelProgram(inference, Optional.of(step), Map.of());
        var evaluated = new ModelProgram(inference, Optional.of(step), Map.of(), Optional.of(evaluation));
        // @start region="modelProperties"
        var metadata = new ModelMetadata("weight", "", "", "", 0, "", Map.of("author", "Alice"), "", Map.of())
                .withApplicationProperties(Map.of("view.zoom", "1.5"));
        // @end region="modelProperties"
        var named = evaluated.withPortNames(List.of(), List.of("weight")).withMetadata(metadata);
        var modelValues = StateSnapshot.copyOf(schema, Map.of("weight", MemorySegment.ofArray(new double[] {2})));
        var admitted = new ModelArtifact(named, step.initialState(modelValues)); // cold graph and state admission
        var deployment = admitted.program().inferenceOnly(); // drops training and evaluation, preserves inference ports
        if (!deployment.metadata().orElseThrow().equals(metadata)) throw new AssertionError("projected metadata");
        // Program metadata can be inspected without a session or any runtime.
        if (!deployment.inputTypes().isEmpty() || !deployment.overrideInputTypes().isEmpty()
                || !deployment.outputTypes().equals(List.of(new ValueType.Tensor(weight.descriptor())))
                || !deployment.outputNames().equals(List.of("weight")))
            throw new AssertionError("declared inference signature");
        if (training.evaluation().isPresent() || evaluated.evaluation().isEmpty() || deployment.training().isPresent()
                || deployment.evaluation().isPresent() || !deployment.schema().equals(schema))
            throw new AssertionError("model constructor defaults and inference projection");
        // @end region="frozenModelPrograms"
    }

    /** Shows exact model preservation versus discarded/reset generated training values. */
    public static void artifactStateTransforms() {
        // @start region="artifactStateTransforms"
        var weight = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, weight.descriptor())));
        var optimizer = new Sgd(0.1, 0.9, 0);
        var step = TrainingStep.capture(new TrainingRequest(weight.mul(weight), List.of(), schema,
                Map.of("weight", weight), List.of("weight")), optimizer);
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(weight)).withInputs(List.of(weight)),
                schema, Map.of("weight", weight), Map.of());
        var program = new ModelProgram(inference, Optional.of(step), Map.of());
        var modelValues = StateSnapshot.copyOf(step.initialModelSchema(), Map.of("weight", MemorySegment.ofArray(new double[] {2})));
        var fresh = step.initialState(modelValues);
        var values = new HashMap<String, MemorySegment>();
        for (var entry : fresh.schema().entries()) values.put(entry.name(), fresh.data(entry.name()));
        // Explicit detached current values for this example, not a claim that capture executes updates.
        values.put("optimizer/sgd/step", MemorySegment.ofArray(new long[] {7}));
        values.put("optimizer/sgd/momentum/weight", MemorySegment.ofArray(new double[] {3}));
        var artifact = new ModelArtifact(program, StateSnapshot.copyOf(fresh.schema(), values));
        var deployment = artifact.inferenceOnly();
        var reset = artifact.resetTrainingState();
        // Original {weight=2, step=7, momentum=3}; deployment {weight=2}; reset {weight=2,step=0,momentum=0}.
        if (!deployment.state().schema().equals(schema) || deployment.program().training().isPresent()
                || deployment.state().data("weight").get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0) != 2
                || reset.state().data("weight").mismatch(artifact.state().data("weight")) != -1
                || reset.state().data("optimizer/sgd/step").get(ValueLayout.JAVA_LONG_UNALIGNED, 0) != 0
                || reset.state().data("optimizer/sgd/momentum/weight").get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0) != 0
                || artifact.state().data("optimizer/sgd/step").get(ValueLayout.JAVA_LONG_UNALIGNED, 0) != 7
                || artifact.state().data("optimizer/sgd/momentum/weight").get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0) != 3)
            throw new AssertionError("inference projection versus fresh training-state reset");
        // @end region="artifactStateTransforms"
    }

}
