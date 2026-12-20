package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.BatchSource;
import io.github.pho001.synaptik.execution.run.data.BatchSourceState;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunPhase;
import io.github.pho001.synaptik.execution.run.RunProgress;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.ValidationMonitor;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.extensions.catalog.LayerPreset;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.InitializationRecipe;
import io.github.pho001.synaptik.nn.initialization.InitializationRole;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.Selection;
import io.github.pho001.synaptik.nn.layers.recurrent.Recurrent;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.layers.transformer.Attention;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerDecoder;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerNormalization;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.operation.Conv1dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolPadding;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PipedInputStream;
import java.io.PipedOutputStream;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.jline.terminal.Size;
import org.jline.terminal.impl.ExternalTerminal;
import org.jline.utils.Curses;
import org.jline.utils.InfoCmp.Capability;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import static org.junit.jupiter.api.Assertions.*;

/** Complete Studio interaction with the production worker, native execution and actual saved files. */
@Timeout(120)
class StudioWorkflowTest {
    private static final String DOWN = "\033[B", PAGE_DOWN = "\033[6~", F6 = "\033[17~";
    @TempDir Path directory;

    @Test void dataPreparesNextCharacterWindowsAndAttachesThemAsTraining() throws Exception {
        Path words = directory.resolve("words.tsv");
        Files.writeString(words, "lemma\ttag\tword\nokno\tnoun\tokno\nžába\tnoun\tz\u030ca\u0301ba\n");
        Path batches = directory.resolve("words-sequences/training.synbatches");
        String up = "\033[A";
        try (var io = new Session(null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/Go to Data\r\r", "DATA / Shared");
            io.send(up.repeat(6) + "\r", "Text or TSV source");
            io.send(words + "\r", "PREPARE TEXT SEQUENCES");
            io.send("/Word column\r\r", "Word column (1-based)");
            io.send("\0253\r", "Word column · 3");
            io.send("/Header row\r\r", "Header row · Yes");
            io.send("/Batch size\r\r", "Batch size");
            io.send("\0254\r", "Batch size · 4");
            io.send("\r", ".....okn → o");
            io.send("\r", "Text sequences created and attached as training data.");
            io.send("\033OR", "DATA PREVIEW / training.synbatches");
            io.await("9 (includes PAD and UNK)", 0);
            io.send("2", "int32[4,8]");
            assertEquals(0, io.started.size());
        }
        String vocabulary = Files.readString(TextSequences.vocabularyFor(batches));
        assertTrue(vocabulary.contains("8\tž\tU+017E"));
        try (var source = BatchFiles.open(batches)) {
            assertArrayEquals(new int[] {
                    0, 0, 0, 0, 0, 0, 0, 0,
                    0, 0, 0, 0, 0, 0, 0, 6,
                    0, 0, 0, 0, 0, 0, 6, 4,
                    0, 0, 0, 0, 0, 6, 4, 5
            }, source.peek().inputs().getFirst().toIntArray());
            assertArrayEquals(new int[] {6, 4, 5, 6}, source.peek().inputs().getLast().toIntArray());
            source.advance();
            assertArrayEquals(new int[8], java.util.Arrays.copyOf(source.peek().inputs().getFirst().toIntArray(), 8));
            assertArrayEquals(new int[] {8, 7, 3, 2}, source.peek().inputs().getLast().toIntArray());
        }
        var copy = ExperimentData.plan(new ExperimentData.Source(batches, null), new ExperimentData.Source(null, null),
                directory.resolve("copied"));
        assertEquals(2, copy.files());
        var experiment = ExperimentData.create(copy, () -> false, ignored -> {});
        assertEquals(vocabulary, Files.readString(TextSequences.vocabularyFor(experiment.training().data())));
    }

    @Test void builderCatalogGroupsLayersAndSearchesAcrossFamilies() throws Exception {
        try (var io = new Session(null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/New Model\r\r", "MODEL BUILDER / input data type");
            io.send("\r", "Input shape");
            io.send("\r", "Preflight passed");
            io.send("\r", "Edit model");
            io.send("/Add model input\r\r", "MODEL BUILDER / input data type");
            io.send("\r", "Input shape");
            io.send("\r", "New model input name");
            io.send("\025denominator\r", "Preflight passed");
            io.send("a", "Activation ›");
            io.send(DOWN + "\r", "Add a layer / Activation");
            io.send("\033", "Activation ›");
            io.send("/divide\r", "Arithmetic / Divide");
            io.send("\r", "Choose Divide denominator");
            io.send("/input_0\r\r", "Preflight passed");
            io.send("\r", "Edit divide-1");
            io.send("/Connect Denominator\r\r", "Connect divide-1 / Denominator");
            io.send("/denominator\r\r", "Preflight passed");
            io.send("\033[A\r", "Edit model");
            io.send("/Add model output\r\r", "Source for new model output");
            io.send("/denominator\r\r", "New model output name");
            io.send("\025divisor\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            Path model = directory.resolve("divide.synmodel");
            io.send("\025" + model + "\r", "Selected N0");
            var saved = Artifacts.load(model);
            assertEquals("Divide", saved.program().source().orElseThrow().structure().children().getFirst().layer().kind());
            assertEquals(List.of("input_0", "denominator"), saved.program().inputNames());
            assertEquals(List.of("output_0", "divisor"), saved.program().outputNames());
            try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
                 var inference = Execution.on(runtime).load(saved).compileInference()) {
                var numerator = HostValue.floats(Shape.of(1, 4), 8, 6, 12, 16);
                var denominator = HostValue.floats(Shape.of(1, 4), 2, 3, 4, 8);
                var values = inference.run(List.of(numerator, denominator));
                assertArrayEquals(new float[]{4, 2, 3, 2}, values.getFirst().toFloatArray());
                assertArrayEquals(denominator.toFloatArray(), values.getLast().toFloatArray());
            }
        }
    }

    @Test void nativeTopKPublishesValuesAndIndicesAndCanInsertOnTheValuesEdge() throws Exception {
        Path target = directory.resolve("native-top-k.synmodel");
        try (var io = new Session(null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/New Model\r\r", "MODEL BUILDER / input data type");
            io.send("\r", "Input shape");
            io.send("\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("/TopK\r\r", "Choose topK output");
            io.send("/values\r\r", "Preflight passed");
            int inspector = io.output().length();
            io.send("\r", "Edit topk-1");
            io.await("Insert layer after", inspector);
            assertFalse(io.output().substring(inspector).contains("Add block input"));
            assertFalse(io.output().substring(inspector).contains("Remove last block input"));
            io.send("/Insert layer after\r\r", "Add a layer");
            io.send("/Identity\r\r", "Preflight passed");
            io.send("\033[Z\033[Z\r", "Edit model");
            io.send("/Add model output\r\r", "Source for new model output");
            io.send("/topk-1/indices\r\r", "New model output name");
            io.send("\025indices\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
        }
        var saved = Artifacts.load(target);
        assertEquals(List.of("output_0", "indices"), saved.program().outputNames());
        assertTrue(saved.program().source().orElseThrow().structure().children().stream()
                .anyMatch(use -> use.layer().name().equals("identity-2")));
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var inference = Execution.on(runtime).load(saved).compileInference()) {
            var result = inference.run(List.of(HostValue.floats(Shape.of(1, 4), 3, 5, 11, 7)));
            assertArrayEquals(new float[]{11}, result.getFirst().toFloatArray());
            assertArrayEquals(new long[]{2}, result.getLast().toLongArray());
        }
    }

    @Test void nativePickersUseArtifactPortAliasesAroundADefaultedInput() throws Exception {
        Path source = directory.resolve("named-ports.synmodel"), target = directory.resolve("named-result.synmodel");
        var data = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 4));
        var offset = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("bias", StateRole.BUFFER, offset.descriptor())));
        var adjust = Model.define(PrecisionPolicy.FLOAT32, List.of(data), schema, Map.of("bias", offset),
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().add(state.get("bias"))));
        var model = Model.builder().inputExact(data).then("adjust", adjust).build();
        var bias = HostValue.floats(Shape.scalar(), 10);
        var block = Model.fromSource(model.source().orElseThrow(),
                model.initialState(Map.of("adjust/bias", bias.toByteArray())));
        var revision = ModelRevision.createNative(List.of(data, data), List.of("recipe_lhs", "recipe_rhs"), PrecisionPolicy.FLOAT32)
                .withBlockAtPublication(0, "adjustment", block, 0, List.of());
        var original = revision.build(true).artifact();
        var defaults = List.of(new ModelProgram.InputDefault(1, "stats_override", "adjust/bias"));
        var program = original.program().withPortNames(List.of("leftSignal", "rightSignal"), List.of("adjusted_scores", "raw_scores"))
                .withInputDefaults(defaults);
        Artifacts.save(source, new ModelArtifact(program, original.state()));

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("a", "Output 1 · raw_scores");
            io.send("/raw_scores\r\r", "Add a layer");
            io.send("/Add\r\r", "Choose Add right operand");
            io.await("Input 2 · rightSignal", 0);
            int inspector = io.output().length();
            io.send("/leftSignal\r\r", "Preflight passed");
            io.send("\r", "Edit add-1");
            assertFalse(io.output().substring(inspector).contains("Add block input"));
            assertFalse(io.output().substring(inspector).contains("Remove last block input"));
            io.send("\033", "MODEL BUILDER");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
        }
        var saved = Artifacts.load(target);
        assertEquals(program.inputNames(), saved.program().inputNames());
        assertEquals(program.outputNames(), saved.program().outputNames());
        assertEquals(defaults, saved.program().inputDefaults());
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var inference = Execution.on(runtime).load(saved).compileInference()) {
            var left = HostValue.floats(data.shape(), 2, 3, 4, 8);
            var right = HostValue.floats(data.shape(), 8, 6, 12, 16);
            var inputs = List.of(left, right);
            var results = inference.run(inputs);
            assertArrayEquals(new float[]{12, 13, 14, 18}, results.getFirst().toFloatArray());
            assertArrayEquals(new float[]{10, 9, 16, 24}, results.getLast().toFloatArray());
            assertArrayEquals(new float[]{3, 4, 5, 9}, inference.run(inputs,
                    Map.of("stats_override", HostValue.floats(Shape.scalar(), 1))).getFirst().toFloatArray());
        }
    }

    @Test void nativeRotaryPaletteAcceptsPositionAndMaskShapesAcrossTimeNotHeads() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 5, 8));
        var positions = new TensorDescriptor(DataType.INT64, Shape.of(2, 5));
        var mask = new TensorDescriptor(DataType.BOOL, Shape.of(2, 5));
        var roles = LayerPreset.ROTARY_POSITIONS.sides(List.of(input), PrecisionPolicy.FLOAT32);
        assertTrue(roles.getFirst().compatible().test(positions));
        assertTrue(roles.getLast().compatible().test(mask));
        assertFalse(roles.getFirst().compatible().test(new TensorDescriptor(DataType.INT64, Shape.of(2, 3))));
        var boundary = List.of(input, positions, mask);
        assertEquals(boundary, LayerPreset.ROTARY_POSITIONS.build("rotate", boundary, PrecisionPolicy.FLOAT32)
                .inputDescriptors());
    }

    @Test void nativeFlattenEditsTheAxisRangeInsteadOfALiteralShape() throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var original = directory.resolve("flatten-draft.synmodel");
        var target = directory.resolve("flatten-edited.synmodel");
        Artifacts.save(original, ModelRevision.createNative(List.of(input), PrecisionPolicy.FLOAT32).build(true).artifact());
        try (var io = new Session(CliOptions.parse("inspect", "--model", original.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("/Flatten\r\r", "Preflight passed");
            io.send("\r", "Edit flatten-1");
            io.send("/Axes\r\r", "Edit flatten-1 / Axes");
            io.send("\025[0, -1]\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
        }
        var reopened = Artifacts.load(target);
        var source = reopened.program().source().orElseThrow();
        assertEquals(Shape.of(6), source.structure().layer().outputs().getFirst().shape());
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var inference = Execution.on(runtime).load(reopened).compileInference()) {
            var output = inference.run(List.of(HostValue.floats(input.shape(), 3, 5, 7, 11, 13, 17))).getFirst();
            assertArrayEquals(new float[]{3, 5, 7, 11, 13, 17}, output.toFloatArray());
        }
    }

    @Test void nativeMergePickerUsesEachOperationsShapeContract() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4));
        var same = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4));
        var differentColumns = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var differentRows = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 4));
        var broadcast = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 4));
        var stack = LayerPreset.STACK.sides(List.of(input), PrecisionPolicy.FLOAT32).getFirst().compatible();
        var concat = LayerPreset.CONCAT.sides(List.of(input), PrecisionPolicy.FLOAT32).getFirst().compatible();
        var divide = LayerPreset.DIVIDE.sides(List.of(input), PrecisionPolicy.FLOAT32).getFirst().compatible();
        assertTrue(stack.test(same));
        assertFalse(stack.test(broadcast));
        assertTrue(concat.test(differentColumns));
        assertFalse(concat.test(differentRows));
        assertTrue(divide.test(broadcast));
        assertFalse(divide.test(differentColumns));
    }

    @Test void editsNonidentityNativePermuteTileAndPaddingAndReopensTheValues() throws Exception {
        Path target = directory.resolve("shape-transforms.synmodel");
        try (var io = new Session(null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/New Model\r\r", "MODEL BUILDER / input data type");
            io.send("\r", "Input shape");
            io.send("\0252,3\r", "Preflight passed");

            io.send("a", "Add a layer");
            io.send("/Permute\r\r", "Preflight passed");
            io.send("\r", "Edit permute-1");
            io.send("/Axes\r\r", "Edit permute-1 / Axes");
            io.send("\025[1, 0]\r", "Preflight passed");

            io.send("a", "Add a layer");
            io.send("/Tile\r\r", "Preflight passed");
            io.send("\r", "Edit tile-2");
            io.send("/Repeats\r\r", "Edit tile-2 / Repeats");
            io.send("\025[1, 2]\r", "Preflight passed");

            io.send("a", "Add a layer");
            io.send("/Pad\r\r", "Preflight passed");
            io.send("\r", "Edit pad-3");
            io.send("/Padding\r\r", "Edit pad-3 / Padding before");
            io.send("\025[0, 1]\r", "Edit pad-3 / Padding after");
            io.send("\025[1, 0]\r", "Edit pad-3 / Padding value");
            io.send("\025-1\r", "Preflight passed");

            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
        }

        var saved = Artifacts.load(target);
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var inference = Execution.on(runtime).load(saved).compileInference()) {
            var result = inference.run(List.of(HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6))).getFirst();
            assertEquals(Shape.of(4, 5), result.descriptor().shape());
            assertArrayEquals(new float[]{-1, 1, 4, 1, 4, -1, 2, 5, 2, 5, -1, 3, 6, 3, 6, -1, -1, -1, -1, -1},
                    result.toFloatArray());
        }
    }

    @Test void resizesANativeLinearBeforeReluAndReportsMixedSavedAndNewWeights() throws Exception {
        Path source = directory.resolve("old-width.synmodel"), target = directory.resolve("new-width.synmodel");
        var data = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 4));
        var original = ModelRevision.createNative(List.of(data, data), PrecisionPolicy.FLOAT32)
                .withBlockAtPublication(0, "first", Model.builder().inputExact(data).named("first").linear(32).build(), 0, List.of())
                .withBlockAtPublication(1, "second", Model.builder().inputExact(data).named("second").linear(32).build(), 0, List.of())
                .build(true).artifact();
        Artifacts.save(source, original);

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("a", "Add layer / choose publication");
            io.send("\r", "Add a layer");
            io.send("/ReLU\r\r", "Preflight passed");
            io.send("\033[Z\033[Z\r", "Edit first");
            io.send("/outFeatures\r\r", "Edit first / outFeatures");
            io.send("\0257\r", "Preflight passed");
            int plan = io.output().length();
            io.send("\033OS/Go to Training plan\r\r", "New training plan");
            io.await("Saved and freshly initialized model weights", plan);
            io.send("\033OS/Go to Model\r\r", "MODEL BUILDER");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
        }

        var saved = Artifacts.load(target);
        assertEquals(-1L, original.state().data("second/weight").mismatch(saved.state().data("second/weight")));
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var inference = Execution.on(runtime).load(saved).compileInference()) {
            var sample = HostValue.floats(data.shape(), 3, -2, 5, 1);
            var results = inference.run(List.of(sample, sample));
            assertEquals(Shape.of(1, 7), results.getFirst().descriptor().shape());
            assertEquals(Shape.of(1, 32), results.getLast().descriptor().shape());
            for (var value : results.getFirst().toFloatArray()) assertTrue(value >= 0);
        }
    }

    @Test void nativeCatalogLinearPreservesAnExistingTypedInlet() throws Exception {
        var file = directory.resolve("linear-before-relu.synmodel");
        try (var io = new Session(null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/New Model\r\r", "MODEL BUILDER / input data type");
            io.send("\r", "Input shape");
            io.send("\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("/ReLU\r\r", "Preflight passed");
            io.send("\r", "Edit relu-1");
            io.send("/Insert layer before\r\r", "Add a layer");
            io.send("/Linear\r\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + file + "\r", "Selected N0");
        }
        var saved = Artifacts.load(file);
        var source = saved.program().source().orElseThrow();
        var linear = source.structure().children().getFirst();
        var relu = source.structure().children().get(1);
        assertEquals("Linear", linear.layer().kind());
        assertEquals("ReLU", relu.layer().kind());
        assertEquals(Shape.of(4, 4), saved.state().schema().entry("linear-2/weight").descriptor().shape());
        var ports = new AuthoredPorts(source.graph());
        assertEquals(withoutAliases(ports, linear.anchor().orElseThrow().result()),
                withoutAliases(ports, ports.inputs(relu).getFirst()));
    }

    @Test void newNativeDraftInsertsOnALinearEdgeAndTrainsBeforeFirstSave() throws Exception {
        Path target = directory.resolve("native-training.synmodel");
        try (var io = new Session(null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/New Model\r\r", "MODEL BUILDER / input data type");
            io.send("\r", "Input shape");
            io.send("\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("/ReLU\r\r", "Preflight passed");
            io.send("\r", "Edit relu-2");
            io.send("/Insert layer before\r\r", "Add a layer");
            io.send("/Tanh\r\r", "Preflight passed");
            io.send("\r", "Edit tanh-3");
            io.send("/Insert layer after\r\r", "Add a layer");
            io.send("/Identity\r\r", "Preflight passed");
            io.send("u", "Undo · Draft state restored");
            io.send("U", "Redo · Draft state restored");
            io.send("t", "Choose a loss for the new training program");
            io.send("\r", "Initialize a new optimizer");
            io.send("/SGD\r\r", "Learning rate");
            io.send("\r", "New SGD program ready");
            int plan = io.output().length();
            io.send("\033OS/Go to Training plan\r\r", "New training plan");
            io.await("Mean squared error · Output 0 · SGD", plan);
            io.await("Edit training program...", plan);
            io.await("Fresh weights and optimizer from the edited model definition", plan);
            io.send("\033OS/Go to Model\r\r", "MODEL BUILDER");
            assertFalse(Files.exists(target));
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
            assertTrue(io.started.isEmpty());
        }

        var saved = Artifacts.load(target);
        var source = saved.program().source().orElseThrow();
        assertInstanceOf(Sgd.class, saved.program().training().orElseThrow().optimizer());
        assertEquals(List.of("linear-1", "tanh-3", "identity-4", "relu-2"), source.structure().children().stream()
                .filter(use -> !use.layer().kind().equals("ScopeOutput")).map(use -> use.layer().name()).toList());
        for (var operation : List.of(ElementwiseOperation.Tanh.class, ElementwiseOperation.Relu.class))
            assertTrue(source.graph().nodes().stream().anyMatch(node ->
                    node.operation() instanceof GraphOperation.Primitive primitive && operation.isInstance(primitive.operation())));
        var expectedState = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 4)))
                .named("linear-1").linear(32).build().initialState();
        for (var entry : expectedState.schema().entries())
            assertEquals(-1L, expectedState.data(entry.name()).mismatch(saved.state().data(entry.name())), entry.name());
        float[] sample = {1, -2, 3, -4};
        var weights = HostValue.copyOf(saved.state().schema().entry("linear-1/weight").descriptor(),
                saved.state().data("linear-1/weight").toArray(ValueLayout.JAVA_BYTE)).toFloatArray();
        var biases = HostValue.copyOf(saved.state().schema().entry("linear-1/bias").descriptor(),
                saved.state().data("linear-1/bias").toArray(ValueLayout.JAVA_BYTE)).toFloatArray();
        var expected = new float[32];
        for (int i = 0; i < expected.length; i++) {
            float affine = biases[i];
            for (int j = 0; j < sample.length; j++) affine += weights[i * sample.length + j] * sample[j];
            expected[i] = (float) Math.max(0, Math.tanh(affine));
        }
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var inference = Execution.on(runtime).load(saved).compileInference()) {
            assertArrayEquals(expected, inference.run(List.of(HostValue.floats(Shape.of(1, 4), sample)))
                    .getFirst().toFloatArray(), 1e-5f);
        }
    }

    @Test void importedTopKOpensWithBothNativePortsAndReversedPublications() throws Exception {
        var input = directory.resolve("ranked.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/ranked.onnx")) {
            Files.copy(stream, input);
        }
        var path = directory.resolve("ranked.synmodel");
        Artifacts.save(path, Onnx.read(input));
        Files.delete(input);
        var artifact = Artifacts.load(path);
        assertEquals(List.of("ids", "values"), artifact.program().outputNames());
        var rank = ModelRevision.open(artifact).authoredSource().orElseThrow().structure().children().getFirst();
        assertEquals("rank", rank.layer().name());
        assertEquals(2, rank.layer().outputs().size());
        try (var io = inspect(path)) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Edit rank");
        }
    }

    @Test void capturedTopKReconnectionShowsTheNewOutputTypeBeforeSaveAndAfterReopen() throws Exception {
        Path source = directory.resolve("captured-top-k.synmodel"), target = directory.resolve("captured-indices.synmodel");
        var captured = saveCapturedTopK(source);
        var token = Artifacts.versionToken(source);
        var original = ArtifactInspection.open(source);
        Path copy = directory.resolve("inference-copy.synmodel");
        original.document().saveAs(original.options(), 'i', copy);
        assertEquals(captured, Artifacts.load(copy).program());

        try (var io = inspect(source)) {
            io.await("Selected N0", 0);
            int originalDiagram = io.output().length();
            io.send("\033OS/Edit as New Model\r\r", "MODEL BUILDER");
            io.await("0: i32[1,2]", originalDiagram);
            int ports = io.output().length();
            io.send("\r", "Edit captured");
            io.await("Output 0 · int32[1,2]", ports);
            io.send("/Output 0\r\r", "Source for model output 0");
            int projectedDiagram = io.output().length();
            io.send("/Captured output 1\r\r", "Captured inference");
            io.await("0: i64[1,2]", projectedDiagram);
            int edited = io.output().length();
            io.send("\r", "Edit captured");
            io.await("Output 0 · int64[1,2] ← captured 1", edited);
            assertFalse(Files.exists(target), "the edited descriptor is visible before any save");
            io.send("\033", "MODEL BUILDER");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
            assertTrue(io.started.isEmpty());
        }

        assertEquals(token, Artifacts.versionToken(source));
        assertEquals(captured, Artifacts.load(source).program());
        var reopened = Artifacts.load(target);
        var indices = new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.of(1, 2)));
        assertEquals(List.of(indices, indices), reopened.program().outputTypes());
        assertEquals(List.of("values", "indices"), reopened.program().outputNames());
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var compiled = Execution.on(runtime).load(reopened).compileInference()) {
            var results = compiled.run(List.of(HostValue.ints(Shape.of(1, 4), 2, 9, -3, 5)));
            assertArrayEquals(new long[]{1, 3}, results.getFirst().toLongArray());
            assertArrayEquals(new long[]{1, 3}, results.getLast().toLongArray());
        }

        try (var io = inspect(target)) {
            io.await("Selected N0", 0);
            int reopenedDiagram = io.output().length();
            io.send("\033OS/Edit as New Model\r\r", "MODEL BUILDER");
            io.await("0: i64[1,2]", reopenedDiagram);
            int ports = io.output().length();
            io.send("\r", "Edit captured");
            io.await("Output 0 · int64[1,2]", ports);
            assertTrue(io.started.isEmpty());
        }
    }

    @Test void restoringCapturedOutputsBeforeSavingPreservesValuesAndIndices() throws Exception {
        Path source = directory.resolve("captured-top-k.synmodel"), target = directory.resolve("restored-top-k.synmodel");
        var captured = saveCapturedTopK(source);
        var token = Artifacts.versionToken(source);
        try (var io = inspect(source)) {
            io.await("Selected N0", 0);
            int originalDiagram = io.output().length();
            io.send("\033OS/Edit as New Model\r\r", "MODEL BUILDER");
            io.await("0: i32[1,2]", originalDiagram);
            for (int output : List.of(1, 0)) {
                io.send("\r", "Edit captured");
                io.send("/Output 0\r\r", "Source for model output 0");
                int diagram = io.output().length();
                io.send("/Captured output " + output + "\r\r", "Captured inference");
                io.await(output == 1 ? "0: i64[1,2]" : "0: i32[1,2]", diagram);
            }
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
        }

        assertEquals(token, Artifacts.versionToken(source));
        var restored = Artifacts.load(target);
        assertEquals(captured.outputNames(), restored.program().outputNames());
        assertEquals(captured.outputTypes(), restored.program().outputTypes());
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var compiled = Execution.on(runtime).load(restored).compileInference()) {
            var results = compiled.run(List.of(HostValue.ints(Shape.of(1, 4), 2, 9, -3, 5)));
            assertArrayEquals(new int[]{9, 5}, results.getFirst().toIntArray());
            assertArrayEquals(new long[]{1, 3}, results.getLast().toLongArray());
        }
    }

    private ModelProgram saveCapturedTopK(Path destination) throws IOException {
        var input = new TensorDescriptor(DataType.INT32, Shape.of(1, 4));
        var topK = Selection.topK("top-k", input, 2, -1, PrecisionPolicy.FLOAT32);
        var inference = ModelPreparation.inference(topK, topK.initialState()).program().inference();
        var captured = new ModelProgram(inference, Optional.empty(), Map.of())
                .withPortNames(List.of("input"), List.of("values", "indices"));
        Artifacts.save(destination, new ModelArtifact(captured, topK.initialState()));
        return captured;
    }

    @Test void capturedReplacementCanReuseASourceAliasWithoutInheritingState() throws Exception {
        Path source = directory.resolve("captured.synmodel"), target = directory.resolve("captured-link.synmodel");
        var features = new TensorDescriptor(DataType.FLOAT64, Shape.of(1, 2));
        var codes = new TensorDescriptor(DataType.INT64, Shape.of(1, 1));
        var revision = ModelRevision.createNative(List.of(features, codes), List.of("features", "codes"), PrecisionPolicy.FLOAT64)
                .withBlockAtPublication(0, "original", Model.builder().inputExact(features).precision(PrecisionPolicy.FLOAT64)
                        .named("original").linear(2).build(), 0, List.of());
        var trained = revision.build(true).prepareTraining(0, features,
                (value, targetValue) -> value.meanSquaredError(targetValue, LossReduction.NONE), new Sgd(.01));
        var program = trained.program();
        var captured = new ModelProgram(program.inference(), program.training(), program.dimensions())
                .withPortNames(program.inputNames(), program.outputNames());
        Artifacts.save(source, new ModelArtifact(captured, trained.state()));
        assertEquals("Captured", ModelRevision.open(Artifacts.load(source)).definition().layer().kind());
        Files.createLink(target, source);
        byte[] original = Files.readAllBytes(source);

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "MODEL BUILDER");
            io.send("\r", "Edit captured");
            io.send("/Start a fresh NN definition\r\r", "Keep input signatures");
            io.send(DOWN + "\r", "New version / fresh weights");
            int plan = io.output().length();
            io.send("\033OS/Go to Training plan\r\r", "New training plan");
            io.await("Not configured", plan);
            io.await("Configure training program...", plan);
            assertFalse(io.output().substring(plan).contains("Edit training program..."));
            io.send("\033OS/Go to Model\r\r", "MODEL BUILDER");
            io.send("u", "Undo · Saved state restored");
            io.send("\r", "Edit captured");
            io.send("\033", "MODEL BUILDER");
            io.send("U", "Redo · Draft state restored");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Replace existing file");
            io.send(DOWN + "\r", "Selected N0");
        }

        assertArrayEquals(original, Files.readAllBytes(source));
        var saved = Artifacts.load(target);
        assertEquals(List.of("features", "codes"), saved.program().inputNames());
        var authored = saved.program().source().orElseThrow();
        assertEquals(PrecisionPolicy.FLOAT64, authored.precision());
        assertEquals(List.of(features, codes), authored.structure().layer().inputs());
        assertFalse(saved.program().training().isPresent());
        assertTrue(saved.state().schema().entries().isEmpty());
        assertTrue(saved.runSection().isEmpty());
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var inference = Execution.on(runtime).load(saved).compileInference()) {
            var values = inference.run(List.of(HostValue.doubles(features.shape(), 3, -4), HostValue.longs(codes.shape(), 7)));
            assertArrayEquals(new double[]{3, -4}, values.getFirst().toDoubleArray());
            assertArrayEquals(new long[]{7}, values.getLast().toLongArray());
        }
    }

    @Test void builderEditsInTheInspectorAndSavesASeparateTrainableVersion() throws Exception {
        Path source = directory.resolve("source.synmodel");
        Path revised = directory.resolve("revised.synmodel");
        var input = new TensorDescriptor(DataType.FLOAT64, Shape.of(1, 1));
        var head = Model.builder().precision(PrecisionPolicy.FLOAT64).inputExact(input).named("head").linear(1).build();
        var built = ModelRevision.createNative(List.of(input), PrecisionPolicy.FLOAT64)
                .withBlockAtPublication(0, "head", head, 0, List.of()).build(true).artifact();
        Artifacts.save(source, built);
        byte[] original = Files.readAllBytes(source);
        try (var io = inspect(source)) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Edit head");
            io.send("/outFeatures\r\r", "Edit head / outFeatures");
            io.send("\0252\r", "Preflight passed");
            io.send("\r", "Edit head");
            io.send("/Configure training\r\r", "Use this NN definition for new training");
            io.send(DOWN + "\r", "Choose a loss for the new training program");
            io.send("\r", "Initialize a new optimizer");
            io.send("\r", "Learning rate");
            io.send("\r", "New AdamW program ready");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + revised + "\r", "Selected N0");
            assertArrayEquals(original, Files.readAllBytes(source));
            var saved = Artifacts.load(revised);
            assertTrue(saved.program().training().isPresent());
            assertEquals(Shape.of(1, 2), ModelRevision.open(saved).build(true).model().orElseThrow().outputDescriptor().shape());
            assertEquals(0, io.started.size(), "editing and saving a model should be cold");
            try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
                 var training = Execution.on(runtime).load(revised).compileTraining()) {
                var loss = training.run(List.of(HostValue.doubles(Shape.of(1, 1), 2),
                        HostValue.doubles(Shape.of(1, 2), 0, 1)));
                assertTrue(Double.isFinite(loss.toDoubleArray()[0]));
            }
        }
    }

    @Test void editsAnAuthoredInputShapeWithoutChangingItsWeightsOrOriginalFile() throws Exception {
        Path source = directory.resolve("authored-input.synmodel"), target = directory.resolve("resized-input.synmodel");
        var model = Model.builder().input(DataType.FLOAT32, 2, 4).named("head").linear(2).build();
        var initial = model.initialState(Map.of(
                "head/weight", HostValue.floats(Shape.of(2, 4), 1, -2, 3, -4, 5, -6, 7, -8).toByteArray(),
                "head/bias", HostValue.floats(Shape.of(2), -.5f, .75f).toByteArray()));
        Artifacts.save(source, ModelPreparation.inference(model, initial));
        var origin = Artifacts.versionToken(source);

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\033[A", "Edit input 0 shape");
            io.send("\r", "Edit model");
            io.send("/input 0 shape\r\r", "Input 0 shape (comma-separated");
            io.send("\0253,4\r", "Preflight passed");
            io.send("u", "Undo ·");
            io.send("U", "Redo ·");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
            assertTrue(io.started.isEmpty(), "geometry edits must not start a Studio worker");
        }

        assertEquals(origin, Artifacts.versionToken(source));
        var saved = Artifacts.load(target);
        var authored = saved.program().source().orElseThrow();
        assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 4)), authored.structure().layer().inputs().getFirst());
        assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2)), authored.structure().layer().outputs().getFirst());
        assertSnapshotBytes(initial, saved.state());
    }

    private static ModelArtifact authoredWiredFixture() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var revision = ModelRevision.createNative(List.of(input, input), List.of("left", "right"), PrecisionPolicy.FLOAT32)
                .withBlockAtPublication(0, "positive", LayerPreset.RELU.build("positive",
                        List.of(input), PrecisionPolicy.FLOAT32), 0, List.of());
        var rawRight = inputAnchor(revision, 1);
        revision = revision.withBlock("other", LayerPreset.RELU.build("other",
                List.of(input), PrecisionPolicy.FLOAT32), List.of(rawRight));
        var other = revision.definition().children().get(1);
        var built = revision.withUseName(other.useId().orElseThrow(), "positive").build(true).artifact();
        var named = built.program().withPortNames(List.of("left", "right"), List.of("features", "passthrough"));
        return new ModelArtifact(named, built.state());
    }

    private static ModelStructure.Anchor inputAnchor(ModelRevision revision, int index) {
        var source = revision.authoredSource().orElseThrow();
        return new ModelStructure.Anchor(List.of(), source.graph().inputs().get(source.inputs().get(index).graphInputIndex()));
    }

    @Test void nativeOutputPickerDistinguishesEquallyNamedResults() throws Exception {
        Path source = directory.resolve("duplicate-uses.synmodel"), target = directory.resolve("selected-use.synmodel");
        var artifact = authoredWiredFixture();
        Artifacts.save(source, artifact);
        var results = artifact.program().source().orElseThrow().structure().children().stream()
                .filter(use -> use.layer().name().equals("positive"))
                .map(use -> use.anchor().orElseThrow().result().value()).toList();

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\033[A\r", "Edit model");
            int choosing = io.output().length();
            io.send("/Add model output\r\r", "Source for new model output");
            io.await("value #" + results.getFirst(), choosing);
            io.await("value #" + results.getLast(), choosing);
            io.send("/value #" + results.getLast() + "\r\r", "New model output name");
            io.send("\025secondPositive\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
        }

        var saved = Artifacts.load(target);
        assertEquals(List.of("features", "passthrough", "secondPositive"), saved.program().outputNames());
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var inference = Execution.on(runtime).load(saved).compileInference()) {
            var left = HostValue.floats(Shape.of(1, 2), -1, 2);
            var right = HostValue.floats(Shape.of(1, 2), 3, -4);
            var values = inference.run(List.of(left, right));
            assertArrayEquals(new float[]{0, 2}, values.getFirst().toFloatArray());
            assertArrayEquals(new float[]{3, 0}, values.getLast().toFloatArray());
        }
    }

    @Test void insertsAfterARewiredPrimaryResultOfANativeBlockTuple() throws Exception {
        Path source = directory.resolve("tuple.synmodel"), target = directory.resolve("activated-tuple.synmodel");
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 2));
        var gru = Recurrent.bidirectionalGru("bidir", input, 2, RecurrentInitialState.ZERO, SequenceLengths.FULL,
                PrecisionPolicy.FLOAT32, InitializationOptions.defaults(53));
        var artifact = ModelRevision.createNative(List.of(input), PrecisionPolicy.FLOAT32)
                .withBlockAtPublication(0, "bidir", gru, 0, List.of()).build(true).artifact();
        Artifacts.save(source, artifact);

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\033[A\r", "Edit model");
            io.send("/Connect output 0\r\r", "Connect output 0 / output_0");
            io.send("/BidirectionalGRU\r\r", "Preflight passed");
            io.send("\t\r", "Edit bidir");
            io.send("/Insert layer after\r\r", "Add a layer");
            io.send("/Tanh\r\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
        }

        var saved = Artifacts.load(target);
        assertSnapshotBytes(artifact.state(), saved.state());
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var before = Execution.on(runtime).load(artifact).compileInference();
             var after = Execution.on(runtime).load(saved).compileInference()) {
            var values = List.of(HostValue.floats(input.shape(), 3, -2, 5, 1));
            var expected = before.run(values).getFirst().toFloatArray();
            for (int i = 0; i < expected.length; i++) expected[i] = (float) Math.tanh(expected[i]);
            assertArrayEquals(expected, after.run(values).getFirst().toFloatArray(), 1e-5f);
        }
    }

    @Test void nativeInsertAfterDisambiguatesSameNamedConsumersAndEditsOnlyTheChosenInlet() throws Exception {
        Path source = directory.resolve("duplicate-edges.synmodel"), target = directory.resolve("selected-edge.synmodel");
        var data = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var revision = ModelRevision.createNative(List.of(data, data), PrecisionPolicy.FLOAT32)
                .withBlockAtPublication(0, "common", Model.builder().inputExact(data).named("common").identity().build(), 0, List.of());
        var shared = revision.definition().children().getFirst().anchor().orElseThrow();
        revision = revision
                .withBlock("left", Model.builder().inputExact(data).named("left").identity().build(), List.of(shared))
                .withBlock("right", Model.builder().inputExact(data).named("right").identity().build(), List.of(shared));
        var left = revision.definition().children().get(1);
        var right = revision.definition().children().get(2);
        int leftInlet = left.children().getFirst().anchor().orElseThrow().result().value();
        int rightInlet = right.children().getFirst().anchor().orElseThrow().result().value();
        revision = revision.withPublication(0, left.anchor().orElseThrow()).withPublication(1, right.anchor().orElseThrow())
                .withUseName(left.useId().orElseThrow(), "branch").withUseName(right.useId().orElseThrow(), "branch");
        Artifacts.save(source, revision.build(true).artifact());

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Edit common");
            int choices = io.output().length();
            io.send("/Insert layer after\r\r", "Insert layer after / choose connection");
            io.await("inlet #" + leftInlet + " / operand 0", choices);
            io.await("inlet #" + rightInlet + " / operand 0", choices);
            io.send("/inlet #" + rightInlet + " / operand 0\r\r", "Add a layer");
            io.send("/Tanh\r\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
        }

        var saved = Artifacts.load(target);
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var inference = Execution.on(runtime).load(saved).compileInference()) {
            var sample = HostValue.floats(data.shape(), -1, 2);
            var unused = HostValue.floats(data.shape(), 3, 4);
            var results = inference.run(List.of(sample, unused));
            assertArrayEquals(sample.toFloatArray(), results.getFirst().toFloatArray());
            assertArrayEquals(new float[]{(float) Math.tanh(-1), (float) Math.tanh(2)}, results.getLast().toFloatArray(), 1e-5f);
        }
    }

    @Test void reconnectsAPublicationByNameInTheAuthoredStudioInspector() throws Exception {
        Path source = directory.resolve("wired-input.synmodel"), target = directory.resolve("rewired-output.synmodel");
        var original = authoredWiredFixture();
        Artifacts.save(source, original);
        var authored = original.program().source().orElseThrow();
        var otherResult = authored.structure().children().stream().filter(use -> use.layer().name().equals("positive"))
                .skip(1).findFirst().orElseThrow().anchor().orElseThrow().result();
        var rawRight = authored.graph().inputs().get(authored.inputs().get(1).graphInputIndex());

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\033[A", "Connect output 0");
            io.send("\r", "Edit model");
            io.send("/Connect output 1\r\r", "Connect output 1 / passthrough");
            io.send("\r", "MODEL BUILDER");
            io.send("\r", "Edit model");
            io.send("/Connect output 0\r\r", "Connect output 0 / features");
            io.send("/value #" + otherResult.value() + "\r\r", "Preflight passed");
            io.send("u", "Undo · Saved state restored");
            io.send("U", "Redo ·");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
        }

        var saved = Artifacts.load(target);
        assertEquals(List.of("features", "passthrough"), saved.program().outputNames());
        var savedSource = saved.program().source().orElseThrow();
        var passthrough = savedSource.computation().graph().forwardOutputs().get(1);
        assertEquals(List.of(rawRight), new AuthoredPorts(savedSource.graph()).producer(passthrough).inputs());
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var inference = Execution.on(runtime).load(saved).compileInference()) {
            var left = HostValue.floats(Shape.of(1, 2), -1, 2);
            var right = HostValue.floats(Shape.of(1, 2), 3, -4);
            var result = inference.run(List.of(left, right));
            assertArrayEquals(new float[]{3, 0}, result.getFirst().toFloatArray());
            assertArrayEquals(right.toFloatArray(), result.getLast().toFloatArray());
        }
    }

    @Test void insertsACatalogActivationOnTheSelectedNativePublicationInStudio() throws Exception {
        Path source = directory.resolve("insert-source.synmodel"), target = directory.resolve("insert-target.synmodel");
        var revision = ModelRevision.open(authoredWiredFixture());
        var authored = revision.authoredSource().orElseThrow();
        var leftInput = authored.graph().inputs().get(authored.inputs().getFirst().graphInputIndex());
        Artifacts.save(source, revision.withPublication(0, new ModelStructure.Anchor(List.of(), leftInput)).build(true).artifact());
        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\033[A", "Insert on output 1");
            io.send("\r", "Edit model");
            io.send("/Insert on output 1\r\r", "Insert activation before passthrough");
            io.send("/Leaky\r\r", "Preflight passed");
            io.send("u", "Undo · Saved state restored");
            io.send("U", "Redo ·");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
            assertTrue(io.started.isEmpty(), "insertion and saving must not start a Studio worker");
        }

        var saved = Artifacts.load(target);
        assertEquals(List.of("features", "passthrough"), saved.program().outputNames());
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var inference = Execution.on(runtime).load(saved).compileInference()) {
            var left = HostValue.floats(Shape.of(1, 2), -1, 2);
            var right = HostValue.floats(Shape.of(1, 2), -4, 3);
            var result = inference.run(List.of(left, right));
            assertArrayEquals(new float[]{-1, 2}, result.getFirst().toFloatArray());
            assertArrayEquals(new float[]{-.04f, 3}, result.getLast().toFloatArray());
        }
    }

    @Test void removesAnAuthoredLayerThroughStudioAndReopensTheBypass() throws Exception {
        Path source = directory.resolve("remove-source.synmodel"), target = directory.resolve("remove-target.synmodel");
        var model = Model.builder().input(DataType.FLOAT32, 1, 2)
                .named("positive").relu().named("head").linear(1).build();
        var initial = model.initialState(Map.of(
                "head/weight", HostValue.floats(Shape.of(1, 2), 2, 3).toByteArray(),
                "head/bias", HostValue.floats(Shape.of(1), 5).toByteArray()));
        var original = ModelPreparation.inference(model, initial);
        Artifacts.save(source, original);
        var before = ModelRevision.open(original).definition().children();
        byte[] sourceBytes = Files.readAllBytes(source);

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\tx", "head: removal needs one connected data input");
            io.send("\033[Z\r", "Edit positive");
            io.send("/Remove layer\r\r", "Preflight passed");
            io.send("\r", "Edit head");
            io.send("\033", "MODEL BUILDER");
            io.send("u", "Undo · Saved state restored");
            io.send("\033[Z\r", "Edit positive");
            io.send("\033", "MODEL BUILDER");
            io.send("U", "Redo · Draft state restored");
            io.send("\r", "Edit head");
            io.send("\033", "MODEL BUILDER");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
            assertEquals(0, io.started.size(), "authoring must not start a Studio worker");
        }

        try (var io = new Session(CliOptions.parse("inspect", "--model", target.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Edit head");
        }

        assertArrayEquals(sourceBytes, Files.readAllBytes(source));
        var saved = Artifacts.load(target);
        var after = ModelRevision.open(saved).definition().children();
        assertEquals(List.of("head"), after.stream().map(use -> use.layer().name()).toList());
        assertEquals(before.getLast().useId(), after.getFirst().useId());
        assertEquals(original.program().outputNames(), saved.program().outputNames());
        assertSnapshotBytes(initial, saved.state());

        List<HostValue> input = List.of(HostValue.floats(Shape.of(1, 2), -4, 2));
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var baseline = Execution.on(runtime).load(original).compileInference();
             var edited = Execution.on(runtime).load(saved).compileInference()) {
            assertArrayEquals(new float[]{11}, baseline.run(input).getFirst().toFloatArray());
            assertArrayEquals(new float[]{3}, edited.run(input).getFirst().toFloatArray());
        }
    }

    @Test void authoredRemovalHistoryKeepsTheSurvivingCompositeOpen() throws Exception {
        Path source = directory.resolve("remove-before-composite.synmodel");
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var body = Model.builder().inputExact(input).named("inner").tanh().named("finish").sigmoid().build();
        var model = Model.builder().inputExact(input).named("positive").relu().then("surviving", body).build();
        Artifacts.save(source, ModelPreparation.inference(model, model.initialState()));

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("x", "Preflight passed");
            io.send("g", " /  surviving/model");
            io.send("\r", "Edit surviving/inner");
            io.send("\033", "MODEL BUILDER");
            io.send("u", "Undo · Saved state restored");
            io.send("\r", "Edit surviving/inner");
            io.send("\033", "MODEL BUILDER");
            io.send("U", "Redo · Draft state restored");
            io.send("\r", "Edit surviving/inner");
        }
    }

    @Test void authoredGatherAxisCanBeCorrectedUndoneAndEditedAgainThroughStudio() throws Exception {
        Path source = directory.resolve("original.synmodel"), revised = directory.resolve("moved-axis.synmodel");
        var model = authoredModel();
        var initial = model.initialState(Map.of(
                "encoder/weight", authoredValues(Shape.of(64, 128)).toByteArray(),
                "encoder/bias", authoredValues(Shape.of(64)).toByteArray(),
                "head/weight", authoredValues(Shape.of(10, 64)).toByteArray(),
                "head/bias", authoredValues(Shape.of(10)).toByteArray()));
        Artifacts.save(source, ModelPreparation.inference(model, initial));
        byte[] sourceBytes = Files.readAllBytes(source);

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Edit encoder");
            io.send("\033", "Preflight passed");
            io.send("\t\r", "Edit activation");
            io.send("\033", "Preflight passed");
            io.send("\t\r", "axis · 1");
            io.send("/axis\r\r", "Edit selected / axis");
            io.send("\025-4\r", "selected.axis");
            io.send("\025-3\r", "Preflight passed");

            io.send("u", "Undo ·");
            io.send("\r", "axis · 1");
            io.send("\033", "MODEL BUILDER");
            io.send("U", "Redo ·");
            io.send("\r", "axis · -3");
            io.send("/axis\r\r", "Edit selected / axis");
            io.send("\0250\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + revised + "\r", "Selected N0");
            assertEquals(0, io.started.size(), "authoring must not start a Studio worker");
        }

        assertArrayEquals(sourceBytes, Files.readAllBytes(source));
        var original = ArtifactInspection.open(source).document().model();
        var saved = ArtifactInspection.open(revised).document().model();
        var before = assertAuthoredGraph(original, "encoder", 1, Shape.of(2, 3, 64), Shape.of(2, 3, 10));
        var after = assertAuthoredGraph(saved, "encoder", 0, Shape.of(3, 8, 64), Shape.of(3, 8, 10));
        assertAuthoredIdentities(before, after);
        assertSnapshotBytes(initial, saved.state());
    }

    @Test void reopenedReductionEditsPreserveSignedAxesAndUseIdentity() throws Exception {
        Path source = directory.resolve("reduction.synmodel"), revised = directory.resolve("edited-reduction.synmodel");
        var model = Model.builder().input(DataType.FLOAT32, 2, 3, 4)
                .named("reduce").sum(1, false).build();
        Artifacts.save(source, ModelPreparation.inference(model, model.initialState()));
        var before = ModelRevision.open(ArtifactInspection.open(source).document().model()).definition().children().getFirst();

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Axes · [1]");
            io.send("/Axes\r\r", "Axes (e.g.");
            io.send("\025[-1, 0]\r", "Preflight passed");

            io.send("\r", "Axes · [-1, 0]");
            io.send("/Axes\r\r", "Axes (e.g.");
            io.send("\025[]\r", "Preflight passed");
            io.send("\r", "Axes · []");
            io.send("\033", "MODEL BUILDER");
            io.send("u", "Undo ·");

            io.send("\r", "Keep dimensions · No");
            io.send("/Keep dimensions\r\r", "/ Keep dimensions");
            io.send("/Yes\r\r", "Preflight passed");
            io.send("\r", "Keep dimensions · Yes");
            io.send("\033", "MODEL BUILDER");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + revised + "\r", "Selected N0");
        }

        var saved = ModelRevision.open(ArtifactInspection.open(revised).document().model()).definition().children().getFirst();
        assertEquals(before.useId(), saved.useId());
        assertEquals("[-1, 0]", saved.attributes().get("axes"));
        assertEquals("true", saved.attributes().get("keepDimensions"));
        assertEquals(Shape.of(1, 3, 1), saved.layer().outputs().getFirst().shape());
    }

    @Test void importedInactiveDropoutProbabilityIsReadOnly() throws Exception {
        var input = directory.resolve("inactive.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/inactive-dropout.onnx")) {
            Files.copy(stream, input);
        }
        var path = directory.resolve("inactive.synmodel");
        Artifacts.save(path, Onnx.read(input));
        var gate = ModelRevision.open(Artifacts.load(path)).definition().children().getFirst();
        var diagram = LayerDiagrams.of(gate);
        assertTrue(diagram.nodes().stream().anyMatch(node -> node.target() instanceof MermaidDiagram.Computation op
                && op.name().equals("disabled dropout")));
        assertFalse(diagram.nodes().stream().anyMatch(node -> node.target() instanceof MermaidDiagram.Computation op
                && (op.name().contains("RNG") || op.name().contains("mask"))));
        try (var io = new Session(CliOptions.parse("inspect", "--model", path.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Probability (read-only)");
            assertFalse(io.output().contains("Probability · 0.5"));
            io.send("/Replace with training Dropout\r\r", "Training Dropout probability");
            io.send("\0250.25\r", "Training Dropout seed");
            io.send("\02542\r", "Preflight passed");
            io.send("u", "Undo · Saved state restored");
            io.send("U", "Redo · Draft state restored");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + path + "\r", "Replace existing file");
            io.send(DOWN + "\r", "Selected N0");
        }
        var active = Artifacts.load(path);
        assertTrue(active.program().source().orElseThrow().modeInputIndex().isPresent());
        assertTrue(active.state().schema().entries().stream().anyMatch(entry -> entry.name().endsWith("/rng")));
        assertEquals("0.25", ModelRevision.open(active).definition().children().getFirst().attributes().get("probability"));
    }

    @Test void importedAffineModelUsesNativeCommandsAndExportsOverTheSourcePath() throws Exception {
        var input = directory.resolve("shared.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/shared-default.onnx")) {
            Files.copy(stream, input);
        }
        var path = Files.writeString(directory.resolve("shared.synmodel"), "replace me");
        var revised = directory.resolve("revision.synmodel");
        try (var io = new Session(null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/Import ONNX\r\r", "Import ONNX file");
            io.send(input + "\r", "Save imported ONNX as .synmodel");
            io.send("\r", "Replace existing file");
            io.send("\r", "Choose a new file or confirm replacement.");
            assertEquals("replace me", Files.readString(path));
            io.send("\r", "Replace existing file");
            io.send(DOWN + "\r", "Selected N0");
        }
        var original = Artifacts.load(path);
        var weight = ModelRevision.open(original).convertibleBuffers().iterator().next();
        var bias = original.program().inputDefaults().getFirst().stateName();
        try (var io = inspect(path)) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Convert weight to parameter");
            assertFalse(io.output().contains("Convert bias to parameter"));
            io.send("/Convert weight\r\r", "for every use");
            io.send("\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("/ReLU\r\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + revised + "\r", "Selected N0");
            io.send("\033OS/Save or export active file\r\r", "SAVE / choose file type");
            io.send("/Export ONNX\r\r\r", "Export ONNX to .onnx");
            io.send("\025" + input + "\r", "Replace existing file");
            io.send(DOWN + "\r", "Saved ONNX export");
        }
        var result = Artifacts.load(revised);
        assertEquals(List.of(weight), result.program().source().orElseThrow().trainableParameters());
        assertEquals(StateRole.BUFFER, result.state().schema().entry(bias).role());
        assertEquals(-1L, original.state().data(weight).mismatch(result.state().data(weight)));
        var exported = Onnx.read(input);
        assertEquals(result.program().portNames(), exported.program().portNames());
        var values = List.of(HostValue.floats(Shape.of(1, 1), -2));
        try (var runtime = Runtimes.open();
             var before = Execution.on(runtime).load(original).compileInference();
             var after = Execution.on(runtime).load(result).compileInference();
             var external = Execution.on(runtime).load(exported).compileInference()) {
            assertArrayEquals(new float[]{-6}, before.run(values).getFirst().toFloatArray());
            assertArrayEquals(new float[]{0}, after.run(values).getFirst().toFloatArray());
            assertArrayEquals(new float[]{0}, external.run(values).getFirst().toFloatArray());
        }
        var exchange = System.getenv("SYNAPTIK_EDITOR_EXCHANGE");
        if (exchange != null) Files.copy(revised, Path.of(exchange, "shared.synmodel"));
    }

    @Test
    @EnabledIfEnvironmentVariable(named = "SYNAPTIK_EDITOR_EXCHANGE", matches = ".+")
    void reopenWorkbenchEditAndSaveAgain() throws Exception {
        var file = Path.of(System.getenv("SYNAPTIK_EDITOR_EXCHANGE"), "shared.synmodel");
        var before = Artifacts.load(file);
        try (var io = inspect(file)) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit model\r\r", "w Save changes");
            io.send("a", "Add a layer");
            io.send("/Tanh\r\r", "Preflight passed");
            io.send("w", "Selected N0");
        }
        var after = Artifacts.load(file);
        assertEquals(before.program().source().orElseThrow().trainableParameters(),
                after.program().source().orElseThrow().trainableParameters());
        assertSnapshotBytes(before.state(), after.state());
        assertEquals(before.program().portNames(), after.program().portNames());
        try (var runtime = Runtimes.open();
             var first = Execution.on(runtime).load(before).compileInference();
             var second = Execution.on(runtime).load(after).compileInference()) {
            var values = List.of(HostValue.floats(Shape.of(1, 1), -2));
            assertArrayEquals(new float[]{.5f}, first.run(values).getFirst().toFloatArray());
            assertArrayEquals(new float[]{(float) Math.tanh(.5)}, second.run(values).getFirst().toFloatArray(), 1e-6f);
        }
    }

    @Test void authoredNormalizationAndDropoutOptionsKeepStateThroughSaveAndReopen() throws Exception {
        Path source = directory.resolve("normalize-dropout.synmodel"), revised = directory.resolve("edited-options.synmodel");
        var model = Model.builder().input(DataType.FLOAT32, 2, 2)
                .named("norm").batchNorm(-1, .25, 8)
                .named("drop").dropout(.125).build();
        var drop = model.source().orElseThrow().structure().children().getLast();
        var diagram = LayerDiagrams.of(drop);
        assertTrue(diagram.nodes().stream().anyMatch(node -> node.target() instanceof MermaidDiagram.Computation op
                && op.name().equals("next RNG")));
        var channels = Shape.of(2);
        var initial = model.initialState(Map.of(
                "norm/scale", HostValue.floats(channels, 2, -1).toByteArray(),
                "norm/bias", HostValue.floats(channels, .5f, -.5f).toByteArray(),
                "norm/runningMean", HostValue.floats(channels, 4, -2).toByteArray(),
                "norm/runningVariance", HostValue.floats(channels, 1, 10).toByteArray(),
                "drop/rng", HostValue.longs(Shape.of(2), 42, 37).toByteArray()));
        Artifacts.save(source, ModelPreparation.inference(model, initial));
        byte[] sourceBytes = Files.readAllBytes(source);
        var before = ModelRevision.open(Artifacts.load(source)).authoredSource().orElseThrow();

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            editAuthoredNumber(io, "norm", "epsilon", "Epsilon", "8.0", "15.0",
                    "0", "epsilon must be finite and positive");
            editAuthoredNumber(io, "norm", "momentum", "Momentum", "0.25", "0.5",
                    "1.25", "momentum must be finite and in [0, 1]");
            io.send("\t");
            editAuthoredNumber(io, "drop", "probability", "Probability", "0.125", "0.375",
                    "1", "probability must be finite and in [0.0, 1.0): 1.0");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + revised + "\r", "Selected N0");
            assertEquals(0, io.started.size(), "authoring must not start a Studio worker");
        }

        try (var io = new Session(CliOptions.parse("inspect", "--model", revised.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            int mark = io.output().length();
            io.send("\r", "Epsilon · 15.0");
            io.await("Momentum · 0.5", mark);
            io.send("\033", "MODEL BUILDER");
            io.send("\t\r", "Probability · 0.375");
        }

        assertArrayEquals(sourceBytes, Files.readAllBytes(source));
        var saved = Artifacts.load(revised);
        assertAuthoredIdentities(before, ModelRevision.open(saved).authoredSource().orElseThrow());
        assertSnapshotBytes(initial, saved.state());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void authoredAttentionShowsNamedInletsAndStillOpensItsEquationDiagram(boolean weights) throws Exception {
        var path = directory.resolve("attention.synmodel");
        var query = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 2));
        var memory = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3, 2));
        var model = Attention.cross("cross", query, memory, memory, Attention.Options.defaults(1, PrecisionPolicy.FLOAT32, 7)
                .mask(Attention.Mask.PADDING).returnWeights(weights));
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        try (var io = new Session(CliOptions.parse("inspect", "--model", path.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            int mark = io.output().length();
            io.send("\r", "queryValid");
            io.await("keyValid", mark);
            io.send("\033", "MODEL BUILDER");
            if (weights) io.send("\033[Z", "internal operations");
            io.send("\r", "output · float32[1,2,2]");
            if (weights) io.await("weights · float32[1,1,2,3]", mark);
            io.send("\033", "MODEL BUILDER");
            io.send("g", "MERMAID / Internal: CrossAttention / cross");
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void authoredLstmKeepsNamedStatesAndItsEquationDiagram(boolean bidirectional) throws Exception {
        var path = directory.resolve("recurrent.synmodel");
        var options = InitializationOptions.defaults(23);
        var policy = PrecisionPolicy.FLOAT32;
        var model = bidirectional
                ? Recurrent.bidirectionalLstm("stack", new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2, 1)), 1,
                        RecurrentInitialState.INPUT, SequenceLengths.SHARED_INPUT, policy, options)
                : Recurrent.lstmCell("stack", new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1)), 1, policy, options);
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        try (var io = new Session(CliOptions.parse("inspect", "--model", path.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\033[Z", "internal operations");
            int mark = io.output().length();
            io.send("\r", bidirectional ? "initialCellReverse · float32[2,1]" : "c · float32[2,1]");
            io.await(bidirectional ? "finalCellReverse" : "nextCell · float32[2,1]", mark);
            io.send("\033", "MODEL BUILDER");
            io.send("g", bidirectional ? "MERMAID / Internal: BidirectionalLSTM / stack" : "MERMAID / Internal: LSTM / stack");
        }
    }

    @Test void authoredDecoderExposesSeparateMemoryAndMaskPortsAndItsEquationDiagram() throws Exception {
        var path = directory.resolve("decoder.synmodel");
        var query = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 4));
        var memory = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3, 6));
        var model = TransformerDecoder.create("dec", query, memory, TransformerDecoder.Options.defaults(2, 8, PrecisionPolicy.FLOAT32, 7)
                .normalization(TransformerNormalization.RMS_NORM).paddingMask(true));
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        try (var io = new Session(CliOptions.parse("inspect", "--model", path.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            int mark = io.output().length();
            io.send("\r", "Edit input 1 shape · memory");
            io.await("output · float32[1,2,4]", mark);
            // The terminal can wrap each input's descriptor onto the next line.
            String ports = io.output().substring(mark);
            int memoryPort = ports.indexOf("Edit input 1 shape · memory ·");
            int queryMask = ports.indexOf("Edit input 2 shape · queryValid ·");
            int memoryMask = ports.indexOf("Edit input 3 shape · memoryValid ·");
            int output = ports.indexOf("output · float32[1,2,4]", memoryMask);
            assertTrue(memoryPort >= 0 && memoryPort < queryMask && queryMask < memoryMask && memoryMask < output);
            assertTrue(ports.substring(memoryPort, queryMask).contains("float32[1,3,6]"));
            assertTrue(ports.substring(queryMask, memoryMask).contains("bool[1,2]"));
            assertTrue(ports.substring(memoryMask, output).contains("bool[1,3]"));
            io.send("\033", "MODEL BUILDER");
            io.send("g", "MERMAID / Internal: TransformerDecoder / dec");
        }
    }

    @Test void authoredRotaryBaseEditsOnlyTheSelectedUseThroughSaveAndReopen() throws Exception {
        Path source = directory.resolve("rotary.synmodel"), revised = directory.resolve("edited-rotary.synmodel");
        var model = Model.builder().input(DataType.FLOAT32, 1, 2, 3, 4)
                .named("first").rotaryPositions(10_000)
                .named("second").rotaryPositions(8_000).build();
        Artifacts.save(source, ModelPreparation.inference(model, model.initialState()));
        var before = ModelRevision.open(Artifacts.load(source)).authoredSource().orElseThrow();

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Base · 10000.0");
            io.send("\033", "MODEL BUILDER");
            io.send("\t\r", "Base · 8000.0");
            io.send("/Base\r\r", "Edit second / base");
            io.send("\025oops\r", "second.base: Enter a number.");
            io.send("\025NaN\r", "second: rotary base must be positive and finite");
            io.send("\0256000.5\r", "Preflight passed");
            io.send("u", "Undo ·");
            io.send("\r", "Base · 8000.0");
            io.send("\033", "MODEL BUILDER");
            io.send("U", "Redo ·");
            io.send("\r", "Base · 6000.5");
            io.send("\033", "MODEL BUILDER");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + revised + "\r", "Selected N0");
        }

        try (var io = new Session(CliOptions.parse("inspect", "--model", revised.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Base · 10000.0");
            io.send("\033", "MODEL BUILDER");
            io.send("\t\r", "Base · 6000.5");
        }

        var saved = ModelRevision.open(Artifacts.load(revised));
        assertAuthoredIdentities(before, saved.authoredSource().orElseThrow());
        var uses = saved.definition().children();
        assertEquals(List.of("first", "second"), uses.stream().map(use -> use.layer().name()).toList());
        assertEquals(List.of("10000.0", "6000.5"), uses.stream().map(use -> use.attributes().get("base")).toList());
    }

    @Test void authoredLearnedPositionCapacityIsReadOnlyInsideScan() throws Exception {
        var path = directory.resolve("learned-scan.synmodel");
        var slice = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3, 4));
        var step = Model.builder().inputExact(slice).named("pos").learnedPositions(8).build();
        var model = ControlFlow.scan("sweep", step, 0, List.of(slice.withShape(Shape.of(2, 1, 3, 4))), 0, false);
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        try (var io = new Session(CliOptions.parse("inspect", "--model", path.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("g", "sweep/step/pos");
            int mark = io.output().length();
            io.send("\r", "Capacity  8");
            assertFalse(io.output().substring(mark).contains("Capacity · 8"));
        }
    }

    @Test void authoredLearnedPositionCapacityRejectsNonPositiveAndNonIntegralValues() throws Exception {
        Path source = directory.resolve("learned.synmodel"), revised = directory.resolve("edited-learned.synmodel");
        var model = Model.builder().input(DataType.FLOAT32, 1, 3, 4)
                .named("learned").learnedPositions(8).build();
        Artifacts.save(source, ModelPreparation.inference(model, model.initialState()));
        var before = ModelRevision.open(Artifacts.load(source)).definition().children().getFirst();

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Capacity · 8");
            io.send("/Capacity\r\r", "Edit learned / Capacity");
            io.send("\0259.5\r", "learned.maxLength: Enter a positive integer.");
            io.send("\0250\r", "learned: maxLength must be positive");
            io.send("\02512\r", "Preflight passed");
            io.send("u", "Undo ·");
            io.send("\r", "Capacity · 8");
            io.send("\033", "MODEL BUILDER");
            io.send("U", "Redo ·");
            io.send("\r", "Capacity · 12");
            io.send("\033", "MODEL BUILDER");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + revised + "\r", "Selected N0");
        }

        var saved = ModelRevision.open(Artifacts.load(revised)).definition().children().getFirst();
        assertEquals(before.useId(), saved.useId());
        assertEquals("12", saved.attributes().get("maxLength"));
    }

    private static void editAuthoredNumber(Session io, String use, String option, String label, String previous,
            String next, String invalid, String diagnostic) throws Exception {
        io.send("\r", label + " · " + previous);
        io.send("/" + label + "\r\r", "Edit " + use + " / " + option);
        io.send("\025oops\r", "IllegalArgumentException: " + use + "." + option + ": Enter a number.");
        io.send("\025" + invalid + "\r", "IllegalArgumentException: " + use + ": " + diagnostic);
        io.send("\025" + next + "\r", "Preflight passed");

        io.send("u", "Undo ·");
        io.send("\r", label + " · " + previous);
        io.send("\033", "MODEL BUILDER");
        io.send("U", "Redo ·");
        io.send("\r", label + " · " + next);
        io.send("\033", "MODEL BUILDER");
    }

    @Test void authoredPoolingStrideCanBeCorrectedUndoneRedoneAndReopened() throws Exception {
        Path source = directory.resolve("pooling.synmodel"), revised = directory.resolve("edited-pooling.synmodel");
        var model = Model.builder().input(DataType.FLOAT32, 1, 1, 7, 9)
                .named("window").maxPool2d(2, 3).build();
        Artifacts.save(source, ModelPreparation.inference(model, model.initialState()));
        var before = ModelRevision.open(Artifacts.load(source)).definition().children().getFirst();
        byte[] sourceBytes = Files.readAllBytes(source);

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Stride · 2, 3");
            io.send("/Stride\r\r", "Edit window / Stride (H, W)");
            io.send("\0253, 0\r", "Enter positive integer strides in H, W order.");
            io.send("\0253, 2\r", "Preflight passed");

            io.send("u", "Undo ·");
            io.send("\r", "Stride · 2, 3");
            io.send("/Stride\r\r", "Edit window / Stride (H, W)");
            io.send("\r", "MODEL BUILDER");
            io.send("U", "Redo ·");
            io.send("\r", "Stride · 3, 2");
            io.send("\033", "MODEL BUILDER");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + revised + "\r", "Selected N0");
            assertEquals(0, io.started.size(), "authoring must not start a Studio worker");
        }

        try (var io = new Session(CliOptions.parse("inspect", "--model", revised.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Stride · 3, 2");
        }
        assertArrayEquals(sourceBytes, Files.readAllBytes(source));
        var saved = ModelRevision.open(Artifacts.load(revised)).definition().children().getFirst();
        assertEquals(before.useId(), saved.useId());
        assertEquals(Shape.of(1, 1, 2, 4), saved.layer().outputs().getFirst().shape());
    }

    private static Stream<Arguments> convolutionStrides() {
        return Stream.of(
                Arguments.of("Conv1d", Model.builder().input(DataType.FLOAT32, 1, 2, 9)
                                .named("filter").conv1d(2, 3, new Conv1dAttrs(2, 0, 1, 2), true).build(),
                        true, "W", "2", "3", Shape.of(1, 2, 3)),
                Arguments.of("Conv2d", Model.builder().input(DataType.FLOAT32, 1, 4, 9, 10)
                                .named("filter").conv2d(4, 2, 3, new Conv2dAttrs(2, 1, 0, 0, 1, 1, 2), false).build(),
                        false, "H, W", "2, 1", "3, 2", Shape.of(1, 4, 3, 4)),
                Arguments.of("Conv3d", Model.builder().input(DataType.FLOAT32, 1, 2, 7, 9, 11)
                                .named("filter").conv3d(2, 2, 3, 4).build(),
                        true, "D, H, W", "1, 1, 1", "2, 3, 4", Shape.of(1, 2, 3, 3, 2)),
                Arguments.of("ConvTranspose", Model.builder().input(DataType.FLOAT32, 1, 2, 3, 4, 3, 2)
                                .named("filter").convTranspose(2, new TransposedConvolution(List.of(
                                        new TransposedConvolution.Axis(2, 1, 1, 0, 1, -1, 2),
                                        new TransposedConvolution.Axis(1, 2, 0, 1, 0, -1, 3),
                                        new TransposedConvolution.Axis(1, 1, 0, 0, 0, -1, 2),
                                        new TransposedConvolution.Axis(1, 1, 0, 0, 0, -1, 2)),
                                        PoolPadding.EXPLICIT, 2, true)).build(),
                        true, "axis 0, axis 1, axis 2, axis 3", "2, 1, 1, 1", "3, 2, 4, 5", Shape.of(1, 2, 8, 10, 10, 7)));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("convolutionStrides")
    void authoredConvolutionStridePreservesNativeStateThroughSaveAndReopen(String kind, Model model, boolean bias,
            String axes, String previousStride, String nextStride, Shape outputShape) throws Exception {
        Path source = directory.resolve("convolution.synmodel"), revised = directory.resolve("edited-convolution.synmodel");
        var values = model.schema().entries().stream().collect(Collectors.toMap(entry -> entry.name(),
                entry -> authoredValues(entry.descriptor().shape()).toByteArray()));
        var initial = model.initialState(values);
        Artifacts.save(source, ModelPreparation.inference(model, initial));
        byte[] sourceBytes = Files.readAllBytes(source);
        var before = ModelRevision.open(Artifacts.load(source)).authoredSource().orElseThrow();
        String prompt = "Edit filter / Stride (" + axes + ")";

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Stride · " + previousStride);
            io.send("/Stride\r\r", prompt);
            if (kind.equals("ConvTranspose"))
                io.send("\0251, 2, 4, 5\r", "Invalid transposed convolution axis geometry");
            else
                io.send("\0250\r", "Enter positive integer strides in " + axes + " order.");
            io.send("\025" + nextStride + "\r", "Preflight passed");

            io.send("u", "Undo ·");
            io.send("\r", "Stride · " + previousStride);
            io.send("\033", "MODEL BUILDER");
            io.send("U", "Redo ·");
            io.send("\r", "Stride · " + nextStride);
            io.send("\033", "MODEL BUILDER");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + revised + "\r", "Selected N0");
            assertEquals(0, io.started.size(), "authoring must not start a Studio worker");
        }

        try (var io = new Session(CliOptions.parse("inspect", "--model", revised.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Stride · " + nextStride);
        }

        assertArrayEquals(sourceBytes, Files.readAllBytes(source));
        assertEquals(24, ByteBuffer.wrap(Files.readAllBytes(revised)).getInt(8));
        var saved = Artifacts.load(revised);
        var after = ModelRevision.open(saved).authoredSource().orElseThrow();
        assertAuthoredIdentities(before, after);
        var use = after.structure().children().getFirst();
        assertEquals(kind, use.layer().kind());
        var weight = new ModelStructure.StateUse("weight", "filter/weight");
        assertEquals(bias ? List.of(weight, new ModelStructure.StateUse("bias", "filter/bias")) : List.of(weight), use.stateUses());
        assertEquals(outputShape, use.layer().outputs().getFirst().shape());
        var inference = saved.program().inference().graph();
        assertEquals(outputShape, inference.graph().value(inference.forwardOutputs().getFirst()).descriptor().shape());
        assertSnapshotBytes(initial, saved.state());
    }

    @Test void authoredTrainingPairOpensForEditingAndOnlyTheCheckpointOffersResume() throws Exception {
        Path checkpointPath = directory.resolve("checkpoint.synmodel"), modelPath = directory.resolve("model.synmodel");
        var boundary = saveAuthoredRun(checkpointPath, modelPath);
        var checkpoint = ArtifactInspection.open(checkpointPath).document();
        var model = ArtifactInspection.open(modelPath).document();
        var nativeSource = boundary.model().program().source().orElseThrow();
        for (var document : List.of(checkpoint, model)) {
            var openedSource = assertAuthoredGraph(document.model(), "encoder", 1, Shape.of(2, 3, 64), Shape.of(2, 3, 10));
            assertEquals(nativeSource, openedSource);
            assertAuthoredIdentities(nativeSource, openedSource);
            assertSnapshotBytes(boundary.model().state(), document.model().state());
        }
        assertNull(model.run());
        assertEquals(boundary.progress(), checkpoint.run().progress());
        assertEquals(1, checkpoint.run().progress().completedBatches());
        assertEquals(2, checkpoint.run().progress().completedExamples());
        assertEquals(boundary.metrics(), checkpoint.run().metrics());
        assertEquals(1, checkpoint.run().metrics().training().observedBatches());

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var data = BatchFiles.open(directory.resolve("authored-training.synbatches"));
             var resumed = TrainingRunner.resume(Execution.on(runtime), RunFiles.load(checkpointPath), data, null)) {
            assertEquals(boundary.source(), data.snapshot());
            assertEquals(-1L, HostValue.longs(Shape.of(3), 2, 4, 2).data().mismatch(data.peek().inputs().get(1).data()));
        }

        for (var path : List.of(modelPath, checkpointPath)) {
            try (var io = new Session(null)) {
                io.await("EXPERIMENT / Overview", 0);
                io.send("\033OS/Open model file\r\r", "OPEN MODEL FILE /");
                io.send("\033[H\033[B\r", "Directory or exact file path");
                io.send("\025" + path + "\r", "Selected N0");
                if (path.equals(checkpointPath)) {
                    io.send("\033OS/Resume from training snapshot\r\r", "Continue from training snapshot");
                    io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
                } else {
                    io.send("\033OS/Resume from training snapshot\r", "No matching entries.");
                    io.send("\033", "Selected N0");
                    io.send("\033OS/Edit model\r\r", "Preflight passed");
                }
                io.send("\r", "Rename use…");
                assertTrue(io.started.isEmpty());
            }
        }
    }

    @Test void authoredRenameCanBeUndoneAndReappliedWithoutChangingTheSavedRun() throws Exception {
        Path source = directory.resolve("trained.synmodel"), revised = directory.resolve("renamed.synmodel");
        var checkpoint = saveAuthoredRun(source);
        byte[] sourceBytes = Files.readAllBytes(source);

        try (var io = new Session(CliOptions.parse("inspect", "--run", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Rename use…");
            io.send("/Rename use\r\r", "Rename encoder");
            io.send("\025backbone\r", "Preflight passed");
            io.send("u", "Undo ·");
            io.send("\r", "Edit encoder");
            io.send("\033", "MODEL BUILDER");
            io.send("U", "Redo ·");
            io.send("\r", "Edit backbone");
            io.send("\033", "MODEL BUILDER");
            io.send("u", "Undo ·");
            io.send("\r", "Edit encoder");
            io.send("/Rename use\r\r", "Rename encoder");
            io.send("\025backbone\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + revised + "\r", "Selected N0");
            assertEquals(0, io.started.size(), "authoring must not start a Studio worker");
        }

        assertArrayEquals(sourceBytes, Files.readAllBytes(source));
        var original = ArtifactInspection.open(source).document();
        var renamed = ArtifactInspection.open(revised).document();
        var before = assertAuthoredGraph(original.model(), "encoder", 1, Shape.of(2, 3, 64), Shape.of(2, 3, 10));
        var after = assertAuthoredGraph(renamed.model(), "backbone", 1, Shape.of(2, 3, 64), Shape.of(2, 3, 10));
        assertAuthoredIdentities(before, after);
        assertEquals(before.computation(), after.computation());
        assertEquals(List.of(new ModelStructure.StateUse("weight", "encoder/weight"),
                new ModelStructure.StateUse("bias", "encoder/bias")), after.structure().children().getFirst().stateUses());
        assertSnapshotBytes(checkpoint.model().state(), renamed.model().state());

        var expectedProgram = checkpoint.model().program();
        var actualProgram = renamed.model().program();
        assertEquals(expectedProgram.inference(), actualProgram.inference());
        assertEquals(expectedProgram.training().orElseThrow(), actualProgram.training().orElseThrow());
        assertEquals(expectedProgram.evaluation().orElseThrow(), actualProgram.evaluation().orElseThrow());
        assertEquals(expectedProgram.phaseOrigins().orElseThrow(), actualProgram.phaseOrigins().orElseThrow());
        assertEquals(original.model().runSection().orElseThrow(), renamed.model().runSection().orElseThrow());
        assertEquals(checkpoint.source(), original.run().source());
        assertEquals(checkpoint.source(), renamed.run().source());
        assertEquals(checkpoint.progress(), renamed.run().progress());
        assertEquals(checkpoint.options(), renamed.run().options());
        assertEquals(checkpoint.metrics(), renamed.run().metrics());
    }

    @Test void authoredDiagramEditKeepsTheSelectedUseWhenLabelsCoincide() throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .input("ids", new TensorDescriptor(DataType.INT64, Shape.of(2)))
                .named("match").gather("ids", 0).named("second").gather("ids", 1).build();
        var original = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var second = original.definition().children().getLast().useId().orElseThrow();
        Path source = directory.resolve("duplicates.synmodel"), edited = directory.resolve("second-axis.synmodel");
        Artifacts.save(source, original.withUseName(second, "match").build(true).artifact());

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("j", "Diagram nodes");
            io.send("/N2:\r\r", "Selected N2");
            io.send("e", "Preflight passed");
            io.send("\r", "axis · 1");
            io.send("/axis\r\r", "Edit match / axis");
            io.send("\025-2\r", "Preflight passed");
            io.send("W", "Save new version as .synmodel");
            io.send("\025" + edited + "\r", "Selected N0");
        }

        var uses = ModelRevision.open(Artifacts.load(edited)).definition().children();
        assertEquals(List.of("match", "match"), uses.stream().map(use -> use.layer().name()).toList());
        assertEquals("0", uses.getFirst().attributes().get("axis"));
        assertEquals(second, uses.getLast().useId().orElseThrow());
        assertEquals("-2", uses.getLast().attributes().get("axis"));
    }

    @Test void authoredUndoRestoresTheObjectiveAndNewTrainingClearsRedo() throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).named("head").linear(2).build();
        Path source = directory.resolve("initial-head.synmodel"), saved = directory.resolve("new-adamw.synmodel");
        Artifacts.save(source, ModelPreparation.inference(model, model.initialState()));

        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("t", "Use this NN definition for new training");
            io.send(DOWN + "\r", "Choose a loss for the new training program");
            io.send("\r", "Initialize a new optimizer");
            io.send("/SGD\r\r", "Learning rate");
            io.send("\r", "New SGD program ready");
            io.send("\r", "Rename use…");
            io.send("/Rename use\r\r", "Rename head");
            io.send("\025classifier\r", "Fresh training program ready");

            io.send("t", "EDIT TRAINING PROGRAM");
            io.send("/Optimizer\r\r", "Initialize a new optimizer");
            io.send("/AdamW\r\r", "EDIT TRAINING PROGRAM");
            io.send("\r", "New AdamW program ready");
            io.send("u", "Undo ·");
            io.send("t", "Optimizer · SGD");
            io.send("/Optimizer\r\r", "Initialize a new optimizer");
            io.send("/AdamW\r\r", "EDIT TRAINING PROGRAM");
            io.send("\r", "New AdamW program ready");
            io.send("Ut", "Optimizer · AdamW");
            io.send("\033", "New AdamW program ready");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + saved + "\r", "Selected N0");
        }

        var reopened = Artifacts.load(saved);
        assertInstanceOf(AdamW.class, reopened.program().training().orElseThrow().optimizer());
        assertEquals("head", ModelRevision.open(reopened).definition().children().getFirst().layer().name());
    }

    @Test void savingAnEditWithoutTheRunReplacesTheResumePlan() throws Exception {
        var path = directory.resolve("trained.synmodel");
        saveAuthoredRun(path);
        try (var io = new Session(CliOptions.parse("inspect", "--run", path.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit model\r\r", "w Save changes");
            io.send("\t\t\r", "axis · 1");
            io.send("/axis\r\r", "Edit selected / axis");
            io.send("\0250\r", "Preflight passed");
            io.send("w", "The edited model needs a training program");
            io.send("/Save for inference\r\r", "Selected N0");
            assertTrue(Artifacts.load(path).runSection().isEmpty());
            int mark = io.output().length();
            io.send("\033OS/Go to Training plan\r\r", "TRAINING /");
            var screen = io.output().substring(mark);
            assertFalse(screen.contains("Continue from training snapshot"));
            assertFalse(screen.contains("Review & resume"));
        }
    }

    @Test void projectingOverTheActiveRunUpdatesTheInspectorAndItsVersion() throws Exception {
        var path = directory.resolve("trained.synmodel");
        saveAuthoredRun(path);
        try (var io = new Session(CliOptions.parse("inspect", "--run", path.toString()))) {
            io.await("Selected N0", 0);
            for (int save = 0; save < 2; save++) {
                int mark = io.output().length();
                io.send("\033OS/Save or export active file\r\r", "SAVE / choose file type");
                if (save == 1) assertFalse(io.output().substring(mark).contains("Model with saved run"));
                io.send("/Model file (\r\r", "Export model file");
                io.send("\025" + path + "\r", "Replace existing file");
                io.send(DOWN + "\r", "Saved model file");
                assertTrue(Artifacts.load(path).runSection().isEmpty());
            }
        }
    }

    @Test void renamingCopiesOfAMonitoredModelKeepsTheOriginalReceipt() throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).named("head").linear(1).build();
        var target = model.outputDescriptor();
        var prepared = ModelPreparation.training(model, model.initialState(),
                new ModelPreparation.Objective(0, target, (x, y) -> x.sub(y).abs().mean(), Map.of()),
                Optional.of(new ModelPreparation.Evaluation(0, target, Map.of(
                        "loss", (x, y) -> MetricValue.mean(x.sub(y).abs())))),
                new Sgd(.05), false, Optional.empty());
        var batches = directory.resolve("batches.synbatches");
        BatchFiles.save(batches, List.of(new TrainingBatch(List.of(
                HostValue.floats(Shape.of(1, 2), 1, 2), HostValue.floats(target.shape(), 4)), 1)));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var link : List.of(false, true)) {
                var best = directory.resolve("best-" + link + ".synmodel");
                var path = directory.resolve("copy-" + link + ".synmodel");
                var options = RunOptions.epochs(1).monitor(ValidationMonitor.minimize("loss").saveBest(best));
                try (var train = BatchFiles.open(batches); var valid = BatchFiles.open(batches);
                     var runner = TrainingRunner.create(Execution.on(runtime), prepared, train, valid, options)) {
                    RunFiles.save(best, runner.checkpoint());
                }
                var token = Artifacts.versionToken(best);
                if (link) Files.createLink(path, best);
                else Files.copy(best, path);
                var document = ArtifactInspection.open(path).document();
                var revision = ModelRevision.open(document.model());
                var renamed = revision.withUseName(revision.definition().children().getFirst().useId().orElseThrow(),
                        "projection").build(true).artifact();
                EditableModelFile.verify(path, document, revision).save(renamed);
                var reopened = RunFiles.load(path);
                assertEquals(token, reopened.publication().bestDestinationVersion().orElseThrow());
                try (var train = BatchFiles.open(batches); var valid = BatchFiles.open(batches);
                     var runner = TrainingRunner.resume(Execution.on(runtime), reopened, train, valid)) {
                    runner.run();
                    assertEquals(1, runner.checkpoint().progress().completedBatches());
                }
            }
        }
    }

    @Test void savingOverThePreviewModelRetainsItsTrainingData() throws Exception {
        var path = directory.resolve("model.synmodel");
        Artifacts.save(path, ExperimentFixture.model());
        var data = ExperimentFixture.batches(directory.resolve("selected-data.synbatches"), 2);
        try (var io = new Session(CliOptions.parse("preview", "--model", path.toString(), "--data", data.toString()))) {
            io.await("DATA / Shared", 0);
            io.send("\033OS/Save or export active file\r\r", "SAVE / choose file type");
            io.send("/Model file (\r\r", "Export model file");
            io.send("\025" + path + "\r", "Replace existing file");
            io.send(DOWN + "\r", "DATA / Shared");
            io.send("\033OR", "DATA PREVIEW / selected-data.synbatches");
        }
    }

    @Test void inPlaceRenameKeepsTheRunAndReplacingTheHeadRetiresIt() throws Exception {
        var path = directory.resolve("trained.synmodel");
        var checkpoint = saveAuthoredRun(path);
        try (var io = new Session(CliOptions.parse("inspect", "--run", path.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Start new run from these weights\r\r", "New training plan");
            io.send("\033OS/Edit model\r\r", "w Save changes");
            io.send("\r", "Rename use…");
            io.send("/Rename use\r\r", "Rename encoder");
            io.send("\025backbone\r", "Preflight passed");
            io.send("w", "Selected N0");
            io.send("\033OS/Go to Training plan\r\r", "New training plan");
        }
        var reopened = ArtifactInspection.open(path).document();
        assertEquals(checkpoint.progress(), reopened.run().progress());
        assertEquals(checkpoint.source(), reopened.run().source());
        assertSnapshotBytes(checkpoint.model().state(), reopened.model().state());
        var revision = ModelRevision.open(reopened.model());
        assertEquals("backbone", revision.definition().children().getFirst().layer().name());
        var head = revision.definition().children().getLast().useId().orElseThrow();
        var replacement = revision.withLinearHead(head, 3, 67).build(true).artifact();
        var saved = EditableModelFile.verify(path, reopened, revision).save(replacement);
        assertNull(saved.document().run());
        var result = Artifacts.load(path);
        assertTrue(result.runSection().isEmpty());
        assertEquals(Shape.of(2, 3, 3), result.program().source().orElseThrow().structure().layer().outputs().getFirst().shape());
        for (String name : List.of("encoder/weight", "encoder/bias"))
            assertEquals(-1L, checkpoint.model().state().data(name).mismatch(result.state().data(name)));
    }

    @Test void authoredRenameSavedFromAFreshTrainingPlanKeepsItsModelPath() throws Exception {
        Path source = directory.resolve("existing-run.synmodel"), saved = directory.resolve("fresh-plan-model.synmodel");
        var checkpoint = saveAuthoredRun(source);

        try (var io = new Session(CliOptions.parse("inspect", "--run", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Start new run from these weights\r\r", "New training plan");
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Rename use…");
            io.send("/Rename use\r\r", "Rename encoder");
            io.send("\025backbone\r", "Preflight passed");
            int planning = io.output().length();
            io.send("\033OS/Go to Training plan\r\r", "Save model & review training...");
            io.await("Saved model weights · optimizer and training counters start fresh", planning);
            io.send("\r\r", "Save new version as .synmodel");
            io.send("\025" + saved + "\r", "DATA / Shared");
            io.await("Choose batch file", 0);
            assertTrue(io.started.isEmpty());
        }

        var reopened = ArtifactInspection.open(saved).document();
        assertEquals(checkpoint.source(), reopened.run().source());
        assertEquals("backbone", ModelRevision.open(reopened.model()).definition().children().getFirst().layer().name());
    }

    @Test void authoredOutlineDoesNotInventDependenciesOrOpenTheWrongUse() throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 2, 8, 128)
                .input("ids", new TensorDescriptor(DataType.INT64, Shape.of(3)))
                .named("encoder").linear(64).named("detachedGelu").gelu()
                .named("selected").gather("ids", 1).named("window").maxPool1d(1).build();
        var source = model.source().orElseThrow();
        var root = source.structure();
        var children = new java.util.ArrayList<>(root.children());
        var window = children.getLast();
        // Recreate the historical unanchored window declaration without changing the saved computation.
        children.set(children.size() - 1, new ModelStructure(window.layer(), List.of(), window.attributes()));
        var historicalRoot = new ModelStructure(root.layer(), children, root.attributes(), root.useId(), root.stateUses(), root.anchor());
        var state = model.initialState();
        var historical = Model.fromSource(new Model.Source(source.computation(), historicalRoot, source.precision(),
                source.inputs(), source.outputNames(), source.modeInputIndex(), source.stateSlots()), state);
        var original = ModelRevision.open(ModelPreparation.inference(historical, state));
        var uses = original.definition().children();
        var bypassed = original.withOperand(uses.get(2).useId().orElseThrow(), 0, uses.getFirst().anchor().orElseThrow());
        var path = directory.resolve("bypassed-gelu.synmodel");
        Artifacts.save(path, bypassed.build(true).artifact());

        try (var io = new Session(CliOptions.parse("inspect", "--model", path.toString()))) {
            io.await("Authored use order, not computation edges.", 0);
            assertFalse(io.output().contains("primary value"));
            io.send("w", "state links on");
            io.send("j", "Diagram nodes");
            io.send("/State: encoder/weight\r", "State: encoder/weight");
            io.send("\033", "Selected N0");
            io.send("j", "Diagram nodes");
            io.send("/window\r\r", "Selected N4");
            io.send("e", "This declaration has no editable authored identity: window");
            assertFalse(io.output().contains("MODEL BUILDER"));
        }
    }

    @ParameterizedTest
    @EnumSource(SequenceLengths.class)
    void reopenedAuthoredLstmShowsLogicalInputsAndCanSelectTheNamedFinalHidden(SequenceLengths lengths) throws Exception {
        var options = new RecurrentOptions(5, RecurrentDirection.FORWARD, RecurrentInitialState.INPUT, lengths);
        var model = Model.builder().input(DataType.FLOAT32, 3, 2, 4)
                .named("memory").lstm(options).finalHidden().named("head").linear(3).build();
        var path = directory.resolve("recurrent.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        boolean shared = lengths == SequenceLengths.SHARED_INPUT;
        String secondRole = shared ? "lengths" : "initialHidden";
        String secondType = shared ? "int64[2]" : "float32[2,5]";

        try (var io = new Session(CliOptions.parse("inspect", "--model", path.toString()))) {
            io.await("Authored use order, not computation edges.", 0);
            io.send("j", "Diagram nodes");
            io.send("/memory :\r\r", "Selected N1");
            int detailsStart = io.output().length();
            io.send("\r", secondType);
            io.await(secondRole, detailsStart);
            io.send("\033", "Selected N1");
            io.send("g", "MERMAID / NN: memory");
            io.send("g", "Internal: LSTM / memory");
            io.send("q", "MERMAID / NN: memory");
            io.send("j", "Diagram nodes");
            io.send("/memory/finalHidden\r\r", "Selected N1");
            io.send("\r", "float32[2,5]");
            io.send("q", "MERMAID / NN: memory");
            int editorStart = io.output().length();
            io.send("qe", "Preflight passed");
            io.await(secondRole + " · " + secondType, editorStart);
            io.send("g", " /  memory");
            int scopeStart = io.output().length();
            io.send("\033[Z", "Open logical cell equations");
            io.await("sequence · float32[3,2,5]", scopeStart);
            io.send("g", "Internal: LSTM / memory");
            io.send("q", "Open logical cell equations");
            io.send("\t", "memory/finalHidden / RecurrentOutput");
        }

        var document = ArtifactInspection.open(path).document();
        var root = StudioArtifact.hierarchy(document.model()).orElseThrow();
        var layer = root.children().getFirst();
        var details = ModelDetails.block(layer, List.of()).lines();
        int inputs = details.indexOf("Inputs (" + (shared ? 4 : 3) + ")");
        assertTrue(inputs >= 0);
        assertEquals(secondRole + ": " + secondType, details.get(inputs + 2));
    }

    @Test void authoredInputMismatchCanPreviewDataButCannotEditTheSavedSignature() throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).linear(2).build();
        var target = model.outputDescriptor();
        var objective = new ModelPreparation.Objective(0, target,
                (value, expected) -> value.meanSquaredError(expected, LossReduction.MEAN), Map.of());
        Path artifact = directory.resolve("authored-training.synmodel"), batches = directory.resolve("bad-input.synbatches");
        Artifacts.save(artifact, ModelPreparation.training(model, model.initialState(), objective, Optional.empty(),
                new Sgd(.05), false, Optional.empty()));
        BatchFiles.save(batches, List.of(new TrainingBatch(List.of(HostValue.doubles(Shape.of(1, 2), 0, 0),
                HostValue.floats(Shape.of(1, 2), 1, 1)), 1)));

        try (var io = new Session(CliOptions.parse("preview", "--model", artifact.toString(), "--data", batches.toString()))) {
            io.await("DATA / Shared", 0);
            io.send("\033OS/Go to Training plan\r\r", "New training plan");
            int checked = io.output().length();
            io.send("\033[15~", "Preview training data");
            assertFalse(io.output().substring(checked).contains("Open model input"));
            io.send("\r", "DATA PREVIEW / bad-input.synbatches");
            assertTrue(io.started.isEmpty());
        }
    }

    private static Model authoredModel() {
        return Model.builder().input(DataType.FLOAT32, 2, 8, 128)
                .input("ids", new TensorDescriptor(DataType.INT64, Shape.of(3))).seed(42)
                .named("encoder").linear(64).named("activation").gelu()
                .named("selected").gather("ids", 1).named("head").linear(10).build();
    }

    private static HostValue authoredValues(Shape shape) {
        var values = new float[Math.toIntExact(shape.elementCount())];
        for (int i = 0; i < values.length; i++) values[i] = ((i % 19) - 8) / 19f;
        return HostValue.floats(shape, values);
    }

    private RunCheckpoint saveAuthoredRun(Path source) throws Exception {
        return saveAuthoredRun(source, null);
    }

    private RunCheckpoint saveAuthoredRun(Path source, Path modelOnly) throws Exception {
        var model = authoredModel();
        var target = model.outputDescriptor();
        var optimizer = new Sgd(.05, .5, 0);
        var objective = new ModelPreparation.Objective(0, target,
                (value, expected) -> value.meanSquaredError(expected, LossReduction.MEAN), Map.of("mse",
                (value, expected) -> MetricValue.mean(value.meanSquaredError(expected, LossReduction.NONE))));
        var evaluation = new ModelPreparation.Evaluation(0, target, Map.of("mse",
                (value, expected) -> MetricValue.mean(value.meanSquaredError(expected, LossReduction.NONE))));
        var initial = ModelPreparation.training(model, model.initialState(), objective, Optional.of(evaluation),
                optimizer, false, Optional.empty());
        var targets = new float[Math.toIntExact(target.shape().elementCount())];
        Arrays.fill(targets, .75f);
        var batch = new TrainingBatch(List.of(authoredValues(Shape.of(2, 8, 128)),
                HostValue.longs(Shape.of(3), 0, 1, 0), HostValue.floats(target.shape(), targets)), 2);
        Path batches = directory.resolve("authored-training.synbatches");
        BatchFiles.save(batches, List.of(batch, new TrainingBatch(List.of(batch.inputs().getFirst(),
                HostValue.longs(Shape.of(3), 2, 4, 2), batch.inputs().getLast()), batch.examples())));

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla")); var data = BatchFiles.open(batches)) {
            class StopAfterFirstBatch implements BatchSource {
                TrainingRunner runner;
                @Override public List<List<TensorDescriptor>> inputSignatures() { return data.inputSignatures(); }
                @Override public long batchesPerEpoch() { return data.batchesPerEpoch(); }
                @Override public long examplesPerEpoch() { return data.examplesPerEpoch(); }
                @Override public TrainingBatch peek() throws IOException { return data.peek(); }
                @Override public void advance() {
                    data.advance();
                    runner.requestStop();
                }
                @Override public void nextEpoch() { data.nextEpoch(); }
                @Override public BatchSourceState snapshot() { return data.snapshot(); }
                @Override public void close() {}
            }
            var stop = new StopAfterFirstBatch();
            try (var runner = TrainingRunner.create(Execution.on(runtime), initial, stop, null, RunOptions.epochs(2))) {
                stop.runner = runner;
                runner.run();
                assertEquals(RunPhase.STOPPED, runner.snapshot().phase());
                var checkpoint = runner.checkpoint();
                var trained = checkpoint.model();
                for (var entry : model.schema().entries()) {
                    String name = entry.name();
                    String momentum = "optimizer/sgd/momentum/" + name;
                    assertNotEquals(-1L, initial.state().data(name).mismatch(trained.state().data(name)), name);
                    assertNotEquals(-1L, initial.state().data(momentum).mismatch(trained.state().data(momentum)), momentum);
                }
                assertEquals(1L, trained.state().data(LearningRateState.stepState(optimizer))
                        .get(ValueLayout.JAVA_LONG_UNALIGNED, 0));
                RunFiles.save(source, checkpoint);
                if (modelOnly != null) Artifacts.save(modelOnly, runner.modelArtifact());
                return checkpoint;
            }
        }
    }

    private static Model.Source assertAuthoredGraph(ModelArtifact artifact, String encoder, int axis,
                                                    Shape gatherShape, Shape outputShape) {
        var revision = ModelRevision.open(artifact);
        var source = revision.authoredSource().orElseThrow();
        var uses = source.structure().children();
        assertEquals(List.of(encoder, "activation", "selected", "head"), uses.stream().map(use -> use.layer().name()).toList());
        assertEquals(Integer.toString(axis), revision.definition().children().get(2).attributes().get("axis"));
        var graph = source.graph();
        var ports = new AuthoredPorts(graph);
        assertEquals(2, source.inputs().size());
        var ids = source.inputs().get(1);
        assertEquals("ids", ids.name());
        assertEquals(Model.InputPolicy.EXACT, ids.policy());
        var input = graph.inputs().get(source.inputs().getFirst().graphInputIndex());
        var indices = graph.inputs().get(ids.graphInputIndex());
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(3)), graph.value(indices).descriptor());

        var encoded = uses.getFirst().anchor().orElseThrow().result();
        var activated = uses.get(1).anchor().orElseThrow().result();
        var gathered = uses.get(2).anchor().orElseThrow().result();
        var output = uses.getLast().anchor().orElseThrow().result();
        assertEquals(List.of(input), ports.inputs(uses.getFirst()));
        assertEquals(List.of(encoded), ports.inputs(uses.get(1)));
        assertEquals(List.of(activated, indices), ports.inputs(uses.get(2)));
        assertEquals(List.of(gathered), ports.inputs(uses.getLast()));
        var gather = assertInstanceOf(GraphOperation.Primitive.class, ports.producer(gathered).operation());
        assertEquals(axis, assertInstanceOf(IndexOperation.Gather.class, gather.operation()).axis());
        assertEquals(new TensorDescriptor(DataType.FLOAT32, gatherShape), graph.value(gathered).descriptor());
        var expectedOutput = new TensorDescriptor(DataType.FLOAT32, outputShape);
        assertEquals(List.of(output), source.computation().graph().forwardOutputs());
        assertEquals(expectedOutput, graph.value(output).descriptor());
        var inference = artifact.program().inference().graph();
        assertEquals(expectedOutput, inference.graph().value(inference.forwardOutputs().getFirst()).descriptor());
        return source;
    }

    private static void assertAuthoredIdentities(Model.Source before, Model.Source after) {
        assertEquals(before.inputs(), after.inputs());
        assertEquals(before.stateSlots(), after.stateSlots());
        var previous = before.structure().children();
        var saved = after.structure().children();
        for (int i = 0; i < previous.size(); i++) {
            assertEquals(previous.get(i).useId().orElseThrow(), saved.get(i).useId().orElseThrow());
            assertEquals(previous.get(i).anchor().orElseThrow(), saved.get(i).anchor().orElseThrow());
            assertEquals(previous.get(i).stateUses(), saved.get(i).stateUses());
        }
    }

    private static void assertSnapshotBytes(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries())
            assertEquals(-1L, expected.data(entry.name()).mismatch(actual.data(entry.name())), entry.name());
    }

    @Test void editingAnAuthoredTrainingSnapshotRetainsLearnedWeightsWithoutReusingItsContinuation() throws Exception {
        Path source = directory.resolve("trained.synmodel");
        Path revised = directory.resolve("edited.synmodel");
        Path batches = directory.resolve("training.synbatches");
        var port = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1));
        var head = Model.builder().inputExact(port).named("head").weights((in, out) -> Initializers.constant(-2)).linear(1).build();
        var initial = ModelRevision.createNative(List.of(port), PrecisionPolicy.FLOAT32)
                .withBlockAtPublication(0, "head", head, 0, List.of()).build(true);
        var trainable = initial.prepareTraining(0, port, (value, target) -> value.meanSquaredError(target, LossReduction.NONE),
                new Sgd(.01, .8, 0));
        var input = HostValue.floats(port.shape(), 1);
        BatchFiles.save(batches, List.of(
                new TrainingBatch(List.of(input, HostValue.floats(port.shape(), -1)), 1),
                new TrainingBatch(List.of(HostValue.floats(port.shape(), 2), HostValue.floats(port.shape(), -3)), 1)));
        RunCheckpoint boundary;
        StateSnapshot uninterrupted;
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(trainable).compileTraining();
             var data = BatchFiles.open(batches)) {
            double loss = session.run(data.peek().inputs()).toFloatArray()[0];
            data.advance();
            var trained = session.artifact();
            assertNotEquals(-1L, initial.artifact().state().data("head/weight").mismatch(trained.state().data("head/weight")));
            boundary = new RunCheckpoint(trained, RunOptions.epochs(1), data.snapshot(),
                    new RunProgress(1, 1, 0, OptionalDouble.of(loss), loss, 1));
            RunFiles.save(source, boundary);
            session.run(data.peek().inputs());
            uninterrupted = session.artifact().state();
        }
        byte[] original = Files.readAllBytes(source);

        try (var io = new Session(CliOptions.parse("inspect", "--run", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("/ReLU\r\r", "Preflight passed");
            io.send("w", "The edited model needs a training program");
            io.send("/Save for inference\r\r", "Save new version as .synmodel");
            io.send("\025" + revised + "\r", "Selected N0");
            assertTrue(io.started.isEmpty());
        }

        assertArrayEquals(original, Files.readAllBytes(source));
        var saved = Artifacts.load(revised);
        assertTrue(saved.program().training().isEmpty());
        assertTrue(RunFiles.decode(saved).isEmpty());
        assertSnapshotBytes(boundary.model().state().project(initial.artifact().state().schema()), saved.state());
        var authored = saved.program().source().orElseThrow();
        assertTrue(authored.structure().children().stream().anyMatch(layer -> layer.layer().kind().equals("ReLU")));

        var reopened = RunFiles.load(source);
        assertEquals(boundary.source(), reopened.source());
        assertEquals(boundary.progress(), reopened.progress());
        assertSnapshotBytes(boundary.model().state(), reopened.model().state());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var before = Execution.on(runtime).load(reopened.model()).compileInference();
             var after = Execution.on(runtime).load(saved).compileInference();
             var data = BatchFiles.open(batches);
             var resumed = TrainingRunner.resume(Execution.on(runtime), reopened, data, null)) {
            assertTrue(before.run(List.of(input)).getFirst().toFloatArray()[0] < 0);
            assertArrayEquals(new float[]{0}, after.run(List.of(input)).getFirst().toFloatArray());
            assertEquals(boundary.source(), data.snapshot());
            resumed.run();
            assertEquals(2, resumed.snapshot().progress().completedBatches());
            assertSnapshotBytes(uninterrupted, resumed.modelArtifact().state());
        }
    }

    @Test void builderUpdatesAnUntrainedModelInPlaceAndKeepsItsData() throws Exception {
        Path source = directory.resolve("editable.synmodel");
        Path batches = directory.resolve("training.synbatches");
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1));
        var target = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var head = Model.builder().inputExact(input).named("head").linear(2).build();
        var built = ModelRevision.createNative(List.of(input), PrecisionPolicy.FLOAT32)
                .withBlockAtPublication(0, "head", head, 0, List.of()).build(true);
        var initial = built.prepareTraining(0, target,
                (output, expected) -> output.meanSquaredError(expected, LossReduction.NONE), new Sgd(.01));
        var metadata = new ModelMetadata("", "", "", "", 0, "", Map.of("workbench.inputBinding", "public"), "", Map.of(),
                Map.of("workbench.inputBinding", "local", "workbench.position/id", "10,20"));
        Artifacts.save(source, new ModelArtifact(initial.program().withMetadata(metadata), initial.state()));
        BatchFiles.save(batches, List.of(new TrainingBatch(List.of(HostValue.floats(Shape.of(2, 1), 1, 2),
                HostValue.floats(Shape.of(2, 2), 0, 1, 1, 0)), 2)));
        try (var io = new Session(CliOptions.parse("preview", "--model", source.toString(), "--data", batches.toString()))) {
            io.await("DATA / Shared", 0);
            io.send("\033OS/Edit model\r\r", "w Save changes");
            io.send("\033[A\r", "Edit model");
            io.send("/Edit input 0 shape\r\r", "Input 0 shape (comma-separated");
            io.send("\0252,1\r", "Preflight passed");
            io.send("\033OS/Go to Data\r\r", "Model draft kept");
            io.send("\033OS/Edit model\r\r", "w Save changes");
            io.send("\033OS/Go to Training plan\r\r", "New training plan");
            io.send("\033OS/Configure training program\r\r", "Use this NN definition for new training");
            io.send(DOWN + "\r", "Choose a loss for the new training program");
            io.send("\r", "Initialize a new optimizer");
            io.send("\r", "Learning rate");
            io.send("\r", "New AdamW program ready");
            io.send("w", "New training plan");
            var saved = Artifacts.load(source);
            assertTrue(saved.program().training().isPresent());
            assertEquals(Shape.of(2, 1), ModelRevision.open(saved).definition().layer().inputs().getFirst().shape());
            io.send("\033OS/Edit training program\r\r", "EDIT TRAINING PROGRAM");
            io.await("Loss · Mean squared error", 0);
            io.send("/Loss\r\r", "Choose a loss for the new training program");
            io.send("/dense targets\r\r", "Loss · Cross entropy with dense targets");
            io.send("\r", "New AdamW program ready");
            io.send("w", "New training plan");
            var updated = Artifacts.load(source).program().metadata().orElseThrow();
            assertEquals("DENSE", updated.applicationProperties().get("studio.training.loss"));
            assertEquals(metadata.properties(), updated.properties());
            assertEquals("local", updated.applicationProperties().get("workbench.inputBinding"));
            assertEquals("10,20", updated.applicationProperties().get("workbench.position/id"));
            try (var paths = Files.list(directory)) {
                assertEquals(List.of(source), paths.filter(path -> StudioArtifact.named(path) != null).toList());
            }
            io.send("\033OS/Go to Data\r\r", "DATA / Shared");
            io.send("\033OR", "DATA PREVIEW / training.synbatches");
            io.send("2", "compatible (including targets)");
            assertEquals(0, io.started.size());
        }
    }

    @Test void savedDenseLossPrefillsAnActionableFreshTrainingPlan() throws Exception {
        Path source = directory.resolve("dense-loss.synmodel");
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3));
        var model = Model.builder().inputExact(input).seed(41).named("head").linear(2).build();
        var target = model.outputDescriptor();
        var objective = new ModelPreparation.Objective(0, target,
                (value, expected) -> value.categoricalCrossEntropyWithLogits(expected, -1, LossReduction.MEAN), Map.of());
        var trained = ModelPreparation.training(model, model.initialState(), objective, Optional.empty(),
                new Sgd(.05), false, Optional.empty());
        var metadata = new ModelMetadata("", "", "", "", 0, "",
                Map.of("studio.training.loss", "MEAN", "workbench.inputBinding", "public"), "", Map.of(),
                Map.of("studio.training.loss", "DENSE", "studio.training.output", "0", "workbench.inputBinding", "local"));
        var program = trained.program().withMetadata(metadata);
        Artifacts.save(source, new ModelArtifact(program, trained.state()));
        var token = Artifacts.versionToken(source);
        var admitted = Artifacts.load(source);
        assertEquals(program.training(), admitted.program().training());
        assertSnapshotBytes(trained.state(), admitted.state());

        try (var io = inspect(source)) {
            io.await("Selected N0", 0);
            int plan = io.output().length();
            io.send("\033OS/Go to Training plan\r\r", "New training plan");
            io.await("Cross entropy with dense targets · Output 0 · SGD", plan);
            int objectiveEditor = io.output().length();
            io.send("\033OS/Edit training program\r\r", "EDIT TRAINING PROGRAM");
            io.await("Loss · Cross entropy with dense targets", objectiveEditor);
            io.await("Output 0 · float32[1,2]", objectiveEditor);
            io.await("Optimizer · SGD", objectiveEditor);
            io.send("\r", "New SGD program ready");
            assertTrue(io.started.isEmpty(), "editing the objective must not start a Studio worker");
        }
        assertEquals(token, Artifacts.versionToken(source));
    }

    @Test void trainingPlanConfiguresTheSameDraftBeforeItsFirstSave() throws Exception {
        Path saved = directory.resolve("new-model.synmodel");
        try (var io = new Session(null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/New Model\r\r", "MODEL BUILDER / input data type");
            io.send("\r", "Input shape");
            io.send("\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("/Linear\r\r", "outFeatures");
            io.send("\r", "Edit linear-1");
            io.send("/outFeatures\r\r", "Edit linear-1 / outFeatures");
            io.send("\0255\r", "Preflight passed");
            io.send("\033OS/Go to Training plan\r\r", "New training plan");
            io.await("Configure, save & review training...", 0);
            io.send("\r\r", "Choose a loss for the new training program");
            io.send("\r", "Initialize a new optimizer");
            io.send("\r", "Learning rate");
            io.send("\r", "Save new version as .synmodel");
            int plan = io.output().length();
            io.send("\033", "Save model & review training...");
            io.await("Fresh weights and optimizer from the edited model definition", plan);
            assertFalse(Files.exists(saved));
            io.send("\r\r", "Save new version as .synmodel");
            io.send("\025" + saved + "\r", "DATA / Shared");
            io.await("Choose batch file", 0);

            var model = Artifacts.load(saved);
            assertTrue(model.program().training().isPresent());
            assertEquals("Linear", StudioArtifact.hierarchy(model).orElseThrow().children().getFirst().layer().kind());
            assertEquals(Shape.of(1, 5), model.program().source().orElseThrow().structure().layer().outputs().getFirst().shape());
            assertEquals(0, io.started.size());
        }
    }

    private Session inspectDraft(DataType type, long... shape) throws IOException {
        var precision = type == DataType.FLOAT64 ? PrecisionPolicy.FLOAT64 : PrecisionPolicy.FLOAT32;
        var draft = ModelRevision.createNative(List.of(new TensorDescriptor(type, Shape.of(shape))), precision);
        Path path = directory.resolve("draft.synmodel");
        Artifacts.save(path, draft.build(true).artifact());
        return inspect(path);
    }

    private static Session inspect(Path path) throws IOException {
        return new Session(CliOptions.parse("inspect", "--model", path.toString()));
    }

    @Test void studioRepeatsANativeSelectionAndReopensSharedZeroAsAnIdentity() throws Exception {
        Path repeated = directory.resolve("native-group.synmodel");
        Path zero = directory.resolve("native-zero.synmodel");
        try (var io = new Session(null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/New Model\r\r", "MODEL BUILDER / input data type");
            io.send("\r", "Input shape");
            io.send("\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("/Tanh\r\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("/ReLU\r\r", "Preflight passed");
            io.send("\033[1;2A", "2 layers selected");
            io.send("R", "Share weights and state across repetitions?");
            io.send("\r", "Preflight passed");
            io.send("\r", "Edit repeat-3");
            io.send("/Count\r\r", "Edit repeat-3 / Count");
            io.send("\0253\r", "Preflight passed");
            io.send("u", "Undo · Draft state restored");
            io.send("U", "Redo · Draft state restored");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + repeated + "\r", "Selected N0");
        }

        var saved = Artifacts.load(repeated);
        var repeat = studioNativeRepeat(saved);
        var use = repeat.useId().orElseThrow();
        assertEquals(new ModelRevision.RepeatSettings(3, false), ModelRevision.open(saved).repeatSettings(use).orElseThrow());

        try (var io = new Session(CliOptions.parse("inspect", "--model", repeated.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Edit repeat-3");
            io.send("/Share weights and state\r\r", "Share weights and state across repetitions?");
            io.send(DOWN + "\r", "Preflight passed");
            io.send("\r", "Edit repeat-3");
            io.send("/Count\r\r", "Edit repeat-3 / Count");
            io.send("\0250\r", "Zero repetitions remove");
            io.send(DOWN + "\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + zero + "\r", "Selected N0");
        }

        var identity = Artifacts.load(zero);
        assertEquals(use, studioNativeRepeat(identity).useId().orElseThrow());
        assertEquals(new ModelRevision.RepeatSettings(0, true), ModelRevision.open(identity).repeatSettings(use).orElseThrow());
        assertTrue(identity.state().schema().entries().isEmpty());
        assertEquals(saved.program().portNames(), identity.program().portNames());
        var data = HostValue.floats(Shape.of(1, 4), -2f, 0f, .5f, 3f);
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var repeatedInference = Execution.on(runtime).load(saved).compileInference();
             var identityInference = Execution.on(runtime).load(identity).compileInference()) {
            float[] expected = data.toFloatArray();
            for (int i = 0; i < expected.length; i++) {
                for (int j = 0; j < 3; j++) expected[i] = Math.max(0, (float) Math.tanh(expected[i]));
            }
            assertArrayEquals(expected, repeatedInference.run(List.of(data)).getFirst().toFloatArray(), 1e-5f);
            assertArrayEquals(data.toFloatArray(), identityInference.run(List.of(data)).getFirst().toFloatArray());
        }
    }

    @Test void studioCanGroupSavedWeightsAsSharedWithoutColdRecipes() throws Exception {
        Path original = directory.resolve("saved-affine.synmodel");
        Path result = directory.resolve("shared-affine.synmodel");
        var data = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var affine = Model.builder().inputExact(data).named("affine").weights((in, out) -> Initializers.constant(.25))
                .biases(Initializers.constant(1)).linear(2).build();
        var built = ModelRevision.createNative(List.of(data), PrecisionPolicy.FLOAT32)
                .withBlockAtPublication(0, "affine", affine, 0, List.of()).build(true).artifact();
        Artifacts.save(original, built);
        try (var io = new Session(CliOptions.parse("inspect", "--model", original.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("R", "Share weights and state across repetitions?");
            io.send(DOWN + "\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + result + "\r", "Selected N0");
        }
        var reopened = Artifacts.load(result);
        var repeat = studioNativeRepeat(reopened);
        assertEquals(new ModelRevision.RepeatSettings(2, true),
                ModelRevision.open(reopened).repeatSettings(repeat.useId().orElseThrow()).orElseThrow());
        assertEquals(built.state().schema(), reopened.state().schema());
        for (var entry : built.state().schema().entries())
            assertEquals(-1L, built.state().data(entry.name()).mismatch(reopened.state().data(entry.name())));
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var inference = Execution.on(runtime).load(reopened).compileInference()) {
            var values = inference.run(List.of(HostValue.floats(data.shape(), 2, 6)));
            assertArrayEquals(new float[]{2.5f, 2.5f}, values.getFirst().toFloatArray());
        }
    }

    private static ModelStructure studioNativeRepeat(ModelArtifact artifact) {
        return artifact.program().source().orElseThrow().structure().children().stream()
                .filter(use -> use.layer().kind().equals("Repeat")).findFirst().orElseThrow();
    }

    @Test void builderCreatesARepeatedLayerAndReopensItsWiring() throws Exception {
        Path target = directory.resolve("new-model.synmodel");
        try (var io = inspectDraft(DataType.FLOAT32, 1, 32)) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("\r", "Preflight passed");
            io.send("R", "Share weights and state across repetitions?");
            io.send("\r", "Preflight passed");
            io.send("\r", "Edit repeat-2");
            io.send("/Count\r\r", "Edit repeat-2 / Count");
            io.send("\0253\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
            var saved = Artifacts.load(target);
            var authored = saved.program().source().orElseThrow();
            var root = authored.structure();
            assertEquals("Wired", root.layer().kind());
            var stack = root.children().getFirst();
            assertEquals(new ModelRevision.RepeatSettings(3, false),
                    ModelRevision.open(saved).repeatSettings(stack.useId().orElseThrow()).orElseThrow());
            assertWire(authored, authored.graph().inputs().getFirst(), stack);
            assertPublication(authored, stack, 0);
            assertEquals(6, saved.state().schema().entries().size());
            assertEquals(0, io.started.size());
        }
    }

    @Test void builderLetsYouCorrectAnInvalidShapeAndEditACommittedInput() throws Exception {
        Path saved = directory.resolve("corrected-input.synmodel");
        try (var io = inspectDraft(DataType.FLOAT32, 1, 4)) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\033[A", "Edit input 0 shape");
            io.send("\r", "Edit model");
            io.send("/Edit input 0 shape\r\r", "Input 0 shape");
            io.send("\0251,4x\r", "Dimension 2 needs a non-negative integer");
            io.send("\177\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("/ReLU\r\r", "Preflight passed");
            io.send("\033OS/Go to Data\r\r", "Model draft kept");
            io.send("\033OS/Go to Model\r\r", "relu-1");

            io.send("\033[A", "Edit input 0 shape");
            io.send("\r", "Edit model");
            io.send("/Edit input 0 shape\r\r", "Input 0 shape (comma-separated");
            int shapeChanged = io.output().length();
            io.send("\1778\r", "Preflight passed");
            io.await("float32[1,8]", shapeChanged);
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + saved + "\r", "Selected N0");

            var authored = Artifacts.load(saved).program().source().orElseThrow();
            var root = authored.structure();
            var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 8));
            assertEquals(List.of(descriptor), root.layer().inputs());
            assertEquals(List.of(descriptor), root.layer().outputs());
            assertWire(authored, authored.graph().inputs().getFirst(), root.children().getFirst());
        }
    }

    @Test void studioSetsNativeInitializersAndKeepsSavedTrainingAndValuesWhenResettingAnOverride() throws Exception {
        Path configured = directory.resolve("native-initializers.synmodel");
        Path inherited = directory.resolve("native-inherited.synmodel");
        try (var io = new Session(null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/New Model\r\r", "MODEL BUILDER / input data type");
            io.send("\r", "Input shape");
            io.send("\r", "Preflight passed");
            io.send("\r", "Edit model");
            io.send("/Initialization seed\r\r", "Initialization seed (empty keeps declared seeds)");
            io.send("\02542\r", "Preflight passed");
            io.send("\r", "Edit model");
            io.send("/Bias initializer\r\r", "Zeros");
            io.send("/Ones\r\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("\r", "Preflight passed");
            io.send("t", "Choose a loss for the new training program");
            io.send("\r", "Initialize a new optimizer");
            io.send("/SGD\r\r", "Learning rate");
            io.send("\r", "New SGD program ready");
            io.send("\r", "Edit linear-1");
            io.send("/Weight initializer\r\r", "Glorot uniform");
            io.send("/Normal\r" + DOWN.repeat(2) + "\r", "Mean");
            io.send("\0250.25\r", "Standard deviation");
            io.send("\0250\r", "Fresh training program ready");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + configured + "\r", "Selected N0");
        }
        var saved = Artifacts.load(configured);
        var declared = ModelRevision.open(saved);
        var use = declared.definition().children().getFirst().useId().orElseThrow();
        assertEquals(42, declared.initializationSettings().seed().orElseThrow());
        assertEquals(InitializationRecipe.of(InitializationRecipe.Kind.ONES), declared.initializationSettings().biases().orElseThrow());
        assertEquals(InitializationRecipe.normal(.25, 0), declared.initializationOverride(use, InitializationRole.WEIGHT).orElseThrow());
        assertInstanceOf(Sgd.class, saved.program().training().orElseThrow().optimizer());
        for (float value : saved.state().data("linear-1/bias").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED)) assertEquals(1f, value);
        for (float value : saved.state().data("linear-1/weight").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED)) assertEquals(.25f, value);

        try (var io = new Session(CliOptions.parse("inspect", "--model", configured.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Edit linear-1");
            io.send("/Weight initializer\r\r", "Glorot uniform");
            io.send("\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + inherited + "\r", "Selected N0");
        }
        var reopened = Artifacts.load(inherited);
        var after = ModelRevision.open(reopened);
        assertTrue(after.initializationOverride(use, InitializationRole.WEIGHT).isEmpty());
        assertEquals(saved.program().training(), reopened.program().training());
        assertEquals(saved.program().phaseOrigins(), reopened.program().phaseOrigins());
        for (var entry : saved.state().schema().entries())
            assertEquals(-1L, saved.state().data(entry.name()).mismatch(reopened.state().data(entry.name())), entry.name());
        assertNotEquals(-1L, reopened.state().data("linear-1/weight").mismatch(after.build(false).artifact().state().data("linear-1/weight")));
    }

    @Test void studioKeepsNativeInitializationWhenChangingABlankModelsInputType() throws Exception {
        Path target = directory.resolve("retyped-init.synmodel");
        try (var io = new Session(null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/New Model\r\r", "MODEL BUILDER / input data type");
            io.send("\r", "Input shape");
            io.send("\r", "Preflight passed");
            io.send("\r", "Edit model");
            io.send("/Initialization seed\r\r", "Initialization seed (empty keeps declared seeds)");
            io.send("\025103\r", "Preflight passed");
            io.send("\r", "Edit model");
            io.send("/Weight initializer\r\r", "Glorot uniform");
            io.send("/Zeros\r\r", "Preflight passed");
            io.send("\r", "Edit model");
            io.send("/Edit input 0 data type\r\r", "Input 0 data type");
            io.send("/FLOAT64\r\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + target + "\r", "Selected N0");
        }
        var reopened = Artifacts.load(target);
        var revision = ModelRevision.open(reopened);
        assertEquals(DataType.FLOAT64, revision.definition().layer().inputs().getFirst().dataType());
        assertEquals(103, revision.initializationSettings().seed().orElseThrow());
        assertEquals(InitializationRecipe.of(InitializationRecipe.Kind.ZEROS), revision.initializationSettings().weights().orElseThrow());
        for (double value : reopened.state().data("linear-1/weight").toArray(ValueLayout.JAVA_DOUBLE_UNALIGNED)) assertEquals(0, value);
    }

    @Test void builderSetsAnEmbeddingInitializerAndModelSeed() throws Exception {
        Path saved = directory.resolve("embedding.synmodel");
        try (var io = inspectDraft(DataType.INT64, 1, 4)) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\033[A", "Initialization seed");
            io.send("\r", "Edit model");
            io.send("/Initialization seed\r\r", "Initialization seed");
            io.send("\02542\r", "Preflight passed");
            io.send("\r", "Edit model");
            io.await("Initialization seed · 42", 0);
            io.send("\033", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("/Embedding\r\r", "Preflight passed");
            io.send("\r", "Edit embedding-1");
            io.send("/Weight initializer\r\r", "Glorot normal");
            io.send("/Normal\r" + DOWN.repeat(2) + "\r", "Mean");
            io.send("\0250.25\r", "Standard deviation");
            io.send("\0250\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + saved + "\r", "Selected N0");

            var artifact = Artifacts.load(saved);
            var root = artifact.program().source().orElseThrow().structure();
            assertEquals("Embedding", root.children().getFirst().layer().kind());
            var table = artifact.state().data("embedding-1/weight").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED);
            for (float value : table) assertEquals(.25f, value);
        }
    }

    @Test void builderRepeatsAShiftSelectedChainAndInspectsItsIterationsBeforePublication() throws Exception {
        Path edited = directory.resolve("edited-group.synmodel");
        String shiftUp = "\033[1;2A", shiftDown = "\033[1;2B";
        try (var io = inspectDraft(DataType.FLOAT32, 1, 32)) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("/ReLU\r\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("/Tanh\r\r", "Preflight passed");
            io.send("\033[A");
            io.send(shiftUp, "2 layers selected");
            io.send("\033", "Preflight passed");
            io.send(shiftDown, "2 layers selected");
            io.send("R", "Share weights and state across repetitions?");
            io.send("\r", "Preflight passed");
            io.send("g", " /  repeat-4");
            io.send("\t", "repeat-4/1");
            io.send("g", " /  repeat-4/1");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + edited + "\r", "Selected N0");
            var authored = Artifacts.load(edited).program().source().orElseThrow();
            var blocks = wiredBlocks(authored.structure());
            var repeat = blocks.getFirst();
            assertWire(authored, authored.graph().inputs().getFirst(), repeat);
            assertWire(authored, publishedResult(repeat).orElseThrow(), blocks.getLast());
            assertEquals(4, repeat.layer().stateNames().size());
            var copies = wiredBlocks(repeat);
            assertEquals(2, copies.size());
            for (var copy : copies) {
                assertEquals(List.of("Linear", "ReLU"),
                        wiredBlocks(copy).stream().map(layer -> layer.layer().kind()).toList());
            }
            assertEquals(0, io.started.size());
        }
    }

    @Test void builderInsertsAProjectionBeforeAnExistingRepeatWithoutChangingTheModelOutput() throws Exception {
        Path saved = directory.resolve("projected-repeat.synmodel");
        try (var io = inspectDraft(DataType.FLOAT32, 1, 32)) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("/ReLU\r\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("\r", "Preflight passed");
            io.send("\r", "Edit linear-3");
            io.send("/outFeatures\r\r", "Edit linear-3 / outFeatures");
            io.send("\0251\r", "Preflight passed");

            io.send("\033[A\033[1;2A", "2 layers selected");
            io.send("R", "Share weights and state across repetitions?");
            io.send("\r", "Preflight passed");
            io.send("\r", "Edit repeat-4");
            io.send("/Insert layer before\r\r", "Add a layer");
            io.send("\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + saved + "\r", "Selected N0");

            var authored = Artifacts.load(saved).program().source().orElseThrow();
            var root = authored.structure();
            var blocks = wiredBlocks(root);
            assertEquals(3, blocks.size());
            var inserted = blocks.getFirst();
            var repeat = blocks.get(1);
            assertEquals("Linear", inserted.layer().kind());
            assertEquals("Linear", blocks.getLast().layer().kind());
            assertEquals(2, wiredBlocks(repeat).size());
            assertWire(authored, authored.graph().inputs().getFirst(), inserted);
            assertWire(authored, inserted.anchor().orElseThrow().result(), repeat);
            assertEquals(Shape.of(1, 32), repeat.layer().inputs().getFirst().shape());
            assertEquals(Shape.of(1, 32), repeat.layer().outputs().getFirst().shape());
            assertPublication(authored, blocks.getLast(), 0);
            assertEquals(Shape.of(1, 1), root.layer().outputs().getFirst().shape());
        }
    }

    @Test void builderInsertsAfterABlockOnOnlyTheSelectedBranch() throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 4));
        var precision = PrecisionPolicy.FLOAT32;
        var draft = ModelRevision.createNative(List.of(input), precision)
                .withBlockAtPublication(0, "first", LayerPreset.IDENTITY.build("first", List.of(input), precision), 0, List.of());
        var from = draft.definition().children().getFirst().anchor().orElseThrow();
        draft = draft.withOutput("right", from)
                .withBlockAtPublication(0, "left", LayerPreset.TANH.build("left", List.of(input), precision), 0, List.of())
                .withBlockAtPublication(1, "right", LayerPreset.RELU.build("right", List.of(input), precision), 0, List.of());
        Path source = directory.resolve("branch.synmodel"), saved = directory.resolve("inserted.synmodel");
        Artifacts.save(source, draft.build(true).artifact());
        try (var io = inspect(source)) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "Preflight passed");
            io.send("\r", "Edit first");
            io.send("/Insert layer after\r\r", "Insert layer after / choose connection");
            io.send("/right\r\r", "Add a layer");
            io.send("/Tanh\r\r", "Preflight passed");
            io.send("w", "Save new version as .synmodel");
            io.send("\025" + saved + "\r", "Selected N0");
        }

        var authored = Artifacts.load(saved).program().source().orElseThrow();
        var children = wiredBlocks(authored.structure());
        assertEquals(List.of("first", "left", "tanh-1", "right"), children.stream().map(child -> child.layer().name()).toList());
        var firstOutput = children.getFirst().anchor().orElseThrow().result();
        assertWire(authored, firstOutput, children.get(1));
        assertWire(authored, firstOutput, children.get(2));
        assertWire(authored, children.get(2).anchor().orElseThrow().result(), children.get(3));
        assertPublication(authored, children.get(1), 0);
        assertPublication(authored, children.get(3), 1);
        assertEquals(List.of(Shape.of(1, 4), Shape.of(1, 4)),
                authored.structure().layer().outputs().stream().map(TensorDescriptor::shape).toList());
    }

    private static List<ModelStructure> wiredBlocks(ModelStructure root) {
        return root.children().stream().filter(child -> !child.layer().kind().equals("ScopeInput")
                && !child.layer().kind().equals("ScopeOutput")).toList();
    }

    private static void assertWire(Model.Source source, ValueId from, ModelStructure to) {
        var ports = new AuthoredPorts(source.graph());
        var inputs = dataInlets(ports, to);
        assertEquals(List.of(withoutAliases(ports, from)), inputs.stream().map(value -> withoutAliases(ports, value)).toList());
    }

    private static List<ValueId> dataInlets(AuthoredPorts ports, ModelStructure block) {
        var anchor = block.anchor().orElse(null);
        if (anchor != null && anchor.region().isEmpty()) {
            var inputs = ports.inputs(block);
            if (!inputs.isEmpty()) return inputs;
        }
        // Older repeat declarations may expose their input only at the first iteration's data inlet.
        for (var child : block.children()) {
            var inputs = dataInlets(ports, child);
            if (!inputs.isEmpty()) return inputs;
        }
        return List.of();
    }

    private static void assertPublication(Model.Source source, ModelStructure from, int index) {
        var ports = new AuthoredPorts(source.graph());
        assertEquals(withoutAliases(ports, publishedResult(from).orElseThrow()),
                withoutAliases(ports, source.computation().graph().forwardOutputs().get(index)));
    }

    private static Optional<ValueId> publishedResult(ModelStructure block) {
        var anchor = block.anchor();
        if (anchor.isPresent()) return anchor.filter(value -> value.region().isEmpty()).map(ModelStructure.Anchor::result);
        // A decomposed single-result repeat takes its publication from the last iteration.
        for (var child : block.children().reversed()) {
            if (child.layer().kind().equals("ScopeInput")) continue;
            var result = publishedResult(child);
            if (result.isPresent()) return result;
        }
        return Optional.empty();
    }

    private static ValueId withoutAliases(AuthoredPorts ports, ValueId id) {
        var producer = ports.producer(id);
        while (producer != null && producer.operation() instanceof GraphOperation.Alias) {
            id = producer.inputs().getFirst();
            producer = ports.producer(id);
        }
        return id;
    }

    @Test void keepingTheDraftCancelsAChangeOfActiveArtifact() throws Exception {
        Path source = directory.resolve("first.synmodel"), other = directory.resolve("second.synmodel");
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 4));
        var artifact = ModelRevision.createNative(List.of(input), PrecisionPolicy.FLOAT32).build(true).artifact();
        Artifacts.save(source, artifact);
        Artifacts.save(other, artifact);
        try (var io = new Session(CliOptions.parse("inspect", "--model", source.toString()))) {
            io.await("Selected N0", 0);
            io.send("\033OS/Edit as New Model\r\r", "MODEL BUILDER");
            io.send("a", "Add a layer");
            io.send("/ReLU\r\r", "Preflight passed");
            io.send("\033OS/Go to Data\r\r", "Model draft kept");
            io.send("\033OS/New Model\r\r", "Leave the model draft?");
            io.send("\r", "DATA / Shared");

            io.send("\033OS/Open model file\r\r", "OPEN MODEL FILE /");
            io.send("/second.synmodel\r", "filter: second.synmodel");
            io.send("\r", "Leave the model draft?");
            io.send("\r", "DATA / Shared");
            io.send("\033OS/Go to Model\r\r", "relu-1");
            io.send("q", "Leave the model draft?");
            int mark = io.output().length();
            io.send(DOWN + "\r", "Selected N0");
            assertTrue(io.output().substring(mark).contains("first.synmodel"));
            assertFalse(io.output().substring(mark).contains("second.synmodel"));
        }
    }

    @Test void undoingAllRetainedEditsStillProtectsAnEvictedEdit() throws Exception {
        try (var io = new Session(null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/New Model\r\r", "MODEL BUILDER / input data type");
            io.send("\r", "Input shape");
            io.send("\r", "Preflight passed");
            for (int edit = 0; edit < 33; edit++) {
                io.send("a", "Add a layer");
                io.send("/ReLU\r\r", "Preflight passed");
            }
            for (int edit = 0; edit < 32; edit++) io.send("u", "Undo · Draft state restored");
            io.send("q", "Leave the model draft?");
            io.send(DOWN + "\r", "EXPERIMENT / Overview");
        }
    }

    @Test void pausedSaveRestoresThroughTheFinalReportAndPredictionPreviewsTheActualTrainedOutput() throws Exception {
        Path modelFile = directory.resolve("model.synmodel"), trainData = directory.resolve("training");
        Path inputs = directory.resolve("inputs"), checkpoint = directory.resolve("paused.synmodel");
        Path inference = directory.resolve("inference.synmodel"), predictions = directory.resolve("predictions");
        var model = Model.builder().input(DataType.FLOAT64, 1, 1)
                .linear(Tensor.input(DataType.FLOAT64, Shape.of(1, 1))).build();
        var initial = model.initialState(Map.of(model.parameters().getFirst(),
                HostValue.doubles(Shape.of(1, 1), 2).toByteArray()));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var training = Execution.on(runtime).training(model).initialState(initial)
                     .objective(model.outputDescriptor(), (value, target) -> value.sub(target).mul(value.sub(target)).sum())
                     .optimizer(new Sgd(.01)).compile()) {
            training.save(modelFile);
        }
        var input = HostValue.doubles(Shape.of(1, 1), 3);
        BatchFiles.save(trainData, List.of(new TrainingBatch(List.of(input, HostValue.doubles(Shape.of(1, 1), 0)), 1)));
        BatchFiles.save(inputs, List.of(new TrainingBatch(List.of(input), 1)));
        var options = CliOptions.parse("train", "--model", modelFile.toString(), "--data", trainData.toString(),
                "--runtime", "xla", "--backend", "cpu", "--epochs", "2", "--start-paused",
                "--checkpoint", checkpoint.toString(), "--save-inference", inference.toString());

        try (var io = new Session(options)) {
            io.await("PREFLIGHT READY", 0);
            assertTrue(io.started.getFirst().worker().ready());
            assertNull(io.started.getFirst().worker().snapshot(), "preflight must not compile training");
            io.send("2" + F6, "Run details");
            io.resize(55, 18);
            io.send("\033OP", "KEYBOARD SHORTCUTS");
            io.send("q\033[17;2~\033", "Review preflight");
            io.send("\r", "Start after preflight");
            io.send("\r", "PAUSED |");
            assertEquals(0, io.started.getFirst().worker().snapshot().progress().completedBatches());
            io.resize(100, 28);
            io.send("w", "Save training snapshot now");
            io.send("\r4", "[SAVED] training snapshot");
            assertEquals(0, RunFiles.load(checkpoint).progress().completedBatches());
            io.send("s", "resources closed");
            assertTrue(io.started.getFirst().worker().done());
            assertEquals(0, io.started.getFirst().worker().exitCode());
            byte[] saved = Files.readAllBytes(checkpoint);
            // Navigation leaves the owner alive, and completion stays in the same progress view.
            io.send("\033OS/Review training result\r\r", "TRAINING FINISHED / choose active snapshot");
            io.send("\r", "Active training snapshot updated:");
            io.send("e", "Continue from training snapshot");
            io.await("Completed epochs: 0", 0);
            io.send("\0253" + DOWN.repeat(2) + " \r\r", "Replace existing file");
            io.send(DOWN + "\r", "PREFLIGHT READY");
            assertEquals(2, io.started.size());
            assertEquals(checkpoint, io.started.get(1).options().run());
            assertEquals(3, io.started.get(1).options().epochs());
            assertNotEquals(checkpoint, io.started.get(1).options().checkpoint());
            io.send("\r", "PAUSED |");
            assertEquals(0, io.started.get(1).worker().snapshot().progress().completedBatches());
            io.send("r", "resources closed");
            io.await("TRAINING FINISHED / choose active snapshot", 0);
            io.send("\r", "Active training snapshot updated:");
            assertEquals(3, io.started.get(1).worker().snapshot().progress().completedBatches());
            assertEquals(0, io.started.get(1).worker().exitCode());
            assertArrayEquals(saved, Files.readAllBytes(checkpoint));
            Path finalCheckpoint = io.started.get(1).options().checkpoint();
            Path snapshotCopy = directory.resolve("completed-snapshot.synmodel");
            byte[] finalBytes = Files.readAllBytes(finalCheckpoint);
            io.send("w", "Save snapshot copy from");
            io.send("\025" + snapshotCopy + "\r", "Saved snapshot copy:");
            assertArrayEquals(finalBytes, Files.readAllBytes(snapshotCopy));
            assertArrayEquals(finalBytes, Files.readAllBytes(finalCheckpoint));
            assertEquals(3, RunFiles.load(snapshotCopy).progress().completedBatches());
            assertEquals(2, io.started.size(), "snapshot copy must not start another training run");
            io.send("4", "Copy of saved snapshot:");
            int loadedPlan = io.output().length();
            io.send("c", "Resume from training snapshot.");
            io.await("Completed epochs: 0", loadedPlan);
            assertEquals(2, io.started.size(), "reviewing the loaded checkpoint must not start training");
            assertArrayEquals(saved, Files.readAllBytes(checkpoint));
            io.send("\033OS/Go to Data\r\r", "DATA / Shared");
            assertEquals(2, io.started.size());
            io.send("\033OS/Go to Training progress\r\r", "Restored training run");
            io.send("\033", "EXPERIMENT / Overview");
            io.send("\033OQ", "OPEN /");
            // File browser's exact-path prompt.
            io.send("\033[H\033[B\r", "Directory or exact file path");
            io.send("\025" + inference + "\r", "Selected N0");
            io.send("\033OS/Go to Predict\r\r", "PREDICT / Input");
            // Shared artifact, independent prediction input, then explicit Run prediction action.
            int predictionStart = io.output().length(); io.send(inputs + "\t" + predictions + DOWN + "\r");
            io.await("Complete output file written.", predictionStart, 45);
            io.await("[ Preview output ]", predictionStart, 45);
            assertEquals(3, io.started.size());
            assertEquals(new PredictionProgress(1, 1, 1, 1, true), io.started.getLast().worker().prediction());
            assertEquals(0, io.started.getLast().worker().exitCode());
            try (var output = BatchFiles.open(predictions)) {
                assertEquals(3.308208, output.peek().inputs().getFirst().toDoubleArray()[0], 1e-12);
            }
            io.send("v", "DATA PREVIEW / predictions");
            io.send("3", "3.308");
            io.resize(55, 18);
            io.send("\033OP", "KEYBOARD SHORTCUTS");
            io.send("qq", "PREDICT / Prediction");
            io.send("q", "EXPERIMENT / Overview");
            assertEquals(3, io.started.size(), "returning to reports and saved output must not rerun execution");
            io.send("q\033[C\r", "Unsaved workspace settings");
            int shutdown = io.output().length();
            io.send(DOWN + "\r");
            assertEquals(0, io.done.get(10, TimeUnit.SECONDS));
            assertTrue(io.started.stream().allMatch(started -> started.worker().done()));
            var exitScreen = io.terminal.getStringCapability(Capability.exit_ca_mode);
            assertNotNull(exitScreen, "the test terminal must support an alternate screen");
            assertTrue(io.output().substring(shutdown).contains(Curses.tputs(exitScreen)),
                    "the owned alternate screen must be restored");
        }
    }

    private record Started(CliOptions options, Workflow worker) {}
    private static final class Session implements AutoCloseable {
        final PipedOutputStream keys = new PipedOutputStream();
        final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        final List<Started> started = new CopyOnWriteArrayList<>();
        final CompletableFuture<Integer> done = new CompletableFuture<>();
        final ExternalTerminal terminal;
        final Thread owner;

        Session(CliOptions initial) throws IOException {
            terminal = new ExternalTerminal("studio-workflow-test", "xterm-256color", new PipedInputStream(keys), bytes, StandardCharsets.UTF_8);
            terminal.setSize(Size.of(160, 34));
            owner = Thread.ofPlatform().name("studio-workflow-test-ui").start(() -> {
                try {
                    int code;
                    try (var console = TuiConsole.acquire(terminal)) {
                        var app = new TuiApplication(console, (options, confirm) -> {
                            var worker = new Workflow(options, confirm);
                            started.add(new Started(options, worker));
                            return worker;
                        });
                        code = app.run(initial);
                    }
                    done.complete(code);
                } catch (Throwable failure) { done.completeExceptionally(failure); }
            });
        }
        String output() { return bytes.toString(StandardCharsets.UTF_8); }
        void send(String keys) throws IOException { this.keys.write(keys.getBytes(StandardCharsets.UTF_8)); this.keys.flush(); }
        void send(String keys, String expected) throws Exception {
            int mark = output().length(); send(keys); await(expected, mark);
        }
        void resize(int columns, int rows) throws Exception {
            int mark = output().length();
            terminal.setSize(Size.of(columns, rows));
            await("STUDIO", mark);
        }
        void await(String expected, int after) throws Exception {
            await(expected, after, 10);
        }
        void await(String expected, int after, long timeoutSeconds) throws Exception {
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(timeoutSeconds);
            while (!output().substring(Math.min(after, output().length())).contains(expected)) {
                if (done.isDone()) { done.get(); fail("UI closed before showing " + expected); }
                if (System.nanoTime() >= deadline) fail("Missing terminal output: " + expected + "\n" + output().substring(after));
                Thread.sleep(5);
            }
        }
        @Override public void close() throws IOException {
            keys.close();
            started.forEach(started -> started.worker().stop());
            try { owner.join(15_000); }
            catch (InterruptedException failure) { Thread.currentThread().interrupt(); throw new IOException(failure); }
            assertFalse(owner.isAlive(), "UI and numerical owners must finish cleanup");
        }
    }
}
