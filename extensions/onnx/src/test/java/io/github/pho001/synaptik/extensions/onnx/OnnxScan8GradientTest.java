package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static io.github.pho001.synaptik.extensions.onnx.OnnxStructuredGradientTest.splitmix;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxScan8GradientTest {
    private static final String TRAINING = "ai.onnx.preview.training";
    private static final OnnxTensor FLOAT = OnnxTensor.FLOAT32;
    private static final OnnxTensor LONG = OnnxTensor.INT64;
    private static final Shape SCALAR = Shape.scalar();
    private static final Shape BATCH = Shape.of(3);
    private static final Shape ROWS = Shape.of(3, 3);

    @TempDir Path directory;

    @Test void differentiatesMixedDirectionsOnlyOverValidPrefixes() throws Exception {
        var source = directory.resolve("scan-8.onnx");
        var legacy = graph();
        var body = scanBody(legacy);
        body.setDocString("Legacy recurrence with a local initializer")
                .addInput(valueInfo("divisors", LONG.descriptor(Shape.of(2)))).addInitializer(legacy.getInitializer(0));
        legacy.clearInitializer();
        writeScan8(source, legacy, 3);
        OnnxConformance.checkPortableRoundTrip(source, source);
        var saved = directory.resolve("gradient.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var artifact = Artifacts.load(saved);
        var exported = directory.resolve("gradient.onnx");
        Onnx.write(exported, artifact);
        var variants = List.of(artifact, Onnx.read(exported));

        // Padded indices are invalid even though the corresponding samples are zero.
        var inputs = List.of(HostValue.longs(BATCH, 0, 2, 3), HostValue.floats(BATCH, 7, 1, 2),
                HostValue.floats(ROWS, 0, 0, 0, 6, 3, 0, 8, 4, 2),
                HostValue.longs(ROWS, 99, 99, 99, 0, 1, 99, 1, 0, 1));
        // c[t] = 2*c[t-1] + sample[L-1-t]/denominator[t]. The loss sums final and history,
        // so the last active carry has adjoint 2, and each earlier one has adjoint 1 + 2*g.
        // Divide by the step denominator and reverse each valid prefix to get sample gradients.
        float[] expectedInitial = {1, 10, 22};
        float[] expectedSamples = {0, 0, 0, 1, 5, 0, 1, 5, 5.5f};
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
                for (int i = 0; i < variants.size(); i++) {
                    var context = backend + (i == 0 ? " artifact" : " ONNX reimport");
                    try (var session = Execution.on(runtime).load(variants.get(i)).compileInference()) {
                        var outputs = session.run(inputs);
                        assertEquals(3, outputs.size(), context);
                        assertArrayEquals(new float[]{121}, outputs.get(0).toFloatArray(), 0f, context);
                        assertEquals(BATCH, outputs.get(1).descriptor().shape(), context);
                        assertArrayEquals(expectedInitial, outputs.get(1).toFloatArray(), 0f, context);
                        assertEquals(ROWS, outputs.get(2).descriptor().shape(), context);
                        assertArrayEquals(expectedSamples, outputs.get(2).toFloatArray(), 0f, context);
                    }
                }
            }
        }
    }

    @Test void replacingThePublishedCarryDoesNotReplaceTheMaskedRecurrenceState() throws Exception {
        var graph = graph().addInput(valueInfo("replacement", FLOAT.descriptor(BATCH)));
        var gradient = NodeProto.newBuilder().setDomain(TRAINING).setOpType("Gradient")
                .addAllInput(List.of("initial", "replacement", "samples", "lengths", "ids"))
                .addAllOutput(List.of("d_initial", "d_final"))
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                        .setS(ByteString.copyFromUtf8("loss")))
                .addAttribute(strings("xs", "initial", "final")).addAttribute(strings("zs", "samples", "lengths", "ids"));
        graph.setNode(graph.getNodeCount() - 1, gradient).setOutput(2, valueInfo("d_final", FLOAT.descriptor(BATCH)));
        var file = directory.resolve("scan-8-cut.onnx");
        writeScan8(file, graph);
        var model = Onnx.read(file);
        var values = List.of(HostValue.longs(BATCH, 0, 2, 3), HostValue.floats(BATCH, 7, 1, 2),
                HostValue.floats(ROWS, 0, 0, 0, 6, 3, 0, 8, 4, 2),
                HostValue.longs(ROWS, 99, 99, 99, 0, 1, 99, 1, 0, 1), HostValue.floats(BATCH, 3, 5, 7));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var outputs = session.run(values);
            assertArrayEquals(new float[]{121}, outputs.getFirst().toFloatArray(), 0f, backend);
            assertArrayEquals(new float[]{0, 6, 14}, outputs.get(1).toFloatArray(), 0f, backend);
            assertArrayEquals(new float[]{1, 1, 1}, outputs.getLast().toFloatArray(), 0f, backend);
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void differentiatesExecutedStochasticPrefixesWithoutDrawingAtTheSamePoint(boolean emit) throws Exception {
        var batch = Shape.ofDimensions(OnnxValueTypes.unknown());
        var rows = Shape.ofDimensions(OnnxValueTypes.unknown(), OnnxValueTypes.unknown());
        var dtype = OnnxTensor.FLOAT64;
        var body = GraphProto.newBuilder().setName("stochastic_step")
                .addInput(valueInfo("carry", dtype.descriptor(SCALAR)))
                .addInput(valueInfo("sample", dtype.descriptor(SCALAR)))
                .addInput(valueInfo("weight", dtype.descriptor(SCALAR)))
                .addNode(uniform("draw", 19f))
                .addNode(node("Mul", "gain", "draw", "weight"))
                .addNode(node("Mul", "square", "sample", "sample"))
                .addNode(node("Mul", "increment", "gain", "square"))
                .addNode(node("Add", "next", "carry", "increment"))
                .addOutput(valueInfo("next", dtype.descriptor(SCALAR)));
        if (emit) {
            // Scan-8 derives the carry and row descriptors from the enclosing operands.
            body.setInput(0, ValueInfoProto.newBuilder().setName("carry"));
            body.setInput(1, ValueInfoProto.newBuilder().setName("sample"));
            body.addOutput(valueInfo("increment", dtype.descriptor(SCALAR)));
        }
        var scan = node("Scan", "final", "lengths", "initial", "data", "weights")
                .addAttribute(integer("num_scan_inputs", 2))
                .addAttribute(AttributeProto.newBuilder().setName("directions").setType(AttributeType.INTS).addInts(1).addInts(0))
                .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(body));
        if (emit) scan.addOutput("history");
        var graph = GraphProto.newBuilder().setName("stochastic_scan8_gradient")
                .addInput(valueInfo("lengths", LONG.descriptor(batch)))
                .addInput(valueInfo("point_lengths", LONG.descriptor(batch)))
                .addInput(valueInfo("initial", dtype.descriptor(batch)))
                .addInput(valueInfo("data", dtype.descriptor(rows)))
                .addInput(valueInfo("point", dtype.descriptor(rows)))
                .addInput(valueInfo("weights", dtype.descriptor(rows)))
                .addNode(scan)
                .addNode(node("ReduceSum", "loss", "final").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("dx", "data", "lengths"))
                .addNode(gradient("dp", "point", "point_lengths"))
                .addNode(uniform("following", 23f))
                .addOutput(valueInfo("final", dtype.descriptor(batch)))
                .addOutput(valueInfo("dx", dtype.descriptor(rows))).addOutput(valueInfo("dp", dtype.descriptor(rows)))
                .addOutput(valueInfo("following", dtype.descriptor(SCALAR)));
        if (emit) graph.addOutput(valueInfo("history", dtype.descriptor(rows)));
        var model = readStochastic(graph);
        assertNoDrawsBetween(model, "final", "dx");
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var cases = emit
                    ? List.of(new Prefixes(3, new long[]{0, 2, 3}, new long[]{0, 0, 0}), new Prefixes(3, new long[]{}, new long[]{}))
                    : List.of(new Prefixes(3, new long[]{0, 2, 3}, new long[]{3, 1, 0}), new Prefixes(0, new long[]{0, 0}, new long[]{0, 0}));
            for (var example : cases) {
                int count = example.original().length;
                var rowShape = Shape.of(count, example.time());
                var batchShape = Shape.of(count);
                var initial = new double[count];
                var values = new double[count * example.time()];
                var point = new double[values.length];
                var weights = new double[values.length];
                for (int i = 0; i < count; i++) initial[i] = i + 1;
                for (int i = 0; i < values.length; i++) {
                    values[i] = i + 1;
                    point[i] = -i - 1;
                    weights[i] = 1 << (i % 3);
                }
                var entry = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                var original = expected(initial, values, weights, example.time(), example.original(), entry[1]);
                var replacement = expected(initial, point, weights, example.time(), example.replacement(), entry[1]);
                var result = session.run(List.of(HostValue.longs(batchShape, example.original()),
                        HostValue.longs(batchShape, example.replacement()), HostValue.doubles(batchShape, initial),
                        HostValue.doubles(rowShape, values), HostValue.doubles(rowShape, point), HostValue.doubles(rowShape, weights)));
                assertArrayEquals(original.carry(), result.getFirst().toDoubleArray(), 1e-12, backend);
                assertEquals(rowShape, result.get(1).descriptor().shape(), backend);
                assertEquals(rowShape, result.get(2).descriptor().shape(), backend);
                assertArrayEquals(original.gradient(), result.get(1).toDoubleArray(), 1e-12, backend);
                assertArrayEquals(replacement.gradient(), result.get(2).toDoubleArray(), 1e-12, backend);
                assertArrayEquals(new double[]{sample(23f, original.cursor())}, result.get(3).toDoubleArray(), 0, backend);
                if (emit) {
                    assertEquals(rowShape, result.getLast().descriptor().shape(), backend);
                    assertArrayEquals(original.history(), result.getLast().toDoubleArray(), 0, backend);
                }
                assertArrayEquals(new long[]{entry[0], original.cursor() + 1},
                        session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
            }
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void combinesExecutedScanAndDirectSamplesWhileKeepingFinalCarryCutsSeparate(boolean sameFirst) throws Exception {
        var batch = Shape.of(2);
        var rows = Shape.of(2, 2);
        var dtype = OnnxTensor.FLOAT64;
        var body = GraphProto.newBuilder().setName("recurrent_draw")
                .addInput(valueInfo("carry", dtype.descriptor(SCALAR))).addInput(valueInfo("item", dtype.descriptor(SCALAR)))
                .addNode(uniform("draw", 19f))
                .addNode(node("Mul", "square", "item", "item"))
                .addNode(node("Mul", "increment", "square", "draw"))
                .addNode(node("Add", "doubled", "carry", "carry"))
                .addNode(node("Add", "next", "doubled", "increment"))
                .addNode(node("Identity", "emission", "next"))
                .addOutput(valueInfo("next", dtype.descriptor(SCALAR))).addOutput(valueInfo("emission", dtype.descriptor(SCALAR)));
        var graph = GraphProto.newBuilder().setName("mixed_scan8_residuals")
                .addInput(valueInfo("lengths", LONG.descriptor(batch))).addInput(valueInfo("point_lengths", LONG.descriptor(batch)))
                .addInput(valueInfo("initial", dtype.descriptor(batch))).addInput(valueInfo("point_final", dtype.descriptor(batch)))
                .addInput(valueInfo("data", dtype.descriptor(rows))).addInput(valueInfo("point", dtype.descriptor(rows)))
                .addNode(node("Scan", "final", "lengths", "initial", "data").addOutput("history")
                        .addAttribute(integer("num_scan_inputs", 1))
                        .addAttribute(AttributeProto.newBuilder().setName("directions").setType(AttributeType.INTS).addInts(1))
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(body)))
                .addNode(uniform("outside", 23f))
                .addNode(node("ReduceSum", "history_sum", "history").addAttribute(integer("keepdims", 0)))
                .addNode(node("ReduceSum", "final_sum", "final").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "scaled", "history_sum", "outside")).addNode(node("Add", "loss", "scaled", "final_sum"))
                .addOutput(valueInfo("dx", dtype.descriptor(rows))).addOutput(valueInfo("dp", dtype.descriptor(rows)))
                .addOutput(valueInfo("df", dtype.descriptor(batch))).addOutput(valueInfo("outside", dtype.descriptor(SCALAR)));
        var same = node("Gradient", "dx", "data", "lengths", "initial").setDomain(TRAINING)
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(ByteString.copyFromUtf8("loss")))
                .addAttribute(strings("xs", "data")).addAttribute(strings("zs", "lengths", "initial"));
        var alternate = node("Gradient", "dp", "point", "point_final", "point_lengths", "initial").setDomain(TRAINING)
                .addOutput("df")
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(ByteString.copyFromUtf8("loss")))
                .addAttribute(strings("xs", "data", "final")).addAttribute(strings("zs", "lengths", "initial"));
        graph.addNode(sameFirst ? same : alternate).addNode(sameFirst ? alternate : same);
        var model = readStochastic(graph);
        assertNoDrawsBetween(model, sameFirst ? "outside" : "dp", "dx");
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var entry = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var result = session.run(List.of(HostValue.longs(batch, 0, 2), HostValue.longs(batch, 1, 0),
                    HostValue.doubles(batch, 2, 3), HostValue.doubles(batch, 23, 29),
                    HostValue.doubles(rows, 5, 7, 11, 13), HostValue.doubles(rows, 17, 19, 23, 29)));
            long start = entry[1];
            double first = sample(19f, start), second = sample(19f, start + 1), outside = sample(23f, start + 2);
            // Row 1 visits data[3] before data[2]. The first emission also contributes
            // twice to the second emission and to the public final carry.
            assertArrayEquals(new double[]{0, 0, 22 * second * (outside + 1), 26 * first * (3 * outside + 2)},
                    result.get(0).toDoubleArray(), 1e-12, backend);
            // At the replacement point only row 0 visits a sample. Its internal
            // carry is not the independent final input, and outside draws one step earlier.
            assertArrayEquals(new double[]{34 * first * sample(23f, start + 1), 0, 0, 0},
                    result.get(1).toDoubleArray(), 1e-12, backend);
            assertArrayEquals(new double[]{1, 1}, result.get(2).toDoubleArray(), 0, backend);
            assertArrayEquals(new double[]{outside}, result.get(3).toDoubleArray(), 0, backend);
            assertArrayEquals(new long[]{entry[0], start + 3},
                    session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    @Test void fixesAnExplicitNumericSampleAndRecordsRowsWithPartiallyAnnotatedFormals() throws Exception {
        var batch = Shape.of(1);
        var carries = Shape.of(1, 4);
        var rows = Shape.of(1, 2, 4);
        var dtype = OnnxTensor.FLOAT64;
        var body = GraphProto.newBuilder().setName("partially_annotated_step").setDocString("Fixed-width sample rows")
                .addInput(valueInfo("carry", dtype.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()))))
                .addInput(valueInfo("item", dtype.descriptor(Shape.ofDimensions(new DynamicDimension("member")))))
                .addNode(node("RandomUniformLike", "draw", "item").addAttribute(seed(19f)))
                .addNode(node("Mul", "increment", "item", "draw"))
                .addNode(node("Add", "next", "carry", "increment"))
                .addOutput(ValueInfoProto.newBuilder().setName("next"));
        var graph = GraphProto.newBuilder().setName("scan8_explicit_sample_cut")
                .addInput(valueInfo("lengths", LONG.descriptor(batch)))
                .addInput(valueInfo("initial", dtype.descriptor(carries)))
                .addInput(valueInfo("data", dtype.descriptor(rows)))
                .addNode(node("Scan", "final", "lengths", "initial", "data")
                        .addAttribute(integer("num_scan_inputs", 1))
                        .addAttribute(AttributeProto.newBuilder().setName("directions").setType(AttributeType.INTS).addInts(1))
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(body)))
                .addNode(uniform("outside", 23f))
                .addNode(node("ReduceSum", "final_sum", "final").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "loss", "final_sum", "outside"))
                .addNode(fixedSampleGradient("dx", "loss", "data", "lengths"))
                .addOutput(valueInfo("loss", dtype.descriptor(SCALAR))).addOutput(valueInfo("dx", dtype.descriptor(rows)))
                .addOutput(valueInfo("outside", dtype.descriptor(SCALAR)));
        var model = readStochastic(graph);
        assertNoDrawsBetween(model, "outside", "dx");
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var entry = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var values = new double[]{1, 2, 3, 4, 5, 6, 7, 8};
            var result = session.run(List.of(HostValue.longs(batch, 2), HostValue.doubles(carries, 1, 2, 3, 4),
                    HostValue.doubles(rows, values)));
            var outside = sample(23f, entry[1] + 8);
            var derivative = new double[8];
            double finalSum = 10;
            for (int step = 0; step < 2; step++) for (int lane = 0; lane < 4; lane++) {
                int source = 4 * (1 - step) + lane;
                var gain = sample(19f, entry[1] + step * 4 + lane);
                derivative[source] = gain * outside;
                finalSum += values[source] * gain;
            }
            assertArrayEquals(new double[]{finalSum * outside}, result.getFirst().toDoubleArray(), 1e-12, backend);
            assertArrayEquals(derivative, result.get(1).toDoubleArray(), 1e-12, backend);
            assertArrayEquals(new double[]{outside}, result.getLast().toDoubleArray(), 0, backend);
            assertArrayEquals(new long[]{entry[0], entry[1] + 9},
                    session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    @Test void replacementKeepsTheFixedSampleValueButThreadsItsLocalSuccessor() throws Exception {
        var batch = Shape.of(1);
        var rows = Shape.of(1, 2);
        var dtype = OnnxTensor.FLOAT64;
        var body = GraphProto.newBuilder().setName("replacement_step")
                .addInput(valueInfo("carry", dtype.descriptor(SCALAR))).addInput(valueInfo("item", dtype.descriptor(SCALAR)))
                .addNode(uniform("draw", 19f))
                .addNode(node("Mul", "square", "item", "item"))
                .addNode(node("Mul", "increment", "square", "draw"))
                .addNode(node("Add", "next", "carry", "increment")).addOutput(valueInfo("next", dtype.descriptor(SCALAR)));
        var graph = GraphProto.newBuilder().setName("scan8_replacement_sample_cut")
                .addInput(valueInfo("lengths", LONG.descriptor(batch))).addInput(valueInfo("point_lengths", LONG.descriptor(batch)))
                .addInput(valueInfo("initial", dtype.descriptor(batch)))
                .addInput(valueInfo("data", dtype.descriptor(rows))).addInput(valueInfo("point", dtype.descriptor(rows)))
                .addNode(node("Scan", "final", "lengths", "initial", "data")
                        .addAttribute(integer("num_scan_inputs", 1))
                        .addAttribute(AttributeProto.newBuilder().setName("directions").setType(AttributeType.INTS).addInts(1))
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(body)))
                .addNode(uniform("outside", 23f))
                .addNode(node("ReduceSum", "final_sum", "final").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "loss", "final_sum", "outside"))
                .addNode(uniform("following", 29f))
                .addNode(node("Mul", "extended_loss", "loss", "following"))
                .addNode(fixedSampleGradient("dp", "loss", "point", "point_lengths"))
                .addNode(fixedSampleGradient("dq", "extended_loss", "point", "point_lengths"))
                .addOutput(valueInfo("dp", dtype.descriptor(rows))).addOutput(valueInfo("dq", dtype.descriptor(rows)))
                .addOutput(valueInfo("outside", dtype.descriptor(SCALAR))).addOutput(valueInfo("following", dtype.descriptor(SCALAR)));
        var model = readStochastic(graph);
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var entry = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var inputs = new ArrayList<>(List.of(HostValue.longs(batch, 2), HostValue.longs(batch, 1),
                    HostValue.doubles(batch, 3), HostValue.doubles(rows, 5, 7), HostValue.doubles(rows, 11, 13)));
            var result = session.run(inputs);
            long start = entry[1];
            // The alternate Scan uses one draw, but the fixed coordinate uses the
            // actual outside sample, produced after both forward Scan draws.
            double fixed = sample(23f, start + 2);
            double derivative = 22 * sample(19f, start) * fixed;
            assertArrayEquals(new double[]{derivative, 0}, result.get(0).toDoubleArray(), 1e-12, backend);
            // The later effect starts after the alternate Scan and the scalar
            // draw at the cut, not after just the Scan nor from the forward cursor.
            assertArrayEquals(new double[]{derivative * sample(29f, start + 2), 0}, result.get(1).toDoubleArray(), 1e-12, backend);
            assertArrayEquals(new double[]{fixed}, result.get(2).toDoubleArray(), 0, backend);
            assertArrayEquals(new double[]{sample(29f, start + 3)}, result.get(3).toDoubleArray(), 0, backend);
            long[] committed = {entry[0], start + 4};
            assertArrayEquals(committed, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);

            inputs.set(1, HostValue.longs(batch, 3));
            assertThrows(IllegalArgumentException.class, () -> session.run(inputs), backend);
            assertArrayEquals(committed, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    @Test void anIndependentPublicSampleHistoryDoesNotFeedThePrivateRecurrence() throws Exception {
        var batch = Shape.of(1);
        var rows = Shape.of(1, 1);
        var dtype = OnnxTensor.FLOAT64;
        var body = GraphProto.newBuilder().setName("publish_first_sample").setDocString("Record both recurrence samples")
                .addInput(valueInfo("carry", dtype.descriptor(SCALAR))).addInput(valueInfo("item", dtype.descriptor(SCALAR)))
                .addNode(uniform("first", 19f)).addNode(uniform("second", 23f))
                .addNode(node("Add", "partial", "carry", "first"))
                .addNode(node("Add", "next", "partial", "second"))
                .addOutput(valueInfo("next", dtype.descriptor(SCALAR))).addOutput(valueInfo("first", dtype.descriptor(SCALAR)));
        var graph = GraphProto.newBuilder().setName("scan8_public_sample_coordinate")
                .addInput(valueInfo("lengths", LONG.descriptor(batch))).addInput(valueInfo("initial", dtype.descriptor(batch)))
                .addInput(valueInfo("steps", dtype.descriptor(rows)))
                .addNode(node("Scan", "final", "lengths", "initial", "steps").addOutput("history")
                        .addAttribute(integer("num_scan_inputs", 1))
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(body)))
                .addNode(node("ReduceSum", "final_sum", "final").addAttribute(integer("keepdims", 0)))
                .addNode(node("ReduceSum", "history_sum", "history").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "loss", "final_sum", "history_sum"))
                .addNode(node("Gradient", "d_history", "history", "lengths", "initial", "steps").setDomain(TRAINING)
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("loss")))
                        .addAttribute(strings("xs", "history")).addAttribute(strings("zs", "lengths", "initial", "steps")))
                .addOutput(valueInfo("loss", dtype.descriptor(SCALAR))).addOutput(valueInfo("history", dtype.descriptor(rows)))
                .addOutput(valueInfo("d_history", dtype.descriptor(rows)));
        var model = readStochastic(graph);
        assertNoDrawsBetween(model, "final", "d_history");
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var entry = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var result = session.run(List.of(HostValue.longs(batch, 1), HostValue.doubles(batch, 3), HostValue.doubles(rows, 5)));
            double first = sample(19f, entry[1]), second = sample(23f, entry[1] + 1);
            assertArrayEquals(new double[]{((3 + first) + second) + first}, result.getFirst().toDoubleArray(), 1e-12, backend);
            assertArrayEquals(new double[]{first}, result.get(1).toDoubleArray(), 0, backend);
            assertArrayEquals(new double[]{1}, result.getLast().toDoubleArray(), 0, backend);
            assertArrayEquals(new long[]{entry[0], entry[1] + 2},
                    session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    private static NodeProto.Builder fixedSampleGradient(String output, String loss, String data, String lengths) {
        return node("Gradient", output, data, lengths, "initial", "outside").setDomain(TRAINING)
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(ByteString.copyFromUtf8(loss)))
                .addAttribute(strings("xs", "data")).addAttribute(strings("zs", "lengths", "initial", "outside"));
    }

    @Test void rejectsAnExplicitScan8FormalInconsistentWithItsOuterStream() throws Exception {
        var graph = graph();
        scanBody(graph).setDocString("Legacy scalar recurrence").setInput(1, valueInfo("sample", FLOAT.descriptor(Shape.of(2))));
        var source = directory.resolve("bad-scan-8.onnx");
        writeScan8(source, graph);
        var failure = assertThrows(IOException.class, () -> Onnx.read(source));
        assertTrue(failure.getMessage().contains("Scan-8 body input annotation differs for sample"), failure::getMessage);
    }

    private ModelArtifact readStochastic(GraphProto.Builder graph) throws Exception {
        var source = directory.resolve("stochastic-scan-8.onnx");
        writeScan8(source, graph);
        OnnxConformance.checkPortableRoundTrip(source, source);
        var saved = directory.resolve("stochastic-scan-8.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        return Artifacts.load(saved);
    }

    private static void writeScan8(Path source, GraphProto.Builder graph) throws IOException {
        writeScan8(source, graph, 4);
    }

    private static void writeScan8(Path source, GraphProto.Builder graph, int ir) throws IOException {
        Files.write(source, ModelProto.newBuilder().setIrVersion(ir).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(8))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
    }

    private static GraphProto.Builder scanBody(GraphProto.Builder graph) {
        return graph.getNodeBuilder(0).getAttributeBuilderList().stream().filter(attribute -> attribute.getName().equals("body"))
                .findFirst().orElseThrow().getGBuilder();
    }

    private static void assertNoDrawsBetween(ModelArtifact model, String forward, String derivative) {
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        boolean readingAdjoint = false;
        for (var step : steps) {
            if (readingAdjoint) assertFalse(draws(step), "same-point derivative must consume the executed samples");
            if (step.outputs().stream().anyMatch(port -> port.name().equals(derivative))) {
                assertTrue(readingAdjoint, () -> "Expected " + forward + " before " + derivative);
                return;
            }
            if (step.outputs().stream().anyMatch(port -> port.name().equals(forward))) readingAdjoint = true;
        }
        throw new AssertionError("Missing derivative " + derivative);
    }

    private record Prefixes(int time, long[] original, long[] replacement) {}
    private record Expected(double[] carry, double[] history, double[] gradient, long cursor) {}

    private static Expected expected(double[] initial, double[] values, double[] weights, int time, long[] lengths, long cursor) {
        var carry = initial.clone();
        var history = new double[values.length];
        var gradient = new double[values.length];
        for (int row = 0; row < lengths.length; row++) for (int at = 0; at < lengths[row]; at++) {
            int traversed = row * time + at;
            int source = row * time + (int) lengths[row] - 1 - at;
            var gain = sample(19f, cursor++) * weights[traversed];
            var value = values[source];
            gradient[source] = 2 * value * gain;
            history[traversed] = gain * (value * value);
            carry[row] += history[traversed];
        }
        return new Expected(carry, history, gradient, cursor);
    }

    private static double sample(float seed, long cursor) {
        return (splitmix(Integer.toUnsignedLong(Float.floatToRawIntBits(seed)), cursor) >>> 11) * 0x1p-53;
    }

    private static NodeProto.Builder uniform(String output, float seed) {
        return node("RandomUniform", output).addAttribute(integer("dtype", OnnxTensor.FLOAT64.number))
                .addAttribute(AttributeProto.newBuilder().setName("shape").setType(AttributeType.INTS))
                .addAttribute(seed(seed));
    }

    private static AttributeProto.Builder seed(float seed) {
        return AttributeProto.newBuilder().setName("seed").setType(AttributeType.FLOAT).setF(seed);
    }

    private static NodeProto.Builder gradient(String output, String data, String lengths) {
        return node("Gradient", output, data, lengths, "initial", "weights").setDomain(TRAINING)
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(ByteString.copyFromUtf8("loss")))
                .addAttribute(strings("xs", "data")).addAttribute(strings("zs", "lengths", "initial", "weights"));
    }

    private static boolean draws(StructuredGraph.Step step) {
        return switch (step) {
            case StructuredGraph.Annotated annotated -> draws(annotated.operation());
            case StructuredGraph.Kernel kernel -> draws(kernel.graph().graph().graph());
            case StructuredGraph.Scan scan -> scan.body().steps().stream().anyMatch(OnnxScan8GradientTest::draws);
            default -> false;
        };
    }

    private static boolean draws(Graph graph) {
        var pending = new ArrayDeque<Graph>();
        pending.add(graph);
        while (!pending.isEmpty()) for (var node : pending.removeLast().nodes()) {
            switch (node.operation()) {
                case GraphOperation.Primitive primitive when primitive.operation() instanceof StructuredOperation.RandomDraw -> { return true; }
                case GraphOperation.Scan scan -> pending.add(scan.body().graph());
                case GraphOperation.RuntimeLoop loop -> pending.add(loop.body().graph());
                case GraphOperation.RuntimeIf branch -> { pending.add(branch.whenTrue().graph()); pending.add(branch.whenFalse().graph()); }
                case GraphOperation.If branch -> { pending.add(branch.whenTrue().graph()); pending.add(branch.whenFalse().graph()); }
                default -> { }
            }
        }
        return false;
    }

    private static GraphProto.Builder graph() {
        var body = GraphProto.newBuilder().setName("step")
                .addInput(valueInfo("state", FLOAT.descriptor(SCALAR)))
                .addInput(valueInfo("sample", FLOAT.descriptor(SCALAR)))
                .addInput(valueInfo("id", LONG.descriptor(SCALAR)))
                .addNode(node("Gather", "selected", "divisors", "id"))
                .addNode(node("Cast", "denominator", "selected").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Div", "scaled", "sample", "denominator"))
                .addNode(node("Add", "doubled", "state", "state"))
                .addNode(node("Add", "next", "doubled", "scaled"))
                .addNode(node("Identity", "emit", "next"))
                .addOutput(valueInfo("next", FLOAT.descriptor(SCALAR)))
                .addOutput(valueInfo("emit", FLOAT.descriptor(SCALAR)));
        return GraphProto.newBuilder().setName("legacy_scan_gradient")
                .addInput(valueInfo("lengths", LONG.descriptor(BATCH)))
                .addInput(valueInfo("initial", FLOAT.descriptor(BATCH)))
                .addInput(valueInfo("samples", FLOAT.descriptor(ROWS)))
                .addInput(valueInfo("ids", LONG.descriptor(ROWS)))
                .addInitializer(tensor("divisors", LONG, Shape.of(2)).addInt64Data(1).addInt64Data(2))
                .addNode(node("Scan", "final", "lengths", "initial", "samples", "ids").addOutput("history")
                        .addAttribute(integer("num_scan_inputs", 2))
                        .addAttribute(AttributeProto.newBuilder().setName("directions").setType(AttributeType.INTS)
                                .addInts(1).addInts(0))
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(body)))
                .addNode(node("ReduceSum", "final_sum", "final").addAttribute(integer("keepdims", 0)))
                .addNode(node("ReduceSum", "history_sum", "history").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "loss", "final_sum", "history_sum"))
                .addNode(NodeProto.newBuilder().setDomain(TRAINING).setOpType("Gradient")
                        .addAllInput(List.of("initial", "samples", "lengths", "ids"))
                        .addAllOutput(List.of("d_initial", "d_samples"))
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("loss")))
                        .addAttribute(strings("xs", "initial", "samples")).addAttribute(strings("zs", "lengths", "ids")))
                .addOutput(valueInfo("loss", FLOAT.descriptor(SCALAR)))
                .addOutput(valueInfo("d_initial", FLOAT.descriptor(BATCH)))
                .addOutput(valueInfo("d_samples", FLOAT.descriptor(ROWS)));
    }

    private static AttributeProto.Builder strings(String name, String... values) {
        var attribute = AttributeProto.newBuilder().setName(name).setType(AttributeType.STRINGS);
        for (var value : values) attribute.addStrings(ByteString.copyFromUtf8(value));
        return attribute;
    }
}
