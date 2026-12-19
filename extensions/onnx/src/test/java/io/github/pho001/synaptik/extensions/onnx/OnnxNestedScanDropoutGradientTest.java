package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static io.github.pho001.synaptik.extensions.onnx.OnnxScanDropoutGradientTest.draws;
import static io.github.pho001.synaptik.extensions.onnx.OnnxStructuredGradientTest.splitmix;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxNestedScanDropoutGradientTest {
    private static final String TRAINING = "ai.onnx.preview.training";
    private static final OnnxTensor FLOAT = OnnxTensor.FLOAT32;
    private static final Shape SCALAR = Shape.scalar();
    private static final Shape LANES = Shape.of(2);
    private static final Shape CHUNK = Shape.of(2, 3);
    private static final Shape STREAM = Shape.ofDimensions(new StaticDimension(2), OnnxValueTypes.unknown(), new StaticDimension(3));
    private static final long SEED = 71;
    @TempDir Path directory;

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void usesTheInnerScanMasksAtEveryExecutedOuterStep(boolean outerLoop) throws Exception {
        var wire = directory.resolve("nested-scan.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph(outerLoop))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        var model = Onnx.read(wire);
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        var derivative = steps.stream().filter(StructuredGraph.Kernel.class::isInstance).map(StructuredGraph.Kernel.class::cast)
                .filter(kernel -> kernel.outputs().stream().anyMatch(port -> port.name().equals("dx"))).findFirst().orElseThrow();
        assertFalse(derivative.graph().schema().entries().stream().anyMatch(entry -> entry.role() == StateRole.RNG));
        var forward = steps.stream().map(step -> step instanceof StructuredGraph.Annotated annotated ? annotated.operation() : step)
                .filter(step -> step.outputs().getFirst().name().equals("final_sum")).findFirst().orElseThrow();
        assertEquals(3, forward.outputs().size(), "do not retain a tape for the noise-only output");

        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            for (int time : List.of(3, 1, 0)) {
                var shape = Shape.of(2, time, 3);
                var data = new float[6 * time];
                for (int i = 0; i < data.length; i++) data[i] = i % 2 == 0 ? i + 1 : -i - 1;
                boolean active = time != 1;
                var inputs = new ArrayList<>(List.of(HostValue.floats(shape, data), HostValue.floats(SCALAR, .5f),
                        HostValue.copyOf(OnnxTensor.BOOL.descriptor(SCALAR), new byte[]{(byte) (active ? 1 : 0)})));
                if (outerLoop) inputs.add(HostValue.longs(SCALAR, time));
                var before = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                var expected = expected(data, time, active, outerLoop, before[1]);
                var values = session.run(inputs);
                assertArrayEquals(expected.sum(), values.get(0).toFloatArray(), backend);
                assertEquals(outerLoop ? Shape.of(time, 2, 3) : shape, values.get(1).descriptor().shape(), backend);
                assertArrayEquals(expected.noise(), values.get(1).toFloatArray(), 0f, backend);
                assertEquals(shape, values.get(2).descriptor().shape(), backend);
                assertArrayEquals(expected.gradient(), values.get(2).toFloatArray(), 0f, backend);
                assertArrayEquals(new long[]{before[0], expected.cursor()},
                        session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
            }
        }
    }

    @ParameterizedTest
    @CsvSource({"false, true", "true, true", "false, false", "true, false"})
    void carryOnlyInnerScanKeepsItsActualExtent(boolean variable, boolean outerLoop) throws Exception {
        var inner = GraphProto.newBuilder().setName("captured_stream").setDocString("Observe a nested carry-only Scan")
                .addInput(valueInfo("running", FLOAT.descriptor(SCALAR))).addInput(valueInfo("row", FLOAT.descriptor(SCALAR)))
                .addNode(dropout("kept")).addNode(node("Add", "next", "running", "kept"))
                .addOutput(valueInfo("next", FLOAT.descriptor(SCALAR)));
        var extent = OnnxTensor.INT64.descriptor(SCALAR);
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var outer = GraphProto.newBuilder().setName("outer_region");
        if (outerLoop) outer.addInput(valueInfo("iteration", extent)).addInput(valueInfo("continue", flag))
                .addOutput(valueInfo("continue", flag));
        outer.addInput(valueInfo("sum", FLOAT.descriptor(SCALAR)));
        if (!outerLoop) outer.addInput(valueInfo("iteration", extent));
        if (variable) outer.addInitializer(tensor("start", OnnxTensor.INT64, Shape.of(1)).addInt64Data(0))
                .addNode(node("Unsqueeze", "end", "iteration", "start"))
                .addNode(node("Slice", "prefix", "x", "start", "end"));
        outer.addNode(node("Scan", "chunk_sum", "sum", variable ? "prefix" : "x").addAttribute(integer("num_scan_inputs", 1))
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(inner)))
                .addOutput(valueInfo("chunk_sum", FLOAT.descriptor(SCALAR)));
        var declared = variable ? Shape.ofDimensions(OnnxValueTypes.unknown()) : Shape.of(3);
        var graph = GraphProto.newBuilder().setName("captured_scan")
                .addInput(valueInfo("x", FLOAT.descriptor(declared))).addInput(valueInfo("ratio", FLOAT.descriptor(SCALAR)))
                .addInput(valueInfo("training", flag))
                .addInitializer(tensor("zero", FLOAT, SCALAR).addFloatData(0));
        var body = AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(outer);
        if (outerLoop) graph.addInput(valueInfo("steps", extent)).addNode(node("Loop", "final_sum", "steps", "", "zero").addAttribute(body));
        else graph.addInput(valueInfo("prefixes", OnnxTensor.INT64.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()))))
                .addNode(node("Scan", "final_sum", "zero", "prefixes").addAttribute(integer("num_scan_inputs", 1))
                        .addAttribute(axis("scan_input_directions", 1)).addAttribute(body));
        graph.addNode(outerLoop ? gradient("final_sum") : gradient("final_sum", "prefixes"))
                .addOutput(valueInfo("final_sum", FLOAT.descriptor(SCALAR))).addOutput(valueInfo("dx", FLOAT.descriptor(declared)));
        var wire = directory.resolve("captured-scan.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        OnnxConformance.checkPortableRoundTrip(wire, wire);
        var nativeFile = directory.resolve("captured-scan.synmodel");
        Artifacts.save(nativeFile, Onnx.read(wire));
        var model = Artifacts.load(nativeFile);
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        var operation = steps.stream().filter(step -> step.outputs().getFirst().name().equals("final_sum")).findFirst().orElseThrow();
        var forward = operation instanceof StructuredGraph.Annotated annotated ? annotated.operation() : operation;
        assertEquals(2, forward.outputs().size(), "the carry-only region needs a private history, not a local stochastic replay");
        var history = forward.outputs().getLast().type();
        if (variable) assertInstanceOf(ValueType.Sequence.class, history);
        else {
            var stacked = assertInstanceOf(ValueType.Tensor.class, history).descriptor().shape();
            assertEquals(2, stacked.rank());
            assertEquals(new StaticDimension(3), stacked.dimension(1), "the captured fixed extent must keep the inner history rectangular");
        }
        assertFalse(draws(steps, "dx"), "the derivative must reuse every executed inner prefix");
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        var data = new float[]{2, 3, 5};
        long[] prefixes = outerLoop ? variable ? new long[]{0, 1, 2, 3} : new long[]{3, 3} : new long[]{3, 0, 2, 1};
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var cursor = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var expected = new float[data.length];
            float sum = 0;
            for (int step = 0; step < prefixes.length; step++) {
                long width = variable ? prefixes[outerLoop ? step : prefixes.length - step - 1] : data.length;
                for (int i = 0; i < width; i++) {
                    if (splitmix(SEED, cursor[1]++) >= 0) continue;
                    expected[i] += 2;
                    sum += 2 * data[i];
                }
            }
            var points = outerLoop ? HostValue.longs(SCALAR, prefixes.length) : HostValue.longs(Shape.of(prefixes.length), prefixes);
            var results = session.run(List.of(HostValue.floats(Shape.of(data.length), data), HostValue.floats(SCALAR, .5f),
                    HostValue.copyOf(flag, new byte[]{1}), points));
            assertArrayEquals(new float[]{sum}, results.getFirst().toFloatArray(), backend);
            assertArrayEquals(expected, results.getLast().toFloatArray(), backend);
            assertArrayEquals(cursor, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    @ParameterizedTest
    @CsvSource({"xla, false, false, false", "iree, false, false, false",
            "xla, true, false, false", "iree, true, false, false", "xla, true, true, false", "iree, true, true, false",
            "xla, false, false, true", "iree, false, false, true", "xla, true, true, true", "iree, true, true, true"})
    void samePointReadsNestedRegionsWithVariableTripsAndVariableMasks(String backend, boolean outerLoop, boolean conditional,
                                                                      boolean innerLoop) throws Exception {
        var index = OnnxTensor.INT64.descriptor(SCALAR);
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var scalar = FLOAT.descriptor(SCALAR);
        var data = FLOAT.descriptor(Shape.of(4));
        var prefixes = OnnxTensor.INT64.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()));
        var inner = GraphProto.newBuilder().setName("ragged_masks");
        String rowIndex = "row_index";
        if (innerLoop) {
            rowIndex = "reverse_index";
            inner.addInput(valueInfo("row_index", index)).addInput(valueInfo("inner_active", flag))
                    .addOutput(valueInfo("inner_active", flag))
                    .addInitializer(tensor("one", OnnxTensor.INT64, SCALAR).addInt64Data(1))
                    .addNode(node("Sub", "last_index", "width_count", "one"))
                    .addNode(node("Sub", rowIndex, "last_index", "row_index"));
        }
        inner.addInput(valueInfo("carry", scalar));
        if (!innerLoop) inner.addInput(valueInfo("row_index", index));
        inner.addNode(node("SequenceAt", "width", "width_rows", rowIndex))
                .addNode(node("Unsqueeze", "row_end", "width", "start"))
                .addNode(node("Slice", "row", "x", "start", "row_end"))
                .addNode(dropout("kept"))
                .addNode(node("ReduceSum", "sum_kept", "kept").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "next", "carry", "sum_kept"))
                .addOutput(valueInfo("next", scalar));
        var outer = GraphProto.newBuilder().setName("variable_inner_trips");
        if (outerLoop) outer.addInput(valueInfo("step", index)).addInput(valueInfo("active", flag)).addOutput(valueInfo("active", flag));
        outer.addInput(valueInfo("total", scalar));
        if (outerLoop) outer.addNode(node("Gather", "width_count", "prefixes", "step"));
        else outer.addInput(valueInfo("width_count", index));
        var route = conditional ? GraphProto.newBuilder().setName("active_prefix") : outer;
        var innerBody = AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(inner);
        if (innerLoop) route.addNode(node("Loop", "prefix_total", "width_count", "", "total").addAttribute(innerBody));
        else route.addNode(node("Unsqueeze", "prefix_end", "width_count", "start"))
                .addNode(node("Slice", "inner_indices", "row_indices", "start", "prefix_end"))
                .addNode(node("Scan", "prefix_total", "total", "inner_indices").addAttribute(integer("num_scan_inputs", 1))
                        .addAttribute(axis("scan_input_directions", 1)).addAttribute(innerBody));
        route.addOutput(valueInfo("prefix_total", scalar));
        if (conditional) {
            var skipped = GraphProto.newBuilder().setName("skipped_prefix").addNode(node("Identity", "unchanged", "total"))
                    .addOutput(valueInfo("unchanged", scalar));
            outer.addInitializer(tensor("skip_step", OnnxTensor.INT64, SCALAR).addInt64Data(1))
                    .addNode(node("Equal", "skip", "step", "skip_step"))
                    .addNode(node("If", "next_total", "skip")
                            .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(skipped))
                            .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(route)))
                    .addOutput(valueInfo("next_total", scalar));
        }
        var graph = GraphProto.newBuilder().setName("nested_variable_masks")
                .addInput(valueInfo("x", data)).addInput(valueInfo("ratio", scalar)).addInput(valueInfo("training", flag))
                .addInput(valueInfo("prefixes", prefixes)).addInput(valueInfo("widths", OnnxTensor.INT64.descriptor(Shape.of(3))))
                .addInitializer(tensor("start", OnnxTensor.INT64, Shape.of(1)).addInt64Data(0))
                .addInitializer(tensor("row_indices", OnnxTensor.INT64, Shape.of(3)).addAllInt64Data(List.of(0L, 1L, 2L)))
                .addInitializer(tensor("zero", FLOAT, SCALAR).addFloatData(0))
                .addNode(node("SplitToSequence", "width_rows", "widths").addAttribute(integer("keepdims", 0)));
        var body = AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(outer);
        if (outerLoop) graph.addNode(node("Size", "steps", "prefixes"))
                .addNode(node("Loop", "loss", "steps", "", "zero").addAttribute(body));
        else graph.addNode(node("Scan", "loss", "zero", "prefixes").addAttribute(integer("num_scan_inputs", 1))
                .addAttribute(axis("scan_input_directions", 1)).addAttribute(body));
        graph.addNode(gradient("loss", "prefixes", "widths"))
                .addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("dx", data));
        boolean replace = !innerLoop && !conditional;
        if (replace) graph.addInput(valueInfo("replacement_prefixes", prefixes))
                .addNode(gradient("loss", "prefixes", "widths").setOutput(0, "dp").setInput(3, "replacement_prefixes"))
                .addOutput(valueInfo("dp", data));
        var source = directory.resolve("nested-varying-masks.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        OnnxConformance.checkPortableRoundTrip(source, source);
        var saved = directory.resolve("nested-varying-masks.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var model = Artifacts.load(saved);
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        var forward = steps.stream().filter(step -> step.outputs().getFirst().name().equals("loss")).findFirst().orElseThrow();
        var tape = forward.outputs().stream().map(StructuredGraph.Port::type).filter(ValueType.Sequence.class::isInstance)
                .map(ValueType.Sequence.class::cast).findFirst().orElseThrow();
        assertInstanceOf(ValueType.Sequence.class, tape.element());
        assertFalse(draws(steps, "dx"), "same-point derivative must read each captured variable prefix");
        if (replace) assertTrue(draws(steps, "dp"), "replacement prefixes need independent draws");
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        var values = new float[]{2, 3, 5, 7};
        var input = HostValue.floats(Shape.of(values.length), values);
        var ratio = HostValue.floats(SCALAR, .5f);
        var training = HostValue.copyOf(flag, new byte[]{1});
        var widths = HostValue.longs(Shape.of(3), 2, 0, 4);
        var visited = conditional ? new long[]{3, 2, 1, 0} : new long[]{3, 0, 2, 1};
        var empty = new long[0];
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var run = Execution.on(runtime).load(model).compileInference()) {
            for (long[][] pair : List.of(new long[][]{visited, new long[]{1, 3}}, new long[][]{empty, new long[]{2, 3}},
                    new long[][]{visited, empty})) {
                if (!replace && pair[1] == empty) continue;
                var point = pair[0];
                var replacement = pair[1];
                var old = run.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                var arguments = new ArrayList<>(List.of(input, ratio, training, HostValue.longs(Shape.of(point.length), point), widths));
                if (replace) arguments.add(HostValue.longs(Shape.of(replacement.length), replacement));
                var actual = run.run(arguments);
                var exact = masksForPrefixes(point, outerLoop, conditional, old[1]);
                float loss = 0;
                for (int i = 0; i < values.length; i++) loss += exact.gain()[i] * values[i];
                assertArrayEquals(new float[]{loss}, actual.getFirst().toFloatArray());
                assertArrayEquals(exact.gain(), actual.get(1).toFloatArray());
                if (replace) assertArrayEquals(masksForPrefixes(replacement, outerLoop, false, old[1]).gain(), actual.getLast().toFloatArray());
                assertArrayEquals(new long[]{old[0], exact.cursor()}, run.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            }
        }
    }

    private record PrefixMasks(float[] gain, long cursor) {}

    private static PrefixMasks masksForPrefixes(long[] prefixes, boolean outerLoop, boolean conditional, long cursor) {
        var widths = new int[]{2, 0, 4};
        var gain = new float[4];
        for (int visit = 0; visit < prefixes.length; visit++) {
            if (conditional && visit == 1) continue;
            int prefix = (int) prefixes[outerLoop ? visit : prefixes.length - visit - 1];
            for (int row = prefix - 1; row >= 0; row--)
                for (int lane = 0; lane < widths[row]; lane++)
                    if (splitmix(SEED, cursor++) < 0) gain[lane] += 2;
        }
        return new PrefixMasks(gain, cursor);
    }

    private static GraphProto.Builder graph(boolean outerLoop) {
        var inner = GraphProto.newBuilder().setName("sample").setDocString("Record draws in inner traversal order")
                .addInput(valueInfo("running", FLOAT.descriptor(LANES))).addInput(valueInfo("row", FLOAT.descriptor(LANES)))
                .addNode(dropout("kept")).addNode(dropout("noise_row"))
                .addNode(node("Add", "next_sum", "running", "kept"))
                .addOutput(valueInfo("next_sum", FLOAT.descriptor(LANES))).addOutput(valueInfo("noise_row", FLOAT.descriptor(LANES)));
        var outer = GraphProto.newBuilder().setName("chunk");
        if (outerLoop) {
            outer.addInput(valueInfo("iteration", OnnxTensor.INT64.descriptor(SCALAR)))
                    .addInput(valueInfo("continue", OnnxTensor.BOOL.descriptor(SCALAR)))
                    .addOutput(valueInfo("continue", OnnxTensor.BOOL.descriptor(SCALAR)));
        }
        outer.addInput(valueInfo("sum", FLOAT.descriptor(LANES)));
        if (outerLoop) outer.addNode(node("Gather", "chunk", "x", "iteration").addAttribute(integer("axis", 1)));
        else outer.addInput(valueInfo("chunk", FLOAT.descriptor(CHUNK)));
        outer.addNode(scan("chunk_sum", "noise_chunk", "sum", "chunk", inner, 1))
                .addOutput(valueInfo("chunk_sum", FLOAT.descriptor(LANES))).addOutput(valueInfo("noise_chunk", FLOAT.descriptor(CHUNK)));
        var graph = GraphProto.newBuilder().setName("nested_dropout")
                .addInput(valueInfo("x", FLOAT.descriptor(STREAM))).addInput(valueInfo("ratio", FLOAT.descriptor(SCALAR)))
                .addInput(valueInfo("training", OnnxTensor.BOOL.descriptor(SCALAR)))
                .addInitializer(tensor("zero", FLOAT, LANES).addFloatData(0).addFloatData(0));
        if (outerLoop) {
            var loop = node("Loop", "final_sum", "steps", "", "zero").addOutput("noise")
                    .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(outer));
            graph.addInput(valueInfo("steps", OnnxTensor.INT64.descriptor(SCALAR))).addNode(loop);
        } else graph.addNode(scan("final_sum", "noise", "zero", "x", outer, 0));
        var noise = outerLoop ? Shape.ofDimensions(OnnxValueTypes.unknown(), new StaticDimension(2), new StaticDimension(3)) : STREAM;
        return graph.addNode(node("ReduceSumSquare", "loss", "final_sum").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("loss"))
                .addOutput(valueInfo("final_sum", FLOAT.descriptor(LANES))).addOutput(valueInfo("noise", FLOAT.descriptor(noise)))
                .addOutput(valueInfo("dx", FLOAT.descriptor(STREAM)));
    }

    private static NodeProto.Builder gradient(String target, String... controls) {
        var node = node("Gradient", "dx", "x", "ratio", "training").setDomain(TRAINING)
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(bytes(target)))
                .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS).addStrings(bytes("x")));
        var parameters = AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                .addStrings(bytes("ratio")).addStrings(bytes("training"));
        for (var control : controls) {
            node.addInput(control);
            parameters.addStrings(bytes(control));
        }
        return node.addAttribute(parameters);
    }

    private static NodeProto.Builder dropout(String output) {
        return node("Dropout", output, "row", "ratio", "training").addAttribute(integer("seed", SEED));
    }

    private static NodeProto.Builder scan(String sum, String history, String initial, String stream, GraphProto.Builder body,
                                          int outputDirection) {
        return node("Scan", sum, initial, stream).addOutput(history).addAttribute(integer("num_scan_inputs", 1))
                .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(body))
                .addAttribute(axis("scan_input_axes", 1)).addAttribute(axis("scan_input_directions", 1))
                .addAttribute(axis("scan_output_axes", 1)).addAttribute(axis("scan_output_directions", outputDirection));
    }

    private static AttributeProto.Builder axis(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INTS).addInts(value);
    }

    private static ByteString bytes(String name) {
        return ByteString.copyFromUtf8(name);
    }

    private record Expected(float[] sum, float[] noise, float[] gradient, long cursor) {}

    private static Expected expected(float[] data, int time, boolean active, boolean outerLoop, long cursor) {
        var sum = new float[2];
        var noise = new float[data.length];
        var gradient = new float[data.length];
        for (int step = 0; step < time; step++) {
            int window = outerLoop ? step : time - step - 1;
            for (int column = 2; column >= 0; column--) {
                for (int lane = 0; lane < 2; lane++) {
                    int source = (lane * time + window) * 3 + column;
                    float gain = !active ? 1 : splitmix(SEED, cursor++) < 0 ? 2 : 0;
                    sum[lane] += gain * data[source];
                    gradient[source] = gain;
                }
                for (int lane = 0; lane < 2; lane++) {
                    int source = (lane * time + window) * 3 + column;
                    int output = (outerLoop ? step * 2 + lane : lane * time + step) * 3 + column;
                    float gain = !active ? 1 : splitmix(SEED, cursor++) < 0 ? 2 : 0;
                    noise[output] = gain * data[source];
                }
            }
        }
        for (int i = 0; i < gradient.length; i++) gradient[i] *= 2 * sum[i / (time * 3)];
        return new Expected(sum, noise, gradient, cursor);
    }
}
