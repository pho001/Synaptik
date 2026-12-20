package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.CollectionAdjoints;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.PackedSequenceOps;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.SplitSequenceAdjoints;
import io.github.pho001.synaptik.artifact.StructuredAdjoints;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.StructuredRandom;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.OptionalValue;
import io.github.pho001.synaptik.execution.SequenceValue;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.execution.Value;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.autograd.RuntimeAutograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OnnxStructuredTest {
    private static final Shape SCALAR = Shape.of();
    private static final ValueType.Tensor FLOAT = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, SCALAR));
    private static final ValueType.Tensor INT = new ValueType.Tensor(new TensorDescriptor(DataType.INT64, SCALAR));
    private static final ValueType.Tensor BOOL = new ValueType.Tensor(new TensorDescriptor(DataType.BOOL, SCALAR));
    private static final ValueType.Sequence SEQUENCE = new ValueType.Sequence(FLOAT);
    private static final ValueType.OptionalValue OPTIONAL = new ValueType.OptionalValue(SEQUENCE);
    @TempDir Path directory;

    @Test void runsOrderedCompositeOutputsFromANativeCopyWithoutTheOnnxFile() throws Exception {
        var vector = tensor(DataType.FLOAT32, 2);
        var sequence = new ValueType.Sequence(vector);
        var samples = new Port("samples", new ValueType.OptionalValue(sequence));
        var count = new Port("count", INT);
        var result = new Port("result", samples.type());
        var identity = new StructuredGraph.Builtin(StructuredGraph.Kind.IDENTITY, List.of(samples.name()),
                List.of(result), 0, false);
        var onnx = directory.resolve("structured.onnx");
        var copy = directory.resolve("structured.synmodel");
        Onnx.write(onnx, artifact(new Block(List.of(samples, count), List.of(identity), List.of(count, result))));
        var original = Onnx.read(onnx).program();
        var diagnosed = Onnx.readWithBatchDiagnostics(onnx, true).model();
        assertEquals(original.structuredInference().orElseThrow(), diagnosed.program().structuredInference().orElseThrow());
        assertEquals(Optional.empty(), diagnosed.program().source());
        Artifacts.save(copy, diagnosed);
        Files.delete(onnx);
        Artifacts.save(copy, Artifacts.load(copy));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(copy).compileInference()) {
            var value = HostValue.floats(Shape.of(2), -4, 2);
            var outputs = session.runValues(List.of(OptionalValue.of(sequence, SequenceValue.of(vector, List.of(value))),
                    HostValue.longs(SCALAR, 7)));
            assertArrayEquals(new long[]{7}, ((HostValue) outputs.getFirst()).toLongArray());
            var rows = (SequenceValue) ((OptionalValue) outputs.getLast()).value().orElseThrow();
            assertArrayEquals(value.toFloatArray(), ((HostValue) rows.elements().getFirst()).toFloatArray());
        }
    }

    @Test void initializesAnAbsentLoopCarryAndUnwrapsTheResultOfAZeroTripLoop() throws Exception {
        var present = GraphProto.newBuilder().setName("present")
                .addNode(node("OptionalGetElement", "present_seq", "carry"))
                .addOutput(port("present_seq", SEQUENCE));
        var absent = GraphProto.newBuilder().setName("absent")
                .addInitializer(TensorProto.newBuilder().setName("seed").setDataType(OnnxTensor.FLOAT32.number).addFloatData(-2))
                .addNode(node("SequenceConstruct", "absent_seq", "seed"))
                .addOutput(port("absent_seq", SEQUENCE));
        var body = GraphProto.newBuilder().setName("body")
                .addInput(port("step", INT)).addInput(port("body_cond", BOOL)).addInput(port("carry", OPTIONAL))
                .addNode(node("Identity", "next_cond", "body_cond"))
                .addNode(node("OptionalHasElement", "has", "carry"))
                .addNode(node("If", "selected", "has").addAttribute(graph("then_branch", present)).addAttribute(graph("else_branch", absent)))
                .addNode(node("Cast", "as_float", "step").addAttribute(integer("to", OnnxTensor.FLOAT32.number)))
                .addNode(node("SequenceInsert", "extended", "selected", "as_float"))
                .addOutput(port("next_cond", BOOL)).addOutput(port("extended", SEQUENCE));
        var model = GraphProto.newBuilder().setName("optional_loop")
                .addInput(port("n", INT)).addInput(port("cond", BOOL)).addInput(port("initial", OPTIONAL))
                .addNode(node("Loop", "result", "n", "cond", "initial").addAttribute(graph("body", body)))
                .addOutput(port("result", SEQUENCE));
        var versions = roundTrip(model, true);
        var initial = SequenceValue.of(FLOAT, List.of(HostValue.floats(SCALAR, 17)));
        var falseCondition = HostValue.copyOf(BOOL.descriptor(), new byte[] { 0 });
        var trueCondition = HostValue.copyOf(BOOL.descriptor(), new byte[] { 1 });
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var artifact : versions) {
                    try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                        assertSequence((SequenceValue) session.runValues(List.of(HostValue.longs(SCALAR, 3), trueCondition,
                                OptionalValue.empty(SEQUENCE))).getFirst(), -2, 0, 1, 2);
                        assertSequence((SequenceValue) session.runValues(List.of(HostValue.longs(SCALAR, 0), trueCondition,
                                OptionalValue.of(SEQUENCE, initial))).getFirst(), 17);
                        assertSequence((SequenceValue) session.runValues(List.of(HostValue.longs(SCALAR, 3), falseCondition,
                                OptionalValue.of(SEQUENCE, initial))).getFirst(), 17);
                        assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(
                                HostValue.longs(SCALAR, 0), trueCondition, OptionalValue.empty(SEQUENCE))));
                        assertSequence(initial, 17);
                    }
                }
            }
        }
    }

    @Test void splitsZeroLengthsAndKeepsSequenceAliasesImmutableAcrossEdits() throws Exception {
        var vector = FLOAT.descriptor().withShape(Shape.unranked());
        var vectors = new ValueType.Sequence(new ValueType.Tensor(vector));
        var graph = GraphProto.newBuilder().setName("collections")
                .addInput(port("data", tensor(DataType.FLOAT32, 3))).addInput(port("parts", tensor(DataType.INT64, 3)))
                .addInput(port("insert", tensor(DataType.FLOAT32, 2))).addInput(port("position", INT))
                .addNode(node("SplitToSequence", "split", "data", "parts"))
                .addNode(node("SequenceInsert", "added", "split", "insert", "position"))
                .addNode(node("SequenceErase", "erased", "added"))
                .addNode(node("SequenceAt", "last", "erased", "position"))
                .addNode(node("SequenceLength", "length", "erased"))
                .addNode(node("ConcatFromSequence", "joined", "erased").addAttribute(integer("axis", 0)))
                .addOutput(port("split", vectors)).addOutput(port("last", tensor(DataType.FLOAT32, 2)))
                .addOutput(port("length", INT)).addOutput(port("joined", tensor(DataType.FLOAT32, 3)));
        var versions = roundTrip(graph, false);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var artifact : versions) {
                    try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                        var result = session.runValues(List.of(HostValue.floats(Shape.of(3), 1, 2, 3),
                                HostValue.longs(Shape.of(3), 1, 0, 2), HostValue.floats(Shape.of(2), 9, 8), HostValue.longs(SCALAR, -1)));
                        var original = ((SequenceValue) result.getFirst()).elements();
                        assertEquals(3, original.size());
                        assertEquals(Shape.of(0), ((HostValue) original.get(1)).descriptor().shape());
                        assertArrayEquals(new float[] { 2, 3 }, ((HostValue) original.get(2)).toFloatArray());
                        assertArrayEquals(new float[] { 9, 8 }, ((HostValue) result.get(1)).toFloatArray());
                        assertArrayEquals(new long[] { 3 }, ((HostValue) result.get(2)).toLongArray());
                        assertArrayEquals(new float[] { 1, 9, 8 }, ((HostValue) result.get(3)).toFloatArray());
                    }
                }
            }
        }
    }

    @Test void exportsADirectlyAuthoredMapAndOptionalLoopWithTheirTypedResults() throws Exception {
        var a = new Port("a", SEQUENCE);
        var b = new Port("b", SEQUENCE);
        var bias = new Port("bias", FLOAT);
        var formals = List.of(new Port("lhs", FLOAT), new Port("rhs", FLOAT), new Port("shift", FLOAT));
        var arithmetic = StructuredOps.kernel(formals, List.of("sum", "gt"), in -> List.of(
                in.get(0).add(in.get(1)).add(in.get(2)), in.get(0).greaterThan(in.get(1))));
        var map = StructuredOps.sequenceMap(List.of(a, b, bias),
                StructuredOps.region(formals, List.of(), List.of(arithmetic), arithmetic.outputs()), List.of("sums", "gt_rows"));

        var limit = new Port("limit", INT);
        var enabled = new Port("enabled", BOOL);
        var initial = new Port("initial", OPTIONAL);
        var step = new Port("step", INT);
        var condition = new Port("condition", BOOL);
        var carry = new Port("carry", OPTIONAL);
        var has = StructuredOps.hasElement("has", Optional.of(carry));
        var prior = StructuredOps.getElement("prior", carry);
        var append = StructuredOps.sequenceInsert("appended", prior.outputs().getFirst(), bias, Optional.empty());
        var create = StructuredOps.sequence("created", List.of(bias));
        var select = StructuredOps.conditional(has.outputs().getFirst(),
                StructuredOps.region(List.of(), List.of(carry, bias), List.of(prior, append), append.outputs()),
                StructuredOps.region(List.of(), List.of(bias), List.of(create), create.outputs()), List.of("rows"));
        var wrap = StructuredOps.optional("wrapped", select.outputs().getFirst());
        var loop = StructuredOps.loop(Optional.of(limit), Optional.of(enabled), List.of(initial),
                StructuredOps.region(List.of(step, condition, carry), List.of(bias), List.of(has, select, wrap),
                        List.of(condition, wrap.outputs().getFirst())),
                List.of("final_state"));
        var root = new Block(List.of(a, b, bias, limit, enabled, initial), List.of(map, loop),
                List.of(map.outputs().get(0), map.outputs().get(1), loop.outputs().getFirst()));
        var state = new StateSchema(List.of());
        var nativeModel = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, state)), StateSnapshot.of(state, Map.of()));
        var path = directory.resolve("native.synmodel");
        Artifacts.save(path, nativeModel);
        var restored = Artifacts.load(path);
        var exported = directory.resolve("authored.onnx");
        Onnx.write(exported, restored);
        var models = List.of(restored, Onnx.read(exported));
        for (var model : models) {
            var program = model.program();
            assertEquals(List.of("a", "b", "bias", "limit", "enabled", "initial"), program.inputNames());
            assertEquals(List.of(SEQUENCE, SEQUENCE, FLOAT, INT, BOOL, OPTIONAL), program.inputTypes());
            assertEquals(List.of("sums", "gt_rows", "final_state"), program.outputNames());
            assertEquals(List.of(SEQUENCE, new ValueType.Sequence(BOOL), OPTIONAL), program.outputTypes());
        }
        var one = HostValue.floats(SCALAR, 1);
        var inputA = SequenceValue.of(FLOAT, List.of(one, HostValue.floats(SCALAR, 3)));
        var inputB = SequenceValue.of(FLOAT, List.of(HostValue.floats(SCALAR, 2), one));
        var inputCondition = HostValue.copyOf(BOOL.descriptor(), new byte[] {1});
        for (String backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
                for (var model : models) try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var output = session.runValues(List.of(inputA, inputB, one, HostValue.longs(SCALAR, 2),
                            inputCondition, OptionalValue.empty(SEQUENCE)));
                    assertSequence((SequenceValue) output.getFirst(), 4, 5);
                    var gt = ((SequenceValue) output.get(1)).elements();
                    assertEquals(2, gt.size());
                    assertArrayEquals(new byte[] {0}, ((HostValue) gt.getFirst()).toByteArray());
                    assertArrayEquals(new byte[] {1}, ((HostValue) gt.getLast()).toByteArray());
                    assertSequence((SequenceValue) ((OptionalValue) output.getLast()).value().orElseThrow(), 1, 1);
                }
            }
        }
        OnnxConformance.checkNativeExport(exported, "sequence-map-optional-loop");
    }

    @Test void exportsNativePackedSequenceMapWithoutCustomOperators() throws Exception {
        var vector = new Port("values", new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()))));
        var tags = new Port("tags", new ValueType.Tensor(OnnxTensor.INT64.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()))));
        var ports = List.of(vector, tags);
        var mapped = StructuredOps.kernel(ports, List.of("products", "offsets", "labels"), input -> {
            var values = SplitSequenceAdjoints.pack(input.getFirst(), Optional.empty(), 0, false);
            var keys = SplitSequenceAdjoints.pack(input.getLast(), Optional.empty(), 0, false);
            var datum = Tensor.input(DataType.FLOAT32, SCALAR);
            var index = Tensor.input(DataType.INT64, SCALAR);
            var weight = Tensor.input(DataType.FLOAT32, Shape.of(2));
            var row = FunctionBody.recomputing(List.of(datum, index, weight),
                    List.of(datum.mul(weight.gather(index, 0)), index.add(Tensor.scalar(ScalarValue.int64(10)))));
            var columns = PackedSequenceOps.map(List.of(values, keys),
                    List.of(Tensor.full(Shape.of(2), ScalarValue.float32(3))), row);
            return List.of(columns.getFirst().data(), columns.getFirst().offsets(), columns.getLast().data());
        });
        var state = new StateSchema(List.of());
        var root = StructuredOps.region(ports, List.of(), List.of(mapped), mapped.outputs());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, state)), StateSnapshot.of(state, Map.of()));
        var nativeFile = directory.resolve("packed-map.synmodel");
        Artifacts.save(nativeFile, model);
        var restored = Artifacts.load(nativeFile);
        var exported = directory.resolve("packed-map.onnx");
        Onnx.write(exported, restored);
        var imported = Onnx.read(exported);
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var candidate : List.of(restored, imported))
                try (var session = Execution.on(runtime).load(candidate).compileInference()) {
                    var active = session.run(List.of(HostValue.floats(Shape.of(2), 2, 5), HostValue.longs(Shape.of(2), 0, 1)));
                    assertArrayEquals(new float[] {6, 15}, active.getFirst().toFloatArray());
                    assertArrayEquals(new long[] {0, 1, 2}, active.get(1).toLongArray());
                    assertArrayEquals(new long[] {10, 11}, active.getLast().toLongArray());
                    var empty = session.run(List.of(HostValue.floats(Shape.of(0)), HostValue.longs(Shape.of(0))));
                    assertArrayEquals(new float[0], empty.getFirst().toFloatArray());
                    assertArrayEquals(new long[] {0}, empty.get(1).toLongArray());
                    assertArrayEquals(new long[0], empty.getLast().toLongArray());
                }
        }
        OnnxConformance.checkNativeExport(exported, "native-packed-sequence-map");
    }

    @Test void exportsChainedPackedMapAdjointsWithAPublicRngCursor() throws Exception {
        var vector = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("lanes"))));
        var cursorType = new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.of(2)));
        var ports = List.of(new Port("x", vector), new Port("training", BOOL), new Port("cursor", cursorType));
        var mapped = StructuredOps.kernel(ports, List.of("y", "first_mask", "second_mask", "successor", "gradient"), inputs -> {
            var x = inputs.getFirst();
            var state = GraphRngState.fromTensor(inputs.getLast());
            var packed = SplitSequenceAdjoints.pack(x, Optional.empty(), 0, false);
            var item = Tensor.input(DataType.FLOAT32, SCALAR);
            var training = Tensor.input(DataType.BOOL, SCALAR);
            var cursor = Tensor.input(state.tensor().descriptor());
            var draw = RandomOps.dropoutWithMode(item, Tensor.scalar(ScalarValue.float32(.5f)),
                    training, GraphRngState.fromTensor(cursor), Optional.empty());
            var row = FunctionBody.recomputing(List.of(item, training, cursor),
                    List.of(draw.output(), draw.mask(), draw.nextState().tensor()));
            var captures = List.of(inputs.get(1));
            var first = PackedSequenceOps.mapWithRandom(List.of(packed), captures, row, state);
            var second = PackedSequenceOps.mapWithRandom(List.of(first.columns().getFirst()), captures, row, first.nextState());
            var result = second.columns().getFirst().data();
            var gradient = Autograd.vjp(result.sum(), Tensor.scalar(ScalarValue.float32(1))).get(x);
            // Each scalar row returns exactly one scalar and the pullback targets x.
            var extent = RuntimeShapeOps.shape(x);
            var shape = x.descriptor().shape();
            return List.of(RuntimeShapeOps.reshape(result, extent, true, shape),
                    RuntimeShapeOps.reshape(first.columns().getLast().data(), extent, true, shape),
                    RuntimeShapeOps.reshape(second.columns().getLast().data(), extent, true, shape), second.nextState().tensor(),
                    RuntimeShapeOps.reshape(gradient, extent, true, shape));
        });
        var nativeFile = directory.resolve("packed-rng-map.synmodel");
        Artifacts.save(nativeFile, artifact(StructuredOps.region(ports, List.of(), List.of(mapped), mapped.outputs())));
        var nativeModel = Artifacts.load(nativeFile);
        var exported = directory.resolve("packed-rng-map.onnx");
        Onnx.write(exported, nativeModel);
        var imported = Onnx.read(exported);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var nativeSession = Execution.on(runtime).load(nativeModel).compileInference();
                var decoded = Execution.on(runtime).load(imported).compileInference()) {
            for (var x : List.of(new float[0], new float[]{3, -5, 11, 7})) for (boolean active : List.of(false, true)) {
                var operands = List.of(HostValue.floats(Shape.of(x.length), x),
                        HostValue.copyOf(BOOL.descriptor(), new byte[]{(byte) (active ? 1 : 0)}), HostValue.longs(Shape.of(2), 17, -2));
                var actual = nativeSession.run(operands);
                var roundTrip = decoded.run(operands);
                for (int i = 0; i < actual.size(); i++)
                    assertArrayEquals(actual.get(i).toByteArray(), roundTrip.get(i).toByteArray(), backend);
                var first = new byte[x.length];
                var second = new byte[x.length];
                var expected = new float[x.length];
                var derivative = new float[x.length];
                for (int i = 0; i < x.length; i++) {
                    first[i] = (byte) (!active || OnnxStructuredGradientTest.splitmix(17, -2L + i) < 0 ? 1 : 0);
                    second[i] = (byte) (!active || OnnxStructuredGradientTest.splitmix(17, -2L + x.length + i) < 0 ? 1 : 0);
                    derivative[i] = !active ? 1 : first[i] == 1 && second[i] == 1 ? 4 : 0;
                    expected[i] = derivative[i] == 0 ? 0 : x[i] * derivative[i];
                }
                assertArrayEquals(expected, actual.getFirst().toFloatArray(), backend);
                assertArrayEquals(first, actual.get(1).toByteArray(), backend);
                assertArrayEquals(second, actual.get(2).toByteArray(), backend);
                assertArrayEquals(new long[]{17, -2 + (active ? 2L * x.length : 0)}, actual.get(3).toLongArray(), backend);
                assertArrayEquals(derivative, actual.getLast().toFloatArray(), backend);
            }
        }
        OnnxConformance.checkNativeExport(exported, "native-explicit-packed-rng-map");
    }

    @Test void threadsOneCursorThroughAHostConditionalEarlyLoopAndReverseScan() throws Exception {
        var optional = new Port("gate", new ValueType.OptionalValue(FLOAT));
        var base = new Port("base", FLOAT);
        var trip = new Port("trip", INT);
        var values = new Port("values", new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.of(3))));
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var slot = new StateEntry("private_cursor", StateRole.RNG, cursor.descriptor());
        var state = new StateSchema(List.of(slot));

        var present = StructuredOps.hasElement("present", Optional.of(optional));
        var draw = scopedDropout(cursor, state, base, "branch_sample");
        var choose = StructuredOps.conditional(present.outputs().getFirst(), new Block(List.of(), List.of(draw), draw.outputs()),
                new Block(List.of(), List.of(), List.of(base)), List.of("chosen"));
        var index = new Port("iteration", INT);
        var condition = new Port("keep_going", BOOL);
        var stop = StructuredOps.kernel(List.of(index), List.of("continue"),
                input -> List.of(input.getFirst().lessThan(Tensor.scalar(ScalarValue.int64(1)))));
        var loopDraw = scopedDropout(cursor, state, base, "loop_sample");
        var body = new Block(List.of(index, condition), List.of(loopDraw, stop),
                List.of(stop.outputs().getFirst(), loopDraw.outputs().getFirst()));
        var always = StructuredOps.kernel(List.of(), List.of("initial_condition"),
                ignored -> List.of(Tensor.scalar(ScalarValue.bool(true))));
        var loop = StructuredOps.loop(Optional.of(trip), Optional.of(always.outputs().getFirst()), List.of(), body, List.of("history"));
        var row = new Port("row", FLOAT);
        var scanDraw = scopedDropout(cursor, state, row, "scan_sample");
        var scanned = StructuredOps.scan(Optional.empty(), false, List.of(values), List.of(0), List.of(true),
                List.of(0), List.of(false), new Block(List.of(row), List.of(scanDraw), scanDraw.outputs()), List.of("reversed"));
        var root = new Block(List.of(optional, base, trip, values), List.of(present, choose, always, loop, scanned),
                List.of(choose.outputs().getFirst(), loop.outputs().getFirst(), scanned.outputs().getFirst()));
        var token = HostValue.longs(Shape.of(2), 17, -2);
        var ambient = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, state)),
                StateSnapshot.of(state, Map.of(slot.name(), token.toByteArray())));
        var next = new AtomicInteger();
        var explicit = StructuredRandom.thread(root, slot, "cursor", () -> "replay_" + next.getAndIncrement());
        var authored = artifact(explicit);
        authored = new ModelArtifact(authored.program().withPortNames(List.of("gate", "base", "trip", "values", "cursor"),
                List.of("chosen", "history", "reversed", "successor")), authored.state());
        var path = directory.resolve("threaded-cursor.synmodel");
        Artifacts.save(path, authored);
        var cold = Artifacts.load(path);
        var wire = directory.resolve("threaded-cursor.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        for (var cpu : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(cpu));
                var primal = Execution.on(runtime).load(ambient).compileInference();
                var local = Execution.on(runtime).load(cold).compileInference();
                var roundTrip = Execution.on(runtime).load(imported).compileInference()) {
            long position = -2;
            for (boolean enabled : List.of(false, true)) for (long count : new long[]{0, 1, 7}) {
                var scalar = HostValue.floats(SCALAR, 3);
                List<Value> args = List.of(
                        enabled ? OptionalValue.of(FLOAT, scalar) : OptionalValue.empty(FLOAT), scalar,
                        HostValue.longs(SCALAR, count), HostValue.floats(Shape.of(3), 2, 5, 11));
                var expected = primal.runValues(args);
                var operands = new ArrayList<>(args);
                operands.add(HostValue.longs(Shape.of(2), 17, position));
                position += (enabled ? 1 : 0) + Math.min(count, 2) + 3;
                for (var session : List.of(local, roundTrip)) {
                    var result = session.runValues(operands);
                    for (int i = 0; i < expected.size(); i++)
                        assertArrayEquals(((HostValue) expected.get(i)).toByteArray(), ((HostValue) result.get(i)).toByteArray(), cpu);
                    assertArrayEquals(new long[]{17, position}, ((HostValue) result.getLast()).toLongArray(), cpu);
                }
                assertArrayEquals(new long[]{17, position}, primal.snapshot().data(slot.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), cpu);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-threaded-structured-cursor");
    }

    @Test void threadsASequenceMapCursorAcrossUnequalRowSizesAndTypedEmptyResults() throws Exception {
        var vector = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("lanes"))));
        var text = new ValueType.Text(SCALAR);
        var values = new Port("rows", new ValueType.Sequence(vector));
        var labels = new Port("labels", new ValueType.Sequence(text));
        var bias = new Port("bias", FLOAT);
        var item = new Port("item", vector);
        var label = new Port("bias", text); // Lexically shadows the name of another outer operand.
        var shift = new Port("shift", FLOAT);
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var slot = new StateEntry("private_cursor", StateRole.RNG, cursor.descriptor());
        var state = new StateSchema(List.of(slot));
        var rebased = StructuredOps.kernel(List.of(item, shift), List.of("rebased"),
                input -> List.of(input.getFirst().add(input.getLast())));
        var draw = scopedDropout(cursor, state, rebased.outputs().getFirst(), "sample");
        var row = new Block(List.of(item, label, shift), List.of(rebased, draw), List.of(draw.outputs().getFirst(), label));
        var map = StructuredOps.sequenceMap(List.of(values, labels, bias), row, List.of("samples", "copied_labels"));
        var root = new Block(List.of(values, labels, bias), List.of(map), map.outputs());
        var token = HostValue.longs(Shape.of(2), 17, -2);
        var implicit = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, state)),
                StateSnapshot.of(state, Map.of(slot.name(), token.toByteArray())));
        var next = new AtomicInteger();
        var explicit = artifact(StructuredRandom.thread(root, slot, "cursor", () -> "map_replay_" + next.getAndIncrement()));
        explicit = new ModelArtifact(explicit.program().withPortNames(List.of("rows", "labels", "bias", "cursor"),
                List.of("samples", "copied_labels", "successor")), explicit.state());
        var file = directory.resolve("threaded-sequence-map.synmodel");
        Artifacts.save(file, explicit);
        var cold = Artifacts.load(file);
        var wire = directory.resolve("threaded-sequence-map.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var numbers = SequenceValue.of(vector, List.of(HostValue.floats(Shape.of(2), 5, -11),
                HostValue.floats(Shape.of(0)), HostValue.floats(Shape.of(1), 21)));
        var words = SequenceValue.of(text, List.of(StringTensorValue.of(SCALAR, List.of("β\0")),
                StringTensorValue.of(SCALAR, List.of("")), StringTensorValue.of(SCALAR, List.of("猫"))));
        var noNumbers = SequenceValue.of(vector, List.of());
        var noWords = SequenceValue.of(text, List.of());
        var offset = HostValue.floats(SCALAR, 2);
        for (var cpu : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(cpu));
                var primal = Execution.on(runtime).load(implicit).compileInference();
                var local = Execution.on(runtime).load(cold).compileInference();
                var decoded = Execution.on(runtime).load(imported).compileInference()) {
            assertThrows(RuntimeException.class, () -> primal.runValues(List.of(noNumbers, words, offset)));
            assertArrayEquals(new long[]{17, -2}, primal.snapshot().data(slot.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), cpu);
            for (var inputs : List.of(List.<Value>of(noNumbers, noWords, offset), List.<Value>of(numbers, words, offset))) {
                var expected = primal.runValues(inputs);
                var expectedCounter = inputs.getFirst() == noNumbers ? -2 : 1;
                var operands = new ArrayList<Value>(inputs);
                operands.add(token);
                for (var session : List.of(local, decoded)) {
                    var actual = session.runValues(operands);
                    var samples = ((SequenceValue) actual.getFirst()).elements();
                    var baseline = ((SequenceValue) expected.getFirst()).elements();
                    assertEquals(baseline.size(), samples.size(), cpu);
                    for (int i = 0; i < samples.size(); i++)
                        assertArrayEquals(((HostValue) baseline.get(i)).toByteArray(), ((HostValue) samples.get(i)).toByteArray(), cpu);
                    var copied = ((SequenceValue) actual.get(1)).elements();
                    assertEquals(((SequenceValue) inputs.get(1)).elements().stream().map(v -> ((StringTensorValue) v).strings()).toList(),
                            copied.stream().map(v -> ((StringTensorValue) v).strings()).toList(), cpu);
                    assertArrayEquals(new long[]{17, expectedCounter}, ((HostValue) actual.getLast()).toLongArray(), cpu);
                }
            }
            for (var session : List.of(local, decoded)) {
                assertThrows(RuntimeException.class, () -> session.runValues(List.of(noNumbers, words, offset, token)));
                assertThrows(RuntimeException.class, () -> session.runValues(List.of(numbers, noWords, offset, token)));
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-threaded-sequence-map");
    }

    @Test void threadsABatchedScanCursorAcrossReversedValidPrefixesAndEmptyRows() throws Exception {
        var batch = new DynamicDimension("batch");
        var time = new DynamicDimension("time");
        var shape = Shape.ofDimensions(batch, time);
        var lengths = new Port("lengths", new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.ofDimensions(batch))));
        var initial = new Port("initial", new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(batch))));
        var values = new Port("values", new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, shape)));
        var labels = new Port("labels", new ValueType.Text(shape));
        var carry = new Port("carry", FLOAT);
        var data = new Port("data", FLOAT);
        var text = new Port("text", new ValueType.Text(SCALAR));
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var slot = new StateEntry("private_cursor", StateRole.RNG, cursor.descriptor());
        var state = new StateSchema(List.of(slot));
        var draw = scopedDropout(cursor, state, data, "sample");
        var sum = StructuredOps.kernel(List.of(carry, draw.outputs().getFirst()), List.of("sum"),
                input -> List.of(input.getFirst().add(input.getLast())));
        var body = new Block(List.of(carry, data, text), List.of(draw, sum),
                List.of(sum.outputs().getFirst(), draw.outputs().getFirst(), text));
        var scan = StructuredOps.scan(Optional.of(lengths), true, List.of(initial, values, labels), List.of(1, 1),
                List.of(true, true), List.of(1, 1), List.of(false, false), body, List.of("sums", "samples", "words"));
        var root = new Block(List.of(lengths, initial, values, labels), List.of(scan), scan.outputs());
        var token = HostValue.longs(Shape.of(2), 17, -2);
        var ambient = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, state)),
                StateSnapshot.of(state, Map.of(slot.name(), token.toByteArray())));
        var names = new AtomicInteger();
        var explicit = artifact(StructuredRandom.thread(root, slot, "cursor", () -> "scan_replay_" + names.getAndIncrement()));
        explicit = new ModelArtifact(explicit.program().withPortNames(List.of("lengths", "initial", "values", "labels", "cursor"),
                List.of("sums", "samples", "words", "successor")), explicit.state());
        var file = directory.resolve("threaded-batched-scan.synmodel");
        Artifacts.save(file, explicit);
        var cold = Artifacts.load(file);
        var wire = directory.resolve("threaded-batched-scan.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        for (var cpu : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(cpu));
                var implicit = Execution.on(runtime).load(ambient).compileInference();
                var local = Execution.on(runtime).load(cold).compileInference();
                var decoded = Execution.on(runtime).load(imported).compileInference()) {
            long at = -2;
            for (var prefix : List.of(new long[]{0, 2, 3}, new long[]{0, 0}, new long[0], new long[]{1, 0, 2})) {
                int count = prefix.length;
                int width = count == 2 ? 0 : 3;
                var rows = Shape.of(count, width);
                var numbers = new float[count * width];
                var labelsData = new ArrayList<String>();
                for (int i = 0; i < numbers.length; i++) {
                    numbers[i] = i + 2;
                    labelsData.add("猫\0" + i);
                }
                List<Value> args = List.of(HostValue.longs(Shape.of(count), prefix), HostValue.floats(Shape.of(count), new float[count]),
                        HostValue.floats(rows, numbers), StringTensorValue.of(rows, labelsData));
                var expected = implicit.runValues(args);
                var explicitArgs = new ArrayList<>(args);
                explicitArgs.add(HostValue.longs(Shape.of(2), 17, at));
                for (long length : prefix) at += length;
                for (var session : List.of(local, decoded)) {
                    var actual = session.runValues(explicitArgs);
                    for (int i = 0; i < 2; i++)
                        assertArrayEquals(((HostValue) expected.get(i)).toByteArray(), ((HostValue) actual.get(i)).toByteArray(), cpu);
                    assertEquals(((StringTensorValue) expected.get(2)).strings(), ((StringTensorValue) actual.get(2)).strings(), cpu);
                    assertEquals(rows, ((StringTensorValue) actual.get(2)).shape(), cpu);
                    assertArrayEquals(new long[]{17, at}, ((HostValue) actual.getLast()).toLongArray(), cpu);
                }
            }
            var invalid = List.of(HostValue.longs(Shape.of(2), 1, 4), HostValue.floats(Shape.of(2), 0, 0),
                    HostValue.floats(Shape.of(2, 3), 2, 3, 5, 7, 11, 13),
                    StringTensorValue.of(Shape.of(2, 3), List.of("a", "b", "c", "d", "e", "f")), token);
            assertThrows(RuntimeException.class, () -> local.runValues(invalid));
            assertThrows(RuntimeException.class, () -> decoded.runValues(invalid));
        }
        OnnxConformance.checkNativeExport(wire, "native-threaded-batched-scan");
    }

    private static Kernel scopedDropout(Tensor cursor, StateSchema schema, Port data, String output) {
        var operand = Tensor.input(((ValueType.Tensor) data.type()).descriptor());
        var draw = RandomOps.dropoutWithMode(operand, Tensor.scalar(ScalarValue.float32(.5f)), Tensor.scalar(ScalarValue.bool(true)),
                GraphRngState.fromTensor(cursor), Optional.empty());
        var slot = schema.entries().getFirst().name();
        var captured = StatefulTraining.capture(schema, Map.of(data.name(), operand), Map.of(slot, cursor),
                Map.of(output, draw.output()), Map.of(slot, draw.nextState().tensor()));
        return new Kernel(List.of(data.name()), List.of(new Port(output, data.type())), captured.graph(), Map.of(), Map.of(slot, slot));
    }

    @Test void restoresPackedSequencesWithoutATemplateAndRejectsUnusedData() throws Exception {
        var member = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()));
        var root = CollectionAdjoints.unpackPackedSequenceRegion(new ValueType.Sequence(member));
        var saved = directory.resolve("unpack-payload.synmodel");
        Artifacts.save(saved, artifact(root));
        var restored = Artifacts.load(saved);
        var wire = directory.resolve("unpack-payload.onnx");
        Onnx.write(wire, restored);
        var imported = Onnx.read(wire);
        var data = HostValue.floats(Shape.of(5), -0.0f, 7, 9, 11, 13);
        var offsets = HostValue.longs(Shape.of(4), 0, 1, 1, 5);
        var dims = HostValue.longs(Shape.of(4), 2, 0, 2, 2);
        var layout = HostValue.longs(Shape.of(4), 0, 0, 2, 4);
        var origin = HostValue.longs(Shape.of(1), 0);
        var noDims = HostValue.longs(Shape.of(0));
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(restored, imported))
                try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var expected = List.of(HostValue.floats(SCALAR, -0.0f), HostValue.floats(Shape.of(2, 0)),
                            HostValue.floats(Shape.of(2, 2), 7, 9, 11, 13));
                    var sequence = (SequenceValue) session.runValues(List.of(data, offsets, dims, layout)).getFirst();
                    assertEquals(expected.size(), sequence.elements().size(), backend);
                    for (int i = 0; i < expected.size(); i++) {
                        var output = (HostValue) sequence.elements().get(i);
                        assertEquals(expected.get(i).descriptor(), output.descriptor(), backend);
                        assertArrayEquals(expected.get(i).toByteArray(), output.toByteArray(), backend);
                    }
                    assertEquals(0, ((SequenceValue) session.runValues(
                            List.of(HostValue.floats(Shape.of(0)), origin, noDims, origin)).getFirst()).elements().size(), backend);
                    assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(data, origin, noDims, origin)), backend);
                    assertThrows(IllegalArgumentException.class, () -> session.runValues(
                            List.of(data, HostValue.longs(Shape.of(4), 0, 2, 1, 5), dims, layout)), backend);
                }
        }
        OnnxConformance.checkNativeExport(wire, "native-unpack-packed-sequence");
    }

    @Test void exportsSequencePackAndLayoutWithRaggedAndEmptyMembersWithoutExtensions() throws Exception {
        var member = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()));
        var sequence = new ValueType.Sequence(member);
        var input = new Port("sequence", sequence);
        var packed = CollectionAdjoints.packSequence(input.name(), sequence, "data");
        var layout = CollectionAdjoints.sequenceLayout(input.name(), sequence, List.of("lane_offsets", "dimensions", "shape_offsets"));
        var saved = directory.resolve("sequence-layout.synmodel");
        Artifacts.save(saved, artifact(new Block(List.of(input), List.of(packed, layout),
                List.of(packed.outputs().getFirst(), layout.outputs().get(0), layout.outputs().get(1), layout.outputs().get(2)))));
        var nativeModel = Artifacts.load(saved);
        var export = directory.resolve("sequence-layout.onnx");
        Onnx.write(export, nativeModel);
        var imported = Onnx.read(export);
        var inputValue = SequenceValue.of(member, List.of(HostValue.floats(SCALAR, 7), HostValue.floats(Shape.of(0, 3)),
                HostValue.floats(Shape.of(1, 2), -0f, 13)));
        var empty = SequenceValue.of(member, List.of());
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, imported))
                try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var actual = session.runValues(List.of(inputValue));
                    assertArrayEquals(new float[]{7, -0f, 13}, ((HostValue) actual.getFirst()).toFloatArray());
                    assertArrayEquals(new long[]{0, 1, 1, 3}, ((HostValue) actual.get(1)).toLongArray());
                    assertArrayEquals(new long[]{0, 3, 1, 2}, ((HostValue) actual.get(2)).toLongArray());
                    assertArrayEquals(new long[]{0, 0, 2, 4}, ((HostValue) actual.getLast()).toLongArray());
                    var absent = session.runValues(List.of(empty));
                    assertEquals(Shape.of(0), ((HostValue) absent.getFirst()).descriptor().shape());
                    assertArrayEquals(new long[]{0}, ((HostValue) absent.get(1)).toLongArray());
                    assertArrayEquals(new long[0], ((HostValue) absent.get(2)).toLongArray());
                    assertArrayEquals(new long[]{0}, ((HostValue) absent.getLast()).toLongArray());
                }
        }
        OnnxConformance.checkNativeExport(export, "native-sequence-pack-layout");
    }

    @Test void exportsSequenceCotangentUnpackWithOriginalShapesAndCheckedLaneCount() throws Exception {
        var element = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()));
        var sequence = new ValueType.Sequence(element);
        var matrix = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32,
                Shape.ofDimensions(OnnxValueTypes.unknown(), OnnxValueTypes.unknown())));
        var unpack = CollectionAdjoints.unpackSequence("sequence", sequence, "gradient", matrix, "members");
        var root = new Block(List.of(new Port("sequence", sequence), new Port("gradient", matrix)), List.of(unpack), unpack.outputs());
        var saved = directory.resolve("sequence-unpack.synmodel");
        Artifacts.save(saved, artifact(root));
        var nativeModel = Artifacts.load(saved);
        var export = directory.resolve("sequence-unpack.onnx");
        Onnx.write(export, nativeModel);
        var imported = Onnx.read(export);
        var members = SequenceValue.of(element, List.of(HostValue.floats(SCALAR, 7), HostValue.floats(Shape.of(0, 3)),
                HostValue.floats(Shape.of(1, 2), 11, 13)));
        var empty = SequenceValue.of(element, List.of());
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, imported))
                try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var values = (SequenceValue) session.runValues(List.of(members,
                            HostValue.floats(Shape.of(2, 3), 5, 7, 11, 13, 17, 19))).getFirst();
                    assertEquals(3, values.elements().size());
                    assertTensor((HostValue) values.elements().get(0), Shape.of(2), 5, 13);
                    assertTensor((HostValue) values.elements().get(1), Shape.of(2, 0, 3));
                    assertTensor((HostValue) values.elements().get(2), Shape.of(2, 1, 2), 7, 11, 17, 19);
                    values = (SequenceValue) session.runValues(List.of(members, HostValue.floats(Shape.of(0, 3)))).getFirst();
                    assertTensor((HostValue) values.elements().get(0), Shape.of(0));
                    assertTensor((HostValue) values.elements().get(1), Shape.of(0, 0, 3));
                    assertTensor((HostValue) values.elements().get(2), Shape.of(0, 1, 2));
                    values = (SequenceValue) session.runValues(List.of(empty, HostValue.floats(Shape.of(2, 0)))).getFirst();
                    assertEquals(0, values.elements().size());
                    assertThrows(IllegalArgumentException.class,
                            () -> session.runValues(List.of(empty, HostValue.floats(Shape.of(0, 1)))));
                    assertThrows(IllegalArgumentException.class,
                            () -> session.runValues(List.of(members, HostValue.floats(Shape.of(0, 2)))));
                }
        }
        OnnxConformance.checkNativeExport(export, "native-sequence-unpack");
    }

    @Test void exportsSequenceAddressesAtTheInt64BoundaryWithoutExtensions() throws Exception {
        var element = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()));
        var sequence = new ValueType.Sequence(element);
        var offset = new Port("offset", INT);
        var routing = CollectionAdjoints.sequenceAddresses("sequence", sequence, offset, "addresses");
        var root = new Block(List.of(new Port("sequence", sequence), offset), List.of(routing), routing.outputs());
        var saved = directory.resolve("sequence-addresses.synmodel");
        Artifacts.save(saved, artifact(root));
        var nativeModel = Artifacts.load(saved);
        var export = directory.resolve("sequence-addresses.onnx");
        Onnx.write(export, nativeModel);
        var imported = Onnx.read(export);
        var rows = SequenceValue.of(element, List.of(HostValue.floats(SCALAR, 7), HostValue.floats(Shape.of(0, 3)),
                HostValue.floats(Shape.of(1, 2), 11, 13)));
        var empty = SequenceValue.of(element, List.of());
        long max = Long.MAX_VALUE;
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, imported))
                try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var result = ((SequenceValue) session.runValues(List.of(rows, HostValue.longs(SCALAR, max - 2))).getFirst()).elements();
                    assertIndexTensor((HostValue) result.get(0), SCALAR, max - 2);
                    assertIndexTensor((HostValue) result.get(1), Shape.of(0, 3));
                    assertIndexTensor((HostValue) result.get(2), Shape.of(1, 2), max - 1, max);
                    assertEquals(List.of(),
                            ((SequenceValue) session.runValues(List.of(empty, HostValue.longs(SCALAR, max))).getFirst()).elements());
                    assertThrows(IllegalArgumentException.class,
                            () -> session.runValues(List.of(rows, HostValue.longs(SCALAR, max - 1))));
                    assertThrows(IllegalArgumentException.class,
                            () -> session.runValues(List.of(empty, HostValue.longs(SCALAR, -1))));
                }
        }
        OnnxConformance.checkNativeExport(export, "native-sequence-addresses");
    }

    @Test void exportsDirectlyAuthoredSequenceJacobiansWithoutExtensions() throws Exception {
        var element = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()));
        var sequence = new ValueType.Sequence(element);
        var point = new Port("point", sequence);
        var position = new Port("position", INT);
        var names = new AtomicInteger();
        var select = StructuredAdjoints.sequenceAtJacobian(point, position, "selected", () -> "adjoint_" + names.getAndIncrement());
        var stack = StructuredAdjoints.sequenceConcatenateJacobian(point, -1, true, "stacked", () -> "adjoint_" + names.getAndIncrement());
        var steps = new ArrayList<>(select);
        steps.addAll(stack);
        var root = new Block(List.of(point, position), steps,
                List.of(select.getLast().outputs().getFirst(), stack.getLast().outputs().getFirst()));
        var saved = directory.resolve("sequence-jacobians.synmodel");
        Artifacts.save(saved, artifact(root));
        var nativeModel = Artifacts.load(saved);
        var export = directory.resolve("sequence-jacobians.onnx");
        Onnx.write(export, nativeModel);
        var imported = Onnx.read(export);
        var vector = Shape.of(2);
        var populated = SequenceValue.of(element, List.of(HostValue.floats(vector, 3, 7), HostValue.floats(vector, 11, 17)));
        var zero = HostValue.floats(Shape.of(0));
        var emptyMembers = SequenceValue.of(element, List.of(zero, zero));
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, imported))
                try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var outputs = session.runValues(List.of(populated, HostValue.longs(SCALAR, -1)));
                    var selected = ((SequenceValue) outputs.getFirst()).elements();
                    var stacked = ((SequenceValue) outputs.getLast()).elements();
                    assertEquals(2, selected.size());
                    assertEquals(2, stacked.size());
                    assertTensor((HostValue) selected.get(0), Shape.of(2, 2), 0, 0, 0, 0);
                    assertTensor((HostValue) selected.get(1), Shape.of(2, 2), 1, 0, 0, 1);
                    assertTensor((HostValue) stacked.get(0), Shape.of(2, 2, 2), 1, 0, 0, 0, 0, 1, 0, 0);
                    assertTensor((HostValue) stacked.get(1), Shape.of(2, 2, 2), 0, 0, 1, 0, 0, 0, 0, 1);
                    outputs = session.runValues(List.of(emptyMembers, HostValue.longs(SCALAR, 0)));
                    assertEquals(2, ((SequenceValue) outputs.getFirst()).elements().size());
                    assertEquals(2, ((SequenceValue) outputs.getLast()).elements().size());
                    for (var member : ((SequenceValue) outputs.getFirst()).elements())
                        assertTensor((HostValue) member, Shape.of(0, 0));
                    for (var member : ((SequenceValue) outputs.getLast()).elements())
                        assertTensor((HostValue) member, Shape.of(0, 2, 0));
                    assertThrows(IllegalArgumentException.class,
                            () -> session.runValues(List.of(populated, HostValue.longs(SCALAR, -3))));
                }
        }
        OnnxConformance.checkNativeExport(export, "native-sequence-jacobians");
    }

    @Test void exportsNativePackedOptionalControlWithAnIndependentPullback() throws Exception {
        var sequence = new ValueType.Sequence(FLOAT);
        var optional = new ValueType.OptionalValue(sequence);
        var point = new Port("point", optional);
        var limit = new Port("limit", INT);
        var x = new Port("x", FLOAT);
        var iteration = new Port("iteration", INT);
        var running = new Port("running", BOOL);
        var carry = new Port("carry", optional);
        var hasCarry = StructuredOps.hasElement("has_carry", Optional.of(carry));
        var readCarry = StructuredOps.getElement("existing", carry);
        var empty = StructuredOps.sequenceEmpty("empty", FLOAT);
        var items = StructuredOps.conditional(hasCarry.outputs().getFirst(),
                new Block(List.of(), List.of(readCarry), readCarry.outputs()),
                new Block(List.of(), List.of(empty), empty.outputs()), List.of("items"));
        var append = StructuredOps.sequenceInsert("appended", items.outputs().getFirst(), x, Optional.empty());
        var next = StructuredOps.optional("next", append.outputs().getFirst());
        var loop = StructuredOps.loop(Optional.of(limit), Optional.empty(), List.of(point),
                new Block(List.of(iteration, running, carry), List.of(hasCarry, items, append, next),
                        List.of(running, next.outputs().getFirst())), List.of("final_items"));
        var finalItems = loop.outputs().getFirst();
        var hasResult = StructuredOps.hasElement("has_result", Optional.of(finalItems));
        var readResult = StructuredOps.getElement("present_items", finalItems);
        var element = new Port("element", FLOAT);
        var twice = StructuredOps.kernel(List.of(element), List.of("twice"), in -> List.of(in.getFirst().add(in.getFirst())));
        var mapped = StructuredOps.sequenceMap(readResult.outputs(), new Block(List.of(element), List.of(twice), twice.outputs()),
                List.of("mapped"));
        var position = StructuredOps.kernel(List.of(), List.of("last"), ignored -> List.of(Tensor.scalar(ScalarValue.int64(-1))));
        var selected = StructuredOps.sequenceAt("selected", mapped.outputs().getFirst(), position.outputs().getFirst());
        var square = StructuredOps.kernel(List.of(x), List.of("square"), in -> List.of(in.getFirst().mul(in.getFirst())));
        var choose = StructuredOps.conditional(hasResult.outputs().getFirst(),
                new Block(List.of(), List.of(readResult, mapped, position, selected), selected.outputs()),
                new Block(List.of(), List.of(square), square.outputs()), List.of("result"));
        var forward = new Block(List.of(point, limit, x), List.of(loop, hasResult, choose), choose.outputs());
        var recipe = StructuredAdjoints.packedSequenceRow(forward, ignored -> null, ignored -> List.of()).orElseThrow();

        var present = StructuredOps.hasElement("present", Optional.of(point));
        var n = new AtomicInteger();
        var pack = CollectionAdjoints.packPresentSequence(point, present.outputs().getFirst(),
                List.of("data", "offsets", "dimensions", "shape_offsets"), () -> "pack_" + n.getAndIncrement());
        var fields = new ArrayList<>(pack.outputs());
        fields.addAll(List.of(present.outputs().getFirst(), limit, x));
        var computed = StructuredOps.kernel(fields, List.of("value", "dx"), args -> {
            var body = recipe.bind(args.stream().map(Tensor::descriptor).toList());
            var value = TensorExpressions.inline(body, args).getFirst();
            var gradient = RuntimeAutograd.vjp(FunctionBody.recomputing(args, List.of(value)), 0, args,
                    Tensor.scalar(ScalarValue.float32(1)), List.of(args.size() - 1)).getFirst();
            return List.of(value, gradient);
        });
        var nativeFile = directory.resolve("packed-optional.synmodel");
        Artifacts.save(nativeFile, artifact(new Block(forward.inputs(), List.of(present, pack, computed), computed.outputs())));
        var nativeModel = Artifacts.load(nativeFile);
        var wire = directory.resolve("packed-optional.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);
        var absent = OptionalValue.empty(sequence);
        var seeded = OptionalValue.of(sequence, SequenceValue.of(FLOAT, List.of(HostValue.floats(SCALAR, 5))));
        var emptyPresent = OptionalValue.of(sequence, SequenceValue.of(FLOAT, List.of()));
        var four = HostValue.floats(SCALAR, 4);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, imported))
                try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var output = session.runValues(List.of(absent, HostValue.longs(SCALAR, 0), four));
                    assertTensor((HostValue) output.getFirst(), SCALAR, 16);
                    assertTensor((HostValue) output.getLast(), SCALAR, 8);
                    output = session.runValues(List.of(absent, HostValue.longs(SCALAR, 2), four));
                    assertTensor((HostValue) output.getFirst(), SCALAR, 8);
                    assertTensor((HostValue) output.getLast(), SCALAR, 2);
                    output = session.runValues(List.of(seeded, HostValue.longs(SCALAR, 0), four));
                    assertTensor((HostValue) output.getFirst(), SCALAR, 10);
                    assertTensor((HostValue) output.getLast(), SCALAR, 0);
                    assertThrows(IllegalArgumentException.class,
                            () -> session.runValues(List.of(emptyPresent, HostValue.longs(SCALAR, 0), four)));
                }
        }
        OnnxConformance.checkNativeExport(wire, "native-packed-optional-control");
    }

    @Test void exportsNativeRaggedSequenceMapJacobiansWithoutExtensions() throws Exception {
        var element = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()));
        var rows = new Port("rows", new ValueType.Sequence(element));
        var scale = new Port("scale", FLOAT);
        var item = Tensor.input(element.descriptor());
        var weight = Tensor.input(DataType.FLOAT32, SCALAR);
        var row = FunctionBody.recomputing(List.of(item, weight), List.of(item.mul(weight), item.mul(item)));
        var names = new AtomicInteger();
        var region = StructuredAdjoints.sequenceJacobianAt(List.of(rows), List.of(scale), List.of(0, 1),
                List.of("drows", "dscale"), (sequences, captures) -> {
                    var mapped = PackedSequenceOps.map(sequences, captures, row);
                    return mapped.getFirst().data().add(mapped.getLast().data().sum());
                }, () -> "adjoint_" + names.getAndIncrement());
        var saved = directory.resolve("mapped-jacobians.synmodel");
        Artifacts.save(saved, artifact(region));
        var nativeModel = Artifacts.load(saved);
        var export = directory.resolve("mapped-jacobians.onnx");
        Onnx.write(export, nativeModel);
        var imported = Onnx.read(export);
        var point = SequenceValue.of(element, List.of(HostValue.floats(Shape.of(2), 2, -1),
                HostValue.floats(Shape.of(0, 3)), HostValue.floats(SCALAR, 5)));
        var empty = SequenceValue.of(element, List.of());
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, imported))
                try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var result = session.runValues(List.of(point, HostValue.floats(SCALAR, 3)));
                    var members = ((SequenceValue) result.getFirst()).elements();
                    assertEquals(3, members.size(), backend);
                    assertTensor((HostValue) members.getFirst(), Shape.of(3, 2), 7, -2, 4, 1, 4, -2);
                    assertTensor((HostValue) members.get(1), Shape.of(3, 0, 3));
                    assertTensor((HostValue) members.getLast(), Shape.of(3), 10, 10, 13);
                    assertTensor((HostValue) result.getLast(), Shape.of(3), 2, -1, 5);
                    result = session.runValues(List.of(empty, HostValue.floats(SCALAR, 9)));
                    assertEquals(List.of(), ((SequenceValue) result.getFirst()).elements(), backend);
                    assertTensor((HostValue) result.getLast(), Shape.of(0));
                }
        }
        OnnxConformance.checkNativeExport(export, "native-sequence-map-jacobians");
    }

    private static void assertIndexTensor(HostValue value, Shape shape, long... expected) {
        assertEquals(shape, value.descriptor().shape());
        assertArrayEquals(expected, value.toLongArray());
    }

    private static void assertTensor(HostValue value, Shape shape, float... expected) {
        assertEquals(shape, value.descriptor().shape());
        assertArrayEquals(expected, value.toFloatArray());
    }

    private static ModelArtifact artifact(Block root) {
        var schema = new StateSchema(List.of());
        return new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph, boolean external) throws Exception {
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(10).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18)).build().toByteArray());
        var nativeFile = directory.resolve("model.synmodel");
        var imported = Onnx.read(source);
        Artifacts.save(nativeFile, imported);
        var restored = Artifacts.load(nativeFile);
        assertEquals(Artifacts.programFingerprint(imported.program()), Artifacts.programFingerprint(restored.program()));
        var export = directory.resolve("export.onnx");
        Onnx.write(export, restored, external ? Onnx.WeightStorage.EXTERNAL : Onnx.WeightStorage.EMBEDDED);
        if (external) {
            try (var stream = Files.newInputStream(export)) {
                var tensor = ModelProto.parseFrom(stream).getGraph().getInitializer(0);
                assertEquals(TensorProto.DataLocation.EXTERNAL, tensor.getDataLocation());
            }
        }
        return List.of(restored, Onnx.read(export));
    }

    private static void assertSequence(SequenceValue sequence, float... expected) {
        assertEquals(expected.length, sequence.elements().size());
        for (int i = 0; i < expected.length; i++)
            assertArrayEquals(new float[] { expected[i] }, ((HostValue) sequence.elements().get(i)).toFloatArray());
    }

    private static ValueType.Tensor tensor(DataType dtype, long... shape) {
        return new ValueType.Tensor(new TensorDescriptor(dtype, Shape.of(shape)));
    }
    private static io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto port(String name, ValueType type) {
        return OnnxValueTypes.port(name, type);
    }
    private static NodeProto.Builder node(String kind, String output, String... inputs) {
        return NodeProto.newBuilder().setOpType(kind).addOutput(output).addAllInput(List.of(inputs));
    }
    private static AttributeProto integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INT).setI(value).build();
    }
    private static AttributeProto graph(String name, GraphProto.Builder value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.GRAPH).setG(value).build();
    }
}
