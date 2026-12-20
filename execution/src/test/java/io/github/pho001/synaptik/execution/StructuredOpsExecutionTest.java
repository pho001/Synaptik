package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.CollectionAdjoints;
import io.github.pho001.synaptik.artifact.GraphAnnotations;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.SequenceAdjoints;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredAdjoints;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.StructuredRandom;
import io.github.pho001.synaptik.artifact.StructuredValueReplay;
import io.github.pho001.synaptik.artifact.ValueLayoutOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.autograd.RuntimeAutograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.trace.TraceContext;
import java.io.DataInputStream;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

class StructuredOpsExecutionTest {
    private static final Shape SCALAR = Shape.scalar();
    private static final ValueType.Tensor FLOAT = type(DataType.FLOAT32, SCALAR);
    private static final ValueType.Tensor ANY_FLOAT = type(DataType.FLOAT32, Shape.unranked());
    private static final ValueType.Tensor BOOL = type(DataType.BOOL, SCALAR);
    private static final ValueType.Tensor INDEX = type(DataType.INT64, SCALAR);
    private static final ValueType.Sequence ROWS = new ValueType.Sequence(ANY_FLOAT);

    @TempDir Path directory;

    @Test void packedIntervalsCheckTheLastRepresentableAddressWithoutWrapping() {
        var member = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())));
        var start = Tensor.input(INDEX.descriptor());
        var end = SequenceAdjoints.segmentEnd(member, start);
        var addresses = SequenceAdjoints.segmentAddresses(member, start, end);
        var data = HostValue.floats(Shape.of(2), 17, 19);
        long max = Long.MAX_VALUE;
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var fn = Execution.on(runtime).function(end, addresses).inputs(member, start).compilePolymorphic()) {
            var last = fn.run(List.of(data, HostValue.longs(SCALAR, max - 2)));
            assertArrayEquals(new long[]{max}, last.getFirst().toLongArray(), backend);
            assertArrayEquals(new long[]{max - 2, max - 1}, last.getLast().toLongArray(), backend);
            assertThrows(IllegalArgumentException.class, () -> fn.run(List.of(data, HostValue.longs(SCALAR, max - 1))), backend);
            var empty = HostValue.floats(Shape.of(0));
            assertArrayEquals(new long[]{max}, fn.run(List.of(empty, HostValue.longs(SCALAR, max))).getFirst().toLongArray(), backend);
            assertThrows(IllegalArgumentException.class, () -> fn.run(List.of(empty, HostValue.longs(SCALAR, -1))), backend);
        }
    }

    @Test void aStateOnlyRandomKernelRunsBeforeTheNextKernelAfterColdLoad() throws Exception {
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var rng = GraphRngState.fromTensor(cursor);
        var schema = new StateSchema(List.of(new StateEntry("cursor", StateRole.RNG, cursor.descriptor())));
        var reads = Map.of("cursor", cursor);
        var links = Map.of("cursor", "cursor");
        var hidden = RandomOps.uniform(Shape.of(3), DataType.FLOAT32, rng);
        var effect = StatefulTraining.capture(schema, Map.of(), reads, Map.of(), Map.of("cursor", hidden.nextState().tensor()));
        var skip = new Kernel(List.of(), List.of(), effect.graph(), Map.of(), links);
        var entry = StructuredOps.randomState(schema.entry("cursor"), "entry_rng");
        var draw = RandomOps.uniform(Shape.of(4), DataType.FLOAT32, rng);
        var value = new Port("samples", new ValueType.Tensor(draw.output().descriptor()));
        var visible = StatefulTraining.capture(schema, Map.of(), reads, Map.of("samples", draw.output()),
                Map.of("cursor", draw.nextState().tensor()));
        var publish = new Kernel(List.of(), List.of(value), visible.graph(), Map.of(), links);
        var program = ModelProgram.structured(new StructuredGraph(new Block(List.of(), List.of(skip, entry, publish),
                List.of(value, entry.outputs().getFirst())), schema));
        var baseline = ModelProgram.structured(new StructuredGraph(new Block(List.of(), List.of(publish), List.of(value)), schema));
        var initial = StateSnapshot.of(schema, Map.of("cursor", HostValue.longs(Shape.of(2), 391, 5).toByteArray()));
        var advanced = StateSnapshot.of(schema, Map.of("cursor", HostValue.longs(Shape.of(2), 391, 8).toByteArray()));
        var file = directory.resolve("random-effect.synmodel");
        Artifacts.save(file, new ModelArtifact(program, initial));
        try (var input = new DataInputStream(Files.newInputStream(file))) {
            input.readLong();
            assertEquals(24, input.readInt());
        }
        var cold = Artifacts.load(file);
        assertEquals(Artifacts.programFingerprint(program), Artifacts.programFingerprint(cold.program()));
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var actual = Execution.on(runtime).load(cold).compileInference();
                var expected = Execution.on(runtime).load(new ModelArtifact(baseline, advanced)).compileInference()) {
            var outputs = actual.run(List.of());
            assertArrayEquals(expected.run(List.of()).getFirst().toByteArray(), outputs.getFirst().toByteArray(), backend);
            assertArrayEquals(new long[]{391, 8}, outputs.get(1).toLongArray(), backend);
            assertArrayEquals(new long[]{391, 12}, actual.snapshot().data("cursor").toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    @Test void rebindsExplicitDrawCursorWithoutWritingItsFormerSessionSlot() {
        var template = Tensor.input(DataType.FLOAT32,
                Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())));
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var slot = new StateEntry("stream", StateRole.RNG, cursor.descriptor());
        var schema = new StateSchema(List.of(slot));
        var draw = RandomOps.draw(template.descriptor().shape(), DataType.FLOAT32, false, 0, 1, Optional.empty(),
                template, GraphRngState.fromTensor(cursor));
        var templatePort = new Port("template", new ValueType.Tensor(template.descriptor()));
        var cursorPort = new Port("cursor", new ValueType.Tensor(cursor.descriptor()));
        var samples = new Port("samples", new ValueType.Tensor(draw.output().descriptor()));
        var capture = StatefulTraining.capture(schema, Map.of(templatePort.name(), template),
                Map.of(slot.name(), cursor), Map.of(samples.name(), draw.output()),
                Map.of(slot.name(), draw.nextState().tensor()));
        var implicit = new Kernel(List.of(templatePort.name()), List.of(samples), capture.graph(), Map.of(),
                Map.of(slot.name(), slot.name()));
        var fresh = new AtomicInteger();
        var point = new Port("point", type(DataType.FLOAT32, Shape.of(5)));
        assertTrue(StructuredValueReplay.rebindRegion(implicit, Map.of(templatePort.name(), templatePort)::get,
                Map.of(templatePort.name(), point)::get, List.of("not_replayed"),
                () -> "rng_" + fresh.getAndIncrement()).isEmpty());

        var explicit = StructuredRandom.threadEffect(implicit, slot, cursorPort.name(),
                Map.of(templatePort.name(), templatePort), () -> "rng_" + fresh.getAndIncrement());
        var formals = Map.of(templatePort.name(), templatePort, cursorPort.name(), cursorPort);
        var actuals = Map.of(templatePort.name(), point, cursorPort.name(), cursorPort);
        var rebound = StructuredValueReplay.rebindRegion(explicit.steps().getFirst(), formals::get, actuals::get,
                List.of("new_samples", "new_cursor"), () -> "rng_" + fresh.getAndIncrement()).orElseThrow();
        assertEquals(point.type(), rebound.outputs().getFirst().type());
        var root = new Block(List.of(templatePort, point, cursorPort), List.of(explicit.steps().getFirst(), rebound),
                List.of(explicit.outputs().getLast(), rebound.outputs().getLast()));
        var program = ModelProgram.structured(new StructuredGraph(root, schema));
        var initial = StateSnapshot.of(schema, Map.of(slot.name(), HostValue.longs(Shape.of(2), 997, 11).toByteArray()));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(new ModelArtifact(program, initial)).compileInference()) {
            var outputs = session.run(List.of(HostValue.floats(Shape.of(3), 0, 0, 0),
                    HostValue.floats(Shape.of(5), 0, 0, 0, 0, 0), HostValue.longs(Shape.of(2), 391, 5)));
            assertArrayEquals(new long[]{391, 8}, outputs.getFirst().toLongArray());
            assertArrayEquals(new long[]{391, 10}, outputs.getLast().toLongArray());
            assertArrayEquals(new long[]{997, 11}, session.snapshot().data(slot.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
        }
    }

    @Test void denseRowReadsRestoredLogicalStateWithoutShadowingALexicalOperand() throws Exception {
        var x = new Port("x", FLOAT);
        var active = new Port("active", BOOL);
        var gain = new Port("gain", FLOAT);
        var local = new StateEntry("row_gain", StateRole.BUFFER, new TensorDescriptor(NarrowInteger.UINT8, SCALAR));
        var stored = new StateEntry(gain.name(), local.role(), local.descriptor());
        var weight = Tensor.input(local.descriptor());
        var input = Tensor.input(FLOAT.descriptor());
        var outer = Tensor.input(FLOAT.descriptor());
        var result = input.mul(weight.cast(DataType.FLOAT32)).mul(outer);
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(result)).withInputs(List.of(input, weight, outer)),
                new StateSchema(List.of(local)), Map.of(local.name(), weight), Map.of());
        var scaled = new Port("scaled", FLOAT);
        var useState = new Kernel(List.of(x.name(), gain.name()), List.of(scaled), graph, Map.of(), Map.of(local.name(), stored.name()));
        var branch = StructuredOps.conditional(active, new Block(List.of(), List.of(useState), List.of(scaled)),
                new Block(List.of(), List.of(), List.of(x)), List.of("selected"));
        var row = StructuredAdjoints.denseRow(new Block(List.of(x, active), List.of(branch), branch.outputs()),
                List.of(x.name(), active.name())).orElseThrow();
        var read = row.readState(() -> "saved_gain").orElseThrow();
        var inputs = List.of(x, active, gain);
        var replay = StructuredOps.kernel(List.of(x, active, gain, read.outputs().getFirst()), List.of("value", "dx"), args -> {
            var closed = row.bind(args.stream().map(Tensor::descriptor).toList());
            var value = TensorExpressions.inline(closed, args).getFirst();
            var derivative = RuntimeAutograd.vjp(closed, 0, args, Tensor.scalar(ScalarValue.float32(1)), List.of(0)).getFirst();
            return List.of(value, derivative);
        });
        var schema = new StateSchema(List.of(stored));
        var program = ModelProgram.structured(new StructuredGraph(new Block(inputs, List.of(read, replay), replay.outputs()), schema));
        var initial = StateSnapshot.of(schema, Map.of(stored.name(), HostValue.copyOf(stored.descriptor(),
                MemorySegment.ofArray(new int[]{251})).toByteArray()));
        var replaced = StateSnapshot.of(schema, Map.of(stored.name(), HostValue.copyOf(stored.descriptor(),
                MemorySegment.ofArray(new int[]{2})).toByteArray()));
        var path = directory.resolve("dense-row-state.synmodel");
        Artifacts.save(path, new ModelArtifact(program, initial));
        var model = Artifacts.load(path);
        var xValue = HostValue.floats(SCALAR, 3);
        var lexical = HostValue.floats(SCALAR, 7);
        var selected = List.of(xValue, HostValue.copyOf(BOOL.descriptor(), new byte[]{1}), lexical);
        var skipped = List.of(xValue, HostValue.copyOf(BOOL.descriptor(), new byte[]{0}), lexical);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            assertArrayEquals(new float[]{5271, 1757}, rowScalars(session.run(selected)), 0, backend);
            session.restore(replaced);
            assertArrayEquals(new float[]{42, 14}, rowScalars(session.run(selected)), 0, backend);
            assertArrayEquals(new float[]{3, 1}, rowScalars(session.run(skipped)), 0, backend);
            assertArrayEquals(replaced.data(stored.name()).toArray(ValueLayout.JAVA_BYTE),
                    session.snapshot().data(stored.name()).toArray(ValueLayout.JAVA_BYTE), backend);
        }
    }

    @Test void reboundFixedBranchUsesReplacementShapeAndRestoredStateInJacobian() {
        var formal = new Port("capture", ANY_FLOAT);
        var actual = new Port("replacement", type(DataType.FLOAT32, Shape.of(2)));
        var condition = new Port("branch", BOOL);
        var x = new Port("x", actual.type());
        var calibration = new Port("calibration", ANY_FLOAT);
        var slot = new StateEntry("local_gain", StateRole.BUFFER, FLOAT.descriptor());
        var stored = new StateEntry("stored_gain", slot.role(), slot.descriptor());
        var gain = Tensor.input(slot.descriptor());
        var capture = Tensor.input(ANY_FLOAT.descriptor());
        var scaled = capture.mul(gain);
        var shape = RuntimeShapeOps.shape(scaled);
        var state = StateCapture.capture(CaptureRequest.forward(List.of(scaled, shape)).withInputs(List.of(capture, gain)),
                new StateSchema(List.of(slot)), Map.of(slot.name(), gain), Map.of());
        var outputs = List.of(new Port("scaled", new ValueType.Tensor(scaled.descriptor())),
                new Port("shape", new ValueType.Tensor(shape.descriptor())));
        var weighted = new Kernel(List.of(formal.name()), outputs, state, Map.of(), Map.of(slot.name(), stored.name()));
        var description = new GraphAnnotations.Node("scale", "", Map.of(), List.of());
        var annotations = new GraphAnnotations(Map.of(0, description), List.of(), Optional.of(state.graph().graph()));
        var annotated = new StructuredGraph.Annotated(weighted, annotations, List.of());
        var unweighted = StructuredOps.kernel(List.of(formal), List.of("raw", "raw_shape"),
                args -> List.of(args.getFirst(), RuntimeShapeOps.shape(args.getFirst())));
        var quantization = new GraphAnnotations.Quantization("scaled", Map.of("SCALE_TENSOR", calibration.name(),
                "ZERO_POINT_TENSOR", "shape"));
        var original = StructuredOps.conditional(condition, new Block(List.of(), List.of(annotated), outputs,
                        Optional.empty(), List.of(quantization)),
                new Block(List.of(), List.of(unweighted), unweighted.outputs()), List.of("coefficient", "extents"));
        var fresh = new AtomicInteger();
        var formals = Map.of(formal.name(), formal, condition.name(), condition, calibration.name(), calibration);
        var point = Map.of(formal.name(), actual, condition.name(), condition, calibration.name(), x);
        var rebound = assertInstanceOf(StructuredGraph.If.class, StructuredValueReplay.rebindRegion(original,
                formals::get, point::get, List.of("fixed_coefficient", "fixed_extents"),
                () -> "rebound_" + fresh.getAndIncrement()).orElseThrow());
        assertEquals(1, rebound.whenTrue().steps().size());
        var scoped = assertInstanceOf(StructuredGraph.Annotated.class, rebound.whenTrue().steps().getFirst());
        var reboundKernel = assertInstanceOf(Kernel.class, scoped.operation());
        assertEquals(weighted.stateNames(), reboundKernel.stateNames());
        assertEquals(state.bindings(), reboundKernel.graph().bindings());
        assertEquals(annotations.nodes(), scoped.descriptions().nodes());
        assertEquals(reboundKernel.graph().graph().graph(), scoped.descriptions().exportGraph().orElseThrow());
        assertEquals(List.of(new GraphAnnotations.Quantization(reboundKernel.outputs().getFirst().name(),
                        Map.of("SCALE_TENSOR", x.name(), "ZERO_POINT_TENSOR", reboundKernel.outputs().getLast().name()))),
                rebound.whenTrue().quantization());
        assertEquals(actual.type(), rebound.outputs().getFirst().type());
        assertEquals(type(DataType.INT64, Shape.of(1)), rebound.outputs().getLast().type());

        var operands = List.of(x, rebound.outputs().getFirst(), rebound.outputs().getLast());
        var objective = StructuredOps.kernel(operands, List.of("objective"),
                args -> List.of(args.getFirst().mul(args.get(1).add(args.get(2).cast(DataType.FLOAT32)))));
        var jacobian = StructuredAdjoints.jacobianAt(new Block(operands, List.of(objective), objective.outputs()),
                operands, List.of(0), List.of("dx"), () -> "rebound_" + fresh.getAndIncrement()).orElseThrow();
        var steps = new java.util.ArrayList<StructuredGraph.Step>();
        steps.add(rebound);
        steps.addAll(jacobian.steps());
        var schema = new StateSchema(List.of(stored));
        var root = new Block(List.of(x, actual, condition), steps, jacobian.outputs());
        var program = ModelProgram.structured(new StructuredGraph(root, schema));
        var initial = StateSnapshot.of(schema, Map.of(stored.name(), scalar(2).toByteArray()));
        var restored = StateSnapshot.of(schema, Map.of(stored.name(), scalar(4).toByteArray()));
        var input = HostValue.floats(Shape.of(2), 7, 11);
        var replacement = HostValue.floats(Shape.of(2), 3, 5);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(new ModelArtifact(program, initial)).compileInference()) {
            assertArrayEquals(new float[]{8, 0, 0, 12}, session.run(List.of(input, replacement, bool(true))).getFirst().toFloatArray());
            session.restore(restored);
            assertArrayEquals(new float[]{14, 0, 0, 22}, session.run(List.of(input, replacement, bool(true))).getFirst().toFloatArray());
            assertArrayEquals(new float[]{5, 0, 0, 7}, session.run(List.of(input, replacement, bool(false))).getFirst().toFloatArray());
            assertArrayEquals(restored.data(stored.name()).toArray(ValueLayout.JAVA_BYTE),
                    session.snapshot().data(stored.name()).toArray(ValueLayout.JAVA_BYTE));
        }
    }

    @Test void reboundFixedBranchRefinesInferredExtentsButKeepsDeclaredOutputConstraints() {
        var choose = new Port("choose", BOOL);
        var one = new StaticDimension(1);
        var two = new StaticDimension(2);
        var left = new Port("left", new ValueType.Text(Shape.ofDimensions(
                new DynamicDimension("left_rows"), new DynamicDimension("left_width"), one)));
        var right = new Port("right", new ValueType.Text(Shape.ofDimensions(
                new DynamicDimension("right_rows"), new DynamicDimension("right_width"), one)));
        var shape = Shape.of(1, 2, 1);
        var concrete = new ValueType.Text(shape);
        var nextLeft = new Port("next_left", concrete);
        var nextRight = new Port("next_right", concrete);
        var formals = Map.of(choose.name(), choose, left.name(), left, right.name(), right);
        var point = Map.of(choose.name(), choose, left.name(), nextLeft, right.name(), nextRight);
        var fresh = new AtomicInteger();
        var original = StructuredOps.conditional(choose, new Block(List.of(), List.of(), List.of(left)),
                new Block(List.of(), List.of(), List.of(right)), List.of("value"));
        var inferred = StructuredValueReplay.rebindRegion(original, formals::get, point::get, List.of("result"),
                () -> "branch_" + fresh.getAndIncrement()).orElseThrow();
        assertEquals(concrete, inferred.outputs().getFirst().type());

        var declared = new ValueType.Text(Shape.ofDimensions(new DynamicDimension("result_rows"), two,
                DimensionExpressions.unknown(1, Optional.of(two))));
        var pinned = new StructuredGraph.If(choose.name(), original.whenTrue(), original.whenFalse(),
                List.of(new Port("value", declared)));
        var rebound = StructuredValueReplay.rebindRegion(pinned, formals::get, point::get, List.of("result"),
                () -> "branch_" + fresh.getAndIncrement()).orElseThrow();
        assertEquals(declared, rebound.outputs().getFirst().type());
        var count = ValueLayoutOps.size(rebound.outputs().getFirst(), "count");
        var model = artifact(new Block(List.of(choose, nextLeft, nextRight), List.of(rebound, count), count.outputs()));
        var words = StringTensorValue.of(shape, List.of("one", "two"));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var result = session.runValues(List.of(bool(true), words, words)).getFirst();
            assertArrayEquals(new long[]{2}, assertInstanceOf(HostValue.class, result).toLongArray(), backend);
        }

        // The inferred join alone would accept both widths; the outer declaration does not.
        var tooWide = new Port("too_wide", new ValueType.Text(Shape.of(1, 3, 1)));
        var invalid = Map.of(choose.name(), choose, left.name(), tooWide, right.name(), nextRight);
        assertTrue(StructuredValueReplay.rebindRegion(pinned, formals::get, invalid::get, List.of("invalid"),
                () -> "branch_" + fresh.getAndIncrement()).isEmpty());
    }

    @Test void rebindsRankVaryingLoopCarryAndKeepsItsExecutedDropoutTape() {
        var original = Tensor.input(DataType.FLOAT32, Shape.of(3));
        var replacement = Tensor.input(DataType.FLOAT32, Shape.of(1, 2));
        var originalScale = Tensor.input(DataType.FLOAT32, Shape.of(1));
        var replacementScale = Tensor.input(FLOAT.descriptor());
        var limit = Tensor.input(INDEX.descriptor());
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var iteration = Tensor.input(limit.descriptor());
        var active = Tensor.input(BOOL.descriptor());
        var carry = Tensor.input(ANY_FLOAT.descriptor());
        var state = Tensor.input(cursor.descriptor());
        var scale = Tensor.input(originalScale.descriptor());
        var draw = GraphRngState.fromTensor(state).dropout(carry, .5);
        var flat = RuntimeShapeOps.reshape(draw.output(), RuntimeAutograd.elements(draw.output()).expandDims(0), true);
        var next = Tensor.concat(0, flat.mul(scale), Tensor.full(Shape.of(1), ScalarValue.float32(1)));
        var body = FunctionBody.recomputing(List.of(iteration, active, carry, state, scale),
                List.of(active, next, draw.nextState().tensor()));
        var initial = RuntimeControlOps.loop(limit, Tensor.scalar(ScalarValue.bool(true)),
                List.of(original, cursor), List.of(originalScale), body, true, true);
        var primal = RuntimeControlOps.primalResults(initial.getFirst());
        var point = Map.of(original, replacement, originalScale, replacementScale);
        assertThrows(IllegalArgumentException.class, () -> TensorExpressions.reinfer(primal,
                Map.of(original, replacement, primal.getLast(), Tensor.input(primal.getLast().descriptor()))));
        var rebound = TensorExpressions.reinfer(primal, point);
        assertEquals(primal.size(), rebound.size());
        var operation = assertInstanceOf(StructuredOperation.RuntimeLoop.class,
                rebound.getFirst().provenance().orElseThrow().producer().operation());
        assertEquals(carry.descriptor(), operation.body().inputDescriptors().get(2));
        assertEquals(replacementScale.descriptor(), operation.body().inputDescriptors().getLast());

        var arguments = List.of(limit, replacement, cursor, replacementScale);
        var objective = FunctionBody.recomputing(arguments, List.of(rebound.getFirst()));
        var derivative = RuntimeAutograd.jacobian(objective, 0, arguments, List.of(1)).getFirst();
        var data = HostValue.floats(Shape.of(1, 2), 5, 7);
        // For key zero, counters -1 and 1 retain lanes [0,1] and [0,0,1] respectively.
        var start = HostValue.longs(Shape.of(2), 0, -1);
        var shapes = List.of(Shape.of(1, 2), Shape.of(3), Shape.of(4));
        var jacobianShapes = List.of(Shape.of(1, 2, 1, 2), Shape.of(3, 1, 2), Shape.of(4, 1, 2));
        float[][] values = {{5, 7}, {0, 42, 1}, {0, 0, 6, 1}};
        float[][] jacobians = {{1, 0, 0, 1}, {0, 0, 0, 6, 0, 0}, new float[8]};
        long[] counters = {-1, 1, 4};
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).function(rebound.getFirst(), rebound.get(1), derivative)
                        .inputs(arguments).compilePolymorphic()) {
            for (int steps = 0; steps < shapes.size(); steps++) {
                var result = session.run(List.of(HostValue.longs(SCALAR, steps), data, start, scalar(3)));
                assertEquals(shapes.get(steps), result.getFirst().descriptor().shape(), backend);
                assertArrayEquals(values[steps], result.getFirst().toFloatArray(), 0, backend);
                assertArrayEquals(new long[]{0, counters[steps]}, result.get(1).toLongArray(), backend);
                assertEquals(jacobianShapes.get(steps), result.getLast().descriptor().shape(), backend);
                assertArrayEquals(jacobians[steps], result.getLast().toFloatArray(), 0, backend);
            }
        }
    }

    @Test void reboundLoopUnwrapsItsPublishedCarryEvenWithoutAnIteration() {
        var anyText = new ValueType.Text(Shape.unranked());
        var limit = new Port("limit", INDEX);
        var initial = new Port("initial", new ValueType.OptionalValue(anyText));
        var iteration = new Port("iteration", INDEX);
        var condition = new Port("condition", BOOL);
        var carry = new Port("carry", initial.type());
        var body = new Block(List.of(iteration, condition, carry), List.of(), List.of(condition, carry));
        var loop = new StructuredGraph.Loop(Optional.of(limit.name()), Optional.empty(), List.of(initial.name()), body,
                List.of(new Port("last", anyText)));
        var value = StringTensorValue.of(Shape.of(2), List.of("first", "second"));
        var replacement = new Port("point", new ValueType.OptionalValue(value.type()));
        var original = Map.of(limit.name(), limit, initial.name(), initial);
        var actual = Map.of(limit.name(), limit, initial.name(), replacement);
        var fresh = new AtomicInteger();
        var rebound = StructuredValueReplay.rebindRegion(loop, original::get, actual::get, List.of("last_at_point"),
                () -> "loop_" + fresh.getAndIncrement()).orElseThrow();
        var model = artifact(new Block(List.of(limit, replacement), List.of(rebound), rebound.outputs()));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var zero = HostValue.longs(SCALAR, 0);
            var published = session.runValues(List.of(zero, OptionalValue.of(value.type(), value))).getFirst();
            assertEquals(value.strings(), assertInstanceOf(StringTensorValue.class, published).strings());
            assertThrows(IllegalArgumentException.class,
                    () -> session.runValues(List.of(zero, OptionalValue.empty(value.type()))));
        }
    }

    @Test void reboundInvariantLoopCarryResolvesEmptyComputedHistoryAndKeepsItsDeclaration() {
        var anyText = new ValueType.Text(Shape.unranked());
        var limit = new Port("limit", INDEX);
        var initial = new Port("initial", anyText);
        var iteration = new Port("iteration", INDEX);
        var condition = new Port("condition", BOOL);
        var carry = new Port("carry", anyText);
        var next = new StructuredGraph.Builtin(Kind.IDENTITY, List.of(carry.name()),
                List.of(new Port("next", anyText)), 0, false);
        var emission = ValueLayoutOps.transpose(carry, Optional.empty(), "emission");
        var item = emission.outputs().getFirst();
        var body = new Block(List.of(iteration, condition, carry), List.of(next, emission),
                List.of(condition, next.outputs().getFirst(), item, item, item));
        var declaration = new ValueType.Text(Shape.ofDimensions(new DynamicDimension("declared_visits"),
                Shape.of(3).dimension(0), Shape.of(2).dimension(0)));
        var rows = new ValueType.Sequence(new ValueType.Text(Shape.of(3, 2)));
        var loop = new StructuredGraph.Loop(Optional.of(limit.name()), Optional.empty(), List.of(initial.name()), body,
                List.of(new Port("last", anyText), new Port("history", anyText), new Port("declared", declaration),
                        new Port("rows", rows)));

        var value = StringTensorValue.of(Shape.of(2, 3), List.of("a", "b", "c", "d", "e", "f"));
        var replacement = new Port("point", value.type());
        var original = Map.of(limit.name(), limit, initial.name(), initial);
        var actual = Map.of(limit.name(), limit, initial.name(), replacement);
        var fresh = new AtomicInteger();
        var rebound = StructuredValueReplay.rebindRegion(loop, original::get, actual::get,
                List.of("last_at_point", "history_at_point", "declared_at_point", "rows_at_point"),
                () -> "loop_" + fresh.getAndIncrement()).orElseThrow();
        assertEquals(replacement.type(), rebound.outputs().getFirst().type());
        assertEquals(declaration, rebound.outputs().get(2).type());
        assertEquals(rows, rebound.outputs().getLast().type());

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(artifact(new Block(List.of(limit, replacement),
                     List.of(rebound), rebound.outputs()))).compileInference()) {
            var zero = session.runValues(List.of(HostValue.longs(SCALAR, 0), value));
            assertEquals(Shape.of(0, 3, 2), assertInstanceOf(StringTensorValue.class, zero.get(1)).shape());
            assertEquals(Shape.of(0, 3, 2), assertInstanceOf(StringTensorValue.class, zero.get(2)).shape());
            assertTrue(assertInstanceOf(SequenceValue.class, zero.getLast()).elements().isEmpty());
            var visited = session.runValues(List.of(HostValue.longs(SCALAR, 2), value));
            assertEquals(value.strings(), assertInstanceOf(StringTensorValue.class, visited.getFirst()).strings());
            var history = assertInstanceOf(StringTensorValue.class, visited.get(1));
            assertEquals(Shape.of(2, 3, 2), history.shape());
            assertEquals(List.of("a", "d", "b", "e", "c", "f", "a", "d", "b", "e", "c", "f"), history.strings());
            var members = assertInstanceOf(SequenceValue.class, visited.getLast()).elements();
            assertEquals(2, members.size());
            for (var member : members) {
                var text = assertInstanceOf(StringTensorValue.class, member);
                assertEquals(Shape.of(3, 2), text.shape());
                assertEquals(List.of("a", "d", "b", "e", "c", "f"), text.strings());
            }
        }
    }

    @Test void stagedPlainScanPublishesDormantAndAliasedHistories() {
        var slice = Tensor.input(FLOAT.descriptor());
        var negative = slice.neg();
        var body = ScanBody.replay(List.of(), List.of(slice), List.of(), List.of(), List.of(slice),
                List.of(negative, slice, negative));
        var sequence = Tensor.input(DataType.FLOAT32, Shape.of(3));
        var scanResult = Scan.apply(List.of(), List.of(sequence), List.of(), body, true);
        var capture = GraphCapture.capture(CaptureRequest.forward(List.of(scanResult.residuals().getFirst()))
                .withInputs(List.of(sequence)));
        var scan = assertInstanceOf(GraphOperation.Scan.class, capture.graph().nodes().getFirst().operation());

        var staged = StructuredOps.stageScan(scan, List.of(sequence.descriptor()), List.of(1, 2, 3));
        var empty = HostValue.floats(Shape.of(0));
        var stagedEmpty = StructuredOps.stageScan(scan, List.of(empty.descriptor()), List.of(1));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var nonempty = new PolymorphicFunction(runtime, staged, ShapeBindings.empty(), TraceContext.disabled(), 1);
             var zeroTime = new PolymorphicFunction(runtime, stagedEmpty, ShapeBindings.empty(), TraceContext.disabled(), 1)) {
            var actual = nonempty.run(List.of(HostValue.floats(Shape.of(3), 2, -3, 7)));
            assertArrayEquals(new float[]{-2, 3, -7}, actual.get(0).toFloatArray());
            assertArrayEquals(new float[]{2, -3, 7}, actual.get(1).toFloatArray());
            assertArrayEquals(new float[]{-2, 3, -7}, actual.get(2).toFloatArray());
            var zero = zeroTime.run(List.of(empty)).getFirst();
            assertEquals(Shape.of(0), zero.descriptor().shape());
        }
    }

    @Test void differentiatesAPlainScanWithoutItsIntermediateHistory() {
        var slice = Tensor.input(FLOAT.descriptor());
        var squared = slice.mul(slice);
        var body = ScanBody.replay(List.of(), List.of(slice), List.of(), List.of(), List.of(squared.mul(squared)), List.of());
        var sequence = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var emission = Scan.apply(List.of(), List.of(sequence), List.of(), body, true).outputs().getFirst();
        var gradient = emission.sum().backward().get(sequence);
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(gradient)).withInputs(List.of(sequence)));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var run = new PolymorphicFunction(runtime, graph, ShapeBindings.empty(), TraceContext.disabled(), 1)) {
            var result = run.run(List.of(HostValue.floats(Shape.of(2), -3, 5))).getFirst();
            assertArrayEquals(new float[]{-108, 500}, result.toFloatArray());
        }
    }

    @Test void reboundBatchedScanUsesReplacementExtentsAndOnlyVisitsTheReversedPrefix() {
        var originalValues = new Port("input", type(DataType.FLOAT32, Shape.of(2, 3)));
        var originalLengths = new Port("lengths", type(DataType.INT64, Shape.of(2)));
        var value = new Port("value", FLOAT);
        var negate = StructuredOps.kernel(List.of(value), List.of("negative"), args -> List.of(args.getFirst().neg()));
        var scan = StructuredOps.scan(Optional.of(originalLengths), true, List.of(originalValues),
                List.of(1), List.of(true), List.of(1), List.of(false),
                new Block(List.of(value), List.of(negate), negate.outputs()), List.of("original"));
        var values = new Port("replacement", type(DataType.FLOAT32, Shape.of(3, 4)));
        var lengths = new Port("replacement_lengths", type(DataType.INT64, Shape.of(3)));
        var original = Map.of(originalValues.name(), originalValues, originalLengths.name(), originalLengths);
        var actual = Map.of(originalValues.name(), values, originalLengths.name(), lengths);
        var fresh = new AtomicInteger();
        var rebound = StructuredValueReplay.rebindRegion(scan, original::get, actual::get, List.of("result"),
                () -> "scan_" + fresh.getAndIncrement()).orElseThrow();
        var declared = type(DataType.FLOAT32,
                Shape.ofDimensions(new DynamicDimension("declared_batch"), Shape.of(3).dimension(0)));
        var pinned = new StructuredGraph.Scan(scan.lengths(), scan.batched(), scan.inputs(), scan.inputAxes(),
                scan.reverseInputs(), scan.outputAxes(), scan.reverseOutputs(), scan.body(),
                List.of(new Port("original", declared)));
        assertTrue(StructuredValueReplay.rebindRegion(pinned, original::get, actual::get, List.of("pinned"),
                () -> "scan_" + fresh.getAndIncrement()).isEmpty());
        var schema = new StateSchema(List.of());
        var program = ModelProgram.structured(new StructuredGraph(
                new Block(List.of(values, lengths), List.of(rebound), rebound.outputs()), schema));
        var nan = Float.NaN;
        var input = HostValue.floats(Shape.of(3, 4), nan, nan, nan, nan, 2, 3, nan, nan, 5, 7, 11, 13);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(new ModelArtifact(program, StateSnapshot.of(schema, Map.of())))
                        .compileInference()) {
            var result = session.run(List.of(input, HostValue.longs(Shape.of(3), 0, 2, 4))).getFirst();
            assertEquals(Shape.of(3, 4), result.descriptor().shape());
            assertArrayEquals(new float[]{0, 0, 0, 0, -3, -2, 0, 0, -13, -11, -7, -5}, result.toFloatArray(), 0);
        }
    }

    @Test void reboundBatchedScanSpecializesGenericMembersWithoutVisitingPadding() {
        var old = new Port("input", type(DataType.FLOAT32, Shape.of(2, 3, 3)));
        var lengths = new Port("lengths", type(DataType.INT64, Shape.of(2)));
        var member = new Port("member", ANY_FLOAT);
        var negate = StructuredOps.kernel(List.of(member), List.of("negative"), args -> List.of(args.getFirst().neg()));
        var scan = StructuredOps.scan(Optional.of(lengths), true, List.of(old), List.of(1), List.of(true),
                List.of(1), List.of(false), new Block(List.of(member), List.of(negate), negate.outputs()), List.of("history"));
        var replacement = new Port("replacement", type(DataType.FLOAT32, Shape.of(2, 3, 2, 1)));
        var declarations = Map.of(old.name(), old, lengths.name(), lengths);
        var actuals = Map.of(old.name(), replacement, lengths.name(), lengths);
        var fresh = new AtomicInteger();
        var rebound = StructuredValueReplay.rebindRegion(scan, declarations::get, actuals::get, List.of("out"),
                () -> "member_" + fresh.getAndIncrement()).orElseThrow();
        var pinned = new StructuredGraph.Scan(scan.lengths(), scan.batched(), scan.inputs(), scan.inputAxes(),
                scan.reverseInputs(), scan.outputAxes(), scan.reverseOutputs(), scan.body(),
                List.of(new Port("history", old.type())));
        assertTrue(StructuredValueReplay.rebindRegion(pinned, declarations::get, actuals::get, List.of("out"),
                () -> "pinned_" + fresh.getAndIncrement()).isEmpty());
        var model = artifact(new Block(List.of(replacement, lengths), List.of(rebound), rebound.outputs()));
        float nan = Float.NaN;
        var input = HostValue.floats(Shape.of(2, 3, 2, 1), nan, nan, nan, nan, nan, nan, 2, 3, 5, 7, nan, nan);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var result = session.run(List.of(input, HostValue.longs(Shape.of(2), 0, 2))).getFirst();
            assertEquals(Shape.of(2, 3, 2, 1), result.descriptor().shape());
            assertArrayEquals(new float[]{0, 0, 0, 0, 0, 0, -5, -7, -2, -3, 0, 0}, result.toFloatArray(), 0);
        }
    }

    @Test void reboundBatchedScanSpecializesAGenericCarryAndKeepsPinnedOutputs() {
        var old = new Port("initial", type(DataType.FLOAT32,
                Shape.ofDimensions(Shape.of(2).dimension(0), new DynamicDimension("old_width"))));
        var stream = new Port("stream", type(DataType.FLOAT32, Shape.of(2, 3)));
        var lengths = new Port("lengths", type(DataType.INT64, Shape.of(2)));
        var state = new Port("state", ANY_FLOAT);
        var item = new Port("item", FLOAT);
        var update = StructuredOps.kernel(List.of(state, item), List.of("next"),
                args -> List.of(args.getFirst().neg().add(args.getLast())));
        var scan = StructuredOps.scan(Optional.of(lengths), true, List.of(old, stream), List.of(1), List.of(true),
                List.of(), List.of(), new Block(List.of(state, item), List.of(update), update.outputs()), List.of("last"));
        var shape = Shape.of(2, 2, 2);
        var point = new Port("point", type(DataType.FLOAT32, shape));
        var declarations = Map.of(old.name(), old, stream.name(), stream, lengths.name(), lengths);
        var actuals = Map.of(old.name(), point, stream.name(), stream, lengths.name(), lengths);
        var fresh = new AtomicInteger();
        var rebound = StructuredValueReplay.rebindRegion(scan, declarations::get, actuals::get,
                List.of("result"), () -> "carry_" + fresh.getAndIncrement()).orElseThrow();
        var pinned = new StructuredGraph.Scan(scan.lengths(), scan.batched(), scan.inputs(), scan.inputAxes(),
                scan.reverseInputs(), scan.outputAxes(), scan.reverseOutputs(), scan.body(),
                List.of(new Port("last", type(DataType.FLOAT32, Shape.of(2, 2)))));
        assertTrue(StructuredValueReplay.rebindRegion(pinned, declarations::get, actuals::get,
                List.of("pinned"), () -> "carry_" + fresh.getAndIncrement()).isEmpty());
        var model = artifact(new Block(List.of(point, stream, lengths), List.of(rebound), rebound.outputs()));
        var initial = HostValue.floats(shape, 1, 2, 3, 4, 10, 20, 30, 40);
        var values = HostValue.floats(Shape.of(2, 3), Float.NaN, Float.NaN, Float.NaN, 2, 3, Float.NaN);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var actual = session.run(List.of(initial, values, HostValue.longs(Shape.of(2), 0, 2))).getFirst();
            assertEquals(shape, actual.descriptor().shape(), backend);
            assertArrayEquals(new float[]{1, 2, 3, 4, 9, 19, 29, 39}, actual.toFloatArray(), 0, backend);
        }
    }

    @Test void reboundBatchedScanAcceptsNewCarryWidthUnderItsSymbolicMemberDeclaration() {
        var old = new Port("initial", type(DataType.FLOAT32, Shape.of(2, 2)));
        var stream = new Port("stream", type(DataType.FLOAT32, Shape.of(2, 2)));
        var lengths = new Port("lengths", type(DataType.INT64, Shape.of(2)));
        var state = new Port("state", type(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("width"))));
        var item = new Port("item", FLOAT);
        var update = StructuredOps.kernel(List.of(state, item), List.of("next"),
                args -> List.of(args.getFirst().add(args.getLast())));
        var scan = StructuredOps.scan(Optional.of(lengths), true, List.of(old, stream), List.of(1), List.of(true),
                List.of(), List.of(), new Block(List.of(state, item), List.of(update), update.outputs()), List.of("last"));
        var point = new Port("point", type(DataType.FLOAT32, Shape.of(2, 3)));
        var original = Map.of(old.name(), old, stream.name(), stream, lengths.name(), lengths);
        var actual = Map.of(old.name(), point, stream.name(), stream, lengths.name(), lengths);
        var fresh = new AtomicInteger();
        var rebound = StructuredValueReplay.rebindRegion(scan, original::get, actual::get, List.of("result"),
                () -> "scan_" + fresh.getAndIncrement()).orElseThrow();
        var model = artifact(new Block(List.of(point, stream, lengths), List.of(rebound), rebound.outputs()));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var input = HostValue.floats(Shape.of(2, 3), 1, 2, 3, 10, 20, 30);
            var values = HostValue.floats(Shape.of(2, 2), 4, 5, Float.NaN, Float.NaN);
            var result = session.run(List.of(input, values, HostValue.longs(Shape.of(2), 2, 0))).getFirst();
            assertEquals(Shape.of(2, 3), result.descriptor().shape(), backend);
            assertArrayEquals(new float[]{10, 11, 12, 10, 20, 30}, result.toFloatArray(), 0, backend);
        }
    }

    @Test void reboundSequenceMapInfersOutputMemberShapeEvenForAnEmptyReplacement() {
        var source = new Port("input", new ValueType.Sequence(type(DataType.FLOAT32,
                Shape.ofDimensions(new DynamicDimension("rows"), new DynamicDimension("columns")))));
        var row = new Port("row", ANY_FLOAT);
        var shape = StructuredOps.kernel(List.of(row), List.of("shape"), args -> List.of(RuntimeShapeOps.shape(args.getFirst())));
        var map = StructuredOps.sequenceMap(List.of(source), new Block(List.of(row), List.of(shape), shape.outputs()),
                List.of("original"));
        var matrix = type(DataType.FLOAT32, Shape.of(2, 1));
        var point = new Port("point", new ValueType.Sequence(matrix));
        var fresh = new AtomicInteger();
        var rebound = StructuredValueReplay.rebindRegion(map, Map.of(source.name(), source)::get,
                Map.of(source.name(), point)::get, List.of("shapes"), () -> "row_" + fresh.getAndIncrement()).orElseThrow();
        var model = artifact(new Block(List.of(point), List.of(rebound), rebound.outputs()));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var empty = session.runValues(List.of(SequenceValue.of(matrix, List.of()))).getFirst();
            assertEmpty(empty, type(DataType.INT64, Shape.of(2)));
            var values = SequenceValue.of(matrix, List.of(HostValue.floats(Shape.of(2, 1), 2, 3)));
            var result = (SequenceValue) session.runValues(List.of(values)).getFirst();
            assertMembers(result, List.of(HostValue.longs(Shape.of(2), 2, 1)));
        }
        var pinned = new StructuredGraph.SequenceMap(map.inputs(), map.body(),
                List.of(new Port("original", new ValueType.Sequence(type(DataType.INT64, Shape.of(2))))));
        var genericSource = new Port(source.name(), new ValueType.Sequence(ANY_FLOAT));
        var vector = new Port("vector", new ValueType.Sequence(type(DataType.FLOAT32, Shape.of(4))));
        assertTrue(StructuredValueReplay.rebindRegion(pinned, Map.of(source.name(), genericSource)::get,
                Map.of(source.name(), vector)::get, List.of("invalid"), () -> "row_" + fresh.getAndIncrement()).isEmpty());
    }

    @Test void reboundKernelChangesAnUnrelatedInputWithoutDroppingItsDimensionPin() {
        var batch = new DynamicDimension("fixed_batch");
        var scale = new Port("scale", type(DataType.FLOAT32, Shape.ofDimensions(batch)));
        var input = new Port("input", ANY_FLOAT);
        var kernel = StructuredOps.kernel(List.of(scale, input), List.of("scaled"),
                args -> List.of(args.getFirst().mul(args.getLast())));
        var fixed = new Kernel(kernel.inputs(), kernel.outputs(), kernel.graph(), Map.of(batch, 2L), kernel.stateNames());
        var point = new Port("replacement", type(DataType.FLOAT32, Shape.of(2)));
        var fresh = new AtomicInteger();
        var rebound = StructuredValueReplay.rebindRegion(fixed, Map.of(scale.name(), scale, input.name(), input)::get,
                Map.of(scale.name(), scale, input.name(), point)::get, List.of("result"),
                () -> "pin_" + fresh.getAndIncrement()).orElseThrow();
        var model = artifact(new Block(List.of(scale, point), List.of(rebound), rebound.outputs()));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var value = HostValue.floats(Shape.of(2), 3, 5);
            var validScale = HostValue.floats(Shape.of(2), 2, 4);
            assertArrayEquals(new float[]{6, 20}, session.run(List.of(validScale, value)).getFirst().toFloatArray(), 0);
            var broadcastableButWrong = HostValue.floats(Shape.of(1), 2);
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(broadcastableButWrong, value)));
        }
    }

    @Test void reboundKernelPreservesAnIndependentOutputDeclaration() {
        var source = new Port("source", ANY_FLOAT);
        var kernel = StructuredOps.kernel(List.of(source), List.of("out"), args -> List.of(args.getFirst().neg()));
        var fixed = new Kernel(kernel.inputs(), List.of(new Port("out", type(DataType.FLOAT32, Shape.of(2)))),
                kernel.graph(), kernel.dimensions(), kernel.stateNames());
        var point = new Port("point", type(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("width"))));
        var rebound = StructuredValueReplay.rebindRegion(fixed, Map.of(source.name(), source)::get,
                Map.of(source.name(), point)::get, List.of("result"), () -> "temp").orElseThrow();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(artifact(new Block(List.of(point), List.of(rebound), rebound.outputs()))).compileInference()) {
            assertArrayEquals(new float[]{-3, -5}, session.run(List.of(HostValue.floats(Shape.of(2), 3, 5)))
                    .getFirst().toFloatArray(), 0);
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(HostValue.floats(Shape.of(1), 3))));
        }
    }

    @Test void reboundKernelRespecializesAnOperandDerivedReshape() {
        var extent = DimensionExpressions.unknown(0, Optional.empty());
        var two = new StaticDimension(2);
        var source = new Port("source", type(DataType.FLOAT32, Shape.ofDimensions(extent, two)));
        var kernel = StructuredOps.kernel(List.of(source), List.of("out"),
                args -> List.of(args.getFirst().reshape(Shape.ofDimensions(DimensionExpressions.multiply(extent, 2)))));
        var point = new Port("point", type(DataType.FLOAT32, Shape.of(2, 2)));
        var rebound = StructuredValueReplay.rebindRegion(kernel, Map.of(source.name(), source)::get,
                Map.of(source.name(), point)::get, List.of("result"), () -> "temp").orElseThrow();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(artifact(new Block(List.of(point), List.of(rebound), rebound.outputs())))
                     .compileInference()) {
            var result = session.run(List.of(HostValue.floats(Shape.of(2, 2), 1, 2, 3, 4))).getFirst();
            assertEquals(Shape.of(4), result.descriptor().shape());
            assertArrayEquals(new float[]{1, 2, 3, 4}, result.toFloatArray(), 0);
        }
    }

    @Test void reboundKernelRespecializesAnEmbeddedNativeConditional() {
        var select = new Port("select", type(DataType.BOOL, Shape.scalar()));
        var source = new Port("source", type(DataType.FLOAT32,
                Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()))));
        var point = new Port("point", type(DataType.FLOAT32, Shape.of(3)));
        var formals = Map.of(select.name(), select, source.name(), source);
        var actuals = Map.of(select.name(), select, source.name(), point);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (boolean runtimeDirected : List.of(false, true)) {
                var kernel = StructuredOps.kernel(List.of(select, source), List.of("lanes", "sum"), args -> {
                    var yes = Tensor.input(args.getLast().descriptor());
                    var no = Tensor.input(yes.descriptor());
                    var squared = yes.mul(yes);
                    var negated = no.neg();
                    var whenTrue = FunctionBody.recomputing(List.of(yes), List.of(squared, squared.sum()));
                    var whenFalse = FunctionBody.recomputing(List.of(no), List.of(negated, negated.sum()));
                    return runtimeDirected ? RuntimeControlOps.conditional(args.getFirst(), List.of(args.getLast()), whenTrue, whenFalse)
                            : new TensorProducer(new StructuredOperation.If(whenTrue, whenFalse), args).outputs();
                });
                var rebound = StructuredValueReplay.rebindRegion(kernel, formals::get, actuals::get,
                        List.of("lanes_at_point", "sum_at_point"), () -> "temp").orElseThrow();
                assertEquals(type(DataType.FLOAT32, Shape.of(3)), rebound.outputs().getFirst().type());
                assertEquals(type(DataType.FLOAT32, Shape.scalar()), rebound.outputs().getLast().type());
                var invalid = Map.of(select.name(), select, source.name(), new Port("invalid", type(DataType.FLOAT32, Shape.of(1, 3))));
                assertTrue(StructuredValueReplay.rebindRegion(kernel, formals::get, invalid::get,
                        List.of("invalid_lanes", "invalid_sum"), () -> "temp").isEmpty());
                try (var session = Execution.on(runtime).load(artifact(new Block(List.of(select, point), List.of(rebound), rebound.outputs())))
                        .compileInference()) {
                    var input = HostValue.floats(Shape.of(3), 2, -3, 5);
                    var yes = session.run(List.of(bool(true), input));
                    var no = session.run(List.of(bool(false), input));
                    assertArrayEquals(new float[]{4, 9, 25}, yes.getFirst().toFloatArray(), 0);
                    assertArrayEquals(new float[]{38}, yes.getLast().toFloatArray(), 0);
                    assertArrayEquals(new float[]{-2, 3, -5}, no.getFirst().toFloatArray(), 0);
                    assertArrayEquals(new float[]{-4}, no.getLast().toFloatArray(), 0);
                }
            }
        }
    }

    @Test void reboundKernelPreservesAnIndependentPrivateRuntimeExtentCheck() {
        var source = new Port("source", type(DataType.FLOAT32,
                Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()))));
        var end = new Port("end", type(DataType.INT64, Shape.of(1)));
        var capture = StructuredOps.kernel(List.of(source, end), List.of("value", "validation"), args -> {
            var data = Tensor.full(Shape.of(4), ScalarValue.float32(0));
            var zero = Tensor.full(Shape.of(1), ScalarValue.int64(0));
            return List.of(args.getFirst().neg(), RuntimeShapeOps.slice(data, zero, args.getLast(), null, null));
        });
        var state = capture.graph();
        var extent = ((ValueType.Tensor) capture.outputs().getLast().type()).descriptor().shape().dimension(0);
        var checked = new Kernel(capture.inputs(), List.of(capture.outputs().getFirst()),
                new StatefulGraph(state.graph(), state.schema(), state.bindings(), 1), Map.of(extent, 2L), capture.stateNames());
        var point = new Port("point", type(DataType.FLOAT32, Shape.of(3)));
        var rebound = assertInstanceOf(Kernel.class, StructuredValueReplay.rebindRegion(checked,
                Map.of(source.name(), source, end.name(), end)::get, Map.of(source.name(), point, end.name(), end)::get,
                List.of("value_at_point"), () -> "temp").orElseThrow());
        assertEquals(checked.dimensions(), rebound.dimensions());
        assertEquals(state.graph().forwardOutputs(), rebound.graph().graph().forwardOutputs());
        assertEquals(1, rebound.graph().forwardOutputCount());
        assertEquals(List.of(new Port("value_at_point", point.type())), rebound.outputs());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(artifact(new Block(List.of(point, end), List.of(rebound), rebound.outputs())))
                     .compileInference()) {
            var value = HostValue.floats(Shape.of(3), 2, -3, 5);
            var outputs = session.run(List.of(value, HostValue.longs(Shape.of(1), 2)));
            assertEquals(1, outputs.size());
            assertArrayEquals(new float[]{-2, 3, -5}, outputs.getFirst().toFloatArray(), 0);
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(value, HostValue.longs(Shape.of(1), 1))));
        }
    }

    @Test void rebindsSequenceAddressesAndUnpacksNewTargetAxesWithoutChangingPinnedMemberAxes() {
        var originalSequence = new Port("sequence", new ValueType.Sequence(ANY_FLOAT));
        var originalPacked = new Port("packed", type(DataType.FLOAT32,
                Shape.ofDimensions(new StaticDimension(2), DimensionExpressions.unknown(0, Optional.empty()))));
        var offset = new Port("offset", INDEX);
        var addresses = CollectionAdjoints.sequenceAddresses(originalSequence.name(),
                (ValueType.Sequence) originalSequence.type(), offset, "original_addresses");
        var unpack = CollectionAdjoints.unpackSequence(originalSequence.name(), (ValueType.Sequence) originalSequence.type(),
                originalPacked.name(), (ValueType.Tensor) originalPacked.type(), "original_cotangent",
                Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()), new StaticDimension(2), new StaticDimension(1)));
        var member = type(DataType.FLOAT32, Shape.of(2, 1));
        var sequence = new Port("replacement_sequence", new ValueType.Sequence(member));
        var packed = new Port("replacement_packed", type(DataType.FLOAT32, Shape.of(3, 4)));
        var actualAddresses = StructuredValueReplay.rebind(addresses, List.of(sequence, offset), List.of("addresses")).orElseThrow();
        var actualCotangent = StructuredValueReplay.rebind(unpack, Map.of(
                        originalSequence.name(), originalSequence, originalPacked.name(), originalPacked)::get,
                List.of(sequence, packed), List.of("cotangent")).orElseThrow();
        var block = new Block(List.of(sequence, packed, offset), List.of(actualAddresses, actualCotangent),
                List.of(actualAddresses.outputs().getFirst(), actualCotangent.outputs().getFirst()));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(artifact(block)).compileInference()) {
            var members = SequenceValue.of(member, List.of(HostValue.floats(Shape.of(2, 1), 0, 0), HostValue.floats(Shape.of(2, 1), 0, 0)));
            var result = session.runValues(List.of(members,
                    HostValue.floats(Shape.of(3, 4), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), HostValue.longs(SCALAR, 4)));
            assertMembers((SequenceValue) result.getFirst(),
                    List.of(HostValue.longs(Shape.of(2, 1), 4, 5), HostValue.longs(Shape.of(2, 1), 6, 7)));
            assertMembers((SequenceValue) result.getLast(), List.of(HostValue.floats(Shape.of(3, 2, 1), 1, 2, 5, 6, 9, 10),
                    HostValue.floats(Shape.of(3, 2, 1), 3, 4, 7, 8, 11, 12)));
        }
    }

    @Test void jacobianUsesReplacementNativeBranchForTheSequenceIndex() {
        var x = new Port("x", FLOAT);
        var other = new Port("other", FLOAT);
        var choose = new Port("choose", BOOL);
        var left = new Port("left_index", INDEX);
        var right = new Port("right_index", INDEX);
        var selectedIndex = StructuredOps.conditional(choose, new Block(List.of(), List.of(), List.of(left)),
                new Block(List.of(), List.of(), List.of(right)), List.of("index"));
        var sqrt = StructuredOps.kernel(List.of(other), List.of("root"), in -> List.of(in.getFirst().sqrt()));
        var items = StructuredOps.sequence("items", List.of(x, sqrt.outputs().getFirst()));
        var selected = StructuredOps.sequenceAt("selected", items.outputs().getFirst(), selectedIndex.outputs().getFirst());
        var squared = StructuredOps.kernel(selected.outputs(), List.of("loss"), in -> List.of(in.getFirst().mul(in.getFirst())));
        var objective = new Block(List.of(x, other, choose, left, right), List.of(selectedIndex, sqrt, items, selected, squared),
                squared.outputs());
        var point = List.of(x, other, new Port("replacement_choice", BOOL), left, right);
        var fresh = new AtomicInteger();
        var transformed = StructuredAdjoints.jacobianAt(objective, point, List.of(0, 1), List.of("dx", "dother"),
                () -> "selection_" + fresh.getAndIncrement()).orElseThrow();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(artifact(transformed)).compileInference()) {
            var zero = HostValue.longs(SCALAR, 0);
            var one = HostValue.longs(SCALAR, 1);
            var invalid = HostValue.longs(SCALAR, 42);
            assertArrayEquals(new float[]{6, 0}, rowScalars(session.run(List.of(scalar(3), scalar(-4), bool(true), zero, invalid))), 0);
            assertArrayEquals(new float[]{0, 1}, rowScalars(session.run(List.of(scalar(3), scalar(4), bool(false), invalid, one))), 0);
            assertThrows(IllegalArgumentException.class,
                    () -> session.run(List.of(scalar(3), scalar(4), bool(true), invalid, one)));
        }
    }

    private static float[] rowScalars(List<HostValue> outputs) {
        var scalars = new float[outputs.size()];
        for (int i = 0; i < scalars.length; i++) scalars[i] = outputs.get(i).toFloatArray()[0];
        return scalars;
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void jacobianSelectsRaggedRowsFromFixedNestedSequences(String backend) throws Exception {
        var row = type(DataType.FLOAT32, Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())));
        var rows = new ValueType.Sequence(row);
        var batches = new ValueType.Sequence(rows);
        var groups = new ValueType.Sequence(batches);
        var x = new Port("x", FLOAT);
        var history = new Port("history", groups);
        var outer = new Port("outer", INDEX);
        var middle = new Port("middle", INDEX);
        var inner = new Port("inner", INDEX);
        var group = StructuredOps.sequenceAt("group", history, outer);
        var batch = StructuredOps.sequenceAt("batch", group.outputs().getFirst(), middle);
        var member = StructuredOps.sequenceAt("member", batch.outputs().getFirst(), inner);
        var length = StructuredOps.sequenceLength("length", batch.outputs().getFirst());
        var objective = StructuredOps.kernel(List.of(x, member.outputs().getFirst(), length.outputs().getFirst()), List.of("loss"),
                args -> List.of(args.getFirst().mul(args.get(1).sum().add(args.getLast().cast(DataType.FLOAT32)))));
        var inputs = List.of(x, history, outer, middle, inner);
        var original = new Block(inputs, List.of(group, batch, member, length, objective), objective.outputs());
        var names = new AtomicInteger();
        var jacobian = StructuredAdjoints.sequenceJacobianAt(original, List.of(0), List.of("dx"),
                () -> "nested_input_" + names.getAndIncrement());
        var saved = directory.resolve("nested-fixed-input.synmodel");
        Artifacts.save(saved, artifact(new Block(inputs, jacobian.steps(), jacobian.outputs())));
        var empty = HostValue.floats(Shape.of(0));
        var one = SequenceValue.of(row, List.of(HostValue.floats(Shape.of(2), 2, 3), empty, HostValue.floats(Shape.of(1), 5)));
        var lone = SequenceValue.of(row, List.of(empty));
        var value = SequenceValue.of(batches, List.of(SequenceValue.of(rows, List.of(lone)), SequenceValue.of(rows, List.of()),
                SequenceValue.of(rows, List.of(SequenceValue.of(row, List.of()), one, lone))));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(Artifacts.load(saved)).compileInference()) {
            var point = scalar(2);
            var zero = HostValue.longs(SCALAR, 0);
            var last = HostValue.longs(SCALAR, -1);
            var nextToLast = HostValue.longs(SCALAR, -2);
            assertArrayEquals(new float[]{8}, assertInstanceOf(HostValue.class,
                    session.runValues(List.of(point, value, last, nextToLast, zero)).getFirst()).toFloatArray());
            assertArrayEquals(new float[]{1}, assertInstanceOf(HostValue.class,
                    session.runValues(List.of(point, value, zero, zero, last)).getFirst()).toFloatArray());
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(point, value, nextToLast, zero, zero)));
        }
    }

    @Test void fixedNestedSequenceReplayKeepsHostOperationsAndLeafContracts() {
        var row = type(DataType.FLOAT32, Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())));
        var rows = new ValueType.Sequence(row);
        var groups = new ValueType.Sequence(rows);
        var history = new Port("history", groups);
        var x = new Port("x", FLOAT);
        var position = new Port("position", INDEX);
        var narrowed = new Port("narrow", new ValueType.Sequence(type(DataType.FLOAT32, Shape.of(2))));
        var select = new StructuredGraph.Builtin(StructuredGraph.Kind.SEQUENCE_AT, List.of(history.name(), position.name()),
                List.of(narrowed), 0, false);
        var erase = StructuredOps.sequenceErase("erased", history, Optional.of(position));
        var subtree = StructuredOps.sequenceAt("subtree", history, position);
        var schema = new AtomicInteger();
        var input = List.of(x, history, position);
        // Share one host tensor whose 2049 logical copies would not fit a packed host tensor.
        int lanes = 1 << 18;
        var leaf = HostValue.floats(Shape.of(lanes), new float[lanes]);
        var group = SequenceValue.of(row, List.of(leaf));
        var manyGroups = SequenceValue.of(rows, java.util.Collections.nCopies(2049, group));
        var manyRows = SequenceValue.of(rows, List.of(SequenceValue.of(row, java.util.Collections.nCopies(2049, leaf))));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var operation : List.of(select, erase, subtree)) {
                var count = StructuredOps.sequenceLength("count", operation.outputs().getFirst());
                var loss = StructuredOps.kernel(List.of(x, count.outputs().getFirst()), List.of("loss"),
                        args -> List.of(args.getFirst().mul(args.getLast().cast(DataType.FLOAT32))));
                var program = new Block(input, List.of(operation, count, loss), loss.outputs());
                if (operation != subtree) assertTrue(StructuredAdjoints.packedSequenceRow(program, ignored -> null, List::of).isEmpty());
                var derivative = StructuredAdjoints.jacobianAt(program, input, List.of(0), List.of("dx"),
                        () -> "host_nested_" + schema.getAndIncrement()).orElseThrow();
                try (var run = Execution.on(runtime).load(artifact(new Block(input, derivative.steps(), derivative.outputs())))
                        .compileInference()) {
                    var first = HostValue.longs(SCALAR, 0);
                    if (operation == select) {
                        var good = SequenceValue.of(rows, List.of(SequenceValue.of(row, List.of(HostValue.floats(Shape.of(2), 3, 5)))));
                        var bad = SequenceValue.of(rows, List.of(SequenceValue.of(row, List.of(HostValue.floats(Shape.of(3), 3, 5, 7)))));
                        assertArrayEquals(new float[]{1}, assertInstanceOf(HostValue.class,
                                run.runValues(List.of(scalar(2), good, first)).getFirst()).toFloatArray());
                        assertThrows(IllegalArgumentException.class, () -> run.runValues(List.of(scalar(2), bad, first)));
                    } else {
                        var dataset = operation == erase ? manyGroups : manyRows;
                        assertArrayEquals(new float[]{operation == erase ? 2048 : 2049}, assertInstanceOf(HostValue.class,
                                run.runValues(List.of(scalar(2), dataset, first)).getFirst()).toFloatArray());
                    }
                }
            }
            var square = StructuredOps.kernel(List.of(x), List.of("square"), args -> {
                var value = args.getFirst();
                return List.of(value.mul(value));
            });
            var derivative = StructuredAdjoints.jacobianAt(new Block(input, List.of(square), square.outputs()), input,
                    List.of(0), List.of("dx"), () -> "unused_nested_" + schema.getAndIncrement()).orElseThrow();
            try (var run = Execution.on(runtime).load(artifact(derivative)).compileInference()) {
                assertArrayEquals(new float[]{6}, assertInstanceOf(HostValue.class,
                        run.runValues(List.of(scalar(3), manyRows, HostValue.longs(SCALAR, 0))).getFirst()).toFloatArray());
            }
        }
        var incompatible = new Port("other", new ValueType.Sequence(new ValueType.Sequence(type(DataType.FLOAT32, Shape.of(3)))));
        assertThrows(IllegalArgumentException.class, () -> StructuredValueReplay.rebind(select, Map.of(history.name(), history)::get,
                List.of(incompatible, position), List.of("actual")));

        var batch = new Port("batch", rows);
        var wrapped = StructuredOps.sequence("wrapped", List.of(batch));
        assertTrue(StructuredAdjoints.packedSequenceRow(new Block(List.of(batch), List.of(wrapped), wrapped.outputs()),
                ignored -> null, List::of).isEmpty());
        assertThrows(IllegalArgumentException.class, () -> StructuredAdjoints.sequenceJacobianAt(List.of(history), List.of(x),
                List.of(1), List.of("dx"), (views, tensors) -> tensors.getFirst(), () -> "callback_" + schema.getAndIncrement()));
    }

    @Test void erasingAnEntryFromANestedSequenceChecksOnlySurvivingRows() {
        var row = type(DataType.FLOAT32, Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())));
        var rows = new ValueType.Sequence(row);
        var history = new Port("history", new ValueType.Sequence(rows));
        var x = new Port("x", FLOAT);
        var position = new Port("position", INDEX);
        var first = StructuredOps.kernel(List.of(), List.of("first"), _ -> List.of(Tensor.scalar(ScalarValue.int64(0))));
        var selected = StructuredOps.sequenceAt("selected", history, first.outputs().getFirst());
        var survivors = new Port("survivors", new ValueType.Sequence(type(DataType.FLOAT32, Shape.of(2))));
        var erase = new StructuredGraph.Builtin(StructuredGraph.Kind.SEQUENCE_ERASE,
                List.of(selected.outputs().getFirst().name(), position.name()), List.of(survivors), 0, false);
        var count = StructuredOps.sequenceLength("count", survivors);
        var objective = StructuredOps.kernel(List.of(x, count.outputs().getFirst()), List.of("loss"),
                args -> List.of(args.getFirst().mul(args.getLast().cast(DataType.FLOAT32))));
        var inputs = List.of(x, history, position);
        var primal = new Block(inputs, List.of(first, selected, erase, count, objective), objective.outputs());
        assertTrue(StructuredAdjoints.packedSequenceRow(primal, ignored -> null, List::of).isEmpty());
        var names = new AtomicInteger();
        var gradient = StructuredAdjoints.jacobianAt(primal, inputs, List.of(0), List.of("dx"),
                () -> "erase_nested_" + names.getAndIncrement()).orElseThrow();
        var two = HostValue.floats(Shape.of(2), 3, 5);
        var three = HostValue.floats(Shape.of(3), 7, 11, 13);
        var value = SequenceValue.of(rows, List.of(SequenceValue.of(row, List.of(two, three))));
        var good = List.of(scalar(2), value, HostValue.longs(SCALAR, 1));
        var bad = List.of(scalar(2), value, HostValue.longs(SCALAR, 0));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var run = Execution.on(runtime).load(artifact(primal)).compileInference();
             var grad = Execution.on(runtime).load(artifact(gradient)).compileInference()) {
            assertArrayEquals(new float[]{2}, assertInstanceOf(HostValue.class, run.runValues(good).getFirst()).toFloatArray());
            assertArrayEquals(new float[]{1}, assertInstanceOf(HostValue.class, grad.runValues(good).getFirst()).toFloatArray());
            assertThrows(IllegalArgumentException.class, () -> run.runValues(bad));
            assertThrows(IllegalArgumentException.class, () -> grad.runValues(bad));
        }
    }

    @Test void packedNestedReplayPreservesPublishedAndSelectedLeafShapes() {
        var row = type(DataType.FLOAT32, Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())));
        var rows = new ValueType.Sequence(row);
        var groups = new ValueType.Sequence(rows);
        var history = new Port("history", groups);
        var x = new Port("x", FLOAT);
        var choose = new Port("choose", BOOL);
        var position = new Port("position", INDEX);
        var fixed = type(DataType.FLOAT32, Shape.of(2));
        var limited = new Port("limited", new ValueType.Sequence(new ValueType.Sequence(fixed)));
        var identity = new StructuredGraph.Builtin(StructuredGraph.Kind.IDENTITY, List.of(history.name()), List.of(limited), 0, false);
        var extract = new StructuredGraph.Builtin(StructuredGraph.Kind.OPTIONAL_GET_ELEMENT, List.of(history.name()), List.of(limited), 0, false);
        var arm = new Block(List.of(), List.of(), List.of(history));
        var branch = new StructuredGraph.If(choose.name(), arm, arm, List.of(limited));
        var sub = StructuredOps.sequenceAt("sub", history, position);
        var narrowRows = new Port("narrow_rows", new ValueType.Sequence(fixed));
        var forward = new StructuredGraph.Builtin(StructuredGraph.Kind.IDENTITY, List.of(sub.outputs().getFirst().name()),
                List.of(narrowRows), 0, false);
        var inputs = List.of(x, history, choose, position);
        var good = SequenceValue.of(rows, List.of(SequenceValue.of(row, List.of(HostValue.floats(Shape.of(2), 3, 5)))));
        var bad = SequenceValue.of(rows, List.of(SequenceValue.of(row, List.of(HostValue.floats(Shape.of(3), 3, 5, 7)))));
        var goodPoint = List.of(scalar(2), good, bool(true), HostValue.longs(SCALAR, 0));
        var badPoint = List.of(scalar(2), bad, bool(true), HostValue.longs(SCALAR, 0));
        var names = new AtomicInteger();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var operation : List.of(identity, extract, branch, forward)) {
                var count = StructuredOps.sequenceLength("count", operation.outputs().getFirst());
                var objective = StructuredOps.kernel(List.of(x, count.outputs().getFirst()), List.of("loss"),
                        args -> List.of(args.getFirst().mul(args.getLast().cast(DataType.FLOAT32))));
                List<StructuredGraph.Step> steps = operation == forward
                        ? List.of(sub, operation, count, objective) : List.of(operation, count, objective);
                var primal = new Block(inputs, steps, objective.outputs());
                assertTrue(StructuredAdjoints.packedSequenceRow(primal, ignored -> null, List::of).isEmpty());
                var derivative = StructuredAdjoints.jacobianAt(primal, inputs, List.of(0), List.of("dx"),
                        () -> "forward_nested_" + names.getAndIncrement()).orElseThrow();
                try (var run = Execution.on(runtime).load(artifact(primal)).compileInference();
                     var grad = Execution.on(runtime).load(artifact(derivative)).compileInference()) {
                    assertArrayEquals(new float[]{2}, assertInstanceOf(HostValue.class, run.runValues(goodPoint).getFirst()).toFloatArray());
                    assertThrows(IllegalArgumentException.class, () -> run.runValues(badPoint));
                    assertArrayEquals(new float[]{1}, assertInstanceOf(HostValue.class, grad.runValues(goodPoint).getFirst()).toFloatArray());
                    assertThrows(IllegalArgumentException.class, () -> grad.runValues(badPoint));
                }
            }
            var leaf = new Port("leaf", fixed);
            var element = new StructuredGraph.Builtin(StructuredGraph.Kind.SEQUENCE_AT,
                    List.of(sub.outputs().getFirst().name(), position.name()), List.of(leaf), 0, false);
            var objective = StructuredOps.kernel(List.of(x, leaf), List.of("loss"),
                    args -> List.of(args.getFirst().mul(args.getLast().sum())));
            var derivative = StructuredAdjoints.sequenceJacobianAt(new Block(inputs, List.of(sub, element, objective), objective.outputs()),
                    List.of(0), List.of("dx"), () -> "checked_nested_" + names.getAndIncrement());
            try (var run = Execution.on(runtime).load(artifact(derivative)).compileInference()) {
                assertArrayEquals(new float[]{8}, assertInstanceOf(HostValue.class, run.runValues(goodPoint).getFirst()).toFloatArray());
                assertThrows(IllegalArgumentException.class, () -> run.runValues(badPoint));
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void jacobianKeepsAFixedNestedSequenceCapturedByASelectedBranch(String backend) {
        var rows = new ValueType.Sequence(FLOAT);
        var history = new Port("history", new ValueType.Sequence(rows));
        var x = new Port("x", FLOAT);
        var select = new Port("select", BOOL);
        var count = StructuredOps.sequenceLength("count", history);
        var scale = StructuredOps.kernel(List.of(x, count.outputs().getFirst()), List.of("scaled"),
                args -> List.of(args.getFirst().mul(args.getLast().cast(DataType.FLOAT32))));
        var branch = StructuredOps.conditional(select, new Block(List.of(), List.of(count, scale), scale.outputs()),
                new Block(List.of(), List.of(), List.of(x)), List.of("value"));
        var inputs = List.of(x, history, select);
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.jacobianAt(new Block(inputs, List.of(branch), branch.outputs()), inputs,
                List.of(0), List.of("dx"), () -> "nested_capture_" + names.getAndIncrement()).orElseThrow();
        var values = SequenceValue.of(rows, List.of(SequenceValue.of(FLOAT, List.of()), SequenceValue.of(FLOAT, List.of(scalar(11)))));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var run = Execution.on(runtime).load(artifact(derivative)).compileInference()) {
            for (var chosen : List.of(true, false))
                assertArrayEquals(new float[]{chosen ? 2 : 1}, assertInstanceOf(HostValue.class,
                        run.runValues(List.of(scalar(3), values, bool(chosen))).getFirst()).toFloatArray());
        }
    }

    @Test void packedSequenceRowDifferentiatesAnOptionalCarryOnlyThroughTheSelectedBranch() {
        var sequence = new ValueType.Sequence(FLOAT);
        var maybe = new ValueType.OptionalValue(sequence);
        var initial = new Port("initial", maybe);
        var limit = new Port("limit", INDEX);
        var x = new Port("x", FLOAT);
        var iteration = new Port("iteration", INDEX);
        var condition = new Port("condition", BOOL);
        var carry = new Port("carry", maybe);
        var hasCarry = StructuredOps.hasElement("has_carry", Optional.of(carry));
        var unwrap = StructuredOps.getElement("items", carry);
        var append = StructuredOps.sequenceInsert("extended", unwrap.outputs().getFirst(), x, Optional.empty());
        var more = StructuredOps.optional("continued", append.outputs().getFirst());
        var seed = StructuredOps.sequence("singleton", List.of(x));
        var first = StructuredOps.optional("first", seed.outputs().getFirst());
        var advance = StructuredOps.conditional(hasCarry.outputs().getFirst(),
                new Block(List.of(), List.of(unwrap, append, more), more.outputs()),
                new Block(List.of(), List.of(seed, first), first.outputs()), List.of("next"));
        var loop = StructuredOps.loop(Optional.of(limit), Optional.empty(), List.of(initial),
                new Block(List.of(iteration, condition, carry), List.of(hasCarry, advance),
                        List.of(condition, advance.outputs().getFirst())), List.of("done"));
        var done = loop.outputs().getFirst();
        var hasResult = StructuredOps.hasElement("has_result", Optional.of(done));
        var get = StructuredOps.getElement("list", done);
        var element = new Port("element", FLOAT);
        var twice = StructuredOps.kernel(List.of(element), List.of("twice"), in -> List.of(in.getFirst().add(in.getFirst())));
        var mapped = StructuredOps.sequenceMap(get.outputs(), new Block(List.of(element), List.of(twice), twice.outputs()),
                List.of("mapped"));
        var last = StructuredOps.kernel(List.of(), List.of("last"), ignored -> List.of(Tensor.scalar(ScalarValue.int64(-1))));
        var item = StructuredOps.sequenceAt("item", mapped.outputs().getFirst(), last.outputs().getFirst());
        var square = StructuredOps.kernel(List.of(x), List.of("square"), in -> List.of(in.getFirst().mul(in.getFirst())));
        var value = StructuredOps.conditional(hasResult.outputs().getFirst(),
                new Block(List.of(), List.of(get, mapped, last, item), item.outputs()),
                new Block(List.of(), List.of(square), square.outputs()), List.of("value"));
        var recipe = StructuredAdjoints.packedSequenceRow(new Block(List.of(initial, limit, x),
                List.of(loop, hasResult, value), value.outputs()), ignored -> null, ignored -> List.of()).orElseThrow();
        var signature = new java.util.ArrayList<TensorDescriptor>();
        for (var type : List.of(DataType.FLOAT32, DataType.INT64, DataType.INT64, DataType.INT64))
            signature.add(new TensorDescriptor(type, Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()))));
        signature.addAll(List.of(BOOL.descriptor(), INDEX.descriptor(), FLOAT.descriptor()));
        var body = recipe.bind(signature);
        var grad = RuntimeAutograd.vjp(body, 0, body.formals(), Tensor.scalar(ScalarValue.float32(1)), List.of(6)).getFirst();
        var absent = optionalScalarInput(false, false, 0);
        var extended = optionalScalarInput(false, false, 2);
        var present = optionalScalarInput(true, true, 0);
        var presentEmpty = optionalScalarInput(true, false, 0);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var run = Execution.on(runtime).function(body.outputs().getFirst(), grad).inputs(body.formals()).compilePolymorphic()) {
            assertArrayEquals(new float[]{16, 8}, rowScalars(run.run(absent)), 0, backend);
            assertArrayEquals(new float[]{8, 2}, rowScalars(run.run(extended)), 0, backend);
            assertArrayEquals(new float[]{10, 0}, rowScalars(run.run(present)), 0, backend);
            assertThrows(IllegalArgumentException.class, () -> run.run(presentEmpty), backend);
        }
    }

    @Test void packedProjectionRetainsTransitiveCarriesAndLogicalBudgetButDoesNotReadAnUnrelatedTextState() {
        var x = new Port("x", FLOAT);
        var seed = new Port("seed", FLOAT);
        var count = new Port("count", INDEX);
        var byteType = new ValueType.Tensor(new TensorDescriptor(NarrowInteger.UINT8, SCALAR));
        var budget = new Port("budget", byteType);
        var label = new Port("label", new ValueType.Text(SCALAR));
        var i = new Port("i", INDEX);
        var go = new Port("go", BOOL);
        var value = new Port("value", FLOAT);
        var multiplier = new Port("multiplier", FLOAT);
        var remaining = new Port("remaining", byteType);
        var tag = new Port("tag", label.type());
        var advance = StructuredOps.kernel(List.of(value, multiplier, x), List.of("total", "next_multiplier"),
                in -> List.of(in.getFirst().add(in.get(1)), in.get(1).mul(in.getLast())));
        var stop = StructuredOps.kernel(List.of(remaining), List.of("continue", "next_remaining"), in -> {
            var left = in.getFirst().cast(DataType.INT32).sub(ScalarValue.int32(1));
            var narrow = new TensorProducer(new IndexOperation.NarrowIntegerCast(NarrowInteger.UINT8), List.of(left)).output(0);
            return List.of(left.greaterThan(Tensor.scalar(ScalarValue.int32(252))), narrow);
        });
        var start = StructuredOps.kernel(List.of(), List.of("start"), ignored -> List.of(Tensor.scalar(ScalarValue.bool(true))));
        var loop = StructuredOps.loop(Optional.of(count), Optional.of(start.outputs().getFirst()), List.of(x, seed, budget, label),
                new Block(List.of(i, go, value, multiplier, remaining, tag), List.of(advance, stop),
                        List.of(stop.outputs().getFirst(), advance.outputs().getFirst(), advance.outputs().getLast(),
                                stop.outputs().getLast(), tag)),
                List.of("last_total", "last_multiplier", "remaining_budget", "last_tag"));
        var published = List.of(loop.outputs().getFirst());
        var recipe = StructuredAdjoints.packedSequenceRow(new Block(List.of(x, seed, count, budget), List.of(start, loop), published),
                name -> name.equals("label") ? label.type() : null, name -> List.of(name)).orElseThrow();
        var body = recipe.bind(List.of(FLOAT.descriptor(), FLOAT.descriptor(), INDEX.descriptor(), byteType.descriptor()));
        var grad = RuntimeAutograd.vjp(body, 0, body.formals(), Tensor.scalar(ScalarValue.float32(1)), List.of(0, 1));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var run = Execution.on(runtime).function(body.outputs().getFirst(), grad.getFirst(), grad.getLast())
                        .inputs(body.formals()).compilePolymorphic()) {
            var xValue = HostValue.floats(SCALAR, 3);
            var initial = HostValue.floats(SCALAR, 2);
            var max = HostValue.copyOf(byteType.descriptor(), MemorySegment.ofArray(new int[]{255}));
            assertArrayEquals(new float[]{3, 1, 0},
                    rowScalars(run.run(List.of(xValue, initial, HostValue.longs(SCALAR, 0), max))), 0, backend);
            assertArrayEquals(new float[]{29, 15, 13},
                    rowScalars(run.run(List.of(xValue, initial, HostValue.longs(SCALAR, 5), max))), 0, backend);
        }
    }

    private static List<HostValue> optionalScalarInput(boolean present, boolean seeded, long count) {
        return List.of(seeded ? HostValue.floats(Shape.of(1), 5) : HostValue.floats(Shape.of(0)),
                seeded ? HostValue.longs(Shape.of(2), 0, 1) : HostValue.longs(Shape.of(1), 0),
                HostValue.longs(Shape.of(0)), seeded ? HostValue.longs(Shape.of(2), 0, 0) : HostValue.longs(Shape.of(1), 0),
                HostValue.copyOf(BOOL.descriptor(), new byte[]{present ? (byte) 1 : 0}),
                HostValue.longs(SCALAR, count), HostValue.floats(SCALAR, 4));
    }

    @Test void packedOptionalTensorPreservesPresenceAndPayloadRankInNativeAdjoints() throws Exception {
        var type = new ValueType.OptionalValue(ANY_FLOAT);
        var point = new Port("point", type);
        var x = new Port("x", FLOAT);
        var has = StructuredOps.hasElement("has_value", Optional.of(point));
        var get = StructuredOps.getElement("member", point);
        var product = StructuredOps.kernel(List.of(get.outputs().getFirst(), x), List.of("weighted"),
                in -> List.of(in.getFirst().sum().mul(in.getLast())));
        var square = StructuredOps.kernel(List.of(x), List.of("square"), in -> List.of(in.getFirst().mul(in.getFirst())));
        var choose = StructuredOps.conditional(has.outputs().getFirst(),
                new Block(List.of(), List.of(get, product), product.outputs()),
                new Block(List.of(), List.of(square), square.outputs()), List.of("objective"));
        var body = new Block(List.of(point, x), List.of(has, choose), choose.outputs());
        var recipe = StructuredAdjoints.packedSequenceRow(body, ignored -> null, ignored -> List.of()).orElseThrow();
        var names = new AtomicInteger();
        var packing = CollectionAdjoints.packPresentSequence(point, has.outputs().getFirst(),
                List.of("data", "offsets", "dimensions", "shape_offsets"), () -> "pack_" + names.getAndIncrement());
        var inputs = new java.util.ArrayList<>(packing.outputs());
        inputs.addAll(List.of(has.outputs().getFirst(), x));
        var computed = StructuredOps.kernel(inputs, List.of("value", "dx"), actual -> {
            var local = recipe.bind(actual.stream().map(Tensor::descriptor).toList());
            var value = TensorExpressions.inline(local, actual).getFirst();
            var dx = RuntimeAutograd.vjp(FunctionBody.recomputing(actual, List.of(value)), 0, actual,
                    Tensor.scalar(ScalarValue.float32(1)), List.of(actual.size() - 1)).getFirst();
            return List.of(value, dx);
        });
        var model = save(new Block(body.inputs(), List.of(has, packing, computed), computed.outputs()), "optional-tensor-gradient");
        var cases = List.of(OptionalValue.empty(ANY_FLOAT), OptionalValue.of(ANY_FLOAT, HostValue.floats(SCALAR, -2)),
                OptionalValue.of(ANY_FLOAT, HostValue.floats(Shape.of(2, 2), 2, -3, 7, 11)),
                OptionalValue.of(ANY_FLOAT, HostValue.floats(Shape.of(0, 3))));
        var expected = List.of(new float[]{9, 6}, new float[]{-6, -2}, new float[]{51, 17}, new float[]{0, 0});
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var run = Execution.on(runtime).load(model).compileInference()) {
            for (int at = 0; at < cases.size(); at++) {
                var values = run.runValues(List.of(cases.get(at), HostValue.floats(SCALAR, 3)));
                assertArrayEquals(expected.get(at), rowScalars(values.stream().map(HostValue.class::cast).toList()), 0, backend);
            }
        }
    }

    @Test void mapsTwoSequencesWithASharedOperandAndKeepsTypedEmptyColumns() throws Exception {
        var seq = new ValueType.Sequence(FLOAT);
        var a = new Port("a", seq);
        var b = new Port("b", seq);
        var bias = new Port("bias", FLOAT);
        var formals = List.of(new Port("x", FLOAT), new Port("y", FLOAT), new Port("d", FLOAT));
        var kernel = StructuredOps.kernel(formals, List.of("sum", "greater"), in -> List.of(
                in.get(0).add(in.get(1)).add(in.get(2)), in.get(0).greaterThan(in.get(1))));
        var body = StructuredOps.region(formals, List.of(), List.of(kernel), kernel.outputs());
        var mapped = StructuredOps.sequenceMap(List.of(a, b, bias), body, List.of("sums", "comparisons"));
        assertThrows(IllegalArgumentException.class,
                () -> StructuredOps.sequenceMap(List.of(bias, a, b), body, List.of("sums", "comparisons")));
        var badBody = new Block(formals, List.of(), List.of(new Port("foreign", FLOAT)));
        var missing = assertThrows(IllegalArgumentException.class,
                () -> StructuredOps.region(formals, List.of(), List.of(), badBody.outputs()));
        assertTrue(missing.getMessage().contains("foreign"), missing::getMessage);
        var bad = StructuredOps.sequenceMap(List.of(a, b, bias), badBody, List.of("bad"));
        assertThrows(IllegalArgumentException.class, () -> artifact(new Block(List.of(a, b, bias), List.of(bad), bad.outputs())));
        var restored = save(new Block(List.of(a, b, bias), List.of(mapped), mapped.outputs()), "map");
        for (String backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(restored).compileInference()) {
                var one = HostValue.floats(SCALAR, 1);
                var inputA = SequenceValue.of(FLOAT, List.of(one, HostValue.floats(SCALAR, 3)));
                var inputB = SequenceValue.of(FLOAT, List.of(HostValue.floats(SCALAR, 2), one));
                var result = session.runValues(List.of(inputA, inputB, one));
                var sums = (SequenceValue) result.getFirst();
                var comparisons = (SequenceValue) result.get(1);
                assertEquals(2, sums.size());
                assertArrayEquals(new float[] {4}, ((HostValue) sums.get(0)).toFloatArray());
                assertArrayEquals(new float[] {5}, ((HostValue) sums.get(1)).toFloatArray());
                assertEquals(2, comparisons.size());
                assertArrayEquals(new byte[] {0}, ((HostValue) comparisons.get(0)).toByteArray());
                assertArrayEquals(new byte[] {1}, ((HostValue) comparisons.get(1)).toByteArray());
                var empty = SequenceValue.of(FLOAT, List.of());
                assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(inputA, empty, one)));
                var columns = session.runValues(List.of(empty, empty, one));
                assertEmpty(columns.get(0), FLOAT);
                assertEmpty(columns.get(1), BOOL);
            }
        }
    }

    @Test void optionalLoopPreservesPresenceAndAppendsDifferentRanksOnlyOnVisitedSteps() throws Exception {
        var limit = new Port("limit", INDEX);
        var enabled = new Port("enabled", BOOL);
        var optional = new ValueType.OptionalValue(ROWS);
        var initial = new Port("initial", optional);
        var scalar = new Port("scalar", FLOAT);
        var vector = new Port("vector", type(DataType.FLOAT32, Shape.of(2)));
        var i = new Port("i", INDEX);
        var bodyCond = new Port("cond", BOOL);
        var carry = new Port("carry", optional);
        var predicates = StructuredOps.kernel(List.of(i), List.of("first", "again"), inputs -> List.of(
                inputs.getFirst().equalTo(Tensor.scalar(ScalarValue.int64(0))),
                inputs.getFirst().lessThan(Tensor.scalar(ScalarValue.int64(1)))));
        var member = StructuredOps.conditional(predicates.outputs().getFirst(),
                StructuredOps.region(List.of(), List.of(scalar), List.of(), List.of(scalar)),
                StructuredOps.region(List.of(), List.of(vector), List.of(), List.of(vector)),
                List.of("element"));
        var presence = StructuredOps.hasElement("has", Optional.of(carry));
        var existing = StructuredOps.getElement("existing", carry);
        var append = StructuredOps.sequenceInsert("appended", existing.outputs().getFirst(), member.outputs().getFirst(), Optional.empty());
        var create = StructuredOps.sequence("created", member.outputs());
        var sequence = StructuredOps.conditional(presence.outputs().getFirst(),
                StructuredOps.region(List.of(), List.of(carry, member.outputs().getFirst()), List.of(existing, append), append.outputs()),
                StructuredOps.region(List.of(), member.outputs(), List.of(create), create.outputs()), List.of("sequence"));
        var wrapped = StructuredOps.optional("wrapped", sequence.outputs().getFirst());
        var body = StructuredOps.region(List.of(i, bodyCond, carry), List.of(scalar, vector),
                List.of(predicates, member, presence, sequence, wrapped),
                List.of(predicates.outputs().get(1), wrapped.outputs().getFirst()));
        var loop = StructuredOps.loop(Optional.of(limit), Optional.of(enabled), List.of(initial), body, List.of("result"));
        var restored = save(new Block(List.of(limit, enabled, initial, scalar, vector), List.of(loop), loop.outputs()), "loop");
        var scalarValue = HostValue.floats(SCALAR, 3);
        var vectorValue = HostValue.floats(Shape.of(2), 7, 11);
        var absent = OptionalValue.empty(ROWS);
        var presentEmpty = OptionalValue.of(ROWS, SequenceValue.of(ANY_FLOAT, List.of()));
        var presentOne = OptionalValue.of(ROWS, SequenceValue.of(ANY_FLOAT, List.of(vectorValue)));
        for (String backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(restored).compileInference()) {
                for (var value : List.of(absent, presentEmpty, presentOne)) {
                    var unchanged = (OptionalValue) session.runValues(List.of(HostValue.longs(SCALAR, 0), bool(true), value,
                            scalarValue, vectorValue)).getFirst();
                    assertEquals(value.value().isPresent(), unchanged.value().isPresent());
                    if (value.value().isPresent()) assertMembers((SequenceValue) unchanged.value().orElseThrow(),
                            ((SequenceValue) value.value().orElseThrow()).elements().stream().map(HostValue.class::cast).toList());
                    var result = (OptionalValue) session.runValues(List.of(HostValue.longs(SCALAR, 9), bool(true), value,
                            scalarValue, vectorValue)).getFirst();
                    var expected = value == presentOne ? List.of(vectorValue, scalarValue, vectorValue) : List.of(scalarValue, vectorValue);
                    assertMembers((SequenceValue) result.value().orElseThrow(), expected);
                }
            }
        }
    }

    @Test void mapAdjointReplaysAtTheReplacementMap() throws Exception {
        var map = new ValueType.Associative(ValueType.KeyType.INT64, FLOAT);
        var point = new Port("point", map);
        var weights = new Port("weights", map);
        var projection = new ValueOperation(ValueKind.ML_DICT_VECTORIZER, List.of("formal"),
                List.of(new Port("features", type(DataType.FLOAT32, Shape.of(3)))), List.of(-5L, 2L, 7L), List.of("INT64"));
        var reordered = new ValueOperation(ValueKind.ML_DICT_VECTORIZER, List.of("formal"),
                List.of(new Port("reordered", type(DataType.FLOAT32, Shape.of(3)))), List.of(2L, 7L, -5L), List.of("INT64"));
        var scale = new Port("scale", FLOAT);
        var ordinal = new AtomicInteger();
        var derivative = StructuredAdjoints.mapJacobianAt(List.of(
                        new StructuredAdjoints.MapPoint(point, List.of(projection, reordered)),
                        new StructuredAdjoints.MapPoint(weights, List.of(projection))),
                List.of(scale), List.of(1, 2, 0), List.of("d_weights", "d_scale", "d_point"), (projected, tensors) -> {
                    var total = projected.get(0).getFirst().mul(projected.get(1).getFirst()).sum();
                    return Tensor.stack(0, total.mul(total).mul(tensors.getFirst()), projected.getFirst().get(1).select(0, 1));
                }, () -> "map_adjoint_" + ordinal.getAndIncrement());
        var restored = save(derivative, "map-adjoint");
        var coefficients = MapValue.of(map, Map.of(-5L, scalar(99), 2L, scalar(3), 7L, scalar(-2)));
        var evaluation = MapValue.of(map, Map.of(2L, scalar(5), 7L, scalar(4)));
        var other = MapValue.of(map, Map.of(-5L, scalar(1)));
        var empty = MapValue.of(map, Map.of());
        var invalid = MapValue.of(map, Map.of(3L, scalar(1)));
        for (String backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(restored).compileInference()) {
                var values = session.runValues(List.of(evaluation, coefficients, scalar(2)));
                var result = (MapValue) values.getLast();
                assertEquals(evaluation.entries().keySet(), result.entries().keySet());
                assertEquals(Shape.of(2), ((HostValue) result.entries().get(2L)).descriptor().shape());
                assertArrayEquals(new float[]{84, 0}, ((HostValue) result.entries().get(2L)).toFloatArray());
                assertArrayEquals(new float[]{-56, 1}, ((HostValue) result.entries().get(7L)).toFloatArray());
                var dWeights = (MapValue) values.getFirst();
                assertEquals(coefficients.entries().keySet(), dWeights.entries().keySet());
                assertArrayEquals(new float[]{0, 0}, ((HostValue) dWeights.entries().get(-5L)).toFloatArray());
                assertArrayEquals(new float[]{140, 0}, ((HostValue) dWeights.entries().get(2L)).toFloatArray());
                assertArrayEquals(new float[]{112, 0}, ((HostValue) dWeights.entries().get(7L)).toFloatArray());
                assertArrayEquals(new float[]{49, 0}, ((HostValue) values.get(1)).toFloatArray());
                result = (MapValue) session.runValues(List.of(other, coefficients, scalar(2))).getLast();
                assertEquals(other.entries().keySet(), result.entries().keySet());
                assertArrayEquals(new float[]{39204, 0}, ((HostValue) result.entries().get(-5L)).toFloatArray());
                assertTrue(((MapValue) session.runValues(List.of(empty, coefficients, scalar(2))).getLast()).entries().isEmpty());
                assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(invalid, coefficients, scalar(2))));
            }
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void recordedScanRetainsOnlyTheMaskUsedByItsAdjoint(boolean publicMasks) {
        var input = new Port("input", type(DataType.FLOAT32, Shape.ofDimensions(
                new StaticDimension(2), DimensionExpressions.unknown(0, Optional.empty()))));
        var mode = new Port("mode", BOOL);
        var probability = new Port("probability", FLOAT);
        var row = new Port("row", type(DataType.FLOAT32, Shape.of(2)));
        var stream = new StateEntry("stream", StateRole.RNG, new TensorDescriptor(DataType.INT64, Shape.of(2)));
        var schema = new StateSchema(List.of(stream));
        var x = Tensor.input(((ValueType.Tensor) row.type()).descriptor());
        var training = Tensor.input(BOOL.descriptor());
        var state = Tensor.input(stream.descriptor());
        var ratio = Tensor.input(FLOAT.descriptor());
        var ignored = RandomOps.dropoutWithMode(Tensor.concat(0, x, x), ratio, training,
                GraphRngState.fromTensor(state), Optional.empty());
        var draw = RandomOps.dropoutWithMode(x, ratio, training, ignored.nextState(), Optional.empty());
        var drawn = new Port("drawn", row.type());
        var wide = new Port("wide_drawn", type(DataType.FLOAT32, Shape.of(4)));
        var kernelPorts = publicMasks ? List.of(drawn, wide, new Port("wide", type(DataType.BOOL, Shape.of(4))),
                new Port("mask", type(DataType.BOOL, Shape.of(2)))) : List.of(drawn, wide);
        var kernelValues = publicMasks ? List.of(draw.output(), ignored.output(), ignored.mask(), draw.mask())
                : List.of(draw.output(), ignored.output());
        var kernel = new Kernel(List.of(row.name(), mode.name(), probability.name()), kernelPorts,
                StateCapture.capture(CaptureRequest.forward(kernelValues).withInputs(List.of(x, training, ratio, state)),
                        schema, Map.of(stream.name(), state), Map.of(stream.name(), draw.nextState().tensor())),
                Map.of(), Map.of(stream.name(), stream.name()));
        var relu = StructuredOps.kernel(List.of(drawn, wide), List.of("narrow_relu", "wide_relu"),
                args -> List.of(args.getFirst().relu(), args.getLast().relu()));
        var emissions = new java.util.ArrayList<>(relu.outputs());
        if (publicMasks) emissions.addAll(kernelPorts.subList(2, 4));
        var scan = StructuredOps.scan(Optional.empty(), false, List.of(input), List.of(1), List.of(true),
                publicMasks ? List.of(1, 1, -2, -2) : List.of(1, 1),
                publicMasks ? List.of(true, true, false, false) : List.of(true, true),
                new Block(List.of(row), List.of(kernel, relu), emissions),
                publicMasks ? List.of("value", "unused_values", "wide_rows", "kept") : List.of("value", "unused_values"));
        var names = new AtomicInteger();
        java.util.function.Supplier<String> fresh = () -> "scan_mask_" + names.getAndIncrement();
        var tape = StructuredAdjoints.recordScanMasks(scan, fresh);
        var sum = StructuredOps.kernel(List.of(scan.outputs().getFirst()), List.of("sum"), args -> List.of(args.getFirst().sum()));
        var inputs = List.of(input, mode, probability);
        var objective = new Block(inputs, List.of(publicMasks ? scan : tape.forward(), sum), sum.outputs());
        var gradient = StructuredAdjoints.jacobianFromLoopMasks(objective, List.of(0, 2), List.of("dx", "dr"), fresh).orElseThrow();
        var observed = publicMasks ? scan : tape.retaining(
                gradient.inputs().stream().map(Port::name).collect(java.util.stream.Collectors.toSet()));
        if (publicMasks) {
            assertTrue(gradient.inputs().contains(scan.outputs().getLast()), "negative axis already gives traversal order");
            assertFalse(gradient.inputs().contains(scan.outputs().get(2)), "the wide mask is not needed");
        } else assertEquals(3, observed.outputs().size(), "only the live mask should cross the forward boundary");
        var retained = (Kernel) observed.body().steps().getFirst();
        assertEquals(type(DataType.BOOL, Shape.of(2)), retained.outputs().getLast().type());
        var steps = new java.util.ArrayList<StructuredGraph.Step>(List.of(observed, sum));
        steps.addAll(gradient.steps());
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(
                new Block(inputs, steps, List.of(observed.outputs().getFirst(), gradient.outputs().getFirst(), gradient.outputs().getLast())), schema)),
                StateSnapshot.of(schema, Map.of(stream.name(), HostValue.longs(Shape.of(2), 19, 0).toByteArray())));
        var data = HostValue.floats(Shape.of(2, 2), 2, 3, 5, 7);
        var enabled = HostValue.copyOf(BOOL.descriptor(), new byte[]{1});
        var disabled = HostValue.copyOf(BOOL.descriptor(), new byte[]{0});
        var half = scalar(.5f);
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(artifact).compileInference()) {
            var sampled = session.run(List.of(data, enabled, half));
            var primal = sampled.getFirst().toFloatArray();
            var derivative = sampled.get(1).toFloatArray();
            assertArrayEquals(new float[]{0f}, sampled.getLast().toFloatArray(), backend);
            var original = data.toFloatArray();
            for (int i = 0; i < original.length; i++) {
                assertTrue(primal[i] == 0 || primal[i] == 2 * original[i], backend);
                assertEquals(primal[i] == 0 ? 0f : 2f, derivative[i], backend);
            }
            var plain = session.run(List.of(data, disabled, half));
            assertArrayEquals(original, plain.getFirst().toFloatArray(), backend);
            assertArrayEquals(new float[]{1, 1, 1, 1}, plain.get(1).toFloatArray(), backend);
            var empty = session.run(List.of(HostValue.floats(Shape.of(2, 0)), enabled, half));
            assertEquals(Shape.of(2, 0), empty.getFirst().descriptor().shape());
            assertEquals(Shape.of(2, 0), empty.get(1).descriptor().shape());
            assertArrayEquals(new long[]{19, 12}, session.snapshot().data(stream.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    @Test void recordedBatchedScanUsesReversedPrefixesEvenWithoutPublicEmissions() {
        var lengths = new Port("lengths", type(DataType.INT64, Shape.of(3)));
        var initial = new Port("initial", type(DataType.FLOAT32, Shape.of(3)));
        var data = new Port("data", type(DataType.FLOAT32, Shape.of(3, 3)));
        var carry = new Port("carry", FLOAT);
        var item = new Port("item", FLOAT);
        var next = new Port("next", FLOAT);
        var stream = new StateEntry("stream", StateRole.RNG, new TensorDescriptor(DataType.INT64, Shape.of(2)));
        var schema = new StateSchema(List.of(stream));
        var state = Tensor.input(stream.descriptor());
        var c = Tensor.input(FLOAT.descriptor());
        var x = Tensor.input(FLOAT.descriptor());
        var draw = RandomOps.dropoutWithMode(x, Tensor.scalar(ScalarValue.float32(.5f)),
                Tensor.scalar(ScalarValue.bool(true)), GraphRngState.fromTensor(state), Optional.empty());
        var kernel = new Kernel(List.of(carry.name(), item.name()), List.of(next),
                StateCapture.capture(CaptureRequest.forward(List.of(c.add(draw.output()))).withInputs(List.of(c, x, state)),
                        schema, Map.of(stream.name(), state), Map.of(stream.name(), draw.nextState().tensor())),
                Map.of(), Map.of(stream.name(), stream.name()));
        var scan = StructuredOps.scan(Optional.of(lengths), true, List.of(initial, data), List.of(1), List.of(true),
                List.of(), List.of(), new Block(List.of(carry, item), List.of(kernel), List.of(next)), List.of("final"));
        var names = new AtomicInteger();
        java.util.function.Supplier<String> fresh = () -> "batch_mask_" + names.getAndIncrement();
        var tape = StructuredAdjoints.recordScanMasks(scan, fresh);
        var sum = StructuredOps.kernel(scan.outputs(), List.of("sum"), args -> List.of(args.getFirst().sum()));
        var inputs = List.of(lengths, initial, data);
        var gradient = StructuredAdjoints.jacobianFromLoopMasks(
                new Block(inputs, List.of(tape.forward(), sum), sum.outputs()), List.of(2), List.of("dx"), fresh).orElseThrow();
        var observed = tape.retaining(gradient.inputs().stream().map(Port::name).collect(java.util.stream.Collectors.toSet()));
        var masks = observed.outputs().get(1);
        var steps = new java.util.ArrayList<StructuredGraph.Step>(List.of(observed, sum));
        steps.addAll(gradient.steps());
        var outputs = List.of(scan.outputs().getFirst(), masks, gradient.outputs().getFirst());
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(new Block(inputs, steps, outputs), schema)),
                StateSnapshot.of(schema, Map.of(stream.name(), HostValue.longs(Shape.of(2), 19, 0).toByteArray())));
        var prefix = new long[]{0, 2, 3};
        var init = new float[]{7, 11, 13};
        var values = new float[]{1, 2, 3, 5, 6, 9, 10, 11, 12};
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(artifact).compileInference()) {
            var result = session.run(List.of(HostValue.longs(Shape.of(3), prefix), HostValue.floats(Shape.of(3), init),
                    HostValue.floats(Shape.of(3, 3), values)));
            var mask = result.get(1);
            assertEquals(Shape.of(3, 3), mask.descriptor().shape(), backend);
            var expected = init.clone();
            var derivative = new float[values.length];
            var bytes = mask.toByteArray();
            for (int row = 0; row < prefix.length; row++) for (int at = 0; at < 3; at++) {
                if (at >= prefix[row]) assertEquals(0, bytes[3 * row + at], backend);
                else if (bytes[3 * row + at] != 0) {
                    int source = 3 * row + (int) prefix[row] - 1 - at;
                    derivative[source] = 2;
                    expected[row] += 2 * values[source];
                }
            }
            assertArrayEquals(expected, result.getFirst().toFloatArray(), backend);
            assertArrayEquals(derivative, result.getLast().toFloatArray(), backend);
            assertArrayEquals(new long[]{19, 5}, session.snapshot().data(stream.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void nestedScanKeepsLocallyUsedMasksWhenObservingTheirHistory(boolean publishesMask) {
        var data = new Port("data", type(DataType.FLOAT32, Shape.of(2)));
        var limit = new Port("steps", INDEX);
        var iteration = new Port("iteration", INDEX);
        var active = new Port("active", BOOL);
        var carry = new Port("carry", FLOAT);
        var row = new Port("row", FLOAT);
        var rng = new StateEntry("stream", StateRole.RNG, INDEX.descriptor().withShape(Shape.of(2)));
        var schema = new StateSchema(List.of(rng));
        var draw = recordedScalarDropout(row, rng);
        var add = StructuredOps.kernel(List.of(carry, draw.outputs().getFirst()), List.of("next"),
                args -> List.of(args.getFirst().add(args.getLast())));
        var scan = StructuredOps.scan(Optional.empty(), false, List.of(carry, data), List.of(0), List.of(false),
                List.of(0), List.of(false), new Block(List.of(carry, row), List.of(draw, add),
                        List.of(add.outputs().getFirst(), draw.outputs().getLast())), List.of("partial", "mask"));
        var mask = scan.outputs().getLast();
        var total = StructuredOps.kernel(List.of(scan.outputs().getFirst(), data, mask), List.of("total"),
                args -> List.of(args.getFirst().add(args.get(1).mul(args.getLast().cast(DataType.FLOAT32)).sum()
                        .mul(ScalarValue.float32(3)))));
        var emissions = new java.util.ArrayList<>(List.of(active, total.outputs().getFirst()));
        // In one case a user history has the same name as the inner, locally used result;
        // in the other the public inner result is not saved by the outer loop at all.
        if (publishesMask) emissions.add(mask);
        var zero = StructuredOps.kernel(List.of(), List.of("zero"), _ -> List.of(Tensor.scalar(ScalarValue.float32(0))));
        var loop = StructuredOps.loop(Optional.of(limit), Optional.empty(), zero.outputs(),
                new Block(List.of(iteration, active, carry), List.of(scan, total), emissions),
                publishesMask ? List.of("result", "mask") : List.of("result"));
        var index = new AtomicInteger();
        java.util.function.Supplier<String> fresh = () -> "nested_tape_" + index.getAndIncrement();
        var inputs = new java.util.ArrayList<>(List.of(data, limit));
        var tape = StructuredAdjoints.recordLoopMasks(loop, fresh);
        var steps = new java.util.ArrayList<StructuredGraph.Step>(List.of(zero, tape.forward()));
        var result = loop.outputs().getFirst();
        var outputs = new java.util.ArrayList<Port>();
        var actuals = new java.util.ArrayList<>(List.of(HostValue.floats(Shape.of(2), 3, 5), HostValue.longs(SCALAR, 1)));
        if (publishesMask) {
            var coordinate = new Port("mask", type(DataType.BOOL, Shape.of(1, 2)));
            inputs.add(coordinate);
            // The supplied mask is deliberately the opposite of the executed
            // mask. Only this extra, outer use must see the supplied value.
            actuals.add(HostValue.copyOf(((ValueType.Tensor) coordinate.type()).descriptor(), new byte[]{0, 1}));
            var adjusted = StructuredOps.kernel(List.of(result, data, coordinate), List.of("adjusted"),
                    args -> List.of(args.getFirst().add(args.get(1).mul(args.getLast().cast(DataType.FLOAT32)).sum())));
            steps.add(adjusted);
            result = adjusted.outputs().getFirst();
        }
        var gradient = StructuredAdjoints.jacobianFromLoopMasks(
                new Block(inputs, steps, List.of(result)), List.of(0), List.of("dx"), fresh).orElseThrow();
        var observed = tape.retaining(gradient.inputs().stream().map(Port::name).collect(java.util.stream.Collectors.toSet()));
        outputs.add(result);
        if (publishesMask) {
            // Keep both the forward publication and the independent coordinate
            // in the executable artifact under separate top-level names.
            var publications = new java.util.ArrayList<>(observed.outputs());
            var actualMask = new Port("actual_mask", publications.get(1).type());
            publications.set(1, actualMask);
            observed = new StructuredGraph.Loop(observed.tripCount(), observed.condition(), observed.initial(), observed.body(), publications);
            outputs.add(actualMask);
        }
        steps.set(1, observed);
        steps.addAll(gradient.steps());
        outputs.add(gradient.outputs().getFirst());
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(new Block(inputs, steps, outputs), schema)),
                StateSnapshot.of(schema, Map.of(rng.name(), HostValue.longs(Shape.of(2), 19, 0).toByteArray())));
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(artifact).compileInference()) {
            var values = session.run(actuals);
            assertArrayEquals(new float[]{publishesMask ? 20 : 15}, values.getFirst().toFloatArray(), backend);
            if (publishesMask) assertArrayEquals(new byte[]{1, 0}, values.get(1).toByteArray(), backend);
            assertArrayEquals(new float[]{5, publishesMask ? 1 : 0}, values.getLast().toFloatArray(), backend);
            assertArrayEquals(new long[]{19, 2}, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void nestedCarryOnlyScanDoesNotUseTheExtentOfAShadowedStream(String backend) {
        var dynamic = type(DataType.FLOAT32, Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())));
        var data = new Port("data", dynamic);
        var limit = new Port("steps", INDEX);
        var carry = new Port("sum", FLOAT);
        var active = new Port("active", BOOL);
        var row = new Port("row", FLOAT);
        var rng = new StateEntry("stream_rng", StateRole.RNG, INDEX.descriptor().withShape(Shape.of(2)));
        var draw = recordedScalarDropout(row, rng);
        var add = StructuredOps.kernel(List.of(carry, draw.outputs().getFirst()), List.of("next"),
                args -> List.of(args.getFirst().add(args.getLast())));
        var local = StructuredOps.kernel(List.of(data), List.of("stream"), args -> List.of(args.getFirst()));
        var samples = new Port("samples", new ValueType.Sequence(FLOAT));
        var scan = new StructuredGraph.Scan(Optional.empty(), false, List.of(carry.name(), local.outputs().getFirst().name()),
                List.of(0), List.of(false), List.of(0), List.of(false),
                new Block(List.of(carry, row), List.of(draw, add), List.of(add.outputs().getFirst(), draw.outputs().getFirst())),
                List.of(new Port("result", FLOAT), samples));
        var initial = StructuredOps.kernel(List.of(), List.of("initial"), _ -> List.of(Tensor.scalar(ScalarValue.float32(0))));
        var loop = StructuredOps.loop(Optional.of(limit), Optional.empty(), initial.outputs(),
                new Block(List.of(new Port("iteration", INDEX), active, carry), List.of(local, scan),
                        List.of(active, scan.outputs().getFirst())), List.of("total"));
        var fixed = type(DataType.FLOAT32, Shape.of(2));
        var index = new AtomicInteger();
        java.util.function.Supplier<String> fresh = () -> "shadow_tape_" + index.getAndIncrement();
        var tape = StructuredAdjoints.recordLoopMasks(loop, name -> name.equals("stream") ? fixed : null, fresh);
        var forward = tape.forward();
        var steps = new java.util.ArrayList<StructuredGraph.Step>(List.of(initial));
        steps.add(forward);
        var points = List.of(data, limit);
        var total = loop.outputs().getFirst();
        var gradient = StructuredAdjoints.jacobianFromLoopMasks(new Block(points, steps, List.of(total)), List.of(0),
                List.of("dx"), fresh).orElseThrow();
        steps.addAll(gradient.steps());
        var root = new Block(points, steps, List.of(total, forward.outputs().getLast(), gradient.outputs().getFirst()));
        var schema = new StateSchema(List.of(rng));
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)),
                StateSnapshot.of(schema, Map.of(rng.name(), HostValue.longs(Shape.of(2), 19, 0).toByteArray())));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var values = new float[]{2, 3, 5};
            var results = session.runValues(List.of(HostValue.floats(Shape.of(3), values), HostValue.longs(SCALAR, 1)));
            var masks = assertInstanceOf(SequenceValue.class, results.get(1)).elements();
            assertEquals(1, masks.size());
            var mask = assertInstanceOf(HostValue.class, masks.getFirst());
            assertEquals(Shape.of(3), mask.descriptor().shape());
            var bytes = mask.toByteArray();
            float[] expected = new float[values.length];
            float sum = 0;
            for (int i = 0; i < values.length; i++) if (bytes[i] != 0) {
                expected[i] = 2;
                sum += 2 * values[i];
            }
            assertArrayEquals(new float[]{sum}, assertInstanceOf(HostValue.class, results.getFirst()).toFloatArray());
            assertArrayEquals(expected, assertInstanceOf(HostValue.class, results.getLast()).toFloatArray());
            assertArrayEquals(new long[]{19, 3}, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void nestedLoopReusesMasksFromItsActualVariableLength(String backend) {
        var inputs = List.of(new Port("input", FLOAT), new Port("outer_steps", INDEX));
        var iteration = new Port("iteration", INDEX);
        var active = new Port("active", BOOL);
        var carry = new Port("carry", FLOAT);
        var outerIndex = new Port("outer_index", INDEX);
        var rng = new StateEntry("stream", StateRole.RNG, INDEX.descriptor().withShape(Shape.of(2)));
        var schema = new StateSchema(List.of(rng));
        int width = 1024;
        var x = Tensor.input(FLOAT.descriptor());
        var cursor = Tensor.input(rng.descriptor());
        var unused = GraphRngState.fromTensor(cursor).uniform(Shape.of(width), DataType.FLOAT32);
        var liveDraw = RandomOps.dropoutWithMode(x, Tensor.scalar(ScalarValue.float32(.5f)),
                Tensor.scalar(ScalarValue.bool(true)), unused.nextState(), Optional.of(19L));
        var draw = new Kernel(List.of(inputs.getFirst().name()), List.of(new Port("kept", FLOAT)),
                StateCapture.capture(CaptureRequest.forward(List.of(liveDraw.output())).withInputs(List.of(x, cursor)),
                        schema, Map.of(rng.name(), cursor), Map.of(rng.name(), liveDraw.nextState().tensor())),
                Map.of(), Map.of(rng.name(), rng.name()));
        var next = StructuredOps.kernel(List.of(carry, draw.outputs().getFirst()), List.of("next"),
                args -> List.of(args.getFirst().add(args.getLast())));
        var again = StructuredOps.kernel(List.of(iteration), List.of("keep_going"),
                args -> List.of(args.getFirst().lessThan(Tensor.scalar(ScalarValue.int64(1)))));
        var inner = new Block(List.of(iteration, active, carry), List.of(draw, next, again),
                List.of(again.outputs().getFirst(), next.outputs().getFirst()));
        var initial = StructuredOps.kernel(List.of(), List.of("zero", "enter"),
                _ -> List.of(Tensor.scalar(ScalarValue.float32(0)), Tensor.scalar(ScalarValue.bool(true))));
        var loop = StructuredOps.loop(Optional.of(outerIndex), Optional.of(initial.outputs().getLast()),
                List.of(carry), inner, List.of("sum"));
        var outer = StructuredOps.loop(Optional.of(inputs.getLast()), Optional.empty(), List.of(initial.outputs().getFirst()),
                new Block(List.of(outerIndex, active, carry), List.of(loop), List.of(active, loop.outputs().getFirst())),
                List.of("total"));
        var index = new AtomicInteger();
        java.util.function.Supplier<String> fresh = () -> "inner_tape_" + index.getAndIncrement();
        var plan = StructuredAdjoints.recordLoopMasks(outer, fresh);
        var forward = plan.forward();
        var objective = new java.util.ArrayList<StructuredGraph.Step>(List.of(initial));
        objective.add(forward);
        var total = outer.outputs().getFirst();
        var gradient = StructuredAdjoints.jacobianFromLoopMasks(new Block(inputs, objective, List.of(total)),
                List.of(0), List.of("dx"), fresh).orElseThrow();
        var live = plan.retaining(gradient.inputs().stream().map(Port::name).collect(java.util.stream.Collectors.toSet()));
        assertEquals(2, live.outputs().size(), "the unused wide draw must not be stored just to obtain the inner trip count");
        var mask = live.outputs().getLast();
        var steps = new java.util.ArrayList<StructuredGraph.Step>(List.of(initial));
        steps.add(live);
        steps.addAll(gradient.steps());
        var root = new Block(inputs, steps, List.of(total, mask, gradient.outputs().getFirst()));
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)),
                StateSnapshot.of(schema, Map.of(rng.name(), HostValue.longs(Shape.of(2), 19, 0).toByteArray())));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(artifact).compileInference()) {
            var result = session.runValues(List.of(scalar(3), HostValue.longs(SCALAR, 4)));
            var masks = assertInstanceOf(SequenceValue.class, result.get(1)).elements().stream().map(HostValue.class::cast).toList();
            assertEquals(List.of(Shape.of(0), Shape.of(1), Shape.of(2), Shape.of(2)),
                    masks.stream().map(row -> row.descriptor().shape()).toList());
            float dx = 0;
            for (var row : masks) for (byte bit : row.toByteArray()) if (bit != 0) dx += 2;
            assertArrayEquals(new float[]{3 * dx}, assertInstanceOf(HostValue.class, result.getFirst()).toFloatArray());
            assertArrayEquals(new float[]{dx}, assertInstanceOf(HostValue.class, result.getLast()).toFloatArray());
            assertArrayEquals(new long[]{19, 5L * (width + 1)}, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void nestedLoopUsesTheDeclaredTripExtentOfNumericAndTextHistories(boolean text) {
        var innerSteps = new Port("inner_steps", INDEX);
        var outerSteps = new Port("outer_steps", INDEX);
        var input = new Port("input", FLOAT);
        var iteration = new Port("iteration", INDEX);
        var active = new Port("active", BOOL);
        var carry = new Port("carry", FLOAT);
        var tag = new Port("tag", new ValueType.Text(SCALAR));
        var rng = new StateEntry("stream", StateRole.RNG, INDEX.descriptor().withShape(Shape.of(2)));
        var draw = recordedScalarDropout(input, rng);
        var next = StructuredOps.kernel(List.of(carry, draw.outputs().getFirst()), List.of("next"),
                args -> List.of(args.getFirst().add(args.getLast())));
        var result = new Port("sum", FLOAT);
        var history = new Port("inner_history", text ? new ValueType.Text(Shape.of(2)) : type(DataType.FLOAT32, Shape.of(2)));
        var inner = new StructuredGraph.Loop(Optional.of(innerSteps.name()), Optional.empty(), List.of(carry.name()),
                new Block(List.of(iteration, active, carry), List.of(draw, next),
                        List.of(active, next.outputs().getFirst(), text ? tag : draw.outputs().getFirst())),
                List.of(result, history));
        var zero = StructuredOps.kernel(List.of(), List.of("zero"), _ -> List.of(Tensor.scalar(ScalarValue.float32(0))));
        var outer = StructuredOps.loop(Optional.of(outerSteps), Optional.empty(), zero.outputs(),
                new Block(List.of(iteration, active, carry), List.of(inner), List.of(active, result, history)),
                List.of("final_sum", "history"));
        var index = new AtomicInteger();
        java.util.function.Supplier<String> fresh = () -> "typed_inner_tape_" + index.getAndIncrement();
        var tape = StructuredAdjoints.recordLoopMasks(outer, fresh);
        var inputs = List.of(input, innerSteps, outerSteps);
        var prefix = new java.util.ArrayList<StructuredGraph.Step>();
        if (text) prefix.add(new StructuredGraph.ValueConstant(tag, List.of("row"), List.of()));
        prefix.add(zero);
        var finalSum = outer.outputs().getFirst();
        var objective = new java.util.ArrayList<>(prefix);
        objective.add(tape.forward());
        var gradient = StructuredAdjoints.jacobianFromLoopMasks(
                new Block(inputs, objective, List.of(finalSum)), List.of(0), List.of("dx"), fresh).orElseThrow();
        var observed = tape.retaining(gradient.inputs().stream().map(Port::name).collect(java.util.stream.Collectors.toSet()));
        prefix.add(observed);
        prefix.addAll(gradient.steps());
        var schema = new StateSchema(List.of(rng));
        var outputs = List.of(finalSum, outer.outputs().getLast(), gradient.outputs().getFirst());
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(new Block(inputs, prefix, outputs), schema)),
                StateSnapshot.of(schema, Map.of(rng.name(), HostValue.longs(Shape.of(2), 19, 0).toByteArray())));
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(artifact).compileInference()) {
            var values = session.runValues(List.of(scalar(3), HostValue.longs(SCALAR, 2), HostValue.longs(SCALAR, 1)));
            assertArrayEquals(new float[]{6}, assertInstanceOf(HostValue.class, values.getFirst()).toFloatArray(), backend);
            if (text) assertEquals(List.of("row", "row"), assertInstanceOf(StringTensorValue.class, values.get(1)).strings());
            else assertArrayEquals(new float[]{6, 0}, assertInstanceOf(HostValue.class, values.get(1)).toFloatArray(), backend);
            assertArrayEquals(new float[]{2}, assertInstanceOf(HostValue.class, values.getLast()).toFloatArray(), backend);
            assertArrayEquals(new long[]{19, 2}, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    private static Kernel recordedScalarDropout(Port row, StateEntry rng) {
        var schema = new StateSchema(List.of(rng));
        var input = Tensor.input(FLOAT.descriptor());
        var cursor = Tensor.input(rng.descriptor());
        var dropout = RandomOps.dropoutWithMode(input, Tensor.scalar(ScalarValue.float32(.5f)),
                Tensor.scalar(ScalarValue.bool(true)), GraphRngState.fromTensor(cursor), Optional.of(19L));
        return new Kernel(List.of(row.name()), List.of(new Port("kept", FLOAT), new Port("keep", BOOL)),
                StateCapture.capture(CaptureRequest.forward(List.of(dropout.output(), dropout.mask())).withInputs(List.of(input, cursor)),
                        schema, Map.of(rng.name(), cursor), Map.of(rng.name(), dropout.nextState().tensor())),
                Map.of(), Map.of(rng.name(), rng.name()));
    }

    @Test void recordedConditionalLoopAdjointUsesTheExecutedPrefix() {
        var input = new Port("input", FLOAT);
        var limit = new Port("limit", INDEX);
        var last = new Port("last", INDEX);
        var useDropout = new Port("use_dropout", type(DataType.BOOL, SCALAR));
        var iteration = new Port("iteration", INDEX);
        var incoming = new Port("active", useDropout.type());
        var carried = new Port("carried", FLOAT);
        var stream = new StateEntry("stream", StateRole.RNG, new TensorDescriptor(DataType.INT64, Shape.of(2)));
        var schema = new StateSchema(List.of(stream));
        var x = Tensor.input(((ValueType.Tensor) input.type()).descriptor());
        var state = Tensor.input(stream.descriptor());
        // At counter 0 the mask keeps the scalar; at counter 1 it drops it.
        var sample = RandomOps.dropoutWithMode(x, Tensor.scalar(ScalarValue.float32(.5f)),
                Tensor.scalar(ScalarValue.bool(true)), GraphRngState.fromTensor(state), Optional.of(19L));
        var draw = new Kernel(List.of(input.name()),
                List.of(new Port("drawn", FLOAT), new Port("public_mask", type(DataType.BOOL, Shape.unranked()))),
                StateCapture.capture(CaptureRequest.forward(List.of(sample.output(), sample.mask())).withInputs(List.of(x, state)),
                        schema, Map.of(stream.name(), state), Map.of(stream.name(), sample.nextState().tensor())),
                Map.of(), Map.of(stream.name(), stream.name()));
        var shadowIndex = StructuredOps.kernel(List.of(), List.of(iteration.name()),
                ignored -> List.of(Tensor.scalar(ScalarValue.int64(0))));
        var shadowPredicate = StructuredOps.kernel(List.of(), List.of(useDropout.name()),
                ignored -> List.of(Tensor.scalar(ScalarValue.bool(false))));
        var plain = StructuredOps.kernel(List.of(input), List.of("plain"),
                args -> List.of(args.getFirst().mul(Tensor.scalar(ScalarValue.float32(3)))));
        var branch = StructuredOps.conditional(useDropout,
                new Block(List.of(), List.of(shadowIndex, draw), List.of(draw.outputs().getFirst())),
                new Block(List.of(), List.of(plain), plain.outputs()), List.of("item"));
        var total = StructuredOps.kernel(List.of(carried, branch.outputs().getFirst(), draw.outputs().getFirst()), List.of("total"),
                args -> List.of(args.getFirst().add(args.get(1)).add(args.getLast().mul(Tensor.scalar(ScalarValue.float32(2))))));
        var again = StructuredOps.kernel(List.of(iteration, last), List.of("again"),
                args -> List.of(args.getFirst().lessThan(args.getLast())));
        var body = new Block(List.of(iteration, incoming, carried), List.of(branch, draw, shadowPredicate, total, again),
                List.of(again.outputs().getFirst(), total.outputs().getFirst()));
        var initial = StructuredOps.kernel(List.of(), List.of("initial", "start"),
                ignored -> List.of(Tensor.scalar(ScalarValue.float32(0)), Tensor.scalar(ScalarValue.bool(true))));
        var names = new AtomicInteger();
        java.util.function.Supplier<String> fresh = () -> "loop_tape_" + names.getAndIncrement();
        var carries = List.of(initial.outputs().getFirst());
        var condition = Optional.of(initial.outputs().getLast());
        var loop = StructuredAdjoints.recordLoopMasks(StructuredOps.loop(Optional.of(limit), condition,
                carries, body, List.of("value")), fresh).forward();
        var inputs = List.of(input, limit, last, useDropout);
        var value = loop.outputs().getFirst();
        // An explicitly authored tape may emit the shadow, not the predicate the If actually read.
        var recordedBranch = (StructuredGraph.If) loop.body().steps().get(1);
        var originalCondition = new StructuredGraph.If(useDropout.name(), recordedBranch.whenTrue(),
                recordedBranch.whenFalse(), recordedBranch.outputs());
        var wrongEmissions = new java.util.ArrayList<>(loop.body().outputs());
        wrongEmissions.set(body.outputs().size(), shadowPredicate.outputs().getFirst());
        var wrongSteps = new java.util.ArrayList<>(loop.body().steps().subList(1, loop.body().steps().size()));
        wrongSteps.set(0, originalCondition);
        var wrongBody = new Block(body.inputs(), wrongSteps, wrongEmissions);
        var wrongTape = new StructuredGraph.Loop(loop.tripCount(), loop.condition(), loop.initial(), wrongBody, loop.outputs());
        assertTrue(StructuredAdjoints.jacobianFromLoopMasks(new Block(inputs, List.of(initial, wrongTape), List.of(value)),
                List.of(0), List.of("wrong_dx"), fresh).isEmpty());
        // A valid tape may publish under names also used inside the loop and the selected arm.
        var shadowHistory = StructuredOps.kernel(List.of(), List.of("choices", "kept_rows"),
                ignored -> List.of(Tensor.full(Shape.of(2), ScalarValue.bool(false)), Tensor.full(Shape.of(2), ScalarValue.bool(true))));
        var recordedBody = loop.body();
        var historyPorts = List.of(value, new Port("choices", loop.outputs().get(1).type()),
                new Port("coarse_mask", type(DataType.BOOL, Shape.unranked())),
                loop.outputs().get(3), new Port("kept_rows", loop.outputs().get(2).type()));
        var yesBody = recordedBranch.whenTrue();
        var yesSteps = new java.util.ArrayList<>(yesBody.steps());
        yesSteps.addFirst(shadowHistory);
        var collidingBranch = new StructuredGraph.If(recordedBranch.condition(),
                new Block(yesBody.inputs(), yesSteps, yesBody.outputs()), recordedBranch.whenFalse(), recordedBranch.outputs());
        var recordedSteps = new java.util.ArrayList<>(recordedBody.steps());
        recordedSteps.set(1, collidingBranch);
        recordedSteps.addFirst(shadowHistory);
        var maskAliases = new java.util.ArrayList<>(recordedBody.outputs());
        maskAliases.add(maskAliases.get(3));
        var withShadows = new StructuredGraph.Loop(loop.tripCount(), loop.condition(), loop.initial(),
                new Block(recordedBody.inputs(), recordedSteps, maskAliases), historyPorts);
        var gradient = StructuredAdjoints.jacobianFromLoopMasks(new Block(inputs, List.of(initial, withShadows), List.of(value)),
                List.of(0), List.of("dx"), fresh).orElseThrow();
        assertTrue(gradient.inputs().stream().noneMatch(port -> port.name().equals("coarse_mask")));
        var steps = new java.util.ArrayList<StructuredGraph.Step>(List.of(initial, withShadows));
        steps.addAll(gradient.steps());
        var root = new Block(inputs, steps, List.of(value, gradient.outputs().getFirst()));
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)),
                StateSnapshot.of(schema, Map.of(stream.name(), HostValue.longs(Shape.of(2), 19, 0).toByteArray())));
        for (String backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(artifact).compileInference()) {
                // Both nonempty cases stop after two steps. The first visits both draw sites:
                // only the first branch draw keeps its value. The second keeps both direct draws.
                for (long[] path : new long[][]{{0, 1, 0, 0}, {5, 1, 4, 2}, {5, 0, 2, 14}}) {
                    var before = session.snapshot().data(stream.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                    var result = session.run(List.of(scalar(3), HostValue.longs(SCALAR, path[0]),
                            HostValue.longs(SCALAR, 1), HostValue.copyOf(((ValueType.Tensor) useDropout.type()).descriptor(),
                                    new byte[]{(byte) path[1]})));
                    float forward = result.getFirst().toFloatArray()[0];
                    float derivative = result.getLast().toFloatArray()[0];
                    assertEquals((float) path[3], derivative, backend);
                    assertEquals(3f * path[3], forward, backend);
                    assertArrayEquals(new long[]{before[0], before[1] + path[2]},
                            session.snapshot().data(stream.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
                }
            }
        }
    }

    @ParameterizedTest
    @CsvSource({"xla, false", "iree, false", "xla, true", "iree, true"})
    void recordedScanKeepsVariableMasksInTraversalOrder(String backend, boolean publicHistory) {
        var data = new Port("x", type(DataType.FLOAT32, Shape.of(4)));
        var lengths = new Port("lengths", type(DataType.INT64, Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()))));
        var carry = new Port("carry", FLOAT);
        var length = new Port("length", INDEX);
        var slice = StructuredOps.kernel(List.of(data, length), List.of("row"), args -> List.of(RuntimeShapeOps.slice(args.getFirst(),
                Tensor.full(Shape.of(1), ScalarValue.int64(0)), args.getLast().expandDims(0), null, null)));
        var row = slice.outputs().getFirst();
        var rng = new StateEntry("stream", StateRole.RNG, INDEX.descriptor().withShape(Shape.of(2)));
        var schema = new StateSchema(List.of(rng));
        var x = Tensor.input(((ValueType.Tensor) row.type()).descriptor());
        var cursor = Tensor.input(rng.descriptor());
        var ratio = Tensor.scalar(ScalarValue.float32(.5f));
        var training = Tensor.scalar(ScalarValue.bool(true));
        var unused = RandomOps.dropoutWithMode(Tensor.concat(0, x, x), ratio, training, GraphRngState.fromTensor(cursor), Optional.of(19L));
        var drop = RandomOps.dropoutWithMode(x, ratio, training, unused.nextState(), Optional.of(19L));
        var kernel = new Kernel(List.of(row.name()), List.of(new Port("kept", new ValueType.Tensor(drop.output().descriptor()))),
                StateCapture.capture(CaptureRequest.forward(List.of(drop.output())).withInputs(List.of(x, cursor)), schema,
                        Map.of(rng.name(), cursor), Map.of(rng.name(), drop.nextState().tensor())), Map.of(), Map.of(rng.name(), rng.name()));
        var sum = StructuredOps.kernel(List.of(carry, kernel.outputs().getFirst()), List.of("next"),
                args -> List.of(args.getFirst().add(args.getLast().sum())));
        var initial = StructuredOps.kernel(List.of(), List.of("initial"), _ -> List.of(Tensor.scalar(ScalarValue.float32(0))));
        var next = sum.outputs().getFirst();
        var total = new Port("total", FLOAT);
        var exposed = new Port("exposed", new ValueType.Sequence(kernel.outputs().getFirst().type()));
        var column = type(DataType.FLOAT32, Shape.ofDimensions(new StaticDimension(1), DimensionExpressions.unknown(0, Optional.empty())));
        var dense = new Port("dense", column);
        var moment = StructuredOps.kernel(kernel.outputs(), List.of("moment"), args -> List.of(args.getFirst().sum().expandDims(0)));
        var body = publicHistory
                ? new Block(List.of(carry, length), List.of(slice, kernel, sum, moment), List.of(next, kernel.outputs().getFirst(), moment.outputs().getFirst()))
                : new Block(List.of(carry, length), List.of(slice, kernel, sum), List.of(next));
        var scan = new StructuredGraph.Scan(Optional.empty(), false, List.of(initial.outputs().getFirst().name(), lengths.name()),
                List.of(0), List.of(true), publicHistory ? List.of(0, -1) : List.of(), publicHistory ? List.of(false, true) : List.of(), body,
                publicHistory ? List.of(total, exposed, dense) : List.of(total));
        var index = new AtomicInteger();
        java.util.function.Supplier<String> fresh = () -> "variable_scan_tape_" + index.getAndIncrement();
        var plan = StructuredAdjoints.recordScanMasks(scan, fresh);
        var points = List.of(data, lengths);
        var objective = new java.util.ArrayList<StructuredGraph.Step>(List.of(initial, plan.forward()));
        if (publicHistory) {
            var firstIndex = StructuredOps.kernel(List.of(), List.of("first_index"), _ -> List.of(Tensor.scalar(ScalarValue.int64(0))));
            var first = StructuredOps.sequenceAt("first_item", exposed, firstIndex.outputs().getFirst());
            var joined = StructuredOps.kernel(List.of(total, first.outputs().getFirst(), dense), List.of("loss"),
                    args -> List.of(args.getFirst().add(args.get(1).sum()).add(
                            args.getLast().select(1, 0).sum())));
            objective.addAll(List.of(firstIndex, first, joined));
            total = joined.outputs().getFirst();
        }
        var gradient = StructuredAdjoints.jacobianFromLoopMasks(new Block(points, objective, List.of(total)),
                List.of(0), List.of("dx"), fresh).orElseThrow();
        var kept = plan.retaining(gradient.inputs().stream().map(Port::name).collect(java.util.stream.Collectors.toSet()));
        assertEquals(publicHistory ? 4 : 2, kept.outputs().size(), "the index stream must not retain an unused ragged mask");
        objective.set(1, kept);
        var steps = objective;
        steps.addAll(gradient.steps());
        var root = new Block(points, steps, List.of(total, kept.outputs().getLast(), gradient.outputs().getFirst()));
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)),
                StateSnapshot.of(schema, Map.of(rng.name(), HostValue.longs(Shape.of(2), 19, 0).toByteArray())));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var values = new float[]{2, 3, 5, 7};
            var input = HostValue.floats(Shape.of(values.length), values);
            var results = session.runValues(List.of(input, HostValue.longs(Shape.of(3), 2, 0, 4)));
            var masks = assertInstanceOf(SequenceValue.class, results.get(1)).elements().stream().map(HostValue.class::cast).toList();
            assertEquals(List.of(Shape.of(4), Shape.of(0), Shape.of(2)), masks.stream().map(mask -> mask.descriptor().shape()).toList());
            var expected = new float[values.length];
            float loss = 0;
            for (int step = 0; step < masks.size(); step++) {
                var bits = masks.get(step).toByteArray();
                int gain = publicHistory && (step == 0 || step == masks.size() - 1) ? 4 : 2;
                for (int i = 0; i < bits.length; i++) if (bits[i] != 0) {
                    expected[i] += gain;
                    loss += values[i] * gain;
                }
            }
            assertArrayEquals(new float[]{loss}, assertInstanceOf(HostValue.class, results.getFirst()).toFloatArray());
            assertArrayEquals(expected, assertInstanceOf(HostValue.class, results.getLast()).toFloatArray());
            if (!publicHistory) {
                var empty = session.runValues(List.of(input, HostValue.longs(Shape.of(0))));
                assertTrue(assertInstanceOf(SequenceValue.class, empty.get(1)).elements().isEmpty());
                assertArrayEquals(new float[values.length], assertInstanceOf(HostValue.class, empty.getLast()).toFloatArray());
            }
            assertArrayEquals(new long[]{19, 18}, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
        }
    }

    @ParameterizedTest
    @CsvSource({"xla, member", "iree, member", "xla, formal", "iree, formal", "xla, row-result", "iree, row-result",
            "xla, unused-formal", "iree, unused-formal", "xla, dense-result", "iree, dense-result", "xla, identity", "iree, identity"})
    void packedScanChecksStreamAndSequenceMemberExtents(String backend, String boundary) {
        var time = DimensionExpressions.unknown(0, Optional.empty());
        var width = DimensionExpressions.unknown(0, Optional.empty());
        var input = new Port("input", type(DataType.FLOAT32, Shape.ofDimensions(time, width)));
        var fixed = type(DataType.FLOAT32, Shape.of(2));
        var variable = type(DataType.FLOAT32, Shape.ofDimensions(width));
        var row = new Port("row", boundary.equals("formal") ? fixed : variable);
        boolean unusedFormal = boundary.equals("unused-formal");
        boolean denseResult = boundary.equals("dense-result");
        var other = new Port("other", type(DataType.FLOAT32, Shape.ofDimensions(time, DimensionExpressions.unknown(0, Optional.empty()))));
        var inputs = unusedFormal ? List.of(input, other) : List.of(input);
        var formals = unusedFormal ? List.of(row, new Port("unused", fixed)) : List.of(row);
        var bodyResult = boundary.equals("row-result") ? new Port(row.name(), fixed) : row;
        var items = new Port("items", new ValueType.Sequence(unusedFormal || denseResult ? variable : fixed));
        var partial = StructuredOps.kernel(List.of(row), List.of("partial"), args -> List.of(args.getFirst().sum()));
        var dense = new Port("dense", fixed);
        var alias = new Port("alias", fixed);
        var body = denseResult ? new Block(formals, List.of(partial), List.of(bodyResult, partial.outputs().getFirst()))
                : boundary.equals("identity") ? new Block(formals,
                        List.of(new StructuredGraph.Builtin(StructuredGraph.Kind.IDENTITY, List.of(row.name()), List.of(alias), 0, false)),
                        List.of(alias)) : new Block(formals, List.of(), List.of(bodyResult));
        var scan = new StructuredGraph.Scan(Optional.empty(), false, inputs.stream().map(Port::name).toList(),
                unusedFormal ? List.of(0, 0) : List.of(0), unusedFormal ? List.of(false, false) : List.of(false),
                denseResult ? List.of(0, 0) : List.of(0), denseResult ? List.of(false, false) : List.of(false),
                body, denseResult ? List.of(items, dense) : List.of(items));
        var index = StructuredOps.kernel(List.of(), List.of("index"), _ -> List.of(Tensor.scalar(ScalarValue.int64(0))));
        var first = StructuredOps.sequenceAt("first", items, index.outputs().getFirst());
        var total = StructuredOps.kernel(denseResult ? List.of(first.outputs().getFirst(), dense) : first.outputs(), List.of("total"),
                args -> List.of(denseResult ? args.getFirst().sum().add(args.getLast().sum()) : args.getFirst().sum()));
        var names = new AtomicInteger();
        var objective = new Block(inputs, List.of(scan, index, first, total), total.outputs());
        var gradient = StructuredAdjoints.jacobianAt(objective, inputs, List.of(0), List.of("dx"),
                () -> "checked_scan_" + names.getAndIncrement()).orElseThrow();
        var root = new Block(inputs, gradient.steps(), gradient.outputs());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(artifact(root)).compileInference();
             var primal = Execution.on(runtime).load(artifact(objective)).compileInference()) {
            var valid = HostValue.floats(Shape.of(1, 2), 3, 5);
            var invalid = HostValue.floats(Shape.of(1, 3), 3, 5, 7);
            var good = denseResult ? List.of(HostValue.floats(Shape.of(2, 2), 3, 5, 7, 11))
                    : unusedFormal ? List.of(valid, valid) : List.of(valid);
            var bad = denseResult ? List.of(HostValue.floats(Shape.of(3, 2), 3, 5, 7, 11, 13, 17))
                    : unusedFormal ? List.of(valid, invalid) : List.of(invalid);
            assertArrayEquals(denseResult ? new float[]{2, 2, 1, 1} : new float[]{1, 1},
                    session.run(good).getFirst().toFloatArray());
            assertThrows(IllegalArgumentException.class, () -> session.run(bad));
            assertArrayEquals(denseResult ? new float[]{34} : new float[]{8}, primal.run(good).getFirst().toFloatArray());
            assertThrows(IllegalArgumentException.class, () -> primal.run(bad));
        }
    }

    @Test void packedReplayDeclinesARankedCarryWithUnrankedSuccessor() {
        var vector = type(DataType.FLOAT32, Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())));
        var initial = new Port("initial", vector);
        var replacement = new Port("replacement", ANY_FLOAT);
        var stream = new Port("stream", type(DataType.FLOAT32, Shape.of(1)));
        var carry = new Port("carry", vector);
        var row = new Port("row", FLOAT);
        var scan = new StructuredGraph.Scan(Optional.empty(), false, List.of(initial.name(), stream.name()),
                List.of(0), List.of(false), List.of(0), List.of(false),
                new Block(List.of(carry, row), List.of(), List.of(replacement, row)),
                List.of(new Port("last", vector), new Port("items", new ValueType.Sequence(FLOAT))));
        var root = new Block(List.of(initial, replacement, stream), List.of(scan), scan.outputs());
        assertTrue(StructuredAdjoints.packedSequenceRow(root, ignored -> null, List::of).isEmpty());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(artifact(root)).compileInference()) {
            var values = session.runValues(List.of(HostValue.floats(Shape.of(2), 1, 2), HostValue.floats(Shape.of(2), 3, 5),
                    HostValue.floats(Shape.of(1), 7)));
            assertArrayEquals(new float[]{3, 5}, assertInstanceOf(HostValue.class, values.getFirst()).toFloatArray());
            var items = assertInstanceOf(SequenceValue.class, values.getLast());
            assertArrayEquals(new float[]{7}, assertInstanceOf(HostValue.class, items.elements().getFirst()).toFloatArray());
        }
    }

    @Test void packedReplayDeclinesTextSequenceWithoutChangingNativeScan() {
        var word = new Port("word", new ValueType.Text(Shape.of(2)));
        var stream = new Port("stream", type(DataType.FLOAT32, Shape.of(1)));
        var row = new Port("row", FLOAT);
        var actual = new Port("actual", word.type());
        var declared = new Port("actual", new ValueType.Text(Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()))));
        var alias = new StructuredGraph.Builtin(StructuredGraph.Kind.IDENTITY, List.of(word.name()), List.of(actual), 0, false);
        var scan = new StructuredGraph.Scan(Optional.empty(), false, List.of(stream.name()), List.of(0), List.of(false),
                List.of(0), List.of(false), new Block(List.of(row), List.of(alias), List.of(declared)),
                List.of(new Port("words", new ValueType.Sequence(declared.type()))));
        var region = new Block(List.of(stream), List.of(scan), scan.outputs());
        assertTrue(StructuredAdjoints.packedSequenceRow(region, name -> word.name().equals(name) ? word.type() : null, List::of).isEmpty());
        var root = new Block(List.of(word, stream), region.steps(), region.outputs());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(artifact(root)).compileInference()) {
            var input = StringTensorValue.of(Shape.of(2), List.of("first", "second"));
            var output = session.runValues(List.of(input, HostValue.floats(Shape.of(1), 0)));
            var items = assertInstanceOf(SequenceValue.class, output.getFirst());
            assertEquals(input.strings(), assertInstanceOf(StringTensorValue.class, items.elements().getFirst()).strings());
        }
    }

    @ParameterizedTest
    @CsvSource({"xla, false", "iree, false", "xla, true", "iree, true"})
    void rebindingScanToAFixedTimePreservesItsSequence(String backend, boolean nested) {
        var stream = new Port("stream", type(DataType.FLOAT32, Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()))));
        var point = new Port("point", type(DataType.FLOAT32, Shape.of(3)));
        var row = new Port("row", FLOAT);
        var wrap = StructuredOps.sequence("wrapped", List.of(row));
        var items = new Port("items", new ValueType.Sequence(nested ? wrap.outputs().getFirst().type() : FLOAT));
        var body = nested ? new Block(List.of(row), List.of(wrap), wrap.outputs()) : new Block(List.of(row), List.of(), List.of(row));
        var scan = new StructuredGraph.Scan(Optional.empty(), false, List.of(stream.name()), List.of(0), List.of(false),
                List.of(0), List.of(false), body, List.of(items));
        var names = new AtomicInteger();
        var rebound = StructuredValueReplay.rebindRegion(scan, Map.of(stream.name(), stream)::get, Map.of(stream.name(), point)::get,
                List.of("rebound"), () -> "rebinding_" + names.getAndIncrement()).orElseThrow();
        var root = new Block(List.of(point), List.of(rebound), rebound.outputs());
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var values = session.runValues(List.of(HostValue.floats(Shape.of(3), 2, 3, 5)));
            var sequence = assertInstanceOf(SequenceValue.class, values.getFirst());
            assertEquals(List.of(2f, 3f, 5f), sequence.elements().stream()
                    .map(value -> nested ? assertInstanceOf(SequenceValue.class, value).elements().getFirst() : value)
                    .map(HostValue.class::cast).map(value -> value.toFloatArray()[0]).toList());
        }
    }

    @ParameterizedTest
    @CsvSource({"xla, false", "iree, false", "xla, true", "iree, true"})
    void recordedStackedHistoryKeepsItsDifferentiableBranch(String backend, boolean scan) {
        var x = new Port("x", type(DataType.FLOAT32, Shape.of(1)));
        var count = new Port("count", INDEX);
        var indices = new Port("indices", type(DataType.INT64, Shape.of(2)));
        var input = scan ? indices : count;
        var index = new Port("i", INDEX);
        var active = new Port("active", BOOL);
        var rng = new StateEntry("stream", StateRole.RNG, INDEX.descriptor().withShape(Shape.of(2)));
        var schema = new StateSchema(List.of(rng));
        var cursor = Tensor.input(rng.descriptor());
        var sample = GraphRngState.fromTensor(cursor).uniform(Shape.of(1), DataType.FLOAT32);
        var draw = new Kernel(List.of(), List.of(new Port("sample", x.type())),
                StateCapture.capture(CaptureRequest.forward(List.of(sample.output())).withInputs(List.of(cursor)),
                        schema, Map.of(rng.name(), cursor), Map.of(rng.name(), sample.nextState().tensor())),
                Map.of(), Map.of(rng.name(), rng.name()));
        var choose = StructuredOps.kernel(List.of(index), List.of("pick"),
                args -> List.of(args.getFirst().equalTo(Tensor.scalar(ScalarValue.int64(0)))));
        var branch = StructuredOps.conditional(choose.outputs().getFirst(),
                new Block(List.of(), List.of(draw), draw.outputs()), new Block(List.of(), List.of(), List.of(x)), List.of("item"));
        var item = branch.outputs().getFirst();
        var counter = new AtomicInteger();
        java.util.function.Supplier<String> fresh = () -> "floating_tape_" + counter.getAndIncrement();
        StructuredGraph.Step forward;
        java.util.function.Function<java.util.Set<String>, ? extends StructuredGraph.Step> retain;
        if (scan) {
            var stream = StructuredOps.scan(Optional.empty(), false, List.of(indices), List.of(0), List.of(false),
                    List.of(0), List.of(false), new Block(List.of(index), List.of(choose, branch), List.of(item)), List.of("history"));
            var plan = StructuredAdjoints.recordScanMasks(stream, fresh);
            forward = plan.forward();
            retain = plan::retaining;
        } else {
            var loop = StructuredOps.loop(Optional.of(count), Optional.empty(), List.of(),
                    new Block(List.of(index, active), List.of(choose, branch), List.of(active, item)), List.of("history"));
            var plan = StructuredAdjoints.recordLoopMasks(loop, fresh);
            forward = plan.forward();
            retain = plan::retaining;
        }
        var history = forward.outputs().getFirst();
        var sum = StructuredOps.kernel(List.of(history), List.of("total"), args -> List.of(args.getFirst().sum()));
        var inputs = List.of(x, input);
        var gradient = StructuredAdjoints.jacobianFromLoopMasks(new Block(inputs, List.of(forward, sum), sum.outputs()),
                List.of(0), List.of("dx"), fresh).orElseThrow();
        var retained = retain.apply(gradient.inputs().stream().map(Port::name).collect(java.util.stream.Collectors.toSet()));
        var steps = new java.util.ArrayList<StructuredGraph.Step>(List.of(retained));
        steps.addAll(gradient.steps());
        var root = new Block(inputs, steps, List.of(history, gradient.outputs().getFirst()));
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)),
                StateSnapshot.of(schema, Map.of(rng.name(), HostValue.longs(Shape.of(2), 19, 0).toByteArray())));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var result = session.run(List.of(HostValue.floats(Shape.of(1), 3),
                    scan ? HostValue.longs(Shape.of(2), 0, 1) : HostValue.longs(SCALAR, 2)));
            var values = result.getFirst().toFloatArray();
            assertTrue(values[0] >= 0 && values[0] < 1);
            assertEquals(3f, values[1]);
            assertArrayEquals(new float[]{1}, result.getLast().toFloatArray());
            assertArrayEquals(new long[]{19, 1}, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void recordedLoopKeepsOnlyLiveFixedSamples(String backend) {
        int wide = 1024;
        var scale = new Port("scale", FLOAT);
        var limit = new Port("limit", INDEX);
        var active = new Port("active", BOOL);
        var carry = new Port("carry", FLOAT);
        var stream = new StateEntry("stream", StateRole.RNG, INDEX.descriptor().withShape(Shape.of(2)));
        var schema = new StateSchema(List.of(stream));
        var cursor = Tensor.input(stream.descriptor());
        var multiplier = Tensor.input(FLOAT.descriptor());
        var unused = GraphRngState.fromTensor(cursor).uniform(Shape.of(wide), DataType.FLOAT32);
        var draw = unused.nextState().uniform(SCALAR, DataType.FLOAT32);
        var weighted = new Port("weighted", FLOAT);
        var kernel = new Kernel(List.of(scale.name()), List.of(weighted),
                StateCapture.capture(CaptureRequest.forward(List.of(multiplier.mul(draw.output())))
                                .withInputs(List.of(multiplier, cursor)),
                        schema, Map.of(stream.name(), cursor), Map.of(stream.name(), draw.nextState().tensor())),
                Map.of(), Map.of(stream.name(), stream.name()));
        var accumulate = StructuredOps.kernel(List.of(carry, weighted), List.of("next"),
                args -> List.of(args.getFirst().add(args.getLast())));
        var zero = StructuredOps.kernel(List.of(), List.of("zero"), _ -> List.of(Tensor.scalar(ScalarValue.float32(0))));
        var body = new Block(List.of(new Port("iteration", INDEX), active, carry), List.of(kernel, accumulate),
                List.of(active, accumulate.outputs().getFirst()));
        var loop = StructuredOps.loop(Optional.of(limit), Optional.empty(), zero.outputs(), body, List.of("loss"));
        var names = new AtomicInteger();
        java.util.function.Supplier<String> fresh = () -> "sample_tape_" + names.getAndIncrement();
        var plan = StructuredAdjoints.recordLoopMasks(loop, fresh);
        var points = List.of(scale, limit);
        var loss = loop.outputs().getFirst();
        var gradient = StructuredAdjoints.jacobianFromLoopMasks(new Block(points, List.of(zero, plan.forward()), List.of(loss)),
                List.of(0), List.of("dx"), fresh).orElseThrow();
        var retained = plan.retaining(gradient.inputs().stream().map(Port::name).collect(java.util.stream.Collectors.toSet()));
        var liveSamples = plan.forward().outputs().getLast();
        assertEquals(List.of(loss, liveSamples), retained.outputs(),
                "the wide draw must not be retained just to compute the trip count");

        var steps = new java.util.ArrayList<StructuredGraph.Step>(List.of(zero, retained));
        steps.addAll(gradient.steps());
        var root = new Block(points, steps, List.of(loss, liveSamples, gradient.outputs().getFirst()));
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)),
                StateSnapshot.of(schema, Map.of(stream.name(), HostValue.longs(Shape.of(2), 19, 0).toByteArray())));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(artifact).compileInference()) {
            for (int trips : new int[]{0, 2}) {
                var values = session.run(List.of(scalar(2), HostValue.longs(SCALAR, trips)));
                assertEquals(Shape.of(trips), values.get(1).descriptor().shape());
                float expected = 0;
                for (var sample : values.get(1).toFloatArray()) expected += sample;
                assertArrayEquals(new float[]{2 * expected}, values.getFirst().toFloatArray());
                assertArrayEquals(new float[]{expected}, values.getLast().toFloatArray());
                assertArrayEquals(new long[]{19, (wide + 1L) * trips},
                        session.snapshot().data(stream.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            }
        }
    }

    @Test void pureLoopDirectSequenceEmissionRunsButIsNotAStackedPackedRecipe() {
        var limit = new Port("limit", INDEX);
        var iteration = new Port("iteration", INDEX);
        var active = new Port("active", BOOL);
        var result = new Port("visits", new ValueType.Sequence(INDEX));
        var body = new Block(List.of(iteration, active), List.of(), List.of(active, iteration));
        var loop = new StructuredGraph.Loop(Optional.of(limit.name()), Optional.empty(), List.of(), body, List.of(result));
        var root = new Block(List.of(limit), List.of(loop), List.of(result));
        assertTrue(StructuredAdjoints.packedSequenceRow(root, ignored -> null, List::of).isEmpty());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var run = Execution.on(runtime).load(artifact(root)).compileInference()) {
            var values = assertInstanceOf(SequenceValue.class, run.runValues(List.of(HostValue.longs(SCALAR, 3))).getFirst());
            assertEquals(List.of(0L, 1L, 2L), values.elements().stream().map(HostValue.class::cast)
                    .map(value -> value.toLongArray()[0]).toList());
            var empty = assertInstanceOf(SequenceValue.class, run.runValues(List.of(HostValue.longs(SCALAR, 0))).getFirst());
            assertTrue(empty.elements().isEmpty());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void publicLoopSampleHistoryCanDeclareABroaderRowShape(String backend) {
        var scale = new Port("scale", FLOAT);
        var limit = new Port("limit", INDEX);
        var active = new Port("active", BOOL);
        var carry = new Port("carry", FLOAT);
        var stream = new StateEntry("stream", StateRole.RNG, INDEX.descriptor().withShape(Shape.of(2)));
        var schema = new StateSchema(List.of(stream));
        var cursor = Tensor.input(stream.descriptor());
        var multiplier = Tensor.input(FLOAT.descriptor());
        var draw = GraphRngState.fromTensor(cursor).uniform(Shape.of(4), DataType.FLOAT32);
        var sample = new Port("sample", type(DataType.FLOAT32, Shape.of(4)));
        var weighted = new Port("weighted", FLOAT);
        var kernel = new Kernel(List.of(scale.name()), List.of(weighted, sample),
                StateCapture.capture(CaptureRequest.forward(List.of(multiplier.mul(draw.output().sum()), draw.output()))
                                .withInputs(List.of(multiplier, cursor)),
                        schema, Map.of(stream.name(), cursor), Map.of(stream.name(), draw.nextState().tensor())),
                Map.of(), Map.of(stream.name(), stream.name()));
        var accumulate = StructuredOps.kernel(List.of(carry, weighted), List.of("next"),
                args -> List.of(args.getFirst().add(args.getLast())));
        var zero = StructuredOps.kernel(List.of(), List.of("zero"), _ -> List.of(Tensor.scalar(ScalarValue.float32(0))));
        var loss = new Port("loss", FLOAT);
        var history = new Port("history", type(DataType.FLOAT32, Shape.ofDimensions(
                DimensionExpressions.unknown(0, Optional.empty()), DimensionExpressions.unknown(0, Optional.empty()))));
        var body = new Block(List.of(new Port("iteration", INDEX), active, carry), List.of(kernel, accumulate),
                List.of(active, accumulate.outputs().getFirst(), sample));
        var loop = new StructuredGraph.Loop(Optional.of(limit.name()), Optional.empty(), List.of(zero.outputs().getFirst().name()),
                body, List.of(loss, history));
        var names = new AtomicInteger();
        var input = List.of(scale, limit);
        var gradient = StructuredAdjoints.jacobianFromLoopMasks(new Block(input, List.of(zero, loop), List.of(loss)),
                List.of(0), List.of("dx"), () -> "public_sample_" + names.getAndIncrement()).orElseThrow();
        var steps = new java.util.ArrayList<StructuredGraph.Step>(List.of(zero, loop));
        steps.addAll(gradient.steps());
        var root = new Block(input, steps, List.of(loss, history, gradient.outputs().getFirst()));
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)),
                StateSnapshot.of(schema, Map.of(stream.name(), HostValue.longs(Shape.of(2), 19, 0).toByteArray())));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var run = Execution.on(runtime).load(model).compileInference()) {
            var results = run.run(List.of(scalar(2), HostValue.longs(SCALAR, 2)));
            assertEquals(Shape.of(2, 4), results.get(1).descriptor().shape());
            float total = 0;
            for (float item : results.get(1).toFloatArray()) total += item;
            assertArrayEquals(new float[]{2 * total}, results.getFirst().toFloatArray(), 1e-6f);
            assertArrayEquals(new float[]{total}, results.getLast().toFloatArray(), 1e-6f);
            assertArrayEquals(new long[]{19, 8}, run.snapshot().data(stream.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
        }
    }

    @ParameterizedTest
    @CsvSource({"xla, false", "iree, false", "xla, true", "iree, true"})
    void recordedLoopKeepsExactVariableMaskRowsThroughAnEarlyExit(String backend, boolean conditional) {
        var rowType = type(DataType.FLOAT32, Shape.ofDimensions(new StaticDimension(1),
                DimensionExpressions.unknown(0, Optional.empty()), DimensionExpressions.unknown(0, Optional.empty())));
        var rows = new Port("rows", new ValueType.Sequence(rowType));
        var scale = new Port("scale", FLOAT);
        var limit = new Port("limit", INDEX);
        var stop = new Port("stop", INDEX);
        var index = new Port("i", INDEX);
        var condition = new Port("active", BOOL);
        var carry = new Port("carry", FLOAT);
        var stream = new StateEntry("stream", StateRole.RNG, new TensorDescriptor(DataType.INT64, Shape.of(2)));
        var schema = new StateSchema(List.of(stream));

        var row = StructuredOps.sequenceAt("row", rows, index);
        var data = Tensor.input(rowType.descriptor());
        var multiplier = Tensor.input(FLOAT.descriptor());
        var state = Tensor.input(stream.descriptor());
        var ratio = Tensor.scalar(ScalarValue.float32(.5f));
        var training = Tensor.scalar(ScalarValue.bool(true));
        var unused = RandomOps.dropoutWithMode(Tensor.concat(0, data, data), ratio, training,
                GraphRngState.fromTensor(state), Optional.empty());
        var draw = RandomOps.dropoutWithMode(data.mul(multiplier), ratio, training, unused.nextState(), Optional.empty());
        var sampled = new Port("sampled", new ValueType.Tensor(draw.output().descriptor()));
        var kernel = new Kernel(List.of("row", "scale"), List.of(sampled),
                StateCapture.capture(CaptureRequest.forward(List.of(draw.output())).withInputs(List.of(data, multiplier, state)),
                        schema, Map.of(stream.name(), state), Map.of(stream.name(), draw.nextState().tensor())),
                Map.of(), Map.of(stream.name(), stream.name()));
        var rowSum = StructuredOps.kernel(List.of(sampled), List.of("row_sum"), args -> List.of(args.getFirst().sum()));
        var stepsInBody = new java.util.ArrayList<StructuredGraph.Step>(List.of(row));
        var sum = rowSum.outputs().getFirst();
        if (conditional) {
            var choose = StructuredOps.kernel(List.of(index), List.of("choose"),
                    args -> List.of(args.getFirst().equalTo(Tensor.scalar(ScalarValue.int64(1))).logicalNot()));
            var withoutDraw = StructuredOps.kernel(List.of(row.outputs().getFirst(), scale), List.of("plain"),
                    args -> List.of(args.getFirst().mul(args.getLast()).sum()));
            var branch = StructuredOps.conditional(choose.outputs().getFirst(),
                    new Block(List.of(), List.of(kernel, rowSum), rowSum.outputs()),
                    new Block(List.of(), List.of(withoutDraw), withoutDraw.outputs()), List.of("conditional_sum"));
            stepsInBody.add(choose);
            stepsInBody.add(branch);
            sum = branch.outputs().getFirst();
        } else {
            stepsInBody.add(kernel);
            stepsInBody.add(rowSum);
        }
        var total = StructuredOps.kernel(List.of(carry, sum), List.of("total"),
                args -> List.of(args.getFirst().add(args.getLast())));
        var again = StructuredOps.kernel(List.of(index, stop), List.of("again"),
                args -> List.of(args.getFirst().lessThan(args.getLast())));
        var initial = StructuredOps.kernel(List.of(), List.of("zero", "enter"),
                _ -> List.of(Tensor.scalar(ScalarValue.float32(0)), Tensor.scalar(ScalarValue.bool(true))));
        stepsInBody.add(total);
        stepsInBody.add(again);
        var body = new Block(List.of(index, condition, carry), stepsInBody,
                List.of(again.outputs().getFirst(), total.outputs().getFirst(), sum));
        var loop = StructuredOps.loop(Optional.of(limit), Optional.of(initial.outputs().getLast()),
                List.of(initial.outputs().getFirst()), body, List.of("loss", "sums"));
        var names = new AtomicInteger();
        java.util.function.Supplier<String> fresh = () -> "variable_mask_" + names.getAndIncrement();
        var plan = StructuredAdjoints.recordLoopMasks(loop, fresh);
        var forward = plan.forward();
        var points = List.of(rows, scale, limit, stop);
        var steps = new java.util.ArrayList<StructuredGraph.Step>(List.of(initial));
        steps.add(forward);
        var loss = loop.outputs().getFirst();
        var gradient = StructuredAdjoints.jacobianFromLoopMasks(new Block(points, steps, List.of(loss)),
                List.of(1), List.of("dx"), fresh).orElseThrow();
        var retained = plan.retaining(gradient.inputs().stream().map(Port::name).collect(java.util.stream.Collectors.toSet()));
        var masksRetained = retained.outputs().stream().filter(port -> port.type() instanceof ValueType.Sequence).toList();
        assertEquals(1, masksRetained.size(), "the first mask must not be retained just to compute the trip count");
        var mask = masksRetained.getFirst();
        steps.clear();
        steps.add(initial);
        steps.add(retained);
        steps.addAll(gradient.steps());

        var root = new Block(points, steps, List.of(loss, loop.outputs().getLast(), mask, gradient.outputs().getFirst()));
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)),
                StateSnapshot.of(schema, Map.of(stream.name(), HostValue.longs(Shape.of(2), 19, 0).toByteArray())));
        var members = List.of(HostValue.floats(Shape.of(1, 1, 4), 1, 2, 3, 5), HostValue.floats(Shape.of(1, 2, 2), 7, 11, 13, 17),
                HostValue.floats(Shape.of(1, 0, 2)), HostValue.floats(Shape.of(1, 3, 1), 19, 23, 29));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(artifact).compileInference()) {
            for (long stepsLimit : new long[]{0, 9}) {
                int executed = stepsLimit == 0 ? 0 : members.size();
                var result = session.runValues(List.of(SequenceValue.of(rowType, members), scalar(3),
                        HostValue.longs(SCALAR, stepsLimit), HostValue.longs(SCALAR, 3)));
                var masks = ((SequenceValue) result.get(2)).elements();
                assertEquals(executed, masks.size());
                float[] sums = new float[executed];
                float dx = 0;
                long elements = 0;
                for (int i = 0; i < executed; i++) {
                    var member = members.get(i);
                    var kept = (HostValue) masks.get(i);
                    boolean drew = !conditional || i != 1;
                    assertEquals(drew ? member.descriptor().shape() : Shape.of(1, 0, 0), kept.descriptor().shape());
                    var weights = member.toFloatArray();
                    var bits = kept.toByteArray();
                    if (drew) elements += 3L * weights.length; // Only the second draw's mask is retained.
                    for (int j = 0; j < weights.length; j++) {
                        float factor = drew ? (bits[j] != 0 ? 2 : 0) : 1;
                        dx += factor * weights[j];
                        sums[i] += 3 * factor * weights[j];
                    }
                }
                assertArrayEquals(sums, ((HostValue) result.get(1)).toFloatArray());
                assertArrayEquals(new float[]{3 * dx}, ((HostValue) result.getFirst()).toFloatArray());
                assertArrayEquals(new float[]{dx}, ((HostValue) result.getLast()).toFloatArray());
                assertArrayEquals(new long[]{19, elements}, session.snapshot().data(stream.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void recordedLoopIgnoresPublicMaskSequenceCutsWhenReplayingDropout(String backend) {
        var rowType = type(DataType.FLOAT32, Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())));
        var rows = new Port("rows", new ValueType.Sequence(rowType));
        var scale = new Port("scale", FLOAT);
        var limit = new Port("limit", INDEX);
        var index = new Port("i", INDEX);
        var active = new Port("active", BOOL);
        var total = new Port("total", FLOAT);
        var stream = new StateEntry("stream", StateRole.RNG, new TensorDescriptor(DataType.INT64, Shape.of(2)));
        var schema = new StateSchema(List.of(stream));

        var row = StructuredOps.sequenceAt("row", rows, index);
        var data = Tensor.input(rowType.descriptor());
        var multiplier = Tensor.input(FLOAT.descriptor());
        var cursor = Tensor.input(stream.descriptor());
        var ratio = Tensor.scalar(ScalarValue.float32(.5f));
        var training = Tensor.scalar(ScalarValue.bool(true));
        var weighted = data.mul(multiplier);
        var first = RandomOps.dropoutWithMode(weighted, ratio, training, GraphRngState.fromTensor(cursor), Optional.empty());
        var second = RandomOps.dropoutWithMode(weighted, ratio, training, first.nextState(), Optional.empty());
        var contribution = new Port("contribution", FLOAT);
        var maskType = new ValueType.Tensor(first.mask().descriptor());
        var mask = new Port("mask", maskType);
        var draw = new Kernel(List.of("row", "scale"), List.of(contribution, mask),
                StateCapture.capture(CaptureRequest.forward(List.of(first.output().add(second.output()).sum(), first.mask()))
                                .withInputs(List.of(data, multiplier, cursor)),
                        schema, Map.of(stream.name(), cursor), Map.of(stream.name(), second.nextState().tensor())),
                Map.of(), Map.of(stream.name(), stream.name()));
        var zero = StructuredOps.kernel(List.of(), List.of("zero"), _ -> List.of(Tensor.scalar(ScalarValue.float32(0))));
        var empty = StructuredOps.sequenceEmpty("empty", maskType);
        var previous = new Port("previous", empty.outputs().getFirst().type());
        var append = StructuredOps.sequenceInsert("next", previous, mask, Optional.empty());
        var accumulate = StructuredOps.kernel(List.of(total, contribution), List.of("accumulated"),
                args -> List.of(args.getFirst().add(args.getLast())));
        var body = new Block(List.of(index, active, total, previous), List.of(row, draw, append, accumulate),
                List.of(active, accumulate.outputs().getFirst(), append.outputs().getFirst()));
        var loop = StructuredOps.loop(Optional.of(limit), Optional.empty(), List.of(zero.outputs().getFirst(), empty.outputs().getFirst()),
                body, List.of("loss", "public_masks"));
        var loss = loop.outputs().getFirst();
        var publicMasks = loop.outputs().getLast();
        var points = List.of(rows, scale, limit, publicMasks);
        var names = new AtomicInteger();
        java.util.function.Supplier<String> fresh = () -> "cut_loop_tape_" + names.getAndIncrement();
        var plan = StructuredAdjoints.recordLoopMasks(loop, fresh);
        var forward = plan.forward();
        var steps = new java.util.ArrayList<StructuredGraph.Step>(List.of(zero, empty));
        steps.add(forward);
        var gradient = StructuredAdjoints.jacobianFromLoopMasks(new Block(points, steps, List.of(loss)),
                List.of(1), List.of("dx"), fresh).orElseThrow();

        var initial = StateSnapshot.of(schema, Map.of(stream.name(), HostValue.longs(Shape.of(2), 19, 0).toByteArray()));
        var primal = new Block(points.subList(0, 3), List.of(zero, empty, loop), List.of(loss, publicMasks));
        var reference = new ModelArtifact(ModelProgram.structured(new StructuredGraph(primal, schema)), initial);
        var retained = plan.retaining(gradient.inputs().stream().map(Port::name).collect(java.util.stream.Collectors.toSet()));
        var outputs = new java.util.ArrayList<>(retained.outputs());
        // The derivative's public coordinate is supplied by the caller, not by the executed loop.
        outputs.set(1, new Port("actual_masks", publicMasks.type()));
        var actual = new StructuredGraph.Loop(retained.tripCount(), retained.condition(), retained.initial(), retained.body(), outputs);
        steps.clear();
        steps.addAll(List.of(zero, empty));
        steps.add(actual);
        steps.addAll(gradient.steps());
        var root = new Block(points, steps, List.of(loss, gradient.outputs().getFirst()));
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), initial);

        var operands = List.<Value>of(SequenceValue.of(rowType,
                List.of(HostValue.floats(Shape.of(1), 1), HostValue.floats(Shape.of(2), 2, 4))), scalar(3), HostValue.longs(SCALAR, 2));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var original = Execution.on(runtime).load(reference).compileInference();
             var session = Execution.on(runtime).load(artifact).compileInference()) {
            var observed = original.runValues(operands);
            var expected = ((HostValue) observed.getFirst()).toFloatArray();
            var opposite = ((SequenceValue) observed.getLast()).elements().stream().map(value -> {
                var member = (HostValue) value;
                var bits = member.toByteArray();
                for (int i = 0; i < bits.length; i++) bits[i] ^= 1;
                return HostValue.copyOf(member.descriptor(), bits);
            }).toList();
            for (int length : new int[]{opposite.size(), 1}) {
                session.restore(initial);
                var withCut = new java.util.ArrayList<>(operands);
                withCut.add(SequenceValue.of(maskType, opposite.subList(0, length)));
                var result = session.runValues(withCut);
                assertArrayEquals(expected, ((HostValue) result.getFirst()).toFloatArray());
                assertArrayEquals(new float[]{expected[0] / 3}, ((HostValue) result.getLast()).toFloatArray());
                assertArrayEquals(new long[]{19, 6}, session.snapshot().data(stream.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            }
        }
    }

    @Test void recordedMapJacobianUsesTheForwardDrawWithoutAdvancingSessionAgain() {
        var map = new ValueType.Associative(ValueType.KeyType.INT64, FLOAT);
        var point = new Port("point", map);
        var stream = new StateEntry("stream", StateRole.RNG, new TensorDescriptor(DataType.INT64, Shape.of(2)));
        var schema = new StateSchema(List.of(stream));
        var entry = StructuredOps.randomState(stream, "entry");
        var cursor = entry.outputs().getFirst();
        var draw = StructuredOps.kernel(List.of(cursor), List.of("sample", "next"), args -> {
            var uniform = RandomOps.uniform(SCALAR, DataType.FLOAT32, GraphRngState.fromTensor(args.getFirst()));
            return List.of(uniform.output(), uniform.nextState().tensor());
        });
        var sample = draw.outputs().getFirst();
        var packed = CollectionAdjoints.packMap(point.name(), map, "packed");
        var loss = StructuredOps.kernel(List.of(packed.outputs().getFirst(), sample), List.of("loss"),
                args -> List.of(args.getFirst().sum().mul(args.getLast())));
        var objective = new Block(List.of(point, cursor), List.of(packed, draw, loss),
                List.of(loss.outputs().getFirst(), sample));
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.recordedJacobian(objective, List.of(sample), List.of(0), List.of("gradient"),
                () -> "map_tape_" + names.getAndIncrement()).orElseThrow();

        var successor = Tensor.input(stream.descriptor());
        var update = StatefulTraining.capture(schema, Map.of(draw.outputs().getLast().name(), successor),
                Map.of(stream.name(), Tensor.input(stream.descriptor())), Map.of(), Map.of(stream.name(), successor));
        var commit = new Kernel(update.inputs(), List.of(), update.graph(), Map.of(), Map.of(stream.name(), stream.name()));
        var steps = new java.util.ArrayList<StructuredGraph.Step>(List.of(entry, packed, draw, loss, commit));
        steps.addAll(derivative.steps());
        var root = new Block(List.of(point), steps, List.of(sample, derivative.outputs().getFirst()));
        var initial = StateSnapshot.of(schema, Map.of(stream.name(), HostValue.longs(Shape.of(2), 391, 5).toByteArray()));
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), initial);
        var values = MapValue.of(map, Map.of(-2L, scalar(3), 9L, scalar(-1)));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(artifact).compileInference()) {
            var result = session.runValues(List.of(values));
            var observed = ((HostValue) result.getFirst()).toFloatArray();
            var gradient = (MapValue) result.getLast();
            assertEquals(values.entries().keySet(), gradient.entries().keySet());
            for (var member : gradient.entries().values()) {
                assertEquals(SCALAR, ((HostValue) member).descriptor().shape());
                assertArrayEquals(observed, ((HostValue) member).toFloatArray());
            }
            assertArrayEquals(new long[]{391, 6}, session.snapshot().data(stream.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
        }
    }

    @Test void zipMapScoreAdjointRoutesSparseColumnsWithoutChangingSelectedBits() throws Exception {
        var scores = new Port("scores", type(DataType.FLOAT32, Shape.of(2, 2)));
        var index = new Port("row", INDEX);
        var columns = new Port("classes", type(DataType.INT64, Shape.of(2)));
        var route = new CollectionAdjoints.ScatterColumns(new long[]{2, 0}, 3);
        var kernel = StructuredOps.kernel(List.of(scores, index, columns), List.of("value", "jacobian"), in -> {
            var result = StructuredAdjoints.projectZipMap(in.getFirst(), in.get(1), in.get(2), route, false);
            var body = io.github.pho001.synaptik.tensor.FunctionBody.recomputing(in, List.of(result));
            return List.of(result, io.github.pho001.synaptik.tensor.autograd.RuntimeAutograd.jacobian(body, 0, in, List.of(0)).getFirst());
        });
        var model = save(new Block(List.of(scores, index, columns), List.of(kernel), kernel.outputs()), "zipmap-sparse");
        var data = HostValue.floats(Shape.of(2, 2), 2, 3, -0.0f, 7);
        var mapping = HostValue.longs(Shape.of(2), route.columns());
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var result = session.runValues(List.of(data, HostValue.longs(SCALAR, -1), mapping));
                var projected = (HostValue) result.getFirst();
                assertArrayEquals(new float[]{7, 0, -0.0f}, projected.toFloatArray());
                assertArrayEquals(new float[]{0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0}, ((HostValue) result.getLast()).toFloatArray());
                assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(data, HostValue.longs(SCALAR, -3), mapping)));
            }
        }
    }

    @Test void reboundOptionalSequenceUsesTheReplacementMemberShape() throws Exception {
        var position = new Port("position", INDEX);
        var original = new Port("original", new ValueType.OptionalValue(ROWS));
        var originalRead = StructuredOps.getElement("sequence", original);
        var originalSelect = StructuredOps.sequenceAt("member", originalRead.outputs().getFirst(), position);
        var vector = type(DataType.FLOAT32, Shape.of(2));
        var rows = new ValueType.Sequence(vector);
        var point = new Port("point", new ValueType.OptionalValue(rows));
        var read = StructuredOps.rebindCollection(originalRead, List.of(point), "at_point");
        var select = StructuredOps.rebindCollection(originalSelect, List.of(read.outputs().getFirst(), position), "selected");
        assertEquals(vector, select.outputs().getFirst().type());
        var model = save(new Block(List.of(point, position), List.of(read, select), select.outputs()), "rebound-optional");
        var row = HostValue.floats(Shape.of(2), -1, 4);
        var present = OptionalValue.of(rows, SequenceValue.of(vector, List.of(row)));
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var index = HostValue.longs(SCALAR, -1);
                var selected = (HostValue) session.runValues(List.of(present, index)).getFirst();
                assertEquals(row.descriptor().shape(), selected.descriptor().shape());
                assertArrayEquals(row.toFloatArray(), selected.toFloatArray());
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(OptionalValue.empty(rows), index)));
            }
        }
    }

    @Test void sequenceSelectionJacobianUsesTheReplacementMembershipAndMemberRanks() throws Exception {
        var point = new Port("point", ROWS);
        var position = new Port("position", INDEX);
        var names = new java.util.concurrent.atomic.AtomicInteger();
        var steps = StructuredAdjoints.sequenceAtJacobian(point, position, "jacobian", () -> "temp_" + names.getAndIncrement());
        var restored = save(new Block(List.of(point, position), steps, steps.getLast().outputs()), "sequence-adjoint");
        var values = SequenceValue.of(ANY_FLOAT, List.of(scalar(9), HostValue.floats(Shape.of(2), 2, 3),
                HostValue.floats(Shape.of(0, 2))));
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(restored).compileInference()) {
                var selected = (SequenceValue) session.runValues(List.of(values, HostValue.longs(SCALAR, -2))).getFirst();
                assertMembers(selected, List.of(HostValue.floats(Shape.of(2), 0, 0),
                        HostValue.floats(Shape.of(2, 2), 1, 0, 0, 1), HostValue.floats(Shape.of(2, 0, 2))));
                var empty = (SequenceValue) session.runValues(List.of(values, HostValue.longs(SCALAR, -1))).getFirst();
                assertMembers(empty, List.of(HostValue.floats(Shape.of(0, 2)),
                        HostValue.floats(Shape.of(0, 2, 2)), HostValue.floats(Shape.of(0, 2, 0, 2))));
                assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(values, HostValue.longs(SCALAR, -4))));
                var one = (SequenceValue) session.runValues(List.of(SequenceValue.of(ANY_FLOAT, List.of(scalar(5))),
                        HostValue.longs(SCALAR, 0))).getFirst();
                assertMembers(one, List.of(scalar(1)));
            }
        }
    }

    @Test void stackedSequenceJacobianUsesOutputAxisOrderAndPermitsEmptyMembers() throws Exception {
        var point = new Port("point", ROWS);
        var names = new java.util.concurrent.atomic.AtomicInteger();
        var steps = StructuredAdjoints.sequenceConcatenateJacobian(point, -1, true,
                "jacobian", () -> "temp_" + names.getAndIncrement());
        var model = save(new Block(List.of(point), steps, steps.getLast().outputs()), "stacked-jacobian");
        var nonempty = SequenceValue.of(ANY_FLOAT, List.of(HostValue.floats(Shape.of(2), 5, 6), HostValue.floats(Shape.of(2), 7, 8)));
        var zero = HostValue.floats(Shape.of(0));
        var emptyMembers = SequenceValue.of(ANY_FLOAT, List.of(zero, zero));
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var memberJacobian = Shape.of(2, 2, 2);
                assertMembers((SequenceValue) session.runValues(List.of(nonempty)).getFirst(),
                        List.of(HostValue.floats(memberJacobian, 1, 0, 0, 0, 0, 1, 0, 0),
                                HostValue.floats(memberJacobian, 0, 0, 1, 0, 0, 0, 0, 1)));
                var zeroJacobian = HostValue.floats(Shape.of(0, 2, 0));
                assertMembers((SequenceValue) session.runValues(List.of(emptyMembers)).getFirst(), List.of(zeroJacobian, zeroJacobian));
                var incompatible = SequenceValue.of(ANY_FLOAT, List.of(zero, nonempty.get(0)));
                assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(incompatible)));
            }
        }
    }

    @Test void packedSequenceLayoutSpecializesIndependentLaneAndRankCounts() throws Exception {
        var sequence = new Port("sequence", ROWS);
        var values = CollectionAdjoints.packSequence(sequence.name(), ROWS, "data");
        var layout = CollectionAdjoints.sequenceLayout(sequence.name(), ROWS, List.of("lanes", "dimensions", "ranks"));
        var kernel = StructuredOps.kernel(layout.outputs(), List.of("packed_layout"), tensors -> List.of(
                Tensor.concat(0, tensors.get(0), tensors.get(1), tensors.get(2))));
        var model = save(new Block(List.of(sequence), List.of(values, layout, kernel),
                List.of(values.outputs().getFirst(), kernel.outputs().getFirst())), "packed-layout");
        var members = SequenceValue.of(ANY_FLOAT, List.of(scalar(9), HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6),
                HostValue.floats(Shape.of(0))));
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var actual = session.runValues(List.of(members));
                assertArrayEquals(new float[]{9, 1, 2, 3, 4, 5, 6}, ((HostValue) actual.getFirst()).toFloatArray());
                assertArrayEquals(new long[]{0, 1, 7, 7, 2, 3, 0, 0, 0, 2, 3}, ((HostValue) actual.get(1)).toLongArray());
                var empty = session.runValues(List.of(SequenceValue.of(ANY_FLOAT, List.of())));
                assertEquals(Shape.of(0), ((HostValue) empty.getFirst()).descriptor().shape());
                assertArrayEquals(new long[]{0, 0}, ((HostValue) empty.get(1)).toLongArray());
            }
        }
    }

    @Test void optionalPackingDistinguishesAbsenceEmptySequenceAndEmptyMembers() throws Exception {
        var point = new Port("point", new ValueType.OptionalValue(ROWS));
        var has = StructuredOps.hasElement("present", Optional.of(point));
        var flag = has.outputs().getFirst();
        var next = new java.util.concurrent.atomic.AtomicInteger();
        var packed = CollectionAdjoints.packPresentSequence(point, flag,
                List.of("lanes", "offsets", "dimensions", "shape_offsets"), () -> "packed_" + next.getAndIncrement());
        var outputs = List.of(flag, packed.outputs().get(0), packed.outputs().get(1),
                packed.outputs().get(2), packed.outputs().get(3));
        var model = save(new Block(List.of(point), List.of(has, packed), outputs), "optional-packing");
        var empty = SequenceValue.of(ANY_FLOAT, List.of());
        var ragged = SequenceValue.of(ANY_FLOAT, List.of(scalar(13), HostValue.floats(Shape.of(0, 3)),
                HostValue.floats(Shape.of(1, 2), -0f, 17)));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            for (var pointValue : List.of(OptionalValue.empty(ROWS), OptionalValue.of(ROWS, empty))) {
                var results = session.runValues(List.of(pointValue));
                assertArrayEquals(new byte[]{(byte) (pointValue.value().isPresent() ? 1 : 0)},
                        ((HostValue) results.getFirst()).toByteArray());
                assertEquals(Shape.of(0), ((HostValue) results.get(1)).descriptor().shape());
                assertArrayEquals(new long[]{0}, ((HostValue) results.get(2)).toLongArray());
                assertArrayEquals(new long[0], ((HostValue) results.get(3)).toLongArray());
                assertArrayEquals(new long[]{0}, ((HostValue) results.get(4)).toLongArray());
            }
            var results = session.runValues(List.of(OptionalValue.of(ROWS, ragged)));
            assertArrayEquals(new byte[]{1}, ((HostValue) results.getFirst()).toByteArray());
            assertArrayEquals(new float[]{13, -0f, 17}, ((HostValue) results.get(1)).toFloatArray());
            assertArrayEquals(new long[]{0, 1, 1, 3}, ((HostValue) results.get(2)).toLongArray());
            assertArrayEquals(new long[]{0, 3, 1, 2}, ((HostValue) results.get(3)).toLongArray());
            assertArrayEquals(new long[]{0, 0, 2, 4}, ((HostValue) results.get(4)).toLongArray());
        }
    }

    @Test void editedSequenceAdjointRoutesReplacementMembershipWithoutInspectingInsertions() throws Exception {
        var point = new Port("point", ROWS);
        var insert = new Port("insert", INDEX);
        var erase = new Port("erase", INDEX);
        var select = new Port("select", INDEX);
        var edits = List.of(new SequenceAdjoints.Edit(Kind.SEQUENCE_INSERT, Optional.of(insert)),
                new SequenceAdjoints.Edit(Kind.SEQUENCE_INSERT, Optional.empty()),
                new SequenceAdjoints.Edit(Kind.SEQUENCE_ERASE, Optional.of(erase)));
        var names = new java.util.concurrent.atomic.AtomicInteger();
        var route = SequenceAdjoints.selectEdited(point, edits, select, () -> "temp_" + names.getAndIncrement());
        var restored = save(new Block(List.of(point, insert, erase, select), route.steps(),
                List.of(route.origin(), route.coordinates(), route.shape())), "edited-sequence-adjoint");
        var replacement = SequenceValue.of(ANY_FLOAT, List.of(scalar(9), HostValue.floats(Shape.of(2, 1), 2, 3),
                HostValue.floats(Shape.of(0, 2))));
        var empty = SequenceValue.of(ANY_FLOAT, List.of());
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(restored).compileInference()) {
                assertRoute(session.runValues(editPoint(replacement, 0, 1, 1)), 1, new long[]{1, 2}, 2, 1);
                assertRoute(session.runValues(editPoint(replacement, 0, 1, 2)), 2, new long[0], 0, 2);
                assertRoute(session.runValues(editPoint(replacement, 0, 2, 1)), 0, new long[]{0});
                assertRoute(session.runValues(editPoint(replacement, 0, 1, -1)), -2, new long[0]);
                assertRoute(session.runValues(editPoint(replacement, 0, 1, -4)), -1, new long[0]);
                assertRoute(session.runValues(editPoint(empty, 0, -1, 0)), -1, new long[0]);
                assertThrows(IllegalArgumentException.class, () -> session.runValues(editPoint(replacement, 4, 1, 0)));
                assertThrows(IllegalArgumentException.class, () -> session.runValues(editPoint(replacement, 0, 5, 0)));
                assertThrows(IllegalArgumentException.class, () -> session.runValues(editPoint(replacement, 0, 1, -5)));
            }
        }
    }

    private static List<Value> editPoint(SequenceValue point, long insert, long erase, long select) {
        return List.of(point, HostValue.longs(SCALAR, insert), HostValue.longs(SCALAR, erase), HostValue.longs(SCALAR, select));
    }

    private static void assertRoute(List<Value> route, long origin, long[] coordinates, long... shape) {
        assertArrayEquals(new long[]{origin}, ((HostValue) route.getFirst()).toLongArray());
        var index = (HostValue) route.get(1);
        assertEquals(Shape.of(coordinates.length, 1), index.descriptor().shape());
        assertArrayEquals(coordinates, index.toLongArray());
        assertArrayEquals(shape, ((HostValue) route.get(2)).toLongArray());
    }

    private ModelArtifact save(Block root, String name) throws Exception {
        var path = directory.resolve(name + ".synmodel");
        Artifacts.save(path, artifact(root));
        return Artifacts.load(path);
    }

    private static ModelArtifact artifact(Block root) {
        var schema = new StateSchema(List.of());
        return new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
    }

    private static void assertEmpty(Value value, ValueType elementType) {
        var sequence = (SequenceValue) value;
        assertEquals(new ValueType.Sequence(elementType), sequence.type());
        assertTrue(sequence.elements().isEmpty());
    }

    private static void assertMembers(SequenceValue sequence, List<HostValue> expected) {
        assertEquals(expected.size(), sequence.size());
        for (int i = 0; i < expected.size(); i++) {
            var got = (HostValue) sequence.get(i);
            assertEquals(expected.get(i).descriptor(), got.descriptor());
            assertArrayEquals(expected.get(i).toByteArray(), got.toByteArray());
        }
    }
    private static ValueType.Tensor type(DataType dtype, Shape shape) { return new ValueType.Tensor(new TensorDescriptor(dtype, shape)); }
    private static HostValue scalar(float value) { return HostValue.floats(SCALAR, value); }
    private static HostValue bool(boolean value) { return HostValue.copyOf(BOOL.descriptor(), new byte[] {(byte) (value ? 1 : 0)}); }
}
