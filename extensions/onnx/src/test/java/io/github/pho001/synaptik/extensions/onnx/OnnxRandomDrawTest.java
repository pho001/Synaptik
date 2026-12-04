package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.RandomResult;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxRandomDrawTest {
    @TempDir Path directory;

    @Test void seededStreamsContinueAcrossSnapshotsAndRestartAfterOnnxExport() throws Exception {
        var graph = GraphProto.newBuilder().setName("seeded_stream")
                .addInput(port("template", OnnxTensor.INT32, -1, 2))
                .addOutput(port("uniform", OnnxTensor.FLOAT32, -1, 2)).addOutput(port("normal", OnnxTensor.FLOAT64, 3))
                .addNode(NodeProto.newBuilder().setOpType("RandomUniformLike").addInput("template").addOutput("uniform")
                        .addAttribute(integer("dtype", OnnxTensor.FLOAT32.number)).addAttribute(real("seed", 17.75f)))
                .addNode(draw("RandomNormal", "normal", 31f, 3).addAttribute(integer("dtype", OnnxTensor.FLOAT64.number))
                        .addAttribute(real("mean", 2f)).addAttribute(real("scale", .75f)));
        var model = read(graph, 1, 3);
        var exported = directory.resolve("seeded.onnx");
        Onnx.write(exported, model);
        var reimported = Onnx.read(exported);
        var template = List.of(HostValue.ints(Shape.of(3, 2), 1, 2, 3, 4, 5, 6));
        var changedValues = List.of(HostValue.ints(Shape.of(3, 2), -1, -2, -3, -4, -5, -6));
        var empty = List.of(HostValue.ints(Shape.of(0, 2)));
        var checkpoint = directory.resolve("rng.synmodel");
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference();
                 var restarted = Execution.on(runtime).load(reimported).polymorphic().compileInference()) {
                var first = session.run(template);
                same(first, restarted.run(changedValues), provider);
                assertEquals(10, counter(session.snapshot()));
                session.save(checkpoint);
                var next = session.run(empty);
                assertEquals(Shape.of(0, 2), next.getFirst().descriptor().shape());
                assertFalse(Arrays.equals(first.getLast().toByteArray(), next.getLast().toByteArray()), provider);
                assertEquals(14, counter(session.snapshot()));
                same(next, restarted.run(empty), provider);
                try (var resumed = Execution.on(runtime).load(Artifacts.loadCurrent(checkpoint)).polymorphic().compileInference()) {
                    same(next, resumed.run(empty), provider);
                    assertEquals(14, counter(resumed.snapshot()));
                }
            }
        }
    }

    @Test void onlyTheSelectedIfBranchConsumesRandomState() throws Exception {
        var yes = GraphProto.newBuilder().setName("draw_in_branch").addOutput(port("then_value", OnnxTensor.FLOAT32, 4))
                .addNode(draw("RandomUniform", "then_value", 17f, 4));
        var no = GraphProto.newBuilder().setName("unused_branch").addOutput(port("x", OnnxTensor.FLOAT32, 4));
        var graph = GraphProto.newBuilder().setName("branch_rng").addInput(port("enabled", OnnxTensor.BOOL))
                .addInput(port("x", OnnxTensor.FLOAT32, 4)).addOutput(port("conditional", OnnxTensor.FLOAT32, 4))
                .addOutput(port("following", OnnxTensor.FLOAT32, 4))
                .addNode(NodeProto.newBuilder().setOpType("If").addInput("enabled").addOutput("conditional")
                        .addAttribute(region("then_branch", yes)).addAttribute(region("else_branch", no)))
                .addNode(draw("RandomUniform", "following", 19f, 4));
        var loaded = read(graph, 17, 8);
        var exported = directory.resolve("branch.onnx");
        Onnx.write(exported, loaded);
        var zero = HostValue.floats(Shape.of(4), 0, 0, 0, 0);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(loaded, Onnx.read(exported))) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        var inactive = session.run(List.of(flag(false), zero));
                        assertArrayEquals(zero.toByteArray(), inactive.getFirst().toByteArray(), provider);
                        assertEquals(4, counter(session.snapshot()));
                        var active = session.run(List.of(flag(true), zero));
                        assertFalse(Arrays.equals(zero.toByteArray(), active.getFirst().toByteArray()), provider);
                        assertEquals(12, counter(session.snapshot()));
                    }
                }
            }
        }
    }

    @Test void nativeSeededRandomGraphsRoundTripWithoutExposingKeyOrCounter() throws Exception {
        var x = Tensor.input(DataType.FLOAT32, Shape.of(64));
        var draw = RandomOps.draw(x.descriptor().shape(), DataType.FLOAT32, false, -2f, 1f,
                Optional.of(51.25f), x, GraphRngState.initial(99, 0));
        var normal = draw.nextState().normal(Shape.of(64), DataType.FLOAT64);
        var passthrough = x.dropout(0, normal.nextState()).output();
        var schema = new StateSchema(List.of());
        var captured = StateCapture.capture(CaptureRequest.forward(List.of(draw.output(), normal.output(), passthrough))
                .withInputs(List.of(x)), schema, Map.of(), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(captured, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var nativePath = directory.resolve("native.synmodel");
        Artifacts.save(nativePath, artifact);
        var saved = Artifacts.loadCurrent(nativePath);
        var exported = directory.resolve("native.onnx");
        Onnx.write(exported, saved);
        var reimported = Onnx.read(exported);
        assertEquals(saved.program().inputNames(), reimported.program().inputNames());
        assertEquals(saved.program().outputNames(), reimported.program().outputNames());
        var inputs = List.of(HostValue.floats(Shape.of(64), new float[64]));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var nativeSession = Execution.on(runtime).load(saved).compileInference();
                 var decoded = Execution.on(runtime).load(reimported).compileInference()) {
                var first = nativeSession.run(inputs);
                var other = decoded.run(inputs);
                var uniform = first.getFirst().toFloatArray();
                var roundTrippedUniform = other.getFirst().toFloatArray();
                assertEquals(first.getFirst().descriptor(), other.getFirst().descriptor(), provider);
                // Scaling to [-2, 1) may fuse 3*u - 2. Allow one binary32 ULP at the interval width.
                assertArrayEquals(uniform, roundTrippedUniform, Math.ulp(3f), provider);
                for (float[] values : List.of(uniform, roundTrippedUniform))
                    for (float value : values) assertTrue(value >= -2 && value < 1, provider);
                assertArrayEquals(inputs.getFirst().toByteArray(), first.getLast().toByteArray(), provider);
                same(List.of(first.getLast()), List.of(other.getLast()), provider);
                var gaussian = first.get(1).toDoubleArray();
                assertEquals(first.get(1).descriptor(), other.get(1).descriptor(), provider);
                assertArrayEquals(gaussian, other.get(1).toDoubleArray(), 2e-13, provider);
                assertTrue(Arrays.stream(gaussian).anyMatch(v -> v > .5)
                        && Arrays.stream(gaussian).anyMatch(v -> v < -.5), provider);
            }
        }
    }

    @Test void fixedZeroDropoutPreservesTheOffsetOfAFollowingUniformDraw() throws Exception {
        var shape = Shape.of(8);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var state = GraphRngState.initial(-19, Long.MAX_VALUE - 2);
        var fixed = input.dropout(0, state);
        var zero = Tensor.scalar(ScalarValue.float32(0));
        var active = Tensor.scalar(ScalarValue.bool(true));
        var dynamic = RandomOps.dropoutWithMode(input, zero, active, state, Optional.empty());
        var fixedDraw = fixed.nextState().uniform(shape, DataType.FLOAT32).output();
        var dynamicDraw = dynamic.nextState().uniform(shape, DataType.FLOAT32).output();
        var fixedModel = nativePair(input, fixed.output(), fixedDraw);
        var dynamicModel = nativePair(input, dynamic.output(), dynamicDraw);
        var target = directory.resolve("zero-dropout-followed-by-draw.onnx");
        Onnx.write(target, fixedModel);
        var reimported = Onnx.read(target);
        OnnxConformance.checkNativeExport(target, "native-seeded-dropout-uniform");
        var dynamicTarget = directory.resolve("dynamic-zero-dropout-followed-by-draw.onnx");
        Onnx.write(dynamicTarget, dynamicModel);
        var dynamicImport = Onnx.read(dynamicTarget);
        var x = HostValue.floats(shape, 1, 2, 3, 4, 5, 6, 7, 8);
        for (String provider : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var fixedSession = Execution.on(runtime).load(fixedModel).compileInference();
                 var dynamicSession = Execution.on(runtime).load(dynamicModel).compileInference();
                 var decoded = Execution.on(runtime).load(reimported).compileInference();
                 var dynamicDecoded = Execution.on(runtime).load(dynamicImport).compileInference()) {
                var a = fixedSession.run(List.of(x));
                var b = dynamicSession.run(List.of(x));
                assertArrayEquals(x.toByteArray(), a.getFirst().toByteArray(), provider);
                assertArrayEquals(x.toByteArray(), b.getFirst().toByteArray(), provider);
                assertFalse(Arrays.equals(a.getLast().toByteArray(), b.getLast().toByteArray()), provider);
                same(a, decoded.run(List.of(x)), provider);
                same(b, dynamicDecoded.run(List.of(x)), provider);
            }
    }

    @Test void explicitModeDropoutRetainsStoredThresholdSeedAndValidation() throws Exception {
        var shape = Shape.ofDimensions(new DynamicDimension("length"));
        var input = Tensor.input(DataType.FLOAT32, shape);
        var ratio = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var training = Tensor.input(DataType.BOOL, Shape.scalar());
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var draw = RandomOps.dropoutWithMode(input, ratio, training, GraphRngState.fromTensor(cursor), Optional.of(0L));
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(draw.output(), draw.mask(), draw.nextState().tensor()))
                .withInputs(List.of(input, ratio, training, cursor)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("x", "ratio", "training", "cursor"), List.of("y", "keep", "successor"));
        var saved = directory.resolve("mode-dropout.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("mode-dropout.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var nativeSession = Execution.on(runtime).load(nativeModel).polymorphic().compileInference();
                var decoded = Execution.on(runtime).load(imported).polymorphic().compileInference()) {
            for (var values : List.of(new float[]{-0.0f, 1, -2, 3}, new float[0])) {
                var x = HostValue.floats(Shape.of(values.length), values);
                var key = HostValue.longs(Shape.of(2), -17, -1);
                for (double p : new double[]{Double.MIN_VALUE, .5, -0.0, Double.NaN}) {
                    boolean enabled = !Double.isNaN(p);
                    var operands = List.of(x, HostValue.doubles(Shape.scalar(), p), mode(enabled), key);
                    var expected = nativeSession.run(operands);
                    same(expected, decoded.run(operands), backend);
                    long count = enabled && p > 0 ? values.length : 0;
                    assertArrayEquals(new long[]{-17, -1 + count}, expected.getLast().toLongArray());
                    if (p == Double.MIN_VALUE && values.length > 0) assertArrayEquals(
                            new byte[]{0, 1, 1, 1}, expected.get(1).toByteArray(), backend);
                }
                for (double p : new double[]{Double.NaN, -Double.MIN_VALUE, 1}) {
                    var invalid = List.of(x, HostValue.doubles(Shape.scalar(), p), mode(true), key);
                    assertThrows(IllegalArgumentException.class, () -> nativeSession.run(invalid));
                    assertThrows(IllegalArgumentException.class, () -> decoded.run(invalid));
                }
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-explicit-dropout-mode");
    }

    @Test void explicitModeDropoutUsesTheActualRankAndPreservesContinuation() throws Exception {
        var shape = Shape.ofDimensions(new DynamicDimension("length"));
        var input = Tensor.input(DataType.FLOAT32, shape);
        var layout = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("rank")));
        var ratio = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var training = Tensor.input(DataType.BOOL, Shape.scalar());
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var data = RuntimeShapeOps.reshape(input, layout, true);
        var draw = RandomOps.dropoutWithMode(data, ratio, training, GraphRngState.fromTensor(cursor), Optional.of(0L));
        var flat = RuntimeShapeOps.shape(input);
        var y = RuntimeShapeOps.reshape(draw.output(), flat, true, shape);
        var keep = RuntimeShapeOps.reshape(draw.mask(), flat, true, shape);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(y, keep, draw.nextState().tensor()))
                .withInputs(List.of(input, layout, ratio, training, cursor)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("x", "layout", "ratio", "training", "cursor"), List.of("y", "keep", "successor"));
        var saved = directory.resolve("rank-dropout.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("rank-dropout.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var nativeSession = Execution.on(runtime).load(nativeModel).polymorphic().compileInference();
                var decoded = Execution.on(runtime).load(imported).polymorphic().compileInference()) {
            for (var dims : List.of(new long[]{2, 2}, new long[]{1, 2, 2}, new long[0], new long[]{0, 3})) {
                int count = Math.toIntExact(Arrays.stream(dims).reduce(1, Math::multiplyExact));
                var x = HostValue.floats(Shape.of(count), Arrays.copyOf(new float[]{-0.0f, 1, -2, 3}, count));
                var geometry = HostValue.longs(Shape.of(dims.length), dims);
                var key = HostValue.longs(Shape.of(2), -17, -1);
                var active = List.of(x, geometry, HostValue.doubles(Shape.scalar(), .5), mode(true), key);
                var expected = nativeSession.run(active);
                assertArrayEquals(new long[]{-17, -1 + count}, expected.getLast().toLongArray(), backend);
                same(expected, decoded.run(active), backend);
                var inactive = List.of(x, geometry, HostValue.doubles(Shape.scalar(), Double.NaN), mode(false), key);
                var bypassed = decoded.run(inactive);
                same(nativeSession.run(inactive), bypassed, backend);
                assertArrayEquals(x.toByteArray(), bypassed.getFirst().toByteArray(), backend);
                assertArrayEquals(key.toByteArray(), bypassed.getLast().toByteArray(), backend);
                var invalid = List.of(x, geometry, HostValue.doubles(Shape.scalar(), 1), mode(true), key);
                assertThrows(IllegalArgumentException.class, () -> nativeSession.run(invalid), backend);
                assertThrows(IllegalArgumentException.class, () -> decoded.run(invalid), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-explicit-dropout-mode-rank");
    }

    private static HostValue mode(boolean enabled) {
        return HostValue.copyOf(new TensorDescriptor(DataType.BOOL, Shape.scalar()), new byte[]{(byte) (enabled ? 1 : 0)});
    }

    @Test void explicitNormalPairsAdvanceAcrossOddOutputsAndLeaveTheNextDrawExact() throws Exception {
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var state = GraphRngState.fromTensor(cursor);
        var empty = state.normal(Shape.of(0), DataType.FLOAT64);
        var one = empty.nextState().normal(Shape.scalar(), DataType.FLOAT64);
        var odd = one.nextState().normal(Shape.of(5), DataType.FLOAT64);
        var even = odd.nextState().normal(Shape.of(2, 2), DataType.FLOAT64);
        var next = even.nextState().uniform(Shape.scalar(), DataType.FLOAT64);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(empty.output(), one.output(), odd.output(),
                even.output(), next.output(), next.nextState().tensor())).withInputs(List.of(cursor)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of()).withPortNames(List.of("cursor"),
                List.of("empty", "one", "odd", "even", "next", "successor"));
        var saved = directory.resolve("paired-normal.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("paired-normal.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var nativeSession = Execution.on(runtime).load(nativeModel).compileInference();
                var decoded = Execution.on(runtime).load(imported).compileInference()) {
            for (var test : new long[][]{{Long.MIN_VALUE, Long.MAX_VALUE - 1}, {-17, -1}}) {
                var feed = List.of(HostValue.longs(Shape.of(2), test));
                var expected = nativeSession.run(feed);
                var actual = decoded.run(feed);
                for (int slot = 0; slot < expected.size(); slot++) {
                    assertEquals(expected.get(slot).descriptor(), actual.get(slot).descriptor(), backend);
                    if (slot < 4) assertArrayEquals(expected.get(slot).toDoubleArray(), actual.get(slot).toDoubleArray(), 2e-13, backend);
                    else assertArrayEquals(expected.get(slot).toByteArray(), actual.get(slot).toByteArray(), backend);
                }
                assertArrayEquals(new long[]{test[0], test[1] + 13}, actual.getLast().toLongArray(), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-explicit-normal");
    }

    @Test void explicitFloat8UniformAndNormalRoundOnceAndKeepTheNextDrawExact() throws Exception {
        checkFloat8Random(true);
        checkFloat8Random(false);
    }

    private void checkFloat8Random(boolean compactStorage) throws Exception {
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var state = GraphRngState.fromTensor(cursor);
        var empty = float8Draw(state, false, 0, false, compactStorage);
        var uniformA = float8Draw(empty.nextState(), false, 5, true, compactStorage);
        var uniformB = float8Draw(uniformA.nextState(), false, 4, false, compactStorage);
        var normalA = float8Draw(uniformB.nextState(), true, 3, true, compactStorage);
        var normalB = float8Draw(normalA.nextState(), true, 4, false, compactStorage);
        var next = normalB.nextState().uniform(Shape.scalar(), DataType.FLOAT32);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(empty.output(), uniformA.output(),
                uniformB.output(), normalA.output(), normalB.output(), next.output(), next.nextState().tensor()))
                .withInputs(List.of(cursor)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of()).withPortNames(List.of("cursor"),
                List.of("empty", "uniform_a", "uniform_b", "normal_a", "normal_b", "next", "successor"));
        var saved = directory.resolve(compactStorage ? "float8-raw.synmodel" : "float8-encoded.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(saved);
        var wire = directory.resolve(compactStorage ? "float8-raw.onnx" : "float8-encoded.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);
        // Compact native float8 is not a public IREE ABI type. Encoded storage runs on both CPUs.
        var backends = compactStorage ? List.of("xla") : List.of("xla", "iree");
        for (var backend : backends) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var nativeSession = Execution.on(runtime).load(nativeModel).compileInference();
                var decoded = Execution.on(runtime).load(imported).compileInference()) {
            for (var test : new long[][]{{Long.MIN_VALUE, Long.MAX_VALUE - 1}, {-17, -1}}) {
                var feed = List.of(HostValue.longs(Shape.of(2), test));
                var actual = decoded.run(feed);
                var expected = nativeSession.run(feed);
                if (compactStorage) compareFloat8Wire(expected, actual, backend);
                else same(expected, actual, backend);
                assertArrayEquals(new long[]{test[0], test[1] + 18}, actual.getLast().toLongArray(), backend);
            }
        }
        if (compactStorage) OnnxConformance.checkReferenceContract(wire, "native-explicit-float8-random");
        else OnnxConformance.checkNativeExport(wire, "native-explicit-float8-random");
    }

    private static RandomResult float8Draw(GraphRngState state, boolean normal, int count, boolean e4m3, boolean compact) {
        var shape = Shape.of(count);
        if (compact) {
            var type = e4m3 ? DataType.FLOAT8_E4M3 : DataType.FLOAT8_E5M2;
            return normal ? state.normal(shape, type) : state.uniform(shape, type);
        }
        var encoding = e4m3 ? EncodedDataType.FLOAT8E4M3FN : EncodedDataType.FLOAT8E5M2;
        return normal ? RandomOps.normalEncoded(shape, encoding, state) : RandomOps.uniformEncoded(shape, encoding, state);
    }

    private static void compareFloat8Wire(List<HostValue> expected, List<HostValue> actual, String backend) {
        for (int slot = 0; slot < 5; slot++) {
            var want = expected.get(slot);
            var got = actual.get(slot);
            var format = want.descriptor().dataType() == DataType.FLOAT8_E4M3
                    ? EncodedDataType.FLOAT8E4M3FN : EncodedDataType.FLOAT8E5M2;
            assertEquals(new TensorDescriptor(format, want.descriptor().shape()), got.descriptor(), backend);
            int[] lanes = got.data().toArray(ValueLayout.JAVA_INT_UNALIGNED);
            var bytes = want.toByteArray();
            assertEquals(bytes.length, lanes.length, backend);
            for (int lane = 0; lane < lanes.length; lane++)
                assertEquals(Byte.toUnsignedInt(bytes[lane]), lanes[lane], backend + " low-precision slot " + slot);
        }
        same(expected.subList(5, 7), actual.subList(5, 7), backend);
    }

    @Test void float8RuntimeDropoutPreservesInactiveBitsAndAdvancesOnlyWhenTraining() throws Exception {
        checkFloat8Dropout(true);
        checkFloat8Dropout(false);
    }

    private void checkFloat8Dropout(boolean compact) throws Exception {
        var shape = Shape.of(6);
        var inputType = compact ? new TensorDescriptor(DataType.FLOAT8_E5M2, shape)
                : new TensorDescriptor(EncodedDataType.FLOAT8E5M2, shape);
        var ratioType = compact ? new TensorDescriptor(DataType.FLOAT8_E4M3, Shape.scalar())
                : new TensorDescriptor(EncodedDataType.FLOAT8E4M3FN, Shape.scalar());
        var input = Tensor.input(inputType);
        var ratio = Tensor.input(ratioType);
        var training = Tensor.input(DataType.BOOL, Shape.scalar());
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var rng = GraphRngState.fromTensor(cursor);
        var sampleKey = Optional.of(9L);
        var dropout = compact ? RandomOps.dropoutWithMode(input, ratio, training, rng, sampleKey)
                : RandomOps.dropoutWithModeEncoded(input, ratio, training, rng, sampleKey, false);
        var next = dropout.nextState().uniform(Shape.scalar(), DataType.FLOAT32);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(dropout.output(), dropout.mask(), next.output(), next.nextState().tensor()))
                .withInputs(List.of(input, ratio, training, cursor)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of()).withPortNames(List.of("x", "ratio", "training", "cursor"),
                List.of("y", "mask", "next", "successor"));
        var nativeFile = directory.resolve(compact ? "dropout-raw.synmodel" : "dropout-encoded.synmodel");
        Artifacts.save(nativeFile, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(nativeFile);
        var wire = directory.resolve(compact ? "dropout-raw.onnx" : "dropout-encoded.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);
        var backends = compact ? List.of("xla") : List.of("xla", "iree");
        var initial = HostValue.longs(Shape.of(2), 17, -2);
        int[] inactive = {0x7d, 0x80, 0x7e, 0x3c, 0x00, 0xfb};
        int[] finite = {0x7b, 0x80, 0x40, 0x3c, 0x00, 0xfb};
        for (var backend : backends) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var nativeSession = Execution.on(runtime).load(nativeModel).compileInference();
                var decoded = Execution.on(runtime).load(imported).compileInference()) {
            for (int[] scenario : new int[][]{{0, 0x7f}, {1, 0x80}, {1, 0x30}}) {
                boolean active = scenario[1] == 0x30;
                var data = active ? finite : inactive;
                var flag = mode(scenario[0] != 0);
                var expected = nativeSession.run(List.of(fp8Value(inputType, data), fp8Value(ratioType, scenario[1]), flag, initial));
                var actual = decoded.run(List.of(fp8Value(new TensorDescriptor(EncodedDataType.FLOAT8E5M2, shape), data),
                        fp8Value(new TensorDescriptor(EncodedDataType.FLOAT8E4M3FN, Shape.scalar()), scenario[1]), flag, initial));
                assertArrayEquals(fp8Codes(expected.getFirst()), fp8Codes(actual.getFirst()), backend);
                same(expected.subList(1, 4), actual.subList(1, 4), backend);
                if (!active) {
                    assertArrayEquals(data, fp8Codes(actual.getFirst()), backend);
                    assertArrayEquals(new byte[]{1, 1, 1, 1, 1, 1}, actual.get(1).toByteArray(), backend);
                }
                assertArrayEquals(new long[]{17, active ? 5 : -1}, actual.getLast().toLongArray(), backend);
            }
            assertThrows(IllegalArgumentException.class, () -> decoded.run(List.of(
                    fp8Value(new TensorDescriptor(EncodedDataType.FLOAT8E5M2, shape), inactive),
                    fp8Value(new TensorDescriptor(EncodedDataType.FLOAT8E4M3FN, Shape.scalar()), 0x38), mode(true), initial)));
        }
        if (compact) OnnxConformance.checkReferenceContract(wire, "native-explicit-float8-dropout");
        else OnnxConformance.checkNativeExport(wire, "native-explicit-float8-dropout");
    }

    private static HostValue fp8Value(TensorDescriptor descriptor, int... codes) {
        if (!descriptor.hasLogicalFormat()) {
            byte[] bytes = new byte[codes.length];
            for (int i = 0; i < codes.length; i++) bytes[i] = (byte) codes[i];
            return HostValue.copyOf(descriptor, bytes);
        }
        var lanes = ByteBuffer.allocate(codes.length * Integer.BYTES).order(ByteOrder.nativeOrder());
        for (int code : codes) lanes.putInt(code);
        return HostValue.copyOf(descriptor, lanes.array());
    }

    private static int[] fp8Codes(HostValue value) {
        if (value.descriptor().hasLogicalFormat()) return value.data().toArray(ValueLayout.JAVA_INT_UNALIGNED);
        var bytes = value.toByteArray();
        int[] codes = new int[bytes.length];
        for (int i = 0; i < codes.length; i++) codes[i] = Byte.toUnsignedInt(bytes[i]);
        return codes;
    }

    @Test void explicitParameterizedDrawsPreserveWideAndNarrowIntervalsAndDegenerateAdvance() throws Exception {
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var state = GraphRngState.fromTensor(cursor);
        var wide = RandomOps.draw(Shape.of(4), DataType.FLOAT32, false, -Float.MAX_VALUE, Float.MAX_VALUE,
                Optional.of(-0.0f), null, state);
        var narrow = RandomOps.draw(Shape.of(4), DataType.FLOAT16, false, 1 - 0x1.0p-11f, 1,
                Optional.empty(), null, wide.nextState());
        var constant = RandomOps.draw(Shape.of(3), DataType.FLOAT64, true, -0.0f, 0,
                Optional.empty(), null, narrow.nextState());
        var next = constant.nextState().uniform(Shape.scalar(), DataType.FLOAT64);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(wide.output(), narrow.output(), constant.output(),
                next.output(), next.nextState().tensor())).withInputs(List.of(cursor)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of()).withPortNames(List.of("cursor"),
                List.of("wide", "narrow", "constant", "next", "successor"));
        var saved = directory.resolve("parameterized-draw.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("parameterized-draw.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);
        long start = Long.MAX_VALUE - 4;
        var feeds = List.of(HostValue.longs(Shape.of(2), -17, start));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var nativeSession = Execution.on(runtime).load(nativeModel).compileInference();
                var decoded = Execution.on(runtime).load(imported).compileInference()) {
            var expected = nativeSession.run(feeds);
            var actual = decoded.run(feeds);
            float[] before = expected.getFirst().toFloatArray(), after = actual.getFirst().toFloatArray();
            for (int lane = 0; lane < before.length; lane++)
                assertEquals(before[lane] / Float.MAX_VALUE, after[lane] / Float.MAX_VALUE, 1e-6, backend);
            same(expected.subList(1, expected.size()), actual.subList(1, actual.size()), backend);
            assertArrayEquals(new short[]{0x3bff, 0x3bff, 0x3bff, 0x3bff},
                    actual.get(1).data().toArray(ValueLayout.JAVA_SHORT_UNALIGNED), backend);
            for (double value : actual.get(2).toDoubleArray()) assertEquals(Long.MIN_VALUE, Double.doubleToRawLongBits(value));
            assertArrayEquals(new long[]{-17, start + 13}, actual.getLast().toLongArray(), backend);
        }
        OnnxConformance.checkNativeExport(wire, "native-explicit-parameterized-draw");
    }

    @Test void symbolicLikeAndPairedNormalUseActualExtentsAndAdvancePrecisely() throws Exception {
        var shape = Shape.ofDimensions(new DynamicDimension("length"));
        var template = Tensor.input(DataType.FLOAT32, shape);
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var uniform = RandomOps.draw(shape, DataType.FLOAT64, false, 0, 1, Optional.of(-0.0f), template,
                GraphRngState.fromTensor(cursor));
        var normal = uniform.nextState().normal(shape, DataType.FLOAT64);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(uniform.output(), normal.output(), normal.nextState().tensor()))
                .withInputs(List.of(template, cursor)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of()).withPortNames(List.of("template", "cursor"),
                List.of("uniform", "normal", "successor"));
        var saved = directory.resolve("symbolic-random.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("symbolic-random.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var nativeSession = Execution.on(runtime).load(nativeModel).polymorphic().compileInference();
                var decoded = Execution.on(runtime).load(imported).polymorphic().compileInference()) {
            for (int count : new int[]{0, 1, 2, 5}) {
                float[] unused = new float[count];
                Arrays.fill(unused, Float.NaN);
                var feeds = List.of(HostValue.floats(Shape.of(count), unused), HostValue.longs(Shape.of(2), -17, -2));
                var expected = nativeSession.run(feeds);
                var actual = decoded.run(feeds);
                same(List.of(expected.getFirst(), expected.getLast()), List.of(actual.getFirst(), actual.getLast()), backend);
                assertEquals(Shape.of(count), actual.get(1).descriptor().shape(), backend);
                assertArrayEquals(expected.get(1).toDoubleArray(), actual.get(1).toDoubleArray(), 2e-13, backend);
                assertArrayEquals(new long[]{-17, -2 + 2L * count + count % 2}, actual.getLast().toLongArray(), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-symbolic-explicit-random");
    }

    @Test void explicitlyPublishedDropoutStreamPreservesExactMasksAndCounter() throws Exception {
        var shape = Shape.ofDimensions(new DynamicDimension("rows"), new StaticDimension(2));
        var input = Tensor.input(DataType.FLOAT64, shape);
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var pass = RandomOps.dropoutProducer(input, 0, cursor);
        var first = RandomOps.dropoutProducer(input, .5, pass.output(2));
        var next = RandomOps.dropoutProducer(input, .75, first.output(2));
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(pass.output(0), pass.output(1),
                first.output(0), first.output(1), next.output(0), next.output(1), next.output(2)))
                .withInputs(List.of(input, cursor)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of()).withPortNames(List.of("input", "cursor"),
                List.of("same", "pass_mask", "first", "first_mask", "next", "next_mask", "successor"));
        var saved = directory.resolve("exact-dropout.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("exact-dropout.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var nativeSession = Execution.on(runtime).load(nativeModel).polymorphic().compileInference();
                var decoded = Execution.on(runtime).load(imported).polymorphic().compileInference()) {
            for (long[] test : new long[][]{{0, Long.MIN_VALUE, 0}, {3, -17, Long.MAX_VALUE - 1}, {5, 5, -2}}) {
                int count = (int) test[0] * 2;
                var actualShape = Shape.of(test[0], 2);
                double[] values = new double[count];
                for (int i = 0; i < count; i++) values[i] = i == 0 ? -0.0 : i;
                var inputValue = HostValue.doubles(actualShape, values);
                var feeds = List.of(inputValue, HostValue.longs(Shape.of(2), test[1], test[2]));
                var original = nativeSession.run(feeds);
                same(original, decoded.run(feeds), backend);
                assertArrayEquals(inputValue.toByteArray(), original.getFirst().toByteArray());
                var ones = new byte[count];
                Arrays.fill(ones, (byte) 1);
                assertArrayEquals(ones, original.get(1).toByteArray());
                assertArrayEquals(new long[]{test[1], test[2] + 3L * count}, original.getLast().toLongArray());
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-explicit-dropout");
    }

    @Test void maskedReverseScanThreadsAnExplicitCursorInRowAndTraversalOrder() throws Exception {
        var series = Shape.of(3, 3);
        var batch = Shape.of(3);
        var pair = Shape.of(2);
        var stream = Tensor.input(DataType.INT64, series);
        var lengths = Tensor.input(DataType.INT64, batch);
        var cursor = Tensor.input(DataType.INT64, pair);
        var stepCursor = Tensor.input(cursor.descriptor());
        var sample = Tensor.input(DataType.INT64, Shape.scalar());
        var draw = GraphRngState.fromTensor(stepCursor).uniform(Shape.scalar(), DataType.FLOAT64);
        var body = FunctionBody.recomputing(List.of(stepCursor, sample),
                List.of(draw.nextState().tensor(), sample, draw.output()));
        var scan = Scan.applyBatchedRuntime(List.of(), List.of(stream), List.of(), Optional.of(lengths),
                List.of(true), body, Optional.of(cursor));

        var nativeModel = coldScan("masked-scan-rng", List.of(stream, lengths, cursor), scan,
                List.of("successor", "samples", "draws"));
        var wire = directory.resolve("masked-scan-rng.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);

        var data = HostValue.longs(series, 11, 12, 13, 21, 22, 23, 31, 32, 33);
        var start = HostValue.longs(pair, -17, -1);
        var ragged = List.of(data, HostValue.longs(batch, 2, 0, 3), start);
        var empty = List.of(data, HostValue.longs(batch, 0, 0, 0), start);
        var invalid = List.of(data, HostValue.longs(batch, 2, 0, 4), start);
        // SplitMix64 upper 53 bits scaled by 2^-53, for key -17 and positions -1 through 3.
        var expected = List.of(HostValue.longs(pair, -17, 4),
                HostValue.longs(series, 12, 11, 0, 0, 0, 0, 33, 32, 31),
                HostValue.doubles(series, 0x1.5f61cf7ef1c11p-1, 0x1.b44fd63387454p-1, 0,
                        0, 0, 0, 0x1.d9f767f080e5dp-1, 0x1.fb81603be631ep-1, 0x1.49085938a4b72p-2));
        var padded = List.of(start, HostValue.longs(series, new long[9]), HostValue.doubles(series, new double[9]));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var nativeSession = Execution.on(runtime).load(nativeModel).compileInference();
                var decoded = Execution.on(runtime).load(imported).compileInference()) {
            same(expected, nativeSession.run(ragged), backend + " native");
            same(expected, decoded.run(ragged), backend + " ONNX");
            same(padded, nativeSession.run(empty), backend + " native all-empty");
            same(padded, decoded.run(empty), backend + " ONNX all-empty");
            assertThrows(IllegalArgumentException.class, () -> nativeSession.run(invalid), backend + " native");
            assertThrows(IllegalArgumentException.class, () -> decoded.run(invalid), backend + " ONNX");
        }
        OnnxConformance.checkNativeExport(wire, "native-masked-scan-rng");
    }

    @Test void drawsInsideNestedLoopOfActiveScanSteps() throws Exception {
        var series = Shape.of(2, 3);
        var batch = Shape.of(2);
        var pair = Shape.of(2);
        var stream = Tensor.input(DataType.INT64, series);
        var lengths = Tensor.input(DataType.INT64, batch);
        var cursor = Tensor.input(DataType.INT64, pair);
        var stepCursor = Tensor.input(cursor.descriptor());
        var trips = Tensor.input(DataType.INT64, Shape.scalar());
        var index = Tensor.input(trips.descriptor());
        var active = Tensor.input(DataType.BOOL, Shape.scalar());
        var loopCursor = Tensor.input(cursor.descriptor());
        var total = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var draw = GraphRngState.fromTensor(loopCursor).uniform(Shape.scalar(), DataType.FLOAT64);
        var loop = RuntimeControlOps.loop(trips, Tensor.scalar(ScalarValue.bool(true)),
                List.of(stepCursor, Tensor.scalar(ScalarValue.float64(0))), List.of(),
                FunctionBody.recomputing(List.of(index, active, loopCursor, total),
                        List.of(active, draw.nextState().tensor(), total.add(draw.output()))), true, false);
        var step = FunctionBody.recomputing(List.of(stepCursor, trips), loop);
        var result = Scan.applyBatchedRuntime(List.of(), List.of(stream), List.of(), Optional.of(lengths),
                List.of(true), step, Optional.of(cursor));
        var model = coldScan("masked-scan-loop-rng", List.of(stream, lengths, cursor), result, List.of("successor", "draws"));
        var wire = directory.resolve("masked-scan-loop-rng.onnx");
        Onnx.write(wire, model);
        var imported = Onnx.read(wire);

        var data = HostValue.longs(series, 0, 2, 7, 1, 7, 7);
        var start = HostValue.longs(pair, -17, -1);
        var ragged = List.of(data, HostValue.longs(batch, 2, 1), start);
        var empty = List.of(data, HostValue.longs(batch, 0, 0), start);
        var expected = List.of(HostValue.longs(pair, -17, 2),
                HostValue.doubles(series, 0x1.5f61cf7ef1c11p-1 + 0x1.b44fd63387454p-1,
                        0, 0, 0x1.d9f767f080e5dp-1, 0, 0));
        var padded = List.of(start, HostValue.doubles(series, new double[6]));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var nativeSession = Execution.on(runtime).load(model).compileInference();
                var decoded = Execution.on(runtime).load(imported).compileInference()) {
            same(expected, nativeSession.run(ragged), backend + " native");
            same(expected, decoded.run(ragged), backend + " ONNX");
            same(padded, nativeSession.run(empty), backend + " native all-empty");
            same(padded, decoded.run(empty), backend + " ONNX all-empty");
        }
        OnnxConformance.checkNativeExport(wire, "native-masked-scan-loop-rng");
    }

    private ModelArtifact coldScan(String stem, List<Tensor> inputs, List<Tensor> results, List<String> outputs) throws Exception {
        var schema = new StateSchema(List.of());
        var captured = StateCapture.capture(CaptureRequest.forward(results).withInputs(inputs), schema, Map.of(), Map.of());
        var program = new ModelProgram(captured, Optional.empty(), Map.of())
                .withPortNames(List.of("stream", "lengths", "cursor"), outputs);
        var saved = directory.resolve(stem + ".synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        return Artifacts.loadCurrent(saved);
    }

    private static ModelArtifact nativePair(Tensor input, Tensor result, Tensor samples) {
        var schema = new StateSchema(List.of());
        var request = CaptureRequest.forward(List.of(result, samples)).withInputs(List.of(input));
        var captured = StateCapture.capture(request, schema, Map.of(), Map.of());
        var program = new ModelProgram(captured, Optional.empty(), Map.of())
                .withPortNames(List.of("x"), List.of("data", "samples"));
        return new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
    }

    private static long counter(StateSnapshot snapshot) {
        var entry = snapshot.schema().entries().stream().filter(e -> e.role() == StateRole.RNG).findFirst().orElseThrow();
        return snapshot.data(entry.name()).getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, 1);
    }

    private static HostValue flag(boolean value) {
        return HostValue.copyOf(new TensorDescriptor(DataType.BOOL, Shape.scalar()), new byte[]{(byte) (value ? 1 : 0)});
    }

    private static void same(List<HostValue> expected, List<HostValue> actual, String context) {
        assertEquals(expected.size(), actual.size(), context);
        for (int i = 0; i < expected.size(); i++) {
            assertEquals(expected.get(i).descriptor(), actual.get(i).descriptor(), context);
            assertArrayEquals(expected.get(i).toByteArray(), actual.get(i).toByteArray(), context);
        }
    }

    private ModelArtifact read(GraphProto.Builder graph, int opset, int ir) throws Exception {
        var file = directory.resolve("source.onnx");
        Files.write(file, ModelProto.newBuilder().setIrVersion(ir).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        return Onnx.read(file);
    }

    private static NodeProto.Builder draw(String kind, String output, float seed, long count) {
        return NodeProto.newBuilder().setOpType(kind).addOutput(output).addAttribute(real("seed", seed))
                .addAttribute(AttributeProto.newBuilder().setName("shape").setType(AttributeProto.AttributeType.INTS).addInts(count));
    }

    private static AttributeProto.Builder real(String name, float value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.FLOAT).setF(value);
    }

    private static AttributeProto.Builder integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INT).setI(value);
    }

    private static AttributeProto.Builder region(String name, GraphProto.Builder graph) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.GRAPH).setG(graph);
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, long... extents) {
        var value = ValueInfoProto.newBuilder().setName(name);
        var shape = value.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (long length : extents) {
            var dim = shape.addDimBuilder();
            if (length >= 0) dim.setDimValue(length);
        }
        return value;
    }
}
