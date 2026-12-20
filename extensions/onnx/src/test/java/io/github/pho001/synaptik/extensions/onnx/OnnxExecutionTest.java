package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import static org.junit.jupiter.api.Assertions.*;

class OnnxExecutionTest {
    @TempDir Path directory;

    @Test void loopStacksOnlyTheExecutedStepsAndPreservesItsOuterCapture() throws Exception {
        var body = GraphProto.newBuilder().setName("advance")
                .addInput(port("i", OnnxTensor.INT64)).addInput(port("ok", OnnxTensor.BOOL))
                .addInput(port("previous", OnnxTensor.FLOAT32))
                .addOutput(port("continue", OnnxTensor.BOOL)).addOutput(port("next", OnnxTensor.FLOAT32))
                .addOutput(port("sample", OnnxTensor.FLOAT32))
                .addInitializer(integerScalar("last", 2))
                .addNode(node("Less", "i", "last").addOutput("continue"))
                .addNode(node("Add", "previous", "delta").addOutput("next"))
                .addNode(node("Identity", "next").addOutput("sample"));
        var graph = GraphProto.newBuilder().setName("loop")
                .addInput(port("start", OnnxTensor.FLOAT32)).addInput(port("delta", OnnxTensor.FLOAT32))
                .addOutput(port("final", OnnxTensor.FLOAT32)).addOutput(port("history", OnnxTensor.FLOAT32, 3))
                .addInitializer(integerScalar("max", 5))
                .addInitializer(TensorProto.newBuilder().setName("enabled").setDataType(OnnxTensor.BOOL.number).addInt32Data(1))
                .addNode(node("Loop", "max", "enabled", "start").addOutput("final").addOutput("history")
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeProto.AttributeType.GRAPH).setG(body)));
        check(graph, 17, List.of(HostValue.floats(Shape.scalar(), 2), HostValue.floats(Shape.scalar(), 3)),
                List.of(HostValue.floats(Shape.scalar(), 11), HostValue.floats(Shape.of(3), 5, 8, 11)));
    }

    @Test void loopWithoutTripCountStacksUntilItsConditionTurnsFalse() throws Exception {
        var body = GraphProto.newBuilder().setName("step")
                .addInput(port("i", OnnxTensor.INT64)).addInput(port("condition", OnnxTensor.BOOL))
                .addInput(port("previous", OnnxTensor.INT64))
                .addOutput(port("continue", OnnxTensor.BOOL)).addOutput(port("next", OnnxTensor.INT64))
                .addOutput(port("sample", OnnxTensor.INT64))
                .addInitializer(integerScalar("two", 2))
                .addNode(node("Add", "previous", "two").addOutput("next"))
                .addNode(node("Less", "next", "stop").addOutput("continue"))
                .addNode(node("Identity", "next").addOutput("sample"));
        var history = port("history", OnnxTensor.INT64, 1);
        history.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).clearDimValue();
        var graph = GraphProto.newBuilder().setName("condition_only_loop")
                .addInput(port("active", OnnxTensor.BOOL)).addInput(port("start", OnnxTensor.INT64))
                .addInput(port("stop", OnnxTensor.INT64)).addOutput(port("final", OnnxTensor.INT64)).addOutput(history)
                .addNode(node("Loop", "", "active", "start").addOutput("final").addOutput("history")
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeProto.AttributeType.GRAPH).setG(body)));
        record Case(boolean active, long start, long stop, long... samples) {}
        var cases = List.of(new Case(true, 1, 6, 3, 5, 7), new Case(true, 1, 12, 3, 5, 7, 9, 11, 13),
                new Case(false, 1, 6), new Case(true, 8, 6, 10), new Case(true, 1, 6, 3, 5, 7));
        var predicate = new TensorDescriptor(DataType.BOOL, Shape.scalar());
        for (var model : roundTrip(graph, 17)) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(model).compileInference()) {
                    for (var sample : cases) {
                        byte flag = (byte) (sample.active() ? 1 : 0);
                        var result = session.run(List.of(HostValue.copyOf(predicate, new byte[]{flag}),
                                HostValue.longs(Shape.scalar(), sample.start()), HostValue.longs(Shape.scalar(), sample.stop())));
                        var expected = sample.samples();
                        long finalValue = expected.length == 0 ? sample.start() : expected[expected.length - 1];
                        assertArrayEquals(new long[]{finalValue}, result.getFirst().toLongArray(), provider);
                        assertEquals(Shape.of(expected.length), result.getLast().descriptor().shape(), provider);
                        assertArrayEquals(expected, result.getLast().toLongArray(), provider);
                    }
                }
            }
        }
    }

    @Test void loopReducesGrowingSlicesAndReportsTheirLogicalShape() throws Exception {
        var body = GraphProto.newBuilder().setName("step")
                .addInput(port("i", OnnxTensor.INT64)).addInput(port("condition", OnnxTensor.BOOL))
                .addOutput(port("continue", OnnxTensor.BOOL)).addOutput(port("sums", OnnxTensor.FLOAT32, 2))
                .addOutput(port("means", OnnxTensor.FLOAT32, 2)).addOutput(port("extents", OnnxTensor.INT64, 1))
                .addOutput(port("size", OnnxTensor.INT64)).addOutput(port("reverse_sums", OnnxTensor.FLOAT32, 2))
                .addOutput(port("log_sums", OnnxTensor.FLOAT32, 2))
                .addInitializer(integerVector("zero", 0)).addInitializer(integerVector("last", -1))
                .addInitializer(integerVector("sentinel", Long.MIN_VALUE))
                .addNode(node("Identity", "condition").addOutput("continue"))
                .addNode(node("Unsqueeze", "i", "zero").addOutput("bound"))
                .addNode(node("Slice", "data", "zero", "bound", "last").addOutput("prefix"))
                .addNode(node("Identity", "prefix").addOutput("prefix_alias"))
                .addNode(node("ReduceSum", "prefix_alias", "last").addOutput("sums").addAttribute(integer("keepdims", 0)))
                .addNode(node("ReduceMean", "prefix").addOutput("means").addAttribute(integers("axes", -1))
                        .addAttribute(integer("keepdims", 0)))
                .addNode(node("Shape", "prefix").addOutput("extents").addAttribute(integer("start", -1)))
                .addNode(node("Size", "prefix").addOutput("size"))
                .addNode(node("ReduceLogSumExp", "prefix").addOutput("log_sums").addAttribute(integers("axes", -1))
                        .addAttribute(integer("keepdims", 0)))
                .addNode(node("Slice", "data", "bound", "sentinel", "last", "last").addOutput("reverse"))
                .addNode(node("ReduceSum", "reverse", "last").addOutput("reverse_sums").addAttribute(integer("keepdims", 0)));
        var data = port("data", OnnxTensor.FLOAT32, 2, 1);
        data.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(1).setDimParam("columns");
        var graph = GraphProto.newBuilder().setName("variable_slice")
                .addInput(data).addInitializer(integerScalar("trip_count", 3))
                .addOutput(port("sums", OnnxTensor.FLOAT32, 3, 2)).addOutput(port("means", OnnxTensor.FLOAT32, 3, 2))
                .addOutput(port("extents", OnnxTensor.INT64, 3, 1)).addOutput(port("size", OnnxTensor.INT64, 3))
                .addOutput(port("reverse_sums", OnnxTensor.FLOAT32, 3, 2))
                .addOutput(port("log_sums", OnnxTensor.FLOAT32, 3, 2))
                .addNode(node("Loop", "trip_count", "").addAllOutput(List.of("sums", "means", "extents", "size", "reverse_sums", "log_sums"))
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeProto.AttributeType.GRAPH).setG(body)));
        check(graph, 17, List.of(HostValue.floats(Shape.of(2, 4), 1, 2, 3, Float.NaN, 5, 6, 7, Float.NaN)),
                List.of(HostValue.floats(Shape.of(3, 2), 0, 0, 1, 5, 3, 11),
                        HostValue.floats(Shape.of(3, 2), Float.NaN, Float.NaN, 1, 5, 1.5f, 5.5f),
                        HostValue.longs(Shape.of(3, 1), 0, 1, 2), HostValue.longs(Shape.of(3), 0, 2, 4),
                        HostValue.floats(Shape.of(3, 2), 1, 5, 3, 11, 6, 18),
                        HostValue.floats(Shape.of(3, 2), Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, 1, 5,
                                (float) (2 + Math.log1p(Math.exp(-1))), (float) (6 + Math.log1p(Math.exp(-1))))));
    }

    @Test void loopMeanOfIntegerSlicesDoesNotOverflowOrRoundViaFloat() throws Exception {
        var body = GraphProto.newBuilder().setName("integer_prefix")
                .addInput(port("i", OnnxTensor.INT64)).addInput(port("condition", OnnxTensor.BOOL))
                .addOutput(port("condition", OnnxTensor.BOOL)).addOutput(port("mean", OnnxTensor.INT64))
                .addInitializer(integerVector("zero", 0))
                .addNode(node("Unsqueeze", "i", "zero").addOutput("end"))
                .addNode(node("Slice", "data", "zero", "end").addOutput("prefix"))
                .addNode(node("ReduceMean", "prefix").addOutput("mean").addAttribute(integer("keepdims", 0)));
        var graph = GraphProto.newBuilder().setName("integer_slice_mean")
                .addInput(port("data", OnnxTensor.INT64, 3))
                .addInitializer(integerScalar("trips", 4))
                .addNode(node("Loop", "trips", "").addOutput("means")
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeProto.AttributeType.GRAPH).setG(body)))
                .addOutput(port("means", OnnxTensor.INT64, 4));
        check(graph, 18, List.of(HostValue.longs(Shape.of(3), Long.MAX_VALUE, Long.MAX_VALUE - 2, -Long.MAX_VALUE)),
                List.of(HostValue.longs(Shape.of(4), 0, Long.MAX_VALUE, Long.MAX_VALUE - 1, (Long.MAX_VALUE - 2) / 3)));
    }

    @Test void runtimeLoopExportsCheckedSlicesAndExactlyTheExecutedHistory() throws Exception {
        var body = GraphProto.newBuilder().setName("body")
                .addInput(port("i", OnnxTensor.INT64)).addInput(port("active", OnnxTensor.BOOL))
                .addInput(port("previous", OnnxTensor.FLOAT32, 1))
                .addOutput(port("continue", OnnxTensor.BOOL)).addOutput(port("next", OnnxTensor.FLOAT32, 1))
                .addOutput(port("sample", OnnxTensor.FLOAT32, 1))
                .addInitializer(integerScalar("one", 1))
                .addNode(node("Add", "i", "one").addOutput("end"))
                .addNode(node("Unsqueeze", "i").addOutput("starts").addAttribute(integers("axes", 0)))
                .addNode(node("Unsqueeze", "end").addOutput("ends").addAttribute(integers("axes", 0)))
                .addNode(node("Slice", "x", "starts", "ends").addOutput("element"))
                .addNode(node("Add", "previous", "element").addOutput("next"))
                .addNode(node("Identity", "next").addOutput("sample"))
                .addNode(node("ReduceSum", "next").addOutput("total").addAttribute(integer("keepdims", 0)))
                .addNode(node("Less", "total", "threshold").addOutput("continue"));
        var history = port("history", OnnxTensor.FLOAT32, 1, 1);
        history.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).clearDimValue();
        var graph = GraphProto.newBuilder().setName("runtime_loop")
                .addInput(port("count", OnnxTensor.INT64)).addInput(port("ok", OnnxTensor.BOOL))
                .addInput(port("initial", OnnxTensor.FLOAT32, 1)).addInput(port("threshold", OnnxTensor.FLOAT32))
                .addOutput(port("final", OnnxTensor.FLOAT32, 1)).addOutput(history)
                .addInitializer(TensorProto.newBuilder().setName("x").setDataType(OnnxTensor.FLOAT32.number).addDims(5)
                        .addAllFloatData(List.of(1f, 2f, 3f, 4f, 5f)))
                .addNode(node("Loop", "count", "ok", "initial").addOutput("final").addOutput("history")
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeProto.AttributeType.GRAPH).setG(body)));
        record Case(long count, boolean active, float threshold, float... historyValues) {}
        var cases = List.of(new Case(5, true, 20, -1, 1, 4, 8, 13), new Case(5, true, 5, -1, 1, 4, 8),
                new Case(1, true, 20, -1), new Case(0, true, 20), new Case(5, false, 20), new Case(-1, true, 20),
                new Case(5, true, 20, -1, 1, 4, 8, 13));
        var active = HostValue.copyOf(new TensorDescriptor(DataType.BOOL, Shape.scalar()), new byte[]{1});
        var inactive = HostValue.copyOf(active.descriptor(), new byte[]{0});
        var initial = HostValue.floats(Shape.of(1), -2);
        for (var model : roundTrip(graph, 11)) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(model).compileInference()) {
                    for (var sample : cases) {
                        var result = session.run(List.of(HostValue.longs(Shape.scalar(), sample.count()),
                                sample.active() ? active : inactive, initial, HostValue.floats(Shape.scalar(), sample.threshold())));
                        var expected = sample.historyValues();
                        assertArrayEquals(new float[]{expected.length == 0 ? -2 : expected[expected.length - 1]},
                                result.getFirst().toFloatArray(), provider);
                        assertEquals(Shape.of(expected.length, 1), result.getLast().descriptor().shape(), provider);
                        assertArrayEquals(expected, result.getLast().toFloatArray(), provider);
                    }
                    var failure = assertThrows(IllegalArgumentException.class, () -> session.run(List.of(
                            HostValue.longs(Shape.scalar(), 6), active, initial, HostValue.floats(Shape.scalar(), 20))));
                    assertTrue(failure.getMessage().contains("Index is outside its data axis"), provider);
                }
            }
        }
    }

    @Test void scanMatchesSymbolicTimeAcrossAxesAndPreservesIndependentDirections() throws Exception {
        var body = GraphProto.newBuilder().setName("step")
                .addInput(port("state", OnnxTensor.FLOAT32, 2))
                .addInput(port("left", OnnxTensor.FLOAT32, 2)).addInput(port("right", OnnxTensor.FLOAT32, 2))
                .addNode(node("Sub", "left", "right").addOutput("difference"))
                .addNode(node("Add", "state", "difference").addOutput("next"))
                .addNode(node("Identity", "next").addOutput("sample"))
                .addOutput(port("next", OnnxTensor.FLOAT32, 2)).addOutput(port("sample", OnnxTensor.FLOAT32, 2));
        var x = port("x", OnnxTensor.FLOAT32, 2, 1);
        x.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(1).setDimParam("T");
        var history = port("history", OnnxTensor.FLOAT32, 2, 1);
        history.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(1).setDimParam("T");
        var graph = GraphProto.newBuilder().setName("axis_scan")
                .addInput(port("initial", OnnxTensor.FLOAT32, 2)).addInput(x)
                .addInput(symbolic("y", "Other", 2))
                .addOutput(port("final", OnnxTensor.FLOAT32, 2)).addOutput(history)
                .addNode(node("Scan", "initial", "x", "y").addAllOutput(List.of("final", "history"))
                        .addAttribute(integer("num_scan_inputs", 2)).addAttribute(integers("scan_input_axes", -1, 0))
                        .addAttribute(integers("scan_input_directions", 0, 1))
                        .addAttribute(integers("scan_output_axes", -1)).addAttribute(integers("scan_output_directions", 1))
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeProto.AttributeType.GRAPH).setG(body)));
        var state = HostValue.floats(Shape.of(2), 100, 200);
        var noX = HostValue.floats(Shape.of(2, 0));
        var noY = HostValue.floats(Shape.of(0, 2));
        checkVariants(graph, 9, List.of(
                new Variant(List.of(state, HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6),
                        HostValue.floats(Shape.of(3, 2), 10, 20, 30, 40, 50, 60)),
                        List.of(HostValue.floats(Shape.of(2), 16, 95),
                                HostValue.floats(Shape.of(2, 3), 16, 23, 51, 95, 109, 144))),
                new Variant(List.of(state, HostValue.floats(Shape.of(2, 1), 4, 6), HostValue.floats(Shape.of(1, 2), 2, 3)),
                        List.of(HostValue.floats(Shape.of(2), 102, 203), HostValue.floats(Shape.of(2, 1), 102, 203))),
                new Variant(List.of(state, noX, noY), List.of(state, noX))),
                state, HostValue.floats(Shape.of(2, 1), 4, 6), noY);
    }

    @Test void symbolicExpandSurvivesIntegerCastsAndEquatesConcatBatches() throws Exception {
        var graph = GraphProto.newBuilder().setName("expand")
                .addInput(symbolic("x", "A", 1)).addInput(symbolic("y", "B", 1)).addOutput(symbolic("result", "A", 3))
                .addInitializer(TensorProto.newBuilder().setName("zero").setDataType(OnnxTensor.FLOAT32.number).addFloatData(0))
                .addNode(node("Shape", "x").addOutput("size"))
                .addNode(node("Cast", "size").addOutput("narrow").addAttribute(integer("to", OnnxTensor.INT32.number)))
                .addNode(node("Cast", "narrow").addOutput("widen").addAttribute(integer("to", OnnxTensor.INT64.number)))
                .addNode(node("Expand", "zero", "widen").addOutput("zeros"))
                .addNode(node("Concat", "x", "y", "zeros").addOutput("result").addAttribute(integer("axis", 1)));
        checkVariants(graph, 17, List.of(
                new Variant(List.of(HostValue.floats(Shape.of(2, 1), 1, 2), HostValue.floats(Shape.of(2, 1), 3, 4)),
                        List.of(HostValue.floats(Shape.of(2, 3), 1, 3, 0, 2, 4, 0))),
                new Variant(List.of(HostValue.floats(Shape.of(1, 1), 1), HostValue.floats(Shape.of(1, 1), 2)),
                        List.of(HostValue.floats(Shape.of(1, 3), 1, 2, 0)))),
                HostValue.floats(Shape.of(1, 1), 1), HostValue.floats(Shape.of(2, 1), 1, 2));
    }

    @Test void anonymousConcatBatchEqualitySurvivesExport() throws Exception {
        var first = symbolic("first", "first_batch", 1);
        var second = symbolic("second", "second_batch", 1);
        first.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).clearValue();
        second.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).clearValue();
        var graph = GraphProto.newBuilder().setName("anonymous_concat").addInput(first).addInput(second)
                .addOutput(symbolic("joined", "rows", 2))
                .addNode(node("Concat", "first", "second").addOutput("joined").addAttribute(integer("axis", 1)));
        var one = HostValue.floats(Shape.of(1, 1), 5);
        var two = HostValue.floats(Shape.of(2, 1), 6, 7);
        checkVariants(graph, 17, List.of(
                new Variant(List.of(one, one), List.of(HostValue.floats(Shape.of(1, 2), 5, 5))),
                new Variant(List.of(two, two), List.of(HostValue.floats(Shape.of(2, 2), 6, 6, 7, 7)))), one, two);
    }

    @Test void computedReshapeInfersMinusOneAndRejectsAnAmbiguousZeroBatch() throws Exception {
        var output = port("result", OnnxTensor.FLOAT32, 1, 2, 2);
        output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).setDimParam("N");
        var graph = GraphProto.newBuilder().setName("reshape")
                .addInput(symbolic("x", "N", 4)).addOutput(output)
                .addInitializer(integerVector("tail", 2, -1))
                .addNode(node("Shape", "x").addOutput("batch").addAttribute(integer("end", 1)))
                .addNode(node("Concat", "batch", "tail").addOutput("target").addAttribute(integer("axis", 0)))
                .addNode(node("Reshape", "x", "target").addOutput("result"));
        check(graph, 17, List.of(HostValue.floats(Shape.of(2, 4), 1, 2, 3, 4, 5, 6, 7, 8)),
                List.of(HostValue.floats(Shape.of(2, 2, 2), 1, 2, 3, 4, 5, 6, 7, 8)),
                HostValue.floats(Shape.of(0, 4)));
    }

    @Test void inputShapeArithmeticDrivesFillBroadcastAndRange() throws Exception {
        var range = port("coordinates", OnnxTensor.INT64, 1);
        range.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).setDimParam("coordinates_length");
        var graph = GraphProto.newBuilder().setName("shape_arithmetic")
                .addInput(symbolic("x", "N", 2)).addOutput(symbolic("padding", "rows", 1))
                .addOutput(symbolic("broadcast", "rows", 1)).addOutput(range)
                .addInitializer(integerVector("one_vec", 1)).addInitializer(integerVector("two_vec", 2))
                .addInitializer(integerScalar("start", -1)).addInitializer(integerScalar("step", 1))
                .addInitializer(TensorProto.newBuilder().setName("five").setDataType(OnnxTensor.FLOAT32.number).addFloatData(5))
                .addNode(node("Shape", "x").addOutput("batch").addAttribute(integer("end", 1)))
                .addNode(node("Add", "batch", "two_vec").addOutput("more"))
                .addNode(node("Sub", "more", "one_vec").addOutput("rows"))
                .addNode(node("Concat", "rows", "one_vec").addOutput("target").addAttribute(integer("axis", 0)))
                .addNode(node("ConstantOfShape", "target").addOutput("padding"))
                .addNode(node("Expand", "five", "target").addOutput("broadcast"))
                .addNode(node("Size", "x").addOutput("limit"))
                .addNode(node("Range", "start", "limit", "step").addOutput("coordinates"));
        check(graph, 17, List.of(HostValue.floats(Shape.of(2, 2), 1, 2, 3, 4)),
                List.of(HostValue.floats(Shape.of(3, 1), 0, 0, 0), HostValue.floats(Shape.of(3, 1), 5, 5, 5),
                        HostValue.longs(Shape.of(5), -1, 0, 1, 2, 3)));
    }

    @Test void independentAnonymousAxesBroadcastWithoutRequiringEquality() throws Exception {
        var graph = GraphProto.newBuilder().setName("independent_axes")
                .addInput(anonymous("x", OnnxTensor.FLOAT32, 1)).addInput(anonymous("y", OnnxTensor.FLOAT32, 1))
                .addOutput(anonymous("sum", OnnxTensor.FLOAT32, 1)).addOutput(anonymous("expanded", OnnxTensor.FLOAT32, 1))
                .addNode(node("Add", "x", "y").addOutput("sum"))
                .addNode(node("Shape", "y").addOutput("y_shape"))
                .addNode(node("Expand", "x", "y_shape").addOutput("expanded"));
        checkVariants(graph, 17, List.of(
                new Variant(List.of(HostValue.floats(Shape.of(1), 5), HostValue.floats(Shape.of(3), 1, 2, 3)),
                        List.of(HostValue.floats(Shape.of(3), 6, 7, 8), HostValue.floats(Shape.of(3), 5, 5, 5))),
                new Variant(List.of(HostValue.floats(Shape.of(3), 1, 2, 3), HostValue.floats(Shape.of(1), 5)),
                        List.of(HostValue.floats(Shape.of(3), 6, 7, 8), HostValue.floats(Shape.of(3), 1, 2, 3))),
                new Variant(List.of(HostValue.floats(Shape.of(0)), HostValue.floats(Shape.of(1), 5)),
                        List.of(HostValue.floats(Shape.of(0)), HostValue.floats(Shape.of(0))))),
                HostValue.floats(Shape.of(2), 1, 2), HostValue.floats(Shape.of(3), 1, 2, 3));
        var exported = ModelProto.parseFrom(Files.readAllBytes(directory.resolve("export.onnx"))).getGraph();
        for (var input : exported.getInputList())
            assertFalse(input.getType().getTensorType().getShape().getDim(0).hasDimParam());
    }

    @Test void descriptorDivisionAndStridedRangesSurviveExport() throws Exception {
        var graph = GraphProto.newBuilder().setName("descriptor_division")
                .addInput(symbolic("x", "N", 2))
                .addOutput(anonymous("filled", OnnxTensor.FLOAT32, 1))
                .addOutput(anonymous("forward", OnnxTensor.INT64, 1))
                .addOutput(anonymous("reverse", OnnxTensor.INT64, 1))
                .addInitializer(integerScalar("two", 2))
                .addInitializer(integerScalar("zero", 0))
                .addInitializer(integerScalar("step", 3))
                .addInitializer(integerScalar("backward_step", -2))
                .addNode(node("Shape", "x").addOutput("rows").addAttribute(integer("end", 1)))
                .addNode(node("Div", "rows", "two").addOutput("half"))
                .addNode(node("ConstantOfShape", "half").addOutput("filled"))
                .addNode(node("Size", "x").addOutput("size"))
                .addNode(node("Range", "zero", "size", "step").addOutput("forward"))
                .addNode(node("Range", "size", "zero", "backward_step").addOutput("reverse"));
        checkVariants(graph, 17, List.of(
                new Variant(List.of(HostValue.floats(Shape.of(0, 2))),
                        List.of(HostValue.floats(Shape.of(0)), HostValue.longs(Shape.of(0)), HostValue.longs(Shape.of(0)))),
                new Variant(List.of(HostValue.floats(Shape.of(1, 2), 1, 2)),
                        List.of(HostValue.floats(Shape.of(0)), HostValue.longs(Shape.of(1), 0), HostValue.longs(Shape.of(1), 2))),
                new Variant(List.of(HostValue.floats(Shape.of(3, 2), 1, 2, 3, 4, 5, 6)),
                        List.of(HostValue.floats(Shape.of(1), 0), HostValue.longs(Shape.of(2), 0, 3),
                                HostValue.longs(Shape.of(3), 6, 4, 2)))));
    }

    @Test void inferredReshapeRequiresAnExactQuotientForEachBinding() throws Exception {
        var output = port("result", OnnxTensor.FLOAT32, 1, 2);
        output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).clearValue();
        var graph = GraphProto.newBuilder().setName("exact_reshape")
                .addInput(anonymous("x", OnnxTensor.FLOAT32, 1)).addOutput(output)
                .addInitializer(integerVector("shape", -1, 2))
                .addNode(node("Reshape", "x", "shape").addOutput("result"));
        checkVariants(graph, 17, List.of(
                new Variant(List.of(HostValue.floats(Shape.of(0))), List.of(HostValue.floats(Shape.of(0, 2)))),
                new Variant(List.of(HostValue.floats(Shape.of(2), 1, 2)), List.of(HostValue.floats(Shape.of(1, 2), 1, 2))),
                new Variant(List.of(HostValue.floats(Shape.of(4), 1, 2, 3, 4)), List.of(HostValue.floats(Shape.of(2, 2), 1, 2, 3, 4)))),
                HostValue.floats(Shape.of(3), 1, 2, 3));
    }

    @Test void descriptorRangeCrossesZeroAndSupportsTheMinimumSignedStep() throws Exception {
        var graph = GraphProto.newBuilder().setName("general_range")
                .addInput(anonymous("x", OnnxTensor.FLOAT32, 1)).addInput(anonymous("y", OnnxTensor.FLOAT32, 1))
                .addOutput(anonymous("forward", OnnxTensor.INT64, 1))
                .addOutput(anonymous("reverse", OnnxTensor.INT64, 1))
                .addInitializer(integerScalar("offset", -2))
                .addInitializer(integerScalar("up", 2)).addInitializer(integerScalar("down", Long.MIN_VALUE))
                .addNode(node("Size", "x").addOutput("x_size"))
                .addNode(node("Add", "x_size", "offset").addOutput("start"))
                .addNode(node("Size", "y").addOutput("limit"))
                .addNode(node("Range", "start", "limit", "up").addOutput("forward"))
                .addNode(node("Range", "start", "limit", "down").addOutput("reverse"));
        var empty = HostValue.longs(Shape.of(0));
        checkVariants(graph, 17, List.of(
                new Variant(List.of(HostValue.floats(Shape.of(0)), HostValue.floats(Shape.of(1), 0)),
                        List.of(HostValue.longs(Shape.of(2), -2, 0), empty)),
                new Variant(List.of(HostValue.floats(Shape.of(4), 0, 0, 0, 0), HostValue.floats(Shape.of(0))),
                        List.of(empty, HostValue.longs(Shape.of(1), 2))),
                new Variant(List.of(HostValue.floats(Shape.of(2), 0, 0), HostValue.floats(Shape.of(0))),
                        List.of(empty, empty))));
    }

    @Test void descriptorReshapeWithVariableDivisorChecksShapeOnlyConsumers() throws Exception {
        var graph = GraphProto.newBuilder().setName("variable_divisor")
                .addInput(anonymous("x", OnnxTensor.FLOAT32, 1)).addInput(anonymous("y", OnnxTensor.FLOAT32, 1))
                .addOutput(anonymous("out", OnnxTensor.FLOAT32, 1))
                .addInitializer(integerVector("infer", -1))
                .addNode(node("Shape", "y").addOutput("divisor"))
                .addNode(node("Concat", "divisor", "infer").addOutput("target").addAttribute(integer("axis", 0)))
                .addNode(node("Reshape", "x", "target").addOutput("reshaped").addAttribute(integer("allowzero", 1)))
                .addNode(node("Shape", "reshaped").addOutput("quotient").addAttribute(integer("start", 1)))
                .addNode(node("ConstantOfShape", "quotient").addOutput("out"));
        var six = HostValue.floats(Shape.of(6), 1, 2, 3, 4, 5, 6);
        var two = HostValue.floats(Shape.of(2), 0, 0);
        var three = HostValue.floats(Shape.of(3), 0, 0, 0);
        var empty = HostValue.floats(Shape.of(0));
        checkVariants(graph, 17, List.of(
                new Variant(List.of(six, two), List.of(three)),
                new Variant(List.of(six, three), List.of(two)),
                new Variant(List.of(empty, three), List.of(empty))),
                HostValue.floats(Shape.of(5), 1, 2, 3, 4, 5), two);
    }

    @Test void symbolicReshapeZeroCopiesTheCorrespondingSourceAxis() throws Exception {
        var graph = GraphProto.newBuilder().setName("zero_copy")
                .addInput(anonymous("x", OnnxTensor.FLOAT32, 1)).addInput(anonymous("y", OnnxTensor.FLOAT32, 1))
                .addOutput(anonymous("out", OnnxTensor.FLOAT32, 2))
                .addInitializer(integerVector("infer", -1))
                .addNode(node("Shape", "y").addOutput("divisor"))
                .addNode(node("Concat", "divisor", "infer").addOutput("target").addAttribute(integer("axis", 0)))
                .addNode(node("Reshape", "x", "target").addOutput("out"));
        var six = HostValue.floats(Shape.of(6), 1, 2, 3, 4, 5, 6);
        var empty = HostValue.floats(Shape.of(0));
        checkVariants(graph, 17, List.of(
                new Variant(List.of(six, HostValue.floats(Shape.of(2), 0, 0)),
                        List.of(HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6))),
                new Variant(List.of(six, empty), List.of(HostValue.floats(Shape.of(6, 1), 1, 2, 3, 4, 5, 6))),
                new Variant(List.of(empty, HostValue.floats(Shape.of(1), 0)), List.of(HostValue.floats(Shape.of(1, 0))))),
                empty, empty);
    }

    @Test void spatialExtentFlowsThroughTransposeAndShape() throws Exception {
        var input = port("x", OnnxTensor.FLOAT32, 1, 1, 1);
        input.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(2).setDimParam("W");
        var output = port("spatial", OnnxTensor.FLOAT32, 1, 1, 1);
        output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).clearValue();
        var graph = GraphProto.newBuilder().setName("spatial_extent").addInput(input)
                .addOutput(output).addOutput(port("shape", OnnxTensor.INT64, 3))
                .addInitializer(TensorProto.newBuilder().setName("kernel").setDataType(OnnxTensor.FLOAT32.number)
                        .addDims(1).addDims(1).addDims(2).addFloatData(1).addFloatData(1))
                .addNode(node("Conv", "x", "kernel").addOutput("convolved").addAttribute(integers("strides", 2)))
                .addNode(node("Transpose", "convolved").addOutput("spatial"))
                .addNode(node("Shape", "spatial").addOutput("shape"));
        checkVariants(graph, 17, List.of(
                new Variant(List.of(HostValue.floats(Shape.of(1, 1, 2), 1, 2)),
                        List.of(HostValue.floats(Shape.of(1, 1, 1), 3), HostValue.longs(Shape.of(3), 1, 1, 1))),
                new Variant(List.of(HostValue.floats(Shape.of(1, 1, 5), 1, 2, 3, 4, 5)),
                        List.of(HostValue.floats(Shape.of(2, 1, 1), 3, 7), HostValue.longs(Shape.of(3), 2, 1, 1))),
                new Variant(List.of(HostValue.floats(Shape.of(1, 1, 1), 1)),
                        List.of(HostValue.floats(Shape.of(0, 1, 1)), HostValue.longs(Shape.of(3), 0, 1, 1)))));
    }

    @Test void sameConvolutionRecomputesWhichEdgeGetsPadding() throws Exception {
        var input = port("x", OnnxTensor.FLOAT32, 1, 1, 1);
        input.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(2).setDimParam("W");
        var graph = GraphProto.newBuilder().setName("same_padding").addInput(input)
                .addInitializer(TensorProto.newBuilder().setName("kernel").setDataType(OnnxTensor.FLOAT32.number)
                        .addDims(1).addDims(1).addDims(3).addFloatData(1).addFloatData(10).addFloatData(100));
        for (var mode : List.of("SAME_UPPER", "SAME_LOWER")) {
            var output = port(mode, OnnxTensor.FLOAT32, 1, 1, 1);
            output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(2).clearValue();
            graph.addOutput(output).addNode(node("Conv", "x", "kernel").addOutput(mode)
                    .addAttribute(integers("strides", 2)).addAttribute(AttributeProto.newBuilder()
                            .setName("auto_pad").setType(AttributeProto.AttributeType.STRING)
                            .setS(com.google.protobuf.ByteString.copyFromUtf8(mode))));
        }
        var two = Shape.of(1, 1, 2);
        checkVariants(graph, 17, List.of(
                new Variant(List.of(HostValue.floats(Shape.of(1, 1, 3), 1, 2, 3)),
                        List.of(HostValue.floats(two, 210, 32), HostValue.floats(two, 210, 32))),
                new Variant(List.of(HostValue.floats(Shape.of(1, 1, 4), 1, 2, 3, 4)),
                        List.of(HostValue.floats(two, 321, 43), HostValue.floats(two, 210, 432))),
                new Variant(List.of(HostValue.floats(Shape.of(1, 1, 0))),
                        List.of(HostValue.floats(Shape.of(1, 1, 0)), HostValue.floats(Shape.of(1, 1, 0))))));
    }

    @Test void symbolicSameLowerMaxPoolRoundsUpAndPadsTheLeadingEdge() throws Exception {
        var input = port("x", OnnxTensor.FLOAT32, 1, 1, 1);
        input.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(2).setDimParam("W");
        var output = port("out", OnnxTensor.FLOAT32, 1, 1, 1);
        output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(2).clearValue();
        var graph = GraphProto.newBuilder().setName("same_lower_max_pool").addInput(input).addOutput(output)
                .addNode(node("MaxPool", "x").addOutput("out")
                        .addAttribute(integers("kernel_shape", 3)).addAttribute(integers("strides", 2))
                        .addAttribute(AttributeProto.newBuilder().setName("auto_pad")
                                .setType(AttributeProto.AttributeType.STRING)
                                .setS(com.google.protobuf.ByteString.copyFromUtf8("SAME_LOWER"))));
        // ReferenceEvaluator 1.23.2 floors the output extent here and assigns odd padding to the wrong edge.
        var two = Shape.of(1, 1, 2);
        var empty = Shape.of(1, 1, 0);
        checkVariants(graph, 17, List.of(
                new Variant(List.of(HostValue.floats(Shape.of(1, 1, 3), 1, 2, 3)), List.of(HostValue.floats(two, 2, 3))),
                new Variant(List.of(HostValue.floats(Shape.of(1, 1, 4), 1, 2, 3, 4)), List.of(HostValue.floats(two, 2, 4))),
                new Variant(List.of(HostValue.floats(empty)), List.of(HostValue.floats(empty)))));
    }

    @Test void symbolicDilatedCeilPoolsTrimRightWindowsAndCountOnlyDeclaredPadding() throws Exception {
        var input = port("x", OnnxTensor.FLOAT32, 1, 1, 1);
        input.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(2).setDimParam("W");
        var graph = GraphProto.newBuilder().setName("ceil_pool").addInput(input);
        for (var name : List.of("maximum", "include", "exclude")) {
            var output = port(name, OnnxTensor.FLOAT32, 1, 1, 1);
            output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(2).clearValue();
            boolean max = name.equals("maximum");
            var pool = node(max ? "MaxPool" : "AveragePool", "x").addOutput(name)
                    .addAttribute(integers("kernel_shape", 2)).addAttribute(integers("strides", 3))
                    .addAttribute(integers("dilations", 2)).addAttribute(integers("pads", 1, 1))
                    .addAttribute(integer("ceil_mode", 1));
            if (name.equals("include")) pool.addAttribute(integer("count_include_pad", 1));
            graph.addOutput(output).addNode(pool);
        }
        var two = Shape.of(1, 1, 2);
        var one = Shape.of(1, 1, 1);
        checkVariants(graph, 19, List.of(
                new Variant(List.of(HostValue.floats(Shape.of(1, 1, 3), 1, 2, 3)),
                        List.of(HostValue.floats(two, 2, 3), HostValue.floats(two, 1, 3), HostValue.floats(two, 2, 3))),
                new Variant(List.of(HostValue.floats(Shape.of(1, 1, 4), 1, 2, 3, 4)),
                        List.of(HostValue.floats(two, 2, 3), HostValue.floats(two, 1, 1.5f), HostValue.floats(two, 2, 3))),
                new Variant(List.of(HostValue.floats(Shape.of(1, 1, 5), 1, 2, 3, 4, 5)),
                        List.of(HostValue.floats(two, 2, 5), HostValue.floats(two, 1, 4), HostValue.floats(two, 2, 4))),
                new Variant(List.of(HostValue.floats(Shape.of(1, 1, 0))),
                        List.of(HostValue.floats(one, Float.NEGATIVE_INFINITY), HostValue.floats(one, 0),
                                HostValue.floats(one, Float.NaN)))),
                HostValue.floats(Shape.of(1, 2, 1), 1, 2));
    }

    @Test void clampedShapeArithmeticRoundTripsAcrossTheZeroPlateau() throws Exception {
        var input = port("x", OnnxTensor.FLOAT32, 1);
        input.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).setDimParam("N");
        var graph = GraphProto.newBuilder().setName("clamped_extent").addInput(input)
                .addOutput(anonymous("out", OnnxTensor.FLOAT32, 1))
                .addInitializer(TensorProto.newBuilder().setName("offset").setDataType(OnnxTensor.INT64.number)
                        .addDims(1).addInt64Data(-3))
                .addInitializer(TensorProto.newBuilder().setName("zero").setDataType(OnnxTensor.INT64.number)
                        .addDims(1).addInt64Data(0))
                .addNode(node("Shape", "x").addOutput("shape"))
                .addNode(node("Add", "shape", "offset").addOutput("shifted"))
                .addNode(node("Max", "shifted", "zero").addOutput("extent"))
                .addNode(node("ConstantOfShape", "extent").addOutput("out"));
        checkVariants(graph, 17, List.of(
                new Variant(List.of(HostValue.floats(Shape.of(2), 1, 2)), List.of(HostValue.floats(Shape.of(0)))),
                new Variant(List.of(HostValue.floats(Shape.of(5), 1, 2, 3, 4, 5)),
                        List.of(HostValue.floats(Shape.of(2), 0, 0)))));
    }

    @Test void roundTripsOpset3MaxPoolAfterConvolutionWithAsymmetricPadding() throws Exception {
        var shape = Shape.of(1, 1, 2, 3);
        var graph = GraphProto.newBuilder().setName("legacy_pool").addInput(port("image", OnnxTensor.FLOAT32, 1, 1, 2, 3))
                .addInput(port("weight", OnnxTensor.FLOAT32, 1, 1, 1, 1))
                .addOutput(port("pooled", OnnxTensor.FLOAT32, 1, 1, 2, 3))
                .addInitializer(TensorProto.newBuilder().setName("weight").setDataType(OnnxTensor.FLOAT32.number)
                        .addAllDims(List.of(1L, 1L, 1L, 1L)).addFloatData(1))
                .addNode(node("Conv", "image", "weight").addOutput("convolved"))
                .addNode(node("Identity", "convolved").addOutput("features"))
                .addNode(node("MaxPool", "features").addOutput("pooled")
                        .addAttribute(integers("kernel_shape", 2, 2)).addAttribute(integers("pads", 0, 1, 1, 0)));
        check(graph, 3, List.of(HostValue.floats(shape, -6, -5, -4, -3, -2, -1)),
                List.of(HostValue.floats(shape, -3, -2, -1, -3, -2, -1)));
    }

    @Test void loopFormalResolvesTheSameNamedDimensionAsAnOuterInput() throws Exception {
        var body = GraphProto.newBuilder().setName("body")
                .addInput(port("iteration", OnnxTensor.INT64)).addInput(port("active", OnnxTensor.BOOL))
                .addInput(symbolic("old", "N", 1))
                .addOutput(port("continue", OnnxTensor.BOOL)).addOutput(symbolic("next", "N", 1))
                .addNode(node("Identity", "active").addOutput("continue"))
                .addNode(node("Identity", "old").addOutput("next"));
        var graph = GraphProto.newBuilder().setName("shared_region_axis")
                .addInput(symbolic("anchor", "N", 1)).addInput(symbolic("state", "M", 1))
                .addOutput(symbolic("final", "N", 1)).addOutput(symbolic("echo", "N", 1))
                .addInitializer(integerScalar("iterations", 1))
                .addNode(node("Loop", "iterations", "", "state").addOutput("final")
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeProto.AttributeType.GRAPH).setG(body)))
                .addNode(node("Identity", "anchor").addOutput("echo"));
        var small = HostValue.floats(Shape.of(1, 1), 3);
        var large = HostValue.floats(Shape.of(2, 1), 1, 2);
        checkVariants(graph, 17, List.of(
                new Variant(List.of(small, small), List.of(small, small)),
                new Variant(List.of(large, large), List.of(large, large))), small, large);
    }

    @Test void rejectsOverflowInADescriptorExtentBeforeAllocatingIt() throws Exception {
        var graph = GraphProto.newBuilder().setName("overflow_extent")
                .addInput(anonymous("x", OnnxTensor.FLOAT32, 1)).addOutput(anonymous("filled", OnnxTensor.FLOAT32, 1))
                .addInitializer(integerVector("offset", Long.MAX_VALUE))
                .addNode(node("Shape", "x").addOutput("extent"))
                .addNode(node("Add", "extent", "offset").addOutput("overflow"))
                .addNode(node("ConstantOfShape", "overflow").addOutput("filled"));
        var models = roundTrip(graph, 17);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        var error = assertThrows(Execution.InputMismatch.class,
                                () -> session.run(List.of(HostValue.floats(Shape.of(1), 1))), provider);
                        assertEquals(Execution.Phase.INFERENCE, error.phase());
                        assertEquals(Execution.InputIssue.SPECIALIZATION, error.reason());
                        assertInstanceOf(ArithmeticException.class, error.getCause());
                    }
                }
            }
        }
    }

    @Test void runtimeReductionUsesAxisValuesAsPartOfItsSpecialization() throws Exception {
        var axes = port("axes", OnnxTensor.INT64, 1);
        axes.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).setDimParam("axis_count");
        var output = port("totals", OnnxTensor.FLOAT32, 1, 1);
        output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).clearDimValue();
        output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(1).clearDimValue();
        var graph = GraphProto.newBuilder().setName("runtime_axes")
                .addInput(port("values", OnnxTensor.FLOAT32, 2, 3)).addInput(axes).addOutput(output)
                .addNode(node("ReduceSum", "values", "axes").addOutput("totals"));
        var values = HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
        var columns = HostValue.longs(Shape.of(1), 0);
        var rows = HostValue.longs(Shape.of(1), -1);
        for (var model : roundTrip(graph, 17)) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(model).compileInference()) {
                    assertTrue(session.isPolymorphic());
                    assertEquals(Shape.of(1, 3), session.run(List.of(values, columns)).getFirst().descriptor().shape());
                    var rowSums = session.run(List.of(values, rows)).getFirst();
                    assertEquals(Shape.of(2, 1), rowSums.descriptor().shape());
                    assertArrayEquals(new float[]{6, 15}, rowSums.toFloatArray());
                    assertArrayEquals(new float[]{5, 7, 9}, session.run(List.of(values, columns)).getFirst().toFloatArray());
                    assertArrayEquals(new float[]{21},
                            session.run(List.of(values, HostValue.longs(Shape.of(0)))).getFirst().toFloatArray());
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(values, HostValue.longs(Shape.of(2), 0, -2))));
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(values, HostValue.longs(Shape.of(1), 2))));
                    try (var x = runtime.upload(values.descriptor(), values.data());
                         var a = runtime.upload(rows.descriptor(), rows.data());
                         var result = session.infer(List.of(x, a))) {
                        assertArrayEquals(rowSums.toByteArray(), result.outputs().getFirst().toHost());
                    }
                }
            }
        }
    }

    @Test void runtimeReductionKeepsTheDeclaredOutputShapeThroughExport() throws Exception {
        var graph = GraphProto.newBuilder().setName("fixed_output")
                .addInput(port("values", OnnxTensor.FLOAT32, 2, 3)).addInput(port("axes", OnnxTensor.INT64, 1))
                .addOutput(port("totals", OnnxTensor.FLOAT32, 2))
                .addInitializer(integerVector("one", 1))
                .addNode(node("Add", "axes", "one").addOutput("computed_axes"))
                .addNode(node("ReduceSum", "values", "computed_axes").addOutput("totals").addAttribute(integer("keepdims", 0)));
        for (var model : roundTrip(graph, 17)) {
            var values = HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                assertArrayEquals(new float[]{6, 15}, session.run(List.of(values, HostValue.longs(Shape.of(1), 0)))
                        .getFirst().toFloatArray());
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(values, HostValue.longs(Shape.of(1), -1))));
            }
        }
    }

    @Test void computedShapeSelectsTheReshapeExpandAndFillVariantOnBothBackends() throws Exception {
        var graph = GraphProto.newBuilder().setName("computed_shape")
                .addInput(port("data", OnnxTensor.FLOAT32, 6)).addInput(port("sizes", OnnxTensor.INT64, 2))
                .addInitializer(integerVector("offset", 1, 1))
                .addInitializer(TensorProto.newBuilder().setName("five").setDataType(OnnxTensor.FLOAT32.number).addFloatData(5))
                .addNode(node("Add", "sizes", "offset").addOutput("target"))
                .addNode(node("Reshape", "data", "target").addOutput("view"))
                .addNode(node("Expand", "five", "target").addOutput("expanded"))
                .addNode(node("ConstantOfShape", "target").addOutput("zeros"));
        for (String name : List.of("view", "expanded", "zeros")) {
            var output = port(name, OnnxTensor.FLOAT32, 1, 1);
            var shape = output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder();
            shape.getDimBuilder(0).clearDimValue();
            shape.getDimBuilder(1).clearDimValue();
            graph.addOutput(output);
        }
        float[] values = {1, 2, 3, 4, 5, 6};
        var data = HostValue.floats(Shape.of(6), values);
        for (var model : roundTrip(graph, 17)) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(model).compileInference()) {
                    for (int rows : new int[]{2, 3, 2}) {
                        int columns = 6 / rows;
                        var result = session.run(List.of(data, HostValue.longs(Shape.of(2), rows - 1, columns - 1)));
                        for (var output : result) assertEquals(Shape.of(rows, columns), output.descriptor().shape(), provider);
                        assertArrayEquals(values, result.get(0).toFloatArray());
                        assertArrayEquals(new float[]{5, 5, 5, 5, 5, 5}, result.get(1).toFloatArray());
                        assertArrayEquals(new float[6], result.get(2).toFloatArray());
                    }
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(data, HostValue.longs(Shape.of(2), 2, 2))));
                    assertEquals(Shape.of(2, 3), session.run(List.of(data, HostValue.longs(Shape.of(2), 1, 2)))
                            .getFirst().descriptor().shape());
                }
            }
        }
    }

    @Test void runtimeSliceReusesInferenceWithDifferentBoundsAndSurvivesExport() throws Exception {
        var output = port("result", OnnxTensor.FLOAT32, 1);
        output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).clearDimValue();
        var graph = GraphProto.newBuilder().setName("runtime_slice")
                .addInput(port("data", OnnxTensor.FLOAT32, 5))
                .addInput(port("starts", OnnxTensor.INT32, 1)).addInput(port("steps", OnnxTensor.INT32, 1))
                .addOutput(output)
                .addInitializer(TensorProto.newBuilder().setName("one").setDataType(OnnxTensor.INT32.number).addDims(1).addInt32Data(1))
                .addInitializer(TensorProto.newBuilder().setName("ends").setDataType(OnnxTensor.INT32.number).addDims(1).addInt32Data(-4))
                .addNode(node("Add", "starts", "one").addOutput("computed_starts"))
                .addNode(node("Slice", "data", "computed_starts", "ends", "", "steps").addOutput("result"));
        var data = HostValue.floats(Shape.of(5), 10, 20, 30, 40, 50);
        record Case(int start, int step, float... expected) {}
        var cases = List.of(new Case(-1, 1, 10), new Case(3, -2, 50, 30), new Case(3, 1),
                new Case(3, Integer.MIN_VALUE, 50), new Case(-1, 1, 10));
        for (var model : roundTrip(graph, 17)) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(model).compileInference()) {
                    for (var sample : cases) {
                        var result = session.run(List.of(data, HostValue.ints(Shape.of(1), sample.start()),
                                HostValue.ints(Shape.of(1), sample.step()))).getFirst();
                        assertEquals(Shape.of(sample.expected().length), result.descriptor().shape(), provider);
                        assertArrayEquals(sample.expected(), result.toFloatArray(), provider);
                    }
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(data, HostValue.ints(Shape.of(1), 0), HostValue.ints(Shape.of(1), 0))));
                }
            }
        }
    }

    @Test void negativeGatherAndTopKRetainValuesAndIndices() throws Exception {
        var graph = GraphProto.newBuilder().setName("indexed")
                .addInput(port("x", OnnxTensor.FLOAT32, 4)).addInput(port("at", OnnxTensor.INT64, 3))
                .addOutput(port("values", OnnxTensor.FLOAT32, 2)).addOutput(port("indices", OnnxTensor.INT64, 2))
                .addInitializer(TensorProto.newBuilder().setName("k").setDataType(OnnxTensor.INT64.number).addDims(1).addInt64Data(2))
                .addNode(node("Gather", "x", "at").addOutput("picked"))
                .addNode(node("TopK", "picked", "k").addOutput("values").addOutput("indices"));
        check(graph, 17, List.of(HostValue.floats(Shape.of(4), 2, 9, 1, 7), HostValue.longs(Shape.of(3), -1, 0, -3)),
                List.of(HostValue.floats(Shape.of(2), 9, 7), HostValue.longs(Shape.of(2), 2, 0)));
    }

    @Test void runtimeTopKChangesBothOutputExtentsAndKeepsTieOrder() throws Exception {
        var graph = GraphProto.newBuilder().setName("runtime_topk")
                .addInput(port("x", OnnxTensor.FLOAT32, 5)).addInput(port("k", OnnxTensor.INT64, 1))
                .addOutput(anonymous("values", OnnxTensor.FLOAT32, 1)).addOutput(anonymous("indices", OnnxTensor.INT64, 1))
                .addNode(node("TopK", "x", "k").addOutput("values").addOutput("indices").addAttribute(integer("largest", 0)));
        var data = HostValue.floats(Shape.of(5), 4, -2, 1, -2, -1);
        checkVariants(graph, 17, List.of(
                new Variant(List.of(data, HostValue.longs(Shape.of(1), 1)),
                        List.of(HostValue.floats(Shape.of(1), -2), HostValue.longs(Shape.of(1), 1))),
                new Variant(List.of(data, HostValue.longs(Shape.of(1), 3)),
                        List.of(HostValue.floats(Shape.of(3), -2, -2, -1), HostValue.longs(Shape.of(3), 1, 3, 4)))),
                data, HostValue.longs(Shape.of(1), 0));
    }

    @Test void runtimeSplitChecksLengthsAndKeepsEmptyPositions() throws Exception {
        var graph = GraphProto.newBuilder().setName("runtime_split")
                .addInput(port("x", OnnxTensor.FLOAT32, 5)).addInput(port("lengths", OnnxTensor.INT64, 3))
                .addOutput(anonymous("a", OnnxTensor.FLOAT32, 1)).addOutput(anonymous("b", OnnxTensor.FLOAT32, 1))
                .addOutput(anonymous("c", OnnxTensor.FLOAT32, 1))
                .addNode(node("Split", "x", "lengths").addOutput("a").addOutput("b").addOutput("c"));
        var data = HostValue.floats(Shape.of(5), 10, 20, 30, 40, 50);
        var empty = HostValue.floats(Shape.of(0));
        checkVariants(graph, 13, List.of(
                new Variant(List.of(data, HostValue.longs(Shape.of(3), 2, 0, 3)),
                        List.of(HostValue.floats(Shape.of(2), 10, 20), empty, HostValue.floats(Shape.of(3), 30, 40, 50))),
                new Variant(List.of(data, HostValue.longs(Shape.of(3), 0, 4, 1)),
                        List.of(empty, HostValue.floats(Shape.of(4), 10, 20, 30, 40), HostValue.floats(Shape.of(1), 50)))),
                data, HostValue.longs(Shape.of(3), 1, -1, 5));
    }

    @Test void implicitSplitRecomputesUnevenChunksFromSymbolicWidth() throws Exception {
        var graph = GraphProto.newBuilder().setName("symbolic_split")
                .addInput(anonymous("x", OnnxTensor.FLOAT32, 1))
                .addOutput(anonymous("a", OnnxTensor.FLOAT32, 1)).addOutput(anonymous("b", OnnxTensor.FLOAT32, 1))
                .addOutput(anonymous("c", OnnxTensor.FLOAT32, 1))
                .addNode(node("Split", "x").addOutput("a").addOutput("b").addOutput("c").addAttribute(integer("num_outputs", 3)));
        var first = HostValue.floats(Shape.of(1), 10);
        var second = HostValue.floats(Shape.of(1), 20);
        checkVariants(graph, 18, List.of(
                new Variant(List.of(HostValue.floats(Shape.of(5), 10, 20, 30, 40, 50)),
                        List.of(HostValue.floats(Shape.of(2), 10, 20), HostValue.floats(Shape.of(2), 30, 40),
                                HostValue.floats(Shape.of(1), 50))),
                new Variant(List.of(HostValue.floats(Shape.of(2), 10, 20)),
                        List.of(first, second, HostValue.floats(Shape.of(0))))));
    }

    @Test void legacyDropoutAndSoftmaxUseInferenceAndFlattenedSuffix() throws Exception {
        var graph = GraphProto.newBuilder().setName("legacy")
                .addInput(port("x", OnnxTensor.FLOAT32, 1, 2, 2)).addOutput(port("result", OnnxTensor.FLOAT32, 1, 2, 2))
                .addNode(node("Dropout", "x").addOutput("kept").addOutput("unused_mask").addAttribute(integer("is_test", 1)))
                .addNode(node("Softmax", "kept").addOutput("result"));
        double sum = 1 + Math.exp(1) + Math.exp(2) + Math.exp(3);
        check(graph, 3, List.of(HostValue.floats(Shape.of(1, 2, 2), 0, 1, 2, 3)),
                List.of(HostValue.floats(Shape.of(1, 2, 2), (float) (1 / sum), (float) (Math.exp(1) / sum),
                        (float) (Math.exp(2) / sum), (float) (Math.exp(3) / sum))));
    }

    @ParameterizedTest
    @ValueSource(ints = {11, 17})
    void softmaxUsesTheVersionedAxisRuleAtRuntimeRank(int opset) throws Exception {
        var size = Shape.of(4);
        boolean legacy = opset < 13;
        var graph = GraphProto.newBuilder().setName("runtime_softmax")
                .addInput(port("data", OnnxTensor.FLOAT32, 4)).addInput(anonymous("dims", OnnxTensor.INT64, 1))
                .addInitializer(integerVector("flat", 4))
                .addNode(node("Reshape", "data", "dims").addOutput("shaped"))
                .addNode(node("Softmax", "shaped").addOutput("p"))
                .addNode(node("LogSoftmax", "shaped").addOutput("logp").addAttribute(integer("axis", legacy ? 1 : -1)))
                .addNode(node("Reshape", "p", "flat").addOutput("probabilities"))
                .addNode(node("Reshape", "logp", "flat").addOutput("log_probabilities"))
                .addOutput(port("probabilities", OnnxTensor.FLOAT32, 4))
                .addOutput(port("log_probabilities", OnnxTensor.FLOAT32, 4));
        float log3 = (float) Math.log(3);
        var data = HostValue.floats(size, 0, log3, 0, log3);
        float a = (float) Math.log(.125), b = (float) Math.log(.375);
        float c = (float) Math.log(.25), d = (float) Math.log(.75);
        var combined = new Variant(List.of(data, legacy ? HostValue.longs(Shape.of(3), 1, 2, 2) : HostValue.longs(Shape.of(1), 4)),
                List.of(HostValue.floats(size, .125f, .375f, .125f, .375f), HostValue.floats(size, a, b, a, b)));
        var separate = new Variant(List.of(data, HostValue.longs(Shape.of(2), 2, 2)),
                List.of(HostValue.floats(size, .25f, .75f, .25f, .75f), HostValue.floats(size, c, d, c, d)));
        if (legacy) checkVariants(graph, opset, List.of(combined, separate), data, HostValue.longs(Shape.of(1), 4));
        else checkVariants(graph, opset, List.of(combined, separate));
    }

    @Test void flattenAcceptsTheActualRankAsTheTerminalSplit() throws Exception {
        var graph = GraphProto.newBuilder().setName("runtime_flatten")
                .addInput(anonymous("data", OnnxTensor.FLOAT32, 1)).addInput(anonymous("dims", OnnxTensor.INT64, 1))
                .addNode(node("Reshape", "data", "dims").addOutput("actual"))
                .addNode(node("Flatten", "actual").addAttribute(integer("axis", 1)).addOutput("matrix"))
                .addOutput(anonymous("matrix", OnnxTensor.FLOAT32, 2));
        var data = HostValue.floats(Shape.of(4), 1, 2, 3, 4);
        checkVariants(graph, 17, List.of(
                        new Variant(List.of(data, HostValue.longs(Shape.of(1), 4)),
                                List.of(HostValue.floats(Shape.of(4, 1), 1, 2, 3, 4))),
                        new Variant(List.of(data, HostValue.longs(Shape.of(2), 2, 2)),
                                List.of(HostValue.floats(Shape.of(2, 2), 1, 2, 3, 4)))),
                HostValue.floats(Shape.of(1), 1), HostValue.longs(Shape.of(0)));
    }

    @Test void negativeLogLikelihoodUsesTheActualNonClassExtents() throws Exception {
        var graph = GraphProto.newBuilder().setName("runtime_nll")
                .addInput(port("data", OnnxTensor.FLOAT32, 8)).addInput(anonymous("sizes", OnnxTensor.INT64, 1))
                .addInput(port("labels", OnnxTensor.INT64, 2)).addInput(anonymous("label_sizes", OnnxTensor.INT64, 1))
                .addInput(port("weights", OnnxTensor.FLOAT32, 4)).addInitializer(integerVector("flat", 2))
                .addNode(node("Reshape", "data", "sizes").addOutput("scores"))
                .addNode(node("Reshape", "labels", "label_sizes").addOutput("indices"))
                .addNode(node("NegativeLogLikelihoodLoss", "scores", "indices", "weights").addOutput("loss")
                        .addAttribute(AttributeProto.newBuilder().setName("reduction").setType(AttributeProto.AttributeType.STRING)
                                .setS(com.google.protobuf.ByteString.copyFromUtf8("none"))))
                .addNode(node("Reshape", "loss", "flat").addOutput("result"))
                .addOutput(port("result", OnnxTensor.FLOAT32, 2));
        var x = HostValue.floats(Shape.of(8), 0, -1, -2, -3, -4, -5, -6, -7);
        var y = HostValue.longs(Shape.of(2), 1, 3);
        var weights = HostValue.floats(Shape.of(4), 2, 3, 5, 7);
        var rankThree = HostValue.longs(Shape.of(3), 1, 4, 2);
        checkVariants(graph, 17, List.of(
                        new Variant(List.of(x, HostValue.longs(Shape.of(2), 2, 4), y, HostValue.longs(Shape.of(1), 2), weights),
                                List.of(HostValue.floats(Shape.of(2), 3, 49))),
                        new Variant(List.of(x, rankThree, y, HostValue.longs(Shape.of(2), 1, 2), weights),
                                List.of(HostValue.floats(Shape.of(2), 6, 49)))),
                x, rankThree, y, HostValue.longs(Shape.of(2), 2, 1), weights);
    }

    @Test void topKUsesTheActualRankAndKeepsTheWireSignedZeroTiePolicy() throws Exception {
        var graph = GraphProto.newBuilder().setName("runtime_topk")
                .addInput(port("data", OnnxTensor.FLOAT32, 8)).addInput(anonymous("sizes", OnnxTensor.INT64, 1))
                .addInput(port("k", OnnxTensor.INT64, 1))
                .addInitializer(integerVector("fixed_k", 2)).addInitializer(integerVector("flat", 4))
                .addNode(node("Reshape", "data", "sizes").addOutput("actual"));
        for (var count : List.of("k", "fixed_k")) {
            graph.addNode(node("TopK", "actual", count).addAttribute(integer("axis", 1))
                            .addOutput(count + "/values").addOutput(count + "/indices"))
                    .addNode(node("Reshape", count + "/values", "flat").addOutput(count + "/flat_values"))
                    .addNode(node("Reciprocal", count + "/flat_values").addOutput(count + "/reciprocal"))
                    .addNode(node("Reshape", count + "/indices", "flat").addOutput(count + "/flat_indices"))
                    .addOutput(port(count + "/reciprocal", OnnxTensor.FLOAT32, 4))
                    .addOutput(port(count + "/flat_indices", OnnxTensor.INT64, 4));
        }
        var x = HostValue.floats(Shape.of(8), 0, -0.0f, 1, -1, 0, 0, 4, 2);
        var k = HostValue.longs(Shape.of(1), 2);
        var first = List.of(HostValue.floats(Shape.of(4), 1, Float.POSITIVE_INFINITY, .25f, .5f),
                HostValue.longs(Shape.of(4), 2, 0, 2, 3));
        var second = List.of(HostValue.floats(Shape.of(4), .25f, .5f, 1, Float.NEGATIVE_INFINITY),
                HostValue.longs(Shape.of(4), 3, 3, 1, 0));
        checkVariants(graph, 26, List.of(
                        new Variant(List.of(x, HostValue.longs(Shape.of(2), 2, 4), k),
                                List.of(first.getFirst(), first.getLast(), first.getFirst(), first.getLast())),
                        new Variant(List.of(x, HostValue.longs(Shape.of(3), 1, 4, 2), k),
                                List.of(second.getFirst(), second.getLast(), second.getFirst(), second.getLast()))),
                x, HostValue.longs(Shape.of(1), 8), k);
    }

    @Test void whereRetainsIntegerBranchesAndExactDtype() throws Exception {
        var graph = GraphProto.newBuilder().setName("integer_selection")
                .addInput(port("x", OnnxTensor.INT32, 2)).addInput(port("y", OnnxTensor.INT32, 2))
                .addOutput(port("result", OnnxTensor.INT32, 2))
                .addNode(node("Less", "x", "y").addOutput("condition"))
                .addNode(node("Where", "condition", "x", "y").addOutput("result"));
        check(graph, 17, List.of(HostValue.ints(Shape.of(2), 10, 7), HostValue.ints(Shape.of(2), 4, 11)),
                List.of(HostValue.ints(Shape.of(2), 4, 7)));
    }

    @Test void averagePoolExcludesAsymmetricPaddingFromItsDivisor() throws Exception {
        var graph = GraphProto.newBuilder().setName("pool")
                .addInput(port("input", OnnxTensor.FLOAT32, 1, 1, 3))
                .addOutput(port("pooled", OnnxTensor.FLOAT32, 1, 1, 3))
                .addNode(node("AveragePool", "input").addOutput("pooled")
                        .addAttribute(integers("kernel_shape", 2)).addAttribute(integers("pads", 1, 0)));
        check(graph, 17, List.of(HostValue.floats(Shape.of(1, 1, 3), 2, 4, 8)),
                List.of(HostValue.floats(Shape.of(1, 1, 3), 2, 3, 6)));
    }

    @Test void floatingPowHonorsNegativeBasesAndSignedOddExponents() throws Exception {
        var graph = GraphProto.newBuilder().setName("power")
                .addInput(port("base", OnnxTensor.FLOAT32, 5)).addInput(port("exponent", OnnxTensor.FLOAT32, 5))
                .addOutput(port("result", OnnxTensor.FLOAT32, 5))
                .addNode(node("Pow", "base", "exponent").addOutput("result"));
        check(graph, 17, List.of(HostValue.floats(Shape.of(5), -2, -2, -2, -2, 4),
                        HostValue.floats(Shape.of(5), 3, 2, -3, 0.5f, 0.5f)),
                List.of(HostValue.floats(Shape.of(5), -8, 4, -0.125f, Float.NaN, 2)));
    }

    private record Variant(List<HostValue> inputs, List<HostValue> expected) {}

    private void check(GraphProto.Builder graph, int version, List<HostValue> inputs, List<HostValue> expected,
                       HostValue... invalidInputs) throws Exception {
        checkVariants(graph, version, List.of(new Variant(inputs, expected)), invalidInputs);
    }

    private void checkVariants(GraphProto.Builder graph, int version, List<Variant> variants,
                               HostValue... invalidInputs) throws Exception {
        var models = roundTrip(graph, version);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        for (var variant : variants) {
                            var actual = session.run(variant.inputs());
                            var expected = variant.expected();
                            assertEquals(expected.stream().map(HostValue::descriptor).toList(),
                                    actual.stream().map(HostValue::descriptor).toList(), provider);
                            for (int i = 0; i < expected.size(); i++) {
                                var want = expected.get(i);
                                if (want.descriptor().dataType() == DataType.FLOAT32)
                                    assertArrayEquals(want.toFloatArray(), actual.get(i).toFloatArray(), 2.0e-6f, provider);
                                else assertArrayEquals(want.toByteArray(), actual.get(i).toByteArray(), provider);
                            }
                        }
                        if (invalidInputs.length != 0) {
                            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(invalidInputs)), provider);
                            assertEquals(variants.getFirst().expected().stream().map(HostValue::descriptor).toList(),
                                    session.run(variants.getFirst().inputs()).stream().map(HostValue::descriptor).toList(), provider);
                        }
                    }
                }
            }
        }
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph, int version) throws Exception {
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(version == 3 ? 3 : 8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(version)).build().toByteArray());
        var saved = directory.resolve("native.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var nativeModel = Artifacts.load(saved);
        var export = directory.resolve("export.onnx");
        Onnx.write(export, nativeModel);
        var again = Onnx.read(export);
        assertEquals(nativeModel.program().portNames(), again.program().portNames());
        return List.of(nativeModel, again);
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, long... dimensions) {
        var info = ValueInfoProto.newBuilder().setName(name);
        var shape = info.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (long dimension : dimensions) shape.addDimBuilder().setDimValue(dimension);
        return info;
    }

    private static ValueInfoProto.Builder anonymous(String name, OnnxTensor type, int rank) {
        var info = port(name, type, new long[rank]);
        for (var dimension : info.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilderList())
            dimension.clearValue();
        return info;
    }

    private static ValueInfoProto.Builder symbolic(String name, String rows, long width) {
        var result = port(name, OnnxTensor.FLOAT32, 1, width);
        result.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).setDimParam(rows);
        return result;
    }

    private static NodeProto.Builder node(String kind, String... inputs) {
        return NodeProto.newBuilder().setOpType(kind).addAllInput(List.of(inputs));
    }

    private static AttributeProto.Builder integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INT).setI(value);
    }

    private static AttributeProto.Builder integers(String name, long... values) {
        var result = AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INTS);
        for (long value : values) result.addInts(value);
        return result;
    }

    private static TensorProto.Builder integerScalar(String name, long value) {
        return TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.INT64.number).addInt64Data(value);
    }

    private static TensorProto.Builder integerVector(String name, long... values) {
        var result = TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.INT64.number).addDims(values.length);
        for (long value : values) result.addInt64Data(value);
        return result;
    }
}
