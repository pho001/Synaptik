package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.CollectionAdjoints;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.SequenceAdjoints;
import io.github.pho001.synaptik.artifact.SplitSequenceAdjoints;
import io.github.pho001.synaptik.artifact.StructuredAdjoints;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.ValueCastOps;
import io.github.pho001.synaptik.artifact.ValueLayoutOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.RuntimeAutograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class SplitSequenceAdjointsExecutionTest {
    @TempDir Path directory;

    @Test void routesEveryPackedLaneUsingTheActualSplitAndSeed() throws Exception {
        var data = port("data", DataType.FLOAT32, Shape.ofDimensions(new StaticDimension(2), unknown()));
        var sizes = port("sizes", DataType.INT64, Shape.unranked());
        var seed = port("seed", DataType.FLOAT32, Shape.ofDimensions(unknown()));
        var inputs = List.of(data, sizes, seed);
        var operation = StructuredOps.kernel(inputs, List.of("lanes", "offsets", "dimensions", "shape_offsets", "adjoint"), actuals -> {
            var formals = actuals.subList(0, 2);
            var split = SplitSequenceAdjoints.pack(formals.getFirst(), Optional.of(formals.getLast()), -1, false);
            var primal = FunctionBody.recomputing(formals, List.of(split.data()));
            var adjoint = RuntimeAutograd.vjp(primal, 0, formals, actuals.getLast(), List.of(0)).getFirst();
            return List.of(split.data(), split.offsets(), split.dimensions(), split.shapeOffsets(), adjoint);
        });
        var saved = save("packed", StructuredOps.region(inputs, List.of(), List.of(operation), operation.outputs()));
        var matrix = HostValue.floats(Shape.of(2, 4), 1, 2, 3, 4, 5, 6, 7, 8);
        var cotangent = HostValue.floats(Shape.of(8), 11, 12, 13, 14, 15, 16, 17, 18);
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(saved).polymorphic().compileInference()) {
                var result = session.runValues(List.of(matrix, vector(0, 1, 2, 1, 0), cotangent));
                floats(result.getFirst(), Shape.of(8), 1, 5, 2, 3, 6, 7, 4, 8);
                longs(result.get(1), 0, 0, 2, 6, 8, 8);
                longs(result.get(2), 2, 0, 2, 1, 2, 2, 2, 1, 2, 0);
                longs(result.get(3), 0, 2, 4, 6, 8, 10);
                floats(result.getLast(), Shape.of(2, 4), 11, 13, 14, 17, 12, 15, 16, 18);

                result = session.runValues(List.of(matrix, scalar(3), cotangent));
                floats(result.getFirst(), Shape.of(8), 1, 2, 3, 5, 6, 7, 4, 8);
                longs(result.get(1), 0, 6, 8);
                longs(result.get(2), 2, 3, 2, 1);
                longs(result.get(3), 0, 2, 4);
                floats(result.getLast(), Shape.of(2, 4), 11, 12, 13, 17, 14, 15, 16, 18);

                for (var invalid : List.of(scalar(0), vector(-1, 5), vector(1, 2), vector(5),
                        vector(Long.MAX_VALUE, Long.MAX_VALUE, 6), HostValue.longs(Shape.of(1, 1), 4)))
                    assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(matrix, invalid, cotangent)), backend);
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(matrix, scalar(3), HostValue.floats(Shape.of(7), new float[7]))), backend);
                result = session.runValues(List.of(matrix, scalar(Long.MAX_VALUE), cotangent));
                longs(result.get(1), 0, 8);
                floats(result.getLast(), Shape.of(2, 4), 11, 12, 13, 14, 15, 16, 17, 18);

                result = session.runValues(List.of(HostValue.floats(Shape.of(2, 0)), vector(0, 0), HostValue.floats(Shape.of(0))));
                longs(result.get(1), 0, 0, 0);
                longs(result.get(2), 2, 0, 2, 0);
                floats(result.getLast(), Shape.of(2, 0));
            }
        }
    }

    @Test void unitSplitAddressShadowAndDensePackingUseTheSameMemberOrder() throws Exception {
        var input = port("data", DataType.FLOAT32, Shape.of(2, 3));
        var names = new AtomicInteger();
        var steps = new ArrayList<>(SplitSequenceAdjoints.addresses(input, Optional.empty(), -1, false,
                () -> "address_" + names.getAndIncrement()));
        var addresses = steps.getLast().outputs().getFirst();
        var packedAddresses = CollectionAdjoints.packSequence(addresses.name(), (ValueType.Sequence) addresses.type(), "addresses");
        steps.add(packedAddresses);
        var packed = StructuredOps.kernel(List.of(input), List.of("lanes", "offsets", "dims", "shape_offsets"), args -> {
            var fields = SplitSequenceAdjoints.pack(args.getFirst(), Optional.empty(), -1, false);
            return List.of(fields.data(), fields.offsets(), fields.dimensions(), fields.shapeOffsets());
        });
        steps.add(packed);
        var outputs = new ArrayList<>(packedAddresses.outputs());
        outputs.addAll(packed.outputs());
        var saved = save("addresses", StructuredOps.region(List.of(input), List.of(), steps, outputs));
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(saved).polymorphic().compileInference()) {
                var result = session.runValues(List.of(HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6)));
                longs(result.getFirst(), 0, 3, 1, 4, 2, 5);
                floats(result.get(1), Shape.of(6), 1, 4, 2, 5, 3, 6);
                longs(result.get(2), 0, 2, 4, 6);
                longs(result.get(3), 2, 2, 2);
                longs(result.getLast(), 0, 1, 2, 3);
            }
        }
    }

    @Test void typedSplitProjectionUsesReplacementSizesAndAppliesErasuresInOrder() throws Exception {
        var shape = Shape.of(2, 4);
        var data = port("data", DataType.FLOAT32, shape);
        var sizes = port("sizes", DataType.INT64, Shape.ofDimensions(unknown()));
        var eraseIndex = port("erase_index", DataType.INT64, Shape.scalar());
        var position = port("position", DataType.INT64, Shape.scalar());
        var split = StructuredOps.split("split", data, Optional.of(sizes), -1, true);
        var erase = StructuredOps.sequenceErase("erase", split.outputs().getFirst(), Optional.of(eraseIndex));
        var trim = StructuredOps.sequenceErase("trim", erase.outputs().getFirst(), Optional.empty());
        var select = StructuredOps.sequenceAt("selected", trim.outputs().getFirst(), position);
        var definitions = Map.of("split", split, "erase", erase, "trim", trim);
        var actualSizes = new Port("replacement_sizes", sizes.type());
        var evaluation = Map.of("data", data, "sizes", actualSizes, "erase_index", eraseIndex, "position", position);
        var names = new AtomicInteger();
        var projected = SplitSequenceAdjoints.projectAddresses(select, definitions::get, ignored -> evaluation,
                () -> "address_" + names.getAndIncrement()).orElseThrow();
        var steps = new ArrayList<>(projected.steps());
        var addresses = steps.getLast().outputs().getFirst();
        var adjoint = StructuredOps.kernel(List.of(data, addresses), List.of("adjoint"), args -> {
            var selected = SequenceAdjoints.projectAddresses(args.getFirst(), args.getLast());
            var forward = FunctionBody.recomputing(args, List.of(selected));
            return RuntimeAutograd.vjp(forward, 0, args, Tensor.full(Shape.of(2, 1), ScalarValue.float32(2)), List.of(0));
        });
        steps.add(adjoint);
        var saved = save("typed_split_projection", StructuredOps.region(
                List.of(data, actualSizes, eraseIndex, position), List.of(), steps, adjoint.outputs()));
        var matrix = HostValue.floats(shape, 1, 2, 3, 4, 5, 6, 7, 8);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(saved).polymorphic().compileInference()) {
            floats(session.runValues(List.of(matrix, vector(1, 2, 1), scalar(1), scalar(-1))).getFirst(),
                    shape, 2, 0, 0, 0, 2, 0, 0, 0);
            assertThrows(IllegalArgumentException.class,
                    () -> session.runValues(List.of(matrix, vector(0, 1, 1, 2), scalar(4), scalar(-1))), backend);
            floats(session.runValues(List.of(matrix, vector(0, 1, 1, 2), scalar(1), scalar(-1))).getFirst(),
                    shape, 0, 2, 0, 0, 0, 2, 0, 0);
        }
    }

    @Test void anIdentityLaneAdjointStillValidatesThePartition() throws Exception {
        var inputs = List.of(port("data", DataType.FLOAT32, Shape.of(4)),
                port("sizes", DataType.INT64, Shape.ofDimensions(unknown())));
        var kernel = StructuredOps.kernel(inputs, List.of("adjoint"), operands -> {
            var split = SplitSequenceAdjoints.pack(operands.getFirst(), Optional.of(operands.getLast()), 0, true);
            var body = FunctionBody.recomputing(operands, List.of(split.data()));
            return RuntimeAutograd.vjp(body, 0, operands, Tensor.full(Shape.of(4), ScalarValue.float32(2)), List.of(0));
        });
        var saved = save("validate_adjoint", StructuredOps.region(inputs, List.of(), List.of(kernel), kernel.outputs()));
        var data = HostValue.floats(Shape.of(4), 1, 2, 3, 4);
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(saved).polymorphic().compileInference()) {
                floats(session.runValues(List.of(data, vector(1, 0, 3))).getFirst(), Shape.of(4), 2, 2, 2, 2);
                assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(data, vector(5))), backend);
            }
        }
    }

    @Test void selectsEditedMembersFromTheReplacementShapeOfAnActiveOperand() throws Exception {
        var scalar = Shape.scalar();
        var vector = Shape.ofDimensions(unknown());
        var input = port("input", DataType.FLOAT32, vector);
        var extra = port("extra", DataType.FLOAT32, scalar);
        var numeric = StructuredOps.kernel(List.of(input), List.of("numeric"), values -> List.of(values.getFirst().abs()));
        var text = ValueCastOps.cast(numeric.outputs().getFirst(), new ValueType.Text(Shape.unranked()), true, CastRounding.UP, "text");
        var size = ValueLayoutOps.size(text.outputs().getFirst(), "length");
        var index = StructuredOps.kernel(size.outputs(), List.of("index"),
                values -> List.of(values.getFirst().sub(Tensor.scalar(ScalarValue.int64(1)))));
        var sum = StructuredOps.kernel(List.of(input), List.of("sum"), values -> List.of(values.getFirst().sum()));
        var singular = StructuredOps.kernel(List.of(extra), List.of("sqrt"), values -> List.of(values.getFirst().sqrt()));
        var first = StructuredOps.sequence("original", sum.outputs());
        var edited = StructuredOps.sequenceInsert("edited", first.outputs().getFirst(), singular.outputs().getFirst(), Optional.empty());
        var selected = StructuredOps.sequenceAt("selected", edited.outputs().getFirst(), index.outputs().getFirst());
        var loss = StructuredOps.kernel(selected.outputs(), List.of("loss"),
                values -> List.of(values.getFirst().mul(values.getFirst())));
        var objective = StructuredOps.region(List.of(input, extra), List.of(),
                List.of(numeric, text, size, index, sum, singular, first, edited, selected, loss), loss.outputs());
        var point = List.of(port("new_input", DataType.FLOAT32, Shape.ofDimensions(unknown())),
                port("new_extra", DataType.FLOAT32, scalar));
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.jacobianAt(objective, point, List.of(0, 1), List.of("dx", "de"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var model = save("typed_host_selector", derivative);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var one = session.runValues(List.of(HostValue.floats(Shape.of(1), 3), HostValue.floats(scalar, -4)));
            floats(one.getFirst(), Shape.of(1), 6);
            floats(one.getLast(), scalar, 0);
            var two = session.runValues(List.of(HostValue.floats(Shape.of(2), 5, 7), HostValue.floats(scalar, 4)));
            floats(two.getFirst(), Shape.of(2), 0, 0);
            floats(two.getLast(), scalar, 1);
            assertThrows(IllegalArgumentException.class,
                    () -> session.runValues(List.of(HostValue.floats(Shape.of(3), 1, 2, 3), HostValue.floats(scalar, -4))), backend);
        }
    }

    @Test void editedMapPullsBackOnlyTheSelectedRowAndValidatesColumnAgreement() throws Exception {
        var scalar = Shape.scalar();
        var member = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, scalar));
        var rows = new ValueType.Sequence(member);
        var data = new Port("data", rows);
        var weights = new Port("weights", rows);
        var extra = new Port("extra", member);
        var index = port("index", DataType.INT64, scalar);
        var formals = List.of(new Port("row", member), new Port("weight", member));
        var transform = StructuredOps.kernel(formals, List.of("transformed"), args ->
                List.of(args.getFirst().sqrt().mul(args.getLast())));
        var map = StructuredOps.sequenceMap(List.of(data, weights),
                new StructuredGraph.Block(formals, List.of(transform), transform.outputs()), List.of("mapped"));
        var insert = StructuredOps.sequenceInsert("edited", map.outputs().getFirst(), extra, Optional.empty());
        var pick = StructuredOps.sequenceAt("member", insert.outputs().getFirst(), index);
        var loss = StructuredOps.kernel(pick.outputs(), List.of("loss"), args -> List.of(args.getFirst().mul(args.getFirst())));
        var original = StructuredOps.region(List.of(data, weights, extra, index), List.of(),
                List.of(map, insert, pick, loss), loss.outputs());
        var point = List.of(new Port("point_data", rows), new Port("point_weights", rows),
                new Port("point_extra", member), port("point_index", DataType.INT64, scalar));
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.jacobianAt(original, point, List.of(0, 2), List.of("dx", "de"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var model = save("typed_map_selector", derivative);
        var samples = SequenceValue.of(member, List.of(HostValue.floats(scalar, -4), HostValue.floats(scalar, 9)));
        var gains = SequenceValue.of(member, List.of(HostValue.floats(scalar, 2), HostValue.floats(scalar, 3)));
        var shortGains = SequenceValue.of(member, List.of(HostValue.floats(scalar, 2)));
        var inserted = HostValue.floats(scalar, 7);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var mapped = session.runValues(List.of(samples, gains, inserted, scalar(1)));
            var members = ((SequenceValue) mapped.getFirst()).elements();
            floats(members.getFirst(), scalar, 0);
            floats(members.getLast(), scalar, 9);
            floats(mapped.getLast(), scalar, 0);
            var appended = session.runValues(List.of(samples, gains, inserted, scalar(-1)));
            for (var memberGradient : ((SequenceValue) appended.getFirst()).elements()) floats(memberGradient, scalar, 0);
            floats(appended.getLast(), scalar, 14);
            assertThrows(IllegalArgumentException.class,
                    () -> session.runValues(List.of(samples, shortGains, inserted, scalar(-1))), backend);
        }
    }

    @Test void aCutDoesNotDropAnIndependentPublicationOfTheSameKernel() throws Exception {
        var scalar = Shape.scalar();
        var input = port("input", DataType.FLOAT32, scalar);
        var pair = StructuredOps.kernel(List.of(input), List.of("square", "linear"), args -> {
            var x = args.getFirst();
            return List.of(x.mul(x), x.mul(ScalarValue.float32(3)));
        });
        var loss = StructuredOps.kernel(pair.outputs(), List.of("loss"), args -> List.of(args.getFirst().mul(args.getLast())));
        var objective = new StructuredGraph.Block(List.of(input, pair.outputs().getFirst()), List.of(pair, loss), loss.outputs());
        var point = List.of(input, port("replacement", DataType.FLOAT32, scalar));
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.jacobianAt(objective, point, List.of(0, 1), List.of("dx", "ds"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var model = save("typed_cut_with_sibling", derivative);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var result = session.runValues(List.of(HostValue.floats(scalar, 3), HostValue.floats(scalar, 5)));
            floats(result.getFirst(), scalar, 15);
            floats(result.getLast(), scalar, 9);
        }
    }

    @Test void aCutReplacesDependentUsesInsideTheSameKernel() throws Exception {
        var scalar = Shape.scalar();
        var input = port("input", DataType.FLOAT32, scalar);
        var point = port("point", DataType.FLOAT32, scalar);
        var kernel = StructuredOps.kernel(List.of(input), List.of("u", "y"), args -> {
            var u = args.getFirst().mul(ScalarValue.float32(2));
            return List.of(u, u.mul(u));
        });
        var u = kernel.outputs().getFirst();
        var y = kernel.outputs().getLast();
        var names = new AtomicInteger();
        var objective = StructuredOps.lexicalPrefix(
                List.of(new StructuredGraph.Block(List.of(input), List.of(kernel), List.of(y))),
                List.of(u), y, () -> "cut_" + names.getAndIncrement()).orElseThrow();
        var derivative = StructuredAdjoints.jacobianAt(objective, List.of(point), List.of(0), List.of("du"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var steps = new ArrayList<StructuredGraph.Step>();
        steps.add(kernel);
        steps.addAll(derivative.steps());
        var model = save("dependent_kernel_cut", new StructuredGraph.Block(List.of(input, point), steps,
                List.of(y, derivative.outputs().getFirst())));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var result = session.runValues(List.of(HostValue.floats(scalar, 3), HostValue.floats(scalar, 5)));
            floats(result.getFirst(), scalar, 36);
            floats(result.getLast(), scalar, 10);
        }
    }

    @Test void fixedHostMapUsesTheReplacementCaptureAndValidatesEachRow() throws Exception {
        var scalar = Shape.scalar();
        var text = new ValueType.Text(Shape.unranked());
        var marker = new ValueType.Text(scalar);
        var markers = new Port("markers", new ValueType.Sequence(marker));
        var x = port("x", DataType.FLOAT32, scalar);
        var words = new Port("words", text);
        var index = port("index", DataType.INT64, scalar);
        var slot = port("slot", DataType.INT64, scalar);
        var selected = ValueLayoutOps.gather(words, index, 0, "row");
        var body = StructuredOps.region(List.of(new Port("marker", marker)), List.of(words, index),
                List.of(selected), selected.outputs());
        var mapped = StructuredOps.sequenceMap(List.of(markers), body, List.of("mapped"));
        var at = StructuredOps.sequenceAt("member", mapped.outputs().getFirst(), slot);
        var size = ValueLayoutOps.size(at.outputs().getFirst(), "factor");
        var loss = StructuredOps.kernel(List.of(x, size.outputs().getFirst()), List.of("loss"), args ->
                List.of(args.getFirst().mul(args.getFirst()).mul(args.getLast().cast(DataType.FLOAT32))));
        var objective = StructuredOps.region(List.of(x, words, markers, index, slot), List.of(),
                List.of(mapped, at, size, loss), loss.outputs());
        var point = List.of(x, new Port("point_words", new ValueType.Text(Shape.of(2, 3))), markers, index, slot);
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.jacobianAt(objective, point, List.of(0), List.of("dx"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var model = save("typed_fixed_host_map", derivative);
        var matrix = StringTensorValue.of(Shape.of(2, 3), List.of("a", "b", "c", "d", "e", "f"));
        var rows = SequenceValue.of(marker, List.of(StringTensorValue.of(scalar, List.of("marker"))));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var value = HostValue.floats(scalar, 5);
            floats(session.runValues(List.of(value, matrix, rows, scalar(-1), scalar(0))).getFirst(), scalar, 30);
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(value, matrix, rows, scalar(-3), scalar(0))));
        }
    }

    @Test void fixedHostLoopUsesReplacementCapturesOnlyOnVisitedSteps() throws Exception {
        var scalar = Shape.scalar();
        var text = new ValueType.Text(Shape.unranked());
        var x = port("x", DataType.FLOAT32, scalar);
        var words = new Port("words", text);
        var index = port("index", DataType.INT64, scalar);
        var count = port("count", DataType.INT64, scalar);
        var initial = new Port("initial", new ValueType.Text(scalar));
        var iteration = port("iteration", DataType.INT64, scalar);
        var condition = port("condition", DataType.BOOL, scalar);
        var selected = ValueLayoutOps.gather(words, index, 0, "row");
        var body = StructuredOps.region(List.of(iteration, condition, new Port("carry", text)), List.of(words, index),
                List.of(selected), List.of(condition, selected.outputs().getFirst()));
        var loop = StructuredOps.loop(Optional.of(count), Optional.empty(), List.of(initial), body, List.of("final_words"));
        var size = ValueLayoutOps.size(loop.outputs().getFirst(), "factor");
        var loss = StructuredOps.kernel(List.of(x, size.outputs().getFirst()), List.of("loss"), args ->
                List.of(args.getFirst().mul(args.getFirst()).mul(args.getLast().cast(DataType.FLOAT32))));
        var objective = StructuredOps.region(List.of(x, words, index, count, initial), List.of(),
                List.of(loop, size, loss), loss.outputs());
        var point = List.of(x, new Port("point_words", new ValueType.Text(Shape.of(2, 3))), index, count, initial);
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.jacobianAt(objective, point, List.of(0), List.of("dx"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var model = save("typed_fixed_host_loop", derivative);
        var matrix = StringTensorValue.of(Shape.of(2, 3), List.of("a", "b", "c", "d", "e", "f"));
        var fallback = StringTensorValue.of(scalar, List.of("initial"));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var value = HostValue.floats(scalar, 5);
            floats(session.runValues(List.of(value, matrix, scalar(-3), scalar(0), fallback)).getFirst(), scalar, 10);
            floats(session.runValues(List.of(value, matrix, scalar(-1), scalar(2), fallback)).getFirst(), scalar, 30);
            assertThrows(IllegalArgumentException.class,
                    () -> session.runValues(List.of(value, matrix, scalar(-3), scalar(1), fallback)));
        }
    }

    @Test void fixedHostScanRestacksTheChangedCaptureShape() throws Exception {
        var scalar = Shape.scalar();
        var text = new ValueType.Text(Shape.unranked());
        var x = port("x", DataType.FLOAT32, scalar);
        var stream = new Port("stream", new ValueType.Text(Shape.of(2)));
        var words = new Port("words", text);
        var index = port("index", DataType.INT64, scalar);
        var selected = ValueLayoutOps.gather(words, index, 0, "row");
        var body = StructuredOps.region(List.of(new Port("item", new ValueType.Text(scalar))), List.of(words, index),
                List.of(selected), selected.outputs());
        var scan = StructuredOps.scan(Optional.empty(), false, List.of(stream), List.of(0), List.of(true),
                List.of(-1), List.of(false), body, List.of("history"));
        var size = ValueLayoutOps.size(scan.outputs().getFirst(), "factor");
        var loss = StructuredOps.kernel(List.of(x, size.outputs().getFirst()), List.of("loss"), args ->
                List.of(args.getFirst().mul(args.getFirst()).mul(args.getLast().cast(DataType.FLOAT32))));
        var objective = StructuredOps.region(List.of(x, stream, words, index), List.of(),
                List.of(scan, size, loss), loss.outputs());
        var point = List.of(x, stream, new Port("point_words", new ValueType.Text(Shape.of(2, 3))), index);
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.jacobianAt(objective, point, List.of(0), List.of("dx"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var model = save("typed_fixed_host_scan", derivative);
        var matrix = StringTensorValue.of(Shape.of(2, 3), List.of("a", "b", "c", "d", "e", "f"));
        var traversal = StringTensorValue.of(Shape.of(2), List.of("first", "last"));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var value = HostValue.floats(scalar, 5);
            floats(session.runValues(List.of(value, traversal, matrix, scalar(-1))).getFirst(), scalar, 60);
        }
    }

    @Test void denseShapeQueriesObserveTheActiveReplacementWithoutDifferentiatingItsGeometry() throws Exception {
        var element = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()));
        var sequence = new ValueType.Sequence(element);
        var input = new Port("input", sequence);
        var position = port("position", DataType.INT64, Shape.scalar());
        var at = StructuredOps.sequenceAt("selected", input, position);
        var x = at.outputs().getFirst();
        var size = ValueLayoutOps.size(x, "size");
        var selected = ValueLayoutOps.shapeOf(x, -2, -1, "selected_extent");
        var loss = StructuredOps.kernel(List.of(x, size.outputs().getFirst(), selected.outputs().getFirst()),
                List.of("loss"), args -> {
                    var noAxes = Tensor.full(Shape.of(0), ScalarValue.int64(0));
                    var sum = RuntimeShapeOps.reduce(args.getFirst(), noAxes, Operation.ReduceKind.SUM, false, false, Shape.scalar());
                    var factor = args.get(1).add(args.get(2).prod()).cast(DataType.FLOAT32);
                    return List.of(sum.mul(factor));
                });
        var objective = StructuredOps.region(List.of(input, position), List.of(), List.of(at, size, selected, loss), loss.outputs());
        var shape = Shape.of(1, 2, 2);
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.jacobianAt(objective, List.of(new Port("point", sequence), position),
                List.of(0), List.of("dx"), () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var model = save("typed_dense_shape_queries", derivative);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var value = SequenceValue.of(element, List.of(HostValue.floats(Shape.scalar(), 7),
                    HostValue.floats(shape, 2, 4, 6, 8)));
            var result = ((SequenceValue) session.runValues(List.of(value, scalar(-1))).getFirst()).elements();
            floats(result.getFirst(), Shape.scalar(), 0);
            floats(result.getLast(), shape, 6, 6, 6, 6);
        }
    }

    private ModelArtifact save(String name, StructuredGraph.Block root) throws Exception {
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        var file = directory.resolve(name + ".synmodel");
        Artifacts.save(file, model);
        return Artifacts.loadCurrent(file);
    }

    private static Port port(String name, DataType type, Shape shape) {
        return new Port(name, new ValueType.Tensor(new TensorDescriptor(type, shape)));
    }

    private static Dimension unknown() {
        return DimensionExpressions.unknown(0, Optional.empty());
    }

    private static HostValue scalar(long width) { return HostValue.longs(Shape.scalar(), width); }
    private static HostValue vector(long... widths) { return HostValue.longs(Shape.of(widths.length), widths); }

    private static void floats(Value value, Shape shape, float... lanes) {
        var actual = (HostValue) value;
        assertEquals(shape, actual.descriptor().shape());
        assertArrayEquals(lanes, actual.toFloatArray(), 0f);
    }

    private static void longs(Value value, long... lanes) {
        var actual = (HostValue) value;
        assertEquals(Shape.of(lanes.length), actual.descriptor().shape());
        assertArrayEquals(lanes, actual.toLongArray());
    }
}
