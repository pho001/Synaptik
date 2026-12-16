package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.PackedSequenceOps;
import io.github.pho001.synaptik.artifact.SplitSequenceAdjoints;
import io.github.pho001.synaptik.artifact.StructuredAdjoints;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.TextOps;
import io.github.pho001.synaptik.artifact.ValueLayoutOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.autograd.RuntimeAutograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class PackedSequenceOpsExecutionTest {
    @TempDir Path directory;

    @Test void editsMemberMajorLanesWithoutLosingEmptyOrScalarMembers() throws Exception {
        var inputs = List.of(port("scalar", DataType.FLOAT32, Shape.scalar()), port("vector", DataType.FLOAT32, Shape.of(2)),
                port("empty", DataType.FLOAT32, Shape.of(2, 0)), port("position", DataType.INT32, Shape.unranked()));
        var kernel = StructuredOps.kernel(inputs, List.of("lanes", "offsets", "dimensions", "shape_offsets", "length", "selected"), args -> {
            var packed = PackedSequenceOps.empty(DataType.FLOAT32);
            packed = PackedSequenceOps.insert(packed, args.getFirst(), Optional.empty());
            packed = PackedSequenceOps.insert(packed, args.get(2), Optional.empty());
            packed = PackedSequenceOps.insert(packed, args.get(1), Optional.of(index(-1)));
            packed = PackedSequenceOps.erase(packed, Optional.of(index(0)));
            packed = PackedSequenceOps.insert(packed, args.getFirst(), Optional.of(index(2)));
            packed = PackedSequenceOps.erase(packed, Optional.empty());
            return List.of(packed.data(), packed.offsets(), packed.dimensions(), packed.shapeOffsets(),
                    PackedSequenceOps.length(packed.offsets()), PackedSequenceOps.at(packed, args.getLast(), -1));
        });
        var model = save("edits", inputs, kernel);
        var scalar = HostValue.floats(Shape.scalar(), 5);
        var vector = HostValue.floats(Shape.of(2), 7, 11);
        var empty = HostValue.floats(Shape.of(2, 0));
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var values = session.runValues(List.of(scalar, vector, empty, HostValue.ints(Shape.of(1), -1)));
                floats(values.getFirst(), Shape.of(2), 7, 11);
                longs(values.get(1), Shape.of(3), 0, 2, 2);
                longs(values.get(2), Shape.of(3), 2, 2, 0);
                longs(values.get(3), Shape.of(3), 0, 1, 3);
                longs(values.get(4), Shape.scalar(), 2);
                floats(values.getLast(), Shape.of(2, 0));
                values = session.runValues(List.of(scalar, vector, empty, HostValue.ints(Shape.scalar(), 0)));
                floats(values.getLast(), Shape.of(2), 7, 11);
                for (var invalid : List.of(HostValue.ints(Shape.scalar(), -3), HostValue.ints(Shape.scalar(), 2),
                        HostValue.ints(Shape.of(1, 1), 0)))
                    assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(scalar, vector, empty, invalid)), backend);
            }
        }
    }

    @Test void absentPackedSequenceCannotBeReadEvenWhenOnlyItsLengthIsNeeded() throws Exception {
        var inputs = List.of(port("present", DataType.BOOL, Shape.scalar()));
        var kernel = StructuredOps.kernel(inputs, List.of("length"), args -> {
            var packed = PackedSequenceOps.requirePresent(PackedSequenceOps.empty(DataType.FLOAT32), args.getFirst());
            return List.of(PackedSequenceOps.length(packed.offsets()));
        });
        var model = save("checked_length", inputs, kernel);
        var flag = ((ValueType.Tensor) inputs.getFirst().type()).descriptor();
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                longs(session.runValues(List.of(HostValue.copyOf(flag, new byte[]{1}))).getFirst(), Shape.scalar(), 0);
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(HostValue.copyOf(flag, new byte[]{0}))), backend);
            }
    }

    @Test void concatenatesAndStacksNonLeadingAxesAndRoutesTheCotangent() throws Exception {
        var inputs = List.of(port("left", DataType.FLOAT32, Shape.unranked()), port("empty", DataType.FLOAT32, Shape.unranked()),
                port("right", DataType.FLOAT32, Shape.unranked()), port("seed", DataType.FLOAT32, Shape.unranked()));
        var kernel = StructuredOps.kernel(inputs, List.of("joined", "stacked", "dleft", "dempty", "dright"), args -> {
            var members = args.subList(0, 3);
            var joined = PackedSequenceOps.concat(PackedSequenceOps.construct(DataType.FLOAT32, members), -1, false);
            var left = members.getFirst();
            var stacked = PackedSequenceOps.concat(PackedSequenceOps.construct(DataType.FLOAT32, List.of(left, left.add(left))), -1, true);
            var body = FunctionBody.recomputing(members, List.of(joined));
            var gradients = RuntimeAutograd.vjp(body, 0, members, args.getLast(), List.of(0, 1, 2));
            return List.of(joined, stacked, gradients.getFirst(), gradients.get(1), gradients.getLast());
        });
        var model = save("concatenation", inputs, kernel);
        var left = HostValue.floats(Shape.of(2, 2), 1, 2, 3, 4);
        var empty = HostValue.floats(Shape.of(2, 0));
        var right = HostValue.floats(Shape.of(2, 1), 5, 6);
        var seed = HostValue.floats(Shape.of(2, 3), 11, 13, 17, 19, 23, 29);
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var values = session.runValues(List.of(left, empty, right, seed));
                floats(values.getFirst(), Shape.of(2, 3), 1, 2, 5, 3, 4, 6);
                floats(values.get(1), Shape.of(2, 2, 2), 1, 2, 2, 4, 3, 6, 4, 8);
                floats(values.get(2), Shape.of(2, 2), 11, 13, 19, 23);
                floats(values.get(3), Shape.of(2, 0));
                floats(values.getLast(), Shape.of(2, 1), 17, 29);
                values = session.runValues(List.of(empty, empty, empty, empty));
                floats(values.getFirst(), Shape.of(2, 0));
                floats(values.get(1), Shape.of(2, 0, 2));
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(left, HostValue.floats(Shape.of(3, 0)), right, seed)), backend);
            }
        }
    }

    @Test void mapsBothOutputColumnsWithoutExecutingAnEmptyRow() throws Exception {
        var valuesShape = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()));
        var tagsShape = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()));
        var inputs = List.of(port("values", DataType.FLOAT32, valuesShape), port("tags", DataType.INT64, tagsShape));
        var kernel = StructuredOps.kernel(inputs, List.of("data", "offsets", "mapped_tags"), args -> {
            var values = SplitSequenceAdjoints.pack(args.getFirst(), Optional.empty(), 0, false);
            var tags = SplitSequenceAdjoints.pack(args.getLast(), Optional.empty(), 0, false);
            var item = Tensor.input(DataType.FLOAT32, Shape.scalar());
            var tag = Tensor.input(DataType.INT64, Shape.scalar());
            var weights = Tensor.input(DataType.FLOAT32, Shape.of(2));
            var row = FunctionBody.recomputing(List.of(item, tag, weights),
                    List.of(item.mul(weights.gather(tag, 0)), tag.add(index(10))));
            var mapped = PackedSequenceOps.map(List.of(values, tags),
                    List.of(Tensor.full(Shape.of(2), ScalarValue.float32(3))), row);
            return List.of(mapped.getFirst().data(), mapped.getFirst().offsets(), mapped.getLast().data());
        });
        var model = save("mapped", inputs, kernel);
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var values = session.runValues(List.of(HostValue.floats(Shape.of(2), 2, 5), HostValue.longs(Shape.of(2), 0, 1)));
                floats(values.getFirst(), Shape.of(2), 6, 15);
                longs(values.get(1), Shape.of(3), 0, 1, 2);
                longs(values.getLast(), Shape.of(2), 10, 11);
                values = session.runValues(List.of(HostValue.floats(Shape.of(0)), HostValue.longs(Shape.of(0))));
                floats(values.getFirst(), Shape.of(0));
                longs(values.get(1), Shape.of(1), 0);
                longs(values.getLast(), Shape.of(0));
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(HostValue.floats(Shape.of(0)), HostValue.longs(Shape.of(1), 0))));
            }
        }
    }

    @Test void typedPackedMapPreservesNaNPayloadsAndNegativeZeroInLogicalFields() throws Exception {
        var lane = new TensorDescriptor(EncodedDataType.FLOAT8E5M2, Shape.unranked());
        var inputs = List.of("left", "right").stream().map(name -> new Port(name,
                new ValueType.Tensor(lane.withShape(Shape.ofDimensions(new DynamicDimension(name + "_length")))))).toList();
        var kernel = StructuredOps.kernel(inputs, List.of("lanes", "tail", "empty", "offsets", "split_tail"), args -> {
            var input = PackedSequenceOps.construct(lane, List.of(args.getFirst()));
            input = PackedSequenceOps.insert(input, args.getLast(), Optional.of(index(0)));
            var formal = Tensor.input(lane);
            var row = FunctionBody.recomputing(List.of(formal), List.of(formal));
            var mapped = PackedSequenceOps.map(List.of(input), List.of(), row).getFirst();
            var empty = PackedSequenceOps.map(List.of(PackedSequenceOps.empty(lane)), List.of(), row).getFirst();
            var split = SplitSequenceAdjoints.pack(args.getLast(), Optional.of(index(2)), 0, true);
            return List.of(PackedSequenceOps.concat(mapped, 0, false), PackedSequenceOps.at(mapped, index(-1), 1),
                    empty.data(), mapped.offsets(), PackedSequenceOps.at(split, index(-1), 1));
        });
        var left = HostValue.copyOf(lane.withShape(Shape.of(2)), MemorySegment.ofArray(new int[]{0x80, 0x7f}));
        var right = HostValue.copyOf(lane.withShape(Shape.of(3)), MemorySegment.ofArray(new int[]{0, 0x7d, 0x7e}));
        var model = save("encoded-packed-rows", inputs, kernel);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var values = session.run(List.of(left, right));
            assertEquals(lane.withShape(Shape.of(5)), values.getFirst().descriptor(), backend);
            assertArrayEquals(new int[]{0, 0x7d, 0x7e, 0x80, 0x7f}, values.getFirst().toIntArray(), backend);
            assertArrayEquals(new int[]{0x80, 0x7f}, values.get(1).toIntArray(), backend);
            assertEquals(lane.withShape(Shape.of(0)), values.get(2).descriptor(), backend);
            assertArrayEquals(new long[]{0, 3, 5}, values.get(3).toLongArray(), backend);
            assertArrayEquals(new int[]{0x7e}, values.getLast().toIntArray(), backend);
        }
    }

    @Test void differentiatesAllRaggedSequenceMapRowsAndSharedOperands() throws Exception {
        var type = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()));
        var rows = new Port("rows", new ValueType.Sequence(type));
        var scale = port("scale", DataType.FLOAT32, Shape.scalar());
        var item = new Port("member", type);
        var kernel = StructuredOps.kernel(List.of(item, scale), List.of("scaled", "squared"), in -> {
            var x = in.getFirst();
            var yes = in.stream().map(value -> Tensor.input(value.descriptor())).toList();
            var no = in.stream().map(value -> Tensor.input(value.descriptor())).toList();
            var rank = RuntimeShapeOps.extent(RuntimeShapeOps.shape(x), 0);
            var scaled = RuntimeControlOps.conditional(rank.equalTo(index(0)), in,
                    FunctionBody.recomputing(yes, List.of(yes.getFirst().mul(yes.getLast()))),
                    FunctionBody.recomputing(no, List.of(no.getFirst().mul(no.getLast())
                            .mul(RuntimeShapeOps.extent(no.getFirst(), 0).cast(DataType.FLOAT32))))).getFirst();
            return List.of(scaled, x.mul(x));
        });
        var typed = new StructuredGraph.Block(List.of(item), List.of(kernel), kernel.outputs());
        var body = StructuredAdjoints.denseRow(typed, List.of(item.name())).orElseThrow()
                .bind(List.of(type.descriptor(), ((ValueType.Tensor) scale.type()).descriptor()));
        var names = new AtomicInteger();
        var region = StructuredAdjoints.sequenceJacobianAt(List.of(rows), List.of(scale), List.of(0, 1),
                List.of("drows", "dscale"), (sequences, captures) -> {
                    var mapped = PackedSequenceOps.map(sequences, captures, body);
                    return mapped.getFirst().data().sum().add(mapped.getLast().data().sum());
                }, () -> "work_" + names.getAndIncrement());
        var state = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(region, state)), StateSnapshot.of(state, Map.of()));
        var file = directory.resolve("ragged-sequence-jacobian.synmodel");
        Artifacts.save(file, model);
        var restored = Artifacts.loadCurrent(file);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(restored).polymorphic().compileInference()) {
            var input = SequenceValue.of(type, List.of(HostValue.floats(Shape.of(2), 2, -1),
                    HostValue.floats(Shape.of(0, 3)), HostValue.floats(Shape.scalar(), 5)));
            var actual = session.runValues(List.of(input, HostValue.floats(Shape.scalar(), 3)));
            var derivatives = ((SequenceValue) actual.getFirst()).elements();
            assertEquals(3, derivatives.size(), backend);
            floats(derivatives.getFirst(), Shape.of(2), 10, 4);
            floats(derivatives.get(1), Shape.of(0, 3));
            floats(derivatives.getLast(), Shape.scalar(), 13);
            floats(actual.getLast(), Shape.scalar(), 7);
            actual = session.runValues(List.of(SequenceValue.of(type, List.of()), HostValue.floats(Shape.scalar(), 9)));
            assertEquals(List.of(), ((SequenceValue) actual.getFirst()).elements(), backend);
            floats(actual.getLast(), Shape.scalar(), 0);
            actual = session.runValues(List.of(SequenceValue.of(type, List.of(HostValue.floats(Shape.of(1, 2), 4, -4))),
                    HostValue.floats(Shape.scalar(), 1)));
            floats(((SequenceValue) actual.getFirst()).elements().getFirst(), Shape.of(1, 2), 9, -7);
            floats(actual.getLast(), Shape.scalar(), 0);
        }
    }

    @Test void rebindsDescriptorPinsAndValidatesOnlyTheSelectedDenseRow() {
        var limitAxis = new DynamicDimension("extent_limit");
        var original = DimensionExpressions.unknown(0, Optional.of(limitAxis));
        var input = port("input", DataType.FLOAT32, Shape.ofDimensions(original));
        var auxiliaryExtent = new DynamicDimension("auxiliary_extent");
        var auxiliary = port("auxiliary", DataType.INT64, Shape.ofDimensions(auxiliaryExtent));
        var limit = port("limit", DataType.INT64, Shape.ofDimensions(limitAxis));
        var choose = port("choose", DataType.BOOL, Shape.scalar());
        var unused = StructuredOps.kernel(List.of(input, auxiliary, limit), List.of("unused"), args -> List.of(args.getFirst().sum()));
        var match = DimensionExpressions.equalityCheck(DimensionExpressions.multiply(original, 2), new StaticDimension(6));
        var pin = DimensionExpressions.addConstant(auxiliaryExtent, 1);
        var checked = new Kernel(unused.inputs(), unused.outputs(), unused.graph(), Map.of(match, 0L, pin, 4L), unused.stateNames());
        var square = StructuredOps.kernel(List.of(input), List.of("square"), args -> {
            var value = args.getFirst();
            return List.of(value.mul(value).sum());
        });
        var sum = StructuredOps.kernel(List.of(input), List.of("sum"), args -> List.of(args.getFirst().sum()));
        var conditional = StructuredOps.conditional(choose,
                new StructuredGraph.Block(List.of(), List.of(checked, square), square.outputs()),
                new StructuredGraph.Block(List.of(), List.of(sum), sum.outputs()), List.of("loss"));
        var typed = new StructuredGraph.Block(List.of(input, choose, auxiliary, limit), List.of(conditional), conditional.outputs());
        var row = StructuredAdjoints.denseRow(typed, List.of(input.name(), choose.name(), auxiliary.name(), limit.name())).orElseThrow();
        var bool = ((ValueType.Tensor) choose.type()).descriptor();
        var point = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("replacement_extent")));
        var auxiliaryType = ((ValueType.Tensor) auxiliary.type()).descriptor();
        var replacementLimit = new TensorDescriptor(DataType.INT64, Shape.ofDimensions(new DynamicDimension("replacement_limit")));
        var rebound = row.bind(List.of(point, bool, auxiliaryType, replacementLimit));
        var derivative = RuntimeAutograd.jacobian(rebound, 0, rebound.formals(), List.of(0)).getFirst();
        var wrong = HostValue.floats(Shape.of(2), 1, 2);
        var inactive = HostValue.copyOf(bool, new byte[]{0});
        var active = HostValue.copyOf(bool, new byte[]{1});
        var auxiliaryValue = HostValue.longs(Shape.of(3), 0, 0, 0);
        var wide = HostValue.longs(Shape.of(4), 0, 0, 0, 0);
        var narrow = HostValue.longs(Shape.of(2), 0, 0);
        var right = HostValue.floats(Shape.of(3), 1, 2, 3);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var function = Execution.on(runtime).function(derivative).inputs(rebound.formals()).compilePolymorphic()) {
            floats(function.run(List.of(right, active, auxiliaryValue, wide)).getFirst(), Shape.of(3), 2, 4, 6);
            floats(function.run(List.of(wrong, inactive, auxiliaryValue, wide)).getFirst(), Shape.of(2), 1, 1);
            assertThrows(IllegalArgumentException.class, () -> function.run(List.of(wrong, active, auxiliaryValue, wide)));
            assertThrows(IllegalArgumentException.class, () -> function.run(List.of(right, active, narrow, wide)));
            assertThrows(IllegalArgumentException.class, () -> function.run(List.of(right, active, auxiliaryValue, narrow)));
            floats(function.run(List.of(right, inactive, auxiliaryValue, narrow)).getFirst(), Shape.of(3), 1, 1, 1);

            var concrete = row.bind(List.of(wrong.descriptor(), bool, auxiliaryValue.descriptor(), wide.descriptor()));
            try (var primal = Execution.on(runtime).function(concrete.outputs()).inputs(concrete.formals()).compilePolymorphic()) {
                floats(primal.run(List.of(wrong, inactive, auxiliaryValue, wide)).getFirst(), Shape.scalar(), 3);
                assertThrows(IllegalArgumentException.class, () -> primal.run(List.of(wrong, active, auxiliaryValue, wide)));
            }
        }
    }

    @Test void denseRowPreservesSharedInputExtentsOnlyInTheSelectedBranch() {
        var shared = Shape.ofDimensions(new DynamicDimension("shared_extent"));
        var left = port("left", DataType.FLOAT32, shared);
        var right = port("right", DataType.FLOAT32, shared);
        var predicate = port("predicate", DataType.BOOL, Shape.scalar());
        var add = StructuredOps.kernel(List.of(left, right), List.of("added"),
                args -> List.of(args.getFirst().add(args.getLast()).sum()));
        var identity = StructuredOps.kernel(List.of(left), List.of("original"), args -> List.of(args.getFirst().sum()));
        var branch = StructuredOps.conditional(predicate,
                new StructuredGraph.Block(List.of(), List.of(add), add.outputs()),
                new StructuredGraph.Block(List.of(), List.of(identity), identity.outputs()), List.of("loss"));
        var formals = List.of(left, right, predicate);
        var row = StructuredAdjoints.denseRow(new StructuredGraph.Block(formals, List.of(branch), branch.outputs()),
                formals.stream().map(Port::name).toList()).orElseThrow();
        var leftPoint = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("left_extent")));
        var rightPoint = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("right_extent")));
        var bool = ((ValueType.Tensor) predicate.type()).descriptor();
        var bound = row.bind(List.of(leftPoint, rightPoint, bool));
        var one = HostValue.floats(Shape.of(1), 2);
        var pair = HostValue.floats(Shape.of(2), 3, 5);
        var no = HostValue.copyOf(bool, new byte[]{0});
        var yes = HostValue.copyOf(bool, new byte[]{1});
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var function = Execution.on(runtime).function(bound.outputs()).inputs(bound.formals()).compilePolymorphic()) {
            floats(function.run(List.of(one, pair, no)).getFirst(), Shape.scalar(), 2);
            floats(function.run(List.of(pair, pair, yes)).getFirst(), Shape.scalar(), 16);
            assertThrows(IllegalArgumentException.class, () -> function.run(List.of(one, pair, yes)));
        }
    }

    @Test void denseRowRebindsAReshapeExtentDerivedFromTheInput() {
        var extent = new DynamicDimension("source_extent");
        var input = port("input", DataType.FLOAT32, Shape.ofDimensions(extent, new StaticDimension(2)));
        var column = StructuredOps.kernel(List.of(input), List.of("column"),
                args -> List.of(args.getFirst().reshape(
                        Shape.ofDimensions(DimensionExpressions.multiply(extent, 2), new StaticDimension(1)))));
        var row = StructuredAdjoints.denseRow(new StructuredGraph.Block(List.of(input), List.of(column), column.outputs()),
                List.of(input.name())).orElseThrow();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var point : List.of(HostValue.floats(Shape.of(1, 2), 5, 7), HostValue.floats(Shape.of(2, 2), 2, 3, 5, 7))) {
                var bound = row.bind(List.of(point.descriptor()));
                try (var function = Execution.on(runtime).function(bound.outputs()).inputs(bound.formals()).compilePolymorphic()) {
                    var values = point.toFloatArray();
                    floats(function.run(List.of(point)).getFirst(), Shape.of(values.length, 1), values);
                }
            }
        }
    }

    @Test void denseRowKeepsAnIndependentOutputExtentInTheSelectedBranch() {
        var input = port("input", DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("source_size")));
        var predicate = port("predicate", DataType.BOOL, Shape.scalar());
        var copy = StructuredOps.kernel(List.of(input), List.of("checked"), args -> List.of(args.getFirst().neg()));
        var checked = new Kernel(copy.inputs(), List.of(port("checked", DataType.FLOAT32, Shape.of(2))),
                copy.graph(), copy.dimensions(), copy.stateNames());
        var yes = StructuredOps.kernel(List.of(input), List.of("yes"), args -> List.of(args.getFirst().sum()));
        var no = StructuredOps.kernel(List.of(input), List.of("no"), args -> List.of(args.getFirst().sum().neg()));
        var branch = StructuredOps.conditional(predicate,
                new StructuredGraph.Block(List.of(), List.of(checked, yes), yes.outputs()),
                new StructuredGraph.Block(List.of(), List.of(no), no.outputs()), List.of("loss"));
        var row = StructuredAdjoints.denseRow(new StructuredGraph.Block(List.of(input, predicate), List.of(branch), branch.outputs()),
                List.of(input.name(), predicate.name())).orElseThrow();
        var bool = ((ValueType.Tensor) predicate.type()).descriptor();
        var bound = row.bind(List.of(((ValueType.Tensor) input.type()).descriptor(), bool));
        var active = HostValue.copyOf(bool, new byte[]{1});
        var inactive = HostValue.copyOf(bool, new byte[]{0});
        var pair = HostValue.floats(Shape.of(2), 3, 5);
        var single = HostValue.floats(Shape.of(1), 2);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var function = Execution.on(runtime).function(bound.outputs()).inputs(bound.formals()).compilePolymorphic()) {
            floats(function.run(List.of(pair, active)).getFirst(), Shape.scalar(), 8);
            floats(function.run(List.of(single, inactive)).getFirst(), Shape.scalar(), -2);
            assertThrows(IllegalArgumentException.class, () -> function.run(List.of(single, active)));
        }
    }

    @Test void denseRowPreservesAConstraintOnAnUnpublishedRuntimeExtent() {
        var input = port("input", DataType.FLOAT32, Shape.of(3));
        var end = port("end", DataType.INT64, Shape.of(1));
        var choose = port("choose", DataType.BOOL, Shape.scalar());
        var kernel = StructuredOps.kernel(List.of(input, end), List.of("value", "validation"), args -> {
            var source = args.getFirst();
            var zero = Tensor.full(Shape.of(1), ScalarValue.int64(0));
            return List.of(source.sum(), RuntimeShapeOps.slice(source, zero, args.getLast(), null, null));
        });
        var graph = kernel.graph();
        var extent = ((ValueType.Tensor) kernel.outputs().getLast().type()).descriptor().shape().dimension(0);
        var checked = new Kernel(kernel.inputs(), List.of(kernel.outputs().getFirst()),
                new StatefulGraph(graph.graph(), graph.schema(), graph.bindings(), 1), Map.of(extent, 2L), kernel.stateNames());
        var negated = StructuredOps.kernel(List.of(input), List.of("negative"), args -> List.of(args.getFirst().sum().neg()));
        var branch = StructuredOps.conditional(choose,
                new StructuredGraph.Block(List.of(), List.of(checked), checked.outputs()),
                new StructuredGraph.Block(List.of(), List.of(negated), negated.outputs()), List.of("result"));
        var inputs = List.of(input, end, choose);
        var bound = StructuredAdjoints.denseRow(new StructuredGraph.Block(inputs, List.of(branch), branch.outputs()),
                inputs.stream().map(Port::name).toList()).orElseThrow()
                .bind(inputs.stream().map(port -> ((ValueType.Tensor) port.type()).descriptor()).toList());
        var value = HostValue.floats(Shape.of(3), 2, 3, 5);
        var bool = ((ValueType.Tensor) choose.type()).descriptor();
        var active = HostValue.copyOf(bool, new byte[]{1});
        var inactive = HostValue.copyOf(bool, new byte[]{0});
        var valid = HostValue.longs(Shape.of(1), 2);
        var invalid = HostValue.longs(Shape.of(1), 1);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var function = Execution.on(runtime).function(bound.outputs()).inputs(bound.formals()).compilePolymorphic()) {
            floats(function.run(List.of(value, valid, active)).getFirst(), Shape.scalar(), 10);
            floats(function.run(List.of(value, invalid, inactive)).getFirst(), Shape.scalar(), -10);
            assertThrows(IllegalArgumentException.class, () -> function.run(List.of(value, invalid, active)));
        }
    }

    @Test void differentiatesATypedRaggedLoopWithItsExecutedDropoutMasks() {
        var limit = port("limit", DataType.INT64, Shape.scalar());
        var member = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()));
        var sequence = new ValueType.Sequence(member);
        var point = new Port("point", sequence);
        var cursor = port("cursor", DataType.INT64, Shape.of(2));
        var iteration = port("iteration", DataType.INT64, Shape.scalar());
        var active = port("active", DataType.BOOL, Shape.scalar());
        var history = new Port("history", sequence);
        var rng = port("rng", DataType.INT64, Shape.of(2));
        var item = StructuredOps.sequenceAt("item", point, iteration);
        var dropout = StructuredOps.kernel(List.of(item.outputs().getFirst(), rng), List.of("dropped", "next"), args -> {
            var draw = GraphRngState.fromTensor(args.getLast()).dropout(args.getFirst(), .5);
            return List.of(draw.output(), draw.nextState().tensor());
        });
        var append = StructuredOps.sequenceInsert("appended", history, dropout.outputs().getFirst(), Optional.empty());
        var body = new StructuredGraph.Block(List.of(iteration, active, history, rng), List.of(item, dropout, append),
                List.of(active, append.outputs().getFirst(), dropout.outputs().getLast()));
        var empty = StructuredOps.sequenceEmpty("empty", member);
        var controls = StructuredOps.kernel(List.of(), List.of("enter", "lastIndex"),
                ignored -> List.of(Tensor.scalar(ScalarValue.bool(true)), index(-1)));
        var loop = StructuredOps.loop(Optional.of(limit), Optional.of(controls.outputs().getFirst()),
                List.of(empty.outputs().getFirst(), cursor), body, List.of("processed", "successor"));
        var selected = StructuredOps.sequenceAt("selected", loop.outputs().getFirst(), controls.outputs().getLast());
        var loss = StructuredOps.kernel(selected.outputs(), List.of("loss"), args -> List.of(args.getFirst().sum()));
        var primal = StructuredOps.region(List.of(limit, point, cursor), List.of(),
                List.of(empty, controls, loop, selected, loss), loss.outputs());
        var names = new AtomicInteger();
        var adjoint = StructuredAdjoints.sequenceJacobianAt(primal, List.of(1), List.of("gradient"),
                () -> "temporary_" + names.getAndIncrement());
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(adjoint, schema)), StateSnapshot.of(schema, Map.of()));
        var values = SequenceValue.of(member, List.of(HostValue.floats(Shape.of(2), 2, 5),
                HostValue.floats(Shape.of(1, 3), 7, 11, 13)));
        // SplitMix with key zero and counter -1: keep lanes [0,1] then [0,0,1] at ratio .5.
        var start = HostValue.longs(Shape.of(2), 0, -1);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var first = ((SequenceValue) session.runValues(List.of(HostValue.longs(Shape.scalar(), 1), values, start))
                    .getFirst()).elements();
            floats(first.getFirst(), Shape.of(2), 0, 2);
            floats(first.getLast(), Shape.of(1, 3), 0, 0, 0);
            var second = ((SequenceValue) session.runValues(List.of(HostValue.longs(Shape.scalar(), 2), values, start))
                    .getFirst()).elements();
            floats(second.getFirst(), Shape.of(2), 0, 0);
            floats(second.getLast(), Shape.of(1, 3), 0, 0, 2);
        }
    }

    @Test void typedJacobianUsesOptionalPresenceWithoutUnwrappingTheAbsentBranch() {
        var member = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()));
        var rows = new ValueType.Sequence(member);
        var point = new Port("point", rows);
        var weights = new Port("weights", new ValueType.OptionalValue(rows));
        var present = StructuredOps.hasElement("present", Optional.of(weights));
        var zero = StructuredOps.kernel(List.of(), List.of("zero"), ignored -> List.of(index(0)));
        var at = zero.outputs().getFirst();
        var x = StructuredOps.sequenceAt("x", point, at);
        var sum = StructuredOps.kernel(x.outputs(), List.of("sum"), args -> List.of(args.getFirst().sum()));
        var total = sum.outputs().getFirst();
        var unwrap = StructuredOps.getElement("coefficients", weights);
        var first = StructuredOps.sequenceAt("coefficient", unwrap.outputs().getFirst(), at);
        var product = StructuredOps.kernel(List.of(total, first.outputs().getFirst()), List.of("product"),
                args -> List.of(args.getFirst().mul(args.getLast()).sum()));
        var loss = StructuredOps.conditional(present.outputs().getFirst(),
                new StructuredGraph.Block(List.of(), List.of(unwrap, first, product), product.outputs()),
                new StructuredGraph.Block(List.of(), List.of(), sum.outputs()), List.of("loss"));
        var primal = StructuredOps.region(List.of(weights, point), List.of(), List.of(present, zero, x, sum, loss), loss.outputs());
        var names = new AtomicInteger();
        var adjoint = StructuredAdjoints.sequenceJacobianAt(primal, List.of(1), List.of("gradient"),
                () -> "temporary_" + names.getAndIncrement());
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(adjoint, schema)), StateSnapshot.of(schema, Map.of()));
        var values = SequenceValue.of(member, List.of(HostValue.floats(Shape.of(2), 2, -1)));
        var multiplier = OptionalValue.of(rows, SequenceValue.of(member, List.of(HostValue.floats(Shape.scalar(), 3))));
        var empty = OptionalValue.of(rows, SequenceValue.of(member, List.of()));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var absent = (SequenceValue) session.runValues(List.of(OptionalValue.empty(rows), values)).getFirst();
            floats(absent.elements().getFirst(), Shape.of(2), 1, 1);
            var scaled = (SequenceValue) session.runValues(List.of(multiplier, values)).getFirst();
            floats(scaled.elements().getFirst(), Shape.of(2), 3, 3);
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(empty, values)), backend);
        }
    }

    @Test void typedJacobianUsesOnlyTheSelectedFixedHostBranchAtTheReplacementPoint() {
        var scalar = Shape.scalar();
        var x = port("x", DataType.FLOAT32, scalar);
        var choose = port("choose", DataType.BOOL, scalar);
        var word = new Port("word", new ValueType.Text(scalar));
        var wanted = new StructuredGraph.ValueConstant(new Port("wanted", word.type()), List.of("chosen"), List.of());
        var choice = StructuredOps.conditional(choose,
                new StructuredGraph.Block(List.of(), List.of(), List.of(word)),
                new StructuredGraph.Block(List.of(), List.of(), wanted.outputs()), List.of("selected"));
        var equal = TextOps.equal(choice.outputs().getFirst(), wanted.output(), "matches");
        var loss = StructuredOps.kernel(List.of(x, equal.outputs().getFirst()), List.of("loss"), args -> {
            var input = args.getFirst();
            return List.of(input.mul(input).mul(args.getLast().cast(DataType.FLOAT32)));
        });
        var objective = StructuredOps.region(List.of(x, choose, word), List.of(), List.of(wanted, choice, equal, loss), loss.outputs());
        var point = List.of(port("new_x", DataType.FLOAT32, scalar), port("new_choice", DataType.BOOL, scalar),
                new Port("new_word", word.type()));
        var names = new AtomicInteger();
        var jacobian = StructuredAdjoints.jacobianAt(objective, point, List.of(0), List.of("derivative"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(jacobian, schema)), StateSnapshot.of(schema, Map.of()));
        var value = HostValue.floats(scalar, 5);
        var other = StringTensorValue.of(scalar, List.of("other"));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            floats(session.runValues(List.of(value, HostValue.copyOf(((ValueType.Tensor) choose.type()).descriptor(), new byte[]{1}), other))
                    .getFirst(), scalar, 0);
            floats(session.runValues(List.of(value, HostValue.copyOf(((ValueType.Tensor) choose.type()).descriptor(), new byte[]{0}), other))
                    .getFirst(), scalar, 10);
        }
    }

    @Test void typedJacobianReplacesAnIfPublicationWithoutDroppingItsSelectedSibling() {
        var scalar = Shape.scalar();
        var x = port("x", DataType.FLOAT32, scalar);
        var choose = port("choose", DataType.BOOL, scalar);
        var omitted = port("omitted", DataType.FLOAT32, scalar);
        // The inner name is local; it is not the publication being replaced.
        var square = StructuredOps.kernel(List.of(x), List.of("cut"), args -> List.of(args.getFirst().mul(args.getFirst())));
        var triple = StructuredOps.kernel(List.of(x), List.of("triple"), args -> List.of(args.getFirst().mul(ScalarValue.float32(3))));
        var choice = StructuredOps.conditional(choose,
                new StructuredGraph.Block(List.of(), List.of(square), List.of(omitted, square.outputs().getFirst())),
                new StructuredGraph.Block(List.of(), List.of(triple), List.of(omitted, triple.outputs().getFirst())),
                List.of("cut", "sibling"));
        var loss = StructuredOps.kernel(choice.outputs(), List.of("loss"), args -> List.of(args.getFirst().mul(args.getLast())));
        var objective = new StructuredGraph.Block(List.of(x, choose, choice.outputs().getFirst()), List.of(choice, loss), loss.outputs());
        var point = List.of(port("new_x", DataType.FLOAT32, scalar), port("new_choice", DataType.BOOL, scalar),
                port("new_cut", DataType.FLOAT32, scalar));
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.jacobianAt(objective, point, List.of(0, 2), List.of("dx", "dcut"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(derivative, schema)), StateSnapshot.of(schema, Map.of()));
        var value = HostValue.floats(scalar, 2);
        var predicate = ((ValueType.Tensor) choose.type()).descriptor();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var yes = session.runValues(List.of(value, HostValue.copyOf(predicate, new byte[]{1}), HostValue.floats(scalar, 7)));
            floats(yes.getFirst(), scalar, 28);
            floats(yes.getLast(), scalar, 4);
            var no = session.runValues(List.of(value, HostValue.copyOf(predicate, new byte[]{0}), HostValue.floats(scalar, 11)));
            floats(no.getFirst(), scalar, 33);
            floats(no.getLast(), scalar, 6);
        }
    }

    @Test void typedJacobianRetainsTwoAliasedSiblingsAfterCuttingAThirdPublication() {
        var scalar = Shape.scalar();
        var x = port("x", DataType.FLOAT32, scalar);
        var values = StructuredOps.kernel(List.of(x), List.of("cut", "spare", "a", "b"), args -> {
            var input = args.getFirst();
            var cut = input.add(ScalarValue.float32(1));
            var sibling = cut.mul(input);
            return List.of(cut, cut, sibling, sibling);
        });
        var publications = values.graph().graph().forwardOutputs();
        assertEquals(publications.get(0), publications.get(1));
        assertEquals(publications.get(2), publications.get(3));
        assertEquals(List.of(publications.get(0), publications.get(2)), values.graph().graph().graph().outputs());
        var loss = StructuredOps.kernel(values.outputs().subList(1, 4), List.of("loss"),
                args -> List.of(args.get(0).add(args.get(1)).add(args.get(2))));
        var objective = new StructuredGraph.Block(List.of(x, values.outputs().getFirst()), List.of(values, loss), loss.outputs());
        var point = List.of(x, port("replacement", DataType.FLOAT32, scalar));
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.jacobianAt(objective, point, List.of(0, 1), List.of("dx", "dcut"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(derivative, schema)), StateSnapshot.of(schema, Map.of()));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var gradient = session.runValues(List.of(HostValue.floats(scalar, 2), HostValue.floats(scalar, 7)));
            floats(gradient.get(0), scalar, 15);
            floats(gradient.get(1), scalar, 4);
        }
    }

    @Test void typedJacobianReplacesOnlyTheNamedAliasOfOnePhysicalResult() {
        var scalar = Shape.scalar();
        var x = port("x", DataType.FLOAT32, scalar);
        var square = StructuredOps.kernel(List.of(x), List.of("a", "b"), args -> {
            var value = args.getFirst().mul(args.getFirst());
            return List.of(value, value);
        });
        var loss = StructuredOps.kernel(square.outputs(), List.of("loss"), args -> List.of(args.getFirst().mul(args.getLast())));
        var objective = new StructuredGraph.Block(List.of(x, square.outputs().getLast()), List.of(square, loss), loss.outputs());
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.jacobianAt(objective, List.of(x, port("replacement", DataType.FLOAT32, scalar)),
                List.of(0, 1), List.of("dx", "db"), () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(derivative, schema)), StateSnapshot.of(schema, Map.of()));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var gradient = session.runValues(List.of(HostValue.floats(scalar, 2), HostValue.floats(scalar, 7)));
            floats(gradient.get(0), scalar, 28);
            floats(gradient.get(1), scalar, 4);
        }
    }

    @Test void typedJacobianKeepsSequenceMapRowAgreementAfterReplacingOneColumn() {
        var scalar = Shape.scalar();
        var gain = port("gain", DataType.FLOAT32, scalar);
        var item = port("item", DataType.FLOAT32, scalar);
        var other = port("other", DataType.FLOAT32, scalar);
        var sequence = new ValueType.Sequence(item.type());
        var rows = new Port("rows", sequence);
        var checks = new Port("checks", sequence);
        var scaled = StructuredOps.kernel(List.of(item, gain), List.of("scaled"), args -> List.of(args.getFirst().mul(args.getLast())));
        var row = new StructuredGraph.Block(List.of(item, other), List.of(scaled), List.of(other, scaled.outputs().getFirst()));
        var map = StructuredOps.sequenceMap(List.of(rows, checks), row, List.of("cut", "sibling"));
        var zero = StructuredOps.kernel(List.of(), List.of("zero"), ignored -> List.of(index(0)));
        var cut = StructuredOps.sequenceAt("first_cut", map.outputs().getFirst(), zero.outputs().getFirst());
        var sibling = StructuredOps.sequenceAt("first_sibling", map.outputs().getLast(), zero.outputs().getFirst());
        var loss = StructuredOps.kernel(List.of(cut.outputs().getFirst(), sibling.outputs().getFirst()), List.of("loss"),
                args -> List.of(args.getFirst().mul(args.getLast())));
        var objective = new StructuredGraph.Block(List.of(gain, rows, checks, map.outputs().getFirst()),
                List.of(map, zero, cut, sibling, loss), loss.outputs());
        var point = List.of(gain, rows, checks, new Port("new_cut", sequence));
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.jacobianAt(objective, point, List.of(0), List.of("dgain"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(derivative, schema)), StateSnapshot.of(schema, Map.of()));
        var value = HostValue.floats(scalar, 5);
        var first = HostValue.floats(scalar, 2);
        var inputs = SequenceValue.of(item.type(), List.of(first, value));
        var replacement = SequenceValue.of(item.type(), List.of(HostValue.floats(scalar, 7)));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            floats(session.runValues(List.of(value, inputs, inputs, replacement)).getFirst(), scalar, 14);
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(value, inputs, replacement, replacement)), backend);
        }
    }

    @Test void typedJacobianReplacesAnIndependentLoopCarryWithoutLosingHistory() {
        var scalar = Shape.scalar();
        var x = port("x", DataType.FLOAT32, scalar);
        var limit = port("limit", DataType.INT64, scalar);
        var discarded = port("discarded", DataType.FLOAT32, scalar);
        var iteration = port("iteration", DataType.INT64, scalar);
        var active = port("active", DataType.BOOL, scalar);
        var carry = port("carry", DataType.FLOAT32, scalar);
        var extra = port("extra", DataType.FLOAT32, scalar);
        var next = StructuredOps.kernel(List.of(carry, x), List.of("next"), args -> List.of(args.getFirst().mul(args.getLast())));
        var item = next.outputs().getFirst();
        var body = new StructuredGraph.Block(List.of(iteration, active, carry, extra), List.of(next), List.of(active, item, extra, item));
        var loop = StructuredOps.loop(Optional.of(limit), Optional.empty(), List.of(x, discarded), body,
                List.of("final_carry", "cut", "history"));
        var cut = loop.outputs().get(1);
        var loss = StructuredOps.kernel(List.of(cut, loop.outputs().getLast()), List.of("loss"),
                args -> List.of(args.getFirst().mul(args.getLast().sum())));
        var objective = new StructuredGraph.Block(List.of(x, limit, cut), List.of(loop, loss), loss.outputs());
        var point = List.of(x, limit, port("new_cut", DataType.FLOAT32, scalar));
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.jacobianAt(objective, point, List.of(0, 2), List.of("dx", "dcut"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(derivative, schema)), StateSnapshot.of(schema, Map.of()));
        var keptCut = loop.outputs().getFirst();
        var keptLoss = StructuredOps.kernel(List.of(keptCut, loop.outputs().getLast()), List.of("loss"),
                args -> List.of(args.getFirst().mul(args.getLast().sum())));
        var keptObjective = new StructuredGraph.Block(List.of(x, limit, keptCut), List.of(loop, keptLoss), keptLoss.outputs());
        var kept = StructuredAdjoints.jacobianAt(keptObjective, point, List.of(0, 2), List.of("dx", "dcut"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var keptModel = new ModelArtifact(ModelProgram.structured(new StructuredGraph(kept, schema)), StateSnapshot.of(schema, Map.of()));
        var value = HostValue.floats(scalar, 2);
        var replacement = HostValue.floats(scalar, 7);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var zero = session.runValues(List.of(value, HostValue.longs(scalar, 0), replacement));
            floats(zero.getFirst(), scalar, 0);
            floats(zero.getLast(), scalar, 0);
            var two = session.runValues(List.of(value, HostValue.longs(scalar, 2), replacement));
            floats(two.getFirst(), scalar, 112);
            floats(two.getLast(), scalar, 12);
            try (var keptSession = Execution.on(runtime).load(keptModel).polymorphic().compileInference()) {
                var result = keptSession.runValues(List.of(value, HostValue.longs(scalar, 2), replacement));
                floats(result.getFirst(), scalar, 112);
                floats(result.getLast(), scalar, 12);
            }
        }
    }

    @Test void typedJacobianReplacesOneScanHistoryWithoutChangingTheOtherDirection() {
        var scalar = Shape.scalar();
        var vector = Shape.of(2);
        var x = port("x", DataType.FLOAT32, scalar);
        var samples = port("samples", DataType.FLOAT32, vector);
        var carry = port("carry", DataType.FLOAT32, scalar);
        var sample = port("sample", DataType.FLOAT32, scalar);
        var next = StructuredOps.kernel(List.of(carry, sample), List.of("next"), args -> List.of(args.getFirst().mul(args.getLast())));
        var item = next.outputs().getFirst();
        var row = new StructuredGraph.Block(List.of(carry, sample), List.of(next), List.of(item, sample, item));
        var scan = StructuredOps.scan(Optional.empty(), false, List.of(x, samples), List.of(0), List.of(false),
                List.of(0, 0), List.of(false, true), row, List.of("last", "cut", "history"));
        var cut = scan.outputs().get(1);
        var loss = StructuredOps.kernel(List.of(cut, scan.outputs().getLast()), List.of("loss"),
                args -> List.of(args.getFirst().sum().mul(args.getLast().select(0, 0))));
        var objective = new StructuredGraph.Block(List.of(x, samples, cut), List.of(scan, loss), loss.outputs());
        var point = List.of(x, samples, port("new_cut", DataType.FLOAT32, vector));
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.jacobianAt(objective, point, List.of(0, 2), List.of("dx", "dcut"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(derivative, schema)), StateSnapshot.of(schema, Map.of()));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var actual = session.runValues(List.of(HostValue.floats(scalar, 5), HostValue.floats(vector, 1, 2), HostValue.floats(vector, 3, 4)));
            floats(actual.getFirst(), scalar, 14);
            floats(actual.getLast(), vector, 10, 10);
        }
    }

    @Test void typedJacobianReplacesBatchedScanCarryWithoutChangingTheVisitedPrefix() {
        var scalar = Shape.scalar();
        var rows = Shape.of(2);
        var matrix = Shape.of(2, 3);
        var x = port("x", DataType.FLOAT32, rows);
        var input = port("input", DataType.FLOAT32, matrix);
        var lengths = port("lengths", DataType.INT64, rows);
        var carry = port("carry", DataType.FLOAT32, scalar);
        var sample = port("sample", DataType.FLOAT32, scalar);
        var next = StructuredOps.kernel(List.of(carry, sample), List.of("updated"), args ->
                List.of(args.getFirst().mul(args.getLast())));
        var updated = next.outputs().getFirst();
        var row = new StructuredGraph.Block(List.of(carry, sample), List.of(next), List.of(updated, updated));
        var scan = StructuredOps.scan(Optional.of(lengths), true, List.of(x, input), List.of(1), List.of(true),
                List.of(1), List.of(false), row, List.of("final", "history"));
        var cut = scan.outputs().getFirst();
        var loss = StructuredOps.kernel(scan.outputs(), List.of("loss"), args ->
                List.of(args.getFirst().sum().mul(args.getLast().sum())));
        var objective = new StructuredGraph.Block(List.of(x, input, lengths, cut), List.of(scan, loss), loss.outputs());
        var point = List.of(x, input, lengths, port("replacement", DataType.FLOAT32, rows));
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.jacobianAt(objective, point, List.of(0, 3), List.of("dx", "d_final"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(derivative, schema)), StateSnapshot.of(schema, Map.of()));
        var data = HostValue.floats(matrix, 2, 3, Float.NaN, Float.NaN, Float.NaN, Float.NaN);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var result = session.runValues(List.of(HostValue.floats(rows, 1, 2), data, HostValue.longs(rows, 2, 0),
                    HostValue.floats(rows, 4, 5)));
            floats(result.getFirst(), rows, 81, 0);
            floats(result.getLast(), rows, 9, 9);
        }
    }

    @Test void typedJacobianRebindsOnlyTheSelectedHostBranchAtADifferentRank() {
        var scalar = Shape.scalar();
        var x = port("x", DataType.FLOAT32, scalar);
        var choose = port("choose", DataType.INT64, scalar);
        var predicate = StructuredOps.kernel(List.of(choose), List.of("positive"),
                args -> List.of(args.getFirst().greaterThan(Tensor.scalar(ScalarValue.int64(0)))));
        var all = new Port("words", new ValueType.Text(Shape.unranked()));
        var indices = port("indices", DataType.INT64, Shape.of(2));
        var fallback = new StructuredGraph.ValueConstant(new Port("fallback", new ValueType.Text(scalar)), List.of("one"), List.of());
        var gather = ValueLayoutOps.gather(all, indices, 0, "picked");
        var choice = StructuredOps.conditional(predicate.outputs().getFirst(),
                new StructuredGraph.Block(List.of(), List.of(gather), gather.outputs()),
                new StructuredGraph.Block(List.of(), List.of(fallback), fallback.outputs()), List.of("selected"));
        var count = ValueLayoutOps.size(choice.outputs().getFirst(), "count");
        var loss = StructuredOps.kernel(List.of(x, count.outputs().getFirst()), List.of("loss"), args -> {
            var value = args.getFirst();
            return List.of(value.mul(value).mul(args.getLast().cast(DataType.FLOAT32)));
        });
        var objective = StructuredOps.region(List.of(x, choose, all, indices), List.of(),
                List.of(predicate, choice, count, loss), loss.outputs());
        var point = List.of(port("new_x", DataType.FLOAT32, scalar), port("new_choice", DataType.INT64, scalar),
                new Port("new_words", new ValueType.Text(Shape.of(3, 2))), indices);
        var names = new AtomicInteger();
        var jacobian = StructuredAdjoints.jacobianAt(objective, point, List.of(0), List.of("derivative"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(jacobian, schema)), StateSnapshot.of(schema, Map.of()));
        var value = HostValue.floats(scalar, 5);
        var words = StringTensorValue.of(Shape.of(3, 2), List.of("a", "b", "c", "d", "e", "f"));
        var on = HostValue.longs(scalar, 2);
        var off = HostValue.longs(scalar, -1);
        var within = HostValue.longs(Shape.of(2), -1, 0);
        var outside = HostValue.longs(Shape.of(2), 3, 0);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            floats(session.runValues(List.of(value, on, words, within)).getFirst(), scalar, 40);
            floats(session.runValues(List.of(value, off, words, outside)).getFirst(), scalar, 10);
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(value, on, words, outside)), backend);
        }
    }

    @Test void typedJacobianDoesNotEvaluateAnUnselectedInsertedMemberOfARuntimeSplit() {
        var variable = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()));
        var data = port("data", DataType.FLOAT32, variable);
        var inserted = port("inserted", DataType.FLOAT32, Shape.of(1));
        var widths = port("widths", DataType.INT64, Shape.of(2));
        var position = port("position", DataType.INT64, Shape.scalar());
        var selected = port("selected", DataType.INT64, Shape.scalar());
        var chunks = StructuredOps.split("chunks", data, Optional.of(widths), 0, true);
        var singular = StructuredOps.kernel(List.of(inserted), List.of("singular"), args -> List.of(args.getFirst().sqrt()));
        var edit = StructuredOps.sequenceInsert("edited", chunks.outputs().getFirst(), singular.outputs().getFirst(), Optional.of(position));
        var index = StructuredOps.kernel(List.of(selected), List.of("index"), args -> List.of(args.getFirst().add(ScalarValue.int64(1))));
        var at = StructuredOps.sequenceAt("row", edit.outputs().getFirst(), index.outputs().getFirst());
        var loss = StructuredOps.kernel(at.outputs(), List.of("loss"), args -> List.of(args.getFirst().mul(args.getFirst()).sum()));
        var objective = StructuredOps.region(List.of(data, inserted, widths, position, selected), List.of(),
                List.of(chunks, singular, edit, index, at, loss), loss.outputs());
        var names = new AtomicInteger();
        var jacobian = StructuredAdjoints.jacobianAt(objective, objective.inputs(), List.of(0, 1),
                List.of("d_data", "d_inserted"), () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(jacobian, schema)), StateSnapshot.of(schema, Map.of()));
        var values = HostValue.floats(Shape.of(3), 2, 5, 7);
        var parts = HostValue.longs(Shape.of(2), 1, 2);
        var insertAt = HostValue.longs(Shape.scalar(), 1);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var original = session.runValues(List.of(values, HostValue.floats(Shape.of(1), -4), parts, insertAt,
                    HostValue.longs(Shape.scalar(), -2)));
            floats(original.getFirst(), Shape.of(3), 0, 10, 14);
            floats(original.getLast(), Shape.of(1), 0);
            var replacement = session.runValues(List.of(values, HostValue.floats(Shape.of(1), 4), parts, insertAt,
                    HostValue.longs(Shape.scalar(), 0)));
            floats(replacement.getFirst(), Shape.of(3), 0, 0, 0);
            floats(replacement.getLast(), Shape.of(1), 1);
        }
    }

    @Test void typedJacobianSelectsAnEditedConditionalSequenceMemberLazily() {
        var scalar = Shape.scalar();
        var x = port("x", DataType.FLOAT32, scalar);
        var choose = port("choose", DataType.INT64, scalar);
        var index = port("index", DataType.INT64, scalar);
        var predicate = StructuredOps.kernel(List.of(choose), List.of("positive"),
                args -> List.of(args.getFirst().greaterThan(Tensor.scalar(ScalarValue.int64(0)))));
        var arms = List.of(3, 7).stream().map(scale -> {
            var scaled = StructuredOps.kernel(List.of(x), List.of("scaled"),
                    args -> List.of(args.getFirst().mul(ScalarValue.float32(scale))));
            var unused = StructuredOps.kernel(List.of(x), List.of("unused"), args -> List.of(args.getFirst().sqrt()));
            var live = scaled.outputs().getFirst();
            var dead = unused.outputs().getFirst();
            var members = StructuredOps.sequence("members", scale == 3 ? List.of(dead, dead, live) : List.of(dead, live));
            return new StructuredGraph.Block(List.of(), List.of(scaled, unused, members), members.outputs());
        }).toList();
        var base = StructuredOps.conditional(predicate.outputs().getFirst(), arms.getFirst(), arms.getLast(), List.of("base"));
        var zero = StructuredOps.kernel(List.of(), List.of("zero"), args -> List.of(Tensor.scalar(ScalarValue.int64(0))));
        var erased = StructuredOps.sequenceErase("erased", base.outputs().getFirst(), Optional.of(zero.outputs().getFirst()));
        var root = StructuredOps.kernel(List.of(x), List.of("root"), args -> List.of(args.getFirst().sqrt()));
        var edited = StructuredOps.sequenceInsert("edited", erased.outputs().getFirst(), root.outputs().getFirst(), Optional.empty());
        var selected = StructuredOps.sequenceAt("selected", edited.outputs().getFirst(), index);
        var objective = StructuredOps.region(List.of(x, choose, index), List.of(),
                List.of(predicate, base, zero, erased, root, edited, selected), selected.outputs());
        var names = new AtomicInteger();
        var jacobian = StructuredAdjoints.jacobianAt(objective, objective.inputs(), List.of(0),
                List.of("dx"), () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(jacobian, schema)), StateSnapshot.of(schema, Map.of()));
        var on = HostValue.longs(scalar, 1);
        var off = HostValue.longs(scalar, 0);
        var original = HostValue.longs(scalar, -2);
        var inserted = HostValue.longs(scalar, -1);
        var atZero = HostValue.floats(scalar, 0);
        var atFour = HostValue.floats(scalar, 4);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            floats(session.runValues(List.of(atZero, on, original)).getFirst(), scalar, 3);
            floats(session.runValues(List.of(atZero, off, original)).getFirst(), scalar, 7);
            floats(session.runValues(List.of(atFour, on, inserted)).getFirst(), scalar, .25f);
            floats(session.runValues(List.of(atFour, off, inserted)).getFirst(), scalar, .25f);
            var longerOnly = HostValue.longs(scalar, 2);
            floats(session.runValues(List.of(atFour, on, longerOnly)).getFirst(), scalar, .25f);
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(atFour, off, longerOnly)), backend);
        }
    }

    @Test void typedJacobianSelectsAnEditedConditionalMapMemberWithoutRunningOtherRows() {
        var scalar = Shape.scalar();
        var x = port("x", DataType.FLOAT32, scalar);
        var choose = port("choose", DataType.INT64, scalar);
        var position = port("position", DataType.INT64, scalar);
        var codes = port("codes", DataType.INT64, Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())));
        var weights = port("weights", DataType.FLOAT32, Shape.of(2));
        var code = port("code", DataType.INT64, scalar);
        var unused = port("unused", DataType.INT64, scalar);
        var checks = new Port("checks", new ValueType.Sequence(unused.type()));
        var predicate = StructuredOps.kernel(List.of(choose), List.of("positive"), args ->
                List.of(args.getFirst().greaterThan(index(0))));
        var split = StructuredOps.split("rows", codes, Optional.empty(), 0, false);
        var weighted = StructuredOps.kernel(List.of(x, code, weights), List.of("weighted"), args ->
                List.of(args.getFirst().mul(args.getLast().gather(args.get(1), 0))));
        var row = new StructuredGraph.Block(List.of(code, unused), List.of(weighted), weighted.outputs());
        var map = StructuredOps.sequenceMap(List.of(split.outputs().getFirst(), checks), row, List.of("mapped"));
        var fallbackValue = StructuredOps.kernel(List.of(x), List.of("fallback_value"), args ->
                List.of(args.getFirst().mul(ScalarValue.float32(3))));
        var fallback = StructuredOps.sequence("fallback", fallbackValue.outputs());
        var base = StructuredOps.conditional(predicate.outputs().getFirst(),
                new StructuredGraph.Block(List.of(), List.of(split, map), map.outputs()),
                new StructuredGraph.Block(List.of(), List.of(fallbackValue, fallback), fallback.outputs()), List.of("base"));
        var root = StructuredOps.kernel(List.of(x), List.of("root"), args -> List.of(args.getFirst().sqrt()));
        var edited = StructuredOps.sequenceInsert("edited", base.outputs().getFirst(), root.outputs().getFirst(), Optional.empty());
        var selected = StructuredOps.sequenceAt("selected", edited.outputs().getFirst(), position);
        var objective = StructuredOps.region(List.of(x, choose, position, codes, weights, checks), List.of(),
                List.of(predicate, base, root, edited, selected), selected.outputs());
        var names = new AtomicInteger();
        var jacobian = StructuredAdjoints.jacobianAt(objective, objective.inputs(), List.of(0),
                List.of("dx"), () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(jacobian, schema)), StateSnapshot.of(schema, Map.of()));
        var on = HostValue.longs(scalar, 1);
        var off = HostValue.longs(scalar, 0);
        var original = HostValue.longs(scalar, -2);
        var inserted = HostValue.longs(scalar, -1);
        var atZero = HostValue.floats(scalar, 0);
        var atFour = HostValue.floats(scalar, 4);
        var selectors = HostValue.longs(Shape.of(2), 2, 1); // Only the first map row would index out of bounds.
        var factors = HostValue.floats(Shape.of(2), 3, 7);
        var unchecked = HostValue.longs(scalar, 0);
        var matching = SequenceValue.of(unused.type(), List.of(unchecked, unchecked));
        var mismatch = SequenceValue.of(unused.type(), List.of(unchecked));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            floats(session.runValues(List.of(atZero, on, original, selectors, factors, matching)).getFirst(), scalar, 7);
            floats(session.runValues(List.of(atFour, on, inserted, selectors, factors, matching)).getFirst(), scalar, .25f);
            floats(session.runValues(List.of(atZero, off, original, selectors, factors, mismatch)).getFirst(), scalar, 3);
            assertThrows(IllegalArgumentException.class,
                    () -> session.runValues(List.of(atFour, on, inserted, selectors, factors, mismatch)));
        }
    }

    @Test void typedJacobianUsesTheExactRecordedDropoutMask() {
        var x = port("x", DataType.FLOAT32, Shape.of(3));
        var cursor = port("cursor", DataType.INT64, Shape.of(2));
        var text = new Port("text", new ValueType.Text(Shape.unranked()));
        var count = ValueLayoutOps.size(text, "count");
        var inputs = List.of(text, x, cursor);
        var draw = StructuredOps.kernel(List.of(x, cursor), List.of("sample", "mask", "observation", "next"), args -> {
            var value = RandomOps.dropoutWithMode(args.getFirst(), Tensor.scalar(ScalarValue.float32(.5f)),
                    Tensor.scalar(ScalarValue.bool(true)), GraphRngState.fromTensor(args.getLast()), Optional.empty());
            return List.of(value.output(), value.mask(), value.mask().contiguous(), value.nextState().tensor());
        });
        var loss = StructuredOps.kernel(List.of(draw.outputs().getFirst(), count.outputs().getFirst()), List.of("loss"),
                args -> List.of(args.getFirst().mul(args.getFirst()).sum().mul(args.getLast().cast(DataType.FLOAT32))));
        var observed = List.of(draw.outputs().getFirst(), draw.outputs().get(2));
        var objective = new StructuredGraph.Block(inputs, List.of(count, draw, loss),
                List.of(loss.outputs().getFirst(), observed.getFirst(), observed.getLast()));
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.recordedJacobian(objective, observed, List.of(1), List.of("gradient"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var steps = new java.util.ArrayList<Step>();
        steps.add(draw);
        steps.addAll(derivative.steps());
        var root = StructuredOps.region(inputs, List.of(), steps,
                List.of(derivative.outputs().getFirst(), draw.outputs().get(1), draw.outputs().getLast()));
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        var values = new float[]{2, -3, 5};
        var words = StringTensorValue.of(Shape.of(3), List.of("a", "b", "c"));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            for (long counter : new long[]{-1, 2}) {
                var result = session.runValues(List.of(words, HostValue.floats(Shape.of(3), values), HostValue.longs(Shape.of(2), 0, counter)));
                var mask = ((HostValue) result.get(1)).toByteArray();
                var expected = new float[values.length];
                for (int i = 0; i < values.length; i++) if (mask[i] != 0) expected[i] = 24 * values[i];
                floats(result.getFirst(), Shape.of(3), expected);
                longs(result.getLast(), Shape.of(2), 0, counter + values.length);
            }
        }
    }

    @Test void typedJacobianReadsAStaticConditionalTapeUsingItsCapturedSlots() {
        var choose = port("choose", DataType.BOOL, Shape.scalar());
        var data = port("data", DataType.FLOAT32, Shape.of(3));
        var cursor = port("cursor", DataType.INT64, Shape.of(2));
        var inputs = List.of(choose, data, cursor);
        var x = Tensor.input(DataType.FLOAT32, Shape.of(3));
        var rng = Tensor.input(DataType.INT64, Shape.of(2));
        var draw = RandomOps.dropoutWithMode(x, Tensor.scalar(ScalarValue.float32(.5f)),
                Tensor.scalar(ScalarValue.bool(true)), GraphRngState.fromTensor(rng), Optional.empty());
        var yes = new FunctionBody(List.of(x, rng), List.of(draw.output().mul(draw.output()).sum(), draw.nextState().tensor()));
        var other = Tensor.input(x.descriptor());
        var unchanged = Tensor.input(rng.descriptor());
        var no = FunctionBody.recomputing(List.of(other, unchanged), List.of(other.sum(), unchanged));
        var branches = new StructuredOperation.If(yes, no);
        int maskAt = yes.outputs().size() + yes.retainedValues().indexOf(draw.mask());
        var names = IntStream.range(0, yes.outputs().size() + yes.retainedValues().size())
                .mapToObj(i -> "primal_" + i).toList();
        var forward = StructuredOps.kernel(inputs, names, args -> new TensorProducer(branches, args).outputs());
        var observed = forward.outputs().subList(2, forward.outputs().size());
        var roots = new java.util.ArrayList<>(forward.outputs().subList(0, 1));
        roots.addAll(observed);
        var objective = new StructuredGraph.Block(inputs, List.of(forward), roots);
        var count = new AtomicInteger();
        var gradient = StructuredAdjoints.recordedJacobian(objective, observed, List.of(1), List.of("gradient"),
                () -> "temporary_" + count.getAndIncrement()).orElseThrow();
        var steps = new java.util.ArrayList<Step>();
        steps.add(forward);
        steps.addAll(gradient.steps());
        var root = StructuredOps.region(inputs, List.of(), steps,
                List.of(gradient.outputs().getFirst(), forward.outputs().get(maskAt), forward.outputs().get(1)));
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        var vector = HostValue.floats(Shape.of(3), 2, -3, 5);
        var state = HostValue.longs(Shape.of(2), 0, -1);
        var type = ((ValueType.Tensor) choose.type()).descriptor();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var random = session.runValues(List.of(HostValue.copyOf(type, new byte[]{1}), vector, state));
            var mask = ((HostValue) random.get(1)).toByteArray();
            floats(random.getFirst(), Shape.of(3), 16 * mask[0], -24 * mask[1], 40 * mask[2]);
            longs(random.getLast(), Shape.of(2), 0, 2);
            var skipped = session.runValues(List.of(HostValue.copyOf(type, new byte[]{0}), vector, state));
            floats(skipped.getFirst(), Shape.of(3), 1, 1, 1);
            longs(skipped.getLast(), Shape.of(2), 0, -1);
        }
    }

    @Test void typedJacobianUsesTheRecordedMaskOfARuntimeSelectedSequenceMember() {
        var scalar = Shape.scalar();
        var member = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()));
        var rows = new ValueType.Sequence(member);
        var sequence = new Port("sequence", rows);
        var position = port("position", DataType.INT64, scalar);
        var cursor = port("cursor", DataType.INT64, Shape.of(2));
        var inserted = StructuredOps.kernel(List.of(), List.of("inserted"), args -> List.of(Tensor.scalar(ScalarValue.float32(-1)).sqrt()));
        var zero = StructuredOps.kernel(List.of(), List.of("zero"), args -> List.of(index(0)));
        var edited = StructuredOps.sequenceInsert("edited", sequence, inserted.outputs().getFirst(), Optional.of(zero.outputs().getFirst()));
        var selected = StructuredOps.sequenceAt("selected", edited.outputs().getFirst(), position);
        var draw = StructuredOps.kernel(List.of(selected.outputs().getFirst(), cursor), List.of("value", "mask", "next"), args -> {
            var dropout = RandomOps.dropoutWithMode(args.getFirst(), Tensor.scalar(ScalarValue.float32(.5f)),
                    Tensor.scalar(ScalarValue.bool(true)), GraphRngState.fromTensor(args.getLast()), Optional.empty());
            return List.of(dropout.output(), dropout.mask(), dropout.nextState().tensor());
        });
        var loss = StructuredOps.kernel(draw.outputs().subList(0, 1), List.of("loss"),
                args -> List.of(args.getFirst().mul(args.getFirst()).sum()));
        var inputs = List.of(sequence, position, cursor);
        var observed = draw.outputs().subList(0, 2);
        var objective = new StructuredGraph.Block(inputs, List.of(inserted, zero, edited, selected, draw, loss),
                List.of(loss.outputs().getFirst(), observed.getFirst(), observed.getLast()));
        var names = new AtomicInteger();
        var derivative = StructuredAdjoints.recordedJacobian(objective, observed, List.of(0), List.of("gradient"),
                () -> "temporary_" + names.getAndIncrement()).orElseThrow();
        var steps = new java.util.ArrayList<StructuredGraph.Step>(List.of(inserted, zero, edited, selected, draw));
        steps.addAll(derivative.steps());
        var root = StructuredOps.region(inputs, List.of(), steps,
                List.of(derivative.outputs().getFirst(), observed.getLast(), draw.outputs().getLast()));
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        var values = SequenceValue.of(member, List.of(HostValue.floats(scalar, 2), HostValue.floats(Shape.of(2), -3, 5)));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var result = session.runValues(List.of(values, HostValue.longs(scalar, -1), HostValue.longs(Shape.of(2), 0, -1)));
            var mask = ((HostValue) result.get(1)).toByteArray();
            var derivativeRows = ((SequenceValue) result.getFirst()).elements();
            floats(derivativeRows.getFirst(), scalar, 0);
            floats(derivativeRows.getLast(), Shape.of(2), -24 * mask[0], 40 * mask[1]);
            longs(result.getLast(), Shape.of(2), 0, 1);
        }
    }

    @Test void typedJacobianReadsTheRecordedPackedLoopTape() {
        var limit = port("limit", DataType.INT64, Shape.scalar());
        var data = port("data", DataType.FLOAT32, Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())));
        var cursor = port("cursor", DataType.INT64, Shape.of(2));
        var inputs = List.of(limit, data, cursor);
        var formals = inputs.stream().map(p -> Tensor.input(((ValueType.Tensor) p.type()).descriptor())).toList();
        var i = Tensor.input(DataType.INT64, Shape.scalar());
        var active = Tensor.input(DataType.BOOL, Shape.scalar());
        var carry = Tensor.input(formals.get(1).descriptor());
        var state = Tensor.input(formals.get(2).descriptor());
        var drop = RandomOps.dropoutWithMode(carry, Tensor.scalar(ScalarValue.float32(.5f)), active,
                GraphRngState.fromTensor(state), Optional.empty());
        var body = FunctionBody.recomputing(List.of(i, active, carry, state),
                List.of(active, carry.add(drop.output()), drop.nextState().tensor(), drop.mask()));
        var loop = RuntimeControlOps.loop(formals.getFirst(), Tensor.scalar(ScalarValue.bool(true)),
                formals.subList(1, 3), List.of(), body, true, true);
        var trace = FunctionBody.recomputing(formals, RuntimeControlOps.primalResults(loop.getFirst()));
        var counter = new AtomicInteger();
        var names = IntStream.range(0, trace.outputs().size()).mapToObj(j -> "trace_" + j).toList();
        var forward = StructuredOps.kernel(inputs, names, args -> TensorExpressions.inline(trace, args));
        var loss = StructuredOps.kernel(forward.outputs().subList(0, 1), List.of("loss"), args -> List.of(args.getFirst().sum()));
        var observed = forward.outputs();
        var outputs = new java.util.ArrayList<>(loss.outputs());
        outputs.addAll(observed);
        var objective = new StructuredGraph.Block(inputs, List.of(forward, loss), outputs);
        var gradient = StructuredAdjoints.recordedJacobian(objective, observed, List.of(1), List.of("gradient"),
                () -> "temporary_" + counter.getAndIncrement()).orElseThrow();
        var root = StructuredOps.region(inputs, List.of(), List.of(forward, gradient.steps().getLast()),
                List.of(gradient.outputs().getFirst(), observed.get(1), observed.get(2)));
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        var vector = HostValue.floats(Shape.of(3), 2, -3, 5);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            for (long steps : new long[]{0, 2}) {
                var result = session.runValues(List.of(HostValue.longs(Shape.scalar(), steps), vector, HostValue.longs(Shape.of(2), 0, -1)));
                var mask = ((HostValue) result.get(2)).toByteArray();
                var expected = new float[]{1, 1, 1};
                for (int j = 0; j < mask.length; j++) if (mask[j] != 0) expected[j % 3] *= 3;
                floats(result.getFirst(), Shape.of(3), expected);
                longs(result.get(1), Shape.of(2), 0, -1 + 3 * steps);
            }
        }
    }

    @Test void projectsAppendOnlyHistoryWithTheActualTripCountAndRetainedCarry() {
        var point = port("point", DataType.FLOAT32, Shape.scalar());
        var limit = port("limit", DataType.INT64, Shape.scalar());
        var iteration = port("iteration", DataType.INT64, Shape.scalar());
        var active = port("active", DataType.BOOL, Shape.scalar());
        var state = port("state", DataType.FLOAT32, Shape.scalar());
        var member = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()));
        var previous = new Port("previous", new ValueType.Sequence(member));
        var empty = StructuredOps.sequenceEmpty("empty", member);
        var enter = StructuredOps.kernel(List.of(), List.of("enter"),
                ignored -> List.of(Tensor.scalar(ScalarValue.bool(true))));
        var control = StructuredOps.kernel(List.of(iteration, state, point), List.of("condition", "next"),
                args -> List.of(args.getFirst().lessThan(index(1)), args.get(1).mul(args.get(2))));
        var append = StructuredOps.sequenceInsert("appended", previous, control.outputs().getLast(), Optional.empty());
        var formals = List.of(iteration, active, state, previous);
        var results = List.of(control.outputs().getFirst(), control.outputs().getLast(), append.outputs().getFirst());
        var initial = List.of(point, empty.outputs().getFirst());
        var body = new StructuredGraph.Block(formals, List.of(control, append), results);
        var condition = Optional.of(enter.outputs().getFirst());
        var loop = StructuredOps.loop(Optional.of(limit), condition, initial, body, List.of("last", "sequence"));
        var projected = StructuredAdjoints.appendedSequenceHistory(loop, empty, "sequence", "history").orElseThrow();
        var region = new StructuredGraph.Block(List.of(), List.of(enter, projected), List.of(projected.outputs().getLast()));
        var row = StructuredAdjoints.packedSequenceRow(region, name -> name.equals(point.name()) ? point.type() : limit.type(),
                List::of).orElseThrow();
        var descriptors = row.captures().stream().map(name -> ((ValueType.Tensor) (name.equals(point.name()) ? point : limit).type())
                .descriptor()).toList();
        var replay = row.bind(descriptors);
        var history = replay.outputs().getFirst();
        var target = row.captures().indexOf(point.name());
        var loss = FunctionBody.recomputing(replay.formals(), List.of(history.sum()));
        var gradient = RuntimeAutograd.vjp(loss, 0, replay.formals(), Tensor.scalar(ScalarValue.float32(1)),
                List.of(target)).getFirst();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).function(history, gradient).inputs(replay.formals()).compilePolymorphic()) {
            for (long steps : new long[]{0, 5}) {
                var values = row.captures().stream().map(name -> name.equals(point.name())
                        ? HostValue.floats(Shape.scalar(), 2) : HostValue.longs(Shape.scalar(), steps)).toList();
                var actual = session.run(values);
                if (steps == 0) floats(actual.getFirst(), Shape.of(0));
                else floats(actual.getFirst(), Shape.of(2), 4, 8);
                floats(actual.getLast(), Shape.scalar(), steps == 0 ? 0 : 16);
            }
        }

        var length = StructuredOps.sequenceLength("length", previous);
        var dependent = StructuredOps.kernel(length.outputs(), List.of("dependent_condition"),
                args -> List.of(args.getFirst().lessThan(index(1))));
        var readsSequence = new StructuredGraph.Block(formals, List.of(control, length, dependent, append),
                List.of(dependent.outputs().getFirst(), control.outputs().getLast(), append.outputs().getFirst()));
        var dependentLoop = StructuredOps.loop(Optional.of(limit), condition, initial, readsSequence, List.of("last", "sequence"));
        assertEquals(Optional.empty(), StructuredAdjoints.appendedSequenceHistory(dependentLoop, empty, "sequence", "history"));
    }

    @Test void differentiatesTypedBatchedScansWithReversedPrefixesAndZeroRows() throws Exception {
        var batch = new DynamicDimension("batch");
        var time = new DynamicDimension("time");
        var matrix = port("matrix", DataType.FLOAT32, Shape.ofDimensions(batch, time));
        var lengths = port("lengths", DataType.INT64, Shape.ofDimensions(batch));
        var gain = port("gain", DataType.FLOAT32, Shape.scalar());
        var sample = port("sample", DataType.FLOAT32, Shape.scalar());
        var scale = StructuredOps.kernel(List.of(sample, gain), List.of("scaled"),
                args -> List.of(args.getFirst().mul(args.getLast())));
        var step = new StructuredGraph.Block(List.of(sample), List.of(scale), scale.outputs());
        var scan = StructuredOps.scan(Optional.of(lengths), true, List.of(matrix), List.of(1), List.of(true),
                List.of(1), List.of(false), step, List.of("history"));
        var typed = new StructuredGraph.Block(List.of(matrix), List.of(scan), scan.outputs());
        var row = StructuredAdjoints.denseRow(typed, List.of(matrix.name())).orElseThrow()
                .bind(List.of(matrix, lengths, gain).stream().map(port -> ((ValueType.Tensor) port.type()).descriptor()).toList());
        var point = new Port("data", new ValueType.Sequence(matrix.type()));
        var names = new AtomicInteger();
        var region = StructuredAdjoints.sequenceJacobianAt(List.of(point), List.of(lengths, gain), List.of(0, 2),
                List.of("dx", "dg"), (sequences, captures) -> {
                    var lanes = PackedSequenceOps.map(sequences, captures, row).getFirst().data();
                    var weights = RuntimeShapeOps.iota(RuntimeShapeOps.extent(lanes, 0))
                            .cast(DataType.FLOAT32).add(ScalarValue.float32(1));
                    return lanes.mul(weights).sum();
                }, () -> "work_" + names.getAndIncrement());
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(region, schema)), StateSnapshot.of(schema, Map.of()));
        var file = directory.resolve("typed-batched-scan.synmodel");
        Artifacts.save(file, model);
        var input = SequenceValue.of(matrix.type(), List.of(HostValue.floats(Shape.of(2, 3),
                2, Float.NaN, Float.NaN, 5, 7, Float.NaN)));
        var factor = HostValue.floats(Shape.scalar(), 3);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(Artifacts.loadCurrent(file)).polymorphic().compileInference()) {
            var values = session.runValues(List.of(input, HostValue.longs(Shape.of(2), 1, 2), factor));
            floats(((SequenceValue) values.getFirst()).elements().getFirst(), Shape.of(2, 3), 3, 0, 0, 15, 12, 0);
            floats(values.getLast(), Shape.scalar(), 55);
            values = session.runValues(List.of(input, HostValue.longs(Shape.of(2), 0, 0), factor));
            floats(((SequenceValue) values.getFirst()).elements().getFirst(), Shape.of(2, 3), 0, 0, 0, 0, 0, 0);
            floats(values.getLast(), Shape.scalar(), 0);
            assertThrows(IllegalArgumentException.class,
                    () -> session.runValues(List.of(input, HostValue.longs(Shape.of(2), 0, 4), factor)), backend);
            var empty = SequenceValue.of(matrix.type(), List.of(HostValue.floats(Shape.of(0, 3))));
            values = session.runValues(List.of(empty, HostValue.longs(Shape.of(0)), factor));
            floats(((SequenceValue) values.getFirst()).elements().getFirst(), Shape.of(0, 3));
            floats(values.getLast(), Shape.scalar(), 0);
            var noTime = SequenceValue.of(matrix.type(), List.of(HostValue.floats(Shape.of(2, 0))));
            values = session.runValues(List.of(noTime, HostValue.longs(Shape.of(2), 0, 0), factor));
            floats(((SequenceValue) values.getFirst()).elements().getFirst(), Shape.of(2, 0));
            floats(values.getLast(), Shape.scalar(), 0);
        }
    }

    @Test void differentiatesDeterminantsOfVariableSizeMatricesInARuntimeSequence() throws Exception {
        var matrix = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(
                new DynamicDimension("rows"), new DynamicDimension("columns"))));
        var point = new Port("matrices", new ValueType.Sequence(matrix));
        var item = Tensor.input(matrix.descriptor());
        var row = FunctionBody.recomputing(List.of(item), List.of(item.determinant()));
        var names = new AtomicInteger();
        var region = StructuredAdjoints.sequenceJacobianAt(List.of(point), List.of(), List.of(0), List.of("dmatrices"),
                (sequences, ignored) -> PackedSequenceOps.map(sequences, List.of(), row).getFirst().data().sum(),
                () -> "work_" + names.getAndIncrement());
        var state = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(region, state)), StateSnapshot.of(state, Map.of()));
        var file = directory.resolve("matrix-sequence-jacobian.synmodel");
        Artifacts.save(file, model);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(Artifacts.loadCurrent(file)).polymorphic().compileInference()) {
            var source = SequenceValue.of(matrix, List.of(HostValue.floats(Shape.of(2, 2), 1, 2, 2, 4),
                    HostValue.floats(Shape.of(0, 0)), HostValue.floats(Shape.of(1, 1), 7)));
            var result = ((SequenceValue) session.runValues(List.of(source)).getFirst()).elements();
            assertEquals(3, result.size(), backend);
            floats(result.getFirst(), Shape.of(2, 2), 4, -2, -2, 1);
            floats(result.get(1), Shape.of(0, 0));
            floats(result.getLast(), Shape.of(1, 1), 1);
            var empty = SequenceValue.of(matrix, List.of());
            assertEquals(List.of(), ((SequenceValue) session.runValues(List.of(empty)).getFirst()).elements(), backend);
            var invalid = SequenceValue.of(matrix, List.of(HostValue.floats(Shape.of(1, 2), 6, 7)));
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(invalid)), backend);
        }
    }

    @Test void stochasticMapUsesTheActualRaggedRowMasksAndKeepsEmptyState() throws Exception {
        var rngShape = Shape.of(2);
        var inputs = List.of(port("left", DataType.FLOAT32, Shape.unranked()),
                port("right", DataType.FLOAT32, Shape.unranked()), port("training", DataType.BOOL, Shape.scalar()),
                port("start", DataType.INT64, rngShape));
        var formals = List.of(port("item", DataType.FLOAT32, Shape.unranked()), inputs.get(2), inputs.getLast());
        var sampled = StructuredOps.kernel(formals, List.of("dropped", "kept", "cursor"), args -> {
            var draw = RandomOps.dropoutWithMode(args.getFirst(), Tensor.scalar(ScalarValue.float32(.5f)), args.get(1),
                    GraphRngState.fromTensor(args.getLast()), Optional.empty());
            return List.of(draw.output(), draw.mask(), draw.nextState().tensor());
        });
        var row = StructuredAdjoints.denseRow(new StructuredGraph.Block(formals, List.of(sampled), sampled.outputs()),
                        formals.stream().map(Port::name).toList()).orElseThrow()
                .bind(formals.stream().map(port -> ((ValueType.Tensor) port.type()).descriptor()).toList());
        var kernel = StructuredOps.kernel(inputs, List.of("values", "first_mask", "mask", "next", "empty_next", "dx", "dy"), args -> {
            var data = PackedSequenceOps.construct(DataType.FLOAT32, args.subList(0, 2));
            var captures = List.of(args.get(2));
            var start = GraphRngState.fromTensor(args.getLast());
            var first = PackedSequenceOps.mapWithRandom(List.of(data), captures, row, start);
            var empty = PackedSequenceOps.mapWithRandom(List.of(PackedSequenceOps.empty(DataType.FLOAT32)), captures, row, first.nextState());
            var mapped = PackedSequenceOps.mapWithRandom(List.of(first.columns().getFirst()), captures, row, empty.nextState());
            var values = mapped.columns().getFirst().data();
            var vjp = RuntimeAutograd.vjp(FunctionBody.recomputing(args, List.of(values.sum(0))), 0, args,
                    Tensor.scalar(ScalarValue.float32(1)), List.of(0, 1));
            return List.of(values, first.columns().getLast().data(), mapped.columns().getLast().data(),
                    mapped.nextState().tensor(), empty.nextState().tensor(), vjp.getFirst(), vjp.getLast());
        });
        var model = save("stochastic-map", inputs, kernel);
        var left = HostValue.floats(Shape.of(3), 2, 3, 5);
        var right = HostValue.floats(Shape.of(1, 2), 7, 11);
        var start = HostValue.longs(rngShape, 123, 430);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            for (var enabled : List.of(true, false)) {
                var mode = HostValue.copyOf(new TensorDescriptor(DataType.BOOL, Shape.scalar()),
                        new byte[]{(byte) (enabled ? 1 : 0)});
                var actual = session.runValues(List.of(left, right, mode, start));
                var firstMask = ((HostValue) actual.get(1)).toByteArray();
                var mask = ((HostValue) actual.get(2)).toByteArray();
                var expected = new float[]{2, 3, 5, 7, 11};
                var factors = new float[expected.length];
                for (int i = 0; i < expected.length; i++) {
                    if (!enabled) {
                        assertEquals(1, firstMask[i], backend);
                        assertEquals(1, mask[i], backend);
                    }
                    factors[i] = enabled ? firstMask[i] == 0 || mask[i] == 0 ? 0 : 4 : 1;
                    expected[i] *= factors[i];
                }
                floats(actual.getFirst(), Shape.of(5), expected);
                longs(actual.get(3), rngShape, 123, enabled ? 440 : 430);
                longs(actual.get(4), rngShape, 123, enabled ? 435 : 430);
                floats(actual.get(5), Shape.of(3), factors[0], factors[1], factors[2]);
                floats(actual.getLast(), Shape.of(1, 2), factors[3], factors[4]);
            }
        }
    }

    @Test void consumesTheRecordedPackedMapPrimalAcrossIndependentKernels() {
        var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())));
        var mode = Tensor.input(DataType.BOOL, Shape.scalar());
        var state = Tensor.input(DataType.INT64, Shape.of(2));
        var arguments = List.of(x, mode, state);
        var input = SplitSequenceAdjoints.pack(x, Optional.empty(), 0, false);
        var item = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var train = Tensor.input(mode.descriptor());
        var cursor = Tensor.input(state.descriptor());
        var drop = RandomOps.dropoutWithMode(item, Tensor.scalar(ScalarValue.float32(.5f)), train,
                GraphRngState.fromTensor(cursor), Optional.empty());
        var row = FunctionBody.recomputing(List.of(item, train, cursor),
                List.of(drop.output().mul(drop.output()), drop.mask(), drop.nextState().tensor()));
        var mapped = PackedSequenceOps.mapWithRandom(List.of(input), List.of(mode), row, GraphRngState.fromTensor(state));
        var tape = mapped.recordedPrimals();
        var forwardOutputs = new java.util.ArrayList<>(tape);
        forwardOutputs.add(mapped.nextState().tensor());
        var publications = tape.stream().map(value -> Tensor.input(value.descriptor())).toList();
        var body = FunctionBody.recomputing(arguments, List.of(mapped.columns().getFirst().data().sum()));
        var gradient = RuntimeAutograd.jacobianFromRecorded(body, 0, List.of(0), mapped.bindRecordedPrimals(publications),
                ignored -> -1, rank -> rank < 0 ? Shape.unranked() : Shape.ofDimensions(IntStream.range(0, rank)
                        .mapToObj(i -> DimensionExpressions.unknown(0, Optional.empty())).toArray(Dimension[]::new))).getFirst();
        var backwardInputs = new java.util.ArrayList<>(arguments);
        backwardInputs.addAll(publications);
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var forward = Execution.on(runtime).function(forwardOutputs).inputs(arguments).compilePolymorphic();
                 var backward = Execution.on(runtime).function(gradient).inputs(backwardInputs).compilePolymorphic()) {
                for (boolean active : List.of(true, false)) {
                    var values = HostValue.floats(Shape.of(3), 2, -3, 5);
                    var flag = HostValue.copyOf(mode.descriptor(), new byte[]{(byte) (active ? 1 : 0)});
                    var at = List.of(values, flag, HostValue.longs(Shape.of(2), 29, 19));
                    var recorded = forward.run(at);
                    var expected = values.toFloatArray();
                    var kept = recorded.get(tape.indexOf(mapped.columns().getLast().data())).toByteArray();
                    for (int i = 0; i < expected.length; i++) expected[i] =
                            active ? (kept[i] == 0 ? 0 : 8 * expected[i]) : 2 * expected[i];
                    var back = new java.util.ArrayList<>(at);
                    back.addAll(recorded.subList(0, tape.size()));
                    assertArrayEquals(expected, backward.run(back).getFirst().toFloatArray(), backend);
                    longs(recorded.getLast(), Shape.of(2), 29, active ? 22 : 19);
                }
            }
        }
    }

    private ModelArtifact save(String name, List<Port> inputs, Kernel kernel) throws Exception {
        var schema = new StateSchema(List.of());
        var root = StructuredOps.region(inputs, List.of(), List.of(kernel), kernel.outputs());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        var file = directory.resolve(name + ".synmodel");
        Artifacts.save(file, model);
        return Artifacts.loadCurrent(file);
    }

    private static Port port(String name, DataType dtype, Shape shape) {
        return new Port(name, new ValueType.Tensor(new TensorDescriptor(dtype, shape)));
    }

    private static Tensor index(long value) { return Tensor.scalar(ScalarValue.int64(value)); }

    private static void floats(Value value, Shape shape, float... lanes) {
        var actual = (HostValue) value;
        assertEquals(shape, actual.descriptor().shape());
        assertArrayEquals(lanes, actual.toFloatArray(), 0f);
    }

    private static void longs(Value value, Shape shape, long... lanes) {
        var actual = (HostValue) value;
        assertEquals(shape, actual.descriptor().shape());
        assertArrayEquals(lanes, actual.toLongArray());
    }
}
