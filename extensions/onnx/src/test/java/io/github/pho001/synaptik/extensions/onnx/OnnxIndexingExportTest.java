package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.autograd.RuntimeAutograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.ops.IndexOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OnnxIndexingExportTest {
    @TempDir Path directory;

    @Test void checkedExpandRejectsAnEquivalentBroadcastWithFalseShapeWitness() throws Exception {
        var batch = new DynamicDimension("batch");
        var input = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(batch, new StaticDimension(3)));
        var requested = Tensor.input(DataType.INT64, Shape.of(2));
        var proof = Shape.ofDimensions(batch, new StaticDimension(1));
        var result = new TensorProducer(new IndexOperation.ExpandChecked(proof), List.of(input, requested)).output(0);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(result)).withInputs(List.of(input, requested)),
                schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "requested"), List.of("result")), StateSnapshot.of(schema, Map.of()));
        var file = directory.resolve("checked-expand.synmodel");
        Artifacts.save(file, model);
        var cold = Artifacts.loadCurrent(file);
        var wire = directory.resolve("checked-expand.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var candidate : List.of(cold, imported))
                try (var session = Execution.on(runtime).load(candidate).polymorphic().compileInference()) {
                    for (var value : List.of(HostValue.floats(Shape.of(2, 3), -0f, 2, 3, 4, 5, 6),
                            HostValue.floats(Shape.of(0, 3)))) {
                        long count = value.descriptor().shape().dimension(0).staticSize().orElseThrow();
                        var args = List.of(value, HostValue.longs(Shape.of(2), count, 1));
                        var actual = session.run(args).getFirst();
                        assertEquals(value.descriptor(), actual.descriptor(), provider);
                        assertArrayEquals(value.toByteArray(), actual.toByteArray(), provider);
                        assertThrows(IllegalArgumentException.class,
                                () -> session.run(List.of(value, HostValue.longs(Shape.of(2), count, 3))), provider);
                        assertArrayEquals(value.toByteArray(), session.run(args).getFirst().toByteArray(), provider);
                    }
                }
        }
        OnnxConformance.checkNativeExport(wire, "native-checked-expand");
    }

    @Test void tupleWidthChecksTheLastExtentEvenWithoutDataLanes() throws Exception {
        var shape = Shape.ofDimensions(new DynamicDimension("rows"), new DynamicDimension("width"));
        var tuples = Tensor.input(DataType.INT64, shape);
        var result = new TensorProducer(new IndexOperation.TupleWidth(2), List.of(tuples)).output(0);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(result)).withInputs(List.of(tuples)),
                schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("tuples"), List.of("checked")), StateSnapshot.of(schema, Map.of()));
        var file = directory.resolve("checked-tuples.synmodel");
        Artifacts.save(file, model);
        var cold = Artifacts.loadCurrent(file);
        var wire = directory.resolve("checked-tuples.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var candidate : List.of(cold, imported))
                try (var session = Execution.on(runtime).load(candidate).polymorphic().compileInference()) {
                    var coordinates = HostValue.longs(Shape.of(2, 2), Long.MIN_VALUE, -1, 3, Long.MAX_VALUE);
                    var actual = session.run(List.of(coordinates)).getFirst();
                    assertEquals(coordinates.descriptor(), actual.descriptor(), provider);
                    assertArrayEquals(coordinates.toLongArray(), actual.toLongArray(), provider);
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(HostValue.longs(Shape.of(2, 3), 1, 2, 3, 4, 5, 6))), provider);
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(HostValue.longs(Shape.of(0, 3)))), provider);
                    assertEquals(Shape.of(0, 2), session.run(List.of(HostValue.longs(Shape.of(0, 2))))
                            .getFirst().descriptor().shape(), provider);
                }
        }
        OnnxConformance.checkNativeExport(wire, "native-checked-tuple-width");
    }

    @Test void strictOneHotKeepsBoundsChecksAndBooleanLanesAfterExport() throws Exception {
        var indices = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("rows")));
        var result = indices.oneHot(3);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(result)).withInputs(List.of(indices)),
                schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("indices"), List.of("mask")), StateSnapshot.of(schema, Map.of()));
        var saved = directory.resolve("strict-one-hot.synmodel");
        Artifacts.save(saved, model);
        var cold = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("strict-one-hot.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var candidate : List.of(cold, imported))
                try (var session = Execution.on(runtime).load(candidate).polymorphic().compileInference()) {
                    var valid = HostValue.longs(Shape.of(3), 2, 0, 2);
                    var mask = session.run(List.of(valid)).getFirst();
                    assertEquals(new TensorDescriptor(DataType.BOOL, Shape.of(3, 3)), mask.descriptor(), provider);
                    assertArrayEquals(new byte[]{0, 0, 1, 1, 0, 0, 0, 0, 1}, mask.toByteArray(), provider);
                    for (long bad : new long[]{-1, 3, Long.MIN_VALUE, Long.MAX_VALUE})
                        assertThrows(IllegalArgumentException.class,
                                () -> session.run(List.of(HostValue.longs(Shape.of(1), bad))), provider);
                    assertEquals(Shape.of(0, 3), session.run(List.of(HostValue.longs(Shape.of(0))))
                            .getFirst().descriptor().shape(), provider);
                }
        }
        OnnxConformance.checkNativeExport(wire, "native-strict-one-hot");
    }

    @Test void nativeGatherRejectsNegativeAndOverlongCoordinatesEvenWhenNothingWouldBeRead() throws Exception {
        var data = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("rows"), new StaticDimension(3)));
        var positions = Tensor.input(DataType.INT32, Shape.of(2));
        var picked = data.gather(positions, 1);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(picked)).withInputs(List.of(data, positions)),
                schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "positions"), List.of("picked")), StateSnapshot.of(schema, Map.of()));
        var saved = directory.resolve("strict-gather.synmodel");
        Artifacts.save(saved, model);
        var cold = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("strict-gather.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var candidate : List.of(cold, imported))
                try (var session = Execution.on(runtime).load(candidate).polymorphic().compileInference()) {
                    var real = HostValue.longs(Shape.of(2, 3), 11, 13, 17, 19, 23, 29);
                    var empty = HostValue.longs(Shape.of(0, 3));
                    var good = HostValue.ints(Shape.of(2), 2, 0);
                    assertArrayEquals(new long[]{17, 11, 29, 19}, session.run(List.of(real, good)).getFirst().toLongArray(), backend);
                    for (var value : List.of(real, empty)) for (int bad : new int[]{-1, 3})
                        assertThrows(IllegalArgumentException.class,
                                () -> session.run(List.of(value, HostValue.ints(Shape.of(2), bad, 0))), backend);
                    assertEquals(Shape.of(0, 2), session.run(List.of(empty, good)).getFirst().descriptor().shape(), backend);
                }
        }
        OnnxConformance.checkNativeExport(wire, "native-strict-axis-gather");
    }

    @Test void vectorGatherRejectsNativeOutOfBoundsWithoutADataDependentShape() throws Exception {
        var data = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("width")));
        var positions = Tensor.input(DataType.INT32, Shape.of(2));
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(data.gather(positions, 0)))
                .withInputs(List.of(data, positions)), schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "positions"), List.of("picked"));
        var wire = directory.resolve("strict-vector-gather.onnx");
        Onnx.write(wire, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var imported = Onnx.read(wire);
        assertFalse(GraphSpecializer.requiresRuntime(imported.program().inference().graph()));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(imported).polymorphic().compileInference()) {
            var vector = HostValue.longs(Shape.of(3), 11, 13, 17);
            var valid = HostValue.ints(Shape.of(2), 2, 0);
            for (int bad : new int[]{-1, 3, Integer.MIN_VALUE}) {
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(vector, HostValue.ints(Shape.of(2), bad, 0))), backend);
            }
            assertThrows(IllegalArgumentException.class,
                    () -> session.run(List.of(HostValue.longs(Shape.of(0)), valid)), backend);
            assertArrayEquals(new long[]{17, 11}, session.run(List.of(vector, valid)).getFirst().toLongArray(), backend);
        }
        OnnxConformance.checkNativeExport(wire, "native-strict-vector-gather");
    }

    @Test void batchedGatherNdPreservesStrictCoordinatesWithAnEmptyTrailingSlice() throws Exception {
        var data = Tensor.input(DataType.INT64, Shape.ofDimensions(new StaticDimension(2), new StaticDimension(3),
                new DynamicDimension("lanes")));
        var indices = Tensor.input(DataType.INT32, Shape.of(2, 2, 1));
        var result = IndexOps.gatherNd(data, indices, 1);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(result)).withInputs(List.of(data, indices)),
                schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "indices"), List.of("picked")), StateSnapshot.of(schema, Map.of()));
        var saved = directory.resolve("strict-gather-nd.synmodel");
        Artifacts.save(saved, model);
        var cold = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("strict-gather-nd.onnx");
        Onnx.write(wire, cold);
        var valid = HostValue.ints(Shape.of(2, 2, 1), 2, 0, 1, 2);
        var real = HostValue.longs(Shape.of(2, 3, 2), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
        var empty = HostValue.longs(Shape.of(2, 3, 0));
        var models = List.of(cold, Onnx.read(wire));
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var candidate : models) try (var session = Execution.on(runtime).load(candidate).polymorphic().compileInference()) {
                assertArrayEquals(new long[]{5, 6, 1, 2, 9, 10, 11, 12},
                        session.run(List.of(real, valid)).getFirst().toLongArray(), backend);
                for (var input : List.of(real, empty)) for (int bad : new int[]{-1, 3, Integer.MIN_VALUE})
                    assertThrows(IllegalArgumentException.class, () -> session.run(
                            List.of(input, HostValue.ints(Shape.of(2, 2, 1), 2, 0, bad, 2))), backend);
                assertEquals(Shape.of(2, 2, 0), session.run(List.of(empty, valid)).getFirst().descriptor().shape(), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-strict-gather-nd");
    }

    @Test void prefixUpdatePreservesUntouchedBitsAndRejectsAnOversizeEmptyUpdate() throws Exception {
        var base = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("rows"), new StaticDimension(3)));
        var update = Tensor.input(DataType.FLOAT32,
                Shape.ofDimensions(new DynamicDimension("update_rows"), new DynamicDimension("update_columns")));
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(base.sliceUpdate(update, Shape.of(1, 1))))
                .withInputs(List.of(base, update)), schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("base", "patch"), List.of("result")), StateSnapshot.of(schema, Map.of()));
        var saved = directory.resolve("prefix-update.synmodel");
        Artifacts.save(saved, model);
        var cold = Artifacts.load(saved);
        var wire = directory.resolve("prefix-update.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var nan = Float.intBitsToFloat(0x7fc0002a);
        var source = HostValue.floats(Shape.of(3, 3), -0.0f, nan, 1, 2, nan, 3, 4, 5, 6);
        var patch = HostValue.floats(Shape.of(2, 1), -0.0f, 7);
        var expected = HostValue.floats(Shape.of(3, 3), -0.0f, nan, 1, 2, -0.0f, 3, 4, 7, 6);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var artifact : List.of(cold, imported)) {
                    try (var session = Execution.on(runtime).load(artifact).polymorphic().compileInference()) {
                        var actual = session.run(List.of(source, patch)).getFirst();
                        assertEquals(expected.descriptor(), actual.descriptor(), provider);
                        assertArrayEquals(expected.toByteArray(), actual.toByteArray(), provider);
                        var empty = session.run(List.of(source, HostValue.floats(Shape.of(0, 2)))).getFirst();
                        assertArrayEquals(source.toByteArray(), empty.toByteArray(), provider);
                        assertThrows(IllegalArgumentException.class,
                                () -> session.run(List.of(source, HostValue.floats(Shape.of(0, 3)))), provider);
                    }
                }
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-prefix-update");
    }

    @Test void stridedUpdateUsesSelectedCoordinatesAndChecksBoundsEvenWithAnEmptyBatch() throws Exception {
        var batch = new DynamicDimension("batch");
        var width = new DynamicDimension("width");
        var base = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new StaticDimension(3), batch, width));
        var update = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new StaticDimension(2), batch, new StaticDimension(2)));
        var result = base.sliceUpdate(update, new long[]{4, 0}, new int[]{-1, 0}, new long[]{-2, 2});
        var state = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(result)).withInputs(List.of(base, update)), state, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("base", "patch"), List.of("result")), StateSnapshot.of(state, Map.of()));
        var file = directory.resolve("strided-update.synmodel");
        Artifacts.save(file, model);
        var cold = Artifacts.load(file);
        var wire = directory.resolve("strided-update.onnx");
        Onnx.write(wire, cold);
        var reimported = Onnx.read(wire);
        var shape = Shape.of(3, 1, 5);
        var nan = Float.intBitsToFloat(0x7fc0002a);
        var source = HostValue.floats(shape, nan, -0.0f, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
        var patch = HostValue.floats(Shape.of(2, 1, 2), 101, -0.0f, 103, 104);
        var expected = HostValue.floats(shape, nan, -0.0f, -0.0f, 3, 101, 5, 6, 7, 8, 9, 10, 11, 104, 13, 103);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var artifact : List.of(cold, reimported))
                try (var session = Execution.on(runtime).load(artifact).polymorphic().compileInference()) {
                    var actual = session.run(List.of(source, patch)).getFirst();
                    assertEquals(expected.descriptor(), actual.descriptor(), backend);
                    assertArrayEquals(expected.toByteArray(), actual.toByteArray(), backend);
                    var emptyBase = HostValue.floats(Shape.of(3, 0, 5));
                    var emptyPatch = HostValue.floats(Shape.of(2, 0, 2));
                    assertEquals(emptyBase.descriptor(), session.run(List.of(emptyBase, emptyPatch)).getFirst().descriptor(), backend);
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(HostValue.floats(Shape.of(3, 0, 4)), emptyPatch)), backend);
                }
        }
        OnnxConformance.checkNativeExport(wire, "native-strided-update");
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void lowersBatchedScatterTuplesAndChecksBoundsBeforeEmptyUpdates(boolean dynamicQueries) throws Exception {
        var batch = new DynamicDimension("batch");
        var indexBatch = new DynamicDimension("index_batch");
        var feature = new DynamicDimension("feature");
        var queries = dynamicQueries ? new DynamicDimension("queries") : new StaticDimension(2);
        var value = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(batch, new StaticDimension(3), feature));
        var positions = Shape.ofDimensions(indexBatch, queries, new StaticDimension(1));
        var replace = Tensor.input(DataType.INT32, positions);
        var add = Tensor.input(DataType.INT32, positions);
        var patch = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(indexBatch, queries, feature));
        var whole = Tensor.input(DataType.INT32, Shape.ofDimensions(indexBatch, new StaticDimension(0)));
        var outputs = List.of(value.scatterNd(replace, patch, ScatterReduction.NONE, 1),
                value.scatterNd(add, patch, ScatterReduction.ADD, 1), value.scatterNd(whole, value.neg(), ScatterReduction.NONE, 1));
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(List.of(value, replace, add, patch, whole)),
                schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("base", "replace", "add", "patch", "whole"), List.of("replaced", "added", "entire")),
                StateSnapshot.of(schema, Map.of()));
        var artifact = directory.resolve("batched-scatter.synmodel");
        Artifacts.save(artifact, model);
        var cold = Artifacts.loadCurrent(artifact);
        var wire = directory.resolve("batched-scatter.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var concrete = Shape.of(2, 3, 2);
        var input = HostValue.floats(concrete, -0.0f, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
        var indices = Shape.of(2, 2, 1);
        var replacements = HostValue.ints(indices, 2, 0, 1, 2);
        var sums = HostValue.ints(indices, 2, 2, 0, 0);
        var updates = HostValue.floats(Shape.of(2, 2, 2), 1, 10, 2, 20, 3, 30, 4, 40);
        var zeroDepth = HostValue.ints(Shape.of(2, 0));
        var expected = List.of(HostValue.floats(concrete, 2, 20, 3, 4, 1, 10, 7, 8, 3, 30, 4, 40),
                HostValue.floats(concrete, -0.0f, 2, 3, 4, 8, 36, 14, 78, 9, 10, 11, 12),
                HostValue.floats(concrete, 0, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var representation : List.of(cold, imported))
                try (var session = Execution.on(runtime).load(representation).polymorphic().compileInference()) {
                    var actual = session.run(List.of(input, replacements, sums, updates, zeroDepth));
                    for (int j = 0; j < expected.size(); j++) {
                        assertEquals(concrete, actual.get(j).descriptor().shape(), backend);
                        assertArrayEquals(expected.get(j).toByteArray(), actual.get(j).toByteArray(), backend);
                    }
                    var empty = HostValue.floats(Shape.of(2, 3, 0));
                    var emptyUpdates = HostValue.floats(Shape.of(2, 2, 0));
                    var zero = session.run(List.of(empty, replacements, sums, emptyUpdates, zeroDepth));
                    for (var tensor : zero) assertEquals(empty.descriptor(), tensor.descriptor(), backend);
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(empty, sums, sums, emptyUpdates, zeroDepth)), backend);
                    var invalid = HostValue.ints(indices, 2, 0, -1, 2);
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(empty, invalid, sums, emptyUpdates, zeroDepth)), backend);
                    if (dynamicQueries) {
                        var noIndices = HostValue.ints(Shape.of(2, 0, 1));
                        var noUpdates = HostValue.floats(Shape.of(2, 0, 2));
                        var nothing = session.run(List.of(input, noIndices, noIndices, noUpdates, zeroDepth));
                        assertArrayEquals(input.toByteArray(), nothing.get(0).toByteArray(), backend);
                        assertArrayEquals(input.toByteArray(), nothing.get(1).toByteArray(), backend);
                    }
                    var noBatches = HostValue.ints(Shape.of(0, 2, 1));
                    var patches = HostValue.floats(Shape.of(0, 2, 2));
                    var noWhole = HostValue.ints(Shape.of(0, 0));
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(input, noBatches, noBatches, patches, noWhole)), backend);
                }
        }
        OnnxConformance.checkNativeExport(wire, dynamicQueries ? "native-batched-scatter-dynamic" : "native-batched-scatter");
    }

    @Test void checksBatchedScatterDuplicateRowsOverMultipleQueryAxes() throws Exception {
        var dim = new DynamicDimension("query_rows");
        var values = Tensor.input(DataType.FLOAT32, Shape.of(2, 3, 2));
        var positions = Tensor.input(DataType.INT64, Shape.ofDimensions(new StaticDimension(2), dim,
                new StaticDimension(2), new StaticDimension(2)));
        var patch = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new StaticDimension(2), dim, new StaticDimension(2)));
        var output = values.scatterNd(positions, patch, ScatterReduction.NONE, 1);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(List.of(values, positions, patch)),
                schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("base", "positions", "patch"), List.of("result")), StateSnapshot.of(schema, Map.of()));
        var wire = directory.resolve("batched-tuples.onnx");
        Onnx.write(wire, model);
        var imported = Onnx.read(wire);
        var base = HostValue.floats(Shape.of(2, 3, 2), 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22);
        var indices = Shape.of(2, 2, 2, 2);
        var distinct = HostValue.longs(indices, 2, 0, 0, 0, 1, 0, 0, 1, 1, 1, 2, 1, 1, 0, 0, 1);
        var duplicated = HostValue.longs(indices, 2, 0, 0, 0, 1, 0, 2, 0, 1, 1, 2, 1, 1, 0, 0, 1);
        var updates = HostValue.floats(Shape.of(2, 2, 2), 1, 2, 3, 4, 5, 6, 7, 8);
        var expected = HostValue.floats(base.descriptor().shape(), 2, 4, 3, 14, 1, 16, 17, 8, 7, 5, 21, 6);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var representation : List.of(model, imported))
                try (var session = Execution.on(runtime).load(representation).polymorphic().compileInference()) {
                    assertArrayEquals(expected.toByteArray(), session.run(List.of(base, distinct, updates)).getFirst().toByteArray(), backend);
                    assertThrows(IllegalArgumentException.class, () -> session.run(List.of(base, duplicated, updates)), backend);
                }
        }
        OnnxConformance.checkNativeExport(wire, "native-batched-scatter-tuples");
    }

    @Test void nativeScatterReplacementRejectsRepeatedTuplesEvenWhenSlicesAreEmpty() throws Exception {
        var queries = new DynamicDimension("queries");
        var width = new DynamicDimension("width");
        var two = new StaticDimension(2);
        var data = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(two, new StaticDimension(3), width));
        var positions = Tensor.input(DataType.INT32, Shape.ofDimensions(queries, two));
        var patches = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(queries, width));
        var batches = new DynamicDimension("whole_queries");
        var whole = Tensor.input(DataType.INT64, Shape.ofDimensions(batches, new StaticDimension(0)));
        var full = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(batches, two, new StaticDimension(3), width));
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(data.scatterNd(positions, patches), data.scatterNd(whole, full)))
                .withInputs(List.of(data, positions, patches, whole, full)), schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "positions", "patches", "whole", "full"), List.of("result", "whole_result"));
        var file = directory.resolve("scatter-replacement.synmodel");
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(file);
        var wire = directory.resolve("scatter-replacement.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);
        var base = HostValue.floats(Shape.of(2, 3, 2), -0.0f, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
        var updates = HostValue.floats(Shape.of(3, 2), 21, 22, 31, 32, 41, 42);
        var expected = HostValue.floats(base.descriptor().shape(), -0.0f, 2, 31, 32, 5, 6, 41, 42, 9, 10, 21, 22);
        var distinct = HostValue.ints(Shape.of(3, 2), 1, 2, 0, 1, 1, 0);
        var repeated = HostValue.ints(Shape.of(3, 2), 1, 2, 0, 1, 1, 2);
        var empty = HostValue.floats(Shape.of(2, 3, 0));
        var zeroLanes = HostValue.floats(Shape.of(3, 0));
        var oneWhole = HostValue.longs(Shape.of(1, 0));
        var oneFull = HostValue.floats(Shape.of(1, 2, 3, 2), 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
        var emptyFull = HostValue.floats(Shape.of(1, 2, 3, 0));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, imported))
                try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                    var correct = session.run(List.of(base, distinct, updates, oneWhole, oneFull));
                    assertArrayEquals(expected.toByteArray(), correct.getFirst().toByteArray(), backend);
                    assertArrayEquals(oneFull.toByteArray(), correct.getLast().toByteArray(), backend);
                    var noUpdates = session.run(List.of(base, HostValue.ints(Shape.of(0, 2)), HostValue.floats(Shape.of(0, 2)),
                            HostValue.longs(Shape.of(0, 0)), HostValue.floats(Shape.of(0, 2, 3, 2))));
                    assertArrayEquals(base.toByteArray(), noUpdates.getFirst().toByteArray(), backend);
                    assertArrayEquals(base.toByteArray(), noUpdates.getLast().toByteArray(), backend);
                    assertEquals(empty.descriptor(), session.run(List.of(empty, distinct, zeroLanes, oneWhole, emptyFull))
                            .getFirst().descriptor(), backend);
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(base, repeated, updates, oneWhole, oneFull)), backend);
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(empty, repeated, zeroLanes, oneWhole, emptyFull)), backend);
                    assertThrows(IllegalArgumentException.class, () -> session.run(List.of(empty, distinct, zeroLanes,
                            HostValue.longs(Shape.of(2, 0)), HostValue.floats(Shape.of(2, 2, 3, 0)))), backend);
                }
        }
        OnnxConformance.checkNativeExport(wire, "native-unbatched-scatter-replacement");
    }

    @Test void replacementChecksTuplesWhenBothRankAndDepthAreChosenAtRuntime() throws Exception {
        var base = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
        var coordinates = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("coordinates")));
        var indexShape = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("index_rank")));
        var values = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("values")));
        var updateShape = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("update_rank")));
        var positions = RuntimeShapeOps.reshape(coordinates, indexShape, true);
        var updates = RuntimeShapeOps.reshape(values, updateShape, true);
        var inputs = List.of(base, coordinates, indexShape, values, updateShape);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(base.scatterNd(positions, updates)))
                .withInputs(inputs), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("base", "coordinates", "index_shape", "values", "update_shape"), List.of("result"));
        var file = directory.resolve("runtime-scatter.synmodel");
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(file);
        var wire = directory.resolve("runtime-scatter.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);
        var data = HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
        var matrices = scatterInputs(data, new long[]{1, 2, 0, 1}, new long[]{2, 2}, new float[]{90, 80}, 2);
        var rows = scatterInputs(data, new long[]{1, 0}, new long[]{2, 1, 1}, new float[]{91, 92, 93, 81, 82, 83}, 2, 1, 3);
        var whole = scatterInputs(data, new long[0], new long[]{1, 0}, new float[]{6, 5, 4, 3, 2, 1}, 1, 2, 3);
        var empty = scatterInputs(data, new long[0], new long[]{0, 2}, new float[0], 0);
        var repeated = scatterInputs(data, new long[]{1, 2, 1, 2}, new long[]{2, 2}, new float[]{90, 80}, 2);
        var repeatedWhole = scatterInputs(data, new long[0], new long[]{2, 0}, new float[12], 2, 2, 3);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, imported))
                try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                    assertArrayEquals(new float[]{1, 80, 3, 4, 5, 90}, session.run(matrices).getFirst().toFloatArray(), backend);
                    assertArrayEquals(new float[]{81, 82, 83, 91, 92, 93}, session.run(rows).getFirst().toFloatArray(), backend);
                    assertArrayEquals(new float[]{6, 5, 4, 3, 2, 1}, session.run(whole).getFirst().toFloatArray(), backend);
                    assertArrayEquals(data.toFloatArray(), session.run(empty).getFirst().toFloatArray(), backend);
                    assertThrows(IllegalArgumentException.class, () -> session.run(repeated), backend);
                    assertThrows(IllegalArgumentException.class, () -> session.run(repeatedWhole), backend);
                }
        }
        OnnxConformance.checkNativeExport(wire, "native-runtime-scatter-tuples");
    }

    @Test void exportsRuntimeScatterProductPullbacksWithWholeSliceTuples() throws Exception {
        var base = Tensor.input(DataType.FLOAT32, Shape.of(4));
        var coordinates = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("coordinates")));
        var indexShape = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("index_rank")));
        var values = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("values")));
        var updateShape = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("update_rank")));
        var seed = Tensor.input(base.descriptor());
        var positions = RuntimeShapeOps.reshape(coordinates, indexShape, true);
        var updates = RuntimeShapeOps.reshape(values, updateShape, true);
        var product = base.scatterNd(positions, updates, ScatterReduction.MUL);
        var operands = List.of(base, coordinates, indexShape, values, updateShape);
        var body = FunctionBody.recomputing(operands, List.of(product));
        var vjp = RuntimeAutograd.vjp(body, 0, operands, seed, List.of(0, 3));
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(vjp)
                .withInputs(List.of(base, coordinates, indexShape, values, updateShape, seed)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("base", "coordinates", "index_shape", "values", "update_shape", "seed"), List.of("d_base", "d_values"));
        var path = directory.resolve("runtime-scatter-product-vjp.synmodel");
        Artifacts.save(path, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var cold = Artifacts.loadCurrent(path);
        var wire = directory.resolve("runtime-scatter-product-vjp.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var data = HostValue.floats(Shape.of(4), 2, 3, 5, 7);
        var weights = HostValue.floats(Shape.of(4), 1, 2, 3, 4);
        var byLane = new ArrayList<>(scatterInputs(data, new long[]{0, 0, 1, 1, 2, 2}, new long[]{6, 1},
                new float[]{4, -2, 0, 3, 0, 0}, 6));
        var whole = new ArrayList<>(scatterInputs(data, new long[0], new long[]{2, 0},
                new float[]{0, 3, 4, 1, 5, 0, -2, 1}, 2, 4));
        byLane.add(weights);
        whole.add(weights);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var candidate : List.of(cold, imported))
                try (var session = Execution.on(runtime).load(candidate).polymorphic().compileInference()) {
                    var result = session.run(byLane);
                    assertArrayEquals(new float[]{-8, 0, 0, 4}, result.getFirst().toFloatArray(), 0, backend);
                    assertArrayEquals(new float[]{-4, 8, 18, 0, 0, 0}, result.getLast().toFloatArray(), 0, backend);
                    result = session.run(whole);
                    assertArrayEquals(new float[]{0, 0, -24, 4}, result.getFirst().toFloatArray(), 0, backend);
                    assertArrayEquals(new float[]{10, 0, -30, 28, 0, 18, 60, 28}, result.getLast().toFloatArray(), 0, backend);
                }
        }
        OnnxConformance.checkNativeExport(wire, "native-runtime-scatter-product-vjp");
    }

    private static List<HostValue> scatterInputs(HostValue base, long[] positions, long[] indexShape,
                                                 float[] values, long... updateShape) {
        return List.of(base, HostValue.longs(Shape.of(positions.length), positions),
                HostValue.longs(Shape.of(indexShape.length), indexShape),
                HostValue.floats(Shape.of(values.length), values), HostValue.longs(Shape.of(updateShape.length), updateShape));
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void scatterElementsReplacementChecksDuplicatesWithinEachAxisSlice(boolean runtimeRank) throws Exception {
        var n = new DynamicDimension("batch");
        var q = new DynamicDimension("queries");
        var shape = Shape.ofDimensions(n, new StaticDimension(4));
        var slice = Shape.ofDimensions(n, q);
        var base = Tensor.input(DataType.FLOAT32, shape);
        var positions = Tensor.input(DataType.INT32, slice);
        var reducing = Tensor.input(DataType.INT32, slice);
        var patches = Tensor.input(DataType.FLOAT32, slice);
        var layout = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("rank")));
        var indices = runtimeRank ? RuntimeShapeOps.reshape(positions, layout, true) : positions;
        var inputs = runtimeRank ? List.of(base, positions, reducing, patches, layout) : List.of(base, positions, reducing, patches);
        var inputNames = runtimeRank ? List.of("base", "positions", "reducing", "patches", "shape")
                : List.of("base", "positions", "reducing", "patches");
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(base.scatterElements(indices, patches, -1),
                base.scatterElements(reducing, patches, -1, ScatterReduction.ADD))).withInputs(inputs), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of()).withPortNames(inputNames, List.of("replaced", "added"));
        var file = directory.resolve("scatter-elements.synmodel");
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(file);
        var wire = directory.resolve("scatter-elements.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);
        var data = HostValue.floats(Shape.of(2, 4), -0.0f, 2, 3, 4, 5, -0.0f, 7, 8);
        var idx = HostValue.ints(Shape.of(2, 3), 3, 1, 0, 1, 3, 2);
        var sum = HostValue.ints(Shape.of(2, 3), 2, 2, 3, 1, 1, 0);
        var values = HostValue.floats(Shape.of(2, 3), 10, 20, -0.0f, 30, 40, 50);
        var duplicate = HostValue.ints(Shape.of(2, 3), 3, 1, 3, 1, 3, 2);
        var replaced = HostValue.floats(data.descriptor().shape(), -0.0f, 20, 3, 10, 5, 30, 50, 40);
        var added = HostValue.floats(data.descriptor().shape(), -0.0f, 2, 33, 4, 55, 70, 7, 8);
        var args = elementUpdates(runtimeRank, data, idx, sum, values);
        var invalid = elementUpdates(runtimeRank, data, duplicate, sum, values);
        var noIndices = HostValue.ints(Shape.of(2, 0));
        var empty = elementUpdates(runtimeRank, data, noIndices, noIndices, HostValue.floats(Shape.of(2, 0)));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, imported))
                try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                    var actual = session.run(args);
                    assertArrayEquals(replaced.toByteArray(), actual.getFirst().toByteArray(), backend);
                    assertArrayEquals(added.toByteArray(), actual.getLast().toByteArray(), backend);
                    assertThrows(IllegalArgumentException.class, () -> session.run(invalid), backend);
                    for (var unchanged : session.run(empty)) assertArrayEquals(data.toByteArray(), unchanged.toByteArray(), backend);
                }
        }
        OnnxConformance.checkNativeExport(wire, runtimeRank ? "native-strict-scatter-elements-runtime" : "native-strict-scatter-elements");
    }

    private static List<HostValue> elementUpdates(boolean runtimeRank, HostValue base, HostValue indices,
                                                   HostValue reducing, HostValue patches) {
        return runtimeRank ? List.of(base, indices, reducing, patches,
                HostValue.longs(Shape.of(2), indices.descriptor().shape().toLongArray()))
                : List.of(base, indices, reducing, patches);
    }

    @Test void unbroadcastChecksActualTargetBeforeReshapingEmptyResults() throws Exception {
        var batches = new DynamicDimension("batches");
        var features = new DynamicDimension("features");
        var wanted = new DynamicDimension("wanted");
        var data = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(batches, new StaticDimension(3), features));
        var target = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(wanted, features));
        var outputs = List.of(data.sumToShape(target.descriptor().shape()),
                data.sumToShape(Shape.ofDimensions(new StaticDimension(3), features)));
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(List.of(data, target)),
                schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "target"), List.of("unbroadcast", "fixed")), StateSnapshot.of(schema, Map.of()));
        var saved = directory.resolve("unbroadcast.synmodel");
        Artifacts.save(saved, model);
        var cold = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("unbroadcast.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var full = HostValue.floats(Shape.of(2, 3, 2), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
        var same = HostValue.floats(Shape.of(3, 2), 0, 0, 0, 0, 0, 0);
        var singleton = HostValue.floats(Shape.of(1, 2), 0, 0);
        var expectedFixed = HostValue.floats(Shape.of(3, 2), 8, 10, 12, 14, 16, 18);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var representation : List.of(cold, imported))
                try (var session = Execution.on(runtime).load(representation).polymorphic().compileInference()) {
                    var summed = session.run(List.of(full, singleton));
                    assertArrayEquals(HostValue.floats(Shape.of(1, 2), 36, 42).toByteArray(), summed.get(0).toByteArray(), backend);
                    assertArrayEquals(expectedFixed.toByteArray(), summed.get(1).toByteArray(), backend);
                    assertThrows(IllegalArgumentException.class, () -> session.run(List.of(
                            HostValue.floats(Shape.of(2, 3, 0)), HostValue.floats(Shape.of(2, 0)))), backend);
                    var unchangedInner = session.run(List.of(full, same));
                    assertArrayEquals(expectedFixed.toByteArray(), unchangedInner.getFirst().toByteArray(), backend);
                    var zero = session.run(List.of(HostValue.floats(Shape.of(0, 3, 2)), singleton));
                    assertArrayEquals(singleton.toByteArray(), zero.get(0).toByteArray(), backend);
                    assertArrayEquals(same.toByteArray(), zero.get(1).toByteArray(), backend);
                }
        }
        OnnxConformance.checkNativeExport(wire, "native-unbroadcast");
    }

    @ParameterizedTest
    @EnumSource(names = {"SUM", "MEAN"})
    void exportsAndReimportsRuntimeReductionPullbackWithSignedAxes(Operation.ReduceKind kind) throws Exception {
        var data = Tensor.input(DataType.FLOAT32, Shape.of(2, 2));
        var axes = Tensor.input(DataType.INT64, Shape.of(1));
        var reduced = RuntimeShapeOps.reduce(data, axes, kind, false, true);
        float scale = kind == Operation.ReduceKind.MEAN ? 0.25f : 1f;
        var loss = reduced.mul(reduced).sum();
        var gradient = Autograd.grad(loss, data);
        var curvature = Autograd.grad(gradient.sum(), data);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(loss, gradient, curvature))
                .withInputs(List.of(data, axes)), schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "axes"), List.of("loss", "gradient", "curvature")), StateSnapshot.of(schema, Map.of()));
        var saved = directory.resolve("runtime-sum-gradient.synmodel");
        Artifacts.save(saved, model);
        var cold = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("runtime-sum-gradient.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var values = HostValue.floats(Shape.of(2, 2), 1, 2, 3, 4);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var representation : List.of(cold, imported))
                try (var session = Execution.on(runtime).load(representation).polymorphic().compileInference()) {
                    var row = session.run(List.of(values, HostValue.longs(Shape.of(1), -1)));
                    assertArrayEquals(new float[]{58 * scale}, row.get(0).toFloatArray(), backend);
                    assertArrayEquals(new float[]{6 * scale, 6 * scale, 14 * scale, 14 * scale}, row.get(1).toFloatArray(), backend);
                    float c = 4 * scale;
                    assertArrayEquals(new float[]{c, c, c, c}, row.get(2).toFloatArray(), backend);
                    var column = session.run(List.of(values, HostValue.longs(Shape.of(1), 0)));
                    assertArrayEquals(new float[]{52 * scale}, column.get(0).toFloatArray(), backend);
                    assertArrayEquals(new float[]{8 * scale, 12 * scale, 8 * scale, 12 * scale}, column.get(1).toFloatArray(), backend);
                    assertArrayEquals(new float[]{c, c, c, c}, column.get(2).toFloatArray(), backend);
                    assertThrows(IllegalArgumentException.class, () -> session.run(List.of(values, HostValue.longs(Shape.of(1), -3))), backend);
                }
        }
        OnnxConformance.checkNativeExport(wire, kind == Operation.ReduceKind.MEAN
                ? "native-runtime-mean-gradient" : "native-runtime-sum-gradient");
    }

    @Test void exportsRuntimeReductionExtremaPullbacksWithBothAxisRanks() throws Exception {
        var matrix = Shape.of(2, 3);
        var data = Tensor.input(DataType.FLOAT32, matrix);
        var axes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("axis_count")));
        var flat = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("seed_count")));
        var sizes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("seed_rank")));
        var seed = RuntimeShapeOps.reshape(flat, sizes, true);
        var low = RuntimeShapeOps.reduce(data, axes, Operation.ReduceKind.MIN, false, true);
        var high = RuntimeShapeOps.reduce(data, axes, Operation.ReduceKind.MAX, false, true);
        var gradient = List.of(Autograd.vjp(low, seed).get(data), Autograd.vjp(high, seed).get(data));
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(gradient).withInputs(List.of(data, axes, flat, sizes)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "axes", "seed", "seed_shape"), List.of("d_min", "d_max"));
        var nativeFile = directory.resolve("runtime-extrema-reduction.synmodel");
        Artifacts.save(nativeFile, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var cold = Artifacts.loadCurrent(nativeFile);
        var wire = directory.resolve("runtime-extrema-reduction.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var x = HostValue.floats(matrix, 3, 3, 1, -2, 5, -2);
        var row = List.of(x, HostValue.longs(Shape.of(1), -1), HostValue.floats(Shape.of(2), 6, 10),
                HostValue.longs(Shape.of(1), 2));
        var noAxes = List.of(HostValue.floats(matrix, Float.NaN, 2, 3, 4, 5, 6), HostValue.longs(Shape.of(0)),
                HostValue.floats(Shape.of(6), -1, 2, 3, 4, 5, 6), HostValue.longs(Shape.of(2), 2, 3));
        var wrongSeed = List.of(x, row.get(1), row.get(2), HostValue.longs(Shape.of(2), 1, 2));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(cold, imported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var result = session.run(row);
                assertArrayEquals(new float[]{0, 0, 6, 5, 0, 5}, result.getFirst().toFloatArray(), 0, backend);
                assertArrayEquals(new float[]{3, 3, 0, 0, 10, 0}, result.getLast().toFloatArray(), 0, backend);
                for (var gradientValue : session.run(noAxes))
                    assertArrayEquals(noAxes.get(2).toFloatArray(), gradientValue.toFloatArray(), 0, backend);
                assertThrows(IllegalArgumentException.class, () -> session.run(wrongSeed), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-runtime-reduction-extrema-vjp");
    }

    @Test void exportsDivisionFreeRuntimeProductPullback() throws Exception {
        var shape = Shape.ofDimensions(new DynamicDimension("rows"), new DynamicDimension("columns"));
        var data = Tensor.input(DataType.FLOAT32, shape);
        var axes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("axis_count")));
        var flat = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("seed_count")));
        var sizes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("seed_rank")));
        var seed = RuntimeShapeOps.reshape(flat, sizes, true);
        var reduced = RuntimeShapeOps.reduce(data, axes, Operation.ReduceKind.PROD, false, false);
        var grad = Autograd.vjp(reduced, seed).get(data);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(grad)).withInputs(List.of(data, axes, flat, sizes)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "axes", "seed", "seed_shape"), List.of("gradient"));
        var file = directory.resolve("runtime-product-adjoint.synmodel");
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var cold = Artifacts.loadCurrent(file);
        var wire = directory.resolve("runtime-product-adjoint.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var columns = List.of(HostValue.floats(Shape.of(3, 2), Float.POSITIVE_INFINITY, 0, 2, 4, 3, 7),
                HostValue.longs(Shape.of(1), 0), HostValue.floats(Shape.of(2), 5, -2), HostValue.longs(Shape.of(1), 2));
        var global = List.of(HostValue.floats(Shape.of(2, 2), 2, 0, 3, 4),
                HostValue.longs(Shape.of(0)), HostValue.floats(Shape.of(1), 3), HostValue.longs(Shape.of(0)));
        var empty = HostValue.floats(Shape.of(2, 0));
        var zeroLanes = List.of(empty, HostValue.longs(Shape.of(1), -1), HostValue.floats(Shape.of(2), 3, 4),
                HostValue.longs(Shape.of(1), 2));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(cold, imported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                assertArrayEquals(new float[]{30, -56, Float.POSITIVE_INFINITY, 0, Float.POSITIVE_INFINITY, 0},
                        session.run(columns).getFirst().toFloatArray(), 0, backend);
                assertArrayEquals(new float[]{0, 72, 0, 0}, session.run(global).getFirst().toFloatArray(), 0, backend);
                assertEquals(empty.descriptor(), session.run(zeroLanes).getFirst().descriptor(), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-runtime-reduce-product-vjp");
    }

    @Test void exportsCompositeRuntimeReductionPullbacksWithoutSkippingPointwiseSteps() throws Exception {
        var shape = Shape.of(2, 2);
        var data = Tensor.input(DataType.FLOAT32, shape);
        var axes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("axis_count")));
        var seeds = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("seed_count")));
        var sizes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("seed_rank")));
        var upstream = RuntimeShapeOps.reshape(seeds, sizes, true);
        var gradients = List.of(Operation.ReduceKind.L1, Operation.ReduceKind.L2, Operation.ReduceKind.LOG_SUM,
                        Operation.ReduceKind.LOG_SUM_EXP, Operation.ReduceKind.SUM_SQUARE).stream()
                .map(kind -> Autograd.vjp(RuntimeShapeOps.reduce(data, axes, kind, false, true), upstream).get(data)).toList();
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(gradients).withInputs(List.of(data, axes, seeds, sizes)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "axes", "seed", "seed_shape"), List.of("d_l1", "d_l2", "d_log", "d_lse", "d_square"));
        var file = directory.resolve("runtime-composite-reductions.synmodel");
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var cold = Artifacts.loadCurrent(file);
        var wire = directory.resolve("runtime-composite-reductions.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var x = HostValue.floats(shape, -3, 4, 0, 0);
        var row = List.of(x, HostValue.longs(Shape.of(1), -1), HostValue.floats(Shape.of(2), 10, -6), HostValue.longs(Shape.of(1), 2));
        var none = List.of(x, HostValue.longs(Shape.of(0)), HostValue.floats(Shape.of(4), 6, -8, 1, -2), HostValue.longs(Shape.of(2), 2, 2));
        float logistic = (float) (10 / (1 + Math.exp(7))), inf = Float.POSITIVE_INFINITY;
        var expectedRow = List.of(new float[]{-10, 10, 0, 0}, new float[]{-6, 8, 0, 0}, new float[]{10, 10, -inf, -inf},
                new float[]{logistic, 10 - logistic, -3, -3}, new float[]{-60, 80, 0, 0});
        var expectedNone = List.of(new float[]{-6, -8, 0, 0}, new float[]{-6, -8, 0, 0}, new float[]{-2, -2, inf, -inf},
                new float[]{6, -8, 1, -2}, new float[]{-36, -64, 0, 0});
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(cold, imported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var alongRows = session.run(row);
                var noAxes = session.run(none);
                for (int k = 0; k < gradients.size(); k++) {
                    assertArrayEquals(expectedRow.get(k), alongRows.get(k).toFloatArray(), 2e-6f, backend + " output " + k);
                    assertArrayEquals(expectedNone.get(k), noAxes.get(k).toFloatArray(), 2e-6f, backend + " output " + k);
                }
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-runtime-composite-reduction-vjp");
    }

    @Test void exportsExactLengthSliceAndItsPullbackOnSymbolicAxes() throws Exception {
        var shape = Shape.ofDimensions(new DynamicDimension("rows"), new DynamicDimension("columns"));
        var input = Tensor.input(DataType.FLOAT32, shape);
        var selected = input.sliceByLength(new long[]{2, 1}, new long[]{2, 2}, new int[]{0, 1}, new long[]{-2, 2});
        var seed = Tensor.input(selected.descriptor());
        var derivative = Autograd.vjp(selected, seed).get(input);
        var schema = new StateSchema(List.of());
        var program = StateCapture.capture(CaptureRequest.forward(List.of(selected, derivative))
                .withInputs(List.of(input, seed)), schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(program, Optional.empty(), Map.of()),
                StateSnapshot.of(schema, Map.of()));
        var file = directory.resolve("checked-slice.onnx");
        Onnx.write(file, model);
        var data = HostValue.floats(Shape.of(3, 4), 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
        var cotangent = HostValue.floats(Shape.of(2, 2), 13, 19, 23, 29);
        var shortRows = HostValue.floats(Shape.of(3, 3), 0, 1, 2, 3, 4, 5, 6, 7, 8);
        var reimported = Onnx.read(file);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var artifact : List.of(model, reimported))
                try (var session = Execution.on(runtime).load(artifact).polymorphic().compileInference()) {
                    var result = session.run(List.of(data, cotangent));
                    assertArrayEquals(new float[]{9, 11, 1, 3}, result.getFirst().toFloatArray(), backend);
                    assertEquals(data.descriptor(), result.getLast().descriptor(), backend);
                    assertArrayEquals(new float[]{0, 23, 0, 29, 0, 0, 0, 0, 0, 13, 0, 19},
                            result.getLast().toFloatArray(), backend);
                    assertThrows(IllegalArgumentException.class, () -> session.run(List.of(shortRows, cotangent)), backend);
                }
        }
    }

    @Test void emptyCropStillRejectsAnOriginBeyondTheSymbolicExtent() throws Exception {
        var data = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("rows"), new StaticDimension(3)));
        var crop = data.cropToShape(Shape.of(0, 2), Shape.of(1, 1));
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(crop)).withInputs(List.of(data)),
                schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var file = directory.resolve("checked-crop.onnx");
        Onnx.write(file, model);
        var imported = Onnx.read(file);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var artifact : List.of(model, imported))
                try (var session = Execution.on(runtime).load(artifact).polymorphic().compileInference()) {
                    var boundary = HostValue.floats(Shape.of(1, 3), 3, 5, 7);
                    assertEquals(Shape.of(0, 2), session.run(List.of(boundary)).getFirst().descriptor().shape(), backend);
                    assertThrows(IllegalArgumentException.class, () -> session.run(List.of(HostValue.floats(Shape.of(0, 3)))), backend);
                }
        }
    }

    @Test void movesLogicalFloatAndNarrowIntegerCodesWithoutCanonicalizingUntouchedValues() throws Exception {
        var shape = Shape.of(4);
        var mask = Tensor.input(DataType.BOOL, shape);
        var indices = Tensor.input(DataType.INT64, Shape.of(2));
        var formats = List.of(
                new Codes(new TensorDescriptor(EncodedDataType.FLOAT8E5M2, shape), new int[]{0x7e, 0x80, 0xfc, 0}, 0x7d),
                new Codes(new TensorDescriptor(EncodedDataType.FLOAT8E8M0, shape), new int[]{255, 0, 1, 254}, 127),
                new Codes(new TensorDescriptor(EncodedDataType.FLOAT4E2M1, shape), new int[]{8, 7, 0, 15}, 3),
                new Codes(new TensorDescriptor(EncodedDataType.FLOAT6E2M3, shape), new int[]{32, 63, 0, 31}, 5),
                new Codes(new TensorDescriptor(EncodedDataType.FLOAT6E3M2, shape), new int[]{32, 63, 0, 31}, 9),
                new Codes(new TensorDescriptor(NarrowInteger.UINT2, shape), new int[]{3, 0, 2, 1}, 1),
                new Codes(new TensorDescriptor(NarrowInteger.INT4, shape), new int[]{-8, -1, 0, 7}, -3));
        var inputs = new ArrayList<>(List.of(mask, indices));
        var args = new ArrayList<>(List.of(HostValue.copyOf(mask.descriptor(), new byte[]{1, 1, 0, 0}),
                HostValue.longs(Shape.of(2), 3, 0)));
        var outputs = new ArrayList<Tensor>();
        var inputNames = new ArrayList<>(List.of("mask", "indices"));
        var outputNames = new ArrayList<String>();
        var expected = new ArrayList<int[]>();
        for (var format : formats) {
            var base = Tensor.input(format.type());
            var patch = Tensor.input(format.type().withShape(Shape.of(1)));
            int index = expected.size() / 4;
            inputNames.add("base" + index);
            inputNames.add("patch" + index);
            outputNames.add("chosen" + index);
            outputNames.add("strided" + index);
            outputNames.add("indexed" + index);
            outputNames.add("shape" + index);
            inputs.add(base);
            inputs.add(patch);
            args.add(HostValue.copyOf(base.descriptor(), MemorySegment.ofArray(format.base())));
            args.add(HostValue.copyOf(patch.descriptor(), MemorySegment.ofArray(new int[]{format.patch()})));
            var updated = base.sliceUpdate(patch, Shape.of(1));
            var chosen = Tensor.where(mask, updated, base.flip(0));
            var crop = chosen.cropToShape(Shape.of(2), Shape.of(1));
            var strided = crop.sliceUpdate(patch, new long[]{1}, new int[]{0}, new long[]{-2});
            var coordinates = indices.expandDims(1);
            var edited = base.scatterElements(indices, crop, 0).scatterNd(
                    coordinates.sliceByLength(new long[]{0}, new long[]{1}, new int[]{0}, new long[]{1}),
                    base.gatherElements(indices.sliceByLength(new long[]{1}, new long[]{1}, new int[]{0}, new long[]{1}), 0));
            var gathered = Tensor.concat(0, edited.gatherNd(coordinates), edited.select(0, 2).expand(2));
            var indexed = Tensor.stack(0, gathered, base.gather(indices, 0).tile(2)).permute(1, 0).reshape(Shape.of(2, 4));
            outputs.add(chosen);
            outputs.add(strided);
            outputs.add(indexed);
            outputs.add(RuntimeShapeOps.shape(indexed).cast(DataType.INT32));
            expected.add(new int[]{format.base()[0], format.patch(), format.base()[1], format.base()[0]});
            expected.add(new int[]{format.patch(), format.patch()});
            var original = format.base();
            expected.add(new int[]{original[0], original[3], original[1], original[0], original[2], original[3], original[2], original[0]});
            expected.add(new int[]{2, 4});
        }
        var state = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), state, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(inputNames, outputNames),
                StateSnapshot.of(state, Map.of()));
        var saved = directory.resolve("logical-movement.synmodel");
        Artifacts.save(saved, model);
        var cold = Artifacts.load(saved);
        var file = directory.resolve("logical-movement.onnx");
        Onnx.write(file, cold);
        var imported = Onnx.read(file);
        var descriptors = outputs.stream().map(Tensor::descriptor).toList();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var artifact : List.of(cold, imported))
                try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                    var values = session.run(args);
                    assertEquals(descriptors, values.stream().map(HostValue::descriptor).toList(), backend);
                    for (int i = 0; i < expected.size(); i++)
                        assertArrayEquals(expected.get(i), values.get(i).toIntArray(), backend + " output " + i);
                }
        }
        OnnxConformance.checkNativeExport(file, "native-logical-movement");
    }

    private record Codes(TensorDescriptor type, int[] base, int patch) {}
}
