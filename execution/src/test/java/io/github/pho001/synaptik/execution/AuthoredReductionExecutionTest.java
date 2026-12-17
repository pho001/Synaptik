package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class AuthoredReductionExecutionTest {
    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void editsSignedIntegerSumAxesAndKeepDimensionsOnDisk(String provider, @TempDir Path temp) throws Exception {
        var matrix = Shape.of(2, 3);
        var input = new TensorDescriptor(DataType.INT64, matrix);
        int[] axes = {1, -2}; // Neither the signed axes nor the normalized axes are in ascending order.
        var builder = Model.builder().inputExact(input).precision(PrecisionPolicy.MIXED_BFLOAT16)
                .named("total").sum(axes, false);
        axes[0] = 0;
        var model = builder.build();
        var path = temp.resolve("reduction.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));

        var original = Artifacts.open(path);
        var revision = ModelRevision.open(original.artifact());
        var declared = sumUse(revision);
        var useId = declared.useId().orElseThrow();
        assertEquals("[1, -2]", declared.attributes().get("axes"));
        assertEquals("false", declared.attributes().get("keepDimensions"));

        var edited = revision.withReductionAxes(useId, new int[]{-2}, true).build(true).artifact();
        Artifacts.replace(path, original.version(), edited);
        var restored = Artifacts.open(path);
        var reopened = ModelRevision.open(restored.artifact());
        var editedUse = sumUse(reopened);
        assertEquals(useId, editedUse.useId().orElseThrow());
        assertEquals("[-2]", editedUse.attributes().get("axes"));
        assertEquals("true", editedUse.attributes().get("keepDimensions"));

        var empty = reopened.withReductionAxes(useId, new int[0], true).build(true).artifact();
        Artifacts.replace(path, restored.version(), empty);
        var identity = Artifacts.load(path);
        var emptyUse = sumUse(ModelRevision.open(identity));
        assertEquals(useId, emptyUse.useId().orElseThrow());
        assertEquals("[]", emptyUse.attributes().get("axes"));

        long large = 9_007_199_254_740_993L; // One above the largest consecutively representable FLOAT64 integer.
        var originalData = HostValue.longs(matrix, large, -2, 4, -11, 6, 8);
        var editedData = HostValue.longs(matrix, -7, large, 9, 12, -6, -13);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var execution = Execution.on(runtime);
            assertSum(execution, original.artifact(), originalData, Shape.scalar(), large + 5);
            assertSum(execution, restored.artifact(), editedData, Shape.of(1, 3), 5, large - 6, -4);
            assertSum(execution, identity, editedData, matrix, -7, large, 9, 12, -6, -13);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void rewritesATruncatingUnsignedMeanToAndFromAnEmptyAxisList(String provider, @TempDir Path temp) throws Exception {
        var shape = Shape.of(2, 2);
        var descriptor = new TensorDescriptor(EncodedDataType.UINT64, shape);
        var original = Model.builder().inputExact(descriptor).named("total").mean(1, false).named("after").identity().build();
        var path = temp.resolve("unsigned-mean.synmodel");
        Artifacts.save(path, ModelPreparation.inference(original, original.initialState()));
        var revision = ModelRevision.open(Artifacts.load(path));
        var id = sumUse(revision).useId().orElseThrow();
        var identity = revision.withReductionAxes(id, new int[0], true).build(true).artifact();
        var identityPath = temp.resolve("unsigned-empty.synmodel");
        Artifacts.save(identityPath, identity);
        var empty = ModelRevision.open(Artifacts.load(identityPath));
        assertEquals(id, sumUse(empty).useId().orElseThrow());
        var columns = empty.withReductionAxes(id, new int[]{-2}, true).build(true).artifact();
        var columnsPath = temp.resolve("unsigned-columns.synmodel");
        Artifacts.save(columnsPath, columns);
        var reopened = Artifacts.load(columnsPath);

        var lanes = HostValue.longs(shape, -1, 4, -3, 10);
        var input = HostValue.copyOf(descriptor, lanes.toByteArray());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var execution = Execution.on(runtime);
            try (var session = execution.load(Artifacts.load(path)).compileInference()) {
                var out = session.run(List.of(input)).getFirst();
                assertEquals(new TensorDescriptor(EncodedDataType.UINT64, Shape.of(2)), out.descriptor());
                assertArrayEquals(new long[]{Long.MIN_VALUE + 1, Long.MIN_VALUE + 3}, out.toLongArray());
            }
            try (var session = execution.load(Artifacts.load(identityPath)).compileInference()) {
                var out = session.run(List.of(input)).getFirst();
                assertEquals(descriptor, out.descriptor());
                assertArrayEquals(lanes.toByteArray(), out.toByteArray());
            }
            try (var session = execution.load(reopened).compileInference()) {
                var out = session.run(List.of(input)).getFirst();
                assertEquals(new TensorDescriptor(EncodedDataType.UINT64, Shape.of(1, 2)), out.descriptor());
                assertArrayEquals(new long[]{-2, 7}, out.toLongArray());
            }
        }
    }

    @Test
    void changesAnEmptySumAfterACastWithTheSameOutputDescriptor(@TempDir Path temp) throws Exception {
        var shape = Shape.of(2, 3);
        var model = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT64, shape))
                .named("convert").cast(DataType.FLOAT32).named("total").sum(new int[0], false).build();
        var original = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var path = temp.resolve("reduction-after-cast.synmodel");
        Artifacts.save(path, original.withReductionAxes(sumUse(original).useId().orElseThrow(), new int[]{1}, false)
                .build(true).artifact());
        var reopened = Artifacts.load(path);
        assertEquals(original.definition().children().getFirst().layer(),
                ModelRevision.open(reopened).definition().children().getFirst().layer());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(reopened).compileInference()) {
            var out = session.run(List.of(HostValue.doubles(shape, 1, -3, 5, 6, 8, 1))).getFirst();
            assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(2)), out.descriptor());
            assertArrayEquals(new float[]{3, 15}, out.toFloatArray());
        }
    }

    @Test
    void updatesAReusableChildsPublishedShapeWhenChangingItsReductionAxes(@TempDir Path temp) throws Exception {
        var shape = Shape.of(2, 3);
        var input = new TensorDescriptor(DataType.FLOAT32, shape);
        var child = Model.builder().input(input).named("sum").sum(1, false).build();
        var model = Model.builder().input(input).then("block", child).build();
        var path = temp.resolve("reduction-in-child.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var opened = Artifacts.open(path);
        var original = ModelRevision.open(opened.artifact());
        var id = find(original.definition(), "block/sum").useId().orElseThrow();
        Artifacts.replace(path, opened.version(), original.withReductionAxes(id, new int[]{0}, false).build(true).artifact());
        var reopened = Artifacts.load(path);
        var revision = ModelRevision.open(reopened);
        assertEquals(id, find(revision.definition(), "block/sum").useId().orElseThrow());
        var output = new TensorDescriptor(DataType.FLOAT32, Shape.of(3));
        assertEquals(List.of(output), find(revision.definition(), "block/model").layer().outputs());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(reopened).compileInference()) {
            var out = session.run(List.of(HostValue.floats(shape, 1, 2, 3, 4, 5, 6))).getFirst();
            assertEquals(output, out.descriptor());
            assertArrayEquals(new float[]{5, 7, 9}, out.toFloatArray());
        }
    }

    @Test
    void separatesAnExplicitUpstreamCastFromALaterAutocastWithIdenticalPorts(@TempDir Path temp) throws Exception {
        var shape = Shape.of(2, 3);
        var model = Model.builder().inputExact(new TensorDescriptor(DataType.BFLOAT16, shape))
                .precision(PrecisionPolicy.MIXED_BFLOAT16)
                .named("widen").cast(DataType.FLOAT32).named("narrow").cast(DataType.BFLOAT16)
                .named("total").min(new int[0], false).named("average").mean(0, false).build();
        var original = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var path = temp.resolve("reduction-between-casts.synmodel");
        Artifacts.save(path, original.withReductionAxes(sumUse(original).useId().orElseThrow(), new int[]{1}, true)
                .build(true).artifact());
        var reopened = Artifacts.load(path);
        var edited = ModelRevision.open(reopened);
        assertEquals(find(original.definition(), "widen").anchor(), find(edited.definition(), "widen").anchor());
        assertEquals(find(original.definition(), "widen").layer(), find(edited.definition(), "widen").layer());
        var data = HostValue.fromNestedArray(DataType.BFLOAT16, new float[]{2, -4, 8, 7, 9, 10}).reshape(shape);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(reopened).compileInference()) {
            var out = session.run(List.of(data)).getFirst();
            assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(1)), out.descriptor());
            assertArrayEquals(new float[]{1.5f}, out.toFloatArray());
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void editsAMixedBfloatMeanWithoutDiscardingTheEnclosingScanHistories(boolean descriptorBefore, @TempDir Path temp) throws Exception {
        var slice = new TensorDescriptor(DataType.BFLOAT16, Shape.of(2, 2));
        var input = slice.withShape(Shape.of(2, 2, 2));
        var step = Model.builder().inputExact(slice).precision(PrecisionPolicy.MIXED_BFLOAT16)
                .named("mean").mean(0, false).build();
        var builder = Model.builder().inputExact(input).precision(PrecisionPolicy.MIXED_BFLOAT16);
        if (descriptorBefore) builder.named("prior").onesLike();
        var model = builder.scan("map", step).build();
        var originalPath = temp.resolve("mean-scan.synmodel");
        Artifacts.save(originalPath, ModelPreparation.inference(model, model.initialState()));
        var original = ModelRevision.open(Artifacts.load(originalPath));
        var use = find(original.definition(), "map/step/mean");
        var id = use.useId().orElseThrow();
        var path = temp.resolve("edited-mean-scan.synmodel");
        Artifacts.save(path, original.withReductionAxes(id, new int[]{1}, false).build(true).artifact());
        var reopened = Artifacts.load(path);
        var restored = ModelRevision.open(reopened);
        var after = find(restored.definition(), "map/step/mean");
        assertEquals(id, after.useId().orElseThrow());
        assertEquals("[1]", after.attributes().get("axes"));
        if (descriptorBefore) org.junit.jupiter.api.Assertions.assertNotEquals(use.anchor().orElseThrow().region(),
                after.anchor().orElseThrow().region());
        var beforeHistory = historyDescriptors(original, use);
        assertEquals(beforeHistory, historyDescriptors(restored, after));

        var data = HostValue.fromNestedArray(DataType.BFLOAT16, new float[]{1, 3, 5, 11, 3, 7, 13, 9})
                .reshape(input.shape());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(reopened).compileInference()) {
            var out = session.run(List.of(data)).getFirst();
            assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2)), out.descriptor());
            assertArrayEquals(descriptorBefore ? new float[]{1, 1, 1, 1} : new float[]{2, 8, 5, 11}, out.toFloatArray());
        }
    }

    private static List<TensorDescriptor> historyDescriptors(ModelRevision revision, ModelStructure use) {
        var scope = use.anchor().orElseThrow().region().getFirst();
        var scan = (GraphOperation.Scan) revision.authoredSource().orElseThrow().graph()
                .node(scope.enclosingNode()).operation();
        return scan.body().residuals().stream().map(id -> scan.body().graph().value(id).descriptor()).toList();
    }

    private static ModelStructure find(ModelStructure node, String name) {
        if (node.layer().name().equals(name)) return node;
        for (var child : node.children()) {
            var found = find(child, name);
            if (found != null) return found;
        }
        return null;
    }

    @Test
    void explicitCastControlsMeanInputsAndMixedPrecisionWidensBfloat16Output() {
        var input = Tensor.input(DataType.FLOAT64, Shape.of(2, 2));
        var data = HostValue.doubles(input.descriptor().shape(), 257, 1, -3, -4);
        var mixedFloat = meanAfterCast(input, PrecisionPolicy.MIXED_BFLOAT16, DataType.FLOAT32);
        var mixedBfloat = meanAfterCast(input, PrecisionPolicy.MIXED_BFLOAT16, DataType.BFLOAT16);
        var pureBfloat = meanAfterCast(input, PrecisionPolicy.BFLOAT16, DataType.BFLOAT16);

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var results = Execution.on(runtime).compute(List.of(mixedFloat, mixedBfloat, pureBfloat), Map.of(input, data));
            var shape = Shape.of(2, 1);
            float[] floatMean = {(257f + 1f) / 2f, (-3f - 4f) / 2f};
            // BFLOAT16 rounds the halfway input 257 down to the even 256 before the mean.
            float[] bfloatMean = {(256f + 1f) / 2f, (-3f - 4f) / 2f};
            assertEquals(new TensorDescriptor(DataType.FLOAT32, shape), results.get(0).descriptor());
            assertArrayEquals(floatMean, results.get(0).toFloatArray());
            assertEquals(new TensorDescriptor(DataType.FLOAT32, shape), results.get(1).descriptor());
            assertArrayEquals(bfloatMean, results.get(1).toFloatArray());
            var expectedPure = HostValue.fromNestedArray(DataType.BFLOAT16, bfloatMean).reshape(shape);
            assertEquals(expectedPure.descriptor(), results.get(2).descriptor());
            assertArrayEquals(expectedPure.toByteArray(), results.get(2).toByteArray());
        }
    }

    private static Tensor meanAfterCast(Tensor input, PrecisionPolicy policy, DataType castType) {
        return Model.builder().inputExact(input.descriptor()).precision(policy).cast(castType)
                .mean(-1, true).build().forward(input);
    }

    private static ModelStructure sumUse(ModelRevision revision) {
        return revision.definition().children().stream().filter(use -> use.layer().name().equals("total"))
                .findFirst().orElseThrow();
    }

    private static void assertSum(Execution execution, ModelArtifact artifact, HostValue input, Shape shape, long... values) {
        try (var session = execution.load(artifact).compileInference()) {
            var output = session.run(List.of(input)).getFirst();
            assertEquals(new TensorDescriptor(DataType.INT64, shape), output.descriptor());
            assertArrayEquals(values, output.toLongArray());
        }
    }
}
