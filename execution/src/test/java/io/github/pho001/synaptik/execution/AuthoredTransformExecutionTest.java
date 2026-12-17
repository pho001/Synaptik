package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.List;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

class AuthoredTransformExecutionTest {
    private static final long LARGE = 9_007_199_254_740_993L;

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void editsSignedSliceBoundsAndRunsThePersistedNegativeStride(String backend, @TempDir Path temp) throws Exception {
        var data = HostValue.longs(Shape.of(2, 5), LARGE, 11, 12, 13, -LARGE, 20, 21, 22, 23, 24);
        var model = Model.builder().inputExact(data.descriptor()).precision(PrecisionPolicy.MIXED_BFLOAT16)
                .named("window").sliceAxis(-1, -4, -1, 2).build();
        var original = save(temp.resolve("slice.synmodel"), model);
        var revision = reopen(original);
        var id = use(revision, "window").useId().orElseThrow();
        var edited = save(temp.resolve("reverse-slice.synmodel"), revision.withSliceRange(id, -1, -1, -6, -2));

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            assertInference(execution, original, List.of(data), HostValue.longs(Shape.of(2, 2), 11, 13, 21, 23));
            assertInference(execution, edited, List.of(data),
                    HostValue.longs(Shape.of(2, 3), -LARGE, 12, LARGE, 24, 22, 20));
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void unrankedPermuteKeepsItsUseAndCanChangeTheLayoutAfterReopening(String backend, @TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.unranked());
        var model = Model.builder().inputExact(input).named("swap").permute(1, 0).build();
        var original = save(temp.resolve("unranked-permute.synmodel"), model);
        var revision = reopen(original);
        var id = use(revision, "swap").useId().orElseThrow();
        var edited = save(temp.resolve("unranked-permute-edited.synmodel"), revision.withTransformAxes(id, 0, 1));
        assertEquals(id, use(reopen(edited), "swap").useId().orElseThrow());

        var data = HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            assertInference(execution, original, List.of(data), HostValue.floats(Shape.of(3, 2), 1, 4, 2, 5, 3, 6));
            assertInference(execution, edited, List.of(data), data);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void persistsExactInt64FillEditsAndAnIndependentTargetShape(String backend, @TempDir Path temp) throws Exception {
        var data = HostValue.floats(Shape.scalar(), Float.NaN);
        var model = Model.builder().inputExact(data.descriptor()).precision(PrecisionPolicy.MIXED_BFLOAT16)
                .named("constant").full(Shape.of(2), ScalarValue.int64(LARGE)).build();
        var original = save(temp.resolve("full.synmodel"), model);
        var revision = reopen(original);
        var id = use(revision, "constant").useId().orElseThrow();
        var changed = save(temp.resolve("full-value.synmodel"), revision.withFillValue(id, ScalarValue.int64(-LARGE)));
        var resized = save(temp.resolve("full-shape.synmodel"), reopen(changed).withTransformShape(id, Shape.of(1, 3)));

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            assertInference(execution, original, List.of(data), HostValue.longs(Shape.of(2), LARGE, LARGE));
            assertInference(execution, changed, List.of(data), HostValue.longs(Shape.of(2), -LARGE, -LARGE));
            assertInference(execution, resized, List.of(data), HostValue.longs(Shape.of(1, 3), -LARGE, -LARGE, -LARGE));
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reshapesExactScalarAndZeroExtentInputsThroughDisk(String backend, @TempDir Path temp) throws Exception {
        var scalar = HostValue.longs(Shape.scalar(), -LARGE);
        var empty = HostValue.longs(Shape.of(2, 0, 3));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            assertReshape(execution, temp, "scalar", scalar, HostValue.longs(Shape.of(1, 1), -LARGE), scalar);
            assertReshape(execution, temp, "empty", empty, HostValue.longs(Shape.of(3, 0)), HostValue.longs(Shape.of(0, 6)));
        }
    }

    @ParameterizedTest
    @CsvSource({"xla, false", "xla, true", "iree, false", "iree, true"})
    void followsGatherAxisAndRebindsOnlyTheDescriptor(String backend, boolean ones, @TempDir Path temp) throws Exception {
        var matrix = Shape.of(2, 3);
        var side = Shape.of(4);
        var symbolicSide = Shape.ofDimensions(new DynamicDimension("items"));
        var indices = HostValue.longs(Shape.of(1), 1);
        var builder = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT32, matrix))
                .input("ids", indices.descriptor()).input("side", new TensorDescriptor(DataType.INT64, symbolicSide))
                .named("selected").gather("ids", 1).named("constant");
        var model = (ones ? builder.onesLike() : builder.zerosLike()).build();
        var original = save(temp.resolve("like.synmodel"), model);
        var before = reopen(original);
        var gather = use(before, "selected").useId().orElseThrow();
        var fill = use(before, "constant").useId().orElseThrow();
        assertDescriptorReference(before, fill, use(before, "selected").anchor().orElseThrow());

        var movedFile = save(temp.resolve("like-moved-axis.synmodel"), before.withGatherAxis(gather, 0));
        var moved = reopen(movedFile);
        assertDescriptorReference(moved, fill, use(moved, "selected").anchor().orElseThrow());
        var reboundFile = save(temp.resolve("like-rebound.synmodel"),
                moved.withDescriptorReference(fill, inputAnchor(moved, "side")));
        var rebound = reopen(reboundFile);
        assertDescriptorReference(rebound, fill, inputAnchor(rebound, "side"));
        assertEquals(new TensorDescriptor(DataType.INT64, symbolicSide), use(rebound, "constant").layer().outputs().getFirst());

        var nan = Float.NaN;
        var nanInputs = List.of(HostValue.floats(matrix, nan, nan, nan, nan, nan, nan), indices,
                HostValue.longs(side, LARGE, -3, 7, -LARGE));
        var otherInputs = List.of(HostValue.floats(matrix, 8, -3, 7, -2, 13, -43), indices,
                HostValue.longs(side, 8, -41, 0, 12));
        int value = ones ? 1 : 0;
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            assertInference(execution, original, nanInputs, otherInputs, HostValue.floats(Shape.of(2, 1), value, value));
            assertInference(execution, movedFile, nanInputs, otherInputs, HostValue.floats(Shape.of(1, 3), value, value, value));
            assertInference(execution, reboundFile, nanInputs, otherInputs, HostValue.longs(side, value, value, value, value));
            var shorter = Shape.of(2);
            assertInference(execution, reboundFile, List.of(nanInputs.getFirst(), indices, HostValue.longs(shorter, -1, 7)),
                    HostValue.longs(shorter, value, value));
        }
    }

    @Test
    void followsLinearWidthThroughPersistedOnesLike(@TempDir Path temp) throws Exception {
        var data = HostValue.floats(Shape.of(2, 3), 1, -2, 3, 4, 5, -6);
        var model = Model.builder().inputExact(data.descriptor())
                .named("projection").linear(4).named("constant").onesLike().build();
        var original = reopen(save(temp.resolve("linear-like.synmodel"), model));
        var projection = use(original, "projection").useId().orElseThrow();
        var resized = save(temp.resolve("linear-like-wider.synmodel"), original.withLinearWidth(projection, 5));

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            assertInference(Execution.on(runtime), resized, List.of(data),
                    HostValue.floats(Shape.of(2, 5), 1, 1, 1, 1, 1, 1, 1, 1, 1, 1));
        }
    }

    @Test
    void editsDefaultFlattenAxesAndBypassesExplicitCastThroughDisk(@TempDir Path temp) throws Exception {
        var data = HostValue.doubles(Shape.of(2, 2, 2), 16_777_217, -2, 3, 4, 5, 6, 7, 8);
        var model = Model.builder().inputExact(data.descriptor()).precision(PrecisionPolicy.FLOAT64)
                .named("flatten").flatten().named("convert").cast(DataType.FLOAT32).build();
        var original = save(temp.resolve("flatten-cast.synmodel"), model);
        var revision = reopen(original);
        var flatten = use(revision, "flatten").useId().orElseThrow();
        var edited = save(temp.resolve("flatten-new-axes.synmodel"), revision.withTransformAxes(flatten, 0, 1));
        var reopened = reopen(edited);
        var cast = use(reopened, "convert").useId().orElseThrow();
        var flattened = use(reopened, "flatten").anchor().orElseThrow();
        var bypassed = save(temp.resolve("flatten-without-cast.synmodel"), reopened.withoutUse(cast, flattened));
        var widened = save(temp.resolve("flatten-new-cast.synmodel"), reopened.withCastType(cast, DataType.FLOAT64));

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            assertInference(execution, original, List.of(data),
                    HostValue.floats(Shape.of(2, 4), 16_777_216, -2, 3, 4, 5, 6, 7, 8));
            assertInference(execution, edited, List.of(data),
                    HostValue.floats(Shape.of(4, 2), 16_777_216, -2, 3, 4, 5, 6, 7, 8));
            assertInference(execution, bypassed, List.of(data),
                    HostValue.doubles(Shape.of(4, 2), 16_777_217, -2, 3, 4, 5, 6, 7, 8));
            assertInference(execution, widened, List.of(data),
                    HostValue.doubles(Shape.of(4, 2), 16_777_217, -2, 3, 4, 5, 6, 7, 8));
        }
    }

    @Test
    void retypingAnOuterConditionalKeepsTheMovedInnerConditionalAndItsAnchors(@TempDir Path temp) throws Exception {
        var shape = Shape.of(2, 3);
        var selected = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1));
        var identity = Model.builder().inputExact(selected).expandDims(0).squeeze(0).named("kept").identity().build();
        var predicate = Model.builder().inputExact(selected).named("flag").full(Shape.scalar(), ScalarValue.bool(true)).build();
        var yes = Model.builder().inputExact(selected).named("ones").onesLike()
                .conditional("inner", predicate, identity, identity).build();
        var no = Model.builder().inputExact(selected).named("zeros").zerosLike().build();
        var indices = HostValue.longs(Shape.of(1), 1);
        var model = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT32, shape))
                .input("idx", indices.descriptor()).named("pick").gather("idx", 1)
                .conditional("outer", predicate, yes, no)
                .build();
        var original = reopen(save(temp.resolve("nested-conditional-fills.synmodel"), model));
        var id = use(original, "pick").useId().orElseThrow();
        var edited = save(temp.resolve("nested-conditional-fills-edited.synmodel"), original.withGatherAxis(id, 0));
        var reopened = reopen(edited);
        var left = nestedUseNamed(original.definition(), "/kept");
        var right = nestedUseNamed(reopened.definition(), "/kept");
        assertEquals(left.useId(), right.useId());
        assertNotEquals(left.anchor().orElseThrow().region(), right.anchor().orElseThrow().region());
        assertEquals(List.of(selected.withShape(Shape.of(1, 3))), right.layer().outputs());
        var values = HostValue.floats(shape, Float.NaN, 2, 3, 4, Float.NaN, 6);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            assertInference(Execution.on(runtime), edited, List.of(values, indices), HostValue.floats(Shape.of(1, 3), 1, 1, 1));
        }
    }

    private static ModelStructure nestedUseNamed(ModelStructure scope, String suffix) {
        var pending = new ArrayDeque<ModelStructure>();
        pending.add(scope);
        while (!pending.isEmpty()) {
            var next = pending.removeFirst();
            if (next.anchor().isPresent() && next.layer().name().endsWith(suffix)) return next;
            pending.addAll(next.children());
        }
        throw new AssertionError("Missing nested use " + suffix);
    }

    private static void assertReshape(Execution execution, Path temp, String name, HostValue input,
                                      HostValue originalOutput, HostValue editedOutput) throws Exception {
        var model = Model.builder().inputExact(input.descriptor()).precision(PrecisionPolicy.MIXED_BFLOAT16)
                .named("reshape").reshape(originalOutput.descriptor().shape()).build();
        var original = save(temp.resolve(name + ".synmodel"), model);
        var revision = reopen(original);
        var id = use(revision, "reshape").useId().orElseThrow();
        var edited = save(temp.resolve(name + "-edited.synmodel"),
                revision.withTransformShape(id, editedOutput.descriptor().shape()));
        assertInference(execution, original, List.of(input), originalOutput);
        assertInference(execution, edited, List.of(input), editedOutput);
    }

    private static void assertDescriptorReference(ModelRevision revision, UUID fill, Anchor reference) {
        var use = use(revision, "constant");
        assertEquals(fill, use.useId().orElseThrow());
        var inlet = use.children().stream().filter(child -> child.layer().kind().equals("ScopeInput"))
                .findFirst().orElseThrow().anchor().orElseThrow();
        var ports = new AuthoredPorts(revision.authoredSource().orElseThrow().graph());
        assertEquals(List.of(reference.result()), ports.producer(inlet.result()).inputs());
        var output = use.anchor().orElseThrow().result();
        assertFalse(dependsOn(ports, output, inlet.result()), "descriptor inlet must not be a data dependency");
        assertFalse(dependsOn(ports, output, reference.result()), "reference must not be a data dependency");
    }

    private static boolean dependsOn(AuthoredPorts ports, ValueId output, ValueId reference) {
        if (output.equals(reference)) return true;
        var producer = ports.producer(output);
        return producer != null && producer.inputs().stream().anyMatch(input -> dependsOn(ports, input, reference));
    }

    private static Anchor inputAnchor(ModelRevision revision, String name) {
        var source = revision.authoredSource().orElseThrow();
        var port = source.inputs().stream().filter(input -> input.name().equals(name)).findFirst().orElseThrow();
        return new Anchor(List.of(), source.graph().inputs().get(port.graphInputIndex()));
    }

    private static ModelStructure use(ModelRevision revision, String name) {
        var pending = new ArrayDeque<ModelStructure>();
        pending.add(revision.authoredSource().orElseThrow().structure());
        while (!pending.isEmpty()) {
            var use = pending.removeFirst();
            if (use.layer().name().equals(name)) return use;
            pending.addAll(use.children());
        }
        throw new AssertionError("Missing use: " + name);
    }

    private static Path save(Path path, Model model) throws Exception {
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        return path;
    }

    private static Path save(Path path, ModelRevision revision) throws Exception {
        Artifacts.save(path, revision.build(true).artifact());
        return path;
    }

    private static ModelRevision reopen(Path path) throws Exception {
        return ModelRevision.open(Artifacts.load(path));
    }

    private static void assertInference(Execution execution, Path path, List<HostValue> inputs, HostValue expected)
            throws Exception {
        try (var session = execution.load(path).compileInference()) {
            assertValue(expected, session.run(inputs).getFirst());
        }
    }

    private static void assertInference(Execution execution, Path path, List<HostValue> inputs,
                                        List<HostValue> otherInputs, HostValue expected) throws Exception {
        try (var session = execution.load(path).compileInference()) {
            assertValue(expected, session.run(inputs).getFirst());
            assertValue(expected, session.run(otherInputs).getFirst());
        }
    }

    private static void assertValue(HostValue expected, HostValue actual) {
        assertEquals(expected.descriptor(), actual.descriptor());
        assertArrayEquals(expected.toByteArray(), actual.toByteArray());
    }
}
