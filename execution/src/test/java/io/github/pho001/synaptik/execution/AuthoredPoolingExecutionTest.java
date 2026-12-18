package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.MaxPool2dAttrs;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.List;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class AuthoredPoolingExecutionTest {
    @ParameterizedTest
    @CsvSource({"xla,false", "iree,false", "xla,true", "iree,true"})
    void revisesAsymmetricWindowStrideWithoutChangingTheAuthoredUse(String backend, boolean scan, @TempDir Path temp)
            throws IOException {
        var input = HostValue.floats(Shape.of(1, 1, 4, 6),
                -9, -3, -8, -14, -7, -13,
                -4, -12, -6, -2, -10, -11,
                -5, -15, -1, -16, -18, -17,
                -20, -19, -22, -21, -24, -23);
        var window = new MaxPool2dAttrs(2, 3, 2, 2, 0, 0, 1, 1, true);
        var layer = Model.builder().inputExact(input.descriptor()).named("pool").maxPool2d(window).build();
        var values = scan ? HostValue.copyOf(input.descriptor().withShape(Shape.of(1, 1, 1, 4, 6)), input.toByteArray()) : input;
        var model = scan ? ControlFlow.scan("frames", layer, 0, List.of(values.descriptor()), 0, false)
                : Model.builder().inputExact(input.descriptor()).then("stage", layer).build();
        var original = saveAndReopen(temp.resolve("pool.synmodel"), ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(original);
        var pool = pool(revision.definition());
        assertEquals(scan, !pool.anchor().orElseThrow().region().isEmpty());
        var poolId = pool.useId().orElseThrow();
        assertThrows(IllegalArgumentException.class, () -> revision.withPoolingStride(poolId, 1));
        assertThrows(IllegalArgumentException.class, () -> revision.withPoolingStride(poolId, 1, 0));

        var edited = saveAndReopen(temp.resolve("revised-pool.synmodel"),
                revision.withPoolingStride(poolId, 1, 3).build(true).artifact());
        var reopenedPool = pool(ModelRevision.open(edited).definition());
        assertEquals(poolId, reopenedPool.useId().orElseThrow());
        assertEquals(pool.anchor().orElseThrow().region(), reopenedPool.anchor().orElseThrow().region());

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            // Ceil mode includes the rightmost partial window at width offset 4 in the original.
            assertPool(execution, original, values, scan ? Shape.of(1, 1, 1, 2, 3) : Shape.of(1, 1, 2, 3),
                    -3, -2, -7, -1, -1, -17);
            assertPool(execution, edited, values, scan ? Shape.of(1, 1, 1, 3, 2) : Shape.of(1, 1, 3, 2),
                    -3, -2, -1, -2, -1, -16);
        }
    }

    private static ModelStructure pool(ModelStructure root) {
        var pending = new ArrayDeque<ModelStructure>();
        pending.add(root);
        while (!pending.isEmpty()) {
            var next = pending.removeFirst();
            if (next.layer().kind().equals("MaxPool2d")) return next;
            pending.addAll(next.children());
        }
        throw new AssertionError("Missing MaxPool2d use");
    }

    private static ModelArtifact saveAndReopen(Path path, ModelArtifact artifact) throws IOException {
        Artifacts.save(path, artifact);
        try (var header = new DataInputStream(Files.newInputStream(path))) {
            header.readLong();
            assertEquals(23, header.readInt());
        }
        return Artifacts.load(path);
    }

    private static void assertPool(Execution execution, ModelArtifact artifact, HostValue input,
                                   Shape shape, float... values) {
        try (var session = execution.load(artifact).compileInference()) {
            var outputs = session.run(List.of(input));
            assertEquals(1, outputs.size());
            var output = outputs.getFirst();
            assertEquals(new TensorDescriptor(DataType.FLOAT32, shape), output.descriptor());
            assertArrayEquals(values, output.toFloatArray());
        }
    }
}
