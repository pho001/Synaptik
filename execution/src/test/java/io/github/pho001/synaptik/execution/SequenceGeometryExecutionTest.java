package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;

class SequenceGeometryExecutionTest {
    private static final Shape MATRIX = Shape.of(2, 3, 2);
    private static final int[] LANES = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    private static final List<String> TEXT = List.of("a", "b", "č", "d", "e", "f", "g", "h", "i", "j", "k", "l");

    @Test void joinsAcrossAnEmptyChunkOnANegativeAxis() {
        var sizes = HostValue.ints(Shape.of(3), 1, 0, 2);
        assertRoundTrip(MATRIX, LANES, Optional.of(sizes), List.of(
                new Chunk(Shape.of(2, 1, 2), 1, 2, 7, 8),
                new Chunk(Shape.of(2, 0, 2)),
                new Chunk(Shape.of(2, 2, 2), 3, 4, 5, 6, 9, 10, 11, 12)));
    }

    @Test void joinsAnEmptyTensorFromExplicitZeroLengthChunks() {
        var empty = Shape.of(2, 0, 2);
        var sizes = HostValue.longs(Shape.of(2), 0, 0);
        assertRoundTrip(empty, new int[0], Optional.of(sizes), List.of(new Chunk(empty), new Chunk(empty)));
    }

    @Test void stacksSqueezedUnitSlicesBackInTheirOriginalOrder() {
        var slice = Shape.of(2, 2);
        assertRoundTrip(MATRIX, LANES, Optional.empty(), List.of(
                new Chunk(slice, 1, 2, 7, 8),
                new Chunk(slice, 3, 4, 9, 10),
                new Chunk(slice, 5, 6, 11, 12)));
    }

    private static void assertRoundTrip(Shape shape, int[] lanes, Optional<HostValue> sizes, List<Chunk> chunks) {
        var dense = HostValue.ints(shape, lanes);
        var text = StringTensorValue.of(shape, text(lanes));
        var densePort = new Port("dense", dense.type());
        var textPort = new Port("text", text.type());
        var inputs = new ArrayList<>(List.of(densePort, textPort));
        var arguments = new ArrayList<Value>(List.of(dense, text));
        var sizesPort = sizes.map(value -> new Port("sizes", value.type()));
        sizesPort.ifPresent(inputs::add);
        sizes.ifPresent(arguments::add);
        var denseSplit = StructuredOps.split("dense_chunks", densePort, sizesPort, -2, false);
        var textSplit = StructuredOps.split("text_chunks", textPort, sizesPort, -2, false);
        var denseChunks = denseSplit.outputs().getFirst();
        var textChunks = textSplit.outputs().getFirst();
        var denseJoin = StructuredOps.concatenate("dense_joined", denseChunks, -2, sizes.isEmpty());
        var textJoin = StructuredOps.concatenate("text_joined", textChunks, -2, sizes.isEmpty());
        var root = StructuredOps.region(inputs, List.of(), List.of(denseSplit, textSplit, denseJoin, textJoin),
                List.of(denseChunks, textChunks, denseJoin.outputs().getFirst(), textJoin.outputs().getFirst()));
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var results = session.runValues(arguments);
            var actualDense = assertInstanceOf(SequenceValue.class, results.get(0)).elements();
            var actualText = assertInstanceOf(SequenceValue.class, results.get(1)).elements();
            assertEquals(chunks.size(), actualDense.size());
            assertEquals(chunks.size(), actualText.size());
            for (int i = 0; i < chunks.size(); i++) {
                var chunk = chunks.get(i);
                assertDense(chunk.shape(), chunk.lanes(), actualDense.get(i));
                assertText(chunk.shape(), chunk.lanes(), actualText.get(i));
            }
            assertDense(shape, lanes, results.get(2));
            assertText(shape, lanes, results.get(3));
        }
    }

    private static void assertDense(Shape shape, int[] expected, Value value) {
        var tensor = assertInstanceOf(HostValue.class, value);
        assertEquals(shape, tensor.descriptor().shape());
        assertArrayEquals(expected, tensor.toIntArray());
    }

    private static void assertText(Shape shape, int[] expected, Value value) {
        var tensor = assertInstanceOf(StringTensorValue.class, value);
        assertEquals(shape, tensor.shape());
        assertEquals(text(expected), tensor.strings());
    }

    private static List<String> text(int[] lanes) {
        return Arrays.stream(lanes).mapToObj(lane -> TEXT.get(lane - 1)).toList();
    }

    private record Chunk(Shape shape, int... lanes) {}
}
