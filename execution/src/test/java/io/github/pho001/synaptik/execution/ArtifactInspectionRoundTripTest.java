package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.*;
import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

class ArtifactInspectionRoundTripTest {
    @TempDir Path directory;

    @Test void storedProgramKeepsPortRolesAndExactStateAcrossTheCodec() throws Exception {
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, descriptor)));
        var input = new ValueId(0);
        var weight = new ValueId(1);
        var graph = new Graph(List.of(new GraphValue(input, descriptor), new GraphValue(weight, descriptor)),
                List.of(), List.of(input, weight), List.of(input));
        var captured = new StatefulGraph(new CapturedGraph(graph, List.of(input), List.of()), schema,
                List.of(new StateBinding(1, OptionalInt.empty())), 1);
        var raw = new ModelArtifact(new ModelProgram(captured, Optional.empty(), Map.of()),
                StateSnapshot.of(schema, Map.of("weight", HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6).toByteArray())));
        Path file = directory.resolve("untrained.synmodel");
        io.github.pho001.synaptik.artifact.Artifacts.save(file, raw);
        var document = io.github.pho001.synaptik.artifact.Artifacts.load(file);
        var inference = document.program().inference();
        assertSame(inference.graph().graph(), document.program().inference().graph().graph());
        assertEquals(1, inference.bindings().getFirst().inputIndex());
        assertEquals(1, inference.forwardOutputCount());
        assertEquals(DataType.FLOAT32, inference.graph().graph().value(new ValueId(0)).descriptor().dataType());
        var slice = StateSlice.from(document.state(), "weight", 1, 2);
        assertArrayEquals(new float[]{2, 3}, slice.values().toFloatArray());
        assertThrows(UnsupportedOperationException.class, () -> inference.graph().graph().inputs().clear());
        Path copy = directory.resolve("copy.synmodel");
        io.github.pho001.synaptik.artifact.Artifacts.save(copy, document);
        assertEquals(-1, raw.state().data("weight").mismatch(io.github.pho001.synaptik.artifact.Artifacts.load(copy).state().data("weight")));
    }
}
