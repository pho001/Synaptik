package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;

/** Captured ABI fixtures, an authored inspector model and synthetic trees for pure presentation tests. */
final class ModelInspectionFixture {
    static final TensorDescriptor F32 = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
    static final String WEIGHT = "shared/weight";

    static ModelArtifact capturedModel() {
        var schema = new StateSchema(List.of(new StateEntry(WEIGHT, StateRole.PARAMETER, F32)));
        var input = new ValueId(0);
        var weight = new ValueId(1);
        var graph = new Graph(List.of(new GraphValue(input, F32), new GraphValue(weight, F32)), List.of(),
                List.of(input, weight), List.of(input));
        var inference = new StatefulGraph(new CapturedGraph(graph, graph.outputs(), List.of()), schema,
                List.of(new StateBinding(1, OptionalInt.empty())), 1);
        return new ModelArtifact(new ModelProgram(inference, Optional.empty(), Map.of()),
                StateSnapshot.of(schema, Map.of(WEIGHT, new byte[24])));
    }
    static ModelArtifact weightedModel(int elements) {
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(elements));
        var schema = new StateSchema(List.of(new StateEntry(WEIGHT, StateRole.PARAMETER, descriptor)));
        var input = new ValueId(0);
        var weight = new ValueId(1);
        var output = new ValueId(2);
        var add = new GraphNode(new NodeId(0), new GraphOperation.Primitive(new Operation.Add()),
                List.of(input, weight), List.of(output));
        var graph = new Graph(List.of(new GraphValue(input, descriptor), new GraphValue(weight, descriptor),
                        new GraphValue(output, descriptor)), List.of(add), List.of(input, weight), List.of(output));
        var inference = new StatefulGraph(new CapturedGraph(graph, graph.outputs(), List.of()), schema,
                List.of(new StateBinding(1, OptionalInt.empty())), 1);
        var weights = ByteBuffer.allocate(Math.multiplyExact(elements, Float.BYTES)).order(ByteOrder.nativeOrder());
        weights.putFloat(0, 1.25f);
        weights.putFloat(weights.capacity() - Float.BYTES, -3.5f);
        return new ModelArtifact(new ModelProgram(inference, Optional.empty(), Map.of()),
                StateSnapshot.of(schema, Map.of(WEIGHT, weights.array())));
    }
    static ModelStructure block(String name, String kind, ModelStructure... children) {
        return new ModelStructure(new LayerInfo(name, kind, List.of(F32), List.of(F32), List.of(WEIGHT)),
                List.of(children), Map.of("activation", "relu"));
    }
    static ModelStructure structure() {
        return block("model", "Sequential", block("dense", "Dense"),
                block("gate", "Conditional", block("true", "Sequential", block("inner", "Dense")),
                        block("repeat", "While", block("sequence", "Scan", block("output", "Dense")))));
    }
    static ArtifactInspection capturedDocument(String name) { return ArtifactInspection.from(capturedModel(), null, name); }

    static ArtifactInspection authoredDocument(String name) {
        var body = Model.builder().inputExact(F32).named("nestedOutput").relu().build();
        var model = Model.builder().inputExact(F32).named("shared").linear(3, false)
                .then("gate", ControlFlow.repeat("repeat", 2, body)).build();
        return ArtifactInspection.from(ModelPreparation.inference(model, model.initialState()), null, name);
    }
}
