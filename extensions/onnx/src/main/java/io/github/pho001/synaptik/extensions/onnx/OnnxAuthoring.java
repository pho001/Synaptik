package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.List;

/** Attaches an editable declaration only at the public import boundary, never to a training subgraph. */
final class OnnxAuthoring {
    private OnnxAuthoring() {}

    static ModelArtifact finish(ModelProto model, ModelArtifact imported) {
        var program = imported.program();
        var graph = model.getGraph();
        if (program.tensorInference().isEmpty() || model.getTrainingInfoCount() != 0 || model.getFunctionsCount() != 0
                || graph.getNodeCount() != 1 || graph.getInputCount() != 1 || graph.getOutputCount() != 1
                || graph.getInitializerCount() != 0 || graph.getSparseInitializerCount() != 0) return imported;
        var node = graph.getNode(0);
        if (!node.getOpType().equals("Relu") || !(node.getDomain().isEmpty() || node.getDomain().equals("ai.onnx"))
                || !node.getOutput(0).equals(graph.getOutput(0).getName())) return imported;
        var nativeGraph = program.inference().graph().graph();
        var input = nativeGraph.value(nativeGraph.inputs().getFirst()).descriptor();
        if (input.dataType() != DataType.FLOAT32) return imported;
        String name = node.getName().isBlank() ? "relu" : node.getName();
        try {
            StateEntry.validateName(name);
        } catch (IllegalArgumentException notAPath) {
            return imported;
        }
        var relu = Model.builder().inputExact(input).named(name).relu().build().source().orElseThrow();
        var port = new Model.DataInput(program.inputNames().getFirst(), 0, Model.InputPolicy.EXACT);
        var source = new Model.Source(relu.computation(), relu.structure(), relu.precision(), List.of(port),
                program.outputNames(), relu.modeInputIndex(), relu.stateSlots());
        var authored = Model.fromSource(source, imported.state());
        var prepared = ModelPreparation.inference(authored, imported.state()).program().withDimensions(program.dimensions());
        if (!prepared.inference().equals(program.inference()))
            throw new IllegalStateException("ReLU declaration changed the imported inference graph");
        if (program.metadata().isPresent()) prepared = prepared.withMetadata(program.metadata().orElseThrow());
        if (program.annotations().isPresent()) prepared = prepared.withAnnotations(program.annotations().orElseThrow());
        return new ModelArtifact(prepared, imported.state());
    }
}
