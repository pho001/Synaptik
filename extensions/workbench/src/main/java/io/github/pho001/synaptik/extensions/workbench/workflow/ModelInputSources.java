package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.extensions.workbench.model.ModelEditor;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

record ModelInputSources(Workflow.Snapshot graph, Map<String, WorkflowRun.Node> cached) {

    Map<Integer, ModelEditor.InputFeatures> find(String model, List<String> inputs) {
        var training = new HashMap<Integer, List<ModelEditor.InputFeatures>>();
        var inference = new HashMap<Integer, List<ModelEditor.InputFeatures>>();
        for (var wire : graph.wires()) {
            if (!wire.from().equals(model) || wire.input() != 0) continue;
            var destination = block(wire.to());
            if (destination.kind() == WorkflowCatalog.TRAIN && destination.file().isBlank()) {
                for (int index = 0; index < inputs.size(); index++)
                    collect(training, index, incoming(destination.id(), 1), inputs.size() > 1);
            } else if (destination.kind() == WorkflowCatalog.INFERENCE) {
                for (int port = 1; port < destination.kind().inputs.size(); port++) {
                    var name = destination.parameters().get("input" + port).strip();
                    int index = name.isEmpty() ? port - 1 : inputs.indexOf(name);
                    if (index >= 0 && index < inputs.size()) collect(inference, index, incoming(destination.id(), port), inputs.size() > 1);
                }
            }
        }
        inference.putAll(training);
        var result = new HashMap<Integer, ModelEditor.InputFeatures>();
        inference.forEach((index, candidates) -> {
            var sources = candidates.stream().distinct().toList();
            result.put(index, sources.size() == 1 ? sources.getFirst() : new ModelEditor.InputFeatures("Multiple connected sources", null));
        });
        return Map.copyOf(result);
    }

    private void collect(Map<Integer, List<ModelEditor.InputFeatures>> destination, int index, Workflow.Wire wire, boolean multiple) {
        if (wire == null) return;
        var value = cached.get(wire.from());
        var source = wire;
        while (true) {
            var block = block(source.from());
            boolean passesFeatures = block.kind() == WorkflowCatalog.DATASET_SPLIT
                    || block.kind() == WorkflowCatalog.DATASET_BATCH && block.parameters().get("padding").equals("Exact");
            var upstream = passesFeatures ? incoming(block.id(), 0) : null;
            if (upstream == null) break;
            source = upstream;
        }
        var producer = block(source.from());
        String label = producer.kind().label + " → " + producer.kind().outputPort(source.output()).name();
        if (producer.kind() == WorkflowCatalog.SUBWORKFLOW && !producer.file().isBlank()) {
            try {
                var name = Path.of(producer.file()).getFileName();
                if (name != null) {
                    String filename = name.toString();
                    if (filename.endsWith(Workflow.EXTENSION)) filename = filename.substring(0, filename.length() - Workflow.EXTENSION.length());
                    String suffix = source.output().equals("value") ? "" : source.output().substring("value".length());
                    label = filename + " → " + producer.parameters().get("outputName" + suffix);
                }
            } catch (java.nio.file.InvalidPathException ignored) {
                // Keep the block label for paths that the workflow cannot open.
            }
        }
        if (multiple) label += " · Input " + (index + 1);
        destination.computeIfAbsent(index, ignored -> new ArrayList<>())
                .add(new ModelEditor.InputFeatures(label, value == null ? null : inputShape(value.atOutput(wire.output()).value(), index)));
    }

    private static Shape inputShape(WorkflowValue value, int index) {
        if (value instanceof WorkflowValue.TensorValue tensor) return tensor.tensor().descriptor().shape();
        if (value instanceof WorkflowValue.DatasetValue data && data.dataset().size() > 0) {
            try {
                var inputs = data.dataset().get(0).inputs();
                if (index >= inputs.size()) return null;
                var shape = inputs.get(index).descriptor().shape();
                if (!shape.isRanked()) return null;
                var axes = new Dimension[shape.rank() + 1];
                axes[0] = new StaticDimension(Math.min(data.batchSize(), data.dataset().size()));
                for (int i = 0; i < shape.rank(); i++) axes[i + 1] = shape.dimension(i);
                if (data.padding() > 0 && shape.rank() == 1) axes[1] = new StaticDimension(data.padding());
                return Shape.ofDimensions(axes);
            } catch (IOException ignored) {
                // Dataset errors are reported by the workflow when it runs.
            }
        }
        return null;
    }

    private Workflow.Block block(String id) { return graph.blocks().stream().filter(block -> block.id().equals(id)).findFirst().orElseThrow(); }

    private Workflow.Wire incoming(String id, int port) {
        return graph.wires().stream().filter(wire -> wire.to().equals(id) && wire.input() == port).findFirst().orElse(null);
    }
}
