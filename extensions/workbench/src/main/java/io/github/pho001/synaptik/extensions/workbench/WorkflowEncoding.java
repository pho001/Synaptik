package io.github.pho001.synaptik.extensions.workbench;

import com.google.gson.Gson;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.workbench.WorkflowValue.DatasetValue;
import io.github.pho001.synaptik.extensions.workbench.WorkflowValue.Sample;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Dataset meanings travel with the trained model, rather than depending on file order. */
record WorkflowEncoding(List<String> labels, List<String> words) {
    private static final String KEY = "workbench.datasetEncoding";
    private static final Gson JSON = new Gson();

    WorkflowEncoding {
        labels = List.copyOf(labels);
        words = List.copyOf(words);
    }

    static WorkflowEncoding of(DatasetValue data) { return new WorkflowEncoding(data.labels(), data.words()); }

    static WorkflowEncoding saved(ModelArtifact model) {
        var json = model.program().metadata().map(m -> m.properties().get(KEY)).orElse(null);
        return json == null ? null : JSON.fromJson(json, WorkflowEncoding.class);
    }

    ModelArtifact bind(ModelArtifact model) {
        var old = model.program().metadata().orElseGet(() -> new ModelMetadata("", "", "", "", 0, "", Map.of(), "", Map.of()));
        var properties = new HashMap<>(old.properties());
        properties.put(KEY, JSON.toJson(this));
        var metadata = new ModelMetadata(old.graphName(), old.producerName(), old.producerVersion(), old.sourceDomain(),
                old.sourceVersion(), old.document(), properties, old.graphDocument(), old.graphProperties());
        return new ModelArtifact(model.program().withMetadata(metadata), model.state(), model.storedValues());
    }

    WorkflowValue align(WorkflowValue value) {
        if (!(value instanceof DatasetValue data)) return value;
        if (!labels.equals(data.labels()))
            throw new IllegalArgumentException("Dataset class labels must match training in the same order. "
                    + "Load the classes together and use Dataset Split, or supply matching class sets.");
        if (words.equals(data.words())) return data;
        var mapping = remap(data.words());
        var mapped = data.dataset().map("workbench-word-encoding-v1-" + JSON.toJson(data.words()) + "-" + JSON.toJson(words), (sample, context) ->
                new Sample(sample.inputs().stream().map(input -> remap(input, mapping)).toList(), sample.target()));
        return new DatasetValue(mapped, data.batchSize(), data.padding(), data.labels(), words);
    }

    HostValue align(HostValue input, List<String> sourceWords) {
        if (words.equals(sourceWords)) return input;
        return remap(input, remap(sourceWords));
    }

    private int[] remap(List<String> sourceWords) {
        if (words.isEmpty() || sourceWords.isEmpty())
            throw new IllegalArgumentException("Text inputs need the word dictionary used to encode them.");
        var ids = new HashMap<String, Integer>();
        for (int i = 0; i < words.size(); i++) ids.put(words.get(i), i + 1);
        var remap = new int[sourceWords.size() + 1];
        for (int i = 0; i < sourceWords.size(); i++) remap[i + 1] = ids.getOrDefault(sourceWords.get(i), 0);
        return remap;
    }

    private static HostValue remap(HostValue input, int[] remap) {
        if (input.descriptor().dataType() != DataType.FLOAT32)
            throw new IllegalArgumentException("Word IDs must be FLOAT32 values from a text dataset.");
        var values = input.toFloatArray();
        for (int i = 0; i < values.length; i++) {
            float id = values[i];
            if (!Float.isFinite(id) || id != (int) id || id < 0 || id >= remap.length)
                throw new IllegalArgumentException("Text input contains an invalid word ID.");
            // Zero represents padding and words absent from the training dictionary.
            values[i] = remap[(int) id];
        }
        return HostValue.floats(input.descriptor().shape(), values);
    }
}
