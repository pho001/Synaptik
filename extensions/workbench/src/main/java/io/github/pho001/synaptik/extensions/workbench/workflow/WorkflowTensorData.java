package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.BatchFileLimits;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Context;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.DatasetValue;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.Sample;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

final class WorkflowTensorData {
    // shortcut: the Workflow dataset is in memory, use a streaming adapter for larger datasets.
    private static final long FILE_BYTES = 128L << 20;
    private static final long TENSOR_ROWS = 1_000_000;

    private WorkflowTensorData() {}

    static Node file(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) throws IOException {
        var path = context.source(block);
        var defaults = BatchFileLimits.defaults();
        var limits = new BatchFileLimits(FILE_BYTES, defaults.maxBatches(), defaults.maxInputs(),
                defaults.maxRank(), defaults.maxValueBytes(), FILE_BYTES);
        var samples = new ArrayList<Sample>();
        try (var source = BatchFiles.open(path, limits)) {
            if (source.inputSignatures().size() != 1)
                throw new IllegalArgumentException("Use one fixed tensor signature per batch file.");
            for (var batch = source.peek(); batch != null; batch = source.peek()) {
                if (batch.inputs().size() < 2)
                    throw new IllegalArgumentException("Store the ordered model inputs followed by the target tensor.");
                var target = batch.inputs().getLast();
                if (batch.examples() != rows(target))
                    throw new IllegalArgumentException("Batch example count must match the target tensor's sample axis.");
                append(samples, batch.inputs().subList(0, batch.inputs().size() - 1), target);
                source.advance();
            }
        }
        return dataset(samples, List.of(), List.of());
    }

    static Node tensors(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var words = ((WorkflowValue.TensorValue) inputs.get(0)).words();
        for (int port : new int[]{2, 3}) {
            if (inputs.get(port) != null && !words.equals(((WorkflowValue.TensorValue) inputs.get(port)).words()))
                throw new IllegalArgumentException("Tensor dataset inputs must use the same word dictionary.");
        }
        var features = new ArrayList<HostValue>();
        features.add(WorkflowModels.tensor(inputs.get(0)));
        if (inputs.get(2) != null) features.add(WorkflowModels.tensor(inputs.get(2)));
        if (inputs.get(3) != null) {
            if (inputs.get(2) == null) throw new IllegalArgumentException("Connect Input 2 before Input 3.");
            features.add(WorkflowModels.tensor(inputs.get(3)));
        }
        var targets = WorkflowModels.tensor(inputs.get(1));
        var samples = new ArrayList<Sample>();
        append(samples, features, targets);
        return dataset(samples, words, ((WorkflowValue.TensorValue) inputs.get(1)).labels());
    }

    private static Node dataset(List<Sample> samples, List<String> words, List<String> labels) {
        if (samples.isEmpty()) throw new IllegalArgumentException("The dataset has no samples.");
        return WorkflowData.datasetNode(new DatasetValue(Datasets.memory(samples), 16, 0, labels, words), "Samples");
    }

    private static int rows(HostValue tensor) {
        var shape = tensor.descriptor().shape();
        if (shape.rank() == 0) throw new IllegalArgumentException("Every tensor needs a leading sample axis.");
        return Math.toIntExact(shape.dimension(0).staticSize().orElseThrow());
    }

    private static void append(List<Sample> samples, List<HostValue> features, HostValue target) {
        int size = rows(target);
        if ((samples.size() + (long) size) * (features.size() + 1) > TENSOR_ROWS)
            throw new IllegalArgumentException("Dataset exceeds the Workbench limit of one million tensor rows.");
        if (features.stream().anyMatch(feature -> rows(feature) != size))
            throw new IllegalArgumentException("All input and target tensors need the same sample count.");
        var arguments = new ArrayList<>(features);
        arguments.add(target);
        var descriptors = arguments.stream().map(value -> {
            var descriptor = value.descriptor();
            var axes = descriptor.shape().dimensions();
            return descriptor.withShape(Shape.ofDimensions(axes.subList(1, axes.size()).toArray(Dimension[]::new)));
        }).toList();
        for (int i = 0; i < size; i++) {
            var row = new ArrayList<HostValue>(arguments.size());
            for (int j = 0; j < arguments.size(); j++) {
                var bytes = arguments.get(j).data();
                long width = bytes.byteSize() / size;
                row.add(HostValue.copyOf(descriptors.get(j), bytes.asSlice(i * width, width)));
            }
            samples.add(new Sample(row.subList(0, row.size() - 1), row.getLast()));
        }
    }
}
