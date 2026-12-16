package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Context;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.AudioDataset;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.DatasetValue;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.Sample;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.TensorValue;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import javax.sound.sampled.UnsupportedAudioFileException;

final class WorkflowComposition {
    static final int MAX_DEPTH = 16;

    private WorkflowComposition() {}

    static Node input(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        throw new IllegalArgumentException("Connect this named input from a parent Subworkflow block.");
    }

    static Node output(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        return inputs.forward(0);
    }

    static Node run(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) throws IOException {
        var path = context.source(block).toRealPath();
        var ancestors = new HashSet<>(context.ancestors());
        if (!ancestors.add(path)) throw new IllegalArgumentException("Recursive subworkflow: " + path.getFileName());
        if (ancestors.size() > MAX_DEPTH) throw new IllegalArgumentException("Use at most " + MAX_DEPTH + " nested workflows.");
        var graph = context.subworkflows().get(path);
        if (graph == null) {
            graph = Workflow.read(path).snapshot();
            context.subworkflows().put(path, graph);
        }
        var supplied = new HashMap<String, Node>();
        for (int i = 0; i < inputs.size(); i++) {
            var name = block.inputBinding(i);
            if (inputs.get(i) != null && name.isBlank()) throw new IllegalArgumentException("Name each connected subworkflow input.");
            if (!name.isBlank() && inputs.get(i) == null) {
                if (i == 0 && graph.blocks().stream().noneMatch(candidate -> candidate.kind() == WorkflowCatalog.WORKFLOW_INPUT)) continue;
                throw new IllegalArgumentException("Connect the " + name + " input.");
            }
            if (inputs.get(i) != null) {
                var marker = marker(graph, WorkflowCatalog.WORKFLOW_INPUT, name);
                if (supplied.put(marker.id(), inputs.forward(i)) != null)
                    throw new IllegalArgumentException("Input names must be distinct.");
            }
        }
        var observer = new WorkflowRun.Observer() {
            @Override public void checkCancelled() { context.observer().checkCancelled(); }
            @Override public void trainingStarted(Workflow.Block child, WorkflowLearning.LiveLoss loss) {
                context.observer().trainingStarted(block, loss);
            }
        };
        var nested = new Context(context.configuration(), context.executionSource(), path.getParent(), graph,
                context.welchSpectra(), ancestors, context.subworkflows(), context.progress(), Map.of(), observer);
        if (inputs.get(0) != null && inputs.get(0) instanceof AudioDataset audio) {
            if (supplied.size() != 1 || !block.parameters().get("outputName2").isBlank()
                    || !block.parameters().get("outputName3").isBlank())
                throw new IllegalArgumentException("Audio dataset preparation requires one input and one tensor output.");
            var input = supplied.keySet().iterator().next();
            var clipContext = new Context(nested.configuration(), nested.executionSource(), nested.base(), graph,
                    new HashMap<>(), ancestors, nested.subworkflows(), nested.progress(), Map.of(), observer);
            return mapAudio(block, clipContext, audio, input);
        }
        return evaluate(block, nested, supplied);
    }

    static boolean references(Workflow.Block block, Path base, Set<Path> changed) {
        return references(block, base, changed, new HashSet<>(), 0);
    }

    private static boolean references(Workflow.Block block, Path base, Set<Path> changed, Set<Path> visited, int depth) {
        if (block.file().isBlank() || block.kind() != WorkflowCatalog.SUBWORKFLOW && block.kind() != WorkflowCatalog.LOAD_MODEL)
            return false;
        try {
            var path = base.resolve(block.file()).normalize();
            if (changed.contains(path)) return true;
            var file = path.toRealPath();
            if (changed.contains(file)) return true;
            if (block.kind() != WorkflowCatalog.SUBWORKFLOW || depth >= MAX_DEPTH || !visited.add(file)) return false;
            for (var nested : Workflow.read(file).snapshot().blocks()) {
                if (references(nested, file.getParent(), changed, visited, depth + 1)) return true;
            }
        } catch (IOException ignored) {
            // The runner reports missing or invalid sources when evaluating the block.
        }
        return false;
    }

    private static Node mapAudio(Workflow.Block block, Context context, AudioDataset audio, String input) throws IOException {
        var samples = new ArrayList<Sample>(audio.clips().size());
        for (var clip : audio.clips()) {
            try {
                var result = evaluate(block, context, Map.of(input, WorkflowRun.stream(WorkflowSignal.read(clip))));
                if (!(result.value() instanceof TensorValue tensor))
                    throw new IllegalArgumentException("The audio subworkflow must output a tensor.");
                HostValue features = tensor.tensor();
                if (!samples.isEmpty() && !samples.getFirst().features().descriptor().equals(features.descriptor()))
                    throw new IllegalArgumentException("Every WAV must produce the same tensor shape and data type.");
                var target = WorkflowData.categorical(audio.labels().indexOf(AudioDataset.label(clip)), audio.labels().size());
                samples.add(new Sample(features, target));
            } catch (IOException | UnsupportedAudioFileException | IllegalArgumentException error) {
                throw new IOException(AudioDataset.label(clip) + "/" + clip.getFileName() + " · " + error.getMessage(), error);
            } finally {
                context.welchSpectra().clear();
            }
        }
        return WorkflowData.datasetNode(new DatasetValue(Datasets.memory(samples), audio.labels()), "Prepared WAV files");
    }

    private static Node evaluate(Workflow.Block block, Context nested, Map<String, Node> supplied) {
        var graph = nested.graph();
        var results = WorkflowRun.evaluate(nested, supplied);
        var outlets = new HashMap<String, WorkflowValue>();
        var figures = new ArrayList<Figure>();
        var outletFigures = new HashMap<String, List<Figure>>();
        for (int i = 0; i < 3; i++) {
            var name = block.outputBinding(i);
            if (i > 0 && name.isBlank()) continue;
            var target = marker(graph, WorkflowCatalog.WORKFLOW_OUTPUT, name);
            var result = results.get(target.id());
            if (result.error() != null) {
                var details = graph.blocks().stream().map(child -> Map.entry(child, results.get(child.id())))
                        .filter(entry -> entry.getValue().error() != null
                                && !entry.getValue().error().equals("An upstream block could not run."))
                        .map(entry -> entry.getKey().kind().label + " · " + entry.getValue().error()).findFirst().orElse(result.error());
                throw new IllegalArgumentException(Path.of(block.file()).getFileName() + " · " + details);
            }
            String port = i == 0 ? "value" : "value" + (i + 1);
            outlets.put(port, result.value());
            outletFigures.put(port, List.copyOf(result.figures()));
            figures.addAll(result.figures());
        }
        if (figures.isEmpty()) figures.add(new Figure.ValuesTable("Subworkflow", List.of("Output", "Type"),
                outlets.entrySet().stream().sorted(Map.Entry.comparingByKey()).map(entry -> List.of(entry.getKey(), entry.getValue().type().label)).toList()));
        return Node.withPreviews("value", outlets, figures, outletFigures);
    }

    private static Workflow.Block marker(Workflow.Snapshot graph, WorkflowCatalog kind, String name) {
        var marker = findMarker(graph, kind, name);
        if (marker == null) throw new IllegalArgumentException("Expected one " + kind.label + " named " + name + ".");
        return marker;
    }

    static Workflow.Block findMarker(Workflow.Snapshot graph, WorkflowCatalog kind, String name) {
        if (name.isBlank()) return null;
        var matches = graph.blocks().stream().filter(block -> block.kind() == kind && block.parameters().get("name").strip().equals(name)).toList();
        return matches.size() == 1 ? matches.getFirst() : null;
    }
}
