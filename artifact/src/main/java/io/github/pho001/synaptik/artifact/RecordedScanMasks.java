package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Annotated;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.graph.ir.Graph;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Supplier;

import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.freshNames;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.localNames;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.unannotated;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.withOutputs;

/** Fixed-shape mask streams laid out in the actual traversal order of an unbatched scan. */
final class RecordedScanMasks {
    private RecordedScanMasks() {}

    static Scan record(Scan scan, Supplier<String> names) {
        if (scan.batched() || scan.lengths().isPresent()) return scan;
        var body = scan.body();
        var fresh = freshNames(localNames(body), names);
        var steps = new ArrayList<Step>(body.steps().size());
        var masks = new ArrayList<Port>();
        for (var step : body.steps()) {
            if (!StructuredOps.hasRandomUpdates(step)) {
                if (StructuredAdjoints.containsDraw(step)) return scan;
                steps.add(step);
                continue;
            }
            if (!(unannotated(step) instanceof Kernel kernel)) return scan;
            var recorded = RecordedLoopMasks.record(kernel, masks, fresh);
            if (recorded == null) return scan;
            steps.add(replace(step, recorded));
        }
        if (masks.isEmpty()) return scan;
        var emissions = new ArrayList<>(body.outputs());
        emissions.addAll(masks);
        var outputs = new ArrayList<>(scan.outputs());
        var axes = new ArrayList<>(scan.outputAxes());
        var reverse = new ArrayList<>(scan.reverseOutputs());
        for (var mask : masks) {
            outputs.add(new Port(fresh.get(), StructuredOps.stackedHistoryType(mask.type())));
            axes.add(0);
            reverse.add(false);
        }
        return withPublications(scan, withOutputs(body, steps, emissions), outputs, axes, reverse);
    }

    static Scan retain(Scan original, Scan observed, Set<String> names) {
        if (original == observed || names.isEmpty()) return original;
        var body = observed.body();
        var outputs = new ArrayList<>(original.outputs());
        var emissions = new ArrayList<>(original.body().outputs());
        var live = new HashSet<String>();
        var axes = new ArrayList<>(original.outputAxes());
        var reverse = new ArrayList<>(original.reverseOutputs());
        for (int i = outputs.size(); i < observed.outputs().size(); i++) {
            var port = observed.outputs().get(i);
            if (!names.contains(port.name())) continue;
            outputs.add(port);
            var emission = body.outputs().get(i);
            emissions.add(emission);
            live.add(emission.name());
            axes.add(0);
            reverse.add(false);
        }
        if (live.isEmpty()) return original;
        if (outputs.size() == observed.outputs().size()) return observed;
        var steps = new ArrayList<Step>(body.steps().size());
        for (int i = 0; i < body.steps().size(); i++) {
            var before = original.body().steps().get(i);
            var after = body.steps().get(i);
            steps.add(before == after ? before : replace(before,
                    RecordedLoopMasks.retain((Kernel) unannotated(before), (Kernel) unannotated(after), live)));
        }
        return withPublications(original, withOutputs(body, steps, emissions), outputs, axes, reverse);
    }

    static Scan freeze(Scan scan, Map<String, Port> inputs, Set<Kernel> replayed, Supplier<String> names) {
        if (scan.batched() || scan.lengths().isPresent()) return null;
        var body = scan.body();
        int carry = scan.carried();
        var available = new HashMap<String, Port>();
        for (int i = carry; i < scan.outputs().size(); i++) {
            // A saved stream already follows execution order; an original history with
            // a different axis or direction cannot be substituted without a layout transform.
            var port = scan.outputs().get(i);
            if (!scan.reverseOutputs().get(i - carry) && timeMajor(port, scan.outputAxes().get(i - carry)))
                available.merge(body.outputs().get(i).name(), port, RecordedLoopMasks::rankedHistory);
        }
        var fresh = freshNames(localNames(body), names);
        var rows = new LinkedHashMap<Port, Port>();
        var steps = new ArrayList<Step>(body.steps().size());
        for (var step : body.steps()) {
            if (!StructuredOps.hasRandomUpdates(step)) {
                if (StructuredAdjoints.containsDraw(step)) return null;
                steps.add(step);
                continue;
            }
            if (!(unannotated(step) instanceof Kernel kernel)) return null;
            var frozen = RecordedLoopMasks.freeze(kernel, available, replayed, (history, mask) ->
                    RecordedLoopMasks.exactRows(history, mask)
                            ? rows.computeIfAbsent(history, _ -> new Port(fresh.get(), new ValueType.Tensor(mask))) : null);
            if (frozen == null) return null;
            steps.add(frozen);
        }
        if (rows.isEmpty()) return null;
        var operands = new ArrayList<>(scan.inputs());
        var formals = new ArrayList<>(body.inputs());
        var inputAxes = new ArrayList<>(scan.inputAxes());
        var reverseInputs = new ArrayList<>(scan.reverseInputs());
        for (var entry : rows.entrySet()) {
            var history = entry.getKey();
            inputs.put(history.name(), history);
            operands.add(history.name());
            formals.add(entry.getValue());
            inputAxes.add(0);
            reverseInputs.add(false);
        }
        var emissions = new ArrayList<Port>();
        var outputs = new ArrayList<Port>();
        var axes = new ArrayList<Integer>();
        var reverse = new ArrayList<Boolean>();
        for (int i = 0; i < scan.outputs().size(); i++) {
            var port = scan.outputs().get(i);
            if (rows.containsKey(port)) continue;
            outputs.add(port);
            emissions.add(body.outputs().get(i));
            if (i >= carry) {
                axes.add(scan.outputAxes().get(i - carry));
                reverse.add(scan.reverseOutputs().get(i - carry));
            }
        }
        return new Scan(scan.lengths(), false, operands, inputAxes, reverseInputs, axes, reverse,
                new Block(formals, steps, emissions, body.description(), body.quantization()), outputs);
    }

    private static boolean timeMajor(Port history, int axis) {
        return history.type() instanceof ValueType.Tensor tensor && tensor.descriptor().shape().isRanked()
                && (axis == 0 || axis == -tensor.descriptor().shape().rank());
    }

    private static Scan withPublications(Scan scan, Block body, List<Port> outputs, List<Integer> axes, List<Boolean> reverse) {
        return new Scan(scan.lengths(), scan.batched(), scan.inputs(), scan.inputAxes(), scan.reverseInputs(), axes, reverse, body, outputs);
    }

    private static Step replace(Step original, Kernel kernel) {
        if (kernel == unannotated(original)) return original;
        if (!(original instanceof Annotated annotated)) return kernel;
        var descriptions = annotated.descriptions();
        var provenance = descriptions.exportGraph().map(graph -> new Graph(graph.values(), graph.nodes(), graph.inputs(),
                kernel.graph().graph().graph().outputs()));
        return new Annotated(kernel, new GraphAnnotations(descriptions.nodes(), descriptions.configurations(), provenance),
                annotated.ports());
    }
}
