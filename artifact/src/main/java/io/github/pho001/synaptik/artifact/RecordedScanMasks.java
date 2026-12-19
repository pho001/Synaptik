package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Supplier;

import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.freezeBody;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.freshNames;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.localNames;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.recordBody;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.retainBody;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.withinExpansionBudget;

/** Fixed-shape mask streams laid out in the actual traversal order of an unbatched scan. */
final class RecordedScanMasks {
    private RecordedScanMasks() {}

    static Scan record(Scan scan, Supplier<String> names) {
        if (scan.batched() || scan.lengths().isPresent()) return scan;
        var body = scan.body();
        if (!withinExpansionBudget(body)) return scan;
        var fresh = freshNames(localNames(body), names);
        var recorded = recordBody(body, true, fresh);
        if (recorded == null || recorded.outputs().size() == body.outputs().size()) return scan;
        var outputs = new ArrayList<>(scan.outputs());
        var axes = new ArrayList<>(scan.outputAxes());
        var reverse = new ArrayList<>(scan.reverseOutputs());
        for (var tape : recorded.outputs().subList(body.outputs().size(), recorded.outputs().size())) {
            outputs.add(new Port(fresh.get(), StructuredOps.stackedHistoryType(tape.type())));
            axes.add(0);
            reverse.add(false);
        }
        return withPublications(scan, recorded, outputs, axes, reverse);
    }

    static Scan retain(Scan original, Scan observed, Set<String> names) {
        if (original == observed || names.isEmpty()) return original;
        var body = observed.body();
        var outputs = new ArrayList<>(original.outputs());
        var emissions = new ArrayList<>(original.body().outputs());
        var axes = new ArrayList<>(original.outputAxes());
        var reverse = new ArrayList<>(original.reverseOutputs());
        for (int i = outputs.size(); i < observed.outputs().size(); i++) {
            var port = observed.outputs().get(i);
            if (!names.contains(port.name())) continue;
            outputs.add(port);
            emissions.add(body.outputs().get(i));
            axes.add(0);
            reverse.add(false);
        }
        if (outputs.size() == original.outputs().size()) return original;
        if (outputs.size() == observed.outputs().size()) return observed;
        return withPublications(original, retainBody(original.body(), body, emissions), outputs, axes, reverse);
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
        if (!freezeBody(body, available, replayed, steps, (history, descriptor, _) ->
                RecordedLoopMasks.exactRows(history, descriptor)
                        ? rows.computeIfAbsent(history, _ -> new Port(fresh.get(), new ValueType.Tensor(descriptor))) : null))
            return null;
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
}
