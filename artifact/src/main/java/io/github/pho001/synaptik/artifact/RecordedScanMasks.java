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

/** Fixed-shape residual streams in traversal order, with a separate prefix for each batch row. */
final class RecordedScanMasks {
    private RecordedScanMasks() {}

    static Scan record(Scan scan, Supplier<String> names) {
        var body = scan.body();
        if (!withinExpansionBudget(body)) return scan;
        int axis = scan.batched() ? 1 : 0;
        var fresh = freshNames(localNames(body), names);
        var recorded = recordBody(body, true, scan.batched(), fresh);
        if (recorded == null || recorded.outputs().size() == body.outputs().size()) return scan;
        var outputs = new ArrayList<>(scan.outputs());
        var axes = new ArrayList<>(scan.outputAxes());
        var reverse = new ArrayList<>(scan.reverseOutputs());
        for (var tape : recorded.outputs().subList(body.outputs().size(), recorded.outputs().size())) {
            var history = StructuredOps.stackedHistoryType(tape.type());
            if (scan.batched()) {
                if (((ValueType.Tensor) history).descriptor().shape().rank() >= 32) return scan;
                history = StructuredOps.stackedHistoryType(history);
            }
            outputs.add(new Port(fresh.get(), history));
            axes.add(axis);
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
            axes.add(observed.outputAxes().get(i - original.carried()));
            reverse.add(observed.reverseOutputs().get(i - original.carried()));
        }
        if (outputs.size() == original.outputs().size()) return original;
        if (outputs.size() == observed.outputs().size()) return observed;
        return withPublications(original, retainBody(original.body(), body, emissions), outputs, axes, reverse);
    }

    static Scan freeze(Scan scan, Map<String, Port> inputs, Set<Kernel> replayed, Supplier<String> names) {
        var body = scan.body();
        int carry = scan.carried();
        int axis = scan.batched() ? 1 : 0;
        var available = new HashMap<String, Port>();
        for (int i = carry; i < scan.outputs().size(); i++) {
            var port = scan.outputs().get(i);
            // An independent public coordinate cannot supply the private recurrence.
            // Other saved streams must already follow the execution layout.
            if (!inputs.containsKey(port.name()) && !scan.reverseOutputs().get(i - carry)
                    && streamsInOrder(port, scan.outputAxes().get(i - carry), axis))
                available.merge(body.outputs().get(i).name(), port, RecordedLoopMasks::rankedHistory);
        }
        var fresh = freshNames(localNames(body), names);
        var rows = new LinkedHashMap<Port, Port>();
        var steps = new ArrayList<Step>(body.steps().size());
        if (!freezeBody(body, available, replayed, steps, new RecordedLoopMasks.Rows(axis + 1, (history, descriptor, _) ->
                RecordedLoopMasks.exactRows(history, descriptor, axis + 1)
                        ? rows.computeIfAbsent(history, _ -> new Port(fresh.get(), new ValueType.Tensor(descriptor))) : null)))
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
            // The forward wrote each valid prefix in execution order, regardless of
            // the direction of the source streams. Padded tape entries are never read.
            inputAxes.add(axis);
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
        return new Scan(scan.lengths(), scan.batched(), operands, inputAxes, reverseInputs, axes, reverse,
                new Block(formals, steps, emissions, body.description(), body.quantization()), outputs);
    }

    private static boolean streamsInOrder(Port history, int axis, int timeAxis) {
        return history.type() instanceof ValueType.Tensor tensor && tensor.descriptor().shape().isRanked()
                && (axis == timeAxis || axis == timeAxis - tensor.descriptor().shape().rank());
    }

    private static Scan withPublications(Scan scan, Block body, List<Port> outputs, List<Integer> axes, List<Boolean> reverse) {
        return new Scan(scan.lengths(), scan.batched(), scan.inputs(), scan.inputAxes(), scan.reverseInputs(), axes, reverse, body, outputs);
    }
}
