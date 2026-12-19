package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import java.util.function.Predicate;
import java.util.function.Supplier;

import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.exactRows;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.freezeBody;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.freshNames;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.localNames;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.matchingRows;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.recordBody;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.retainBody;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.stackable;
import static io.github.pho001.synaptik.artifact.RecordedLoopMasks.withinExpansionBudget;

/** Fixed-shape residual streams in traversal order, with a separate prefix for each batch row. */
final class RecordedScanMasks {
    private RecordedScanMasks() {}

    static Scan record(Scan scan, Function<String, ValueType> enclosing, Supplier<String> names) {
        var body = scan.body();
        if (!withinExpansionBudget(body)) return scan;
        return record(scan, null, enclosing, freshNames(localNames(body), names));
    }

    static Scan recordNested(Scan scan, boolean raggedParent, Function<String, ValueType> visible, Supplier<String> fresh) {
        if (scan.batched() || scan.lengths().isPresent()) return null;
        var time = fixedTime(scan, visible);
        // Only a sequence tape can hold whole Scan streams of different lengths.
        if (time == null && !raggedParent) return null;
        var observed = record(scan, time, visible, fresh);
        return observed == scan ? null : observed;
    }

    private static Scan record(Scan scan, StaticDimension time, Function<String, ValueType> visible, Supplier<String> fresh) {
        var body = scan.body();
        int axis = scan.batched() ? 1 : 0;
        var recorded = recordBody(body, scan.batched(), visible, fresh);
        if (recorded == null || recorded.outputs().size() == body.outputs().size()) return scan;
        var outputs = new ArrayList<>(scan.outputs());
        var axes = new ArrayList<>(scan.outputAxes());
        var reverse = new ArrayList<>(scan.reverseOutputs());
        for (var tape : recorded.outputs().subList(body.outputs().size(), recorded.outputs().size())) {
            if (!stackable(tape)) return scan;
            var history = time == null ? StructuredOps.stackedHistoryType(tape.type())
                    : ValueTypes.withShape(tape.type(), ValueTypes.insertAxis(ValueTypes.shape(tape.type()), 0, time));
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

    private static StaticDimension fixedTime(Scan scan, Function<String, ValueType> visible) {
        int carry = scan.carried();
        for (int i = carry; i < scan.inputs().size(); i++) {
            var time = fixedExtent(visible.apply(scan.inputs().get(i)), scan.inputAxes().get(i - carry));
            if (time != null) return time;
        }
        // A pre-existing typed output can establish the time extent even if the
        // input is a lexical capture outside the block being observed.
        for (int i = carry; i < scan.outputs().size(); i++) {
            var time = fixedExtent(scan.outputs().get(i).type(), scan.outputAxes().get(i - carry));
            if (time != null) return time;
        }
        return null;
    }

    private static StaticDimension fixedExtent(ValueType type, int axis) {
        if (type == null) return null;
        var shape = ValueTypes.shape(type);
        return shape.isRanked() && shape.dimension(shape.normalizeAxis(axis)) instanceof StaticDimension extent ? extent : null;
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

    static Scan freeze(Scan scan, Map<String, Port> inputs, PackedReplaySlice.Replay replay, Supplier<String> names) {
        // An independent public coordinate cannot supply the private recurrence.
        return freeze(scan, replay, history -> !inputs.containsKey(history.name()), history -> {
            inputs.put(history.name(), history);
            return history;
        }, true, names);
    }

    static Scan freezeNested(Scan scan, Map<String, Port> enclosing, PackedReplaySlice.Replay replay,
                             RecordedLoopMasks.Rows parent, List<Step> parentSteps, Supplier<String> names) {
        return freeze(scan, replay, history -> {
            var stream = enclosing.get(history.name());
            return stream != null && history.type() instanceof ValueType.Tensor tensor
                    && matchingRows(stream, tensor.descriptor(), parent.axes());
        }, history -> parent.read(enclosing.get(history.name()), ((ValueType.Tensor) history.type()).descriptor(), parentSteps),
                false, names);
    }

    private static Scan freeze(Scan scan, PackedReplaySlice.Replay replay, Predicate<Port> isSaved, Function<Port, Port> saved,
                               boolean cutPublications, Supplier<String> names) {
        var body = scan.body();
        int carry = scan.carried();
        int axis = scan.batched() ? 1 : 0;
        var available = new HashMap<String, Port>();
        var sampleRows = cutPublications ? new RecordedLoopMasks.SampleRows() : null;
        for (int i = carry; i < scan.outputs().size(); i++) {
            // A saved stream already follows execution order; an original history with
            // a different axis or direction cannot be substituted without a layout transform.
            var port = scan.outputs().get(i);
            var row = body.outputs().get(i);
            if (!scan.reverseOutputs().get(i - carry) && streamsInOrder(port, scan.outputAxes().get(i - carry), axis)
                    && isSaved.test(port) && (sampleRows == null || sampleRows.canCut(body, row.name(), row.type())))
                available.merge(row.name(), port, RecordedLoopMasks::rankedHistory);
        }
        var fresh = freshNames(localNames(body), names);
        var rows = new LinkedHashMap<Port, Port>();
        var steps = new ArrayList<Step>(body.steps().size());
        if (!freezeBody(body, available, replay, steps, new RecordedLoopMasks.Rows(axis + 1, (history, descriptor, _) ->
                exactRows(history, descriptor, axis + 1)
                        ? rows.computeIfAbsent(history, _ -> new Port(fresh.get(), new ValueType.Tensor(descriptor))) : null), fresh))
            return null;
        if (rows.isEmpty()) return null;
        var operands = new ArrayList<>(scan.inputs());
        var formals = new ArrayList<>(body.inputs());
        var inputAxes = new ArrayList<>(scan.inputAxes());
        var reverseInputs = new ArrayList<>(scan.reverseInputs());
        for (var entry : rows.entrySet()) {
            var history = saved.apply(entry.getKey());
            if (history == null) return null;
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
            // Only a root input replaces the original publication. A nested
            // tape row has a fresh name and does not stand in for local users.
            if (cutPublications && rows.containsKey(port)) continue;
            outputs.add(port);
            emissions.add(body.outputs().get(i));
            if (i >= carry) {
                axes.add(scan.outputAxes().get(i - carry));
                reverse.add(scan.reverseOutputs().get(i - carry));
            }
        }
        var frozen = new Scan(scan.lengths(), scan.batched(), operands, inputAxes, reverseInputs, axes, reverse,
                new Block(formals, steps, emissions, body.description(), body.quantization()), outputs);
        replay.scanInputs().put(frozen, scan.inputs().size());
        return frozen;
    }

    private static boolean streamsInOrder(Port history, int axis, int timeAxis) {
        return history.type() instanceof ValueType.Tensor tensor && tensor.descriptor().shape().isRanked()
                && (axis == timeAxis || axis == timeAxis - tensor.descriptor().shape().rank());
    }

    private static Scan withPublications(Scan scan, Block body, List<Port> outputs, List<Integer> axes, List<Boolean> reverse) {
        return new Scan(scan.lengths(), scan.batched(), scan.inputs(), scan.inputAxes(), scan.reverseInputs(), axes, reverse, body, outputs);
    }
}
