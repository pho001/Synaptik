package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredInference;
import io.github.pho001.synaptik.tensor.operation.ScanActivity;
import java.util.*;
import java.util.function.Function;

/** Small all-valid static-shape loop interpreter for formula regression tests, not a backend. */
final class StructuredEvaluator {
    private StructuredEvaluator() {}
    static double[] evaluate(StructuredOperation operation, Tensor output, Function<Tensor, double[]> evaluate) {
        if (operation instanceof StructuredOperation.If conditional)
            return IfEvaluator.evaluate(conditional, output, evaluate);
        if (operation instanceof StructuredOperation.While loop)
            return WhileEvaluator.evaluate(loop, output, evaluate);
        if (!(operation instanceof StructuredOperation.Scan scan) || scan.lengthAware())
            throw new AssertionError("test interpreter supports only all-valid general scans");
        TensorProducer producer = output.provenance().orElseThrow().producer(); ScanBody body = scan.body();
        int c = body.carry().size(), s = body.step().size();
        int time = Math.toIntExact(StructuredInference.time(scan, producer.inputs().stream().map(Tensor::descriptor).toList()));
        var carry = new ArrayList<double[]>();
        for (int i = 0; i < c; i++) carry.add(evaluate.apply(producer.inputs().get(i)));
        var ports = new ArrayList<double[]>();
        for (Tensor port : producer.outputs()) ports.add(new double[Math.toIntExact(port.descriptor().shape().elementCount())]);
        var sequences = new ArrayList<double[]>();
        for (int i = 0; i < s; i++) sequences.add(evaluate.apply(producer.inputs().get(c + i)));
        var invariantValues = new ArrayList<double[]>();
        for (int i = 0; i < body.invariants().size(); i++) invariantValues.add(evaluate.apply(producer.inputs().get(c + s + i)));
        ScanActivity activity = body.activity().orElse(null);
        boolean[] presence = activity == null ? new boolean[0] : new boolean[activity.channelCount()];
        for (int i = 0; i < presence.length; i++) presence[i] = activity.initialPresence().get(i);
        for (int iteration = 0; iteration < time; iteration++) {
            int t = scan.reverse() ? time - 1 - iteration : iteration;
            var locals = new IdentityHashMap<Tensor, double[]>();
            for (int i = 0; i < c; i++) locals.put(body.carry().get(i), carry.get(i));
            for (int i = 0; i < s; i++) {
                int count = Math.toIntExact(body.step().get(i).descriptor().shape().elementCount());
                locals.put(body.step().get(i), Arrays.copyOfRange(sequences.get(i), t * count, (t + 1) * count));
            }
            for (int i = 0; i < body.invariants().size(); i++) locals.put(body.invariants().get(i), invariantValues.get(i));
            Map<Tensor, Tensor> rebound = activity == null ? Map.of() : activeBody(body, activity, presence, locals);
            var next = new ArrayList<double[]>();
            for (Tensor root : body.nextCarry()) next.add(TensorEvaluator.evaluate(rebound.getOrDefault(root, root), locals));
            if (activity != null) {
                boolean[] following = activity.nextPresence(presence);
                for (int i = 0; i < following.length; i++) if (!following[i]) Arrays.fill(next.get(i), 0);
                presence = following;
            }
            var histories = new ArrayList<>(body.emissions()); histories.addAll(body.retainedValues());
            for (int i = 0; i < histories.size(); i++) {
                Tensor root = histories.get(i);
                double[] values = TensorEvaluator.evaluate(rebound.getOrDefault(root, root), locals);
                System.arraycopy(values, 0, ports.get(c + i), t * values.length, values.length);
            }
            carry = next;
        }
        for (int i = 0; i < c; i++) ports.set(i, carry.get(i).clone());
        return ports.get(output.provenance().orElseThrow().outputIndex());
    }
    private static Map<Tensor, Tensor> activeBody(ScanBody body, ScanActivity activity, boolean[] presence,
                                                 Map<Tensor, double[]> values) {
        var rebound = new IdentityHashMap<Tensor, Tensor>();
        for (Tensor formal : body.formals()) rebound.put(formal, formal);
        for (TensorProducer producer : body.producers()) {
            ScanActivity.Merge merge = activity.merges().get(producer);
            List<Integer> accumulator = activity.accumulators().get(producer);
            List<Integer> scope = activity.operations().get(producer);
            boolean left = merge != null && activity.active(merge.left(), presence);
            boolean right = merge != null && activity.active(merge.right(), presence);
            if (merge != null && left != right) {
                rebound.put(producer.output(0), rebound.get(producer.inputs().get(left ? 0 : 1)));
            } else if (accumulator != null && !activity.active(accumulator, presence)) {
                rebound.put(producer.output(0), rebound.get(producer.inputs().getFirst()));
            } else if (scope != null && !activity.active(scope, presence)) {
                for (Tensor output : producer.outputs()) {
                    Tensor zero = Tensor.input(output.descriptor()); rebound.put(output, zero);
                    values.put(zero, new double[Math.toIntExact(output.descriptor().shape().elementCount())]);
                }
            } else {
                TensorProducer replacement = new TensorProducer(producer.operation(), producer.inputs().stream().map(rebound::get).toList());
                for (int i = 0; i < producer.outputs().size(); i++) rebound.put(producer.output(i), replacement.output(i));
            }
        }
        return rebound;
    }
}
