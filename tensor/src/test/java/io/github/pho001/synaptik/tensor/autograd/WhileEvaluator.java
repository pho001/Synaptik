package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;

import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/** Dynamic, lexical test interpreter; deliberately not a production runtime. */
final class WhileEvaluator {
    private WhileEvaluator() {}

    static double[] evaluate(StructuredOperation.While operation, Tensor output,
                             Function<Tensor, double[]> evaluate) {
        var provenance = output.provenance().orElseThrow();
        List<Tensor> inputs = provenance.producer().inputs();
        var carry = new ArrayList<double[]>();
        for (int i = 0; i < operation.carryCount(); i++) {
            carry.add(evaluate.apply(inputs.get(i)));
        }
        var invariantCache = new IdentityHashMap<Tensor, double[]>();
        while (true) {
            Map<Tensor, double[]> conditionBindings = bindings(operation.condition(), carry, inputs,
                    invariantCache, evaluate);
            double[] predicate = TensorEvaluator.evaluate(operation.condition().outputs().getFirst(), conditionBindings);
            if (predicate[0] == 0) {
                return carry.get(provenance.outputIndex());
            }
            Map<Tensor, double[]> bodyBindings = bindings(operation.body(), carry, inputs, invariantCache, evaluate);
            var next = new ArrayList<double[]>();
            for (Tensor root : operation.body().outputs()) {
                next.add(TensorEvaluator.evaluate(root, bodyBindings));
            }
            carry = next;
        }
    }

    private static Map<Tensor, double[]> bindings(FunctionBody template, List<double[]> carry,
                                                  List<Tensor> inputs, Map<Tensor, double[]> invariantCache,
                                                  Function<Tensor, double[]> evaluate) {
        var invariantSources = new IdentityHashMap<Tensor, Tensor>();
        for (int i = carry.size(); i < inputs.size(); i++) {
            invariantSources.put(template.formals().get(i), inputs.get(i));
        }
        var values = new IdentityHashMap<Tensor, double[]>() {
            @Override public double[] get(Object key) {
                double[] value = super.get(key);
                if (value != null) return value;
                Tensor source = invariantSources.get(key);
                if (source == null) return null;
                value = invariantCache.computeIfAbsent(source, evaluate);
                put((Tensor) key, value);
                return value;
            }
        };
        for (int i = 0; i < carry.size(); i++) values.put(template.formals().get(i), carry.get(i));
        return values;
    }
}
