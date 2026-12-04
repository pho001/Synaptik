package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import java.util.AbstractMap;
import java.util.IdentityHashMap;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;

/** Test-only lexical interpreter: unselected branches and unused operands stay unevaluated. */
final class IfEvaluator {
    private IfEvaluator() {}

    static double[] evaluate(StructuredOperation.If operation, Tensor output,
                              Function<Tensor, double[]> evaluate) {
        var provenance = output.provenance().orElseThrow();
        var inputs = provenance.producer().inputs();
        boolean selectedTrue = evaluate.apply(inputs.getFirst())[0] != 0;
        int publicCount = operation.whenTrue().outputs().size();
        int falseOffset = publicCount + operation.whenTrue().retainedValues().size();
        int slot = provenance.outputIndex();
        if (slot >= publicCount && (slot < falseOffset) != selectedTrue)
            return new double[Math.toIntExact(output.descriptor().shape().elementCount())];
        FunctionBody body = selectedTrue ? operation.whenTrue() : operation.whenFalse();
        Tensor root = slot < publicCount ? body.outputs().get(slot)
                : body.retainedValues().get(slot - (selectedTrue ? publicCount : falseOffset));
        var actuals = new IdentityHashMap<Tensor, Tensor>();
        for (int i = 0; i < body.formals().size(); i++) actuals.put(body.formals().get(i), inputs.get(i + 1));
        Map<Tensor, double[]> locals = new AbstractMap<>() {
            private final Map<Tensor, double[]> cache = new IdentityHashMap<>();
            @Override public double[] get(Object key) {
                Tensor actual = actuals.get(key);
                return actual == null ? null : cache.computeIfAbsent((Tensor) key, ignored -> evaluate.apply(actual));
            }
            @Override public Set<Entry<Tensor, double[]>> entrySet() { return cache.entrySet(); }
        };
        return TensorEvaluator.evaluate(root, locals);
    }
}
