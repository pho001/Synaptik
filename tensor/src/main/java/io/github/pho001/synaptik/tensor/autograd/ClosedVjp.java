package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.*;
import java.util.*;

/** Positional rebinding and reverse traversal of a closed lexical DAG. */
final class ClosedVjp {
    private ClosedVjp() {}

    static IdentityHashMap<Tensor, Tensor> bind(FunctionBody body, List<Tensor> inputs) {
        return bind(body.formals(), body.producers(), inputs);
    }

    static IdentityHashMap<Tensor, Tensor> bind(List<Tensor> formals, List<TensorProducer> producers,
                                               List<Tensor> inputs) {
        var values = new IdentityHashMap<Tensor, Tensor>();
        for (int i = 0; i < formals.size(); i++) values.put(formals.get(i), inputs.get(i));
        for (TensorProducer producer : producers) {
            var rebound = new TensorProducer(producer.operation(), producer.inputs().stream().map(values::get).toList());
            for (int i = 0; i < producer.outputs().size(); i++) values.put(producer.output(i), rebound.output(i));
        }
        return values;
    }
    /**
     * Independent publications let a consumer keep just its local reverse route. One
     * giant tuple would retain every unrelated input gradient in each replay region.
     */
    static List<Tensor> conditional(Tensor predicate, List<Tensor> actuals, FunctionBody whenTrue, FunctionBody whenFalse) {
        return ClosedProjection.values(If.apply(predicate, actuals, whenTrue, whenFalse));
    }

    static List<Tensor> reverse(FunctionBody body, Tensor root, List<Tensor> inputs, Tensor seed) {
        return reverse(body, List.of(root), inputs, List.of(seed));
    }

    static List<Tensor> reverse(FunctionBody body, List<Tensor> roots, List<Tensor> inputs, List<Tensor> seeds) {
        var primals = bind(body, inputs);
        var gradients = new IdentityHashMap<Tensor, Tensor>();
        for (int i = 0; i < roots.size(); i++)
            if (seeds.get(i) != null) gradients.merge(roots.get(i), seeds.get(i), Tensor::add);
        var context = new VjpContext();
        for (TensorProducer producer : body.producers().reversed()) {
            List<Tensor> contributions = VjpDispatcher.applyJoint(producer.operation(),
                    producer.inputs().stream().map(primals::get).toList(),
                    producer.outputs().stream().map(primals::get).toList(),
                    producer.outputs().stream().map(gradients::get).toList(), context);
            for (int i = 0; i < contributions.size(); i++) {
                Tensor value = contributions.get(i);
                if (value != null) gradients.merge(producer.inputs().get(i), value, Tensor::add);
            }
        }
        return body.formals().stream().map(value -> {
            Tensor gradient = gradients.get(value);
            return gradient == null ? null : context.bind(gradient);
        }).toList();
    }
}
