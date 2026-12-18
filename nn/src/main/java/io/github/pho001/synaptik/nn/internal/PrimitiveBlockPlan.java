package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.Operation;
import java.util.List;
import java.util.Map;

/** A stateless, single-output primitive followed by optional unary primitives. */
public record PrimitiveBlockPlan(String name, String kind, Map<String, String> options,
                                 List<Operation> operations) implements DeclaredPlan {
    public PrimitiveBlockPlan {
        options = Map.copyOf(options);
        operations = List.copyOf(operations);
        if (operations.isEmpty()) throw new IllegalArgumentException("Expected at least one primitive operation");
    }

    @Override public ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> bindings, ForwardMode mode) {
        var operands = inputs;
        for (var operation : operations) {
            var producer = new TensorProducer(operation, operands);
            if (producer.outputs().size() != 1)
                throw new IllegalArgumentException("Expected one result per primitive operation");
            operands = producer.outputs();
        }
        return ForwardResult.of(operands.getFirst());
    }

    @Override public ModelStructure declaration(LayerInfo boundary) {
        if (!boundary.stateNames().isEmpty()) throw new IllegalArgumentException("Primitive blocks are stateless");
        return LayerBlockPlan.declaration(boundary, name, kind, options);
    }
}
