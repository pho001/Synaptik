package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.internal.UnaryStep;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.Function;
import java.util.function.UnaryOperator;

/** Stateless model boundaries over the ordinary tensor inference and differentiation path. */
final class LayerModels {
    private LayerModels() {}

    static Model unary(String name, TensorDescriptor input, PrecisionPolicy policy, UnaryStep step) {
        return unary(name, input, policy, step.kind(), step.attributes(), step.operation());
    }

    static Model unary(String name, TensorDescriptor input, PrecisionPolicy policy, String kind,
                       Map<String, String> attributes, UnaryOperator<Tensor> operation) {
        Objects.requireNonNull(operation, "operation");
        return create(name, List.of(input), policy, kind, attributes,
                values -> List.of(operation.apply(values.getFirst())));
    }

    static Model create(String name, List<TensorDescriptor> inputs, PrecisionPolicy policy, String kind,
                        Map<String, String> attributes, Function<List<Tensor>, List<Tensor>> operation) {
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        Objects.requireNonNull(operation, "operation");
        Model model = Model.define(policy, inputs, new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(operation.apply(values)));
        return LayerState.describe(model, name, kind, attributes);
    }
}
