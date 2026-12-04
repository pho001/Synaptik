package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ModelCompositionExecutionTest {
    @Test void sharedUpdatesAreSequentialWithoutRewritingPreviouslyComputedInputs() {
        Tensor p = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor offset = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var input = new TensorDescriptor(DataType.FLOAT64, Shape.of(1));
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, p.descriptor()),
                new StateEntry("offset", StateRole.BUFFER, offset.descriptor())));
        Model block = Model.define(PrecisionPolicy.FLOAT64, List.of(input), schema,
                Map.of("p", p, "offset", offset),
                Map.of("p", new Model.Initialization(Initializers.constant(2), 0),
                        "offset", new Model.Initialization(Initializers.constant(1), 0)),
                (values, state, mode) -> new ForwardResult(
                        List.of(values.getFirst().mul(state.get("p")).add(state.get("offset"))),
                        mode == ForwardMode.TRAINING
                                ? Map.of("offset", state.get("offset").add(ScalarValue.float64(1))) : Map.of()));
        Model model = Model.builder().input(DataType.FLOAT64, 1)
                .then("first", block).then("second", block).build();
        Tensor x = Tensor.input(input);
        ForwardResult training = model.forward(List.of(x), ForwardMode.TRAINING);
        Tensor gradient = training.output().sum().backward().get(p);
        Tensor second = gradient.backward().get(p);
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            var bindings = Map.of(x, HostValue.doubles(Shape.of(1), 3),
                    p, HostValue.doubles(Shape.scalar(), 2), offset, HostValue.doubles(Shape.scalar(), 1));
            var result = execution.compute(List.of(training.output(), training.updates().get("first/offset"),
                    gradient, second), bindings);
            assertArrayEquals(new double[]{16}, result.get(0).toDoubleArray());
            assertArrayEquals(new double[]{3}, result.get(1).toDoubleArray());
            assertArrayEquals(new double[]{13}, result.get(2).toDoubleArray());
            assertArrayEquals(new double[]{6}, result.get(3).toDoubleArray());
            ForwardResult inference = model.forward(List.of(x), ForwardMode.INFERENCE);
            assertTrue(inference.updates().isEmpty());
            assertArrayEquals(new double[]{15}, execution.compute(inference.output(), bindings).toDoubleArray());
            Model residual = Model.builder().input(DataType.FLOAT64, 1).residual("skip", block).build();
            assertArrayEquals(new double[]{10}, execution.compute(residual.forward(x), bindings).toDoubleArray());
        }
        assertEquals(1, model.summary().parameterCount());
        assertEquals(16, model.summary().stateBytes());
    }
}
