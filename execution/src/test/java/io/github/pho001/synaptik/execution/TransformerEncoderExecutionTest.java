package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.FeedForward;
import io.github.pho001.synaptik.nn.layers.Layers;
import io.github.pho001.synaptik.nn.layers.TransformerEncoder;
import io.github.pho001.synaptik.nn.layers.TransformerNormalization;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class TransformerEncoderExecutionTest {
    @Test void bothNormalizationsAndFeedForwardsPreserveCausalityAndIgnoreNonfinitePaddingInAllGradients() {
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.of(1, 3, 4));
        var maskDescriptor = new TensorDescriptor(DataType.BOOL, Shape.of(1, 3));
        Tensor x = Tensor.input(descriptor), mask = Tensor.input(maskDescriptor);
        for (var normalization : TransformerNormalization.values()) {
            for (var feedForward : FeedForward.Activation.values()) {
                Model model = Layers.transformerEncoder("encoder", descriptor,
                        TransformerEncoder.Options.defaults(2, 8, PrecisionPolicy.FLOAT64, 17)
                                .normalization(normalization).feedForward(feedForward)
                                .paddingMask(true).causal(true).rotary(true));
                Tensor output = model.forward(List.of(x, mask)).getFirst();
                var gradients = output.mul(output).sum().backward();
                var roots = new ArrayList<Tensor>(); roots.add(output); roots.add(gradients.get(x));
                for (String name : model.parameters()) roots.add(gradients.get(model.stateInputs().get(name)));
                var bindings = new IdentityHashMap<Tensor, HostValue>();
                bindings.put(x, HostValue.doubles(descriptor.shape(),
                        1, -1, .5, 2, .25, .5, -.75, 1, Double.NaN, Double.NaN, Double.NaN, Double.NaN));
                bindings.put(mask, HostValue.copyOf(maskDescriptor, new byte[]{1, 1, 0}));
                var snapshot = model.initialState();
                model.stateInputs().forEach((name, value) -> bindings.put(value,
                        HostValue.copyOf(value.descriptor(), snapshot.data(name).toArray(ValueLayout.JAVA_BYTE))));
                try (var runtime = XlaBackend.open()) {
                    var execution = Execution.on(runtime);
                    var values = execution.compute(roots, bindings);
                    for (HostValue value : values)
                        for (double number : value.toDoubleArray()) assertTrue(Double.isFinite(number));
                    double[] actual = values.get(0).toDoubleArray(), gradient = values.get(1).toDoubleArray();
                    for (int index = 8; index < 12; index++) {
                        assertEquals(0, actual[index]); assertEquals(0, gradient[index]);
                    }
                    bindings.put(x, HostValue.doubles(descriptor.shape(),
                            1, -1, .5, 2, 17, 8, 3, 2, Double.NaN, Double.NaN, Double.NaN, Double.NaN));
                    double[] changed = execution.compute(output, bindings).toDoubleArray();
                    for (int index = 0; index < 4; index++) assertEquals(actual[index], changed[index], 1e-10);
                }
            }
        }
    }
}
