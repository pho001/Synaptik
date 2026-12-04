package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import static org.junit.jupiter.api.Assertions.*;

class LinearTest {
    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void declaresCanonicalNamedStaticParametersWithoutInitializingThem(PrecisionPolicy policy) {
        Linear layer = new Linear("encoder/projection", 3, 5, true, policy);
        Tensor weight = layer.weight();
        Tensor bias = layer.bias().orElseThrow();
        assertSame(policy, layer.policy());
        assertEquals(new TensorDescriptor(policy.parameterType(), Shape.of(5, 3)), weight.descriptor());
        assertEquals(new TensorDescriptor(policy.parameterType(), Shape.of(5)), bias.descriptor());
        assertNotSame(weight, bias);
        assertTrue(weight.provenance().isEmpty());
        assertTrue(bias.provenance().isEmpty());
        assertEquals(List.of("encoder/projection/bias", "encoder/projection/weight"), layer.parameters());
        assertEquals(Map.of("encoder/projection/weight", weight, "encoder/projection/bias", bias),
                layer.stateInputs());
        assertEquals(List.of(
                new StateEntry("encoder/projection/bias", StateRole.PARAMETER, bias.descriptor()),
                new StateEntry("encoder/projection/weight", StateRole.PARAMETER, weight.descriptor())),
                layer.schema().entries());
        assertSame(weight, layer.stateInputs().get("encoder/projection/weight"));
        assertSame(bias, layer.stateInputs().get("encoder/projection/bias"));
        assertThrows(UnsupportedOperationException.class, () -> layer.stateInputs().clear());
        assertThrows(UnsupportedOperationException.class, () -> layer.parameters().clear());
        assertThrows(UnsupportedOperationException.class, () -> layer.schema().entries().clear());
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void omitsBiasEntirelyWhenNotRequested(PrecisionPolicy policy) {
        Linear layer = new Linear("projection", 3, 5, false, policy);
        assertTrue(layer.bias().isEmpty());
        assertEquals(List.of("projection/weight"), layer.parameters());
        assertEquals(Map.of("projection/weight", layer.weight()), layer.stateInputs());
        assertEquals(List.of(new StateEntry("projection/weight", StateRole.PARAMETER,
                new TensorDescriptor(policy.parameterType(), Shape.of(5, 3)))), layer.schema().entries());
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void preservesLeadingGeometryAndProducesComputeType(PrecisionPolicy policy) {
        for (boolean bias : List.of(false, true)) {
            Linear layer = new Linear("projection", 3, 5, bias, policy);
            for (DataType inputType : List.of(policy.parameterType(), policy.computeType())) {
                assertForwardDescriptor(layer, inputType, Shape.of(3), Shape.of(5));
                assertForwardDescriptor(layer, inputType, Shape.of(7, 3), Shape.of(7, 5));
                assertForwardDescriptor(layer, inputType, Shape.of(2, 7, 3), Shape.of(2, 7, 5));
                assertForwardDescriptor(layer, inputType, Shape.of(2, 4, 7, 3), Shape.of(2, 4, 7, 5));
                assertForwardDescriptor(layer, inputType, Shape.of(0, 3), Shape.of(0, 5));
            }
        }
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void admitsOnlyItsExplicitParameterAndComputeTypes(PrecisionPolicy policy) {
        Linear layer = new Linear("projection", 3, 5, true, policy);
        for (DataType inputType : DataType.values()) {
            Tensor input = Tensor.input(inputType, Shape.of(2, 3));
            if (inputType == policy.parameterType() || inputType == policy.computeType()) {
                assertEquals(new TensorDescriptor(policy.computeType(), Shape.of(2, 5)),
                        layer.forward(input).descriptor());
            } else {
                assertThrows(IllegalArgumentException.class, () -> layer.forward(input),
                        policy + " must reject " + inputType);
            }
        }
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void rejectsScalarInputsAndIncompatibleFinalFeatures(PrecisionPolicy policy) {
        Linear layer = new Linear("projection", 3, 5, false, policy);
        assertThrows(IllegalArgumentException.class,
                () -> layer.forward(Tensor.input(policy.parameterType(), Shape.scalar())));
        assertThrows(IllegalArgumentException.class,
                () -> layer.forward(Tensor.input(policy.parameterType(), Shape.of(4))));
        assertThrows(IllegalArgumentException.class,
                () -> layer.forward(Tensor.input(policy.computeType(), Shape.of(3, 4))));
        assertThrows(NullPointerException.class, () -> layer.forward(null));
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void preservesSymbolicBatchDimensionsAndDefersUnknownContractionSize(PrecisionPolicy policy) {
        Linear layer = new Linear("projection", 3, 5, true, policy);
        var batch = new DynamicDimension("batch");
        var sequence = new DynamicDimension("sequence");
        var features = new DynamicDimension("features");
        Tensor input = Tensor.input(policy.parameterType(), Shape.ofDimensions(batch, sequence, features));
        Tensor result = layer.forward(input);
        assertEquals(new TensorDescriptor(policy.computeType(),
                Shape.ofDimensions(batch, sequence, new StaticDimension(5))), result.descriptor());
        assertSame(batch, result.descriptor().shape().dimension(0));
        assertSame(sequence, result.descriptor().shape().dimension(1));
        assertSame(features, input.descriptor().shape().dimension(2));
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void applyingTheDeclarationDoesNotChangeInputOrParameterIdentitiesAndMetadata(PrecisionPolicy policy) {
        Linear layer = new Linear("projection", 3, 5, true, policy);
        Tensor input = Tensor.input(policy.parameterType(), Shape.of(2, 3));
        Tensor weight = layer.weight();
        Tensor bias = layer.bias().orElseThrow();
        var schema = layer.schema();
        var bindings = layer.stateInputs();
        Tensor first = layer.forward(input);
        Tensor second = layer.forward(input);
        assertNotSame(first, second);
        assertSame(weight, layer.weight());
        assertSame(bias, layer.bias().orElseThrow());
        assertSame(schema, layer.schema());
        assertSame(bindings, layer.stateInputs());
        assertSame(weight, bindings.get("projection/weight"));
        assertSame(bias, bindings.get("projection/bias"));
        assertEquals(new TensorDescriptor(policy.parameterType(), Shape.of(2, 3)), input.descriptor());
        assertEquals(new TensorDescriptor(policy.parameterType(), Shape.of(5, 3)), weight.descriptor());
        assertEquals(new TensorDescriptor(policy.parameterType(), Shape.of(5)), bias.descriptor());
        assertTrue(input.provenance().isEmpty());
        assertTrue(weight.provenance().isEmpty());
        assertTrue(bias.provenance().isEmpty());
    }

    @Test
    void preservesExactNamesButDoesNotShareLeavesBetweenDeclarations() {
        Linear first = new Linear("encoder/e\u0301", 1, 1, true, PrecisionPolicy.FLOAT32);
        Linear second = new Linear("encoder/e\u0301", 1, 1, true, PrecisionPolicy.FLOAT32);
        assertEquals(List.of("encoder/e\u0301/bias", "encoder/e\u0301/weight"), first.parameters());
        assertEquals(first.schema(), second.schema());
        assertNotSame(first.weight(), second.weight());
        assertNotSame(first.bias().orElseThrow(), second.bias().orElseThrow());
    }

    @Test
    void rejectsInvalidNamesNonPositiveFeaturesAndUnrepresentableStateSizes() {
        for (String name : List.of("", "/a", "a/", "a//b", ".", "..", "a/./b", "a/../b",
                "a\\b", "a\n", "\ud800", "\udc00")) {
            assertThrows(IllegalArgumentException.class,
                    () -> new Linear(name, 3, 5, true, PrecisionPolicy.FLOAT32), name);
        }
        for (long count : List.of(0L, -1L, Long.MIN_VALUE)) {
            assertThrows(IllegalArgumentException.class,
                    () -> new Linear("projection", count, 5, false, PrecisionPolicy.FLOAT32));
            assertThrows(IllegalArgumentException.class,
                    () -> new Linear("projection", 3, count, false, PrecisionPolicy.FLOAT32));
        }
        assertThrows(IllegalArgumentException.class,
                () -> new Linear("projection", Long.MAX_VALUE, 2, false, PrecisionPolicy.FLOAT32));
        assertThrows(IllegalArgumentException.class,
                () -> new Linear("projection", Long.MAX_VALUE, 1, false, PrecisionPolicy.FLOAT64));
        assertThrows(NullPointerException.class,
                () -> new Linear(null, 3, 5, false, PrecisionPolicy.FLOAT32));
        assertThrows(NullPointerException.class,
                () -> new Linear("projection", 3, 5, false, null));
    }

    @Test
    void rawAutocastAcceptsChainedLowInputsWithoutRepromotingBiasOrChangingState() {
        var layer = new Linear("scoped", 3, 4, true, PrecisionPolicy.FLOAT32);
        for (DataType target : List.of(DataType.FLOAT16, DataType.BFLOAT16)) {
            Autocast.to(target).run(() -> {
                for (DataType inputType : List.of(DataType.FLOAT32, DataType.FLOAT16, DataType.BFLOAT16)) {
                    Tensor output = layer.forward(Tensor.input(inputType, Shape.of(2, 3)));
                    assertEquals(target, output.descriptor().dataType());
                    assertTrue(output.provenance().orElseThrow().producer().inputs().stream()
                            .allMatch(value -> value.descriptor().dataType() == target));
                }
                for (DataType invalid : List.of(DataType.FLOAT64, DataType.INT32, DataType.BOOL,
                        DataType.FLOAT8_E4M3, DataType.FLOAT8_E5M2)) {
                    assertThrows(IllegalArgumentException.class,
                            () -> layer.forward(Tensor.input(invalid, Shape.of(2, 3))));
                }
                assertEquals(DataType.FLOAT32, layer.weight().descriptor().dataType());
                assertEquals(DataType.FLOAT32, layer.bias().orElseThrow().descriptor().dataType());
            });
        }
        assertEquals(DataType.FLOAT32, layer.forward(Tensor.input(DataType.FLOAT32, Shape.of(2, 3)))
                .descriptor().dataType());
        assertThrows(IllegalArgumentException.class,
                () -> layer.forward(Tensor.input(DataType.FLOAT16, Shape.of(2, 3))));
        var doubleLayer = new Linear("double", 3, 4, true, PrecisionPolicy.FLOAT64);
        assertEquals(DataType.FLOAT64, Autocast.to(DataType.FLOAT16)
                .call(() -> doubleLayer.forward(Tensor.input(DataType.FLOAT64, Shape.of(2, 3))))
                .descriptor().dataType());
    }

    private static void assertForwardDescriptor(Linear layer, DataType inputType,
                                                Shape inputShape, Shape outputShape) {
        Tensor input = Tensor.input(inputType, inputShape);
        assertEquals(new TensorDescriptor(layer.policy().computeType(), outputShape),
                layer.forward(input).descriptor());
    }
}
