package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseInference;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.ops.UnaryOps;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.function.Function;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class TensorExtendedElementwiseTest {
    @Test
    void binaryExtremaAreNumericButPowerIsFloatingOnlyBeforeBroadcasting() {
        Tensor left = Tensor.input(DataType.INT32, Shape.of(2, 1));
        Tensor right = Tensor.input(DataType.INT64, Shape.of(1, 3));
        for (Tensor result : List.of(left.minimum(right), left.maximum(right))) {
            assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(2, 3)), result.descriptor());
            assertEquals(List.of(left, right), result.provenance().orElseThrow().producer().inputs());
        }
        Tensor incompatible = Tensor.input(DataType.INT64, Shape.of(4, 3));
        assertEquals("POW does not support integral data types",
                assertThrows(IllegalArgumentException.class, () -> left.pow(incompatible)).getMessage());
        assertThrows(IllegalArgumentException.class, () -> left.minimum(Tensor.input(DataType.FLOAT64, Shape.scalar())));
    }

    @Test
    void scalarSitesRetainExactParametersAndDoubleMeansFloat64() {
        ScalarValue exact = ScalarValue.int64(9_007_199_254_740_993L);
        Tensor integer = Tensor.input(DataType.INT64, Shape.of(0, 2));
        Tensor sum = integer.add(exact);
        var operation = (ElementwiseOperation.ScalarAdd) sum.provenance().orElseThrow().producer().operation();
        assertSame(exact, operation.value());
        assertSame(integer.descriptor().shape(), sum.descriptor().shape());
        assertEquals(List.of(integer), sum.provenance().orElseThrow().producer().inputs());
        assertThrows(IllegalArgumentException.class, () -> integer.add(1.0));
        assertThrows(IllegalArgumentException.class, () -> integer.div(exact));
        assertThrows(IllegalArgumentException.class, () -> integer.pow(exact));
        Tensor single = Tensor.input(DataType.FLOAT32, Shape.scalar());
        assertThrows(IllegalArgumentException.class, () -> single.mul(2.0));
        ScalarValue nan = ScalarValue.float32(Float.intBitsToFloat(0xFFC01234));
        var nanOperation = (ElementwiseOperation.ScalarMaximum) single.maximum(nan)
                .provenance().orElseThrow().producer().operation();
        assertSame(nan, nanOperation.value());
        assertInstanceOf(ElementwiseOperation.ScalarMaximum.class,
                integer.clampMin(exact).provenance().orElseThrow().producer().operation());
        assertInstanceOf(ElementwiseOperation.ScalarMinimum.class,
                integer.clampMax(exact).provenance().orElseThrow().producer().operation());
    }

    @Test
    void clampValidatesRepresentedBoundsButAdmitsNaNsAndBothSignedZeroOrders() {
        for (DataType type : DataType.values()) {
            if (!type.isFloating()) continue;
            Tensor input = Tensor.input(type, Shape.of(0));
            ScalarValue zero = ScalarValue.zero(type);
            ScalarValue one = ScalarValue.one(type);
            assertEquals(input.descriptor(), input.clamp(zero, one).descriptor());
            assertThrows(IllegalArgumentException.class, () -> input.clamp(one, zero));
        }
        Tensor input = Tensor.input(DataType.FLOAT64, Shape.scalar());
        ScalarValue negativeZero = ScalarValue.float64(-0.0);
        ScalarValue positiveZero = ScalarValue.float64(0.0);
        for (Tensor result : List.of(input.clamp(negativeZero, positiveZero), input.clamp(positiveZero, negativeZero),
                input.clamp(Double.NaN, 0), input.clamp(0, Double.NaN), input.clamp(1, 1))) {
            assertInstanceOf(ElementwiseOperation.Clamp.class, result.provenance().orElseThrow().producer().operation());
        }
        assertThrows(IllegalArgumentException.class, () -> input.clamp(ScalarValue.float32(0), ScalarValue.float32(1)));
        assertThrows(IllegalArgumentException.class, () -> input.clamp(ScalarValue.float64(0), ScalarValue.float32(1)));
        assertThrows(IllegalArgumentException.class,
                () -> Tensor.input(DataType.INT64, Shape.scalar()).clamp(ScalarValue.int64(0), ScalarValue.int64(1)));
    }

    @Test
    void unaryOperationsAdmitOnlyTheirNumericCategoriesAndPreserveExactShape() {
        List<Function<Tensor, Tensor>> functions = List.of(UnaryOps::log1p, UnaryOps::expm1,
                UnaryOps::sin, UnaryOps::cos,
                Tensor::acos, Tensor::asin, Tensor::atan, Tensor::acosh, Tensor::asinh, Tensor::atanh,
                Tensor::cosh, Tensor::sinh, Tensor::tan, Tensor::round,
                UnaryOps::erf, UnaryOps::rsqrt, UnaryOps::floor, UnaryOps::ceil, UnaryOps::sign,
                UnaryOps::sigmoid, UnaryOps::tanh, UnaryOps::gelu, UnaryOps::geluTanhApproximation, UnaryOps::silu);
        for (DataType type : DataType.values()) {
            Tensor input = Tensor.input(type, Shape.of(0, 2));
            for (var function : functions) {
                if (type.isFloating()) {
                    Tensor result = function.apply(input);
                    assertEquals(type, result.descriptor().dataType());
                    assertSame(input.descriptor().shape(), result.descriptor().shape());
                    assertEquals(List.of(input), result.provenance().orElseThrow().producer().inputs());
                } else {
                    assertThrows(IllegalArgumentException.class, () -> function.apply(input));
                }
            }
            for (var function : List.<Function<Tensor, Tensor>>of(UnaryOps::abs, UnaryOps::relu)) {
                if (type.isBoolean()) {
                    assertThrows(IllegalArgumentException.class, () -> function.apply(input));
                } else {
                    var result = function.apply(input);
                    assertEquals(input.descriptor(), result.descriptor());
                }
            }
        }
    }

    @Test
    void trigonometricFunctionsAreFirstClassAndValidateDescriptorOnlyCalls() {
        Shape shape = Shape.ofDimensions(new DynamicDimension("batch"));
        Tensor input = Tensor.input(DataType.FLOAT64, shape);
        for (Tensor result : List.of(input.sin(), input.cos())) {
            assertSame(shape, result.descriptor().shape());
            assertEquals(List.of(input), result.provenance().orElseThrow().producer().inputs());
        }
        assertInstanceOf(ElementwiseOperation.Sin.class, input.sin().provenance().orElseThrow().producer().operation());
        assertInstanceOf(ElementwiseOperation.Cos.class, input.cos().provenance().orElseThrow().producer().operation());
        for (var operation : List.of(new ElementwiseOperation.Sin(), new ElementwiseOperation.Cos())) {
            assertEquals(List.of(input.descriptor()), ElementwiseInference.infer(operation, List.of(input.descriptor())));
            assertThrows(IllegalArgumentException.class, () -> ElementwiseInference.infer(operation, List.of()));
            assertThrows(IllegalArgumentException.class,
                    () -> ElementwiseInference.infer(operation, List.of(input.descriptor(), input.descriptor())));
            for (DataType type : List.of(DataType.INT32, DataType.INT64, DataType.BOOL)) {
                assertThrows(IllegalArgumentException.class, () -> ElementwiseInference.infer(operation,
                        List.of(new TensorDescriptor(type, shape))));
            }
        }
        assertThrows(NullPointerException.class, () -> UnaryOps.sin(null));
        assertThrows(NullPointerException.class, () -> UnaryOps.cos(null));
    }

    @Test
    void trigonometricAutocastRetainsOrdinaryUnaryOperandPrecision() {
        Autocast.to(DataType.BFLOAT16).run(() -> {
            for (DataType type : DataType.values()) {
                if (!type.isFloating()) continue;
                Tensor input = Tensor.input(type, Shape.scalar());
                assertEquals(input.descriptor(), input.sin().descriptor());
                assertEquals(input.descriptor(), input.cos().descriptor());
            }
        });
    }

    @Test
    void comparisonsLogicalClassificationAndWhereKeepTheirDistinctTypeRules() {
        Tensor floating = Tensor.input(DataType.FLOAT32, Shape.of(2, 1));
        Tensor wide = Tensor.input(DataType.FLOAT64, Shape.of(1, 3));
        for (Tensor comparison : List.of(floating.greaterThan(wide), floating.greaterOrEqual(wide),
                floating.lessThan(wide), floating.lessOrEqual(wide), floating.equalTo(wide), floating.notEqualTo(wide))) {
            assertEquals(new TensorDescriptor(DataType.BOOL, Shape.of(2, 3)), comparison.descriptor());
        }
        Tensor mask = Tensor.input(DataType.BOOL, Shape.of(2, 1));
        Tensor otherMask = Tensor.input(DataType.BOOL, Shape.of(1, 3));
        assertEquals(Shape.of(2, 3), mask.logicalAnd(otherMask).descriptor().shape());
        assertEquals(Shape.of(2, 3), mask.logicalOr(otherMask).descriptor().shape());
        assertSame(mask.descriptor().shape(), mask.logicalNot().descriptor().shape());
        assertThrows(IllegalArgumentException.class, () -> mask.equalTo(otherMask));
        assertThrows(IllegalArgumentException.class, () -> mask.logicalAnd(wide));
        for (Tensor classification : List.of(floating.isFinite(), floating.isNaN(), floating.isInf())) {
            assertEquals(new TensorDescriptor(DataType.BOOL, floating.descriptor().shape()), classification.descriptor());
        }
        assertThrows(IllegalArgumentException.class, mask::isFinite);
        Tensor selected = Tensor.where(mask, floating, wide);
        assertEquals(new TensorDescriptor(DataType.FLOAT64, Shape.of(2, 3)), selected.descriptor());
        assertEquals(List.of(mask, floating, wide), selected.provenance().orElseThrow().producer().inputs());
        assertEquals(new TensorDescriptor(DataType.BOOL, Shape.of(2, 3)),
                Tensor.where(mask, mask, otherMask).descriptor());
        assertThrows(IllegalArgumentException.class, () -> Tensor.where(mask, mask, wide));
        assertTrue(assertThrows(IllegalArgumentException.class,
                () -> Tensor.where(floating, mask, otherMask)).getMessage().startsWith("condition"));
    }

    @Test
    void directInferenceAgreesWithCanonicalFactoryAndRejectsBadCardinality() {
        Tensor input = Tensor.input(DataType.FLOAT64, Shape.of(0, 1));
        Tensor other = Tensor.input(DataType.FLOAT64, Shape.of(1, 3));
        Tensor output = input.minimum(other);
        assertEquals(List.of(output.descriptor()), ElementwiseInference.infer(new ElementwiseOperation.Minimum(),
                List.of(input.descriptor(), other.descriptor())));
        assertEquals(Shape.of(0, 3), output.descriptor().shape());
        assertThrows(UnsupportedOperationException.class, () -> ElementwiseInference.infer(
                new ElementwiseOperation.Abs(), List.of(input.descriptor())).clear());
        assertThrows(IllegalArgumentException.class,
                () -> ElementwiseInference.infer(new ElementwiseOperation.Where(), List.of(input.descriptor())));
    }

    @Test
    void signedBitwiseRequiresMatchingDtypesAndBroadcastsOnlyBinaryOperands() {
        for (DataType type : List.of(DataType.INT32, DataType.INT64)) {
            Tensor left = Tensor.input(type, Shape.of(2, 1));
            Tensor right = Tensor.input(type, Shape.of(3));
            for (var op : ElementwiseOperation.Bitwise.values()) {
                boolean unary = op == ElementwiseOperation.Bitwise.NOT;
                var operands = unary ? List.of(left) : List.of(left, right);
                var output = new TensorProducer(op, operands).output(0);
                assertSame(op, output.provenance().orElseThrow().producer().operation());
                assertEquals(new TensorDescriptor(type, unary ? left.descriptor().shape() : Shape.of(2, 3)),
                        output.descriptor());
                assertThrows(IllegalArgumentException.class, () -> new TensorProducer(op,
                        unary ? List.of(left, right) : List.of(left)));
            }
        }
        var i32 = new TensorDescriptor(DataType.INT32, Shape.scalar());
        var i64 = new TensorDescriptor(DataType.INT64, Shape.scalar());
        var bool = new TensorDescriptor(DataType.BOOL, Shape.scalar());
        assertThrows(IllegalArgumentException.class, () ->
                ElementwiseInference.infer(ElementwiseOperation.Bitwise.XOR, List.of(i32, i64)));
        assertThrows(IllegalArgumentException.class, () ->
                ElementwiseInference.infer(ElementwiseOperation.Bitwise.NOT, List.of(bool)));
    }
}
