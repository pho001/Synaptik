package io.github.pho001.synaptik.tensor.precision;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.ops.AttentionOps;
import io.github.pho001.synaptik.tensor.ops.LossOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class AutocastRulesTest {
    private static Tensor input(DataType type, long... dimensions) {
        return Tensor.input(type, Shape.of(dimensions));
    }

    @Test
    void ordinaryElementwiseAndExplicitCastsKeepTheirOwnTypes() {
        Tensor full = input(DataType.FLOAT32, 2, 2);
        assertEquals(DataType.FLOAT32, full.matmul(full).descriptor().dataType());
        Autocast.to(DataType.FLOAT16).run(() -> {
            Tensor low = input(DataType.FLOAT16, 2, 3);
            assertEquals(DataType.FLOAT16, low.add(low).descriptor().dataType());
            assertEquals(DataType.FLOAT64, low.cast(DataType.FLOAT64).descriptor().dataType());
        });
    }

    @Test
    void linearCastsBiasTogetherAndF64BiasPreventsPartialLowering() {
        Tensor x = input(DataType.FLOAT32, 2, 3), weight = input(DataType.FLOAT32, 4, 3);
        Tensor bias = input(DataType.FLOAT32, 4), wideBias = input(DataType.FLOAT64, 4);
        Autocast.to(DataType.BFLOAT16).run(() -> {
            Tensor result = x.linear(weight, bias);
            assertEquals(DataType.BFLOAT16, result.descriptor().dataType());
            Tensor wide = x.linear(weight, wideBias);
            assertEquals(DataType.FLOAT64, wide.descriptor().dataType());
        });
    }

    @Test
    void originalCategoryErrorsAndShapeErrorsRemainErrors() {
        Tensor floats = input(DataType.FLOAT32, 2, 2);
        Autocast.to(DataType.FLOAT16).run(() -> {
            assertThrows(IllegalArgumentException.class,
                    () -> floats.matmul(input(DataType.INT32, 2, 2)));
            assertThrows(IllegalArgumentException.class,
                    () -> floats.matmul(input(DataType.BOOL, 2, 2)));
            assertThrows(IllegalArgumentException.class,
                    () -> floats.matmul(input(DataType.FLOAT32, 3, 2)));
            assertThrows(IllegalArgumentException.class,
                    () -> floats.linear(floats, input(DataType.BOOL, 2)));
            assertThrows(IllegalArgumentException.class,
                    () -> floats.layerNorm(Shape.of(2), input(DataType.INT32, 2),
                            input(DataType.FLOAT32, 2), ScalarValue.float32(1e-5f)));
            assertThrows(IllegalArgumentException.class, () -> input(DataType.BOOL, 2).sum());
            assertThrows(IllegalArgumentException.class, () -> input(DataType.INT32, 2).mean());
            assertEquals(DataType.INT64, input(DataType.INT64, 2, 2)
                    .matmul(input(DataType.INT64, 2, 2)).descriptor().dataType());
        });
    }

    @Test
    void f64AndMetadataAndFp8AreNeverCast() {
        Tensor wide = input(DataType.FLOAT64, 2, 2), narrow = input(DataType.FLOAT16, 2, 2);
        Autocast.to(DataType.BFLOAT16).run(() -> {
            assertEquals(DataType.FLOAT64, wide.matmul(narrow).descriptor().dataType());
            Tensor standard = input(DataType.FLOAT32, 2);
            for (DataType type : List.of(DataType.FLOAT8_E4M3, DataType.FLOAT8_E5M2)) {
                Tensor fp8Operand = input(type, 2);
                Tensor product = fp8Operand.matmul(standard);
                assertEquals(DataType.FLOAT32, product.descriptor().dataType());
                Tensor loss = LossOps.meanSquaredError(fp8Operand, standard, LossReduction.MEAN);
                assertEquals(DataType.FLOAT32, loss.descriptor().dataType());
            }
            assertEquals(DataType.FLOAT64, wide.mean().descriptor().dataType());
            assertEquals(DataType.FLOAT16, narrow.max().descriptor().dataType());
            assertEquals(DataType.FLOAT16, narrow.sort(0).descriptor().dataType());
        });
    }

    @Test
    void sensitiveReductionsAndLossesWidenWithoutCastingMasksOrTargets() {
        Tensor x = input(DataType.FLOAT16, 2, 3), mask = input(DataType.BOOL, 2, 3);
        Tensor target = input(DataType.INT64, 2);
        Autocast.to(DataType.FLOAT16).run(() -> {
            assertEquals(DataType.FLOAT32, x.sum().descriptor().dataType());
            assertEquals(DataType.FLOAT32, x.mean().descriptor().dataType());
            assertEquals(DataType.FLOAT32, x.variance(1).descriptor().dataType());
            assertEquals(DataType.FLOAT32, x.softmax(1).descriptor().dataType());
            Tensor masked = x.sum(1, mask);
            assertEquals(DataType.FLOAT32, masked.descriptor().dataType());
            Tensor loss = LossOps.categoricalCrossEntropyWithLogits(x, target, 1,
                    LossReduction.MEAN, ScalarValue.int64(-1));
            assertEquals(DataType.FLOAT32, loss.descriptor().dataType());
            assertEquals(DataType.FLOAT32,
                    LossOps.meanSquaredError(x, x, LossReduction.MEAN).descriptor().dataType());
        });
    }

    @Test
    void scalarNormalizationParametersWidenOnlyAfterOriginalValidation() {
        Tensor bf16 = input(DataType.BFLOAT16, 2, 3), fp16 = input(DataType.FLOAT16, 2, 3);
        Autocast.to(DataType.FLOAT16).run(() -> {
            Tensor result = bf16.layerNorm(Shape.of(3), ScalarValue.bfloat16(1e-5f));
            assertEquals(DataType.FLOAT32, result.descriptor().dataType());
            assertEquals(DataType.FLOAT32,
                    fp16.rmsNorm(Shape.of(3), ScalarValue.float32(1e-5f)).descriptor().dataType());
            assertThrows(IllegalArgumentException.class,
                    () -> bf16.layerNorm(Shape.of(3), ScalarValue.float32(1e-5f)));
            assertThrows(IllegalArgumentException.class,
                    () -> fp16.layerNorm(Shape.of(3), ScalarValue.int32(1)));
            assertThrows(IllegalArgumentException.class,
                    () -> fp16.layerNorm(Shape.of(3), ScalarValue.float32(0)));
        });
    }

    @Test
    void convolutionCompositionAndAttentionPreserveBiasAndMaskContracts() {
        Tensor x = input(DataType.FLOAT32, 2, 3, 7), weight = input(DataType.FLOAT32, 4, 3, 3);
        Tensor bias = input(DataType.FLOAT32, 4);
        Conv1dAttrs geometry = new Conv1dAttrs(1, 0, 1, 1);
        Tensor q = input(DataType.FLOAT32, 2, 3), k = input(DataType.FLOAT32, 4, 3);
        Tensor v = input(DataType.FLOAT32, 4, 5), mask = input(DataType.BOOL, 2, 4);
        Autocast.to(DataType.BFLOAT16).run(() -> {
            assertEquals(new TensorDescriptor(DataType.BFLOAT16, Shape.of(2, 4, 5)),
                    x.conv1d(weight, bias, geometry).descriptor());
            assertThrows(IllegalArgumentException.class,
                    () -> x.conv1d(weight, input(DataType.INT32, 4), geometry));
            Tensor attention = AttentionOps.scaledDotProductAttention(q, k, v, mask);
            assertEquals(DataType.BFLOAT16, attention.descriptor().dataType());
            assertThrows(IllegalArgumentException.class,
                    () -> AttentionOps.scaledDotProductAttention(q, k, v, input(DataType.FLOAT32, 2, 4)));
        });
    }

    @Test
    void fixedRecurrentOperationsLowerFloatsButRetainLengths() {
        Tensor x = input(DataType.FLOAT32, 5, 2, 3), lengths = input(DataType.INT64, 2);
        Tensor hidden = input(DataType.FLOAT32, 2, 4);
        Tensor weight = input(DataType.FLOAT32, 4, 3), recurrent = input(DataType.FLOAT32, 4, 4);
        Autocast.to(DataType.FLOAT16).run(() -> {
            RecurrentScanResult result = RecurrentScan.rnn(x, lengths, hidden, weight, recurrent,
                    RecurrentDirection.FORWARD);
            assertEquals(DataType.FLOAT16, result.outputs().descriptor().dataType());
            assertEquals(DataType.FLOAT16, result.finalHidden().descriptor().dataType());
            assertThrows(IllegalArgumentException.class,
                    () -> RecurrentScan.rnn(x, input(DataType.FLOAT32, 2), hidden, weight, recurrent,
                            RecurrentDirection.FORWARD));
        });
    }
}
