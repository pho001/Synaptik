package io.github.pho001.synaptik.tensor.precision;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.*;

import java.util.ArrayList;
import java.util.List;

/**
 * Shared operation-boundary precision rules used by expression factories and NN composition.
 * Low operations validate after selecting one compute dtype, allowing F32 parameters to consume
 * earlier low outputs. Sensitive scalar parameters retain their original admission before
 * widening. F64/FP8 operations and discrete metadata retain their original precision.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportAutocastRules"}
 *
 */
public final class AutocastRules {
    private enum Rule { UNCHANGED, LOW_PRECISION, FLOAT32 }

    private AutocastRules() { }

    /**
     * Converts eligible floating operands together, without changing discrete metadata.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportAutocastRules"}
     *
     * @param operands operation inputs, never null and without null elements
     * @return original list when no conversion is needed, otherwise call-local converted inputs
     */
    public static List<Tensor> lowPrecision(List<Tensor> operands) {
        if (!Autocast.isEnabled()) return operands;
        return convert(operands, Autocast.currentType().orElseThrow(), false);
    }

    /**
     * Widens F16/BF16 operands to F32 for sensitive operations in an enabled scope.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportAutocastRules"}
     *
     * @param operands operation inputs, never null and without null elements
     * @return original list when no conversion is needed, otherwise call-local converted inputs
     */
    public static List<Tensor> fullPrecision(List<Tensor> operands) {
        if (!Autocast.isEnabled()) return operands;
        return convert(operands, DataType.FLOAT32, true);
    }

    /**
     * Resolves a layer's preferred forward type without changing its parameter declaration.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportAutocastRules"}
     *
     * @param declared explicit fallback dtype, never null
     * @return scoped target for eligible F16/BF16/F32 types, otherwise the declared type
     */
    public static DataType computeType(DataType declared) {
        return switch (declared) {
            case FLOAT16, BFLOAT16, FLOAT32 -> Autocast.currentType().orElse(declared);
            default -> declared;
        };
    }

    private static List<Tensor> convert(List<Tensor> operands, DataType target, boolean full) {
        for (Tensor operand : operands) {
            if (preservePrecision(operand.descriptor().dataType())) return operands;
        }
        ArrayList<Tensor> changed = null;
        for (int index = 0; index < operands.size(); index++) {
            Tensor operand = operands.get(index);
            DataType type = operand.descriptor().dataType();
            boolean eligible = type == DataType.FLOAT16 || type == DataType.BFLOAT16
                    || (!full && type == DataType.FLOAT32);
            if (eligible && type != target) {
                if (changed == null) changed = new ArrayList<>(operands);
                changed.set(index, operand.cast(target));
            }
        }
        return changed == null ? operands : changed;
    }
    private static boolean preservePrecision(DataType type) {
        return type == DataType.FLOAT64 || type == DataType.FLOAT8_E4M3 || type == DataType.FLOAT8_E5M2;
    }

    /**
     * Constructs a typed operation boundary. Low operands are coerced before descriptor admission;
     * sensitive scalar parameters are checked before widening. Category/shape guards stay shared.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportAutocastRules"}
     *
     * @param operation immutable operation description, never null
     * @param operands ordered operation inputs, never null and without null elements
     * @return producer with ordinary typed operands and any required explicit casts
     * @throws IllegalArgumentException if original or converted descriptors are inadmissible
     */
    public static TensorProducer produce(Operation operation, List<Tensor> operands) {
        if (!Autocast.isEnabled()) return new TensorProducer(operation, operands);
        Rule policy = policy(operation);
        if (policy == Rule.UNCHANGED) return new TensorProducer(operation, operands);
        // Low composite ops may require identical dtypes; coercion is the purpose of autocast.
        DataType target = policy == Rule.LOW_PRECISION ? Autocast.currentType().orElseThrow() : DataType.FLOAT32;
        boolean changes = false;
        for (Tensor operand : operands) {
            DataType type = operand.descriptor().dataType();
            if (preservePrecision(type)) return new TensorProducer(operation, operands);
            if (type != target && (type == DataType.FLOAT16 || type == DataType.BFLOAT16
                    || (policy == Rule.LOW_PRECISION && type == DataType.FLOAT32))) changes = true;
        }
        if (!changes) return new TensorProducer(operation, operands);
        if (policy == Rule.FLOAT32) {
            OperationInference.infer(operation, operands.stream().map(Tensor::descriptor).toList());
        }
        List<Tensor> converted = policy == Rule.LOW_PRECISION ? lowPrecision(operands) : fullPrecision(operands);
        if (converted != operands && policy == Rule.FLOAT32) operation = widenScalars(operation);
        return new TensorProducer(operation, converted);
    }

    private static Rule policy(Operation operation) {
        return switch (operation) {
            case LinearOperation.Matmul _, SpatialOperation.Conv2d _, SpatialOperation.Conv3d _,
                 SpatialOperation.TransposedConvolution _,
                 StructuredOperation.Rnn _, StructuredOperation.Gru _, StructuredOperation.Lstm _,
                 NeuralOperation.ScaledDotProductAttention _ -> Rule.LOW_PRECISION;
            case Operation.Sum _, Operation.SumToShape _, ReductionOperation.Mean _,
                 ReductionOperation.LogSumExp _, ReductionOperation.L1Norm _, ReductionOperation.L2Norm _,
                 ReductionOperation.Variance _, ReductionOperation.StandardDeviation _,
                 ReductionOperation.MaskedSum _, ReductionOperation.MaskedMean _,
                 NeuralOperation.Softmax _, NeuralOperation.LogSoftmax _, NeuralOperation.LayerNorm _,
                 NeuralOperation.AffineLayerNorm _, NeuralOperation.RmsNorm _, NeuralOperation.AffineRmsNorm _,
                 NeuralOperation.BatchNormInference _, NeuralOperation.BatchNormTraining _,
                 NeuralOperation.MeanSquaredError _, NeuralOperation.DenseCategoricalCrossEntropyWithLogits _,
                 NeuralOperation.IndexCategoricalCrossEntropyWithLogits _ -> Rule.FLOAT32;
            default -> Rule.UNCHANGED;
        };
    }

    private static Operation widenScalars(Operation operation) {
        return switch (operation) {
            case NeuralOperation.LayerNorm(var shape, var epsilon) ->
                    new NeuralOperation.LayerNorm(shape, widen(epsilon));
            case NeuralOperation.AffineLayerNorm(var shape, var epsilon) ->
                    new NeuralOperation.AffineLayerNorm(shape, widen(epsilon));
            case NeuralOperation.RmsNorm(var shape, var epsilon) ->
                    new NeuralOperation.RmsNorm(shape, widen(epsilon));
            case NeuralOperation.AffineRmsNorm(var shape, var epsilon) ->
                    new NeuralOperation.AffineRmsNorm(shape, widen(epsilon));
            case NeuralOperation.BatchNormInference(var axis, var epsilon) ->
                    new NeuralOperation.BatchNormInference(axis, widen(epsilon));
            case NeuralOperation.BatchNormTraining(var axis, var momentum, var epsilon) ->
                    new NeuralOperation.BatchNormTraining(axis, widen(momentum), widen(epsilon));
            default -> operation;
        };
    }

    private static ScalarValue widen(ScalarValue value) {
        return switch (value.dataType()) {
            case FLOAT16 -> ScalarValue.float32(Float16Bits.toFloat(value.float16Bits()));
            case BFLOAT16 -> ScalarValue.float32(BFloat16Bits.toFloat(value.bfloat16Bits()));
            default -> value;
        };
    }
}
