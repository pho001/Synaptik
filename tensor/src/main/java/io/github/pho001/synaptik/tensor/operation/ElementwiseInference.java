package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import io.github.pho001.synaptik.tensor.dtype.DataTypeRules;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E4M3Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E5M2Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.ShapeBroadcast;
import java.util.List;
import java.util.Objects;

/** Pure descriptor rules shared by factories and descriptor-only callers.
 * <p>Use this family-specific helper when the operation family is already known; {@link OperationInference} is the general entry point. Inference works on dtype/shape metadata and never evaluates tensor values. Symbolic dimensions retain deferred constraints where the operation permits them.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="elementwiseInference"}
 *
 */
public final class ElementwiseInference {
    private ElementwiseInference() {}

    /**
     * Validates ordered input descriptors and infers canonical output slots. Applies category promotion and broadcasting before selecting the output dtype; predicates produce BOOL. This method does not execute numerical values, allocate tensor storage or establish backend support.
     * <pre>{@code
     * var input = new TensorDescriptor(DataType.FLOAT32,
     *         io.github.pho001.synaptik.tensor.shape.Shape.of(2, 3));
     * var outputs = ElementwiseInference.infer(
     *         new ElementwiseOperation.IsFinite(), List.of(input));
     * // One BOOL [2,3] descriptor; no predicate values are evaluated.
     * }</pre>
     *
     * @param operation non-null immutable typed operation and its semantic parameters
     * @param inputs non-null descriptors in operation operand order, with no null elements
     * @return immutable descriptors in canonical output-slot order
     * @throws IllegalArgumentException if operand count, dtype category, shape or stored operation parameters are incompatible
     * @throws NullPointerException if the operation, input list or required descriptor metadata is null
     */
    public static List<TensorDescriptor> infer(ElementwiseOperation operation, List<TensorDescriptor> inputs) {
        Objects.requireNonNull(operation, "operation");
        Objects.requireNonNull(inputs, "inputs");
        for (TensorDescriptor input : inputs) Objects.requireNonNull(input, "input");
        for (TensorDescriptor input : inputs) {
            if (input.encodedDataType().isPresent() && !(operation instanceof ElementwiseOperation.Where))
                throw OperationInference.unsupportedEncoded(operation, input);
            if (input.narrowInteger().isEmpty()) continue;
            switch (operation) {
                case ElementwiseOperation.Where _, ElementwiseOperation.Minimum _, ElementwiseOperation.Maximum _,
                     ElementwiseOperation.GreaterThan _, ElementwiseOperation.GreaterOrEqual _,
                     ElementwiseOperation.LessThan _, ElementwiseOperation.LessOrEqual _,
                     ElementwiseOperation.EqualTo _, ElementwiseOperation.NotEqualTo _, ElementwiseOperation.Relu _ -> {}
                default -> throw OperationInference.unsupportedNarrow(operation, input);
            }
        }
        return switch (operation) {
            case ElementwiseOperation.Minimum(), ElementwiseOperation.Maximum(), ElementwiseOperation.Pow() -> {
                count(inputs, 2);
                var left = inputs.get(0);
                var right = inputs.get(1);
                requireCompatibleNarrow(left, right);
                var shape = ShapeBroadcast.broadcast(left.shape(), right.shape());
                if (left.narrowInteger().isPresent()) yield List.of(left.withShape(shape));
                DataType type = DataTypePromotion.promoteNumeric(left.dataType(), right.dataType());
                if (operation instanceof ElementwiseOperation.Pow && type.isIntegral()) {
                    throw new IllegalArgumentException("POW does not support integral data types");
                }
                yield List.of(new TensorDescriptor(type, shape));
            }
            case ElementwiseOperation.GreaterThan(), ElementwiseOperation.GreaterOrEqual(),
                 ElementwiseOperation.LessThan(), ElementwiseOperation.LessOrEqual(),
                 ElementwiseOperation.EqualTo(), ElementwiseOperation.NotEqualTo() -> {
                count(inputs, 2);
                var left = inputs.get(0);
                var right = inputs.get(1);
                requireCompatibleNarrow(left, right);
                DataTypePromotion.promoteNumeric(left.dataType(), right.dataType());
                yield List.of(new TensorDescriptor(DataType.BOOL, ShapeBroadcast.broadcast(left.shape(), right.shape())));
            }
            case ElementwiseOperation.LogicalAnd(), ElementwiseOperation.LogicalOr() -> {
                count(inputs, 2);
                var left = inputs.get(0);
                var right = inputs.get(1);
                requireBool(left, "left");
                requireBool(right, "right");
                yield List.of(new TensorDescriptor(DataType.BOOL, ShapeBroadcast.broadcast(left.shape(), right.shape())));
            }
            case ElementwiseOperation.LogicalNot() -> {
                count(inputs, 1);
                requireBool(inputs.getFirst(), "input");
                yield List.of(inputs.getFirst());
            }
            case ElementwiseOperation.Bitwise bitwise -> {
                boolean unary = bitwise == ElementwiseOperation.Bitwise.NOT;
                count(inputs, unary ? 1 : 2);
                var left = inputs.getFirst();
                var type = left.dataType();
                if (type != DataType.INT32 && type != DataType.INT64) {
                    throw new IllegalArgumentException("Bitwise " + bitwise + " requires INT32 or INT64, got " + type);
                }
                if (unary) yield List.of(left);
                var right = inputs.get(1);
                if (right.dataType() != type) {
                    throw new IllegalArgumentException("Bitwise " + bitwise + " requires matching operand dtypes");
                }
                yield List.of(new TensorDescriptor(type, ShapeBroadcast.broadcast(left.shape(), right.shape())));
            }
            case ElementwiseOperation.NumericBinary binary -> {
                count(inputs, 2);
                var left = inputs.getFirst();
                var right = inputs.getLast();
                var type = left.dataType();
                boolean valid = switch (binary) {
                    case POWER -> !type.isBoolean() && !right.dataType().isBoolean();
                    case MOD, FMOD -> !type.isBoolean() && type == right.dataType();
                    case TRUNCATE_DIVIDE, SHIFT_LEFT, SHIFT_RIGHT -> type.isIntegral() && type == right.dataType();
                };
                if (!valid) throw new IllegalArgumentException("Invalid operand dtypes for " + binary + ": "
                        + type + ", " + right.dataType());
                yield List.of(new TensorDescriptor(type, ShapeBroadcast.broadcast(left.shape(), right.shape())));
            }
            case ElementwiseOperation.BitCast(var target) -> {
                count(inputs, 1);
                var input = inputs.getFirst();
                if (input.dataType().bitWidth() != target.bitWidth()
                        || input.dataType().isBoolean() != target.isBoolean())
                    throw new IllegalArgumentException("BitCast requires compatible equal-width dtypes");
                yield List.of(new TensorDescriptor(target, input.shape()));
            }
            case ElementwiseOperation.IsFinite(), ElementwiseOperation.IsNaN(), ElementwiseOperation.IsInf() -> {
                count(inputs, 1);
                var input = inputs.getFirst();
                DataTypeRules.requireFloating(input.dataType(), "input");
                yield List.of(new TensorDescriptor(DataType.BOOL, input.shape()));
            }
            case ElementwiseOperation.Where() -> {
                count(inputs, 3);
                var condition = inputs.get(0);
                var ifTrue = inputs.get(1);
                var ifFalse = inputs.get(2);
                requireBool(condition, "condition");
                requireCompatibleNarrow(ifTrue, ifFalse);
                var branches = ShapeBroadcast.broadcast(ifTrue.shape(), ifFalse.shape());
                var result = ShapeBroadcast.broadcast(condition.shape(), branches);
                if (ifTrue.hasLogicalFormat()) yield List.of(ifTrue.withShape(result));
                DataType type = ifTrue.dataType() == DataType.BOOL && ifFalse.dataType() == DataType.BOOL
                        ? DataType.BOOL : DataTypePromotion.promoteNumeric(ifTrue.dataType(), ifFalse.dataType());
                yield List.of(new TensorDescriptor(type, result));
            }
            case ElementwiseOperation.ScalarAdd(var value) -> scalar(inputs, value, false);
            case ElementwiseOperation.ScalarSub(var value) -> scalar(inputs, value, false);
            case ElementwiseOperation.ScalarMul(var value) -> scalar(inputs, value, false);
            case ElementwiseOperation.ScalarDiv(var value) -> scalar(inputs, value, true);
            case ElementwiseOperation.PositiveIntDivide(var divisor) -> {
                count(inputs, 1);
                var input = inputs.getFirst();
                if (input.dataType() != DataType.INT64
                        && (input.dataType() != DataType.INT32 || divisor > Integer.MAX_VALUE))
                    throw new IllegalArgumentException("Integer division requires INT32 or INT64 and an in-range divisor");
                yield List.of(input);
            }
            case ElementwiseOperation.ScalarMinimum(var value) -> scalar(inputs, value, false);
            case ElementwiseOperation.ScalarMaximum(var value) -> scalar(inputs, value, false);
            case ElementwiseOperation.ScalarPow(var value) -> scalar(inputs, value, true);
            case ElementwiseOperation.Clamp(var min, var max) -> {
                count(inputs, 1);
                var input = inputs.getFirst();
                DataTypeRules.requireFloating(input.dataType(), "input");
                validateRange(min, max);
                if (min.dataType() != input.dataType()) {
                    throw new IllegalArgumentException("clamp data type " + min.dataType()
                            + " must match input data type " + input.dataType());
                }
                yield List.of(input);
            }
            case ElementwiseOperation.Abs(), ElementwiseOperation.Relu() -> {
                count(inputs, 1);
                var input = inputs.getFirst();
                if (input.dataType().isBoolean()) throw new IllegalArgumentException("Expected a numeric input");
                yield List.of(input);
            }
            case ElementwiseOperation.Log1p(), ElementwiseOperation.Expm1(),
                 ElementwiseOperation.Sin(), ElementwiseOperation.Cos(), ElementwiseOperation.FloatUnary _,
                 ElementwiseOperation.Erf(), ElementwiseOperation.Rsqrt(), ElementwiseOperation.Floor(),
                 ElementwiseOperation.Ceil(), ElementwiseOperation.Sign(),
                 ElementwiseOperation.Sigmoid(), ElementwiseOperation.Tanh(), ElementwiseOperation.Gelu(),
                 ElementwiseOperation.GeluTanhApproximation(), ElementwiseOperation.Silu() -> {
                count(inputs, 1);
                var input = inputs.getFirst();
                DataTypeRules.requireFloating(input.dataType(), "input");
                yield List.of(input);
            }
        };
    }

    private static void requireCompatibleNarrow(TensorDescriptor left, TensorDescriptor right) {
        if ((left.hasLogicalFormat() || right.hasLogicalFormat()) && !left.hasSameElementType(right))
            throw new IllegalArgumentException("Operands must have matching logical formats: " + left + " and " + right);
    }

    private static List<TensorDescriptor> scalar(List<TensorDescriptor> inputs, ScalarValue value, boolean floating) {
        count(inputs, 1);
        var input = inputs.getFirst();
        DataTypeRules.requireNumeric(input.dataType(), "input");
        if (floating) DataTypeRules.requireFloating(input.dataType(), "input");
        if (value.dataType() != input.dataType()) {
            throw new IllegalArgumentException("scalar data type " + value.dataType()
                    + " must match input data type " + input.dataType());
        }
        return List.of(input);
    }

    private static void validateRange(ScalarValue min, ScalarValue max) {
        if (min.dataType() != max.dataType()) {
            throw new IllegalArgumentException("minValue and maxValue must have the same data type: "
                    + min.dataType() + " != " + max.dataType());
        }
        boolean inverted = switch (min.dataType()) {
            case FLOAT64 -> min.float64Value() > max.float64Value();
            case FLOAT32 -> min.float32Value() > max.float32Value();
            case BFLOAT16 -> BFloat16Bits.toFloat(min.bfloat16Bits()) > BFloat16Bits.toFloat(max.bfloat16Bits());
            case FLOAT16 -> Float16Bits.toFloat(min.float16Bits()) > Float16Bits.toFloat(max.float16Bits());
            case FLOAT8_E4M3 -> Float8E4M3Bits.toFloat(min.float8E4m3Bits()) > Float8E4M3Bits.toFloat(max.float8E4m3Bits());
            case FLOAT8_E5M2 -> Float8E5M2Bits.toFloat(min.float8E5m2Bits()) > Float8E5M2Bits.toFloat(max.float8E5m2Bits());
            case INT32 -> min.int32Value() > max.int32Value();
            case INT64 -> min.int64Value() > max.int64Value();
            case BOOL -> throw new IllegalArgumentException("clamp bounds must be numeric, but were BOOL");
        };
        if (inverted) throw new IllegalArgumentException("minValue must be less than or equal to maxValue");
    }

    private static void requireBool(TensorDescriptor input, String role) {
        if (input.dataType() != DataType.BOOL) {
            throw new IllegalArgumentException(role + " must have BOOL data type, but was " + input.dataType());
        }
    }

    private static void count(List<TensorDescriptor> inputs, int expected) {
        if (inputs.size() != expected) {
            throw new IllegalArgumentException("Expected " + expected + " inputs, got " + inputs.size());
        }
    }
}
