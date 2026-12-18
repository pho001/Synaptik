package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.PrimitiveBlockPlan;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import java.util.List;
import java.util.Map;

/** Stateless tensor operations with a named authored block boundary. */
public final class TensorBlocks {
    private TensorBlocks() {}

    /**
     * Authors a single tensor primitive from its typed operation and exact input descriptors.
     * Supports arithmetic, comparison, concatenation, stacking, clamp, log and exp.
     * @param name authored block name
     * @param inputs ordered exact operands
     * @param operation supported typed operation, including any axis or bounds
     * @param precision surrounding model policy
     * @return the stateless authored block
     * @throws IllegalArgumentException if the operation or operand descriptors are not supported
     */
    public static Model primitive(String name, List<TensorDescriptor> inputs, Operation operation, PrecisionPolicy precision) {
        String kind = switch (operation) {
            case Operation.Add ignored -> "Add";
            case Operation.Sub ignored -> "Subtract";
            case Operation.Mul ignored -> "Multiply";
            case Operation.Div ignored -> "Divide";
            case ElementwiseOperation.GreaterThan ignored -> "Greater";
            case IndexOperation.Concat ignored -> "Concat";
            case IndexOperation.Stack ignored -> "Stack";
            case ElementwiseOperation.Clamp ignored -> "Clip";
            case Operation.Log ignored -> "Log";
            case Operation.Exp ignored -> "Exp";
            default -> throw new IllegalArgumentException("Unsupported primitive block: " + operation);
        };
        Map<String, String> options = switch (operation) {
            case IndexOperation.Concat concat -> Map.of("axis", Integer.toString(concat.axis()));
            case IndexOperation.Stack stack -> Map.of("axis", Integer.toString(stack.axis()));
            default -> Map.of();
        };
        try {
            return block(name, kind, inputs, options, List.of(operation), precision);
        } catch (IndexOutOfBoundsException error) {
            throw new IllegalArgumentException("Invalid axis for " + kind + " block " + name, error);
        }
    }

    /**
     * Authors an elementwise scale followed by an offset, in that order.
     * @param name authored block name
     * @param input exact data descriptor
     * @param scale typed multiplication factor
     * @param offset typed additive offset
     * @param precision surrounding model policy
     * @return the stateless authored block
     */
    public static Model scaleShift(String name, TensorDescriptor input, ScalarValue scale, ScalarValue offset,
                                   PrecisionPolicy precision) {
        return block(name, "ScaleShift", List.of(input), Map.of(),
                List.of(new ElementwiseOperation.ScalarMul(scale), new ElementwiseOperation.ScalarAdd(offset)), precision);
    }

    private static Model block(String name, String kind, List<TensorDescriptor> inputs, Map<String, String> options,
                               List<Operation> operations, PrecisionPolicy precision) {
        return Model.define(precision, inputs, new StateSchema(List.of()), Map.of(), Map.of(),
                new PrimitiveBlockPlan(name, kind, options, operations));
    }
}
