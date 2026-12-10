package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;

import java.util.Arrays;
import java.util.List;

/** Selects local VJPs in producer input order, preserving absent versus present-zero cotangents. */
final class VjpDispatcher {
    private VjpDispatcher() {
    }

    static List<Tensor> apply(Operation operation, List<Tensor> inputs, List<Tensor> outputs,
            int outputIndex, Tensor gradient) {
        Tensor[] cotangents = new Tensor[outputs.size()];
        cotangents[outputIndex] = gradient;
        var context = new VjpContext();
        return applyJoint(operation, inputs, outputs, Arrays.asList(cotangents), context).stream()
                .map(value -> value == null ? null : context.bind(value)).toList();
    }

    static List<Tensor> applyJoint(Operation operation, List<Tensor> inputs, List<Tensor> outputs,
                                   List<Tensor> cotangents, VjpContext context) {
        if (outputs.size() != cotangents.size())
            throw new IllegalArgumentException("VJP cotangent arity mismatch");
        Tensor[] normalized = new Tensor[cotangents.size()];
        boolean present = false;
        for (int slot = 0; slot < outputs.size(); slot++) {
            if (outputs.get(slot).descriptor().dataType().isFloating() && cotangents.get(slot) != null) {
                normalized[slot] = normalize(outputs.get(slot), cotangents.get(slot));
                present = true;
            }
        }
        Tensor[] result = new Tensor[inputs.size()];
        if (!present) return Arrays.asList(result);
        List<Tensor> joint = switch (operation) {
            case StructuredOperation.If conditional ->
                    IfVjpRules.apply(conditional, inputs, outputs, Arrays.asList(normalized));
            case NeuralOperation.ScaledDotProductAttention attention ->
                    NeuralVjpRules.attention(attention, inputs, outputs, Arrays.asList(normalized), context);
            case StructuredOperation.Scan scan ->
                    StructuredVjpRules.scan(scan, inputs, outputs, Arrays.asList(normalized));
            case StructuredOperation.While loop ->
                    WhileVjpRules.apply(loop, inputs, Arrays.asList(normalized));
            case StructuredOperation.Rnn _, StructuredOperation.Gru _, StructuredOperation.Lstm _ ->
                    RecurrentVjpRules.apply(operation, inputs, outputs, Arrays.asList(normalized), context);
            default -> null;
        };
        if (joint != null) {
            for (int i = 0; i < inputs.size(); i++)
                result[i] = normalize(inputs.get(i), joint.get(i));
        } else {
            for (int slot = 0; slot < outputs.size(); slot++) {
                if (normalized[slot] == null) continue;
                List<Tensor> contributions = applySlot(operation, inputs, outputs, slot, normalized[slot]);
                for (int i = 0; i < inputs.size(); i++) {
                    Tensor value = normalize(inputs.get(i), contributions.get(i));
                    if (value != null) result[i] = result[i] == null ? value : result[i].add(value);
                }
            }
        }
        return Arrays.asList(result);
    }

    private static Tensor normalize(Tensor target, Tensor value) {
        if (value == null || !target.descriptor().dataType().isFloating()) return null;
        if (!value.descriptor().shape().equals(target.descriptor().shape()))
            value = value.sumToShape(target.descriptor().shape());
        if (value.descriptor().dataType() != target.descriptor().dataType())
            value = value.cast(target.descriptor().dataType());
        return value;
    }

    private static List<Tensor> applySlot(Operation operation, List<Tensor> inputs, List<Tensor> outputs,
                                         int outputIndex, Tensor gradient) {
        Tensor output = outputs.get(outputIndex);
        return switch (operation) {
            case ElementwiseOperation family ->
                    ElementwiseVjpRules.apply(family, inputs, outputs, outputIndex, gradient);
            case ReductionOperation family ->
                    ExtendedReductionVjpRules.apply(family, inputs, outputs, outputIndex, gradient);
            case IndexOperation family ->
                    IndexVjpRules.apply(family, inputs, outputs, outputIndex, gradient);
            case LinearOperation.Fourier fft -> List.of(LinearVjpRules.fourier(fft, inputs.getFirst(), gradient));
            case LinearOperation.Matmul _ -> LinearVjpRules.matmul(inputs.get(0), inputs.get(1), gradient);
            case LinearOperation.Contract contract ->
                    LinearVjpRules.contract(contract, inputs.get(0), inputs.get(1), gradient);
            case LinearOperation.Determinant _ -> List.of(LinearVjpRules.determinant(inputs.getFirst(), gradient));
            case LinearOperation.Diagonal d -> List.of(LinearVjpRules.diagonal(d, inputs.getFirst(), gradient));
            case SpatialOperation family ->
                    SpatialVjpRules.apply(family, inputs, outputs, outputIndex, gradient);
            case NeuralOperation family ->
                    NeuralVjpRules.apply(family, inputs, outputs, outputIndex, gradient);
            case StructuredOperation family ->
                    StructuredVjpRules.apply(family, inputs, outputs, outputIndex, gradient);
            case Operation.Add _ -> BinaryVjpRules.add(gradient);
            case Operation.Sub _ -> BinaryVjpRules.sub(gradient);
            case Operation.Mul _ -> BinaryVjpRules.mul(inputs.get(0), inputs.get(1), gradient);
            case Operation.Div _ -> BinaryVjpRules.div(output, inputs.get(1), gradient);
            case Operation.Neg _ -> UnaryVjpRules.neg(gradient);
            case Operation.Reciprocal _ -> UnaryVjpRules.reciprocal(output, gradient);
            case Operation.Exp _ -> UnaryVjpRules.exp(output, gradient);
            case Operation.Log _ -> UnaryVjpRules.log(inputs.getFirst(), gradient);
            case Operation.Sqrt _ -> UnaryVjpRules.sqrt(output, gradient);
            case Operation.Cast _ -> UnaryVjpRules.cast(gradient);
            case Operation.Sum(var axes, var keepDimensions) ->
                    ReductionVjpRules.sum(inputs.getFirst(), axes, keepDimensions, gradient);
            case Operation.SumWithAxes sum ->
                    ReductionVjpRules.runtimeAdditive(inputs.getFirst(), inputs.get(1), sum.noopWithEmptyAxes(), gradient, false);
            case Operation.ReduceWithAxes reduce when reduce.kind() == Operation.ReduceKind.SUM || reduce.kind() == Operation.ReduceKind.MEAN ->
                    ReductionVjpRules.runtimeAdditive(inputs.getFirst(), inputs.get(1), reduce.noopWithEmptyAxes(), gradient,
                            reduce.kind() == Operation.ReduceKind.MEAN);
            case Operation.ReduceWithAxes _ ->
                    throw new UnsupportedOperationException("This differentiation rule requires fixed reduction axes");
            case Operation.ReshapeFromShape _ -> Arrays.asList(RuntimeShapeOps.reshape(gradient,
                    RuntimeShapeOps.shape(inputs.getFirst()), true, inputs.getFirst().descriptor().shape()), null);
            case Operation.FullFromShape _ -> Arrays.asList((Tensor) null);
            case Operation.ExpandFromShape _ -> Arrays.asList(RuntimeShapeOps.sumToShape(gradient,
                    RuntimeShapeOps.shape(inputs.getFirst()), inputs.getFirst().descriptor().shape()), null);
            case Operation.TopKFromK _, Operation.ShapeTransformFrom _, Operation.PadFromSizes _ ->
                    throw new UnsupportedOperationException("Differentiation requires shape operands resolved before capture");
            case Operation.CumulativeWithAxis _ ->
                    throw new UnsupportedOperationException("Dynamic cumulative differentiation requires runtime lanes");
            case Operation.RuntimeGridSample sample ->
                    new TensorProducer(new Operation.RuntimeGridSampleVjp(sample),
                            List.of(inputs.getFirst(), inputs.getLast(), gradient)).outputs();
            case Operation.RuntimeGridSampleVjp _ ->
                    throw new UnsupportedOperationException("Higher-order differentiation of runtime-rank GridSample is not supported");
            case Operation.IotaFromSize _ -> Arrays.asList((Tensor) null);
            case Operation.SliceByDescriptor slice when fullReverse(slice, inputs.getFirst()) ->
                    List.of(new TensorProducer(slice, List.of(gradient)).output(0));
            case Operation.SliceFromBounds _, Operation.SliceByDescriptor _ -> IndexVjpRules.runtimeSlice(operation, inputs, gradient);
            case Operation.SumToShape _ -> ReductionVjpRules.sumToShape(inputs.getFirst(), gradient);
            case Operation.Reshape _ -> TransformVjpRules.reshape(inputs.getFirst(), gradient);
            case Operation.Expand _ -> TransformVjpRules.expand(inputs.getFirst(), gradient);
            case Operation.ExpandDims(var axis) -> TransformVjpRules.expandDims(axis, gradient);
            case Operation.Squeeze(var axis) -> TransformVjpRules.squeeze(axis, gradient);
            case Operation.Full _ -> List.of();
        };
    }

    static boolean fullReverse(Operation.SliceByDescriptor slice, Tensor input) {
        return slice.outputShape().equals(input.descriptor().shape()) && slice.axes().stream().allMatch(axis ->
                axis.step() == -1 && axis.start().extent().isEmpty() && axis.start().offset() == Long.MAX_VALUE
                        && axis.end().extent().isEmpty() && axis.end().offset() == Long.MIN_VALUE);
    }
}
