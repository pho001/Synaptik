package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.params.provider.Arguments.arguments;

class AxisReductionSourceTest {
    private static final TensorDescriptor INPUT = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 5));

    @FunctionalInterface
    private interface Reduction {
        ModelBuilder append(ModelBuilder builder, int[] axes, boolean keepDimensions);
    }

    static Stream<Arguments> reductions() {
        var axes = List.of(2, 0);
        return Stream.of(
                reduction("sum", ModelBuilder::sum, new Operation.Sum(axes, true)),
                reduction("mean", ModelBuilder::mean, new ReductionOperation.Mean(axes, true)),
                reduction("min", ModelBuilder::min, new ReductionOperation.Min(axes, true)),
                reduction("max", ModelBuilder::max, new ReductionOperation.Max(axes, true)),
                reduction("prod", ModelBuilder::prod, new ReductionOperation.Prod(axes, true)),
                reduction("logSumExp", ModelBuilder::logSumExp, new ReductionOperation.LogSumExp(axes, true)),
                reduction("variance", ModelBuilder::variance, new ReductionOperation.Variance(axes, true, 0)),
                reduction("standardDeviation", ModelBuilder::standardDeviation,
                        new ReductionOperation.StandardDeviation(axes, true, 0)),
                reduction("l1Norm", ModelBuilder::l1Norm, new ReductionOperation.L1Norm(axes, true)),
                reduction("l2Norm", ModelBuilder::l2Norm, new ReductionOperation.L2Norm(axes, true)));
    }

    private static Arguments reduction(String kind, Reduction append, Operation operation) {
        return arguments(kind, append, operation);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("reductions")
    void resolvesAuthoredReductionPortsAndPreservesSignedAxisOrder(String kind, Reduction append, Operation operation) {
        var builder = Model.builder().inputExact(INPUT).named("before").identity().named("reduce");
        int[] axes = {-1, 0};
        append.append(builder, axes, true);
        axes[0] = 1;
        var source = builder.build().source().orElseThrow();
        var before = source.structure().children().getFirst();
        var use = source.structure().children().getLast();
        var ports = new AuthoredPorts(source.graph());
        assertNotEquals(before.useId().orElseThrow(), use.useId().orElseThrow());
        var anchor = use.anchor().orElseThrow();
        assertEquals(List.of(), anchor.region());
        assertEquals("reduce", use.layer().name());
        assertEquals(kind, use.layer().kind());
        assertEquals("[-1, 0]", use.attributes().get("axes"));
        assertEquals("true", use.attributes().get("keepDimensions"));
        assertEquals(List.of(before.anchor().orElseThrow().result()), ports.inputs(use));
        var result = ports.producer(anchor.result());
        var nativeReduction = ports.producer(result.inputs().getFirst());
        assertEquals(new GraphOperation.Primitive(operation), nativeReduction.operation());
        assertEquals(List.of(anchor.result()), source.computation().graph().forwardOutputs());
    }

    @Test
    void explicitEmptyAxesRemainAnAnchoredReductionOfTheInput() {
        var source = Model.builder().inputExact(INPUT).named("reduce").sum(new int[0], false)
                .build().source().orElseThrow();
        var use = source.structure().children().getFirst();
        var result = use.anchor().orElseThrow().result();
        var ports = new AuthoredPorts(source.graph());
        var data = source.graph().inputs().get(source.inputs().getFirst().graphInputIndex());
        assertEquals("[]", use.attributes().get("axes"));
        assertEquals("false", use.attributes().get("keepDimensions"));
        assertEquals(List.of(data), ports.inputs(use));
        var nativeReduction = ports.producer(ports.producer(result).inputs().getFirst());
        assertEquals(new GraphOperation.Primitive(new Operation.Sum(List.of(), false)), nativeReduction.operation());
        assertEquals(List.of(result), source.computation().graph().forwardOutputs());
    }

    @Test
    void tensorInferenceRejectsInvalidAxesWithoutChangingTheCallerArrays() {
        int[] duplicate = {-1, 2};
        int[] outOfRange = {-1, 3};
        assertThrows(IllegalArgumentException.class,
                () -> Model.builder().inputExact(INPUT).sum(duplicate, true).build());
        assertThrows(IndexOutOfBoundsException.class,
                () -> Model.builder().inputExact(INPUT).sum(outOfRange, true).build());
        assertArrayEquals(new int[] {-1, 2}, duplicate);
        assertArrayEquals(new int[] {-1, 3}, outOfRange);
    }
}
