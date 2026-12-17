package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.graph.ir.GraphDependencies;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.SliceSpec;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

class TransformSourceTest {
    @Test
    void reshapeKeepsTheSymbolicTargetDimensionInItsAuthoredGraph() {
        var batch = new DynamicDimension("batch");
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(batch, new StaticDimension(3)));
        var extent = DimensionExpressions.multiply(batch, 3);
        var target = Shape.ofDimensions(extent);
        var source = Model.builder().inputExact(input).named("flattenBatch").reshape(target).build().source().orElseThrow();
        var use = source.structure().children().getFirst();
        var result = publishedResult(source, use, input.withShape(target));
        var ports = new AuthoredPorts(source.graph());

        assertEquals(List.of(input), use.layer().inputs());
        assertEquals(source.graph().inputs(), ports.inputs(use));
        var reshape = assertInstanceOf(Operation.Reshape.class, operation(ports, result));
        assertEquals(extent, reshape.targetShape().dimension(0));
    }

    @Test
    void sliceKeepsTheSignedDeclarationAndReadsThePaddedValueAfterCallerMutation() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4));
        var fill = ScalarValue.float32(-0.25f);
        long[] before = {1, 0};
        long[] after = {0, 1};
        var builder = Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT64)
                .named("border").pad(before, after, fill)
                .named("reverse").sliceAxis(-1, -1, -5, -2);
        before[0] = 4;
        after[1] = 3;
        var source = builder.build().source().orElseThrow();
        var pad = source.structure().children().getFirst();
        var slice = source.structure().children().getLast();
        var padded = pad.anchor().orElseThrow().result();
        var paddedDescriptor = input.withShape(Shape.of(3, 5));
        var result = publishedResult(source, slice, input.withShape(Shape.of(3, 2)));
        var ports = new AuthoredPorts(source.graph());

        assertEquals(source.graph().inputs(), ports.inputs(pad));
        assertEquals(new IndexOperation.Pad(List.of(1L, 0L), List.of(0L, 1L), fill), operation(ports, padded));
        assertEquals(List.of(paddedDescriptor), pad.layer().outputs());
        assertEquals(List.of(paddedDescriptor), slice.layer().inputs());
        assertEquals(List.of(padded), ports.inputs(slice));
        assertEquals("-1", slice.attributes().get("axis"));
        assertEquals("-1", slice.attributes().get("start"));
        assertEquals("-5", slice.attributes().get("end"));
        assertEquals("-2", slice.attributes().get("step"));
        assertEquals(new IndexOperation.Slice(new SliceSpec(List.of(4L), List.of(2L), List.of(1), List.of(-2L))),
                operation(ports, result));
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void fillsLikeKeepTheDescriptorReferenceOutOfTheResultDependencies(boolean ones) {
        var shape = Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(3));
        var input = new TensorDescriptor(DataType.FLOAT32, shape);
        var descriptor = new TensorDescriptor(DataType.FLOAT64, shape);
        var kind = ones ? "onesLike" : "zerosLike";
        var builder = Model.builder().inputExact(input).named("reference").cast(descriptor.dataType()).named("fill");
        var model = (ones ? builder.onesLike() : builder.zerosLike()).build();
        var source = model.source().orElseThrow();
        var reference = source.structure().children().getFirst();
        var use = source.structure().children().getLast();
        var result = publishedResult(source, use, descriptor);
        var ports = new AuthoredPorts(source.graph());

        assertEquals(kind, use.layer().kind());
        assertNotEquals(reference.useId().orElseThrow(), use.useId().orElseThrow());
        assertEquals(List.of(), ports.inputs(use));
        var scopeInputs = use.children().stream().filter(child -> child.layer().kind().equals("ScopeInput")).toList();
        assertEquals(1, scopeInputs.size());
        var inlet = scopeInputs.getFirst();
        var inletAnchor = inlet.anchor().orElseThrow();
        assertEquals(use.anchor().orElseThrow().region(), inletAnchor.region());
        assertEquals(List.of(descriptor), inlet.layer().inputs());
        assertEquals(List.of(descriptor), inlet.layer().outputs());
        var referenceResult = reference.anchor().orElseThrow().result();
        assertEquals(List.of(referenceResult), ports.inputs(inlet));

        var fill = new Operation.Full(shape, ScalarValue.float64(ones ? 1 : 0));
        assertEquals(fill, operation(ports, result));
        var dependencies = GraphDependencies.from(source.graph(), List.of(result));
        assertFalse(dependencies.uses(inletAnchor.result()));
        assertFalse(dependencies.uses(referenceResult));
        assertFalse(dependencies.uses(source.graph().inputs().getFirst()));

        var variable = Tensor.input(input);
        var gradient = Autograd.grad(model.forward(variable).sum(), variable);
        var gradientProducer = gradient.provenance().orElseThrow().producer();
        assertEquals(new Operation.Full(shape, ScalarValue.float32(0)), gradientProducer.operation());
        assertEquals(List.of(), gradientProducer.inputs());

        for (var value : new float[]{-7f, Float.NaN}) {
            var output = model.forward(Tensor.full(shape, ScalarValue.float32(value)));
            assertEquals(descriptor, output.descriptor());
            var producer = output.provenance().orElseThrow().producer();
            assertEquals(fill, producer.operation());
            assertEquals(List.of(), producer.inputs());
        }
    }

    @Test
    void fullPublishesAnIndependentScalarOrZeroExtentWithExactFill() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var fill = ScalarValue.int64(9_007_199_254_740_993L);
        for (var shape : List.of(Shape.scalar(), Shape.of(3, 0))) {
            var source = Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT64)
                    .named("constant").full(shape, fill).build().source().orElseThrow();
            var use = source.structure().children().getFirst();
            var result = publishedResult(source, use, new TensorDescriptor(DataType.INT64, shape));
            var ports = new AuthoredPorts(source.graph());

            assertEquals(List.of(), ports.inputs(use));
            assertFalse(use.children().stream().anyMatch(child -> child.layer().kind().equals("ScopeInput")));
            assertEquals(new Operation.Full(shape, fill), operation(ports, result));
            assertFalse(GraphDependencies.from(source.graph(), List.of(result)).uses(source.graph().inputs().getFirst()));
        }
    }

    private static ValueId publishedResult(Model.Source source, ModelStructure use, TensorDescriptor descriptor) {
        var anchor = use.anchor().orElseThrow();
        assertEquals(List.of(), anchor.region());
        assertEquals(List.of(anchor.result()), source.computation().graph().forwardOutputs());
        assertEquals(descriptor, source.graph().value(anchor.result()).descriptor());
        return anchor.result();
    }

    private static Operation operation(AuthoredPorts ports, ValueId result) {
        var node = ports.producer(result);
        while (node != null && node.operation() instanceof GraphOperation.Alias) {
            node = ports.producer(node.inputs().getFirst());
        }
        assertNotNull(node);
        return assertInstanceOf(GraphOperation.Primitive.class, node.operation()).operation();
    }
}
