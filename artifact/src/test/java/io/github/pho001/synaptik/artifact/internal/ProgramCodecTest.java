package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.*;
import io.github.pho001.synaptik.graph.capture.*;
import io.github.pho001.synaptik.graph.ir.*;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps;
import io.github.pho001.synaptik.tensor.shape.*;
import io.github.pho001.synaptik.training.*;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.io.*;
import java.lang.reflect.*;
import java.nio.ByteBuffer;
import java.util.*;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ProgramCodecTest {
    private static final ArtifactLimits LIMITS = ArtifactLimits.defaults();
    private static final TensorDescriptor F32 = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
    private static final TensorDescriptor BOOL = new TensorDescriptor(DataType.BOOL, Shape.scalar());

    @Test void preservesRawScalarsWithoutNumericConversions() throws Exception {
        List<ScalarValue> scalars = List.of(
                ScalarValue.float64(Double.longBitsToDouble(0x7ff0123456789abcL)),
                ScalarValue.float64(-0.0), ScalarValue.float32(Float.intBitsToFloat(0x7f812345)),
                ScalarValue.float32(-0.0f), ScalarValue.bfloat16Bits((short) 0xff81),
                ScalarValue.float16Bits((short) 0x8001), ScalarValue.float8E4m3Bits((byte) 0xff),
                ScalarValue.float8E5m2Bits((byte) 0x81), ScalarValue.int32(Integer.MIN_VALUE),
                ScalarValue.int64(9_007_199_254_740_993L), ScalarValue.int64(Long.MIN_VALUE), ScalarValue.bool(true));
        for (ScalarValue scalar : scalars) {
            var operation = new Operation.Full(Shape.scalar(), scalar);
            ModelProgram restored = roundTrip(single(operation, new TensorDescriptor(scalar.dataType(), Shape.scalar())));
            Operation.Full full = (Operation.Full) primitive(restored);
            assertEquals(scalar, full.value());
            ProgramValidation.validate(restored);
        }
    }

    @Test void preservesEncodedOperationsAndEndpointTypes() throws Exception {
        var format = EncodedDataType.UINT64;
        var unsigned = new TensorDescriptor(format, Shape.scalar());
        var encode = new IndexOperation.EncodedCast(null, format, null, true, IndexOperation.CastRounding.NEAREST);
        var add = new IndexOperation.UnsignedBinary(format, IndexOperation.UnsignedKind.ADD);
        var decode = new IndexOperation.EncodedCast(format, null, DataType.FLOAT32, false, IndexOperation.CastRounding.DOWN);
        var graph = new Graph(List.of(value(0, F32), value(1, unsigned), value(2, unsigned), value(3, F32)),
                List.of(node(0, encode, List.of(id(0)), List.of(id(1))),
                        node(1, add, List.of(id(1), id(1)), List.of(id(2))),
                        node(2, decode, List.of(id(2)), List.of(id(3)))), List.of(id(0)), List.of(id(3)));
        var restored = roundTrip(program(graph));
        ProgramValidation.validate(restored);
        assertEquals(graph, restored.inference().graph().graph());
    }

    @Test void roundTripsUnrankedDescriptorsAndValidatesTheirFreshExtents() throws Exception {
        Shape unknown = Shape.unranked();
        var data = new TensorDescriptor(DataType.FLOAT32, unknown);
        var shapeOf = new IndexOperation.ShapeOf(-2, Integer.MAX_VALUE);
        var extents = OperationInference.infer(shapeOf, List.of(data)).getFirst();
        Graph graph = new Graph(List.of(value(0, data), value(1, extents), value(2, data), value(3, F32)),
                List.of(node(0, shapeOf, List.of(id(0)), List.of(id(1))),
                        node(1, new Operation.FullFromShape(unknown, ScalarValue.float32(1)), List.of(id(1)), List.of(id(2))),
                        node(2, new Operation.Full(Shape.scalar(), ScalarValue.float32(1)), List.of(), List.of(id(3)))),
                List.of(id(0)), List.of(id(2), id(3)));
        var restored = roundTrip(program(graph));
        ProgramValidation.validate(restored);
        var decoded = restored.inference().graph().graph();
        assertSame(unknown, decoded.value(id(0)).descriptor().shape());
        assertSame(unknown, decoded.value(id(2)).descriptor().shape());
        assertSame(Shape.scalar(), decoded.value(id(3)).descriptor().shape());
        assertEquals(shapeOf, ((GraphOperation.Primitive) decoded.node(new NodeId(0)).operation()).operation());

        var invalid = new Graph(List.of(value(0, data), value(1, new TensorDescriptor(DataType.INT64, Shape.of(2)))),
                List.of(node(0, shapeOf, List.of(id(0)), List.of(id(1)))), List.of(id(0)), List.of(id(1)));
        assertThrows(IllegalArgumentException.class, () -> ProgramValidation.validate(program(invalid)));
    }

    @Test void runtimeRankGridSampleRequiresItsOwnWireVersion() throws Exception {
        var data = new TensorDescriptor(DataType.FLOAT32, Shape.unranked());
        var sample = new Operation.RuntimeGridSample(GridSampleOps.Mode.CUBIC, GridSampleOps.Padding.REFLECTION, false);
        var original = program(new Graph(List.of(value(0, data), value(1, data), value(2, data)),
                List.of(node(0, sample, List.of(id(0), id(1)), List.of(id(2)))),
                List.of(id(0), id(1)), List.of(id(2))));
        int version = ProgramCodec.version(original);
        assertEquals(18, version);
        byte[] encoded = encode(original);
        var restored = ProgramCodec.read(new ByteArrayInputStream(encoded), LIMITS, encoded.length, version);
        assertEquals(sample, primitive(restored));
        assertThrows(IOException.class, () -> ProgramCodec.read(new ByteArrayInputStream(encoded), LIMITS, encoded.length,
                ProgramCodec.STATE_ONLY_KERNEL_VERSION));
        assertThrows(IOException.class, () -> ProgramCodec.writeWithValues(new ByteArrayOutputStream(), original, Map.of(),
                LIMITS, ProgramCodec.STATE_ONLY_KERNEL_VERSION));
    }

    @Test void runtimeRankGridSampleVjpRequiresV19EvenAfterForwardSampling() throws Exception {
        var unranked = new TensorDescriptor(DataType.FLOAT32, Shape.unranked());
        var sample = new Operation.RuntimeGridSample(GridSampleOps.Mode.CUBIC, GridSampleOps.Padding.REFLECTION, true);
        var vjp = new Operation.RuntimeGridSampleVjp(sample);
        var graph = new Graph(List.of(value(0, unranked), value(1, unranked), value(2, unranked),
                        value(3, unranked), value(4, unranked)),
                List.of(node(0, sample, List.of(id(0), id(1)), List.of(id(2))),
                        node(1, vjp, List.of(id(0), id(1), id(2)), List.of(id(3), id(4)))),
                List.of(id(0), id(1)), List.of(id(3), id(4)));
        var original = program(graph);
        var legacy = single(new Operation.Full(Shape.scalar(), ScalarValue.float32(1)), F32);
        assertEquals(5, ProgramCodec.version(legacy));
        assertEquals(primitive(legacy), primitive(roundTrip(legacy)));
        int version = ProgramCodec.version(original);
        assertEquals(19, version);
        assertEquals(917, WireTypes.entry(vjp).id);
        byte[] encoded = encode(original);
        var restored = ProgramCodec.read(new ByteArrayInputStream(encoded), LIMITS, encoded.length, version);
        ProgramValidation.validate(restored);
        assertEquals(graph, restored.inference().graph().graph());
        assertThrows(IOException.class, () -> ProgramCodec.read(new ByteArrayInputStream(encoded), LIMITS, encoded.length,
                ProgramCodec.RUNTIME_GRID_SAMPLE_VERSION));
        assertThrows(IOException.class, () -> ProgramCodec.writeWithValues(new ByteArrayOutputStream(), original, Map.of(),
                LIMITS, ProgramCodec.RUNTIME_GRID_SAMPLE_VERSION));
    }

    @Test void staticFourierRequiresV20AndPreservesOddInverseLength() throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT64, Shape.of(129, 2));
        var fft = new LinearOperation.Fourier(257, true, true);
        var output = OperationInference.infer(fft, List.of(input)).getFirst();
        assertEquals(Shape.of(257, 1), output.shape());
        var original = program(new Graph(List.of(value(0, input), value(1, output)),
                List.of(node(0, fft, List.of(id(0)), List.of(id(1)))), List.of(id(0)), List.of(id(1))));
        assertEquals(20, ProgramCodec.version(original));
        assertEquals(fft, primitive(roundTrip(original)));
        byte[] encoded = encode(original);
        assertThrows(IOException.class, () -> ProgramCodec.read(new ByteArrayInputStream(encoded), LIMITS, encoded.length, 19));
        assertThrows(IOException.class, () -> ProgramCodec.writeWithValues(new ByteArrayOutputStream(), original, Map.of(), LIMITS, 19));
    }

    @Test void repeatedLogicalPublicationsRequireV21WithoutChangingV6ForIndependentOutputs() throws Exception {
        var graph = new Graph(List.of(value(0, F32)), List.of(), List.of(id(0)), List.of(id(0)));
        assertEquals(6, ProgramCodec.version(program(graph).withPortNames(List.of("x"), List.of("out"))));
        var aliased = new CapturedGraph(graph, List.of(id(0), id(0)), List.of());
        var stateful = new StatefulGraph(aliased, new StateSchema(List.of()), List.of(), 2);
        var named = new ModelProgram(stateful, Optional.empty(), Map.of()).withPortNames(List.of("x"), List.of("a", "b"));
        assertEquals(21, ProgramCodec.version(named));
        assertEquals(named, roundTrip(named));
        byte[] encoded = encode(named);
        assertThrows(IOException.class, () -> ProgramCodec.read(new ByteArrayInputStream(encoded), LIMITS, encoded.length, 20));
        assertThrows(IOException.class, () -> ProgramCodec.writeWithValues(new ByteArrayOutputStream(), named, Map.of(), LIMITS, 20));
    }

    @Test void retainsExecutablePrimitiveMetadataAndNumericalValues() throws Exception {
        List<GraphValue> values = List.of(value(0, F32), value(1, F32), value(2, F32));
        Graph graph = new Graph(values, List.of(
                node(0, new Operation.Full(Shape.scalar(), ScalarValue.float32(6)), List.of(), List.of(id(0))),
                node(1, new Operation.Full(Shape.scalar(), ScalarValue.float32(7)), List.of(), List.of(id(1))),
                node(2, new Operation.Mul(), List.of(id(0), id(1)), List.of(id(2)))), List.of(), List.of(id(2)));
        ModelProgram restored = roundTrip(program(graph));
        ProgramValidation.validate(restored);
        float[] results = new float[3];
        for (GraphNode node : restored.inference().graph().graph().nodes()) {
            Operation operation = ((GraphOperation.Primitive) node.operation()).operation();
            results[node.outputs().getFirst().value()] = switch (operation) {
                case Operation.Full full -> full.value().float32Value();
                case Operation.Mul ignored -> results[node.inputs().get(0).value()] * results[node.inputs().get(1).value()];
                default -> throw new AssertionError(operation);
            };
        }
        assertEquals(42f, results[2]);
    }

    @Test void roundTripsEveryCurrentBodylessPrimitiveAttributeLayout() throws Exception {
        // Enumerate the public sealed operation vocabulary, not the codec registry. Each fixture
        // exercises actual bytes and public constructor reconstruction, including generic attributes.
        var pending = new ArrayDeque<Class<?>>();
        pending.push(Operation.class);
        while (!pending.isEmpty()) {
            Class<?> type = pending.pop();
            if (type.isSealed()) {
                for (Class<?> child : type.getPermittedSubclasses()) pending.push(child);
            } else if (type.isEnum()) {
                for (Object member : type.getEnumConstants()) {
                    Operation operation = (Operation) member;
                    assertSame(operation, primitive(roundTrip(single(operation, F32))));
                }
            } else if (type != StructuredOperation.If.class && type != StructuredOperation.While.class
                    && type != StructuredOperation.Scan.class && type != StructuredOperation.RuntimeIf.class
                    && type != StructuredOperation.RuntimeLoop.class) {
                Operation operation = (Operation) fixture(type);
                assertEquals(operation, primitive(roundTrip(single(operation, F32))), type.getName());
            }
        }
    }

    @Test void preservesLegacyAndGeneralizedReductionWireIds() {
        var kind = Operation.ReduceKind.LOG_SUM;
        assertEquals(822, WireTypes.entry(new Operation.SumWithAxes(Shape.scalar(), false, false)).id);
        assertEquals(851, WireTypes.entry(new Operation.ReduceWithAxes(Shape.scalar(), kind, false, false)).id);
        assertEquals(852, WireTypes.entry(kind).id);
        assertEquals(853, WireTypes.entry(new Operation.CumulativeWithAxis(false, true, true)).id);
        assertEquals(854, WireTypes.entry(new ReductionOperation.Reduce(List.of(0), kind, false)).id);
    }

    @Test void roundTripsSeededSamplerChainsAndSymbolicSampleShapes() throws Exception {
        Shape shape = Shape.ofDimensions(new DynamicDimension("samples"));
        var uniform = GraphRngState.initial(Long.MIN_VALUE, Long.MAX_VALUE).uniform(shape, DataType.FLOAT16);
        var normal = uniform.nextState().normal(Shape.scalar(), DataType.FLOAT64);
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(
                uniform.output(), normal.output(), normal.nextState().tensor())));
        var original = new ModelProgram(new StatefulGraph(captured, new StateSchema(List.of()), List.of(), 3),
                Optional.empty(), Map.of(shape.dimension(0), 5L));
        ModelProgram restored = roundTrip(original);
        ProgramValidation.validate(restored);
        assertEquals(original, restored);
        Graph graph = restored.inference().graph().graph();
        assertTrue(graph.inputs().isEmpty());
        assertEquals(new StructuredOperation.RngState(Long.MIN_VALUE, Long.MAX_VALUE),
                ((GraphOperation.Primitive) graph.nodes().get(0).operation()).operation());
        assertEquals(new StructuredOperation.RandomUniform(shape, DataType.FLOAT16),
                ((GraphOperation.Primitive) graph.nodes().get(1).operation()).operation());
        assertEquals(graph.nodes().get(1).outputs().get(1), graph.nodes().get(2).inputs().getFirst());
        assertEquals(2, graph.nodes().get(2).outputs().size());
    }

    @Test void preservesRandomDrawSeedBitsAndTemplateOperand() throws Exception {
        var shape = Shape.ofDimensions(new DynamicDimension("samples"));
        var template = io.github.pho001.synaptik.tensor.Tensor.input(DataType.INT32, shape);
        int seed = 0x7fc12345;
        var draw = io.github.pho001.synaptik.tensor.ops.RandomOps.draw(shape, DataType.BFLOAT16,
                false, -2, 1, Optional.of(Float.intBitsToFloat(seed)), template, GraphRngState.initial(3, 5));
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(draw.output(), draw.nextState().tensor()))
                .withInputs(List.of(template)));
        var program = new ModelProgram(new StatefulGraph(captured, new StateSchema(List.of()), List.of(), 2),
                Optional.empty(), Map.of(shape.dimension(0), 3L));
        var restored = roundTrip(program);
        ProgramValidation.validate(restored);
        assertEquals(program, restored);
        var node = restored.inference().graph().graph().nodes().getLast();
        var operation = (StructuredOperation.RandomDraw) ((GraphOperation.Primitive) node.operation()).operation();
        assertEquals(863, WireTypes.entry(operation).id);
        assertEquals(seed, Float.floatToRawIntBits(operation.seed().orElseThrow()));
        assertTrue(operation.like());
    }

    @Test void roundTripsSymbolicIotaWithStableWireIdentity() throws Exception {
        Shape shape = Shape.ofDimensions(new DynamicDimension("batch"), new DynamicDimension("time"));
        var operation = new IndexOperation.Iota(shape, -1, DataType.INT64);
        var descriptor = new TensorDescriptor(DataType.INT64, shape);
        ModelProgram restored = roundTrip(single(operation, descriptor));
        assertEquals(operation, primitive(restored));
        assertEquals(816, WireTypes.entry(operation).id);
        ProgramValidation.validate(restored);
    }

    @Test void roundTripsMixedAxisContractionAndSymbolicPromotedDescriptors() throws Exception {
        Dimension n = new DynamicDimension("contract-free");
        var left = io.github.pho001.synaptik.tensor.Tensor.input(DataType.INT32,
                Shape.ofDimensions(new StaticDimension(2), n, new StaticDimension(3)));
        var right = io.github.pho001.synaptik.tensor.Tensor.input(DataType.INT64, Shape.of(3,4,2));
        var operation = new LinearOperation.Contract(List.of(-1,0), List.of(0,-1));
        var output = new io.github.pho001.synaptik.tensor.TensorProducer(operation, List.of(left,right)).output(0);
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(List.of(left,right)));
        var original = new ModelProgram(new StatefulGraph(captured, new StateSchema(List.of()), List.of(), 1),
                Optional.empty(), Map.of(n,5L));
        ModelProgram restored = roundTrip(original);
        ProgramValidation.validate(restored);
        assertEquals(original, restored);
        Graph graph = restored.inference().graph().graph();
        assertEquals(operation, ((GraphOperation.Primitive) graph.nodes().getFirst().operation()).operation());
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.ofDimensions(n,new StaticDimension(4))),
                graph.value(graph.outputs().getFirst()).descriptor());
        assertEquals(502, WireTypes.entry(operation).id);
    }

    @Test void preservesAllShapeExpressionsAndConstrainedUnknownIdentity() throws Exception {
        Dimension n = new DynamicDimension("N");
        Dimension unknown = DimensionExpressions.unknown(1, Optional.of(n));
        Dimension distinct = DimensionExpressions.unknown(1, Optional.of(n));
        Dimension linear = DimensionExpressions.addConstant(DimensionExpressions.add(n,
                DimensionExpressions.multiply(unknown, 3L)), -2);
        Dimension product = DimensionExpressions.multiply(DimensionExpressions.multiply(n, unknown), n);
        Shape shape = Shape.ofDimensions(unknown, unknown, distinct, n, linear, product,
                DimensionExpressions.floorDivide(linear, 2), DimensionExpressions.ceilingDivide(product, 3),
                DimensionExpressions.multiply(new StaticDimension(2), n), DimensionExpressions.broadcast(n, unknown),
                DimensionExpressions.clampedShift(unknown, Long.MIN_VALUE),
                DimensionExpressions.exactDivide(product, unknown), DimensionExpressions.equalityCheck(n, distinct),
                DimensionExpressions.rangeLength(linear, -13, unknown, 2, Long.MIN_VALUE));
        var descriptor = new TensorDescriptor(DataType.FLOAT16, shape);
        Graph graph = new Graph(List.of(value(0, descriptor)), List.of(), List.of(id(0)), List.of(id(0)));
        var bindings = new LinkedHashMap<Dimension, Long>();
        bindings.put(unknown, 4L);
        bindings.put(distinct, 5L);
        bindings.put(linear, 11L);
        bindings.put(new StaticDimension(3), 3L);
        ModelProgram restored = roundTrip(new ModelProgram(stateful(graph), Optional.empty(), bindings));
        Shape decoded = restored.inference().graph().graph().value(id(0)).descriptor().shape();
        assertSame(decoded.dimension(0), decoded.dimension(1));
        assertNotEquals(decoded.dimension(0), decoded.dimension(2));
        var constraint = (DimensionExpression.Unknown) ((ExpressionDimension) decoded.dimension(0)).expression();
        assertSame(decoded.dimension(3), constraint.maximum().orElseThrow());
        assertEquals(1, constraint.minimum());
        assertEquals(4L, restored.dimensions().get(decoded.dimension(0)));
        assertEquals(5L, restored.dimensions().get(decoded.dimension(2)));
        assertEquals(11L, restored.dimensions().get(decoded.dimension(4)));
        var decodedProduct = (DimensionExpression.Product) ((ExpressionDimension) decoded.dimension(5)).expression();
        assertEquals(2L, decodedProduct.factors().get(decoded.dimension(3)));
        assertEquals(1L, decodedProduct.factors().get(decoded.dimension(0)));
        assertEquals(DimensionExpressions.floorDivide(decoded.dimension(4), 2), decoded.dimension(6));
        assertEquals(DimensionExpressions.ceilingDivide(decoded.dimension(5), 3), decoded.dimension(7));
        var broadcast = (DimensionExpression.Broadcast) ((ExpressionDimension) decoded.dimension(9)).expression();
        assertSame(decoded.dimension(3), broadcast.left());
        assertSame(decoded.dimension(0), broadcast.right());
        var shift = (DimensionExpression.ClampedShift) ((ExpressionDimension) decoded.dimension(10)).expression();
        assertSame(decoded.dimension(0), shift.input());
        assertEquals(Long.MIN_VALUE, shift.offset());
        var quotient = (DimensionExpression.ExactQuotient) ((ExpressionDimension) decoded.dimension(11)).expression();
        assertSame(decoded.dimension(5), quotient.dividend());
        assertSame(decoded.dimension(0), quotient.divisor());
        var equality = (DimensionExpression.EqualityCheck) ((ExpressionDimension) decoded.dimension(12)).expression();
        assertSame(decoded.dimension(3), equality.left());
        assertSame(decoded.dimension(2), equality.right());
        var range = (DimensionExpression.RangeLength) ((ExpressionDimension) decoded.dimension(13)).expression();
        assertSame(decoded.dimension(4), range.start());
        assertSame(decoded.dimension(0), range.limit());
        assertEquals(-13L, range.startOffset());
        assertEquals(2L, range.limitOffset());
        assertEquals(Long.MIN_VALUE, range.step());
        ProgramValidation.validate(restored);
    }

    @Test void fingerprintsNewExpressionBindingsIndependentlyOfMapOrder() throws Exception {
        var n = new DynamicDimension("N");
        var four = new StaticDimension(4);
        var quotient = DimensionExpressions.exactDivide(n, four);
        var equality = DimensionExpressions.equalityCheck(n, four);
        var range = DimensionExpressions.rangeLength(n, 0, four, 2, 1);
        var descriptor = new TensorDescriptor(DataType.FLOAT16, Shape.ofDimensions(n));
        var graph = new Graph(List.of(value(0, descriptor)), List.of(), List.of(id(0)), List.of(id(0)));
        var bindings = new LinkedHashMap<Dimension, Long>();
        bindings.put(quotient, 1L);
        bindings.put(equality, 0L);
        bindings.put(range, 2L);
        var original = new ModelProgram(stateful(graph), Optional.empty(), bindings);
        var reversed = new ModelProgram(stateful(graph), Optional.empty(), bindings.reversed());
        var first = new ByteArrayOutputStream();
        var second = new ByteArrayOutputStream();
        ProgramCodec.writeFingerprint(first, original, LIMITS);
        ProgramCodec.writeFingerprint(second, reversed, LIMITS);
        assertArrayEquals(first.toByteArray(), second.toByteArray());
    }

    @Test void profileIgnoresDescriptorAndBindingObjectSharing() {
        var axis = new DynamicDimension("batch");
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(axis));
        var shared = new Graph(List.of(value(0, descriptor), value(1, descriptor)),
                List.of(node(0, new Operation.Neg(), List.of(id(0)), List.of(id(1)))), List.of(id(0)), List.of(id(1)));
        var independent = new Graph(List.of(value(0, descriptor), value(1, new TensorDescriptor(
                DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("batch"))))), shared.nodes(),
                shared.inputs(), shared.outputs());
        var original = new ModelProgram(stateful(shared), Optional.empty(), Map.of(axis, 7L));
        var equivalent = new ModelProgram(stateful(independent), Optional.empty(),
                Map.of(new DynamicDimension("batch"), 7L));
        assertEquals(Artifacts.programFingerprint(original), Artifacts.programFingerprint(equivalent));
        assertNotEquals(Artifacts.programFingerprint(original),
                Artifacts.programFingerprint(equivalent.withDimensions(Map.of(axis, 8L))));
    }

    @Test void historicalProfileKeepsReferencesBetweenTheGraphAndDetachedHierarchy() throws Exception {
        var graph = new Graph(List.of(value(0, F32)), List.of(), List.of(id(0)), List.of(id(0)));
        var program = program(graph);
        var hierarchy = new ModelStructure(new LayerInfo("identity", "Identity", List.of(F32), List.of(F32),
                List.of()), List.of(), Map.of());
        var bytes = new ByteArrayOutputStream();
        ProgramCodec.writeHistoricalProfile(new DataOutputStream(bytes), program, Optional.of(hierarchy), LIMITS);
        var in = new DataInputStream(new ByteArrayInputStream(bytes.toByteArray()));
        int version = in.readInt();
        var restored = ProgramCodec.readWithValues(in, LIMITS, bytes.size() - Integer.BYTES, version);
        assertEquals(program, restored.program());
        var restoredHierarchy = restored.hierarchy().orElseThrow();
        assertEquals(hierarchy, restoredHierarchy);
        var decoded = restored.program().inference().graph().graph();
        assertSame(decoded.value(decoded.inputs().getFirst()).descriptor(), restoredHierarchy.layer().inputs().getFirst());
    }

    @Test void preservesMultipleLongDeviceGroupKeysWithoutChangingTheProfile() throws Exception {
        var graph = new Graph(List.of(value(0, F32), value(1, F32)),
                List.of(node(0, new Operation.Neg(), List.of(id(0)), List.of(id(1)))), List.of(id(0)), List.of(id(1)));
        var shard = new GraphAnnotations.Sharding(0, List.of(10L, 20L),
                Map.of(20L, List.of(2L, 3L), 10L, List.of(0L, 1L)), List.of());
        var hints = new GraphAnnotations(Map.of(0, new GraphAnnotations.Node("negate", "", Map.of(), List.of(
                new GraphAnnotations.Placement("replicas", OptionalInt.empty(), List.of(shard))))),
                List.of(new GraphAnnotations.DeviceConfiguration("replicas", 4, List.of())));
        var plain = program(graph);
        var annotated = plain.withAnnotations(hints);
        var bytes = new ByteArrayOutputStream();
        Artifacts.writeTo(bytes, new ModelArtifact(annotated, StateSnapshot.of(annotated.schema(), Map.of())), LIMITS);
        var restored = Artifacts.readFrom(new ByteArrayInputStream(bytes.toByteArray()), bytes.size(), LIMITS);
        assertEquals(Optional.of(hints), restored.program().annotations());
        assertEquals(Artifacts.programFingerprint(plain), Artifacts.programFingerprint(restored.program()));
    }

    @Test void rejectsNoncanonicalClampedShiftOffsets() throws Exception {
        long offset = -0x123456789abcdefL;
        var n = new DynamicDimension("N");
        var shifted = DimensionExpressions.clampedShift(n, offset);
        var descriptor = new TensorDescriptor(DataType.FLOAT16, Shape.ofDimensions(n, shifted));
        var graph = new Graph(List.of(value(0, descriptor)), List.of(), List.of(id(0)), List.of(id(0)));
        byte[] encoded = encode(program(graph));
        int offsetPosition = find(encoded, ByteBuffer.allocate(Long.BYTES).putLong(offset).array());
        assertTrue(offsetPosition >= 0);
        // A positive offset with a symbolic input would decode as a different expression kind.
        ByteBuffer.wrap(encoded).putLong(offsetPosition, 1L);
        assertDecodeFails(encoded);
    }

    @Test void preservesSharedIfRegionsResidualAliasesAndGradientPublications() throws Exception {
        Graph inner = new Graph(List.of(value(0, F32)), List.of(), List.of(id(0)), List.of(id(0)));
        GraphRegion region = new GraphRegion(inner, List.of(id(0)), List.of(id(0)));
        var conditional = new GraphOperation.If(region, region);
        Graph graph = new Graph(List.of(value(0, BOOL), value(1, F32), value(2, F32), value(3, F32), value(4, F32)),
                List.of(new GraphNode(new NodeId(0), conditional, List.of(id(0), id(1)), List.of(id(2), id(3), id(4)))),
                List.of(id(0), id(1)), List.of(id(2), id(3), id(4)));
        var captured = new CapturedGraph(graph, graph.outputs(), List.of(
                new GradientPublication(0, 0, F32, Optional.of(id(1)), id(2)),
                new GradientPublication(0, 1, F32, Optional.empty(), id(2))));
        var restored = roundTrip(new ModelProgram(new StatefulGraph(captured, new StateSchema(List.of()), List.of(), 3),
                Optional.empty(), Map.of()));
        var operation = (GraphOperation.If) restored.inference().graph().graph().nodes().getFirst().operation();
        assertSame(operation.whenTrue(), operation.whenFalse());
        assertEquals(operation.whenTrue().results(), operation.whenTrue().residuals());
        assertEquals(captured.gradients(), restored.inference().graph().gradients());
        ProgramValidation.validate(restored);
    }

    @Test void preservesWhileRegions() throws Exception {
        Graph condition = new Graph(List.of(value(0, F32), value(1, BOOL)),
                List.of(node(0, new Operation.Full(Shape.scalar(), ScalarValue.bool(false)), List.of(), List.of(id(1)))),
                List.of(id(0)), List.of(id(1)));
        Graph body = new Graph(List.of(value(0, F32)), List.of(), List.of(id(0)), List.of(id(0)));
        var operation = new GraphOperation.While(new GraphRegion(condition, condition.outputs(), List.of()),
                new GraphRegion(body, body.outputs(), List.of()), 1);
        Graph outer = new Graph(List.of(value(0, F32), value(1, F32)),
                List.of(new GraphNode(new NodeId(0), operation, List.of(id(0)), List.of(id(1)))), List.of(id(0)), List.of(id(1)));
        ModelProgram restored = roundTrip(program(outer));
        assertEquals(operation, restored.inference().graph().graph().nodes().getFirst().operation());
        ProgramValidation.validate(restored);
    }

    @Test void preservesDynamicTimeScanActivityAndChecksLengthAwareInterfaces() throws Exception {
        ModelProgram original = scan(new DynamicDimension("time"), false, false);
        ModelProgram restored = roundTrip(original);
        assertEquals(original, restored);
        assertEquals(Artifacts.programFingerprint(original), Artifacts.programFingerprint(restored));
        ProgramValidation.validate(restored);
        var operation = (GraphOperation.Scan) restored.inference().graph().graph().nodes().getFirst().operation();
        assertEquals(List.of(true), operation.activity().orElseThrow().initialPresence());
        assertEquals(List.of(0), operation.activity().orElseThrow().operations().get(new NodeId(0)));
        assertEquals(operation.body().results().get(0), operation.body().results().get(1));
        assertThrows(IllegalArgumentException.class, () -> ProgramValidation.validate(scan(new StaticDimension(3), true, false)));
        assertThrows(IllegalArgumentException.class, () -> ProgramValidation.validate(scan(new StaticDimension(3), false, true)));
    }

    @Test void preservesTrainingConfigurationsNamedRolesAndStateBindings() throws Exception {
        StateSchema schema = new StateSchema(List.of(
                new StateEntry("model/weights", StateRole.PARAMETER, F32),
                new StateEntry("model/count", StateRole.BUFFER, new TensorDescriptor(DataType.INT32, Shape.scalar())),
                new StateEntry("model/random", StateRole.RNG, new TensorDescriptor(DataType.INT64, Shape.of(2)))));
        var values = new ArrayList<GraphValue>();
        var inputs = new ArrayList<ValueId>();
        var bindings = new ArrayList<StateBinding>();
        for (int i = 0; i < schema.entries().size(); i++) {
            values.add(value(i, schema.entries().get(i).descriptor()));
            inputs.add(id(i));
            bindings.add(new StateBinding(i, OptionalInt.empty()));
        }
        ValueId loss = id(schema.indexOf("model/weights"));
        Graph graph = new Graph(values, List.of(), inputs, List.of(loss));
        StatefulGraph stateful = new StatefulGraph(new CapturedGraph(graph, List.of(loss), List.of()), schema, bindings, 1);
        var tensors = new LinkedHashMap<String, Tensor>();
        for (var entry : schema.entries()) tensors.put(entry.name(), Tensor.input(entry.descriptor()));
        var request = new TrainingRequest(tensors.get("model/weights"), List.of(), schema, tensors, List.of("model/weights"));
        for (Optimizer optimizer : List.of(new Sgd(0.02, 0.9, 0.001), new AdamW(0.01, 0.9, 0.999, 1e-8, 0.001))) {
            var step = TrainingStep.capture(request, optimizer);
            var original = new ModelProgram(stateful, Optional.of(step), Map.of());
            ModelProgram restored = roundTrip(original);
            assertEquals(original, restored);
            assertEquals(step.schema(), restored.schema());
            assertEquals(schema, restored.inference().schema());
            ProgramValidation.validate(restored);
        }
    }

    @Test void rejectsPrimitiveDescriptorLiesAtAdmission() {
        ModelProgram invalid = single(new Operation.Full(Shape.scalar(), ScalarValue.int64(9)), F32);
        assertThrows(IllegalArgumentException.class, () -> ProgramValidation.validate(invalid));
        assertThrows(IllegalArgumentException.class, () -> new ModelArtifact(invalid,
                StateSnapshot.of(new StateSchema(List.of()), Map.of())));
    }

    @Test void admitsEvaluationOperationsAndRejectsTheirDescriptorLies() throws Exception {
        var count = new TensorDescriptor(DataType.INT64, Shape.scalar());
        Graph good = new Graph(List.of(value(0, F32), value(1, count)),
                List.of(node(0, new Operation.Full(Shape.scalar(), ScalarValue.float32(5)), List.of(), List.of(id(0))),
                        node(1, new Operation.Full(Shape.scalar(), ScalarValue.int64(2)), List.of(), List.of(id(1)))),
                List.of(), List.of(id(0), id(1)));
        var inference = single(new Operation.Full(Shape.scalar(), ScalarValue.float32(3)), F32).inference();
        var evaluation = new EvaluationProgram(stateful(good), List.of("loss"));
        var valid = new ModelProgram(inference, Optional.empty(), Map.of(), Optional.of(evaluation));
        var loaded = roundTrip(valid);
        assertEquals(valid, loaded);
        assertDoesNotThrow(() -> ProgramValidation.validate(loaded));
        var evaluationOnly = new ModelArtifact(loaded, StateSnapshot.of(new StateSchema(List.of()), Map.of()));
        assertTrue(evaluationOnly.inferenceOnly().program().evaluation().isEmpty());
        Graph bad = new Graph(good.values(),
                List.of(node(0, new Operation.Full(Shape.scalar(), ScalarValue.int64(5)), List.of(), List.of(id(0))),
                        good.nodes().get(1)), List.of(), good.outputs());
        var invalid = new ModelProgram(inference, Optional.empty(), Map.of(),
                Optional.of(new EvaluationProgram(stateful(bad), List.of("loss"))));
        // Structural publication metadata cannot replace semantic admission of the evaluation IR.
        assertThrows(IllegalArgumentException.class, () -> ProgramValidation.validate(invalid));
        assertThrows(IllegalArgumentException.class, () -> new ModelArtifact(invalid,
                StateSnapshot.of(new StateSchema(List.of()), Map.of())));
        assertThrows(IOException.class, () -> ProgramCodec.read(new ByteArrayInputStream(encode(valid)),
                LIMITS, encode(valid).length, 1));
    }

    @Test void readsExactlyOneProgramAndBorrowsBothStreams() throws Exception {
        var output = new BorrowedOutput();
        ModelProgram original = single(new Operation.Full(Shape.scalar(), ScalarValue.float32(3)), F32);
        ProgramCodec.write(output, original, LIMITS);
        output.write(0x6b);
        assertFalse(output.closed);
        var input = new BorrowedInput(output.toByteArray());
        assertEquals(original, ProgramCodec.read(input, LIMITS, output.size()));
        assertEquals(0x6b, input.read());
        assertFalse(input.closed);
    }

    @Test void rejectsUnknownTagsTypesLayoutsForwardAndPendingReferences() throws Exception {
        byte[] original = encode(single(new Operation.Full(Shape.scalar(), ScalarValue.float32(3)), F32));
        byte[] tag = original.clone(); tag[0] = 44;
        assertDecodeFails(tag);
        byte[] type = original.clone(); putInt(type, 1, Integer.MAX_VALUE);
        assertDecodeFails(type);
        byte[] layout = original.clone(); layout[5] ^= 1;
        assertDecodeFails(layout);
        byte[] forward = original.clone(); forward[0] = 0; putInt(forward, 1, Integer.MAX_VALUE);
        assertDecodeFails(forward);
        byte[] pending = original.clone(); pending[37] = 0; putInt(pending, 38, 0);
        assertDecodeFails(pending);
    }

    @Test void rejectsNegativeHugeAndFileDirectedCollectionAllocations() throws Exception {
        byte[] original = encode(single(new Operation.Full(Shape.scalar(), ScalarValue.float32(3)), F32));
        int list = find(original, new byte[] {1, 0, 0, 0, 7});
        assertTrue(list > 0);
        byte[] negative = original.clone(); putInt(negative, list + 5, -1);
        assertDecodeFails(negative);
        byte[] huge = original.clone(); putInt(huge, list + 5, Integer.MAX_VALUE);
        assertDecodeFails(huge);
        byte[] exceedsRemainingFile = original.clone(); putInt(exceedsRemainingFile, list + 5, 100_000);
        assertDecodeFails(exceedsRemainingFile);
    }

    @Test void validatesFullGenericBooleanListBeforeConstructingRecords() throws Exception {
        byte[] original = encode(scan(new StaticDimension(3), false, false));
        int activity = find(original, new byte[] {1, 0, 0, 0, 34});
        assertTrue(activity >= 0);
        // First-use record fingerprint: 32 bytes. Its channelCount is a backward Integer
        // reference; initialPresence is a one-element list whose Boolean is also a reference.
        int channelReference = activity + 37;
        int booleanReference = activity + 51;
        assertEquals(0, original[channelReference]);
        assertEquals(0, original[booleanReference]);
        byte[] invalid = original.clone();
        System.arraycopy(original, channelReference, invalid, booleanReference, 5);
        assertDecodeFails(invalid);
    }

    @Test void rejectsUnknownEnumNamesAndMalformedUtf8() throws Exception {
        byte[] original = encode(single(new Operation.Full(Shape.scalar(), ScalarValue.float32(3)), F32));
        int name = find(original, "FLOAT32".getBytes(java.nio.charset.StandardCharsets.UTF_8));
        assertTrue(name >= 0);
        byte[] unknown = original.clone(); unknown[name] = 'X';
        assertDecodeFails(unknown);
        byte[] malformed = original.clone(); malformed[name] = (byte) 0xff;
        assertDecodeFails(malformed);
    }

    @Test void appliesAggregateObjectsCollectionsStringsDepthRankAndByteBudgets() throws Exception {
        ModelProgram original = scan(new StaticDimension(3), false, false);
        byte[] encoded = encode(original);
        List<ArtifactLimits> restricted = List.of(
                limits(1, LIMITS.maxCollectionElements(), LIMITS.maxTotalStringBytes(), LIMITS.maxDepth(), LIMITS.maxRank()),
                limits(LIMITS.maxObjects(), 10, LIMITS.maxTotalStringBytes(), LIMITS.maxDepth(), LIMITS.maxRank()),
                limits(LIMITS.maxObjects(), LIMITS.maxCollectionElements(), 10, LIMITS.maxDepth(), LIMITS.maxRank()),
                limits(LIMITS.maxObjects(), LIMITS.maxCollectionElements(), LIMITS.maxTotalStringBytes(), 2, LIMITS.maxRank()),
                limits(LIMITS.maxObjects(), LIMITS.maxCollectionElements(), LIMITS.maxTotalStringBytes(), LIMITS.maxDepth(), 1));
        for (ArtifactLimits limit : restricted) {
            assertThrows(IOException.class, () -> ProgramCodec.write(new ByteArrayOutputStream(), original, limit));
            assertThrows(IOException.class, () -> ProgramCodec.read(new ByteArrayInputStream(encoded), limit, encoded.length));
        }
        assertThrows(IOException.class, () -> ProgramCodec.read(new ByteArrayInputStream(encoded), LIMITS, encoded.length - 1));
    }

    @Test void backwardReferencesCannotBypassExpandedGraphDepthLimits() throws Exception {
        var dimensions = new LinkedHashMap<Dimension, Long>();
        Dimension previous = new DynamicDimension("N");
        dimensions.put(previous, 8L);
        for (int i = 0; i < 50; i++) {
            previous = DimensionExpressions.floorDivide(previous, 2);
            dimensions.put(previous, 0L);
        }
        var base = single(new Operation.Full(Shape.scalar(), ScalarValue.float32(3)), F32);
        var program = new ModelProgram(base.inference(), Optional.empty(), dimensions);
        byte[] encoded = encode(program);
        ArtifactLimits shallow = limits(LIMITS.maxObjects(), LIMITS.maxCollectionElements(),
                LIMITS.maxTotalStringBytes(), 16, LIMITS.maxRank());
        assertThrows(IOException.class, () -> ProgramCodec.write(new ByteArrayOutputStream(), program, shallow));
        assertThrows(IOException.class, () -> ProgramCodec.read(new ByteArrayInputStream(encoded), shallow, encoded.length));
    }

    @Test void validatesLongFlatGraphsWithoutRecursiveGraphTraversal() {
        var values = new ArrayList<GraphValue>();
        var nodes = new ArrayList<GraphNode>();
        values.add(value(0, F32));
        for (int i = 1; i <= 10_000; i++) {
            values.add(value(i, F32));
            nodes.add(node(i - 1, new Operation.Neg(), List.of(id(i - 1)), List.of(id(i))));
        }
        Graph graph = new Graph(values, nodes, List.of(id(0)), List.of(id(10_000)));
        assertDoesNotThrow(() -> ProgramValidation.validate(program(graph)));
    }

    @Test void rejectsEveryTruncation() throws Exception {
        byte[] encoded = encode(single(new Operation.Full(Shape.scalar(), ScalarValue.float32(3)), F32));
        for (int size = 0; size < encoded.length; size++) {
            byte[] truncated = Arrays.copyOf(encoded, size);
            assertThrows(IOException.class, () -> ProgramCodec.read(new ByteArrayInputStream(truncated), LIMITS, truncated.length));
        }
    }

    private static ModelProgram scan(Dimension time, boolean badRowAxis, boolean badEmission) {
        TensorDescriptor row = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        TensorDescriptor sequence = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(time, new StaticDimension(2)));
        TensorDescriptor emission = badEmission ? new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(time, new StaticDimension(3))) : sequence;
        Graph body = new Graph(List.of(value(0, row), value(1, row), value(2, row), value(3, row)),
                List.of(node(0, new Operation.Add(), List.of(id(0), id(1)), List.of(id(2))),
                        node(1, new Operation.Add(), List.of(id(2), id(1)), List.of(id(3)))),
                List.of(id(0), id(1)), List.of(id(3), id(1)));
        var activity = new GraphScanActivity(1, List.of(true), List.of(List.of(0)), true,
                Map.of(new NodeId(0), List.of(0), new NodeId(1), List.of(0)), Map.of(), Map.of());
        var operation = new GraphOperation.Scan(new GraphRegion(body, List.of(id(3), id(3)), List.of(id(1))),
                1, 1, 0, 1, true, true, 1, List.of(OptionalInt.of(badRowAxis ? 1 : 0)), Optional.of(activity));
        var lengths = new TensorDescriptor(DataType.INT64, Shape.of(2));
        Graph graph = new Graph(List.of(value(0, row), value(1, sequence), value(2, lengths), value(3, row), value(4, emission), value(5, sequence)),
                List.of(new GraphNode(new NodeId(0), operation, List.of(id(0), id(1), id(2)), List.of(id(3), id(4), id(5)))),
                List.of(id(0), id(1), id(2)), List.of(id(3), id(4), id(5)));
        return program(graph);
    }

    private static Object fixture(Type type) throws ReflectiveOperationException {
        if (type instanceof ParameterizedType generic) {
            if (generic.getRawType() == Optional.class) return Optional.empty();
            if (generic.getRawType() == List.class) return List.of(fixture(generic.getActualTypeArguments()[0]));
            throw new AssertionError(type);
        }
        Class<?> cls = (Class<?>) type;
        if (cls == int.class || cls == Integer.class) return 0;
        if (cls == long.class || cls == Long.class) return 2L;
        if (cls == boolean.class || cls == Boolean.class) return false;
        if (cls == float.class || cls == Float.class) return 0.125f;
        if (cls == double.class) return 0.125;
        if (cls == Shape.class) return Shape.of(2, 3);
        if (cls == IndexOperation.Iota.class) return new IndexOperation.Iota(Shape.of(2, 3), 1, DataType.INT64);
        if (cls == IndexOperation.DescriptorRange.class) return new IndexOperation.DescriptorRange(Shape.of(2), -3);
        if (cls == IndexOperation.EncodedCast.class)
            return new IndexOperation.EncodedCast(null, EncodedDataType.FLOAT8E8M0, null, true, IndexOperation.CastRounding.UP);
        if (cls == IndexOperation.LogicalBitCast.class)
            return new IndexOperation.LogicalBitCast(new TensorDescriptor(EncodedDataType.UINT64, Shape.scalar()),
                    new TensorDescriptor(DataType.FLOAT64, Shape.scalar()));
        if (cls == SpatialOperation.IndexedMaxPool.class)
            return new SpatialOperation.IndexedMaxPool((SpatialOperation.DescriptorPool)
                    fixture(SpatialOperation.DescriptorPool.class), true);
        if (cls == SpatialOperation.MaxUnpool.class)
            return new SpatialOperation.MaxUnpool(List.of(new SpatialOperation.PoolAxis(3, 2, 1, 1, 2)), true);
        if (cls == SpatialOperation.SameConvolution.class)
            return new SpatialOperation.SameConvolution(List.of(1L, 2L), List.of(3L, 1L), 2, true, false);
        if (cls == SpatialOperation.TransposedConvolution.Axis.class)
            return new SpatialOperation.TransposedConvolution.Axis(3, 2, 1, 4, 2, 5, 3);
        if (cls == ScalarValue.class) return ScalarValue.float32(0.125f);
        if (cls.isEnum()) return cls.getEnumConstants()[0];
        if (cls.isRecord()) {
            RecordComponent[] components = cls.getRecordComponents();
            Class<?>[] types = new Class<?>[components.length];
            Object[] values = new Object[components.length];
            for (int i = 0; i < components.length; i++) {
                types[i] = components[i].getType();
                values[i] = fixture(components[i].getGenericType());
            }
            return cls.getConstructor(types).newInstance(values);
        }
        throw new AssertionError(type);
    }

    private static ArtifactLimits limits(int objects, int elements, long strings, int depth, int rank) {
        return new ArtifactLimits(LIMITS.maxFileBytes(), objects, elements, LIMITS.maxStringBytes(), strings, depth, rank, LIMITS.stateLimits());
    }

    private static GraphNode node(int id, Operation operation, List<ValueId> inputs, List<ValueId> outputs) {
        return new GraphNode(new NodeId(id), new GraphOperation.Primitive(operation), inputs, outputs);
    }

    private static GraphValue value(int id, TensorDescriptor descriptor) { return new GraphValue(id(id), descriptor); }
    private static ValueId id(int id) { return new ValueId(id); }
    private static StatefulGraph stateful(Graph graph) {
        return new StatefulGraph(new CapturedGraph(graph, graph.outputs(), List.of()), new StateSchema(List.of()), List.of(), graph.outputs().size());
    }
    private static ModelProgram program(Graph graph) { return new ModelProgram(stateful(graph), Optional.empty(), Map.of()); }
    private static ModelProgram single(Operation operation, TensorDescriptor descriptor) {
        return program(new Graph(List.of(value(0, descriptor)), List.of(node(0, operation, List.of(), List.of(id(0)))), List.of(), List.of(id(0))));
    }
    private static Operation primitive(ModelProgram program) {
        return ((GraphOperation.Primitive) program.inference().graph().graph().nodes().getFirst().operation()).operation();
    }
    private static byte[] encode(ModelProgram program) throws IOException {
        var output = new ByteArrayOutputStream();
        ProgramCodec.write(output, program, LIMITS);
        return output.toByteArray();
    }
    private static ModelProgram roundTrip(ModelProgram program) throws IOException {
        byte[] bytes = encode(program);
        return ProgramCodec.read(new ByteArrayInputStream(bytes), LIMITS, bytes.length, ProgramCodec.version(program));
    }
    private static void assertDecodeFails(byte[] bytes) {
        assertThrows(IOException.class, () -> ProgramCodec.read(new ByteArrayInputStream(bytes), LIMITS, bytes.length));
    }
    private static void putInt(byte[] bytes, int offset, int value) { ByteBuffer.wrap(bytes).putInt(offset, value); }
    private static int find(byte[] bytes, byte[] pattern) {
        outer: for (int i = 0; i <= bytes.length - pattern.length; i++) {
            for (int j = 0; j < pattern.length; j++) if (bytes[i + j] != pattern[j]) continue outer;
            return i;
        }
        return -1;
    }
    private static final class BorrowedOutput extends ByteArrayOutputStream {
        boolean closed;
        @Override public void close() { closed = true; }
    }
    private static final class BorrowedInput extends ByteArrayInputStream {
        boolean closed;
        BorrowedInput(byte[] bytes) { super(bytes); }
        @Override public void close() { closed = true; }
    }
}
