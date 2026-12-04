package io.github.pho001.synaptik.nn.initialization;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGeneratorFactory;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class InitializersTest {
    @Test
    void zerosAndOnesCoverEveryLogicalDtypeAndCanonicalBooleanBytes() {
        for (DataType type : DataType.values()) {
            StateEntry entry = entry(type, Shape.of(3));
            assertArrayEquals(new byte[(int) entry.byteSize()], Initializers.zeros().initialize(entry, 71));
            ByteBuffer ones = nativeBytes(Initializers.ones().initialize(entry, 71));
            for (int index = 0; index < 3; index++) {
                switch (type) {
                    case FLOAT64 -> assertEquals(1, ones.getDouble());
                    case FLOAT32 -> assertEquals(1, ones.getFloat());
                    case BFLOAT16 -> assertEquals((short) 0x3f80, ones.getShort());
                    case FLOAT16 -> assertEquals((short) 0x3c00, ones.getShort());
                    case FLOAT8_E4M3 -> assertEquals((byte) 0x38, ones.get());
                    case FLOAT8_E5M2 -> assertEquals((byte) 0x3c, ones.get());
                    case INT32 -> assertEquals(1, ones.getInt());
                    case INT64 -> assertEquals(1, ones.getLong());
                    case BOOL -> assertEquals((byte) 1, ones.get());
                }
            }
            assertEquals(entry.descriptor(), Initializers.ones().initialize(Shape.of(3), type, 71).descriptor());
        }
    }

    @Test
    void constantsRoundDirectlyWithoutAnIntermediateFloatAndPreserveNegativeZero() {
        // Each value lies just above a low-format midpoint, but rounds to that midpoint in F32.
        assertConstantBits(DataType.FLOAT16, 1 + Math.scalb(1.0, -11) + Math.scalb(1.0, -30), 0x3c01);
        assertConstantBits(DataType.BFLOAT16, 1 + Math.scalb(1.0, -8) + Math.scalb(1.0, -30), 0x3f81);
        assertConstantBits(DataType.FLOAT8_E4M3, 1 + Math.scalb(1.0, -4) + Math.scalb(1.0, -30), 0x39);
        assertConstantBits(DataType.FLOAT8_E5M2, 1 + Math.scalb(1.0, -3) + Math.scalb(1.0, -30), 0x3d);
        for (DataType type : floatingTypes()) {
            byte[] bytes = Initializers.constant(-0.0).initialize(entry(type, Shape.scalar()), 0);
            assertEquals(1L << (type.bitWidth() - 1), rawBits(type, nativeBytes(bytes)));
        }
    }

    @Test
    void degenerateDistributionsAreSeedIndependentExactConstants() {
        for (Initializer initializer : List.of(Initializers.normal(-0.0, 0), Initializers.uniform(-0.0, -0.0))) {
            for (DataType type : floatingTypes()) {
                StateEntry entry = entry(type, Shape.of(4));
                assertArrayEquals(Initializers.constant(-0.0).initialize(entry, 0), initializer.initialize(entry, Long.MIN_VALUE));
                Tensor tensor = initializer.initialize(Shape.of(Long.MAX_VALUE), type, 17);
                assertInstanceOf(Operation.Full.class, tensor.provenance().orElseThrow().producer().operation());
                assertEquals(new TensorDescriptor(type, Shape.of(Long.MAX_VALUE)), tensor.descriptor());
            }
        }
    }

    @Test
    void glorotHostRetainsTheOriginalGeneratorArithmeticAndRounding() {
        for (DataType type : List.of(DataType.FLOAT64, DataType.FLOAT32, DataType.FLOAT16, DataType.BFLOAT16)) {
            for (long seed : new long[]{0, 42, Long.MIN_VALUE}) {
                StateEntry entry = entry(type, Shape.of(17));
                ByteBuffer expected = ByteBuffer.allocate((int) entry.byteSize()).order(ByteOrder.nativeOrder());
                var random = RandomGeneratorFactory.of("L64X128MixRandom").create(seed);
                double limit = Math.sqrt(6.0 / (7.0 + 11));
                for (int index = 0; index < 17; index++) {
                    double value = (random.nextDouble() * 2.0 - 1.0) * limit;
                    switch (type) {
                        case FLOAT64 -> expected.putDouble(value);
                        case FLOAT32 -> expected.putFloat((float) value);
                        case FLOAT16 -> expected.putShort(Float16Bits.fromFloat((float) value));
                        case BFLOAT16 -> expected.putShort(BFloat16Bits.fromFloat((float) value));
                        default -> throw new AssertionError(type);
                    }
                }
                assertArrayEquals(expected.array(), Initializers.glorotUniform(7, 11).initialize(entry, seed));
            }
        }
    }

    @Test
    void explicitFansControlGainEvenForScalarShapesAndSumsCannotOverflowLong() {
        long seed = 91;
        StateEntry scalar = entry(DataType.FLOAT64, Shape.scalar());
        double gaussian = RandomGeneratorFactory.of("L64X128MixRandom").create(seed).nextGaussian();
        double uniform = RandomGeneratorFactory.of("L64X128MixRandom").create(seed).nextDouble();
        assertEquals(gaussian * Math.sqrt(2.0 / 128), readDouble(Initializers.kaimingReluNormal(128), scalar, seed));
        assertEquals((uniform * 2 - 1) * Math.sqrt(6.0 / 128), readDouble(Initializers.kaimingReluUniform(128), scalar, seed));
        double fanSum = (double) Long.MAX_VALUE + Long.MAX_VALUE;
        assertEquals(gaussian * Math.sqrt(2.0 / fanSum),
                readDouble(Initializers.glorotNormal(Long.MAX_VALUE, Long.MAX_VALUE), scalar, seed));
        double value = readDouble(Initializers.glorotUniform(Long.MAX_VALUE, Long.MAX_VALUE), scalar, seed);
        assertEquals((uniform * 2 - 1) * Math.sqrt(6.0 / fanSum), value);
        assertTrue(Double.isFinite(value));
        assertNotEquals(0, value);
    }

    @Test
    void normalMeanAndScaleAndUniformBoundsHaveDeterministicNumericalMeaning() {
        long seed = 517;
        StateEntry entry = entry(DataType.FLOAT64, Shape.of(8));
        var random = RandomGeneratorFactory.of("L64X128MixRandom").create(seed);
        ByteBuffer normal = nativeBytes(Initializers.normal(2.5, 0.125).initialize(entry, seed));
        for (int index = 0; index < 8; index++) assertEquals(random.nextGaussian() * 0.125 + 2.5, normal.getDouble());
        random = RandomGeneratorFactory.of("L64X128MixRandom").create(seed);
        ByteBuffer uniform = nativeBytes(Initializers.uniform(-4, 7).initialize(entry, seed));
        for (int index = 0; index < 8; index++) assertEquals(random.nextDouble() * 11 - 4, uniform.getDouble());
        ByteBuffer wide = nativeBytes(Initializers.uniform(-Double.MAX_VALUE, Double.MAX_VALUE).initialize(entry, seed));
        while (wide.hasRemaining()) assertTrue(Double.isFinite(wide.getDouble()));
    }

    @Test
    void randomPoliciesSupportEveryFloatingFormatAndRejectNonfloatingEvenWhenEmpty() {
        for (Initializer initializer : randomPolicies()) {
            for (DataType type : DataType.values()) {
                StateEntry empty = entry(type, Shape.of(0, 3));
                if (type.isFloating()) {
                    assertArrayEquals(new byte[0], initializer.initialize(empty, 42));
                    StateEntry scalar = entry(type, Shape.scalar());
                    assertEquals(type.bitWidth() / 8, initializer.initialize(scalar, 42).length);
                    assertArrayEquals(initializer.initialize(scalar, 42), initializer.initialize(scalar, 42));
                } else {
                    assertThrows(IllegalArgumentException.class, () -> initializer.initialize(empty, 42));
                    assertThrows(IllegalArgumentException.class, () -> initializer.initialize(Shape.of(0), type, 42));
                }
            }
        }
        for (DataType type : List.of(DataType.INT32, DataType.INT64, DataType.BOOL)) {
            assertThrows(IllegalArgumentException.class,
                    () -> Initializers.constant(0).initialize(entry(type, Shape.of(0)), 42));
        }
    }

    @Test
    void scalingStaysInWorkingPrecisionUntilTheFinalCastDespiteAmbientAutocast() {
        Shape shape = Shape.ofDimensions(new DynamicDimension("batch"));
        Autocast.to(DataType.FLOAT16).run(() -> {
            for (DataType type : floatingTypes()) {
                DataType working = type == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
                for (Initializer initializer : randomPolicies()) {
                    Tensor result = Tensor.initialized(shape, type, initializer, 42L);
                    assertEquals(new TensorDescriptor(type, shape), result.descriptor());
                    List<Tensor> values = new ArrayList<>();
                    collect(result, values);
                    assertTrue(values.stream().anyMatch(value -> value.provenance().map(provenance ->
                            provenance.producer().operation() instanceof StructuredOperation.RandomNormal
                                    || provenance.producer().operation() instanceof StructuredOperation.RandomUniform).orElse(false)));
                    for (Tensor value : values) {
                        if (value != result && value.descriptor().dataType().isFloating()) {
                            assertEquals(working, value.descriptor().dataType());
                        }
                    }
                }
            }
        });
    }

    @Test
    void wideFloatUniformDoesNotCreateAnInfiniteScale() {
        Tensor value = Initializers.uniform(-Float.MAX_VALUE, Float.MAX_VALUE)
                .initialize(Shape.scalar(), DataType.FLOAT32, 42);
        List<Tensor> values = new ArrayList<>();
        collect(value, values);
        for (Tensor node : values) {
            Operation operation = node.provenance().orElseThrow().producer().operation();
            if (operation instanceof ElementwiseOperation.ScalarMul multiply) {
                assertTrue(Float.isFinite(multiply.value().float32Value()));
            }
        }
    }

    @Test
    void invalidParametersFailBeforeAnyDescriptorOrSamplingIsNeeded() {
        for (double invalid : new double[]{Double.NaN, Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> Initializers.constant(invalid));
            assertThrows(IllegalArgumentException.class, () -> Initializers.normal(invalid, 1));
            assertThrows(IllegalArgumentException.class, () -> Initializers.normal(0, invalid));
            assertThrows(IllegalArgumentException.class, () -> Initializers.uniform(invalid, 1));
            assertThrows(IllegalArgumentException.class, () -> Initializers.uniform(0, invalid));
        }
        assertThrows(IllegalArgumentException.class, () -> Initializers.normal(0, -1));
        assertThrows(IllegalArgumentException.class, () -> Initializers.uniform(2, 1));
        for (long invalid : new long[]{0, -1, Long.MIN_VALUE}) {
            assertThrows(IllegalArgumentException.class, () -> Initializers.glorotUniform(invalid, 1));
            assertThrows(IllegalArgumentException.class, () -> Initializers.glorotUniform(1, invalid));
            assertThrows(IllegalArgumentException.class, () -> Initializers.glorotNormal(invalid, 1));
            assertThrows(IllegalArgumentException.class, () -> Initializers.glorotNormal(1, invalid));
            assertThrows(IllegalArgumentException.class, () -> Initializers.kaimingReluNormal(invalid));
            assertThrows(IllegalArgumentException.class, () -> Initializers.kaimingReluUniform(invalid));
        }
    }

    @Test
    void rngRetainsExactSignedKeyAndZeroCounterAndChecksItsDescriptor() {
        byte[] bytes = Initializers.rng().initialize(entry(DataType.INT64, Shape.of(2)), Long.MIN_VALUE);
        ByteBuffer buffer = nativeBytes(bytes);
        assertEquals(Long.MIN_VALUE, buffer.getLong());
        assertEquals(0, buffer.getLong());
        assertThrows(IllegalArgumentException.class, () -> Initializers.rng().initialize(entry(DataType.FLOAT64, Shape.of(2)), 0));
        assertThrows(IllegalArgumentException.class, () -> Initializers.rng().initialize(entry(DataType.INT64, Shape.of(1, 2)), 0));
    }

    private static void assertConstantBits(DataType type, double value, long expected) {
        Initializer initializer = Initializers.constant(value);
        assertEquals(expected, rawBits(type, nativeBytes(initializer.initialize(entry(type, Shape.scalar()), 0))));
        Operation.Full full = assertInstanceOf(Operation.Full.class,
                initializer.initialize(Shape.scalar(), type, 0).provenance().orElseThrow().producer().operation());
        ScalarValue scalar = full.value();
        long actual = switch (type) {
            case FLOAT16 -> Short.toUnsignedLong(scalar.float16Bits());
            case BFLOAT16 -> Short.toUnsignedLong(scalar.bfloat16Bits());
            case FLOAT8_E4M3 -> Byte.toUnsignedLong(scalar.float8E4m3Bits());
            case FLOAT8_E5M2 -> Byte.toUnsignedLong(scalar.float8E5m2Bits());
            default -> throw new AssertionError(type);
        };
        assertEquals(expected, actual);
    }

    private static long rawBits(DataType type, ByteBuffer bytes) {
        return switch (type.bitWidth()) {
            case 64 -> bytes.getLong();
            case 32 -> Integer.toUnsignedLong(bytes.getInt());
            case 16 -> Short.toUnsignedLong(bytes.getShort());
            case 8 -> Byte.toUnsignedLong(bytes.get());
            default -> throw new AssertionError(type);
        };
    }

    private static void collect(Tensor value, List<Tensor> values) {
        if (values.contains(value)) return;
        values.add(value);
        value.provenance().ifPresent(provenance -> provenance.producer().inputs().forEach(input -> collect(input, values)));
    }

    private static double readDouble(Initializer initializer, StateEntry entry, long seed) {
        return nativeBytes(initializer.initialize(entry, seed)).getDouble();
    }

    private static ByteBuffer nativeBytes(byte[] bytes) {
        return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
    }

    private static StateEntry entry(DataType type, Shape shape) {
        return new StateEntry("weight", StateRole.PARAMETER, new TensorDescriptor(type, shape));
    }

    private static List<DataType> floatingTypes() {
        return List.of(DataType.FLOAT64, DataType.FLOAT32, DataType.FLOAT16, DataType.BFLOAT16,
                DataType.FLOAT8_E4M3, DataType.FLOAT8_E5M2);
    }

    private static List<Initializer> randomPolicies() {
        return List.of(Initializers.normal(0.25, 0.5), Initializers.uniform(-2, 3),
                Initializers.glorotUniform(7, 11), Initializers.glorotNormal(7, 11),
                Initializers.kaimingReluNormal(128), Initializers.kaimingReluUniform(128));
    }
}
