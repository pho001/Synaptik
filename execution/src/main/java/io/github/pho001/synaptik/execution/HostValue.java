package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Objects;

/**
 * Detached immutable dense native-order bytes and their concrete logical type.
 * Each value is limited to Integer.MAX_VALUE - 8 bytes; large device transfers remain available
 * through the low-level runtime. Factories own their bytes and retain no arena, tensor or stream.
 *
 * <p>Primitive-array factories preserve exact matching carrier bits. Nested short arrays mean raw BF16 bits, while byte arrays mean BOOL truth values; explicit raw BOOL imports instead require canonical 0/1 bytes. Seeded host distributions are independent of graph RNG. Accessors never implicitly cast, and stacking prepends a sample-count axis by copying equal-descriptor samples.</p>
 * Narrow integer formats use native-order INT32 lanes containing values in the logical format's range.
 * Encoded unsigned and low floating formats use their descriptor's integer carrier; typed array access reads
 * those raw carrier lanes without interpreting the logical format.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public final class HostValue implements Value {
    private static final int MAX_ARRAY_LENGTH = Integer.MAX_VALUE - 8;
    private final TensorDescriptor descriptor;
    private final byte[] bytes;

    private HostValue(TensorDescriptor descriptor, byte[] bytes) {
        this(descriptor, bytes, true);
        var narrow = descriptor.narrowInteger().orElse(null);
        if (narrow != null) {
            var lanes = MemorySegment.ofArray(bytes);
            int min = narrow.minValue(), max = narrow.maxValue();
            for (int offset = 0; offset < bytes.length; offset += Integer.BYTES) {
                int lane = lanes.get(ValueLayout.JAVA_INT_UNALIGNED, offset);
                if (lane < min || lane > max)
                    throw new IllegalArgumentException("HostValue requires canonical " + narrow + " lanes");
            }
        }
        var encoded = descriptor.encodedDataType().orElse(null);
        if (encoded != null && encoded.bitWidth() != Long.SIZE
                && !encoded.hasCanonicalLanes(MemorySegment.ofArray(bytes), ByteOrder.nativeOrder()))
            throw new IllegalArgumentException("HostValue requires canonical " + encoded + " lanes");
    }

    private HostValue(TensorDescriptor descriptor, byte[] bytes, boolean validateBooleans) {
        this.descriptor = descriptor;
        if (validateBooleans && descriptor.dataType() == DataType.BOOL) {
            for (byte value : bytes) {
                if (value != 0 && value != 1) {
                    throw new IllegalArgumentException("HostValue requires canonical BOOL bytes (0 or 1)");
                }
            }
        }
        this.bytes = bytes;
    }

    /**
     * Copies exact dense native-order bytes into independent immutable storage; descriptor byte size and canonical lane encoding are validated.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @param descriptor concrete logical dtype/shape declaration; dense storage must have exactly its required byte count
     * @param source exact dense native-order lane bytes copied into independent owned storage; logical lanes must be canonical
     * @return an immutable independent copy with the exact supplied descriptor and lane bits
     */
    public static HostValue copyOf(TensorDescriptor descriptor, byte[] source) {
        Objects.requireNonNull(source, "source");
        validateLength(descriptor, source.length);
        return new HostValue(descriptor, source.clone());
    }

    /**
     * Copies exact dense native-order bytes into independent immutable storage; descriptor byte size and canonical lane encoding are validated.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @param descriptor concrete logical dtype/shape declaration; dense storage must have exactly its required byte count
     * @param source readable exact-size dense native-order lane segment copied without retaining its arena
     * @return an immutable independent copy with the exact supplied descriptor and lane bits
     */
    public static HostValue copyOf(TensorDescriptor descriptor, MemorySegment source) {
        Objects.requireNonNull(source, "source");
        validateLength(descriptor, source.byteSize());
        return new HostValue(descriptor, source.toArray(ValueLayout.JAVA_BYTE));
    }

    /**
     * Reads exactly one value into owned storage, changing only lane byte order, never dtype.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @param descriptor concrete logical dtype/shape declaration; dense storage must have exactly its required byte count
     * @param source borrowed readable stream consumed for exactly one descriptor-sized value, not closed by this factory
     * @param order byte order of encoded source lanes; conversion only swaps bytes within each lane, never casts dtype
     * @return an independent value containing the requested lanes in native byte order
     * @throws java.io.IOException if the stream ends early, cannot be read, or contains noncanonical lanes
     */
    public static HostValue readFrom(TensorDescriptor descriptor, InputStream source, ByteOrder order)
            throws IOException {
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(order, "order");
        byte[] bytes = new byte[byteLength(descriptor)];
        if (source.readNBytes(bytes, 0, bytes.length) != bytes.length) throw new EOFException("Truncated host value");
        int width = descriptor.dataType().bitWidth() / Byte.SIZE;
        if (order != ByteOrder.nativeOrder() && width > 1) {
            for (int offset = 0; offset < bytes.length; offset += width) {
                for (int left = offset, right = offset + width - 1; left < right; left++, right--) {
                    byte swap = bytes[left];
                    bytes[left] = bytes[right];
                    bytes[right] = swap;
                }
            }
        }
        try {
            return new HostValue(descriptor, bytes);
        } catch (IllegalArgumentException invalidEncoding) {
            throw new IOException("Invalid host value encoding", invalidEncoding);
        }
    }

    /**
     * Copies exact F32 lanes, preserving their raw bits without numeric conversion.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @param shape fully concrete row-major logical shape whose lane count must match the supplied/generated values
     * @param values exact row-major primitive lanes whose count must equal the shape element count; the source array is not retained
     * @return an immutable F32 value with the supplied concrete shape and exact carrier lanes
     */
    public static HostValue floats(Shape shape, float... values) {
        Objects.requireNonNull(values, "values");
        return copyOf(new TensorDescriptor(DataType.FLOAT32, shape), MemorySegment.ofArray(values));
    }

    /**
     * Copies exact F64 lanes, preserving their raw bits without numeric conversion.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @param shape fully concrete row-major logical shape whose lane count must match the supplied/generated values
     * @param values exact row-major primitive lanes whose count must equal the shape element count; the source array is not retained
     * @return an immutable F64 value with the supplied concrete shape and exact carrier lanes
     */
    public static HostValue doubles(Shape shape, double... values) {
        Objects.requireNonNull(values, "values");
        return copyOf(new TensorDescriptor(DataType.FLOAT64, shape), MemorySegment.ofArray(values));
    }

    /**
     * Copies exact signed INT32 lanes without routing values through a floating type.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @param shape fully concrete row-major logical shape whose lane count must match the supplied/generated values
     * @param values exact row-major primitive lanes whose count must equal the shape element count; the source array is not retained
     * @return an immutable I32 value with the supplied concrete shape and exact carrier lanes
     */
    public static HostValue ints(Shape shape, int... values) {
        Objects.requireNonNull(values, "values");
        return copyOf(new TensorDescriptor(DataType.INT32, shape), MemorySegment.ofArray(values));
    }

    /**
     * Copies exact signed INT64 lanes, including values outside double's exact integer range.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @param shape fully concrete row-major logical shape whose lane count must match the supplied/generated values
     * @param values exact row-major primitive lanes whose count must equal the shape element count; the source array is not retained
     * @return an immutable I64 value with the supplied concrete shape and exact carrier lanes
     */
    public static HostValue longs(Shape shape, long... values) {
        Objects.requireNonNull(values, "values");
        return copyOf(new TensorDescriptor(DataType.INT64, shape), MemorySegment.ofArray(values));
    }

    /**
     * Copies a rectangular primitive array in row-major order, inferring its leaf type.
     * Double, float, int and long map to F64, F32, INT32 and INT64; matching the original
     * tensor import convention, short contains raw BFLOAT16 bits and byte contains BOOL
     * truth values (any nonzero byte becomes one). Boolean arrays also infer BOOL.
     * Rank-one arrays are accepted. Boxed, Object, char, null-child and ragged arrays reject.
     * Empty axes are valid; dimensions not observable after an empty axis are zero.
     * No source array is retained.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @param source rectangular primitive source array; short carries raw BF16 bits, byte/boolean BOOL, and boxed/ragged/null-child arrays reject
     * @return an immutable rectangular row-major import with inferred or explicitly converted logical dtype
     */
    public static HostValue fromNestedArray(Object source) {
        return NestedHostArrays.create(null, source);
    }

    /**
     * Imports the same primitive carriers as {@link #fromNestedArray(Object)}, then converts
     * each exact leaf value to {@code dataType} using {@link
     * io.github.pho001.synaptik.tensor.dtype.CastValueConversions} rules. In particular short
     * still means raw BFLOAT16, byte still means BOOL, and long never passes through double
     * for integral conversion. Integer narrowing retains low bits; floating-to-integer
     * conversion truncates and saturates. Structure and output size validate before allocation.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @param dataType destination logical dtype; conversion is explicit and supported-type restrictions remain factory-specific
     * @param source rectangular primitive source array; short carries raw BF16 bits, byte/boolean BOOL, and boxed/ragged/null-child arrays reject
     * @return an immutable rectangular row-major import with inferred or explicitly converted logical dtype
     */
    public static HostValue fromNestedArray(DataType dataType, Object source) {
        Objects.requireNonNull(dataType, "dataType");
        return NestedHostArrays.create(dataType, source);
    }

    /**
     * Creates an exact end-exclusive signed-long grid, converting each value to the requested
     * integral or floating type. INT32 rejects emitted values outside its domain; BOOL rejects.
     * Step must be nonzero and point toward a distinct end. Count arithmetic cannot wrap,
     * including for Long.MIN_VALUE steps and ranges crossing zero. Output is rank one.
     * Floating conversion follows the explicit nested-import conversion rules.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @param dataType destination logical dtype; conversion is explicit and supported-type restrictions remain factory-specific
     * @param start inclusive first grid coordinate; its exact carrier is retained until the documented dtype conversion
     * @param end exclusive grid bound; must differ from start and agree with the nonzero step direction
     * @param step finite nonzero correctly directed grid increment; integral overloads keep exact signed-long count arithmetic
     * @return a detached rank-one end-exclusive grid in the requested logical dtype
     */
    public static HostValue range(DataType dataType, long start, long end, long step) {
        return HostFactories.range(dataType, start, end, step);
    }

    /**
     * Creates a floating-only, end-exclusive grid from finite bounds and a finite nonzero step.
     * Step must point toward a distinct end. The mathematical grid determines the checked
     * count. The first sample preserves start (including signed zero); later samples use
     * {@code Math.fma(index, step, start)}. Rounded endpoints are excluded before dtype
     * conversion; narrowing may subsequently round a sample to the end.
     * Equal bounds, wrong direction and oversized grids reject, as for the integer overload.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @param dataType destination logical dtype; conversion is explicit and supported-type restrictions remain factory-specific
     * @param start inclusive first grid coordinate; its exact carrier is retained until the documented dtype conversion
     * @param end exclusive grid bound; must differ from start and agree with the nonzero step direction
     * @param step finite nonzero correctly directed grid increment; integral overloads keep exact signed-long count arithmetic
     * @return a detached rank-one end-exclusive grid in the requested logical dtype
     */
    public static HostValue range(DataType dataType, double start, double end, double step) {
        return HostFactories.range(dataType, start, end, step);
    }

    /**
     * Samples any floating dtype with a fresh {@link java.util.Random#Random(long) Random(seed)}
     * (the specified 48-bit linear-congruential generator and cached polar Box-Muller Gaussian).
     * Each row-major element calls nextGaussian once and evaluates {@code mean + draw * std}
     * without fusion. Mean must be finite; std finite and nonnegative, including either zero.
     * F64 stores directly; F32 narrows once; BF16 follows the reference F64-to-F32-to-BF16
     * rounding; F16/FP8 round directly from F64. Overflow and underflow are retained.
     * Shapes must be concrete and fit this class's byte ceiling; scalar and empty are valid.
     * Identical arguments repeat on the same JDK; graph RNG bit compatibility is not promised.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="seededHostFactories"}
     * @param dataType destination logical dtype; conversion is explicit and supported-type restrictions remain factory-specific
     * @param shape fully concrete row-major logical shape whose lane count must match the supplied/generated values
     * @param seed explicit reproducibility seed; host factories use a fresh java.util.Random and do not share graph RNG state
     * @param mean finite location parameter of the host Gaussian distribution
     * @param std finite nonnegative Gaussian standard deviation, including zero
     * @return detached seeded Gaussian samples in the requested floating dtype and shape
     */
    public static HostValue randomNormal(DataType dataType, Shape shape, long seed, double mean, double std) {
        return HostFactories.randomNormal(dataType, shape, seed, mean, std);
    }

    /**
     * Samples floating values using a fresh {@code java.util.Random(seed)}, calling
     * {@code nextDouble(min, max)} once per row-major element. Bounds must be finite and
     * strictly ordered; equal bounds reject even for empty output. Binary64 samples lie in
     * [min,max); low-type rounding is as in {@link #randomNormal} and may reach the rounded
     * upper bound. Shape and seeded reproducibility rules are those of randomNormal.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="seededHostFactories"}
     * @param dataType destination logical dtype; conversion is explicit and supported-type restrictions remain factory-specific
     * @param shape fully concrete row-major logical shape whose lane count must match the supplied/generated values
     * @param seed explicit reproducibility seed; host factories use a fresh java.util.Random and do not share graph RNG state
     * @param min inclusive lower sampling bound, strictly below max
     * @param max exclusive upper bound or requested preview limit, as defined by this overload
     * @return detached seeded uniform samples in the requested floating dtype and shape
     */
    public static HostValue randomUniform(DataType dataType, Shape shape, long seed, double min, double max) {
        return HostFactories.randomUniform(dataType, shape, seed, min, max);
    }

    /**
     * Samples INT32 or INT64 exactly in [min,max) using a fresh {@code java.util.Random(seed)}
     * and one bounded nextInt or nextLong call per row-major element, respectively. Bounds
     * must be strictly ordered and both fit the selected signed carrier, including the
     * exclusive upper bound (so its maximum cannot be emitted). No floating conversion is
     * involved. Shape and seeded reproducibility rules are those of {@link #randomNormal}.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="seededHostFactories"}
     * @param dataType destination logical dtype; conversion is explicit and supported-type restrictions remain factory-specific
     * @param shape fully concrete row-major logical shape whose lane count must match the supplied/generated values
     * @param seed explicit reproducibility seed; host factories use a fresh java.util.Random and do not share graph RNG state
     * @param min inclusive lower sampling bound, strictly below max
     * @param max exclusive upper bound or requested preview limit, as defined by this overload
     * @return detached exact signed integer samples in the requested dtype and shape
     */
    public static HostValue randomInt(DataType dataType, Shape shape, long seed, long min, long max) {
        return HostFactories.randomInt(dataType, shape, seed, min, max);
    }

    /**
     * Samples typed zero/one in any dtype, including canonical BOOL. Probability must be
     * finite in [0,1]. A fresh {@code java.util.Random(seed)} calls nextDouble once per
     * row-major element, including at probability zero or one; success means draw &lt; probability.
     * Shape and seeded reproducibility rules are those of {@link #randomNormal}.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="seededHostFactories"}
     * @param dataType destination logical dtype; conversion is explicit and supported-type restrictions remain factory-specific
     * @param shape fully concrete row-major logical shape whose lane count must match the supplied/generated values
     * @param seed explicit reproducibility seed; host factories use a fresh java.util.Random and do not share graph RNG state
     * @param probability finite Bernoulli success probability in [0, 1]; each lane still consumes a draw at either endpoint
     * @return detached seeded typed zero/one samples in the requested dtype and shape
     */
    public static HostValue randomBernoulli(DataType dataType, Shape shape, long seed, double probability) {
        return HostFactories.randomBernoulli(dataType, shape, seed, probability);
    }

    /**
     * Prepends a batch axis and copies equal-shaped, equal-typed samples without conversion.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @param values nonempty immutable host samples with identical logical dtype and shape, copied with a leading batch axis
     * @return a copied dense value with the leading sample-count batch dimension
     */
    public static HostValue stack(List<HostValue> values) {
        return stackTensors(values);
    }

    static HostValue stackTensors(List<? extends Value> values) {
        Objects.requireNonNull(values, "values");
        if (values.isEmpty()) throw new IllegalArgumentException("Cannot stack an empty sample list");
        var sample = ((HostValue) values.getFirst()).descriptor();
        var dimensions = new Dimension[sample.shape().rank() + 1];
        dimensions[0] = new StaticDimension(values.size());
        for (int axis = 0; axis < sample.shape().rank(); axis++) dimensions[axis + 1] = sample.shape().dimension(axis);
        return stackTensors(sample.withShape(Shape.ofDimensions(dimensions)), values);
    }

    /**
     * Uses a cached batch descriptor, avoiding shape allocation during repeated collation.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @param descriptor concrete logical dtype/shape declaration; dense storage must have exactly its required byte count
     * @param values nonempty immutable host samples with identical logical dtype and shape, copied with a leading batch axis
     * @return a copied dense value with the leading sample-count batch dimension
     */
    public static HostValue stack(TensorDescriptor descriptor, List<HostValue> values) {
        return stackTensors(descriptor, values);
    }

    private static HostValue stackTensors(TensorDescriptor descriptor, List<? extends Value> values) {
        Objects.requireNonNull(values, "values");
        if (values.isEmpty()) throw new IllegalArgumentException("Cannot stack an empty sample list");
        int length = byteLength(descriptor);
        var sample = ((HostValue) values.getFirst()).descriptor();
        if (!descriptor.hasSameElementType(sample)
                || descriptor.shape().rank() != sample.shape().rank() + 1
                || ((StaticDimension) descriptor.shape().dimension(0)).size() != values.size()) {
            throw new IllegalArgumentException("Stack descriptor must prepend the sample count");
        }
        for (int axis = 0; axis < sample.shape().rank(); axis++) {
            if (!descriptor.shape().dimension(axis + 1).equals(sample.shape().dimension(axis))) {
                throw new IllegalArgumentException("Stack descriptor differs from the sample shape");
            }
        }
        for (var value : values) {
            if (!sample.equals(((HostValue) value).descriptor)) throw new IllegalArgumentException("Stack samples must have identical descriptors");
        }
        byte[] bytes = new byte[length];
        int offset = 0;
        for (var item : values) {
            var value = (HostValue) item;
            System.arraycopy(value.bytes, 0, bytes, offset, value.bytes.length);
            offset += value.bytes.length;
        }
        return new HostValue(descriptor, bytes, false); // Immutable inputs already contain canonical lanes.
    }

    /**
     * Returns the immutable original logical dtype and shape, independently of any source or runtime lifetime.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @return the immutable original logical dtype and shape
     */
    public TensorDescriptor descriptor() { return descriptor; }

    @Override public ValueType.Tensor type() { return new ValueType.Tensor(descriptor); }

    /**
     * Read-only native-order bytes, accessible independently of any runtime or source arena.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @return a read-only native-order segment backed by this immutable value's owned storage
     */
    public MemorySegment data() { return MemorySegment.ofArray(bytes).asReadOnly(); }

    /**
     * Returns an independent byte copy of the exact native-order dense encoding.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @return a fresh array preserving the exact native-order dense encoding
     */
    public byte[] toByteArray() { return bytes.clone(); }

    /**
     * Returns a new array; rejects every logical type other than F32.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @return a fresh F32 lane array
     */
    public float[] toFloatArray() {
        requireType(DataType.FLOAT32);
        return data().toArray(ValueLayout.JAVA_FLOAT_UNALIGNED);
    }

    /**
     * Returns a new array; rejects every logical type other than F64.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @return a fresh F64 lane array
     */
    public double[] toDoubleArray() {
        requireType(DataType.FLOAT64);
        return data().toArray(ValueLayout.JAVA_DOUBLE_UNALIGNED);
    }

    /**
     * Copies exact INT32 carrier lanes, including those of narrow integer values, into a fresh array.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @return a fresh I32 lane array
     */
    public int[] toIntArray() {
        requireType(DataType.INT32);
        return data().toArray(ValueLayout.JAVA_INT_UNALIGNED);
    }

    /**
     * Copies exact I64 lanes into a fresh array; other logical dtypes reject rather than convert.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="hostValues"}
     * @return a fresh I64 lane array
     */
    public long[] toLongArray() {
        requireType(DataType.INT64);
        return data().toArray(ValueLayout.JAVA_LONG_UNALIGNED);
    }

    // The caller transfers exclusive ownership of a privately generated or downloaded array.
    static HostValue adopt(TensorDescriptor descriptor, byte[] bytes) {
        Objects.requireNonNull(bytes, "bytes");
        validateLength(descriptor, bytes.length);
        return new HostValue(descriptor, bytes, true); // Generated/device narrow lanes are already canonical.
    }

    // Only for storage copied from canonical lanes or generated in this package.
    static HostValue adoptCanonical(TensorDescriptor descriptor, byte[] bytes) {
        validateLength(descriptor, bytes.length);
        return new HostValue(descriptor, bytes, false);
    }

    HostValue reshape(Shape shape) {
        return descriptor.shape().equals(shape) ? this : adoptCanonical(descriptor.withShape(shape), bytes);
    }

    /** Reuses immutable bytes; the caller must establish that their target lane encoding is canonical. */
    HostValue reinterpret(TensorDescriptor target) {
        return descriptor.equals(target) ? this : adoptCanonical(target, bytes);
    }

    void copyBytes(int offset, byte[] destination, int target, int length) {
        System.arraycopy(bytes, offset, destination, target, length);
    }

    private static void validateLength(TensorDescriptor descriptor, long length) {
        int expected = byteLength(descriptor);
        if (length != expected) {
            throw new IllegalArgumentException("Expected " + expected + " host bytes, got " + length);
        }
    }

    static int byteLength(TensorDescriptor descriptor) {
        Objects.requireNonNull(descriptor, "descriptor");
        if (!descriptor.shape().isFullyStatic()) {
            throw new IllegalArgumentException("HostValue requires a concrete static shape");
        }
        long expected = Math.multiplyExact(descriptor.shape().elementCount(), descriptor.dataType().bitWidth() / 8);
        if (expected > MAX_ARRAY_LENGTH) {
            throw new IllegalArgumentException("HostValue exceeds the Java byte-array ceiling; use runtime device transfers");
        }
        return (int) expected;
    }

    private void requireType(DataType expected) {
        if (descriptor.dataType() != expected) {
            throw new IllegalArgumentException("Expected " + expected + ", got " + descriptor.dataType());
        }
    }
}
