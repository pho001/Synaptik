package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Objects;
import java.util.Optional;

/**
 * Logical element type and shape, without element storage.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
 * @param dataType scalar carrier used by the tensor ABI
 * @param shape logical shape, possibly with symbolic extents or unknown rank
 * @param narrowInteger optional narrow logical format, carried in canonical INT32 lanes
 * @param encodedDataType optional logical format carried by ordinary integer ABI lanes
 */
public record TensorDescriptor(DataType dataType, Shape shape, Optional<NarrowInteger> narrowInteger,
                               Optional<EncodedDataType> encodedDataType) {
    /**
     * Describes a tensor without allocating element storage.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
     *
     * @param dataType scalar carrier type
     * @param shape logical axis extents
     * @param narrowInteger optional logical format carried by INT32
     * @param encodedDataType optional encoded logical format
     * @throws NullPointerException if a component is null
     * @throws IllegalArgumentException if the logical format and physical carrier are incompatible
     */
    public TensorDescriptor {
        Objects.requireNonNull(dataType, "dataType");
        Objects.requireNonNull(shape, "shape");
        Objects.requireNonNull(narrowInteger, "narrowInteger");
        if (narrowInteger.isPresent() && dataType != DataType.INT32)
            throw new IllegalArgumentException("Narrow integer formats require an INT32 carrier");
        Objects.requireNonNull(encodedDataType, "encodedDataType");
        if (encodedDataType.isPresent() && (narrowInteger.isPresent() || dataType != encodedDataType.orElseThrow().carrier()))
            throw new IllegalArgumentException("Encoded format requires its own carrier and no narrow integer format");
    }

    /** Describes an ordinary or narrow integer tensor. */
    public TensorDescriptor(DataType dataType, Shape shape, Optional<NarrowInteger> narrowInteger) {
        this(dataType, shape, narrowInteger, Optional.empty());
    }

    /** Describes a tensor with an encoded logical element format. */
    public TensorDescriptor(EncodedDataType format, Shape shape) {
        this(format.carrier(), shape, Optional.empty(), Optional.of(format));
    }

    /** Whether these lanes have a logical format other than their ABI carrier. */
    public boolean hasLogicalFormat() {
        return narrowInteger.isPresent() || encodedDataType.isPresent();
    }

    /** Whether both descriptors have the same carrier and logical format. */
    public boolean hasSameElementType(TensorDescriptor other) {
        return dataType == other.dataType && narrowInteger.equals(other.narrowInteger)
                && encodedDataType.equals(other.encodedDataType);
    }

    /** {@return the logical element width, excluding any carrier extension bits} */
    public int logicalBitWidth() {
        if (encodedDataType.isPresent()) return encodedDataType.orElseThrow().bitWidth();
        return narrowInteger.isPresent() ? narrowInteger.orElseThrow().bitWidth() : dataType.bitWidth();
    }

    /**
     * Describes an ordinary tensor without a narrow format.
     * @param dataType scalar representation
     * @param shape logical axis extents
     */
    public TensorDescriptor(DataType dataType, Shape shape) {
        this(dataType, shape, Optional.empty());
    }

    /**
     * Describes a narrow integer tensor with canonical INT32 storage lanes.
     * @param format logical integer format
     * @param shape logical axis extents
     */
    public TensorDescriptor(NarrowInteger format, Shape shape) {
        this(DataType.INT32, shape, Optional.of(format));
    }

    /**
     * Returns this element type with a different shape, preserving any logical format.
     * @param shape new logical axis extents
     * @return the descriptor with the requested shape
     */
    public TensorDescriptor withShape(Shape shape) {
        return shape == this.shape ? this : new TensorDescriptor(dataType, shape, narrowInteger, encodedDataType);
    }

    /**
     * Checks the native byte representation of complete carrier lanes, without interpreting floating
     * bits or checking the number of lanes against the tensor shape.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="uploadNamedState"}
     * @param lanes borrowed native-order carrier bytes
     * @throws IllegalArgumentException if the payload contains a partial or noncanonical lane
     */
    public void requireCanonicalLanes(byte[] lanes) {
        if (dataType == DataType.BOOL || narrowInteger.isPresent()
                || encodedDataType.isPresent() && encodedDataType.orElseThrow() != EncodedDataType.UINT64) {
            requireCanonicalLanes(MemorySegment.ofArray(lanes));
        } else {
            requireWholeLanes(lanes.length);
        }
    }

    /**
     * Checks native-order lanes, including 0/1 for BOOL, the declared range for narrow
     * integers, and the code width for encoded types. The caller checks the extent.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="uploadNamedState"}
     * @param lanes borrowed native-order carrier bytes
     * @throws IllegalArgumentException if the payload contains a partial or noncanonical lane
     */
    public void requireCanonicalLanes(MemorySegment lanes) {
        long size = lanes.byteSize();
        requireWholeLanes(size);
        var narrow = narrowInteger.orElse(null);
        if (narrow != null) {
            int min = narrow.minValue(), max = narrow.maxValue();
            for (long offset = 0; offset < size; offset += Integer.BYTES) {
                int value = lanes.get(ValueLayout.JAVA_INT_UNALIGNED, offset);
                if (value < min || value > max) throw new IllegalArgumentException("Noncanonical " + narrow + " lane");
            }
        } else if (dataType == DataType.BOOL) {
            for (long offset = 0; offset < size; offset++) {
                byte value = lanes.get(ValueLayout.JAVA_BYTE, offset);
                if (value != 0 && value != 1) throw new IllegalArgumentException("Noncanonical BOOL byte (expected 0 or 1)");
            }
        } else {
            var encoded = encodedDataType.orElse(null);
            if (encoded != null && encoded != EncodedDataType.UINT64
                    && !encoded.hasCanonicalLanes(lanes, ByteOrder.nativeOrder()))
                throw new IllegalArgumentException("Noncanonical " + encoded + " lane");
        }
    }

    private void requireWholeLanes(long bytes) {
        if (bytes % (dataType.bitWidth() / Byte.SIZE) != 0)
            throw new IllegalArgumentException("Partial " + dataType + " carrier lane");
    }

    @Override public final String toString() {
        return "TensorDescriptor[dataType=" + (encodedDataType.isPresent() ? encodedDataType.orElseThrow()
                : narrowInteger.isPresent() ? narrowInteger.orElseThrow() : dataType)
                + ", shape=" + shape + "]";
    }
}
