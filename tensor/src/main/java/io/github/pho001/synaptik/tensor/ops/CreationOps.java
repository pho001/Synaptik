package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.initialization.TensorInitializer;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.List;
import java.util.Objects;

/**
 * Constructs lazy exact constants without allocating element storage.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIota"}
 */
public final class CreationOps {
    private CreationOps() {
    }

    /**
     * Creates integer axis coordinates: each element equals its coordinate on the selected axis. No element storage is allocated by this factory.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIota"}
     * @param shape requested output shape
     * @param axis selected axis; negative values count from the end
     * @param dataType coordinate dtype, restricted to INT32 or INT64
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor iota(Shape shape, int axis, DataType dataType) {
        return new TensorProducer(new IndexOperation.Iota(shape, axis, dataType), List.of()).output(0);
    }

    /**
     * Invokes a symbolic initialization recipe and verifies that its returned descriptor exactly matches the requested shape and dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opInitialized"}
     * @param shape requested output shape
     * @param dataType requested output dtype
     * @param initializer recipe producing a non-null tensor with exactly the requested descriptor
     * @param seed explicit deterministic initialization seed
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor initialized(Shape shape, DataType dataType, TensorInitializer initializer, long seed) {
        TensorDescriptor expected = new TensorDescriptor(dataType, shape);
        Tensor result = Objects.requireNonNull(
                Objects.requireNonNull(initializer, "initializer").initialize(shape, dataType, seed),
                "initialized tensor");
        if (!expected.equals(result.descriptor())) {
            throw new IllegalArgumentException(
                    "Initializer result descriptor must be " + expected + ", got " + result.descriptor());
        }
        return result;
    }

    /**
     * Creates a symbolic tensor filled with an exact scalar, without allocating element storage.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFull"}
     * @see Tensor
     * @param shape non-null result shape
     * @param value non-null scalar determining the result's data type and exact value
     * @return a fresh tensor with a Full producer and no inputs
     * @throws NullPointerException if shape or value is null
     */
    public static Tensor full(Shape shape, ScalarValue value) {
        return new TensorProducer(new Operation.Full(shape, value), List.of()).output(0);
    }

    /**
     * Creates a symbolic rank-zero constant.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScalar"}
     * @see Tensor
     * @param value non-null exact typed scalar
     * @return a fresh scalar tensor with no input dependencies
     * @throws NullPointerException if value is null
     */
    public static Tensor scalar(ScalarValue value) {
        return full(Shape.scalar(), value);
    }

    /**
     * Creates an exact zero constant with the reference descriptor, without depending on reference values.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opZerosLike"}
     * @param reference tensor supplying only shape and dtype, not values
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @see Tensor
     */
    public static Tensor zerosLike(Tensor reference) {
        Objects.requireNonNull(reference, "reference");
        var descriptor = reference.descriptor();
        return fillLike(descriptor, ScalarValue.zero(descriptor.dataType()));
    }

    /**
     * Creates an exact one constant with the reference descriptor, without depending on reference values.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opOnesLike"}
     * @param reference tensor supplying only shape and dtype, not values
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @see Tensor
     */
    public static Tensor onesLike(Tensor reference) {
        Objects.requireNonNull(reference, "reference");
        var descriptor = reference.descriptor();
        return fillLike(descriptor, ScalarValue.one(descriptor.dataType()));
    }

    private static Tensor fillLike(TensorDescriptor descriptor, ScalarValue value) {
        Tensor constant = full(descriptor.shape(), value);
        var encoded = descriptor.encodedDataType().orElse(null);
        if (encoded != null) return new TensorProducer(new IndexOperation.EncodedCast(null, encoded, null,
                true, IndexOperation.CastRounding.NEAREST), List.of(constant)).output(0);
        var narrow = descriptor.narrowInteger().orElse(null);
        return narrow == null ? constant : new TensorProducer(new IndexOperation.NarrowIntegerCast(narrow), List.of(constant)).output(0);
    }
}
