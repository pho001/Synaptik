package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SparseTensorProto;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.function.LongConsumer;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

record OnnxSparse(ValueType.SparseTensor type, TensorDescriptor indicesDescriptor,
                  long[] dimensions, int count, boolean coordinates) {
    private static final byte[] ZEROES = new byte[8192];

    static OnnxSparse read(SparseTensorProto sparse) {
        require(sparse.hasValues() && sparse.hasIndices() && sparse.getDimsCount() <= 32
                        && sparse.getUnknownFields().asMap().isEmpty(), "Invalid sparse tensor fields or rank");
        var values = sparse.getValues();
        var indices = sparse.getIndices();
        require(values.getDimsCount() == 1 && indices.getDataType() == OnnxTensor.INT64.number,
                "Sparse values must be a vector and indices must be INT64");
        var dimensions = sparse.getDimsList().stream().mapToLong(Long::longValue).toArray();
        var type = OnnxValueTypes.readSparse(values.getDataType(), Shape.of(dimensions));
        long count = values.getDims(0);
        long extent = ValueType.SparseTensor.indexLimit(type.shape());
        require(count >= 0 && (extent < 0 || count <= extent), "Invalid sparse element count");
        require(values.getDataType() != OnnxTensor.FLOAT8E8M0.number || count == extent,
                "Sparse FLOAT8E8M0 cannot represent implicit zeros");
        require((indices.getDimsCount() == 1 || indices.getDimsCount() == 2) && indices.getDims(0) == count
                        && (indices.getDimsCount() == 1 || indices.getDims(1) == dimensions.length),
                "Expected sparse index shape [nnz] or [nnz, rank]");
        var indexShape = Shape.of(indices.getDimsList().stream().mapToLong(Long::longValue).toArray());
        return new OnnxSparse(type, OnnxTensor.INT64.descriptor(indexShape), dimensions,
                Math.toIntExact(count), indices.getDimsCount() == 2);
    }

    TensorDescriptor descriptor() {
        require(type instanceof ValueType.Sparse, "Expected a numeric sparse initializer");
        return ((ValueType.Sparse) type).descriptor();
    }

    OnnxTensor format() { return OnnxTensor.of(descriptor()); }

    int[] offsets(OnnxTensor.Literal indices) {
        var offsets = new int[count];
        int width = format().width;
        eachIndex(indices, new LongConsumer() {
            private int cursor;
            @Override public void accept(long index) { offsets[cursor++] = Math.toIntExact(index * width); }
        });
        return offsets;
    }

    void eachIndex(OnnxTensor.Literal indices, LongConsumer consume) {
        var data = ByteBuffer.wrap(indices.data(Onnx.tensorBytes(indicesDescriptor))).order(ByteOrder.nativeOrder());
        long countInDense = ValueType.SparseTensor.indexLimit(type.shape());
        long previous = -1;
        for (int i = 0; i < count; i++) {
            long index = 0;
            if (coordinates) {
                for (long dimension : dimensions) {
                    long coordinate = data.getLong();
                    require(coordinate >= 0 && coordinate < dimension, "Sparse coordinate out of bounds");
                    require(index <= (Long.MAX_VALUE - coordinate) / dimension, "Sparse coordinate exceeds a flat INT64 index");
                    index = index * dimension + coordinate;
                }
            } else {
                index = data.getLong();
            }
            require(index > previous && (countInDense < 0 || index < countInDense),
                    "Sparse indices must be strictly increasing and in bounds");
            previous = index;
            consume.accept(index);
        }
    }

    byte[] smallValue(int length, OnnxTensor.Literal values, int[] offsets) {
        int width = format().width;
        var bytes = new byte[length];
        var source = values.data(Math.multiplyExact(count, width));
        for (int i = 0, cursor = 0; i < offsets.length; i++, cursor += width)
            System.arraycopy(source, cursor, bytes, offsets[i], width);
        return bytes;
    }

    void write(int length, OnnxTensor.Literal values, int[] offsets, OutputStream destination) throws IOException {
        int width = format().width;
        var sink = new OutputStream() {
            private int dense;
            private int entry;
            private int remaining;

            @Override public void write(int value) throws IOException {
                startRun();
                destination.write(value);
                dense++;
                remaining--;
            }

            @Override public void write(byte[] data, int start, int size) throws IOException {
                while (size != 0) {
                    startRun();
                    int copied = Math.min(size, remaining);
                    destination.write(data, start, copied);
                    dense += copied;
                    remaining -= copied;
                    start += copied;
                    size -= copied;
                }
            }

            private void startRun() throws IOException {
                if (remaining != 0) return;
                int offset = offsets[entry++];
                writeZeroes(destination, offset - dense);
                dense = offset;
                remaining = width;
                while (entry < offsets.length && offsets[entry] == dense + remaining) {
                    entry++;
                    remaining += width;
                }
            }

            private void finish() throws IOException { writeZeroes(destination, length - dense); }
        };
        values.write(sink);
        sink.finish();
    }

    private static void writeZeroes(OutputStream destination, int length) throws IOException {
        while (length > 0) {
            int chunk = Math.min(length, ZEROES.length);
            destination.write(ZEROES, 0, chunk);
            length -= chunk;
        }
    }
}
