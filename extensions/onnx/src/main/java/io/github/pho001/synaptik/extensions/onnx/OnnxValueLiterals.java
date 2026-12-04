package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueConstant;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SparseTensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.List;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

/** Decodes semantic values, not opaque source protocol messages, into a native constant and its saved buffers. */
final class OnnxValueLiterals {
    private OnnxValueLiterals() {}

    @FunctionalInterface
    interface Save { String buffer(TensorDescriptor descriptor, byte[] bytes); }

    static Shape shape(TensorProto tensor) {
        require(tensor.getDimsCount() <= 32, "ONNX tensor rank exceeds 32");
        var extents = new long[tensor.getDimsCount()];
        for (int i = 0; i < extents.length; i++) extents[i] = tensor.getDims(i);
        return Shape.of(extents);
    }

    static String text(ByteString bytes) {
        require(bytes.isValidUtf8(), "ONNX STRING value is not valid UTF-8");
        return bytes.toStringUtf8();
    }

    static List<String> strings(TensorProto tensor) {
        require(tensor.getDataType() == OnnxValueTypes.STRING && tensor.getDataLocation() == TensorProto.DataLocation.DEFAULT
                        && tensor.getExternalDataCount() == 0 && !tensor.hasRawData() && !tensor.hasSegment()
                        && tensor.getUnknownFields().asMap().isEmpty() && tensor.getFloatDataCount() == 0
                        && tensor.getDoubleDataCount() == 0 && tensor.getInt32DataCount() == 0
                        && tensor.getInt64DataCount() == 0 && tensor.getUint64DataCount() == 0
                        && tensor.getStringDataCount() == shape(tensor).elementCount(),
                "Invalid STRING tensor payload: " + tensor.getName());
        return tensor.getStringDataList().stream().map(OnnxValueLiterals::text).toList();
    }

    static ValueConstant textConstant(String name, AttributeProto attr, long opset) {
        require(opset >= 12, "String Constant shorthand requires opset 12");
        var type = attr.getType();
        if (type == AttributeProto.AttributeType.STRING && attr.getName().equals("value_string") && attr.hasS())
            return new ValueConstant(new Port(name, new ValueType.Text(Shape.of())), List.of(text(attr.getS())), List.of());
        require(type == AttributeProto.AttributeType.STRINGS && attr.getName().equals("value_strings"),
                "Expected value_string or value_strings");
        return new ValueConstant(new Port(name, new ValueType.Text(Shape.of(attr.getStringsCount()))),
                attr.getStringsList().stream().map(OnnxValueLiterals::text).toList(), List.of());
    }

    static ValueConstant tensor(String name, TensorProto source, OnnxExternalData external, Save save) {
        var shape = shape(source);
        var type = OnnxValueTypes.readTensor(source.getDataType(), shape);
        var port = new Port(name, type);
        if (type instanceof ValueType.Text) return new ValueConstant(port, strings(source), List.of());
        require(type instanceof ValueType.Complex, "Expected a non-dense tensor literal: " + name);
        var descriptor = complexStorage((ValueType.Complex) type);
        return new ValueConstant(port, List.of(), List.of(save.buffer(descriptor, complexBytes(source, descriptor, external))));
    }

    static TensorDescriptor complexStorage(ValueType.Complex type) {
        return complexFormat(type).descriptor(Shape.of(Math.multiplyExact(2, type.shape().elementCount())));
    }

    private static OnnxTensor complexFormat(ValueType.Complex type) {
        return type.precision() == ValueType.ComplexPrecision.COMPLEX64 ? OnnxTensor.FLOAT32 : OnnxTensor.FLOAT64;
    }

    static byte[] complexBytes(TensorProto source, TensorDescriptor storage, OnnxExternalData external) {
        var carrier = OnnxTensor.of(storage);
        var encoded = source.toBuilder().setDataType(carrier.number).clearDims().addDims(storage.shape().elementCount()).build();
        return bytes(encoded, storage, external);
    }

    static ValueConstant sparse(String name, SparseTensorProto source, OnnxExternalData external, Save save) {
        var layout = OnnxSparse.read(source);
        var packed = Shape.of(layout.count());
        var positions = flatIndices(layout, source.getIndices(), external);
        var index = save.buffer(OnnxTensor.INT64.descriptor(packed), positions);
        return switch (layout.type()) {
            case ValueType.Sparse numeric -> {
                var descriptor = numeric.descriptor().withShape(packed);
                yield new ValueConstant(new Port(name, numeric), List.of(),
                        List.of(index, save.buffer(descriptor, bytes(source.getValues(), descriptor, external))));
            }
            case ValueType.SparseSpecial special -> switch (special.tensor()) {
                case ValueType.Text ignored -> new ValueConstant(new Port(name, special), strings(source.getValues()), List.of(index));
                case ValueType.Complex complex -> {
                    var descriptor = complexStorage(new ValueType.Complex(complex.precision(), packed));
                    yield new ValueConstant(new Port(name, special), List.of(),
                            List.of(index, save.buffer(descriptor, complexBytes(source.getValues(), descriptor, external))));
                }
                default -> throw new AssertionError("Invalid sparse element type");
            };
        };
    }

    /** ONNX also permits sparse storage to initialize a port whose logical type is dense. */
    static ValueConstant denseSpecialSparse(String name, SparseTensorProto source, OnnxExternalData external, Save save) {
        var layout = OnnxSparse.read(source);
        var type = ((ValueType.SparseSpecial) layout.type()).tensor();
        var index = ByteBuffer.wrap(flatIndices(layout, source.getIndices(), external)).order(ByteOrder.nativeOrder());
        if (type instanceof ValueType.Text text) {
            long size = ValueType.SparseTensor.indexLimit(text.shape());
            require(size >= 0 && size <= Onnx.MAX_BYTES, "Dense STRING initializer exceeds the ONNX element limit");
            var values = strings(source.getValues());
            var dense = new String[(int) size];
            Arrays.fill(dense, "");
            for (String value : values) dense[(int) index.getLong()] = value;
            return new ValueConstant(new Port(name, type), Arrays.asList(dense), List.of());
        }
        var complex = (ValueType.Complex) type;
        var packed = complexStorage(new ValueType.Complex(complex.precision(), Shape.of(layout.count())));
        var descriptor = complexStorage(complex);
        int length = Onnx.tensorBytes(descriptor);
        require(length <= Onnx.MAX_WEIGHT_BYTES, "Dense complex initializer exceeds the ONNX weight limit");
        var values = complexBytes(source.getValues(), packed, external);
        var dense = new byte[length];
        int width = 2 * complexFormat(complex).width;
        for (int i = 0; i < values.length; i += width)
            System.arraycopy(values, i, dense, (int) index.getLong() * width, width);
        return new ValueConstant(new Port(name, type), List.of(), List.of(save.buffer(descriptor, dense)));
    }

    static byte[] flatIndices(OnnxSparse sparse, TensorProto source, OnnxExternalData external) {
        var carrier = sparse.indicesDescriptor();
        int sourceBytes = Onnx.tensorBytes(carrier);
        require(sourceBytes <= Onnx.MAX_WEIGHT_BYTES, "Sparse index payload exceeds the ONNX weight limit");
        var literal = OnnxTensor.INT64.literal(source, sourceBytes, external);
        var index = ByteBuffer.allocate(Math.multiplyExact(sparse.count(), Long.BYTES)).order(ByteOrder.nativeOrder());
        sparse.eachIndex(literal, index::putLong);
        return index.array();
    }

    private static byte[] bytes(TensorProto tensor, TensorDescriptor descriptor, OnnxExternalData external) {
        int length = Onnx.tensorBytes(descriptor);
        require(length <= Onnx.MAX_WEIGHT_BYTES, "Initializer exceeds the ONNX weight limit: " + tensor.getName());
        return OnnxTensor.of(descriptor).literal(tensor, length, external).data(length);
    }

    static TensorProto.Builder exportTensor(ValueConstant literal, StateSnapshot state, String name, boolean inline) {
        var type = literal.output().type();
        var builder = metadata(name, OnnxValueTypes.dtype(type), OnnxValueTypes.shape(type));
        if (type instanceof ValueType.Text) {
            for (String string : literal.text()) builder.addStringData(ByteString.copyFromUtf8(string));
        } else if (inline) {
            var format = complexFormat((ValueType.Complex) type);
            raw(builder, format, state.data(literal.stateNames().getFirst()));
        }
        return builder;
    }

    static SparseTensorProto exportSparse(ValueConstant literal, StateSnapshot state, String name, boolean inline) {
        var sparse = (ValueType.SparseTensor) literal.output().type();
        var index = literal.stateNames().getFirst();
        var packed = state.schema().entry(index).descriptor().shape();
        var data = metadata(name, OnnxValueTypes.dtype(sparse), packed);
        if (literal.stateNames().size() == 1) {
            for (String string : literal.text()) data.addStringData(ByteString.copyFromUtf8(string));
        } else if (inline) {
            var value = literal.stateNames().get(1);
            raw(data, OnnxTensor.of(state.schema().entry(value).descriptor()), state.data(value));
        }
        var positions = metadata("", OnnxTensor.INT64.number, packed);
        if (inline) raw(positions, OnnxTensor.INT64, state.data(index));
        var out = SparseTensorProto.newBuilder().setValues(data).setIndices(positions);
        for (long extent : sparse.shape().toLongArray()) out.addDims(extent);
        return out.build();
    }

    private static TensorProto.Builder metadata(String name, int dtype, Shape shape) {
        var out = TensorProto.newBuilder().setDataType(dtype);
        if (!name.isEmpty()) out.setName(name);
        for (long extent : shape.toLongArray()) out.addDims(extent);
        return out;
    }

    private static void raw(TensorProto.Builder tensor, OnnxTensor format, MemorySegment data) {
        tensor.setRawData(new OnnxExport.Initializer(format, data).embedded());
    }
}
