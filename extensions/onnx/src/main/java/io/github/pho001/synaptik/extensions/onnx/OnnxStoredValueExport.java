package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SparseTensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.function.Consumer;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxStoredValueExport {
    private OnnxStoredValueExport() {}

    static TensorProto text(String name, StoredValue.Text value) {
        var tensor = TensorProto.newBuilder().setName(name).setDataType(OnnxValueTypes.STRING);
        for (long axis : value.type().shape().toLongArray()) tensor.addDims(axis);
        for (String element : value.strings()) tensor.addStringData(ByteString.copyFromUtf8(element));
        return tensor.build();
    }

    static void sparse(GraphProto.Builder target, String name, StoredValue.Sparse value,
                       Consumer<OnnxExport.Initializer> weight) {
        var type = value.type();
        var indices = value.indices().data();
        long count = indices.byteSize() / Long.BYTES;
        var values = TensorProto.newBuilder().setName(name).setDataType(OnnxValueTypes.dtype(type)).addDims(count);
        int slot = target.getSparseInitializerCount();
        var format = switch (type) {
            case ValueType.Sparse numeric -> OnnxTensor.of(numeric.descriptor());
            case ValueType.SparseSpecial special -> special.tensor() instanceof ValueType.Complex complex
                    ? OnnxTensor.of(OnnxValueLiterals.complexStorage(complex)) : null;
        };
        if (format == null) {
            for (String element : value.text()) values.addStringData(ByteString.copyFromUtf8(element));
        } else weight.accept(backing(format, value.data().data(), slot, false));
        weight.accept(backing(OnnxTensor.INT64, indices, slot, true));
        var sparse = SparseTensorProto.newBuilder().setValues(values)
                .setIndices(TensorProto.newBuilder().setDataType(OnnxTensor.INT64.number).addDims(count));
        for (long axis : type.shape().toLongArray()) sparse.addDims(axis);
        target.addSparseInitializer(sparse);
    }

    private static OnnxExport.Initializer backing(OnnxTensor format, MemorySegment littleEndian, int slot, boolean indices) {
        require(littleEndian.byteSize() <= Onnx.MAX_WEIGHT_BYTES, "Sparse initializer buffer exceeds the ONNX weight limit");
        var nativeData = ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN || format.width == 1 ? littleEndian
                : MemorySegment.ofArray(format.swapOrder(littleEndian.toArray(ValueLayout.JAVA_BYTE)));
        return new OnnxExport.Initializer(format, nativeData, slot, indices);
    }
}
