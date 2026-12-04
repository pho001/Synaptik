package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueTypes;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorShapeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TypeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.Optional;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxValueTypes {
    static final int STRING = TensorProto.DataType.STRING.getNumber();
    static final int COMPLEX64 = TensorProto.DataType.COMPLEX64.getNumber();
    static final int COMPLEX128 = TensorProto.DataType.COMPLEX128.getNumber();

    private OnnxValueTypes() {}

    static ValueType read(TypeProto type) {
        return switch (type.getValueCase()) {
            case TENSOR_TYPE -> readTensor(type.getTensorType().getElemType(),
                    type.getTensorType().hasShape() ? shape(type.getTensorType().getShape()) : Shape.unranked());
            case SPARSE_TENSOR_TYPE -> {
                var sparse = type.getSparseTensorType();
                yield readSparse(sparse.getElemType(), sparse.hasShape() ? shape(sparse.getShape()) : Shape.unranked());
            }
            case MAP_TYPE -> new ValueType.Associative(key(type.getMapType().getKeyType()), read(type.getMapType().getValueType()));
            case SEQUENCE_TYPE -> new ValueType.Sequence(read(type.getSequenceType().getElemType()));
            case OPTIONAL_TYPE -> new ValueType.OptionalValue(read(type.getOptionalType().getElemType()));
            default -> throw new IllegalArgumentException("Unsupported ONNX value type: " + type.getValueCase());
        };
    }

    static ValueType.SparseTensor readSparse(int dtype, Shape shape) {
        if (specialDtype(dtype)) return new ValueType.SparseSpecial(readTensor(dtype, shape));
        return new ValueType.Sparse(OnnxTensor.of(dtype).descriptor(shape));
    }

    static ValueType readTensor(int dtype, Shape shape) {
        if (dtype == STRING) return new ValueType.Text(shape);
        if (dtype == COMPLEX64 || dtype == COMPLEX128) return new ValueType.Complex(
                dtype == COMPLEX64 ? ValueType.ComplexPrecision.COMPLEX64 : ValueType.ComplexPrecision.COMPLEX128, shape);
        var descriptor = OnnxTensor.of(dtype).descriptor(shape);
        Onnx.checkTensorShape(descriptor);
        return new ValueType.Tensor(descriptor);
    }

    static boolean specialDtype(int dtype) { return dtype == STRING || dtype == COMPLEX64 || dtype == COMPLEX128; }

    static int dtype(ValueType type) {
        return switch (type) {
            case ValueType.Tensor tensor -> OnnxTensor.of(tensor.descriptor()).number;
            case ValueType.Sparse sparse -> OnnxTensor.of(sparse.descriptor()).number;
            case ValueType.SparseSpecial sparse -> dtype(sparse.tensor());
            case ValueType.Text ignored -> STRING;
            case ValueType.Complex complex -> complex.precision() == ValueType.ComplexPrecision.COMPLEX64 ? COMPLEX64 : COMPLEX128;
            default -> throw new IllegalArgumentException("Not a tensor type: " + type);
        };
    }

    static ValueType.KeyType key(int dtype) {
        var code = TensorProto.DataType.forNumber(dtype);
        require(code != null, "Unknown ONNX map key type " + dtype);
        return ValueType.KeyType.valueOf(code.name());
    }

    static int key(ValueType.KeyType type) { return TensorProto.DataType.valueOf(type.name()).getNumber(); }

    static Shape shape(TensorShapeProto shape) {
        int rank = shape.getDimCount();
        require(rank <= 32, "ONNX tensor rank exceeds 32");
        var axes = new Dimension[rank];
        for (int i = 0; i < rank; i++) {
            var axis = shape.getDim(i);
            axes[i] = axis.hasDimValue() ? new StaticDimension(axis.getDimValue())
                    : axis.hasDimParam() && !axis.getDimParam().isEmpty()
                            ? new DynamicDimension(OnnxImport.dimensionName(axis.getDimParam())) : unknown();
        }
        return Shape.ofDimensions(axes);
    }

    static Shape shape(ValueType type) { return ValueTypes.shape(type); }

    static ValueType withShape(ValueType type, Shape shape) { return ValueTypes.withShape(type, shape); }

    private static TypeProto.Tensor wireTensor(ValueType type) {
        var shape = shape(type);
        var out = TypeProto.Tensor.newBuilder().setElemType(dtype(type));
        if (shape.isRanked()) {
            require(shape.rank() <= 32, "ONNX tensor rank exceeds 32");
            var target = TensorShapeProto.newBuilder();
            for (var dimension : shape.dimensions()) {
                var axis = target.addDimBuilder();
                if (dimension instanceof StaticDimension fixed) axis.setDimValue(fixed.size());
                else if (dimension instanceof DynamicDimension dynamic) axis.setDimParam(dynamic.symbol());
            }
            out.setShape(target);
        }
        return out.build();
    }

    static TypeProto write(ValueType type) {
        return switch (type) {
            case ValueType.Tensor tensor -> OnnxExport.valueInfo("value", tensor.descriptor()).getType();
            case ValueType.Sequence sequence -> TypeProto.newBuilder().setSequenceType(TypeProto.Sequence.newBuilder()
                    .setElemType(write(sequence.element()))).build();
            case ValueType.OptionalValue optional -> TypeProto.newBuilder().setOptionalType(TypeProto.Optional.newBuilder()
                    .setElemType(write(optional.element()))).build();
            case ValueType.Associative map -> TypeProto.newBuilder().setMapType(TypeProto.Map.newBuilder()
                    .setKeyType(key(map.key())).setValueType(write(map.element()))).build();
            case ValueType.Text text -> TypeProto.newBuilder().setTensorType(wireTensor(text)).build();
            case ValueType.Complex complex -> TypeProto.newBuilder().setTensorType(wireTensor(complex)).build();
            case ValueType.SparseTensor sparse -> {
                var tensor = wireTensor(sparse);
                var out = TypeProto.SparseTensor.newBuilder().setElemType(tensor.getElemType());
                if (tensor.hasShape()) out.setShape(tensor.getShape());
                yield TypeProto.newBuilder().setSparseTensorType(out).build();
            }
        };
    }

    static ValueInfoProto port(String name, ValueType type) {
        return ValueInfoProto.newBuilder().setName(name).setType(write(type)).build();
    }

    static Dimension unknown() { return DimensionExpressions.unknown(0, Optional.empty()); }

    /** Keep the logical dtype while dropping shape claims for loop-carried collection elements. */
    static ValueType unranked(ValueType type) { return ValueTypes.unranked(type); }

    static ValueType join(ValueType left, ValueType right) { return ValueTypes.join(left, right); }
}
