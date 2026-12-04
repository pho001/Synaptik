package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;

import java.util.List;
import java.util.Locale;
import java.util.Objects;

/** Numeric text conversion and exact reinterpretation involving complex storage. */
public final class ValueCastOps {
    private ValueCastOps() {}

    /** Converts to or from text. Only the element type of {@code target} is used. */
    public static ValueOperation cast(Port input, ValueType target, boolean saturate, CastRounding rounding, String output) {
        return conversion(input, target, List.of(input.name()), ValueKind.VALUE_CAST, saturate, rounding, output);
    }

    /** Converts to or from text, taking the element type but not the shape of {@code template}. */
    public static ValueOperation castLike(Port input, Port template, boolean saturate, CastRounding rounding, String output) {
        return conversion(input, template.type(), List.of(input.name(), template.name()), ValueKind.VALUE_CAST_LIKE, saturate, rounding, output);
    }

    private static ValueOperation conversion(Port input, ValueType target, List<String> names, ValueKind kind,
                                             boolean saturate, CastRounding rounding, String output) {
        Objects.requireNonNull(rounding, "rounding");
        var source = input.type();
        require(textOrTensor(source) && textOrTensor(target) && (source instanceof ValueType.Text || target instanceof ValueType.Text),
                "Text conversion requires a STRING source or target and real numeric or STRING tensors");
        var result = ValueTypes.withShape(target, ValueTypes.shape(source));
        // The first integer was formerly an exporter hint. Readers of the native operation ignore it.
        return new ValueOperation(kind, names, List.of(new Port(output, result)), List.of(1L, saturate ? -1L : 0L),
                rounding == CastRounding.UP ? List.of() : List.of(rounding.name().toLowerCase(Locale.ROOT)));
    }

    /** Reinterprets equal-width complex/numeric element storage without changing shape or payload bits. */
    public static ValueOperation bitCast(Port input, ValueType target, String output) {
        var source = input.type();
        require(source instanceof ValueType.Complex || target instanceof ValueType.Complex, "Reinterpretation requires a complex source or target");
        require(bitWidth(source) == bitWidth(target), "BitCast requires equal input and output bit widths");
        return new ValueOperation(ValueKind.VALUE_BITCAST, List.of(input.name()),
                List.of(new Port(output, ValueTypes.withShape(target, ValueTypes.shape(source)))), List.of(), List.of());
    }

    /** Rebinds a conversion using replacement operands and their shapes. */
    public static ValueOperation rebind(ValueOperation step, List<Port> operands, String output) {
        require(operands.size() == step.inputs().size() && !operands.isEmpty(), "Conversion replacement arity differs");
        var input = operands.getFirst();
        var result = step.outputs().getFirst().type();
        return switch (step.kind()) {
            case VALUE_CAST -> cast(input, result, step.integers().get(1) != 0, rounding(step), output);
            case VALUE_CAST_LIKE -> castLike(input, operands.get(1), step.integers().get(1) != 0, rounding(step), output);
            case VALUE_BITCAST -> bitCast(input, result, output);
            default -> throw new IllegalArgumentException("Not a native conversion: " + step.kind());
        };
    }

    private static CastRounding rounding(ValueOperation step) {
        return step.text().isEmpty() ? CastRounding.UP : CastRounding.valueOf(step.text().getFirst().toUpperCase(Locale.ROOT));
    }

    private static boolean textOrTensor(ValueType type) { return type instanceof ValueType.Text || type instanceof ValueType.Tensor; }

    private static int bitWidth(ValueType type) {
        return switch (type) {
            case ValueType.Complex complex -> complex.precision() == ValueType.ComplexPrecision.COMPLEX64 ? 64 : 128;
            case ValueType.Tensor tensor -> tensor.descriptor().logicalBitWidth();
            default -> throw new IllegalArgumentException("BitCast requires numeric tensors");
        };
    }

    private static void require(boolean valid, String message) {
        if (!valid) throw new IllegalArgumentException(message);
    }
}
