package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

/** Shape-aware operations over native string tensors. String data stays in host storage. */
public final class TextOps {
    private static final StaticDimension ONE = new StaticDimension(1);

    private TextOps() {}

    /** Case conversion after filtering stopwords. */
    public enum CaseChange { NONE, LOWER, UPPER }

    /** Concatenates corresponding strings, broadcasting the two tensor shapes. */
    public static ValueOperation concat(Port left, Port right, String result) {
        return binary(ValueKind.TEXT_CONCAT, left, right, result);
    }

    /** Compares corresponding strings exactly, broadcasting the two tensor shapes. */
    public static ValueOperation equal(Port left, Port right, String result) {
        return binary(ValueKind.TEXT_EQUAL, left, right, result);
    }

    /** Tests each entire string against an RE2 pattern. */
    public static ValueOperation regexFullMatch(Port input, String pattern, String result) {
        return new ValueOperation(ValueKind.TEXT_REGEX_FULL_MATCH, List.of(input.name()),
                List.of(new Port(result, dense(DataType.BOOL, textShape(input)))), List.of(), List.of(pattern));
    }

    /** Splits into padded strings and per-element counts. An empty delimiter splits on whitespace. */
    public static ValueOperation split(Port input, String delimiter, long maximumSplits, String tokens, String counts) {
        var shape = textShape(input);
        var tokenShape = shape;
        if (shape.isRanked()) {
            boolean empty = shape.dimensions().stream().anyMatch(d -> d instanceof StaticDimension size && size.size() == 0);
            tokenShape = ValueTypes.insertAxis(shape, -1, empty ? new StaticDimension(0) : unknown());
        }
        return new ValueOperation(ValueKind.TEXT_SPLIT, List.of(input.name()),
                List.of(new Port(tokens, new ValueType.Text(tokenShape)), new Port(counts, dense(DataType.INT64, shape))),
                List.of(maximumSplits), List.of(delimiter));
    }

    /** Removes stopwords, applies locale-aware case conversion, and inserts an empty string if none remain. */
    public static ValueOperation normalize(Port input, CaseChange action, boolean caseSensitive, String locale,
                                           List<String> stopwords, String result) {
        var shape = textShape(input);
        if (shape.isRanked()) {
            int rank = shape.rank();
            if (rank != 1 && !(rank == 2 && compatibleExtent(shape.dimension(0), 1)))
                throw new IllegalArgumentException("StringNormalizer expects [C] or [1,C]");
            var count = shape.dimension(-1).staticSize();
            Dimension width = stopwords.isEmpty() && count.isPresent() ? new StaticDimension(Math.max(1, count.getAsLong())) : unknown();
            shape = rank == 1 ? Shape.ofDimensions(width) : Shape.ofDimensions(ONE, width);
        }
        var words = new ArrayList<String>(stopwords.size() + 2);
        words.add(action.name());
        words.add(locale);
        words.addAll(stopwords);
        return new ValueOperation(ValueKind.TEXT_NORMALIZER, List.of(input.name()), List.of(new Port(result, new ValueType.Text(shape))),
                List.of(caseSensitive ? 1L : 0L), words);
    }

    /** Re-infers a previously typed text instruction at a replacement point. */
    public static ValueOperation rebind(ValueOperation original, List<Port> inputs, List<String> outputs) {
        if (inputs.size() != original.inputs().size() || outputs.size() != original.outputs().size())
            throw new IllegalArgumentException("Replacement text operation has different port arity");
        var input = inputs.getFirst();
        var result = outputs.getFirst();
        return switch (original.kind()) {
            case TEXT_CONCAT -> concat(input, inputs.get(1), result);
            case TEXT_EQUAL -> equal(input, inputs.get(1), result);
            case TEXT_REGEX_FULL_MATCH -> regexFullMatch(input, original.text().getFirst(), result);
            case TEXT_SPLIT -> split(input, original.text().getFirst(), original.integers().getFirst(), result, outputs.get(1));
            case TEXT_NORMALIZER -> normalize(input, CaseChange.valueOf(original.text().getFirst()),
                    original.integers().getFirst() != 0, original.text().get(1),
                    original.text().subList(2, original.text().size()), result);
            default -> throw new IllegalArgumentException("Not a native text operation: " + original.kind());
        };
    }

    private static ValueOperation binary(ValueKind kind, Port left, Port right, String result) {
        var shape = broadcast(textShape(left), textShape(right));
        var type = kind == ValueKind.TEXT_EQUAL ? dense(DataType.BOOL, shape) : new ValueType.Text(shape);
        return new ValueOperation(kind, List.of(left.name(), right.name()), List.of(new Port(result, type)), List.of(), List.of());
    }

    private static Shape textShape(Port input) {
        if (input.type() instanceof ValueType.Text value) return value.shape();
        throw new IllegalArgumentException("Expected a string tensor at " + input.name());
    }

    private static ValueType.Tensor dense(DataType type, Shape shape) {
        return new ValueType.Tensor(new TensorDescriptor(type, shape));
    }

    private static Shape broadcast(Shape left, Shape right) {
        if (!left.isRanked() || !right.isRanked()) return Shape.unranked();
        var axes = new Dimension[Math.max(left.rank(), right.rank())];
        for (int i = axes.length - 1, l = left.rank() - 1, r = right.rank() - 1; i >= 0; i--, l--, r--) {
            var a = l < 0 ? ONE : left.dimension(l);
            var b = r < 0 ? ONE : right.dimension(r);
            if (a.equals(ONE)) axes[i] = b;
            else if (b.equals(ONE) || a.equals(b)) axes[i] = a;
            else if (a instanceof StaticDimension size) {
                if (!compatibleExtent(b, size.size())) throw new IllegalArgumentException("Incompatible string broadcast shapes");
                axes[i] = a;
            } else axes[i] = b instanceof StaticDimension ? b : unknown();
        }
        return Shape.ofDimensions(axes);
    }

    private static boolean compatibleExtent(Dimension axis, long expected) {
        return !(axis instanceof StaticDimension size) || size.size() == expected;
    }

    private static Dimension unknown() { return DimensionExpressions.unknown(0, Optional.empty()); }
}
