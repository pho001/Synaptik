package io.github.pho001.synaptik.ml;

import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.StructuredValueReplay;
import io.github.pho001.synaptik.artifact.ValueFeatureOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueType.KeyType;
import io.github.pho001.synaptik.artifact.ValueTypes;
import io.github.pho001.synaptik.ml.FittedModels.FloatingKeyEquality;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Optional;
import java.util.OptionalLong;

import static io.github.pho001.synaptik.ml.FittedModels.require;

/** Typed fitted transformations over structured values, using the existing native host operations. */
public final class FittedValues {
    private FittedValues() {}

    public sealed interface Vocabulary permits IntegerKeys, TextKeys {}
    public record IntegerKeys(List<Long> keys) implements Vocabulary {
        public IntegerKeys { keys = distinct(keys); }
    }
    public record TextKeys(List<String> keys) implements Vocabulary {
        public TextKeys { keys = distinct(keys); }
    }

    public enum ProjectionType { FLOAT32, INT64, TEXT }
    public enum TermWeight { TF, IDF, TFIDF }

    public sealed interface TokenPool permits IntegerTokens, TextTokens {}
    public record IntegerTokens(List<Long> tokens) implements TokenPool {
        public IntegerTokens { tokens = List.copyOf(tokens); }
    }
    public record TextTokens(List<String> tokens) implements TokenPool {
        public TextTokens { tokens = List.copyOf(tokens); }
    }

    public sealed interface LabelValues permits TextLabels, NumericLabels {
        int size();
    }

    public record TextLabels(List<String> values) implements LabelValues {
        public TextLabels { values = List.copyOf(values); }
        @Override public int size() { return values.size(); }
    }

    public enum LabelNumber { INT16, INT32, INT64, FLOAT32, FLOAT64 }

    /** Integers or raw IEEE floating patterns in the declared precision; 32-bit lanes are sign-extended. */
    public record NumericLabels(LabelNumber precision, List<Long> values) implements LabelValues {
        public NumericLabels {
            var p = java.util.Objects.requireNonNull(precision, "precision");
            values = List.copyOf(values);
            if (p == LabelNumber.INT16 || p == LabelNumber.INT32 || p == LabelNumber.FLOAT32) {
                for (long value : values) require(p == LabelNumber.INT16 ? value == (short) value
                        : value == (int) value, "Label value is outside its declared carrier");
            }
        }
        @Override public int size() { return values.size(); }
    }

    /** Look up each element; the last matching fitted key wins, or the singleton default is used. */
    public static ValueOperation encodeLabels(String input, String name, ValueType inputType,
                                               LabelValues keys, LabelValues values, LabelValues fallback,
                                               FloatingKeyEquality equality) {
        require(keys instanceof TextLabels || values instanceof TextLabels, "A structured label table must contain text");
        require(keys.size() == values.size(), "LabelEncoder keys and values must have equal length");
        require(fallback.size() == 1 && labelKind(fallback).equals(labelKind(values)), "LabelEncoder default must have the value type");
        require(inputType instanceof ValueType.Text || inputType instanceof ValueType.Tensor, "LabelEncoder requires a dense input");
        var shape = shape(inputType);
        require(labelType(keys, shape).accepts(inputType), "LabelEncoder key type must match its input");
        int numericCount = (keys instanceof NumericLabels ? keys.size() : 0)
                + (values instanceof NumericLabels ? values.size() + 1 : 0);
        var numbers = new ArrayList<Long>(2 + numericCount);
        var words = new ArrayList<String>(3 + keys.size() + values.size() - numericCount);
        numbers.add((long) keys.size());
        boolean bitwise = keys instanceof NumericLabels numeric
                && (numeric.precision() == LabelNumber.FLOAT32 || numeric.precision() == LabelNumber.FLOAT64)
                && equality == FloatingKeyEquality.STORED_BITS;
        numbers.add(bitwise ? 1L : 0L);
        words.add(labelKind(keys));
        words.add(labelKind(values));
        appendLabels(keys, numbers, words);
        appendLabels(values, numbers, words);
        appendLabels(fallback, numbers, words);
        return operation(ValueKind.ML_LABEL_ENCODER, input, name, labelType(values, shape), numbers, words);
    }

    private static String labelKind(LabelValues table) {
        return table instanceof NumericLabels numeric ? numeric.precision().name() : "TEXT";
    }

    private static ValueType labelType(LabelValues table, Shape shape) {
        return ValueFeatureOps.labelType(labelKind(table), shape);
    }

    private static void appendLabels(LabelValues table, List<Long> numbers, List<String> words) {
        switch (table) {
            case NumericLabels numeric -> numbers.addAll(numeric.values());
            case TextLabels text -> words.addAll(text.values());
        }
    }

    /** Attach text labels to ordinal predictions; values outside the table select the empty string. */
    public static ValueOperation classLabels(String ordinal, String name, Shape shape, List<String> labels, long firstOrdinal) {
        require(!labels.isEmpty(), "At least one class label is required");
        var numbers = new ArrayList<Long>(labels.size());
        for (int i = 0; i < labels.size(); i++) numbers.add(Math.addExact(firstOrdinal, i));
        return categoryText(ordinal, name, shape, numbers, labels, "");
    }

    public static ValueOperation categoryText(String input, String name, Shape shape, List<Long> codes,
                                               List<String> categories, String fallback) {
        require(codes.size() == categories.size(), "Category tables must have equal lengths");
        var words = new ArrayList<String>(categories.size() + 1);
        words.addAll(categories);
        words.add(fallback);
        return operation(ValueKind.ML_CATEGORY_MAPPER, input, name, new ValueType.Text(shape), codes, words);
    }

    public static ValueOperation categoryCodes(String input, String name, Shape shape, List<String> categories,
                                                List<Long> codes, long fallback) {
        require(codes.size() == categories.size(), "Category tables must have equal lengths");
        var numbers = new ArrayList<Long>(codes.size() + 1);
        numbers.addAll(codes);
        numbers.add(fallback);
        return operation(ValueKind.ML_CATEGORY_MAPPER, input, name, tensor(DataType.INT64, shape), numbers, categories);
    }

    /** Applies an existing pointwise label or category table to a new dense operand, without rebuilding the table. */
    public static ValueOperation rebindLabels(ValueOperation fitted, Port input, String name) {
        require(fitted.kind() == ValueKind.ML_LABEL_ENCODER || fitted.kind() == ValueKind.ML_CATEGORY_MAPPER,
                "Expected a fitted label or category table: " + fitted.kind());
        return rebind(fitted, List.of(input), name);
    }

    public static ValueOperation oneHotCategories(String input, String name, Shape shape, List<String> categories,
                                                    boolean allowUnknown) {
        require(!categories.isEmpty() && new HashSet<>(categories).size() == categories.size(),
                "Text categorical encoding requires nonempty distinct categories");
        var type = tensor(DataType.FLOAT32, ValueTypes.insertAxis(shape, -1, new StaticDimension(categories.size())));
        return operation(ValueKind.ML_TEXT_ONE_HOT_ENCODER, input, name, type, List.of(allowUnknown ? 1L : 0L), categories);
    }

    /** Gather along the feature axis with an arbitrary-rank index tensor flattened in row-major order. */
    public static ValueOperation extractTextFeatures(String input, String index, String name, ValueType.Text data,
                                                     ValueType.Tensor indices) {
        var result = ValueFeatureOps.textFeatureShape(data, indices);
        return new ValueOperation(ValueKind.ML_TEXT_FEATURE_EXTRACTOR, List.of(input, index),
                List.of(new Port(name, new ValueType.Text(result))), List.of(), List.of());
    }

    /** Applies fitted text feature selection, one-hot encoding or TF-IDF to new inputs without refitting. */
    public static ValueOperation rebindTextFeatures(ValueOperation fitted, List<Port> inputs, String output) {
        require(fitted.kind() == ValueKind.ML_TEXT_FEATURE_EXTRACTOR || fitted.kind() == ValueKind.ML_TEXT_ONE_HOT_ENCODER
                || fitted.kind() == ValueKind.TEXT_TF_IDF, "Expected fitted text features: " + fitted.kind());
        return rebind(fitted, inputs, output);
    }

    /** Convert each score row into a map with the given ordered labels. */
    public static ValueOperation zipMap(String input, String name, ValueType.Tensor scores, Vocabulary labels) {
        ValueFeatureOps.checkZipScores(scores, size(labels));
        var type = new ValueType.Sequence(new ValueType.Associative(keyType(labels), tensor(DataType.FLOAT32, Shape.scalar())));
        return operation(ValueKind.ML_ZIP_MAP, input, name, type, numbers(labels), words(labels));
    }

    /** Replays a fitted ZipMap on new score rows while retaining the original typed labels. */
    public static ValueOperation rebindZipMap(ValueOperation fitted, Port scores, String output) {
        require(fitted.kind() == ValueKind.ML_ZIP_MAP, "Expected a fitted ZipMap");
        return rebind(fitted, List.of(scores), output);
    }

    private static ValueOperation rebind(ValueOperation fitted, List<Port> operands, String output) {
        return (ValueOperation) StructuredValueReplay.rebind(fitted, operands, List.of(output)).orElseThrow();
    }

    /** Materialize map values in vocabulary order, filling absent keys with the element's zero or empty string. */
    public static ValueOperation dictVectorizer(String input, String name, ValueType.Associative map,
                                                  Vocabulary vocabulary, boolean rowMatrix) {
        require(map.key() == keyType(vocabulary), "DictVectorizer map key type must match its vocabulary");
        var element = map.element();
        require(isNumeric(element, DataType.FLOAT32) || isNumeric(element, DataType.FLOAT64)
                        || (map.key() == KeyType.STRING ? isNumeric(element, DataType.INT64) : element instanceof ValueType.Text),
                "Unsupported DictVectorizer map value type: " + element);
        requireScalar(element, "DictVectorizer");
        var shape = rowMatrix ? Shape.of(1, size(vocabulary)) : Shape.of(size(vocabulary));
        var result = element instanceof ValueType.Text ? new ValueType.Text(shape)
                : new ValueType.Tensor(((ValueType.Tensor) element).descriptor().withShape(shape));
        return operation(ValueKind.ML_DICT_VECTORIZER, input, name, result, numbers(vocabulary), words(vocabulary));
    }

    /** Materialize a map in sorted key order, or at integer key positions in a fixed-width vector. */
    public static ValueOperation castMap(String input, String name, ValueType.Associative map,
                                           ProjectionType target, OptionalLong indexedWidth) {
        var element = map.element();
        require(map.key() == KeyType.INT64 && (isNumeric(element, DataType.FLOAT32) || element instanceof ValueType.Text),
                "CastMap requires an INT64 map to FLOAT32 or text");
        requireScalar(element, "CastMap");
        require(indexedWidth.isEmpty() || indexedWidth.getAsLong() >= 0, "Fixed map projection width must be nonnegative");
        long width = indexedWidth.orElse(-1);
        var shape = width < 0 ? Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())) : Shape.of(width);
        return switch (target) {
            case FLOAT32 -> operation(ValueKind.ML_CAST_MAP, input, name, tensor(DataType.FLOAT32, shape), List.of(width), List.of("TO_FLOAT"));
            case INT64 -> operation(ValueKind.ML_CAST_MAP, input, name, tensor(DataType.INT64, shape), List.of(width), List.of("TO_INT64"));
            case TEXT -> operation(ValueKind.ML_CAST_MAP, input, name, new ValueType.Text(shape), List.of(width), List.of("TO_STRING"));
        };
    }

    /** Grouped n-grams start at the supplied offsets for lengths 1, 2, ... in the fitted token pool. */
    public static ValueOperation tfIdf(String input, String name, ValueType tokenType, TermWeight mode,
                                         long minGram, long maxGram, long maxSkip, TokenPool pool,
                                         List<Long> groupOffsets, List<Long> outputIndices, List<Float> weights) {
        boolean strings = pool instanceof TextTokens;
        require(minGram >= 1 && maxGram >= minGram && maxSkip >= 0, "Invalid TF-IDF gram lengths or skip count");
        require(!groupOffsets.isEmpty() && groupOffsets.getFirst() == 0 && !outputIndices.isEmpty(), "Invalid TF-IDF gram offsets or output mapping");
        int poolSize = strings ? ((TextTokens) pool).tokens().size() : ((IntegerTokens) pool).tokens().size();
        long grams = 0;
        for (int i = 0; i < groupOffsets.size(); i++) {
            long start = groupOffsets.get(i), end = i + 1 == groupOffsets.size() ? poolSize : groupOffsets.get(i + 1);
            long gram = i + 1L;
            require(start >= 0 && start <= end && end <= poolSize && (end - start) % gram == 0, "Invalid TF-IDF gram boundaries");
            grams += (end - start) / gram;
        }
        require(grams == outputIndices.size() && (weights.isEmpty() || weights.size() == outputIndices.size()),
                "TF-IDF gram count differs from the index or weight count");
        long size = 0;
        for (long index : outputIndices) {
            require(index >= 0 && index < Long.MAX_VALUE, "Invalid TF-IDF output index " + index);
            size = Math.max(size, index + 1);
        }
        var output = ValueFeatureOps.tokenFeatureShape(tokenType, size, strings);
        var numbers = new ArrayList<Long>(5 + groupOffsets.size() + outputIndices.size() + (strings ? 0 : 1 + poolSize) + weights.size());
        numbers.addAll(List.of(minGram, maxGram, maxSkip, (long) groupOffsets.size(), (long) outputIndices.size()));
        numbers.addAll(groupOffsets);
        numbers.addAll(outputIndices);
        var words = new ArrayList<String>(1 + (strings ? poolSize : 0));
        words.add(mode.name());
        switch (pool) {
            case TextTokens text -> words.addAll(text.tokens());
            case IntegerTokens numbersPool -> {
                numbers.add((long) poolSize);
                numbers.addAll(numbersPool.tokens());
            }
        }
        for (float weight : weights) numbers.add((long) Float.floatToRawIntBits(weight));
        return operation(ValueKind.TEXT_TF_IDF, input, name, tensor(DataType.FLOAT32, output), numbers, words);
    }

    private static ValueOperation operation(ValueKind kind, String input, String name, ValueType type,
                                             List<Long> numbers, List<String> words) {
        return new ValueOperation(kind, List.of(input), List.of(new Port(name, type)), numbers, words);
    }

    private static ValueType.Tensor tensor(DataType type, Shape shape) {
        return new ValueType.Tensor(new TensorDescriptor(type, shape));
    }

    private static boolean isNumeric(ValueType type, DataType expected) {
        return type instanceof ValueType.Tensor tensor && !tensor.descriptor().hasLogicalFormat() && tensor.descriptor().dataType() == expected;
    }

    private static Shape shape(ValueType type) {
        return type instanceof ValueType.Text text ? text.shape() : ((ValueType.Tensor) type).descriptor().shape();
    }

    private static void requireScalar(ValueType element, String name) {
        var shape = shape(element);
        require(!shape.isRanked() || shape.rank() == 0, name + " requires scalar map values");
    }

    private static <T> List<T> distinct(List<T> keys) {
        require(new HashSet<>(keys).size() == keys.size(), "Expected distinct fitted keys");
        return List.copyOf(keys);
    }

    private static int size(Vocabulary vocabulary) {
        return switch (vocabulary) { case IntegerKeys ints -> ints.keys().size(); case TextKeys text -> text.keys().size(); };
    }

    private static KeyType keyType(Vocabulary vocabulary) {
        return switch (vocabulary) { case IntegerKeys ignored -> KeyType.INT64; case TextKeys ignored -> KeyType.STRING; };
    }

    private static List<Long> numbers(Vocabulary vocabulary) {
        return vocabulary instanceof IntegerKeys ints ? ints.keys() : List.of();
    }

    private static List<String> words(Vocabulary vocabulary) {
        if (!(vocabulary instanceof TextKeys text)) return List.of(KeyType.INT64.name());
        var words = new ArrayList<String>(text.keys().size() + 1);
        words.add(KeyType.STRING.name());
        words.addAll(text.keys());
        return words;
    }
}
