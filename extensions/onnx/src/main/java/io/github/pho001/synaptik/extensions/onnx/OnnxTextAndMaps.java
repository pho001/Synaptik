package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.TextOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueType.KeyType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.ml.FittedModels.FloatingKeyEquality;
import io.github.pho001.synaptik.ml.FittedValues;
import io.github.pho001.synaptik.ml.FittedValues.ProjectionType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.OptionalLong;
import java.util.function.Consumer;
import java.util.function.Supplier;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxValueTypes.shape;
import static io.github.pho001.synaptik.extensions.onnx.OnnxValueTypes.withShape;

/** Lowers native text and map operations without storing any ONNX messages in the artifact. */
final class OnnxTextAndMaps {
    private static final String ML = "ai.onnx.ml";
    private static final Map<String, AttributeType> LABEL_ATTRIBUTES = Map.ofEntries(
            Map.entry("keys_strings", AttributeType.STRINGS), Map.entry("keys_int64s", AttributeType.INTS),
            Map.entry("keys_floats", AttributeType.FLOATS), Map.entry("values_strings", AttributeType.STRINGS),
            Map.entry("values_int64s", AttributeType.INTS), Map.entry("values_floats", AttributeType.FLOATS),
            Map.entry("default_string", AttributeType.STRING), Map.entry("default_int64", AttributeType.INT),
            Map.entry("default_float", AttributeType.FLOAT));

    private OnnxTextAndMaps() {}

    static boolean possible(NodeProto node) { return kind(node) != null; }

    static boolean matches(NodeProto node, long opset, List<ValueType> inputs) {
        var kind = kind(node);
        if (kind == null) return false;
        if (kind == ValueKind.TEXT_EQUAL || kind == ValueKind.ML_TEXT_ONE_HOT_ENCODER) {
            return inputs.stream().anyMatch(ValueType.Text.class::isInstance);
        }
        if (kind != ValueKind.ML_LABEL_ENCODER || opset == 1) return true;
        return inputs.stream().anyMatch(ValueType.Text.class::isInstance) || declaresHostLabels(node);
    }

    static boolean declaresHostLabels(NodeProto node) {
        return node.getDomain().equals(ML) && node.getOpType().equals("LabelEncoder")
                && node.getAttributeList().stream().anyMatch(attribute -> switch (attribute.getName()) {
                    case "classes_strings", "keys_strings", "values_strings" -> true;
                    case "keys_tensor", "values_tensor" -> attribute.getT().getDataType() == LabelType.TEXT.number();
                    default -> false;
                });
    }

    private static ValueKind kind(NodeProto node) {
        return switch (node.getDomain()) {
            case "", "ai.onnx" -> switch (node.getOpType()) {
                case "StringConcat" -> ValueKind.TEXT_CONCAT;
                case "StringSplit" -> ValueKind.TEXT_SPLIT;
                case "RegexFullMatch" -> ValueKind.TEXT_REGEX_FULL_MATCH;
                case "Equal" -> ValueKind.TEXT_EQUAL;
                case "StringNormalizer" -> ValueKind.TEXT_NORMALIZER;
                default -> null;
            };
            case ML -> switch (node.getOpType()) {
                case "ZipMap" -> ValueKind.ML_ZIP_MAP;
                case "DictVectorizer" -> ValueKind.ML_DICT_VECTORIZER;
                case "CastMap" -> ValueKind.ML_CAST_MAP;
                case "CategoryMapper" -> ValueKind.ML_CATEGORY_MAPPER;
                case "LabelEncoder" -> ValueKind.ML_LABEL_ENCODER;
                case "OneHotEncoder" -> ValueKind.ML_TEXT_ONE_HOT_ENCODER;
                default -> null;
            };
            default -> null;
        };
    }

    private static String op(ValueKind kind) {
        return switch (kind) {
            case TEXT_CONCAT -> "StringConcat";
            case TEXT_SPLIT -> "StringSplit";
            case TEXT_REGEX_FULL_MATCH -> "RegexFullMatch";
            case TEXT_EQUAL -> "Equal";
            case TEXT_NORMALIZER -> "StringNormalizer";
            case ML_ZIP_MAP -> "ZipMap";
            case ML_DICT_VECTORIZER -> "DictVectorizer";
            case ML_CAST_MAP -> "CastMap";
            case ML_CATEGORY_MAPPER -> "CategoryMapper";
            case ML_LABEL_ENCODER -> "LabelEncoder";
            case ML_TEXT_ONE_HOT_ENCODER -> "OneHotEncoder";
            default -> throw new IllegalArgumentException("Not an ONNX text or map operator: " + kind);
        };
    }

    static String domain(ValueOperation step) { return domain(step.kind()); }

    private static String domain(ValueKind kind) {
        return switch (kind) {
            case ML_ZIP_MAP, ML_DICT_VECTORIZER, ML_CAST_MAP, ML_CATEGORY_MAPPER, ML_LABEL_ENCODER,
                    ML_TEXT_ONE_HOT_ENCODER -> ML;
            default -> "";
        };
    }

    static int minimumOpset(ValueOperation step) { return bitwiseFloatKeys(step) ? 26 : minimumOpset(step.kind()); }

    private static boolean bitwiseFloatKeys(ValueOperation step) {
        return step.kind() == ValueKind.ML_LABEL_ENCODER && step.integers().get(1) != 0;
    }

    private static int minimumOpset(ValueKind kind) {
        return switch (kind) {
            case TEXT_SPLIT, TEXT_CONCAT, TEXT_REGEX_FULL_MATCH -> 20;
            case TEXT_EQUAL -> 19;
            case TEXT_NORMALIZER -> 10;
            default -> 1;
        };
    }

    static ValueOperation read(NodeProto node, long opset, List<ValueType> inputs, Map<String, ValueType> outputs) {
        var kind = kind(node);
        String name = node.getOpType();
        require(kind != null, "Unsupported native operator: " + name);
        if (domain(kind).equals(ML)) {
            require(opset >= 1 && opset <= 5, "Supported ai.onnx.ml opsets are 1–5, got " + opset);
        } else {
            int min = minimumOpset(kind);
            require(opset >= min, name + " requires opset " + min);
        }
        int inputCount = kind == ValueKind.TEXT_CONCAT || kind == ValueKind.TEXT_EQUAL ? 2 : 1;
        int outputCount = kind == ValueKind.TEXT_SPLIT ? 2 : 1;
        require(inputs.size() == inputCount && inputs.stream().allMatch(t -> t != null),
                name + " requires " + inputCount + " input(s)");
        require(node.getOutputCount() == outputCount && node.getOutputList().stream().noneMatch(String::isEmpty),
                name + " requires " + outputCount + " named output(s)");
        var input = inputs.getFirst();
        return switch (kind) {
            case TEXT_CONCAT, TEXT_EQUAL -> {
                attributes(node, Map.of());
                var left = new Port(node.getInput(0), input);
                var right = new Port(node.getInput(1), inputs.get(1));
                var result = node.getOutput(0);
                yield annotated(kind == ValueKind.TEXT_CONCAT ? TextOps.concat(left, right, result)
                        : TextOps.equal(left, right, result), outputs);
            }
            case TEXT_REGEX_FULL_MATCH -> {
                var attrs = attributes(node, Map.of("pattern", AttributeType.STRING));
                yield annotated(TextOps.regexFullMatch(new Port(node.getInput(0), input),
                        required(attrs, "pattern").getS().toStringUtf8(), node.getOutput(0)), outputs);
            }
            case TEXT_SPLIT -> split(node, outputs, new Port(node.getInput(0), input));
            case TEXT_NORMALIZER -> normalizer(node, outputs, new Port(node.getInput(0), input));
            case ML_ZIP_MAP -> zipMap(node, outputs, input);
            case ML_DICT_VECTORIZER -> dictVectorizer(node, outputs, input);
            case ML_CAST_MAP -> castMap(node, outputs, input);
            case ML_CATEGORY_MAPPER -> category(node, outputs, input);
            case ML_LABEL_ENCODER -> label(node, opset, outputs, input);
            case ML_TEXT_ONE_HOT_ENCODER -> oneHotEncoder(node, outputs, textShape(input, name));
            default -> throw new IllegalArgumentException("Unsupported native operator: " + name);
        };
    }

    private static ValueOperation oneHotEncoder(NodeProto node, Map<String, ValueType> outputs, Shape shape) {
        var attrs = attributes(node, Map.of("cats_strings", AttributeType.STRINGS, "zeros", AttributeType.INT));
        var attribute = required(attrs, "cats_strings");
        var categories = strings(attribute);
        long zeros = number(attrs, "zeros", 1);
        require(zeros == 0 || zeros == 1, "OneHotEncoder zeros must be 0 or 1");
        return annotated(FittedValues.oneHotCategories(node.getInput(0), node.getOutput(0), shape, categories, zeros == 1), outputs);
    }

    private static ValueOperation split(NodeProto node, Map<String, ValueType> outputs, Port input) {
        var attrs = attributes(node, Map.of("delimiter", AttributeType.STRING, "maxsplit", AttributeType.INT));
        return annotated(TextOps.split(input, string(attrs, "delimiter", ""), number(attrs, "maxsplit", -1),
                node.getOutput(0), node.getOutput(1)), outputs);
    }

    private static ValueOperation normalizer(NodeProto node, Map<String, ValueType> outputs, Port input) {
        var attrs = attributes(node, Map.of("case_change_action", AttributeType.STRING, "is_case_sensitive", AttributeType.INT,
                "locale", AttributeType.STRING, "stopwords", AttributeType.STRINGS));
        String action = string(attrs, "case_change_action", "NONE");
        var change = switch (action) {
            case "NONE" -> TextOps.CaseChange.NONE;
            case "LOWER" -> TextOps.CaseChange.LOWER;
            case "UPPER" -> TextOps.CaseChange.UPPER;
            default -> throw new IllegalArgumentException("Invalid StringNormalizer case_change_action: " + action);
        };
        long sensitive = number(attrs, "is_case_sensitive", 0);
        require(sensitive == 0 || sensitive == 1, "StringNormalizer is_case_sensitive must be 0 or 1");
        var stopwords = attrs.containsKey("stopwords") ? strings(attrs.get("stopwords")) : List.<String>of();
        return annotated(TextOps.normalize(input, change, sensitive == 1, string(attrs, "locale", ""), stopwords,
                node.getOutput(0)), outputs);
    }

    private static ValueOperation zipMap(NodeProto node, Map<String, ValueType> outputs, ValueType input) {
        var keys = mapKeys(node, "classlabels_int64s", "classlabels_strings");
        require(input instanceof ValueType.Tensor, "ZipMap requires a FLOAT input");
        return annotated(FittedValues.zipMap(node.getInput(0), node.getOutput(0), (ValueType.Tensor) input, keys), outputs);
    }

    private static ValueOperation dictVectorizer(NodeProto node, Map<String, ValueType> outputs, ValueType input) {
        var keys = mapKeys(node, "int64_vocabulary", "string_vocabulary");
        require(input instanceof ValueType.Associative, "DictVectorizer requires a map input");
        var annotation = outputs.get(node.getOutput(0));
        boolean matrix = (annotation instanceof ValueType.Tensor || annotation instanceof ValueType.Text)
                && shape(annotation).isRanked() && shape(annotation).rank() == 2;
        return annotated(FittedValues.dictVectorizer(node.getInput(0), node.getOutput(0), (ValueType.Associative) input,
                keys, matrix), outputs);
    }

    private static ValueOperation castMap(NodeProto node, Map<String, ValueType> outputs, ValueType input) {
        require(input instanceof ValueType.Associative, "CastMap requires an INT64 map to FLOAT or STRING");
        var attrs = attributes(node, Map.of("cast_to", AttributeType.STRING, "map_form", AttributeType.STRING,
                "max_map", AttributeType.INT));
        var cast = string(attrs, "cast_to", "TO_FLOAT");
        var format = switch (cast) {
            case "TO_FLOAT" -> ProjectionType.FLOAT32;
            case "TO_INT64" -> ProjectionType.INT64;
            case "TO_STRING" -> ProjectionType.TEXT;
            default -> throw new IllegalArgumentException("Invalid CastMap cast_to: " + cast);
        };
        var form = string(attrs, "map_form", "DENSE");
        require(form.equals("DENSE") || form.equals("SPARSE"), "Invalid CastMap map_form: " + form);
        var size = form.equals("SPARSE") ? OptionalLong.of(number(attrs, "max_map", 1)) : OptionalLong.empty();
        return annotated(FittedValues.castMap(node.getInput(0), node.getOutput(0), (ValueType.Associative) input,
                format, size), outputs);
    }

    private static FittedValues.Vocabulary mapKeys(NodeProto node, String intsName, String stringsName) {
        var attrs = attributes(node, Map.of(intsName, AttributeType.INTS, stringsName, AttributeType.STRINGS));
        require(attrs.size() == 1, node.getOpType() + " requires exactly one key attribute");
        return attrs.containsKey(intsName) ? new FittedValues.IntegerKeys(attrs.get(intsName).getIntsList())
                : new FittedValues.TextKeys(strings(attrs.get(stringsName)));
    }

    private static ValueOperation category(NodeProto node, Map<String, ValueType> outputs, ValueType input) {
        var attrs = attributes(node, Map.of("cats_strings", AttributeType.STRINGS, "cats_int64s", AttributeType.INTS,
                "default_string", AttributeType.STRING, "default_int64", AttributeType.INT));
        var words = strings(required(attrs, "cats_strings"));
        var numbers = required(attrs, "cats_int64s").getIntsList();
        var output = categoryOutput(input, attrs, "CategoryMapper");
        return annotated(output == LabelType.TEXT
                ? FittedValues.categoryText(node.getInput(0), node.getOutput(0), shape(input), numbers, words,
                        string(attrs, "default_string", "_Unused"))
                : FittedValues.categoryCodes(node.getInput(0), node.getOutput(0), shape(input), words, numbers,
                        number(attrs, "default_int64", -1)), outputs);
    }

    private static LabelType categoryOutput(ValueType input, Map<String, AttributeProto> attrs, String op) {
        if (LabelType.TEXT.matches(input)) {
            require(!attrs.containsKey("default_string"), op + " default type must match its INT64 output");
            return LabelType.INT64;
        }
        require(LabelType.INT64.matches(input) && !attrs.containsKey("default_int64"),
                op + " expects a STRING or INT64 tensor and a default matching the output type");
        return LabelType.TEXT;
    }

    private enum LabelType {
        TEXT(TensorProto.DataType.STRING), INT16(TensorProto.DataType.INT16), INT32(TensorProto.DataType.INT32),
        INT64(TensorProto.DataType.INT64), FLOAT32(TensorProto.DataType.FLOAT), FLOAT64(TensorProto.DataType.DOUBLE);

        private final TensorProto.DataType onnx;
        LabelType(TensorProto.DataType onnx) { this.onnx = onnx; }
        int number() { return onnx.getNumber(); }
        ValueType valueType(Shape shape) { return OnnxValueTypes.readTensor(number(), shape); }
        boolean matches(ValueType type) {
            return this == TEXT ? type instanceof ValueType.Text
                    : type instanceof ValueType.Tensor && OnnxValueTypes.dtype(type) == number();
        }

        static LabelType of(int dtype) {
            for (var type : values()) if (type.number() == dtype) return type;
            throw new IllegalArgumentException("Unsupported LabelEncoder tensor attribute dtype: " + dtype);
        }
    }

    private record LabelVector(LabelType kind, List<Long> numbers, List<String> words) {
        FittedValues.LabelValues table() {
            return kind == LabelType.TEXT ? new FittedValues.TextLabels(words)
                    : new FittedValues.NumericLabels(FittedValues.LabelNumber.valueOf(kind.name()), numbers);
        }

        int size() { return kind == LabelType.TEXT ? words.size() : numbers.size(); }
    }

    private static ValueOperation label(NodeProto node, long opset, Map<String, ValueType> outputs, ValueType input) {
        if (opset == 1) return legacyLabel(node, outputs, input);
        var schema = new HashMap<>(LABEL_ATTRIBUTES);
        if (opset >= 4) for (String prefix : List.of("keys", "values", "default")) schema.put(prefix + "_tensor", AttributeType.TENSOR);
        var attrs = attributes(node, schema);
        var keys = labelVector(attrs, "keys");
        var values = labelVector(attrs, "values");
        var fallback = labelDefault(attrs, values.kind());
        require(keys.kind().matches(input), "LabelEncoder key type must match its input");
        require(keys.size() == values.size(), "LabelEncoder keys and values must have equal length");
        return labelOperation(node, outputs, input, keys, values, fallback, opset < 4 && keys.kind() == LabelType.FLOAT32);
    }

    private static ValueOperation legacyLabel(NodeProto node, Map<String, ValueType> outputs, ValueType input) {
        var attrs = attributes(node, Map.of("classes_strings", AttributeType.STRINGS,
                "default_string", AttributeType.STRING, "default_int64", AttributeType.INT));
        var classes = strings(required(attrs, "classes_strings"));
        var output = categoryOutput(input, attrs, "LabelEncoder");
        var indexes = new ArrayList<Long>(classes.size());
        for (long i = 0; i < classes.size(); i++) indexes.add(i);
        var words = new LabelVector(LabelType.TEXT, List.of(), output == LabelType.INT64 ? classes.reversed() : classes);
        var numbers = new LabelVector(LabelType.INT64, output == LabelType.INT64 ? indexes.reversed() : indexes, List.of());
        return labelOperation(node, outputs, input, output == LabelType.TEXT ? numbers : words,
                output == LabelType.TEXT ? words : numbers, labelDefault(attrs, output), false);
    }

    private static LabelVector labelVector(Map<String, AttributeProto> attrs, String prefix) {
        var strings = attrs.get(prefix + "_strings");
        var integers = attrs.get(prefix + "_int64s");
        var floats = attrs.get(prefix + "_floats");
        var tensor = attrs.get(prefix + "_tensor");
        require((strings == null ? 0 : 1) + (integers == null ? 0 : 1) + (floats == null ? 0 : 1) + (tensor == null ? 0 : 1) == 1,
                "LabelEncoder requires exactly one " + prefix + " attribute");
        if (strings != null) return new LabelVector(LabelType.TEXT, List.of(), strings(strings));
        if (integers != null) return new LabelVector(LabelType.INT64, integers.getIntsList(), List.of());
        if (floats != null) return new LabelVector(LabelType.FLOAT32,
                floats.getFloatsList().stream().map(v -> (long) Float.floatToRawIntBits(v)).toList(), List.of());
        return labelTensor(tensor.getT(), false);
    }

    private static LabelVector labelTensor(TensorProto tensor, boolean single) {
        var kind = LabelType.of(tensor.getDataType());
        require((single && tensor.getDimsCount() == 0) || tensor.getDimsCount() == 1
                        && tensor.getDims(0) >= 0 && tensor.getDims(0) <= Integer.MAX_VALUE,
                "LabelEncoder tensor attributes must be addressable rank-one vectors (or a scalar default)");
        int count = tensor.getDimsCount() == 0 ? 1 : (int) tensor.getDims(0);
        if (kind == LabelType.TEXT) {
            require(tensor.getDataLocation() == TensorProto.DataLocation.DEFAULT && tensor.getExternalDataCount() == 0
                            && !tensor.hasSegment() && !tensor.hasRawData() && tensor.getUnknownFields().asMap().isEmpty()
                            && tensor.getFloatDataCount() == 0 && tensor.getDoubleDataCount() == 0 && tensor.getInt32DataCount() == 0
                            && tensor.getInt64DataCount() == 0 && tensor.getUint64DataCount() == 0 && tensor.getStringDataCount() == count
                            && tensor.getStringDataList().stream().allMatch(ByteString::isValidUtf8),
                    "Invalid LabelEncoder string tensor payload");
            return new LabelVector(kind, List.of(), tensor.getStringDataList().stream().map(ByteString::toStringUtf8).toList());
        }
        var format = OnnxTensor.of(kind.number());
        require(count <= Integer.MAX_VALUE / format.width, "LabelEncoder tensor attribute is too large");
        var bytes = ByteBuffer.wrap(format.initializer(tensor, count * format.width)).order(ByteOrder.nativeOrder());
        var values = new ArrayList<Long>(count);
        for (int i = 0; i < count; i++) {
            long bits = switch (kind) {
                case INT16, INT32, FLOAT32 -> bytes.getInt();
                case INT64, FLOAT64 -> bytes.getLong();
                default -> throw new AssertionError(kind);
            };
            values.add(bits);
        }
        return new LabelVector(kind, values, List.of());
    }

    private static LabelVector labelDefault(Map<String, AttributeProto> attrs, LabelType kind) {
        var tensor = attrs.get("default_tensor");
        String matching = switch (kind) {
            case TEXT -> "default_string";
            case INT64 -> "default_int64";
            case FLOAT32 -> "default_float";
            default -> "";
        };
        require(attrs.keySet().stream().filter(n -> n.startsWith("default_")).allMatch(
                n -> tensor == null ? n.equals(matching) : n.equals("default_tensor")),
                "LabelEncoder accepts only one default attribute matching its output type");
        if (tensor != null) {
            var result = labelTensor(tensor.getT(), true);
            require(result.size() == 1 && result.kind() == kind, "LabelEncoder default_tensor must match the output dtype and contain one value");
            return result;
        }
        if (kind == LabelType.TEXT) return new LabelVector(kind, List.of(), List.of(string(attrs, "default_string", "_Unused")));
        long bits = switch (kind) {
            case FLOAT32 -> Float.floatToRawIntBits(attrs.containsKey("default_float") ? attrs.get("default_float").getF() : -0.0f);
            case FLOAT64 -> Double.doubleToRawLongBits(-0.0);
            default -> number(attrs, "default_int64", -1);
        };
        return new LabelVector(kind, List.of(bits), List.of());
    }

    private static ValueOperation labelOperation(NodeProto node, Map<String, ValueType> outputs, ValueType input,
                                                 LabelVector keys, LabelVector values, LabelVector fallback, boolean bitwise) {
        var equality = bitwise ? FloatingKeyEquality.STORED_BITS : FloatingKeyEquality.NUMERIC_WITH_NAN;
        return annotated(FittedValues.encodeLabels(node.getInput(0), node.getOutput(0), input,
                keys.table(), values.table(), fallback.table(), equality), outputs);
    }

    static NodeProto.Builder write(ValueOperation step, List<String> inputs, List<String> outputs,
                                   Supplier<String> fresh, Consumer<NodeProto.Builder> emit) {
        var kind = step.kind();
        var node = NodeProto.newBuilder().setOpType(op(kind)).addAllInput(inputs).addAllOutput(outputs);
        if (!domain(kind).isEmpty()) node.setDomain(domain(kind));
        var numbers = step.integers();
        var words = step.text();
        switch (kind) {
            case TEXT_CONCAT, TEXT_EQUAL -> { }
            case TEXT_REGEX_FULL_MATCH -> node.addAttribute(stringAttr("pattern", words.getFirst()));
            case TEXT_SPLIT -> {
                if (!words.getFirst().isEmpty()) node.addAttribute(stringAttr("delimiter", words.getFirst()));
                if (numbers.getFirst() >= 0) node.addAttribute(intAttr("maxsplit", numbers.getFirst()));
            }
            case TEXT_NORMALIZER -> {
                node.addAttribute(stringAttr("case_change_action", words.get(0)));
                node.addAttribute(intAttr("is_case_sensitive", numbers.getFirst()));
                if (!words.get(1).isEmpty()) node.addAttribute(stringAttr("locale", words.get(1)));
                if (words.size() > 2) node.addAttribute(stringsAttr("stopwords", words.subList(2, words.size())));
            }
            case ML_ZIP_MAP -> writeKeys(node, step, "classlabels_int64s", "classlabels_strings");
            case ML_DICT_VECTORIZER -> writeKeys(node, step, "int64_vocabulary", "string_vocabulary");
            case ML_CAST_MAP -> {
                node.addAttribute(stringAttr("cast_to", words.getFirst()));
                if (numbers.getFirst() >= 0) {
                    node.addAttribute(stringAttr("map_form", "SPARSE"));
                    node.addAttribute(intAttr("max_map", numbers.getFirst()));
                }
            }
            case ML_CATEGORY_MAPPER -> {
                boolean textOutput = step.outputs().getFirst().type() instanceof ValueType.Text;
                int size = Math.min(words.size(), numbers.size());
                node.addAttribute(stringsAttr("cats_strings", words.subList(0, size)));
                node.addAttribute(intsAttr("cats_int64s", numbers.subList(0, size)));
                node.addAttribute(textOutput ? stringAttr("default_string", words.getLast()) : intAttr("default_int64", numbers.getLast()));
            }
            case ML_LABEL_ENCODER -> {
                boolean bitwise = bitwiseFloatKeys(step);
                if (bitwise) {
                    // LabelEncoder-4 treats all floating NaNs alike and merges signed zeros.
                    // Looking up the integral bit pattern preserves LabelEncoder-2 semantics
                    // even when the same model needs a newer ML opset.
                    var bits = fresh.get();
                    emit.accept(NodeProto.newBuilder().setOpType("BitCast").addInput(inputs.getFirst()).addOutput(bits)
                            .addAttribute(intAttr("to", OnnxTensor.INT32.number)));
                    node.setInput(0, bits);
                }
                writeLabel(node, step, bitwise);
            }
            case ML_TEXT_ONE_HOT_ENCODER -> {
                node.addAttribute(stringsAttr("cats_strings", words));
                node.addAttribute(intAttr("zeros", numbers.getFirst()));
            }
            default -> throw new IllegalArgumentException("Unsupported native operator: " + kind);
        }
        return node;
    }

    private static void writeKeys(NodeProto.Builder node, ValueOperation step, String intsName, String stringsName) {
        var words = step.text();
        node.addAttribute(words.getFirst().equals(KeyType.STRING.name()) ? stringsAttr(stringsName, words.subList(1, words.size()))
                : intsAttr(intsName, step.integers()));
    }

    private static void writeLabel(NodeProto.Builder node, ValueOperation step, boolean bitwise) {
        var words = step.text();
        var numbers = step.integers();
        int size = Math.toIntExact(numbers.get(0));
        var keyKind = bitwise ? LabelType.INT32 : LabelType.valueOf(words.get(0));
        var valueKind = LabelType.valueOf(words.get(1));
        int valueStart = keyKind == LabelType.TEXT ? 2 : 2 + size;
        int valueWordStart = keyKind == LabelType.TEXT ? 2 + size : 2;
        node.addAttribute(labelAttr("keys_tensor", keyKind, size, numbers, 2, words, 2));
        node.addAttribute(labelAttr("values_tensor", valueKind, size, numbers, valueStart, words, valueWordStart));
        node.addAttribute(labelAttr("default_tensor", valueKind, 1, numbers,
                valueKind == LabelType.TEXT ? valueStart : valueStart + size, words,
                valueKind == LabelType.TEXT ? valueWordStart + size : valueWordStart));
    }

    private static AttributeProto.Builder labelAttr(String name, LabelType kind, int size, List<Long> numbers, int bitsStart,
                                                     List<String> words, int wordStart) {
        var tensor = TensorProto.newBuilder().setDataType(kind.number()).addDims(size);
        for (int i = 0; i < size; i++) {
            switch (kind) {
                case TEXT -> tensor.addStringData(ByteString.copyFromUtf8(words.get(wordStart + i)));
                case INT16, INT32 -> tensor.addInt32Data(numbers.get(bitsStart + i).intValue());
                case INT64 -> tensor.addInt64Data(numbers.get(bitsStart + i));
                case FLOAT32 -> tensor.addFloatData(Float.intBitsToFloat(numbers.get(bitsStart + i).intValue()));
                case FLOAT64 -> tensor.addDoubleData(Double.longBitsToDouble(numbers.get(bitsStart + i)));
            }
        }
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.TENSOR).setT(tensor);
    }

    private static AttributeProto.Builder stringAttr(String name, String value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.STRING).setS(ByteString.copyFromUtf8(value));
    }

    private static AttributeProto.Builder stringsAttr(String name, List<String> values) {
        var attr = AttributeProto.newBuilder().setName(name).setType(AttributeType.STRINGS);
        for (var value : values) attr.addStrings(ByteString.copyFromUtf8(value));
        return attr;
    }

    private static AttributeProto.Builder intAttr(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INT).setI(value);
    }

    private static AttributeProto.Builder intsAttr(String name, List<Long> values) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INTS).addAllInts(values);
    }

    private static Map<String, AttributeProto> attributes(NodeProto node, Map<String, AttributeType> allowed) {
        return OnnxMl.attributes(node.getOpType(), node, allowed);
    }

    private static AttributeProto required(Map<String, AttributeProto> attrs, String name) {
        var attr = attrs.get(name);
        require(attr != null, "Missing ONNX attribute: " + name);
        return attr;
    }

    private static long number(Map<String, AttributeProto> attrs, String name, long fallback) {
        var attr = attrs.get(name);
        return attr == null ? fallback : attr.getI();
    }

    private static String string(Map<String, AttributeProto> attrs, String name, String fallback) {
        var attr = attrs.get(name);
        return attr == null ? fallback : attr.getS().toStringUtf8();
    }

    private static List<String> strings(AttributeProto attr) {
        return attr.getStringsList().stream().map(ByteString::toStringUtf8).toList();
    }

    private static Shape textShape(ValueType input, String op) {
        require(input instanceof ValueType.Text, op + " requires STRING input(s)");
        return ((ValueType.Text) input).shape();
    }

    private static ValueOperation annotated(ValueOperation op, Map<String, ValueType> annotations) {
        List<Port> ports = null;
        for (int i = 0; i < op.outputs().size(); i++) {
            var port = op.outputs().get(i);
            var inferred = annotatedType(port.name(), port.type(), annotations.get(port.name()));
            if (inferred == port.type()) continue;
            if (ports == null) ports = new ArrayList<>(op.outputs());
            ports.set(i, new Port(port.name(), inferred));
        }
        return ports == null ? op : new ValueOperation(op.kind(), op.inputs(), ports, op.integers(), op.text());
    }

    private static ValueType annotatedType(String name, ValueType inferred, ValueType annotation) {
        if (annotation == null) return inferred;
        require(inferred.accepts(annotation), "Incompatible type of " + name + ": " + annotation + "; expected " + inferred);
        if (!(inferred instanceof ValueType.Text || inferred instanceof ValueType.Tensor)) return inferred;
        var a = shape(inferred);
        if (!a.isRanked()) return annotation;
        var b = shape(annotation);
        if (!b.isRanked() || a.equals(b) || a.isFullyStatic()) return inferred;
        var axes = new Dimension[a.rank()];
        for (int axis = 0; axis < axes.length; axis++) {
            axes[axis] = a.dimension(axis) instanceof StaticDimension || !(b.dimension(axis) instanceof StaticDimension)
                    ? a.dimension(axis) : b.dimension(axis);
        }
        return withShape(inferred, Shape.ofDimensions(axes));
    }
}
