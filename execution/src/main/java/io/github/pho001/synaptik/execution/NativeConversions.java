package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueType.ComplexPrecision;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.math.BigDecimal;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/** Host operators that convert text and reinterpret exact complex tensor bits. */
final class NativeConversions {
    private static final ValueLayout.OfInt INT = ValueLayout.JAVA_INT_UNALIGNED;
    private static final ValueLayout.OfLong LONG = ValueLayout.JAVA_LONG_UNALIGNED;
    private static final ValueLayout.OfShort SHORT = ValueLayout.JAVA_SHORT_UNALIGNED;
    private static final ValueLayout.OfFloat FLOAT = ValueLayout.JAVA_FLOAT_UNALIGNED;
    private static final ValueLayout.OfDouble DOUBLE = ValueLayout.JAVA_DOUBLE_UNALIGNED;

    private NativeConversions() {}

    static List<? extends Value> execute(ValueOperation operation, List<Value> inputs) {
        Value input = inputs.getFirst();
        var output = operation.outputs().getFirst().type();
        return List.of(switch (operation.kind()) {
            case VALUE_CAST, VALUE_CAST_LIKE -> cast(input, output, operation);
            case VALUE_BITCAST -> bitCast(input, output);
            case ML_TEXT_FEATURE_EXTRACTOR -> features((StringTensorValue) input, inputs.get(1));
            case TEXT_TF_IDF -> tfIdf(input, operation);
            default -> throw new IllegalArgumentException("Not a native conversion: " + operation.kind());
        });
    }

    private static Value cast(Value input, ValueType output, ValueOperation operation) {
        if (output instanceof ValueType.Text) return input instanceof StringTensorValue ? input : toText((HostValue) input);
        var text = (StringTensorValue) input;
        var descriptor = ((ValueType.Tensor) output).descriptor().withShape(text.shape());
        return fromText(text, descriptor, operation.integers().get(1) != 0,
                operation.text().isEmpty() ? "up" : operation.text().getFirst());
    }

    private static StringTensorValue toText(HostValue input) {
        var descriptor = input.descriptor();
        var data = input.data();
        var encoded = descriptor.encodedDataType().orElse(null);
        var format = LowFloat.of(descriptor.dataType(), encoded);
        var output = new String[Math.toIntExact(descriptor.shape().elementCount())];
        for (int i = 0; i < output.length; i++) {
            output[i] = switch (descriptor.dataType()) {
                case INT32 -> encoded == null ? Integer.toString(data.getAtIndex(INT, i))
                        : floatText(format.decode(data.getAtIndex(INT, i)));
                case INT64 -> encoded == null ? Long.toString(data.getAtIndex(LONG, i))
                        : Long.toUnsignedString(data.getAtIndex(LONG, i));
                case BOOL -> data.get(ValueLayout.JAVA_BYTE, i) == 0 ? "False" : "True";
                case FLOAT16 -> floatText(Float16Bits.toFloat(data.getAtIndex(SHORT, i)));
                case BFLOAT16 -> floatText(BFloat16Bits.toFloat(data.getAtIndex(SHORT, i)));
                case FLOAT8_E4M3, FLOAT8_E5M2 -> floatText(format.decode(Byte.toUnsignedInt(data.get(ValueLayout.JAVA_BYTE, i))));
                case FLOAT32 -> floatText(data.getAtIndex(FLOAT, i));
                case FLOAT64 -> plain(Double.toString(data.getAtIndex(DOUBLE, i)));
                default -> throw new IllegalArgumentException("Unsupported ONNX Cast dtype: " + descriptor);
            };
        }
        return StringTensorValue.adoptCanonical(descriptor.shape(), output);
    }

    private static String floatText(float value) { return plain(Float.toString(value)); }

    private static String plain(String text) {
        return switch (text) {
            case "Infinity" -> "INF";
            case "-Infinity" -> "-INF";
            default -> text.indexOf('E') < 0 ? text : new BigDecimal(text).stripTrailingZeros().toPlainString();
        };
    }

    private static HostValue fromText(StringTensorValue input, TensorDescriptor descriptor, boolean saturate, String rounding) {
        var bytes = new byte[HostValue.byteLength(descriptor)];
        var data = MemorySegment.ofArray(bytes);
        var encoded = descriptor.encodedDataType().orElse(null);
        var narrow = descriptor.narrowInteger().orElse(null);
        var format = LowFloat.of(descriptor.dataType(), encoded);
        var strings = input.strings();
        for (int i = 0; i < strings.size(); i++) {
            String text = strings.get(i).strip();
            try {
                switch (descriptor.dataType()) {
                    case BOOL -> data.set(ValueLayout.JAVA_BYTE, i, (byte) (booleanValue(text) ? 1 : 0));
                    case INT32 -> {
                        if (format != null) data.setAtIndex(INT, i, format.encode(parseDouble(text), saturate, rounding));
                        else {
                            long value = parseInteger(text, narrow != null && !narrow.signed());
                            int min = narrow != null ? narrow.minValue() : Integer.MIN_VALUE;
                            int max = narrow != null ? narrow.maxValue() : Integer.MAX_VALUE;
                            if (value < min || value > max)
                                throw new NumberFormatException("Out of range");
                            data.setAtIndex(INT, i, (int) value);
                        }
                    }
                    case INT64 -> {
                        long value = parseInteger(text, encoded != null);
                        if (encoded == EncodedDataType.UINT32 && value >>> Integer.SIZE != 0)
                            throw new NumberFormatException("Out of range");
                        data.setAtIndex(LONG, i, value);
                    }
                    case FLOAT16 -> data.setAtIndex(SHORT, i, Float16Bits.fromDouble(parseDouble(text)));
                    case BFLOAT16 -> data.setAtIndex(SHORT, i, BFloat16Bits.fromFloat(parseFloat(text)));
                    case FLOAT8_E4M3, FLOAT8_E5M2 -> data.set(ValueLayout.JAVA_BYTE, i, (byte) format.encode(parseDouble(text), saturate, rounding));
                    case FLOAT32 -> data.setAtIndex(FLOAT, i, parseFloat(text));
                    case FLOAT64 -> data.setAtIndex(DOUBLE, i, parseDouble(text));
                    default -> throw new IllegalArgumentException("Unsupported ONNX Cast dtype: " + descriptor);
                }
            } catch (NumberFormatException exception) {
                throw new IllegalArgumentException("Cannot cast string element " + i + " to " + descriptor, exception);
            }
        }
        return HostValue.adoptCanonical(descriptor, bytes);
    }

    private static long parseInteger(String text, boolean unsigned) {
        try {
            return unsigned ? Long.parseUnsignedLong(text) : Long.parseLong(text);
        } catch (NumberFormatException invalidInteger) {
            // ONNX leaves fractional-to-integer text conversion undefined; truncate towards zero.
            var decimal = new BigDecimal(text);
            long digits = (long) decimal.precision() - decimal.scale();
            if (decimal.signum() == 0 || digits <= 0) return 0;
            if (digits > 20) throw invalidInteger;
            var integer = decimal.toBigInteger();
            if (unsigned ? integer.signum() < 0 || integer.bitLength() > Long.SIZE : integer.bitLength() >= Long.SIZE)
                throw invalidInteger;
            return integer.longValue();
        }
    }

    private static boolean booleanValue(String text) {
        if (text.equalsIgnoreCase("true")) return true;
        if (text.equalsIgnoreCase("false")) return false;
        return parseDouble(text) != 0;
    }

    private static String floatingLiteral(String text) {
        if (text.equalsIgnoreCase("inf") || text.equalsIgnoreCase("+inf")) return "Infinity";
        if (text.equalsIgnoreCase("-inf")) return "-Infinity";
        if (text.equalsIgnoreCase("nan") || text.equalsIgnoreCase("+nan")) return "NaN";
        if (text.equalsIgnoreCase("-nan")) return "-NaN";
        return text;
    }

    private static float parseFloat(String text) { return Float.parseFloat(floatingLiteral(text)); }

    private static double parseDouble(String text) {
        String literal = floatingLiteral(text);
        return literal.equals("-NaN") ? Double.longBitsToDouble(0xfff8000000000000L) : Double.parseDouble(literal);
    }

    private static Value bitCast(Value input, ValueType output) {
        if (input instanceof ComplexTensorValue complex) {
            if (output instanceof ValueType.Complex) return input; // Equal bit widths imply identical complex precision.
            var target = ((ValueType.Tensor) output).descriptor().withShape(complex.shape());
            if (ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN) return complex.interleaved().reinterpret(target);
            var source = complex.interleaved().data();
            var bytes = new byte[HostValue.byteLength(target)];
            var destination = MemorySegment.ofArray(bytes);
            for (int i = 0; i < bytes.length / Long.BYTES; i++) {
                long real = Integer.toUnsignedLong(source.getAtIndex(INT, i * 2L));
                long imaginary = source.getAtIndex(INT, i * 2L + 1);
                destination.setAtIndex(LONG, i, real | imaginary << Integer.SIZE);
            }
            return HostValue.adoptCanonical(target, bytes);
        }
        var source = (HostValue) input;
        Shape shape = source.descriptor().shape();
        var storage = ComplexTensorValue.storage(ComplexPrecision.COMPLEX64, shape.elementCount());
        if (ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN) {
            return ComplexTensorValue.of(ComplexPrecision.COMPLEX64, shape, source.reinterpret(storage));
        }
        var bytes = new byte[HostValue.byteLength(storage)];
        var data = source.data();
        var destination = MemorySegment.ofArray(bytes);
        for (int i = 0; i < bytes.length / Long.BYTES; i++) {
            long lanes = data.getAtIndex(LONG, i);
            destination.setAtIndex(INT, i * 2L, (int) lanes);
            destination.setAtIndex(INT, i * 2L + 1, (int) (lanes >>> Integer.SIZE));
        }
        return ComplexTensorValue.of(ComplexPrecision.COMPLEX64, shape, HostValue.adoptCanonical(storage, bytes));
    }

    private static Value features(StringTensorValue input, Value indexValue) {
        var indices = StructuredNumericalValues.integers(indexValue, true, "ArrayFeatureExtractor indices");
        Shape shape = input.shape();
        if (shape.rank() == 0) throw new IllegalArgumentException("ArrayFeatureExtractor requires data with at least one axis");
        int requested = Math.toIntExact(indices.shape().elementCount());
        long width = ((StaticDimension) shape.dimension(shape.rank() - 1)).size();
        long[] result = new long[Math.max(2, shape.rank())];
        if (shape.rank() == 1) result[0] = 1;
        else for (int i = 0; i < shape.rank() - 1; i++) result[i] = ((StaticDimension) shape.dimension(i)).size();
        result[result.length - 1] = requested;
        var remap = new StructuredNumericalValues.Remap(input, Shape.of(result));
        int rows = requested == 0 ? 0 : remap.count() / requested;
        for (int i = 0; i < requested; i++) {
            long index = indices.at(i);
            if (index < 0) index += width;
            if (index < 0 || index >= width)
                throw new IllegalArgumentException("ArrayFeatureExtractor index " + index + " is out of bounds for extent " + width);
            for (int row = 0; row < rows; row++) remap.copy(input, Math.toIntExact(row * width + index), row * requested + i, 1);
        }
        return remap.finish();
    }

    private static HostValue tfIdf(Value input, ValueOperation operation) {
        var strings = input instanceof StringTensorValue string ? string : null;
        var numbers = strings == null ? StructuredNumericalValues.integers(input, false, "TfIdfVectorizer") : null;
        Shape shape = strings != null ? strings.shape() : numbers.shape();
        if (shape.rank() != 1 && shape.rank() != 2) throw new IllegalArgumentException("TfIdfVectorizer input must have rank one or two");
        var parameters = operation.integers();
        var text = operation.text();
        int countEnd = 5 + Math.toIntExact(parameters.get(3));
        int ngrams = Math.toIntExact(parameters.get(4));
        int indexEnd = countEnd + ngrams;
        var indexes = parameters.subList(countEnd, indexEnd);
        int poolStart = indexEnd + 1;
        int poolSize = strings != null ? text.size() - 1 : Math.toIntExact(parameters.get(indexEnd));
        int weightStart = strings != null ? indexEnd : poolStart + poolSize;
        int width = 0;
        for (long index : indexes) width = Math.max(width, Math.toIntExact(index + 1));
        int rows = shape.rank() == 1 ? 1 : Math.toIntExact(((StaticDimension) shape.dimension(0)).size());
        Shape outShape = shape.rank() == 1 ? Shape.of(width) : Shape.of(rows, width);
        var descriptor = new TensorDescriptor(DataType.FLOAT32, outShape);
        var bytes = new byte[HostValue.byteLength(descriptor)];
        if (rows == 0) return HostValue.adoptCanonical(descriptor, bytes);
        var data = MemorySegment.ofArray(bytes);
        int columns = Math.toIntExact(((StaticDimension) shape.dimension(shape.rank() - 1)).size());
        int min = (int) Math.min(Integer.MAX_VALUE, parameters.get(0));
        int max = (int) Math.min(countEnd - 5L, parameters.get(1));
        int maxDistance = Math.max(1, (columns - 1) / Math.max(1, min - 1));
        maxDistance = max < 2 ? 1 : (int) Math.min(maxDistance - 1L, parameters.get(2)) + 1;
        String mode = text.getFirst();
        var weights = mode.equals("TF") ? List.<Long>of() : parameters.subList(weightStart, parameters.size());
        var frequency = new long[ngrams];
        var next = new int[ngrams];
        var dictionary = new Trie();
        int id = 0;
        for (int j = 5; j < countEnd; j++) {
            int length = j - 4;
            int start = Math.toIntExact(parameters.get(j));
            int end = j + 1 == countEnd ? poolSize : Math.toIntExact(parameters.get(j + 1));
            if (length < min || length > max || length > columns) {
                id += (end - start) / length;
                continue;
            }
            for (; start < end; start += length) {
                Trie terminal = dictionary;
                for (int k = 0; k < length; k++) {
                    terminal = strings != null ? terminal.add(text.get(1 + start + k))
                            : terminal.add(parameters.get(poolStart + start + k));
                }
                next[id] = terminal.index;
                terminal.index = id++;
            }
        }
        if (dictionary.children == null && dictionary.numericChildren == null) maxDistance = 0;
        var tokens = strings != null ? strings.strings() : null;
        for (int row = 0; row < rows; row++) {
            if (row != 0) Arrays.fill(frequency, 0);
            int inputOffset = row * columns;
            int outputOffset = row * width;
            for (int distance = 1; distance <= maxDistance; distance++) {
                int minimum = distance == 1 ? min : Math.max(2, min);
                long stop = columns - (minimum - 1L) * distance;
                for (int start = 0; start < stop; start++) {
                    var match = dictionary;
                    long column = start;
                    for (int length = 1; length <= max && column < columns; length++, column += distance) {
                        int coordinate = inputOffset + (int) column;
                        match = tokens != null ? match.follow(tokens.get(coordinate)) : match.follow(numbers.at(coordinate));
                        if (match == null) break;
                        if (length >= minimum) {
                            for (int ngram = match.index; ngram >= 0; ngram = next[ngram]) frequency[ngram]++;
                        }
                    }
                }
            }
            for (int ngram = 0; ngram < ngrams; ngram++) {
                long hits = frequency[ngram];
                float weight = weights.isEmpty() ? 1 : Float.intBitsToFloat(weights.get(ngram).intValue());
                float contribution = switch (mode) {
                    case "TF" -> hits;
                    case "IDF" -> hits == 0 ? 0 : weight;
                    case "TFIDF" -> hits * weight;
                    default -> throw new IllegalArgumentException("Unknown TfIdfVectorizer mode: " + mode);
                };
                int coordinate = outputOffset + indexes.get(ngram).intValue();
                data.setAtIndex(FLOAT, coordinate, data.getAtIndex(FLOAT, coordinate) + contribution);
            }
        }
        return HostValue.adoptCanonical(descriptor, bytes);
    }

    private static final class Trie {
        private Map<String, Trie> children;
        private TreeMap<Long, Trie> numericChildren;
        private long[] numericKeys;
        private Trie[] numericBranches;
        private int index = -1;

        Trie add(String value) {
            if (children == null) children = new HashMap<>();
            return children.computeIfAbsent(value, ignored -> new Trie());
        }

        Trie follow(String value) { return children == null ? null : children.get(value); }

        Trie add(Long value) {
            if (numericChildren == null) numericChildren = new TreeMap<>();
            return numericChildren.computeIfAbsent(value, ignored -> new Trie());
        }

        Trie follow(long value) {
            if (numericChildren != null) {
                // Compile a branch once so repeated lookups do not allocate boxed token keys.
                numericKeys = new long[numericChildren.size()];
                numericBranches = new Trie[numericChildren.size()];
                int i = 0;
                for (var edge : numericChildren.entrySet()) {
                    numericKeys[i] = edge.getKey();
                    numericBranches[i++] = edge.getValue();
                }
                numericChildren = null;
            }
            if (numericKeys == null) return null;
            int i = Arrays.binarySearch(numericKeys, value);
            return i < 0 ? null : numericBranches[i];
        }
    }

    // Raw ONNX float codes use a signed exponent/mantissa encoding except for unsigned E8M0.
    private enum LowFloat {
        E4M3FN(3, 7, 0x80, 0x7e, 0x7f), E4M3FNUZ(3, 8, 0x80, 0x7f, 0x80),
        E5M2(2, 15, 0x80, 0x7b, 0x7e), E5M2FNUZ(2, 16, 0x80, 0x7f, 0x80),
        E2M1(EncodedDataType.FLOAT4E2M1), E2M3(EncodedDataType.FLOAT6E2M3), E3M2(EncodedDataType.FLOAT6E3M2),
        E8M0(0, 127, 0, 0xfe, 0xff);

        private final int fraction, bias, sign, max, nan;

        LowFloat(EncodedDataType format) {
            this(format.finiteFloatFractionBits(), format.finiteFloatExponentBias(), 1 << (format.bitWidth() - 1),
                    (1 << (format.bitWidth() - 1)) - 1, 1 << (format.bitWidth() - 1));
        }

        LowFloat(int fraction, int bias, int sign, int max, int nan) {
            this.fraction = fraction;
            this.bias = bias;
            this.sign = sign;
            this.max = max;
            this.nan = nan;
        }

        static LowFloat of(DataType carrier, EncodedDataType encoded) {
            if (encoded != null) return encoded.unsigned() ? null : of(encoded);
            return switch (carrier) {
                case FLOAT8_E4M3 -> E4M3FN;
                case FLOAT8_E5M2 -> E5M2;
                default -> null;
            };
        }

        static LowFloat of(EncodedDataType type) {
            return switch (type) {
                case FLOAT8E4M3FN -> E4M3FN;
                case FLOAT8E4M3FNUZ -> E4M3FNUZ;
                case FLOAT8E5M2 -> E5M2;
                case FLOAT8E5M2FNUZ -> E5M2FNUZ;
                case FLOAT4E2M1 -> E2M1;
                case FLOAT6E2M3 -> E2M3;
                case FLOAT6E3M2 -> E3M2;
                case FLOAT8E8M0 -> E8M0;
                default -> throw new IllegalArgumentException("Not an ONNX low-precision float: " + type);
            };
        }

        private boolean finiteOnly() { return sign != 0x80; }
        private boolean unsignedZero() { return !finiteOnly() && nan == sign; }

        float decode(int bits) {
            if (this == E8M0) return bits == nan ? Float.NaN : Math.scalb(1.0f, bits - bias);
            int code = bits & (sign - 1);
            if (unsignedZero() && bits == nan) return Float.NaN;
            if (!finiteOnly() && code > max) {
                if (this == E5M2 && code == max + 1) return bits == code ? Float.POSITIVE_INFINITY : Float.NEGATIVE_INFINITY;
                return Float.NaN;
            }
            int exponent = code >> fraction;
            int mantissa = code & ((1 << fraction) - 1);
            if (exponent != 0) mantissa |= 1 << fraction;
            float value = Math.scalb((float) mantissa, Math.max(1, exponent) - bias - fraction);
            return code == bits ? value : -value;
        }

        int encode(double value, boolean saturate, String rounding) {
            if (this == E8M0) return exponentOnly(value, saturate, rounding);
            int signBits = Double.doubleToRawLongBits(value) < 0 ? sign : 0;
            if (Double.isNaN(value)) return unsignedZero() || finiteOnly() ? nan : nan | signBits;
            double magnitude = Math.abs(value);
            int exponent = Math.max(1 - bias, Math.getExponent(magnitude));
            int code;
            if (exponent > (max >> fraction) - bias) code = max + 1;
            else {
                int rounded = (int) Math.rint(Math.scalb(magnitude, fraction - exponent));
                code = ((exponent + bias - 1) << fraction) + rounded;
            }
            if (code > max) {
                if (saturate || finiteOnly()) code = max;
                else if (unsignedZero()) return nan;
                else code = max + 1;
            }
            return unsignedZero() && code == 0 ? 0 : code | signBits;
        }

        private int exponentOnly(double value, boolean saturate, String rounding) {
            if (Double.isNaN(value)) return nan;
            if (Double.isInfinite(value)) return saturate ? max : nan;
            if (value < Math.scalb(1.0, -bias)) return saturate || !rounding.equals("nearest") ? 0 : nan;
            int exponent = Math.getExponent(value);
            int code = exponent + bias;
            double lower = Math.scalb(1.0, exponent);
            if (rounding.equals("up") && value > lower || rounding.equals("nearest") && value / lower >= 1.5) code++;
            return code <= max ? code : saturate ? max : nan;
        }
    }
}
