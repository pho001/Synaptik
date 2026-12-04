package io.github.pho001.synaptik.execution;

import com.google.re2j.Pattern;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.IntUnaryOperator;

/** Host operators whose values have no tensor-provider representation. */
final class StructuredText {
    private static final TensorDescriptor FLOAT_SCALAR = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());

    private StructuredText() {}

    static List<? extends Value> execute(ValueOperation step, List<Value> inputs) {
        return switch (step.kind()) {
            case TEXT_CONCAT -> List.of(binary(text(inputs.get(0)), text(inputs.get(1)), false));
            case TEXT_EQUAL -> List.of(binary(text(inputs.get(0)), text(inputs.get(1)), true));
            case TEXT_REGEX_FULL_MATCH -> List.of(regex(text(inputs.get(0)), step.text().getFirst()));
            case TEXT_SPLIT -> split(text(inputs.get(0)), step.text().getFirst(), step.integers().getFirst());
            case TEXT_NORMALIZER -> List.of(normalize(step, text(inputs.get(0))));
            case ML_ZIP_MAP -> List.of(zipMap(step, (HostValue) inputs.get(0)));
            case ML_DICT_VECTORIZER -> List.of(dictVectorizer(step, (MapValue) inputs.get(0)));
            case ML_CAST_MAP -> List.of(castMap(step, (MapValue) inputs.get(0)));
            case ML_CATEGORY_MAPPER -> List.of(category(step, inputs.get(0)));
            case ML_LABEL_ENCODER -> List.of(label(step, inputs.get(0)));
            case ML_TEXT_ONE_HOT_ENCODER -> List.of(oneHotEncoder(step, text(inputs.get(0))));
            case MAP_PACK -> List.of(mapPack(step, (MapValue) inputs.getFirst()));
            case MAP_PROJECTION_INDICES -> List.of(mapProjectionIndices(step, (MapValue) inputs.getFirst()));
            case MAP_UNPACK_GRADIENT -> List.of(mapUnpackGradient(step, (MapValue) inputs.getFirst(), (HostValue) inputs.get(1)));
            default -> throw new IllegalArgumentException("Not a text or map operation: " + step.kind());
        };
    }

    private static StringTensorValue text(Value value) { return (StringTensorValue) value; }

    private static Value binary(StringTensorValue left, StringTensorValue right, boolean equal) {
        var a = left.shape().toLongArray();
        var b = right.shape().toLongArray();
        long[] sizes = new long[Math.max(a.length, b.length)];
        for (int i = 0; i < sizes.length; i++) {
            long x = alignedExtent(a, sizes.length, i), y = alignedExtent(b, sizes.length, i);
            require(x == y || x == 1 || y == 1, "Incompatible string broadcast shapes");
            sizes[i] = x == 1 ? y : x;
        }
        var shape = Shape.of(sizes);
        int count = Math.toIntExact(shape.elementCount());
        if (count == 0) return equal ? bools(shape, new byte[0]) : StringTensorValue.of(shape, List.of());
        boolean aligned = Arrays.equals(a, b);
        long[] aStrides = aligned ? null : strides(a, sizes.length), bStrides = aligned ? null : strides(b, sizes.length);
        var xs = left.strings();
        var ys = right.strings();
        if (equal) {
            var result = new byte[count];
            for (int i = 0; i < count; i++) {
                long pair = aligned ? indexPair(i, i) : broadcastIndices(i, sizes, aStrides, bStrides);
                result[i] = (byte) (xs.get((int) (pair >>> 32)).equals(ys.get((int) pair)) ? 1 : 0);
            }
            return bools(shape, result);
        }
        var result = new String[count];
        for (int i = 0; i < count; i++) {
            long pair = aligned ? indexPair(i, i) : broadcastIndices(i, sizes, aStrides, bStrides);
            result[i] = xs.get((int) (pair >>> 32)).concat(ys.get((int) pair));
        }
        return StringTensorValue.adoptCanonical(shape, result);
    }

    private static long alignedExtent(long[] shape, int rank, int axis) {
        int index = axis - (rank - shape.length);
        return index < 0 ? 1 : shape[index];
    }

    private static long[] strides(long[] shape, int rank) {
        var strides = new long[rank];
        for (int i = shape.length - 1, axis = rank - 1, stride = 1; i >= 0; i--, axis--) {
            if (shape[i] != 1) strides[axis] = stride;
            if (i != 0) stride = Math.toIntExact(stride * shape[i]);
        }
        return strides;
    }

    private static long broadcastIndices(int flat, long[] sizes, long[] left, long[] right) {
        int a = 0, b = 0;
        for (int axis = sizes.length - 1; axis >= 0 && flat != 0; axis--) {
            long coordinate = flat % sizes[axis];
            a += (int) (coordinate * left[axis]);
            b += (int) (coordinate * right[axis]);
            flat = (int) (flat / sizes[axis]);
        }
        return indexPair(a, b);
    }

    private static long indexPair(int left, int right) { return ((long) left << 32) | right; }

    private static HostValue bools(Shape shape, byte[] values) {
        return HostValue.copyOf(new TensorDescriptor(DataType.BOOL, shape), values);
    }

    private static HostValue regex(StringTensorValue input, String pattern) {
        var matcher = Pattern.compile(pattern).matcher("");
        var values = input.strings();
        var out = new byte[values.size()];
        for (int i = 0; i < out.length; i++) out[i] = (byte) (matcher.reset(values.get(i)).matches() ? 1 : 0);
        return bools(input.shape(), out);
    }

    private static List<Value> split(StringTensorValue input, String delimiter, long maxSplits) {
        require(StringTensorValue.validUnicode(delimiter), "StringSplit delimiter contains an unpaired surrogate");
        var values = input.strings();
        long[] counts = new long[values.size()];
        var unpadded = new ArrayList<String>(values.size());
        boolean whitespace = delimiter.isEmpty();
        int width = 0;
        for (int i = 0; i < values.size(); i++) {
            int before = unpadded.size();
            if (whitespace) splitWhitespace(values.get(i), maxSplits, unpadded);
            else splitLiteral(values.get(i), delimiter, maxSplits, unpadded);
            int count = unpadded.size() - before;
            counts[i] = count;
            width = Math.max(width, count);
        }
        String[] tokens;
        int size = Math.multiplyExact(values.size(), width);
        if (size == unpadded.size()) {
            tokens = unpadded.toArray(String[]::new);
        } else {
            tokens = new String[size];
            for (int row = 0, to = 0, from = 0; row < counts.length; row++) {
                int count = (int) counts[row];
                for (int i = 0; i < count; i++) tokens[to + i] = unpadded.get(from++);
                Arrays.fill(tokens, to + count, to + width, "");
                to += width;
            }
        }
        var sizes = Arrays.copyOf(input.shape().toLongArray(), input.shape().rank() + 1);
        sizes[sizes.length - 1] = width;
        return List.of(StringTensorValue.adoptCanonical(Shape.of(sizes), tokens), HostValue.longs(input.shape(), counts));
    }

    private static void splitLiteral(String input, String delimiter, long maxSplits, List<String> parts) {
        int start = 0;
        int before = parts.size();
        for (int end; (maxSplits < 0 || parts.size() - before < maxSplits)
                && (end = input.indexOf(delimiter, start)) >= 0; start = end + delimiter.length()) {
            parts.add(input.substring(start, end));
        }
        parts.add(input.substring(start));
    }

    private static void splitWhitespace(String input, long maxSplits, List<String> parts) {
        int before = parts.size();
        for (int start = 0; start < input.length();) {
            while (start < input.length() && whitespace(input.charAt(start))) start++;
            if (start == input.length()) break;
            if (parts.size() - before == maxSplits) {
                parts.add(input.substring(start));
                break;
            }
            int end = start + 1;
            while (end < input.length() && !whitespace(input.charAt(end))) end++;
            parts.add(input.substring(start, end));
            start = end;
        }
    }

    // NumPy/Python's default separator includes NEL and non-breaking spaces.
    private static boolean whitespace(char ch) {
        return Character.isWhitespace(ch) || Character.isSpaceChar(ch) || ch == '\u0085';
    }

    private static StringTensorValue normalize(ValueOperation step, StringTensorValue input) {
        var shape = input.shape();
        int rank = shape.rank();
        require(rank == 1 || rank == 2 && ((StaticDimension) shape.dimension(0)).size() == 1,
                "StringNormalizer expects [C] or [1,C]");
        var words = step.text();
        var action = words.get(0);
        var locale = locale(words.get(1));
        boolean caseSensitive = step.integers().getFirst() != 0;
        var stopwords = HashSet.<String>newHashSet(words.size() - 2);
        for (int i = 2; i < words.size(); i++) {
            var word = words.get(i);
            stopwords.add(caseSensitive ? word : word.toLowerCase(locale));
        }
        if (stopwords.isEmpty() && action.equals("NONE") && !input.strings().isEmpty()) return input;
        var result = new ArrayList<String>(input.strings().size());
        for (String word : input.strings()) {
            if (!stopwords.isEmpty() && stopwords.contains(caseSensitive ? word : word.toLowerCase(locale))) continue;
            result.add(switch (action) {
                case "LOWER" -> word.toLowerCase(locale);
                case "UPPER" -> word.toUpperCase(locale);
                case "NONE" -> word;
                default -> throw new IllegalArgumentException("Invalid StringNormalizer action: " + action);
            });
        }
        if (result.isEmpty()) result.add("");
        return StringTensorValue.adoptCanonical(rank == 1 ? Shape.of(result.size()) : Shape.of(1, result.size()),
                result.toArray(String[]::new));
    }

    private static Locale locale(String name) {
        if (name.isEmpty()) return Locale.US;
        int dot = name.indexOf('.');
        String tag = dot < 0 ? name : name.substring(0, dot);
        if (tag.equals("C") || tag.equals("POSIX")) return Locale.ROOT;
        return new Locale.Builder().setLanguageTag(tag.replace('_', '-')).build();
    }

    private static List<?> mapKeys(ValueOperation step) {
        return step.text().getFirst().equals("STRING") ? step.text().subList(1, step.text().size()) : step.integers();
    }

    private static SequenceValue zipMap(ValueOperation step, HostValue input) {
        var shape = input.descriptor().shape().toLongArray();
        require(shape.length == 1 || shape.length == 2, "ZipMap expects [C] or [N,C]");
        var keys = mapKeys(step);
        require(shape[shape.length - 1] == keys.size(), "ZipMap label count does not match input columns");
        int rows = shape.length == 1 ? 1 : Math.toIntExact(shape[0]);
        var maps = new ArrayList<MapValue>(rows);
        var type = (ValueType.Associative) ((ValueType.Sequence) step.outputs().getFirst().type()).element();
        var source = input.data();
        for (int row = 0; row < rows; row++) {
            long offset = (long) row * keys.size() * Float.BYTES;
            maps.add(MapValue.fromOrderedKeys(type, keys, i -> HostValue.copyOf(FLOAT_SCALAR,
                    source.asSlice(offset + (long) i * Float.BYTES, Float.BYTES))));
        }
        return SequenceValue.of(type, maps);
    }

    private static Value dictVectorizer(ValueOperation step, MapValue input) {
        var keys = mapKeys(step);
        var positions = HashMap.<Object, Integer>newHashMap(keys.size());
        for (int i = 0; i < keys.size(); i++) positions.put(keys.get(i), i);
        var declared = step.outputs().getFirst().type();
        var shape = shape(declared).rank() == 2 ? Shape.of(1, keys.size()) : Shape.of(keys.size());
        if (declared instanceof ValueType.Text) {
            var result = new String[keys.size()];
            Arrays.fill(result, "");
            input.entries().forEach((key, value) -> result[position(positions, key)] = scalarString(value));
            return StringTensorValue.adoptCanonical(shape, result);
        }
        var descriptor = ((ValueType.Tensor) declared).descriptor().withShape(shape);
        int width = width(descriptor);
        var result = new byte[Math.multiplyExact(width, keys.size())];
        var destination = MemorySegment.ofArray(result);
        input.entries().forEach((key, value) -> {
            var element = scalarHost(value);
            MemorySegment.copy(element.data(), 0, destination, (long) position(positions, key) * width, width);
        });
        return HostValue.copyOf(descriptor, result);
    }

    private static int position(Map<Object, Integer> positions, Object key) {
        var found = positions.get(key);
        if (found == null) throw new IllegalArgumentException("DictVectorizer vocabulary does not contain key: " + key);
        return found;
    }

    private static List<Object> adjointKeys(MapValue input) {
        var type = input.type().key();
        return type == ValueType.KeyType.STRING ? List.copyOf(input.entries().keySet())
                : sortedKeys(input.entries(), type == ValueType.KeyType.UINT64);
    }

    private static HostValue mapPack(ValueOperation step, MapValue input) {
        var keys = adjointKeys(input);
        var type = ((ValueType.Tensor) step.outputs().getFirst().type()).descriptor();
        int width = width(type);
        int fixedBytes = fixedMapMemberBytes(input, width);
        int size = 0;
        if (fixedBytes >= 0) size = Math.multiplyExact(keys.size(), fixedBytes);
        else for (var value : input.entries().values())
            size = Math.addExact(size, Math.toIntExact(((HostValue) value).data().byteSize()));
        var result = new byte[size];
        var destination = MemorySegment.ofArray(result);
        int offset = 0;
        for (var key : keys) {
            var member = ((HostValue) input.entries().get(key)).data();
            MemorySegment.copy(member, 0, destination, offset, member.byteSize());
            offset += Math.toIntExact(member.byteSize());
        }
        var descriptor = type.withShape(Shape.of(size / width));
        return HostValue.adopt(descriptor, result);
    }

    private static HostValue mapProjectionIndices(ValueOperation step, MapValue input) {
        var keys = adjointKeys(input);
        boolean castMap = step.text().getFirst().equals("TO_FLOAT");
        var vocabulary = castMap ? List.of() : mapKeys(step);
        int size = castMap ? Math.toIntExact(step.integers().getFirst()) : vocabulary.size();
        var positions = castMap ? null : HashMap.<Object, Integer>newHashMap(size);
        if (positions != null) for (int i = 0; i < size; i++) positions.put(vocabulary.get(i), i);
        var result = new long[size];
        Arrays.fill(result, keys.size());
        for (int i = 0; i < keys.size(); i++) {
            var key = keys.get(i);
            scalarHost(input.entries().get(key));
            result[castMap ? sparseIndex((Long) key, size) : position(positions, key)] = i;
        }
        return HostValue.longs(Shape.of(size, 1), result);
    }

    private static MapValue mapUnpackGradient(ValueOperation step, MapValue input, HostValue dense) {
        var keys = adjointKeys(input);
        var dimensions = dense.descriptor().shape().toLongArray();
        int targetRank = dimensions.length - 1;
        require(targetRank >= 0, "MapUnpackGradient requires a trailing member-lane axis");
        var type = (ValueType.Associative) step.outputs().getFirst().type();
        int width = width(dense.descriptor());
        int fixedBytes = fixedMapMemberBytes(input, width);
        var offsets = fixedBytes >= 0 ? null : new int[keys.size() + 1];
        int stride;
        if (offsets == null) stride = Math.multiplyExact(keys.size(), fixedBytes);
        else {
            for (int i = 0; i < keys.size(); i++) {
                var member = (HostValue) input.entries().get(keys.get(i));
                offsets[i + 1] = Math.addExact(offsets[i], Math.toIntExact(member.data().byteSize()));
            }
            stride = offsets[keys.size()];
        }
        require(dimensions[targetRank] == stride / width, "MapUnpackGradient trailing axis must match the packed map lanes");
        var source = dense.data();
        return MapValue.fromOrderedKeys(type, keys, key -> {
            var member = ((HostValue) input.entries().get(keys.get(key))).descriptor().shape();
            var axes = Arrays.copyOf(dimensions, targetRank + member.rank());
            for (int axis = 0; axis < member.rank(); axis++)
                axes[targetRank + axis] = member.dimension(axis).staticSize().orElseThrow();
            var descriptor = dense.descriptor().withShape(Shape.of(axes));
            var result = new byte[Math.toIntExact(Math.multiplyExact(descriptor.shape().elementCount(), width))];
            if (result.length != 0) {
                var destination = MemorySegment.ofArray(result);
                long offset = offsets == null ? (long) key * fixedBytes : offsets[key];
                int block = offsets == null ? fixedBytes : offsets[key + 1] - offsets[key];
                for (int lane = 0; lane < result.length; lane += block, offset += stride)
                    MemorySegment.copy(source, offset, destination, lane, block);
            }
            return HostValue.adopt(descriptor, result);
        });
    }

    private static int fixedMapMemberBytes(MapValue input, int width) {
        var member = ((ValueType.Tensor) input.type().element()).descriptor().shape().knownElementCount();
        return member.isPresent() ? Math.toIntExact(Math.multiplyExact(member.getAsLong(), width)) : -1;
    }

    private static Value castMap(ValueOperation step, MapValue input) {
        long maxMap = step.integers().getFirst();
        boolean sparse = maxMap >= 0;
        var entries = input.entries();
        int count = sparse ? Math.toIntExact(maxMap) : entries.size();
        var shape = Shape.of(count);
        var destination = step.outputs().getFirst().type();
        Iterable<Object> ordered = sparse ? entries.keySet() : sortedKeys(entries, false);
        if (destination instanceof ValueType.Text) {
            var result = new String[count];
            Arrays.fill(result, "");
            int i = 0;
            for (Object key : ordered) {
                var value = entries.get(key);
                result[sparse ? sparseIndex((Long) key, count) : i++] = value instanceof StringTensorValue
                        ? scalarString(value) : floatText(scalarFloat(value));
            }
            return StringTensorValue.adoptCanonical(shape, result);
        }
        if (((ValueType.Tensor) destination).descriptor().dataType() == DataType.FLOAT32) {
            var result = new float[count];
            int i = 0;
            for (Object key : ordered) {
                var value = entries.get(key);
                result[sparse ? sparseIndex((Long) key, count) : i++] = value instanceof StringTensorValue
                        ? parseFloat(scalarString(value)) : scalarFloat(value);
            }
            return HostValue.floats(shape, result);
        }
        var result = new long[count];
        int i = 0;
        for (Object key : ordered) {
            var value = entries.get(key);
            result[sparse ? sparseIndex((Long) key, count) : i++] = value instanceof StringTensorValue
                    ? Long.parseLong(scalarString(value)) : (long) scalarFloat(value);
        }
        return HostValue.longs(shape, result);
    }

    private static List<Object> sortedKeys(Map<Object, Value> entries, boolean unsigned) {
        var keys = new ArrayList<>(entries.keySet());
        keys.sort(unsigned ? (a, b) -> Long.compareUnsigned((Long) a, (Long) b)
                : (a, b) -> Long.compare((Long) a, (Long) b));
        return keys;
    }

    private static int sparseIndex(long key, int size) {
        require(key >= 0 && key < size, "CastMap key is outside the sparse output");
        return (int) key;
    }

    private static HostValue scalarHost(Value value) {
        var host = (HostValue) value;
        require(host.descriptor().shape().rank() == 0, "Map entry must be a scalar tensor");
        return host;
    }

    private static String scalarString(Value value) {
        var input = text(value);
        require(input.shape().rank() == 0, "Map entry must be a scalar string tensor");
        return input.strings().getFirst();
    }

    private static float scalarFloat(Value value) {
        return scalarHost(value).data().get(ValueLayout.JAVA_FLOAT_UNALIGNED, 0);
    }

    private static String floatText(float value) {
        if (value == Float.POSITIVE_INFINITY) return "INF";
        if (value == Float.NEGATIVE_INFINITY) return "-INF";
        return Float.toString(value);
    }

    private static float parseFloat(String value) {
        if (value.equalsIgnoreCase("INF") || value.equalsIgnoreCase("+INF")) return Float.POSITIVE_INFINITY;
        if (value.equalsIgnoreCase("-INF")) return Float.NEGATIVE_INFINITY;
        if (value.equalsIgnoreCase("NaN")) return Float.NaN;
        return Float.parseFloat(value);
    }

    private static Value category(ValueOperation step, Value input) {
        var names = step.text();
        var ids = step.integers();
        if (input instanceof StringTensorValue strings) {
            var lookup = HashMap.<String, Long>newHashMap(names.size());
            for (int i = 0; i < names.size(); i++) lookup.put(names.get(i), ids.get(i));
            var fallback = ids.getLast();
            var values = strings.strings();
            var result = new long[values.size()];
            for (int i = 0; i < result.length; i++) result[i] = lookup.getOrDefault(values.get(i), fallback);
            return HostValue.longs(strings.shape(), result);
        }
        var lookup = HashMap.<Long, String>newHashMap(ids.size());
        for (int i = 0; i < ids.size(); i++) lookup.put(ids.get(i), names.get(i));
        var fallback = names.getLast();
        var tensor = (HostValue) input;
        var shape = tensor.descriptor().shape();
        var data = tensor.data();
        int count = Math.toIntExact(shape.elementCount());
        var result = new ArrayList<String>(count);
        for (int i = 0; i < count; i++) result.add(lookup.getOrDefault(data.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, i), fallback));
        return StringTensorValue.of(shape, result);
    }

    private static HostValue oneHotEncoder(ValueOperation step, StringTensorValue input) {
        var categories = step.text();
        int width = categories.size();
        var dims = Arrays.copyOf(input.shape().toLongArray(), input.shape().rank() + 1);
        dims[dims.length - 1] = width;
        var shape = Shape.of(dims);
        var values = input.strings();
        var result = new byte[Math.toIntExact(Math.multiplyExact(shape.elementCount(), Float.BYTES))];
        if (!values.isEmpty()) {
            var positions = HashMap.<String, Integer>newHashMap(width);
            for (int i = 0; i < width; i++) positions.put(categories.get(i), i);
            boolean zeros = step.integers().getFirst() == 1;
            var destination = MemorySegment.ofArray(result);
            for (int i = 0; i < values.size(); i++) {
                var position = positions.get(values.get(i));
                if (position != null) {
                    destination.setAtIndex(ValueLayout.JAVA_FLOAT_UNALIGNED, (long) i * width + position, 1.0f);
                } else {
                    require(zeros, "OneHotEncoder found an unknown category and zeros is 0: " + values.get(i));
                }
            }
        }
        return HostValue.adoptCanonical(new TensorDescriptor(DataType.FLOAT32, shape), result);
    }

    private static Value label(ValueOperation step, Value input) {
        var numbers = step.integers();
        var words = step.text();
        int tableSize = Math.toIntExact(numbers.get(0));
        boolean bitwiseFloatKeys = numbers.get(1) != 0;
        int numericValueStart;
        int textValueStart;
        IntUnaryOperator find;
        if (input instanceof StringTensorValue stringInput) {
            var mapping = HashMap.<String, Integer>newHashMap(tableSize);
            for (int i = 0; i < tableSize; i++) mapping.put(words.get(i + 2), i);
            var source = stringInput.strings();
            find = i -> mapping.getOrDefault(source.get(i), tableSize);
            numericValueStart = 2;
            textValueStart = 2 + tableSize;
        } else {
            var hostInput = (HostValue) input;
            var carrier = hostInput.descriptor().dataType();
            var source = hostInput.data();
            var mapping = HashMap.<Long, Integer>newHashMap(tableSize);
            for (int i = 0; i < tableSize; i++) {
                mapping.put(labelKey(numbers.get(i + 2), carrier, bitwiseFloatKeys), i);
            }
            find = i -> mapping.getOrDefault(labelKey(getBits(source, i, carrier), carrier, bitwiseFloatKeys), tableSize);
            numericValueStart = 2 + tableSize;
            textValueStart = 2;
        }
        var shape = shape(input.type());
        int count = Math.toIntExact(shape.elementCount());
        var declared = step.outputs().getFirst().type();
        if (declared instanceof ValueType.Text) {
            var result = new ArrayList<String>(count);
            for (int i = 0; i < count; i++) result.add(words.get(textValueStart + find.applyAsInt(i)));
            return StringTensorValue.of(shape, result);
        }
        var descriptor = ((ValueType.Tensor) declared).descriptor().withShape(shape);
        var bytes = new byte[Math.multiplyExact(width(descriptor), count)];
        var data = MemorySegment.ofArray(bytes);
        for (int i = 0; i < count; i++) {
            long bits = numbers.get(numericValueStart + find.applyAsInt(i));
            switch (descriptor.dataType()) {
                case INT32, FLOAT32 -> data.setAtIndex(ValueLayout.JAVA_INT_UNALIGNED, i, (int) bits);
                case INT64, FLOAT64 -> data.setAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, i, bits);
                default -> throw new IllegalArgumentException("Unsupported LabelEncoder output type: " + descriptor);
            }
        }
        return HostValue.copyOf(descriptor, bytes);
    }

    private static long labelKey(long bits, DataType type, boolean bitwiseFloatKeys) {
        if (bitwiseFloatKeys) return bits;
        return switch (type) {
            case FLOAT32 -> (bits & Integer.MAX_VALUE) == 0 ? 0 : Float.floatToIntBits(Float.intBitsToFloat((int) bits));
            case FLOAT64 -> (bits & Long.MAX_VALUE) == 0 ? 0 : Double.doubleToLongBits(Double.longBitsToDouble(bits));
            default -> bits;
        };
    }

    private static long getBits(MemorySegment data, int i, DataType carrier) {
        return switch (carrier) {
            case INT32, FLOAT32 -> data.getAtIndex(ValueLayout.JAVA_INT_UNALIGNED, i);
            case INT64, FLOAT64 -> data.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, i);
            default -> throw new IllegalArgumentException("Unsupported LabelEncoder input type: " + carrier);
        };
    }

    private static Shape shape(ValueType type) {
        return type instanceof ValueType.Text text ? text.shape() : ((ValueType.Tensor) type).descriptor().shape();
    }

    private static int width(TensorDescriptor descriptor) { return descriptor.dataType().bitWidth() / Byte.SIZE; }

    private static void require(boolean condition, String message) {
        if (!condition) throw new IllegalArgumentException(message);
    }
}
