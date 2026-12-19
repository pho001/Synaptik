package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Annotated;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.If;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.RuntimeAutograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Optional;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.stream.IntStream;

/** Typed instructions for moving cotangents between collection members and packed tensor lanes. */
public final class CollectionAdjoints {
    private static final TensorDescriptor INDEX = new TensorDescriptor(DataType.INT64, Shape.scalar());
    private static final ValueType.Tensor SCALAR_INDEX = new ValueType.Tensor(INDEX);

    private CollectionAdjoints() {}

    /** Flattens map members into a vector in numeric key order, or insertion order for text keys. */
    public static ValueOperation packMap(String input, ValueType.Associative map, String output) {
        return operation(ValueKind.MAP_PACK, List.of(input), output, vector(mapMember(map)));
    }

    /** Indexes the packed lanes in a fixed vocabulary's order. */
    public static ValueOperation projectionIndices(String input, ValueType.Associative map, String output, ValueOperation projection) {
        require(projection.kind() == ValueKind.ML_DICT_VECTORIZER || projection.kind() == ValueKind.ML_CAST_MAP,
                "MapProjectionIndices requires a DictVectorizer or sparse CastMap projection");
        var step = projectionIndices(input, map, output, projection.integers(), projection.text());
        var shape = ValueTypes.shape(projection.outputs().getFirst().type());
        require(shape.isRanked() && shape.rank() > 0 && shape.dimension(shape.rank() - 1) instanceof StaticDimension extent
                        && extent.equals(ValueTypes.shape(step.outputs().getFirst().type()).dimension(0)),
                "MapProjectionIndices requires a matching static projection extent");
        return step;
    }

    /** Constructs an index instruction from native map projection parameters. */
    public static ValueOperation projectionIndices(String input, ValueType.Associative map, String output,
                                                    List<Long> integers, List<String> text) {
        var member = mapMember(map).shape();
        require(!member.isRanked() || member.rank() == 0, "Fitted map projections require scalar values");
        require(!text.isEmpty(), "MapProjectionIndices requires a projection");
        long size = switch (text.getFirst()) {
            case "STRING" -> text.size() - 1L;
            case "INT64" -> integers.size();
            case "TO_FLOAT" -> {
                require(integers.size() == 1 && integers.getFirst() >= 0 && integers.getFirst() <= Integer.MAX_VALUE,
                        "MapProjectionIndices requires a valid sparse CastMap extent");
                yield integers.getFirst();
            }
            default -> throw new IllegalArgumentException("Unsupported map projection: " + text.getFirst());
        };
        var type = new ValueType.Tensor(INDEX.withShape(Shape.of(size, 1)));
        return new ValueOperation(ValueKind.MAP_PROJECTION_INDICES, List.of(input), List.of(new Port(output, type)), integers, text);
    }

    /** Routing from the ordered columns of a score row to a projected map tensor. */
    public sealed interface MapColumns permits GatherColumns, ScatterColumns {}

    /** A gather in projection order. Missing keys point to one appended zero lane. */
    public record GatherColumns(long[] columns, boolean appendZero) implements MapColumns {}

    /** A scatter at integer key positions into a zero-initialized vector of the given width. */
    public record ScatterColumns(long[] columns, long width) implements MapColumns {}

    /** Lexical operands and fixed lane routing for a fitted projection of one runtime score row. */
    public record ZipProjection(String scores, String position, MapColumns columns, boolean leadingAxis) {}

    /**
     * Resolves a fitted numerical projection through native SequenceAt, ZipMap,
     * identities and known-present optional wrappers. A null producer marks a
     * lexical input or replacement cut; the trace never crosses either.
     */
    public static Optional<ZipProjection> zipMapProjection(ValueOperation projection, Function<String, Step> producer) {
        if ((projection.kind() != ValueKind.ML_DICT_VECTORIZER && projection.kind() != ValueKind.ML_CAST_MAP)
                || !(projection.outputs().getFirst().type() instanceof ValueType.Tensor output)
                || output.descriptor().dataType() != DataType.FLOAT32) return Optional.empty();
        if (!(transparentProducer(projection.inputs().getFirst(), producer) instanceof Builtin selection)
                || selection.kind() != Kind.SEQUENCE_AT
                || !(transparentProducer(selection.inputs().getFirst(), producer) instanceof ValueOperation zip)
                || zip.kind() != ValueKind.ML_ZIP_MAP) return Optional.empty();
        return Optional.of(new ZipProjection(zip.inputs().getFirst(), selection.inputs().get(1),
                zipMapColumns(zip, projection), output.descriptor().shape().rank() == 2));
    }

    /**
     * Finds the source behind identities and construction/extraction of a known
     * present optional map. A null producer is a hard boundary for a replacement cut.
     */
    public static String mapSource(String name, Function<String, Step> producer) {
        for (;;) {
            var step = unannotated(producer.apply(name));
            if (!(step instanceof Builtin builtin)) return name;
            if (builtin.kind() == Kind.IDENTITY) {
                name = builtin.inputs().getFirst();
            } else if (builtin.kind() == Kind.OPTIONAL_GET_ELEMENT) {
                var wrap = unannotated(producer.apply(builtin.inputs().getFirst()));
                while (wrap instanceof Builtin alias && alias.kind() == Kind.IDENTITY)
                    wrap = unannotated(producer.apply(alias.inputs().getFirst()));
                if (!(wrap instanceof Builtin optional) || optional.kind() != Kind.OPTIONAL
                        || optional.inputs().size() != 1) return name;
                name = optional.inputs().getFirst();
            } else return name;
        }
    }

    private static Step transparentProducer(String name, Function<String, Step> producer) {
        return unannotated(producer.apply(mapSource(name, producer)));
    }

    private static Step unannotated(Step step) {
        return step instanceof Annotated annotated ? annotated.operation() : step;
    }

    /** Computes lane routing for a ZipMap score row and a downstream typed map projection. */
    public static MapColumns zipMapColumns(ValueOperation zip, ValueOperation projection) {
        require(zip.kind() == ValueKind.ML_ZIP_MAP, "Expected a ZipMap score row");
        if (projection.kind() == ValueKind.ML_DICT_VECTORIZER) {
            var labels = keys(zip);
            var vocabulary = keys(projection);
            var indices = HashMap.<Object, Integer>newHashMap(vocabulary.size());
            for (int i = 0; i < vocabulary.size(); i++) indices.put(vocabulary.get(i), i);
            var columns = new long[vocabulary.size()];
            boolean missing = vocabulary.size() != labels.size();
            if (missing) Arrays.fill(columns, labels.size());
            for (int i = 0; i < labels.size(); i++) {
                var key = labels.get(i);
                var column = indices.get(key);
                require(column != null, "DictVectorizer vocabulary does not contain key: " + key);
                columns[column] = i;
            }
            return new GatherColumns(columns, missing);
        }
        require(projection.kind() == ValueKind.ML_CAST_MAP, "Expected a DictVectorizer or CastMap projection");
        var keys = zip.integers();
        long width = projection.integers().getFirst();
        if (width >= 0) {
            require(width <= Integer.MAX_VALUE, "CastMap sparse output is too large");
            var columns = new long[keys.size()];
            for (int i = 0; i < columns.length; i++) {
                long key = keys.get(i);
                require(key >= 0 && key < width, "CastMap key is outside the sparse output");
                columns[i] = key;
            }
            return new ScatterColumns(columns, width);
        }
        var indices = HashMap.<Long, Integer>newHashMap(keys.size());
        for (int i = 0; i < keys.size(); i++) indices.put(keys.get(i), i);
        return new GatherColumns(keys.stream().sorted().mapToLong(indices::get).toArray(), false);
    }

    private static List<?> keys(ValueOperation operation) {
        var text = operation.text();
        return text.getFirst().equals("STRING") ? text.subList(1, text.size()) : operation.integers();
    }

    /** Restores the original keys and prefixes each member's shape with the objective axes. */
    public static ValueOperation unpackMap(String input, ValueType.Associative map, String gradient, ValueType.Tensor dense, String output) {
        return operation(ValueKind.MAP_UNPACK_GRADIENT, List.of(input, gradient), output, mapCotangentType(map, dense));
    }

    /** Infers the map result of unpacking a cotangent with a final axis of concatenated member lanes. */
    public static ValueType.Associative mapCotangentType(ValueType.Associative map, ValueType.Tensor dense) {
        var element = mapMember(map);
        var shape = dense.descriptor().shape();
        require(dense.descriptor().hasSameElementType(element) && (!shape.isRanked() || shape.rank() > 0),
                "MapUnpackGradient requires a matching cotangent tensor with a trailing member-lane axis");
        var target = unpackedShape(element.shape(), shape, Shape.unranked());
        return new ValueType.Associative(map.key(), new ValueType.Tensor(element.withShape(target)));
    }

    /**
     * Packs an optional sequence or dense tensor on the selected branch only. A present
     * tensor uses a singleton layout. Use {@link StructuredOps#hasElement} to obtain the predicate.
     * The four ordered results are data, lane offsets, dimensions and dimension offsets; the
     * false branch returns the empty layout without reading the optional.
     */
    public static If packPresentSequence(Port optional, Port present, List<String> outputs, Supplier<String> temporary) {
        if (!(optional.type() instanceof ValueType.OptionalValue value))
            throw new IllegalArgumentException("Optional packing requires an optional value");
        var sequence = value.element() instanceof ValueType.Sequence items ? items : new ValueType.Sequence(value.element());
        var element = denseMember(sequence);
        require(outputs.size() == 4, "Optional packing needs four results");
        var payload = StructuredOps.getElement(temporary.get(), optional);
        var steps = new ArrayList<Step>();
        steps.add(payload);
        var input = payload.outputs().getFirst();
        if (!(input.type() instanceof ValueType.Sequence)) {
            var singleton = StructuredOps.sequence(temporary.get(), List.of(input));
            steps.add(singleton);
            input = singleton.outputs().getFirst();
        }
        var packed = packSequence(input.name(), sequence, temporary.get());
        var layout = sequenceLayout(input.name(), sequence, List.of(temporary.get(), temporary.get(), temporary.get()));
        steps.add(packed);
        steps.add(layout);
        var whenPresent = StructuredOps.region(List.of(), List.of(optional), steps,
                List.of(packed.outputs().getFirst(), layout.outputs().get(0), layout.outputs().get(1), layout.outputs().get(2)));
        var empty = StructuredOps.kernel(List.of(), IntStream.range(0, 4).mapToObj(i -> temporary.get()).toList(), unused -> {
            var lanes = PackedSequenceOps.empty(element);
            return List.of(lanes.data(), lanes.offsets(), lanes.dimensions(), lanes.shapeOffsets());
        });
        return StructuredOps.conditional(present, whenPresent,
                StructuredOps.region(List.of(), List.of(), List.of(empty), empty.outputs()), outputs);
    }

    /** Packs sequences of dense tensors into a single vector in member and row-major order. */
    public static ValueOperation packSequence(String input, ValueType.Sequence type, String output) {
        return operation(ValueKind.SEQUENCE_PACK, List.of(input), output, packedSequenceType(type));
    }

    /** Decomposes packing into ordinary structured operations, preserving member-major lane order. */
    public static Block packSequenceRegion(ValueType.Sequence type) {
        var descriptor = denseMember(type);
        var sequence = new Port("sequence", type);
        var member = new Port("member", type.element());
        var row = StructuredOps.kernel(List.of(member), List.of("lanes"), inputs -> {
            var value = inputs.getFirst();
            return List.of(RuntimeShapeOps.reshape(value, RuntimeAutograd.elements(value).expandDims(0), true));
        });
        var map = StructuredOps.sequenceMap(List.of(sequence),
                StructuredOps.region(List.of(member), List.of(), List.of(row), row.outputs()), List.of("rows"));
        var joined = StructuredOps.concatenate("flat", map.outputs().getFirst(), 0, false);
        var nonempty = StructuredOps.region(List.of(), List.of(sequence), List.of(map, joined), joined.outputs());
        return sequenceWhenNonempty(sequence, nonempty, List.of("data"),
                List.of(PackedSequenceOps.filledLane(descriptor, Shape.of(0))));
    }

    /** The vector type shared by packed sequence values and flattened routed lanes. */
    public static ValueType.Tensor packedSequenceType(ValueType.Sequence type) {
        while (type.element() instanceof ValueType.Sequence nested) type = nested;
        return vector(denseMember(type));
    }

    /**
     * Returns leaf lane offsets, flattened leaf dimensions, and leaf dimension offsets,
     * followed by a child-count prefix for each enclosing sequence level, innermost first.
     */
    public static ValueOperation sequenceLayout(String input, ValueType.Sequence type, List<String> outputs) {
        int depth = sequenceDepth(type);
        require(depth >= 1 && outputs.size() == depth + 2, "SequenceLayout result count differs from the sequence nesting depth");
        var boundaries = vector(INDEX);
        var ports = new ArrayList<Port>(outputs.size());
        for (int i = 0; i < outputs.size(); i++)
            ports.add(new Port(outputs.get(i), i == 0 || i == 2 ? boundaries : vector(INDEX)));
        return new ValueOperation(ValueKind.SEQUENCE_LAYOUT, List.of(input), ports, List.of(), List.of());
    }

    static int sequenceDepth(ValueType type) {
        int depth = 0;
        while (type instanceof ValueType.Sequence sequence) {
            depth++;
            type = sequence.element();
        }
        return type instanceof ValueType.Tensor ? depth : -1;
    }

    /**
     * Decomposes the dense sequence layout instruction into ordinary structured operations.
     * Both prefix columns start at zero; scalar and empty members each retain a boundary.
     */
    public static Block sequenceLayoutRegion(ValueType.Sequence type) {
        denseMember(type);
        var sequence = new Port("sequence", type);
        var member = new Port("member", type.element());
        var row = StructuredOps.kernel(List.of(member), List.of("lanes", "shape", "rank"), inputs -> {
            var value = inputs.getFirst();
            var dimensions = RuntimeShapeOps.shape(value);
            return List.of(RuntimeAutograd.elements(value).expandDims(0), dimensions, RuntimeAutograd.elements(dimensions).expandDims(0));
        });
        var map = StructuredOps.sequenceMap(List.of(sequence),
                StructuredOps.region(List.of(member), List.of(), List.of(row), row.outputs()),
                List.of("lengths", "shapes", "ranks"));
        var lanes = StructuredOps.concatenate("length_vector", map.outputs().get(0), 0, false);
        var shapes = StructuredOps.concatenate("dimension_vector", map.outputs().get(1), 0, false);
        var ranks = StructuredOps.concatenate("rank_vector", map.outputs().get(2), 0, false);
        var prefixes = StructuredOps.kernel(List.of(lanes.outputs().getFirst(), ranks.outputs().getFirst()),
                List.of("lane_prefix", "shape_prefix"), inputs -> {
                    var zero = Tensor.full(Shape.of(1), ScalarValue.int64(0));
                    return List.of(Tensor.concat(0, zero, inputs.get(0).cumSum(0)), Tensor.concat(0, zero, inputs.get(1).cumSum(0)));
                });
        var nonempty = StructuredOps.region(List.of(), List.of(sequence), List.of(map, lanes, shapes, ranks, prefixes),
                List.of(prefixes.outputs().getFirst(), shapes.outputs().getFirst(), prefixes.outputs().getLast()));
        return sequenceWhenNonempty(sequence, nonempty, List.of("lane_offsets", "dimensions", "shape_offsets"),
                List.of(Tensor.full(Shape.of(1), ScalarValue.int64(0)), Tensor.full(Shape.of(0), ScalarValue.int64(0)),
                        Tensor.full(Shape.of(1), ScalarValue.int64(0))));
    }

    private static Block sequenceWhenNonempty(Port sequence, Block nonempty, List<String> names, List<Tensor> emptyResults) {
        var empty = StructuredOps.kernel(List.of(), IntStream.range(0, names.size()).mapToObj(i -> "empty_" + i).toList(),
                unused -> emptyResults);
        var otherwise = StructuredOps.region(List.of(), List.of(), List.of(empty), empty.outputs());
        var length = StructuredOps.sequenceLength("count", sequence);
        var hasRows = StructuredOps.kernel(length.outputs(), List.of("nonempty"), inputs ->
                List.of(inputs.getFirst().greaterThan(Tensor.scalar(ScalarValue.int64(0)))));
        var layout = StructuredOps.conditional(hasRows.outputs().getFirst(), nonempty, otherwise, names);
        return StructuredOps.region(List.of(sequence), List.of(), List.of(length, hasRows, layout), layout.outputs());
    }

    /** Replaces each member's elements with consecutive addresses starting at a scalar offset. */
    public static ValueOperation sequenceAddresses(String input, ValueType.Sequence type, Port offset, String output) {
        var member = floatingMember(type);
        require(SCALAR_INDEX.accepts(offset.type()), "SequenceAddresses requires a scalar INT64 offset");
        var addresses = new ValueType.Sequence(new ValueType.Tensor(INDEX.withShape(member.shape())));
        return operation(ValueKind.SEQUENCE_ADDRESSES, List.of(input, offset.name()), output, addresses);
    }

    /** Decomposes sequence addresses, rejecting a negative offset or a signed INT64 overflow. */
    public static Block sequenceAddressesRegion(ValueType.Sequence type) {
        var shape = floatingMember(type).shape();
        var source = new Port("sequence", type);
        var offset = new Port("offset", SCALAR_INDEX);
        var layout = sequenceLayout(source.name(), type, List.of("lane_offsets", "dimensions", "shape_offsets"));
        var length = StructuredOps.kernel(List.of(layout.outputs().getFirst(), offset), List.of("checked_count"), inputs -> {
            var prefix = inputs.getFirst();
            var base = inputs.getLast();
            var last = lastOffset(prefix).sub(index(1)).maximum(index(0));
            var valid = base.greaterOrEqual(index(0)).logicalAnd(base.lessOrEqual(index(Long.MAX_VALUE).sub(last)));
            return List.of(RuntimeAutograd.elements(prefix).sub(index(1)).add(checkedZero(valid)));
        });
        var formals = layoutFormals(offset, layout);
        var row = StructuredOps.kernel(formals, List.of("member"), inputs -> {
            var i = inputs.getFirst();
            var prefix = inputs.get(2);
            var start = prefix.gather(i, 0);
            var lanes = prefix.gather(i.add(index(1)), 0).sub(start);
            var data = RuntimeShapeOps.iota(lanes).add(inputs.get(1).add(start));
            var dimensions = sliceMember(inputs.get(3), inputs.get(4), i, null);
            return List.of(restoreMember(data, dimensions, shape, shape));
        });
        return mapLayoutRows(List.of(source, offset), layout, length, formals, row, "addresses");
    }

    /**
     * Restores a sequence from four dense vectors in order: data, lane offsets, dimensions and
     * shape offsets. Both prefix vectors start at zero and must describe every lane exactly once.
     * Empty members and scalars retain their own shape; no template sequence is needed.
     */
    public static Block unpackPackedSequenceRegion(ValueType.Sequence type) {
        var member = denseMember(type);
        var inputs = List.of(new Port("data", vector(member)), new Port("lane_offsets", vector(INDEX)),
                new Port("dimensions", vector(INDEX)), new Port("shape_offsets", vector(INDEX)));
        var steps = unpackPackedSequence(inputs, type, "sequence", Function.identity());
        return StructuredOps.region(inputs, List.of(), steps, steps.getLast().outputs());
    }

    /** Restores the packed fields into a sequence in an existing lexical region. */
    public static List<Step> unpackPackedSequence(List<Port> inputs, ValueType.Sequence type, String output,
                                                   Supplier<String> temporary) {
        return unpackPackedSequence(inputs, type, output, ignored -> temporary.get());
    }

    private static List<Step> unpackPackedSequence(List<Port> inputs, ValueType.Sequence type, String output,
                                                    Function<String, String> temporary) {
        var member = denseMember(type);
        require(inputs.size() == 4 && vector(member).accepts(inputs.getFirst().type())
                        && inputs.subList(1, 4).stream().allMatch(port -> vector(INDEX).accepts(port.type())),
                "Packed sequence requires one dense data vector and three INT64 layout vectors");
        var count = StructuredOps.kernel(inputs, List.of(temporary.apply("checked_count")), values -> {
            var data = values.get(0);
            var laneOffsets = values.get(1);
            var dimensions = values.get(2);
            var shapeOffsets = values.get(3);
            var length = RuntimeAutograd.elements(laneOffsets);
            var invalid = length.notEqualTo(RuntimeAutograd.elements(shapeOffsets))
                    .logicalOr(invalidPrefix(laneOffsets, data)).logicalOr(invalidPrefix(shapeOffsets, dimensions))
                    .logicalOr(Tensor.concat(0, index(0).expandDims(0), dimensions).lessThan(index(0))
                            .cast(DataType.INT64).sum().greaterThan(index(0)));
            return List.of(length.sub(index(1)).add(checkedZero(invalid.logicalNot())));
        });
        var formals = new ArrayList<Port>(5);
        formals.add(new Port(temporary.apply("index"), SCALAR_INDEX));
        formals.addAll(inputs);
        var row = StructuredOps.kernel(formals, List.of(temporary.apply("member")), values -> {
            var data = sliceMember(values.get(1), values.get(2), values.getFirst(), null);
            var shape = sliceMember(values.get(3), values.get(4), values.getFirst(), null);
            return List.of(restoreMember(data, shape, member.shape(), Shape.unranked()));
        });
        return mapLayoutRows(count, formals, row, output, temporary);
    }

    private static Tensor invalidPrefix(Tensor prefix, Tensor data) {
        var last = prefix.gather(RuntimeShapeOps.extent(prefix, 0).sub(index(1)), 0);
        // Compare adjacent positions without creating an empty reduction for the empty sequence.
        var before = Tensor.concat(0, index(0).expandDims(0), prefix);
        var after = Tensor.concat(0, prefix, last.expandDims(0));
        return prefix.gather(index(0), 0).notEqualTo(index(0))
                .logicalOr(last.notEqualTo(RuntimeAutograd.elements(data)))
                .logicalOr(after.lessThan(before).cast(DataType.INT64).sum().greaterThan(index(0)));
    }

    /** Restores the original member shapes, prefixed by the target cotangent axes. */
    public static ValueOperation unpackSequence(String input, ValueType.Sequence type, String gradient, ValueType.Tensor dense, String output) {
        return unpackSequence(input, type, gradient, dense, output, Shape.unranked());
    }

    /** Uses a declared member cotangent shape to constrain otherwise unknown axes. */
    public static ValueOperation unpackSequence(String input, ValueType.Sequence type, String gradient, ValueType.Tensor dense, String output,
                                                Shape declared) {
        var member = floatingMember(type);
        var packed = dense.descriptor().shape();
        require(dense.descriptor().hasSameElementType(member) && (!packed.isRanked() || packed.rank() > 0),
                "SequenceUnpackGradient requires a matching dense cotangent with a trailing packed lane axis");
        var shape = unpackedShape(member.shape(), packed, declared);
        var result = new ValueType.Sequence(new ValueType.Tensor(member.withShape(shape)));
        return operation(ValueKind.SEQUENCE_UNPACK_GRADIENT, List.of(input, gradient), output, result);
    }

    static ValueOperation rebindSequenceUnpack(ValueOperation original, Port originalSequence, Port originalCotangent,
                                              Port sequence, Port cotangent, String output) {
        require(originalSequence.type() instanceof ValueType.Sequence && originalCotangent.type() instanceof ValueType.Tensor
                        && sequence.type() instanceof ValueType.Sequence && cotangent.type() instanceof ValueType.Tensor,
                "SequenceUnpackGradient requires a sequence and dense cotangent");
        var oldMember = floatingMember((ValueType.Sequence) originalSequence.type()).shape();
        var oldPacked = ((ValueType.Tensor) originalCotangent.type()).descriptor().shape();
        var published = floatingMember((ValueType.Sequence) original.outputs().getFirst().type()).shape();
        var independent = independentPublication(published, oldMember, oldPacked);
        return unpackSequence(sequence.name(), (ValueType.Sequence) sequence.type(), cotangent.name(),
                (ValueType.Tensor) cotangent.type(), output, independent);
    }

    private static Shape independentPublication(Shape published, Shape member, Shape packed) {
        if (!published.isRanked()) return Shape.unranked();
        boolean rankPinned = !member.isRanked() || !packed.isRanked();
        var inferred = unpackedShape(member, packed, rankPinned ? unconstrainedAxes(published.rank()) : Shape.unranked());
        Dimension[] pinned = rankPinned ? new Dimension[published.rank()] : null;
        for (int i = 0; i < published.rank(); i++) {
            var extent = published.dimension(i);
            if (extent instanceof StaticDimension && !extent.equals(inferred.dimension(i))) {
                if (pinned == null) pinned = new Dimension[published.rank()];
                pinned[i] = extent;
            }
        }
        if (pinned == null) return Shape.unranked();
        for (int i = 0; i < pinned.length; i++) if (pinned[i] == null) pinned[i] = DimensionExpressions.unknown(0, Optional.empty());
        return Shape.ofDimensions(pinned);
    }

    private static Shape unconstrainedAxes(int rank) {
        var axes = new Dimension[rank];
        for (int i = 0; i < rank; i++) axes[i] = DimensionExpressions.unknown(0, Optional.empty());
        return Shape.ofDimensions(axes);
    }

    /**
     * Decomposes cotangent unpacking into a shape check and a map over the original member indices.
     * The trailing packed axis is validated even when there are no members.
     */
    public static Block unpackSequenceRegion(ValueType.Sequence type, ValueType.Tensor dense, Shape declared) {
        var source = new Port("sequence", type);
        var gradient = new Port("gradient", dense);
        var layout = sequenceLayout(source.name(), type, List.of("lane_offsets", "dimensions", "shape_offsets"));
        var expected = unpackSequence(source.name(), type, gradient.name(), dense, "members", declared);
        var result = (ValueType.Tensor) ((ValueType.Sequence) expected.outputs().getFirst().type()).element();
        var inferred = unpackedShape(floatingMember(type).shape(), dense.descriptor().shape(), Shape.unranked());
        var offsets = layout.outputs().getFirst();
        var length = StructuredOps.kernel(List.of(offsets, gradient), List.of("checked_count"), inputs -> {
            var prefix = inputs.getFirst();
            var count = RuntimeAutograd.elements(prefix).sub(index(1));
            var packed = RuntimeShapeOps.extent(inputs.getLast(), -1);
            return List.of(count.add(checkedZero(packed.equalTo(lastOffset(prefix)))));
        });
        var formals = layoutFormals(gradient, layout);
        var row = StructuredOps.kernel(formals, List.of("member"), inputs -> {
            var i = inputs.getFirst();
            var values = inputs.get(1);
            var data = sliceMember(values, inputs.get(2), i, index(-1).expandDims(0));
            var dimensions = sliceMember(inputs.get(3), inputs.get(4), i, null);
            if (!dense.descriptor().shape().isRanked() || dense.descriptor().shape().rank() != 1)
                dimensions = Tensor.concat(0, RuntimeShapeOps.shape(values, 0, -1), dimensions);
            return List.of(restoreMember(data, dimensions, result.descriptor().shape(), inferred));
        });
        return mapLayoutRows(List.of(source, gradient), layout, length, formals, row, "members");
    }

    private static List<Port> layoutFormals(Port argument, ValueOperation layout) {
        return List.of(new Port("row_index", SCALAR_INDEX), argument, layout.outputs().get(0), layout.outputs().get(1),
                layout.outputs().get(2));
    }

    private static Block mapLayoutRows(List<Port> inputs, ValueOperation layout, Kernel length, List<Port> formals,
                                       Kernel row, String name) {
        var steps = new ArrayList<Step>();
        steps.add(layout);
        steps.addAll(mapLayoutRows(length, formals, row, name, Function.identity()));
        return StructuredOps.region(inputs, List.of(), steps, steps.getLast().outputs());
    }

    private static List<Step> mapLayoutRows(Kernel length, List<Port> formals, Kernel row, String name,
                                           Function<String, String> temporary) {
        var count = length.outputs().getFirst();
        var hasRows = StructuredOps.kernel(List.of(count), List.of(temporary.apply("has_rows")), values ->
                List.of(values.getFirst().greaterThan(index(0))));
        var indices = StructuredOps.kernel(List.of(count), List.of(temporary.apply("indices")), values ->
                List.of(RuntimeShapeOps.iota(values.getFirst())));
        var rows = StructuredOps.split(temporary.apply("rows"), indices.outputs().getFirst(), Optional.empty(), 0, false);
        var body = StructuredOps.region(formals, List.of(), List.of(row), row.outputs());
        var data = formals.subList(1, formals.size());
        var operands = new ArrayList<>(rows.outputs());
        operands.addAll(data);
        var map = StructuredOps.sequenceMap(operands, body, List.of(temporary.apply("mapped")));
        var captures = new ArrayList<>(List.of(count));
        captures.addAll(data);
        var live = StructuredOps.region(List.of(), captures, List.of(indices, rows, map), map.outputs());
        var empty = StructuredOps.sequenceEmpty(temporary.apply("empty"), row.outputs().getFirst().type());
        var absent = StructuredOps.region(List.of(), List.of(), List.of(empty), empty.outputs());
        var output = StructuredOps.conditional(hasRows.outputs().getFirst(), live, absent, List.of(name));
        return List.of(length, hasRows, output);
    }

    private static Tensor restoreMember(Tensor data, Tensor dimensions, Shape expected, Shape inferred) {
        if (expected.isRanked()) {
            int rank = expected.rank();
            dimensions = RuntimeShapeOps.reshape(dimensions, index(rank).expandDims(0), true, Shape.of(rank));
            Tensor valid = null;
            for (int axis = 0; axis < rank; axis++) {
                if (expected.dimension(axis) instanceof StaticDimension fixed
                        && (!inferred.isRanked() || !fixed.equals(inferred.dimension(axis)))) {
                    var match = dimensions.gather(index(axis), 0).equalTo(index(fixed.size()));
                    valid = valid == null ? match : valid.logicalAnd(match);
                }
            }
            if (valid != null) dimensions = dimensions.add(checkedZero(valid));
        }
        return RuntimeShapeOps.reshape(data, dimensions, true, expected);
    }

    private static Tensor lastOffset(Tensor prefix) {
        return RuntimeShapeOps.slice(prefix, index(-1).expandDims(0), index(Long.MAX_VALUE).expandDims(0), null, null,
                Shape.of(1)).squeeze(0);
    }

    private static Tensor checkedZero(Tensor valid) {
        // Specialization validates this reshape without a device bounds check on empty operands.
        return RuntimeShapeOps.reshape(index(0), valid.cast(DataType.INT64).expandDims(0), true, Shape.of(1)).squeeze(0);
    }

    private static Tensor sliceMember(Tensor values, Tensor prefix, Tensor i, Tensor axes) {
        var start = prefix.gather(i, 0);
        var end = prefix.gather(i.add(index(1)), 0);
        return RuntimeShapeOps.slice(values, start.expandDims(0), end.expandDims(0), axes, null);
    }

    private static Tensor index(long value) { return Tensor.scalar(ScalarValue.int64(value)); }

    /** Whether the map describes unformatted dense floating tensor values. */
    public static boolean hasFloatingMapValues(ValueType.Associative map) {
        if (!(map.element() instanceof ValueType.Tensor tensor)) return false;
        var element = tensor.descriptor();
        return !element.hasLogicalFormat() && element.dataType().isFloating();
    }

    /** Whether the sequence describes differentiable, unformatted dense members. */
    public static boolean hasFloatingMembers(ValueType.Sequence type) {
        return type.element() instanceof ValueType.Tensor tensor && tensor.descriptor().dataType().isFloating()
                && !tensor.descriptor().hasLogicalFormat();
    }

    private static Shape unpackedShape(Shape member, Shape packed, Shape declared) {
        boolean knownRank = member.isRanked() && packed.isRanked();
        if (!knownRank && !declared.isRanked()) return Shape.unranked();
        int targetRank = packed.isRanked() ? packed.rank() - 1 : 0;
        int memberRank = member.isRanked() ? member.rank() : 0;
        int minimumRank = Math.addExact(targetRank, memberRank);
        int rank = declared.isRanked() ? declared.rank() : minimumRank;
        require(rank >= minimumRank && (!knownRank || rank == minimumRank),
                "SequenceUnpackGradient output rank differs from the target and member ranks");
        var axes = declared.isRanked() ? declared.dimensions().toArray(Dimension[]::new) : new Dimension[rank];
        for (int axis = 0; axis < targetRank; axis++) setAxis(axes, axis, packed.dimension(axis));
        for (int axis = 0; axis < memberRank; axis++) setAxis(axes, rank - memberRank + axis, member.dimension(axis));
        return Shape.ofDimensions(axes);
    }

    private static void setAxis(Dimension[] axes, int axis, Dimension inferred) {
        if (axes[axis] instanceof StaticDimension) {
            require(!(inferred instanceof StaticDimension) || inferred.equals(axes[axis]),
                    "SequenceUnpackGradient annotation must preserve target and member extents");
        } else if (axes[axis] == null || inferred instanceof StaticDimension) {
            axes[axis] = inferred;
        }
    }

    private static TensorDescriptor mapMember(ValueType.Associative map) {
        require(hasFloatingMapValues(map), "Map adjoints require dense floating values without a logical format");
        return ((ValueType.Tensor) map.element()).descriptor();
    }

    private static TensorDescriptor floatingMember(ValueType.Sequence type) {
        var descriptor = denseMember(type);
        require(descriptor.dataType().isFloating() && !descriptor.hasLogicalFormat(),
                "Sequence adjoints require floating elements without a logical format");
        return descriptor;
    }

    private static TensorDescriptor denseMember(ValueType.Sequence type) {
        if (type.element() instanceof ValueType.Tensor tensor) return tensor.descriptor();
        throw new IllegalArgumentException("Sequence operations require dense tensor elements");
    }

    private static ValueType.Tensor vector(TensorDescriptor element) {
        return new ValueType.Tensor(element.withShape(Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()))));
    }

    private static ValueOperation operation(ValueKind kind, List<String> inputs, String output, ValueType type) {
        return new ValueOperation(kind, inputs, List.of(new Port(output, type)), List.of(), List.of());
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new IllegalArgumentException(message);
    }
}
