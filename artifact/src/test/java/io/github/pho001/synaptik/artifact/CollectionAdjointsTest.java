package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class CollectionAdjointsTest {
    @Test void constructsTypedMapInstructions() {
        var map = new ValueType.Associative(ValueType.KeyType.STRING, tensor(DataType.FLOAT64, Shape.scalar()));
        var packed = CollectionAdjoints.packMap("m", map, "lanes");
        assertEquals(ValueKind.MAP_PACK, packed.kind());
        assertEquals(List.of("m"), packed.inputs());
        var packedType = assertInstanceOf(ValueType.Tensor.class, packed.outputs().getFirst().type());
        assertEquals(DataType.FLOAT64, packedType.descriptor().dataType());
        assertEquals(1, packedType.descriptor().shape().rank());
        assertTrue(packedType.descriptor().shape().dimension(0).staticSize().isEmpty());

        var projection = operation(ValueKind.ML_DICT_VECTORIZER, "m", "projection", tensor(DataType.FLOAT64, Shape.of(1, 3)),
                List.of(), List.of("STRING", "z", "missing", "a"));
        var coordinates = CollectionAdjoints.projectionIndices("m", map, "indices", projection);
        assertEquals(ValueKind.MAP_PROJECTION_INDICES, coordinates.kind());
        assertEquals(List.of(new Port("indices", tensor(DataType.INT64, Shape.of(3, 1)))), coordinates.outputs());
        assertEquals(projection.text(), coordinates.text());

        var gradients = CollectionAdjoints.unpackMap("m", map, "dense", tensor(DataType.FLOAT64, Shape.of(0, 2, 4)), "g");
        assertEquals(List.of("m", "dense"), gradients.inputs());
        assertEquals(List.of(new Port("g", new ValueType.Associative(ValueType.KeyType.STRING,
                tensor(DataType.FLOAT64, Shape.of(0, 2))))), gradients.outputs());
        assertThrows(IllegalArgumentException.class, () -> CollectionAdjoints.unpackMap("m", map,
                "dense", tensor(DataType.FLOAT32, Shape.of(4)), "g"));
    }

    @Test void constructsTypedSequenceLayoutAddressesAndCotangents() {
        var count = new DynamicDimension("count");
        var member = Shape.ofDimensions(count, Shape.of(0).dimension(0));
        var sequence = new ValueType.Sequence(tensor(DataType.FLOAT32, member));
        assertTrue(CollectionAdjoints.hasFloatingMembers(sequence));
        var addresses = CollectionAdjoints.sequenceAddresses("s", sequence,
                new Port("start", tensor(DataType.INT64, Shape.scalar())), "addresses");
        assertEquals(List.of("s", "start"), addresses.inputs());
        assertEquals(List.of(new Port("addresses", new ValueType.Sequence(tensor(DataType.INT64, member)))), addresses.outputs());
        assertThrows(IllegalArgumentException.class, () -> CollectionAdjoints.sequenceAddresses("s", sequence,
                new Port("start", tensor(DataType.INT64, Shape.of(1))), "addresses"));

        var layout = CollectionAdjoints.sequenceLayout("s", sequence, List.of("lanes", "dimensions", "shapes"));
        assertEquals(ValueKind.SEQUENCE_LAYOUT, layout.kind());
        assertEquals(List.of("lanes", "dimensions", "shapes"), layout.outputs().stream().map(Port::name).toList());
        for (var output : layout.outputs()) {
            var type = assertInstanceOf(ValueType.Tensor.class, output.type());
            assertEquals(DataType.INT64, type.descriptor().dataType());
            assertEquals(1, type.descriptor().shape().rank());
        }
        assertEquals(ValueKind.SEQUENCE_PACK, CollectionAdjoints.packSequence("s", sequence, "lanes").kind());

        var dense = tensor(DataType.FLOAT32, Shape.of(2, 8));
        var gradients = CollectionAdjoints.unpackSequence("s", sequence, "dense", dense, "g", Shape.of(2, 4, 0));
        assertEquals(List.of(new Port("g", new ValueType.Sequence(tensor(DataType.FLOAT32, Shape.of(2, 4, 0))))), gradients.outputs());
        assertThrows(IllegalArgumentException.class, () -> CollectionAdjoints.unpackSequence("s", sequence, "dense", dense,
                "g", Shape.of(3, 4, 0)));
    }

    @Test void routesZipMapColumnsForVocabularyAndBothCastForms() {
        var map = new ValueType.Associative(ValueType.KeyType.INT64, tensor(DataType.FLOAT32, Shape.scalar()));
        var zipper = operation(ValueKind.ML_ZIP_MAP, "data", "maps", new ValueType.Sequence(map), List.of(4L, 1L), List.of("INT64"));
        var vocabulary = operation(ValueKind.ML_DICT_VECTORIZER, "map", "result", tensor(DataType.FLOAT32, Shape.of(3)),
                List.of(1L, 3L, 4L), List.of("INT64"));
        var gathered = assertInstanceOf(CollectionAdjoints.GatherColumns.class, CollectionAdjoints.zipMapColumns(zipper, vocabulary));
        assertTrue(gathered.appendZero());
        assertArrayEquals(new long[]{1, 2, 0}, gathered.columns());

        var dense = operation(ValueKind.ML_CAST_MAP, "map", "result", tensor(DataType.FLOAT32, Shape.of(2)), List.of(-1L), List.of("TO_FLOAT"));
        var sorted = assertInstanceOf(CollectionAdjoints.GatherColumns.class, CollectionAdjoints.zipMapColumns(zipper, dense));
        assertFalse(sorted.appendZero());
        assertArrayEquals(new long[]{1, 0}, sorted.columns());

        var sparse = operation(ValueKind.ML_CAST_MAP, "map", "result", tensor(DataType.FLOAT32, Shape.of(5)), List.of(5L), List.of("TO_FLOAT"));
        var scattered = assertInstanceOf(CollectionAdjoints.ScatterColumns.class, CollectionAdjoints.zipMapColumns(zipper, sparse));
        assertEquals(5, scattered.width());
        assertArrayEquals(new long[]{4, 1}, scattered.columns());
    }

    private static ValueType.Tensor tensor(DataType type, Shape shape) {
        return new ValueType.Tensor(new TensorDescriptor(type, shape));
    }

    private static ValueOperation operation(ValueKind kind, String input, String output, ValueType type,
                                            List<Long> integers, List<String> text) {
        return new ValueOperation(kind, List.of(input), List.of(new Port(output, type)), integers, text);
    }
}
