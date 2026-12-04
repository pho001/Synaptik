package io.github.pho001.synaptik.ml;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredAdjoints;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.MapValue;
import io.github.pho001.synaptik.execution.SequenceValue;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import java.util.OptionalLong;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class FittedValuesTest {
    @Test void mapsAndTokenFeaturesKeepExactKeysAndMissingValues() {
        var scalar = Shape.scalar();
        var vector = Shape.of(3);
        var element = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, scalar));
        var map = new ValueType.Associative(ValueType.KeyType.STRING, element);
        var indexMap = new ValueType.Associative(ValueType.KeyType.INT64, element);
        var ordinalType = new ValueType.Tensor(new TensorDescriptor(DataType.INT64, vector));
        var floatType = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, vector));
        var textType = new ValueType.Text(vector);
        String cat = "猫\0", beta = "β", missing = "missing";
        var vocabulary = new FittedValues.TextKeys(List.of(cat, beta, missing));
        var dictionary = FittedValues.dictVectorizer("map", "dense", map, vocabulary, false);
        var fitted = FittedValues.zipMap("old_scores", "old_maps", floatType, vocabulary);
        var zipped = FittedValues.rebindZipMap(fitted, dictionary.outputs().getFirst(), "zipped");
        var wrongWidth = new Port("invalid", new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.of(4))));
        assertThrows(IllegalArgumentException.class, () -> FittedValues.rebindZipMap(fitted, wrongWidth, "invalid_maps"));
        var fixed = FittedValues.castMap("indexMap", "fixed", indexMap, FittedValues.ProjectionType.INT64, OptionalLong.of(3));
        var labels = FittedValues.classLabels("ordinals", "labels", vector, List.of(cat, beta), 1);
        var oneHot = FittedValues.oneHotCategories("labels", "oneHot", vector, List.of(cat, beta), true);
        var tfIdf = FittedValues.tfIdf("tokens", "weights", textType, FittedValues.TermWeight.TFIDF, 1, 2, 0,
                new FittedValues.TextTokens(List.of(cat, beta, cat, beta)), List.of(0L, 2L), List.of(1L, 0L, 2L),
                List.of(2f, 3f, .5f));
        var floatKeys = new FittedValues.NumericLabels(FittedValues.LabelNumber.FLOAT32, List.of(0L, (long) Integer.MIN_VALUE, 0x7fc0_0001L));
        var floatLabels = new FittedValues.TextLabels(List.of("positive", "negative", "nan"));
        var fallback = new FittedValues.TextLabels(List.of(""));
        var bits = FittedValues.encodeLabels("floats", "bits", floatType, floatKeys, floatLabels, fallback,
                FittedModels.FloatingKeyEquality.STORED_BITS);
        var numeric = FittedValues.encodeLabels("floats", "numeric", floatType, floatKeys, floatLabels, fallback,
                FittedModels.FloatingKeyEquality.NUMERIC_WITH_NAN);
        var root = new Block(List.of(new Port("map", map), new Port("indexMap", indexMap), new Port("ordinals", ordinalType),
                new Port("tokens", textType), new Port("floats", floatType)), List.of(dictionary, zipped, fixed, labels, oneHot, tfIdf, bits, numeric),
                List.of(dictionary.outputs().getFirst(), zipped.outputs().getFirst(), fixed.outputs().getFirst(),
                        labels.outputs().getFirst(), oneHot.outputs().getFirst(), tfIdf.outputs().getFirst(),
                        bits.outputs().getFirst(), numeric.outputs().getFirst()));
        var schema = new StateSchema(List.of());
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(artifact).compileInference()) {
                var actual = session.runValues(List.of(MapValue.of(map, Map.of(beta, HostValue.floats(scalar, 2), cat, HostValue.floats(scalar, 4))),
                        MapValue.of(indexMap, Map.of(1L, HostValue.floats(scalar, 9))), HostValue.longs(vector, 1, 0, 2),
                        StringTensorValue.of(vector, List.of(cat, beta, cat)),
                        HostValue.floats(vector, 0f, -0f, Float.intBitsToFloat(0x7fc0_0002))));
                assertArrayEquals(new float[]{4, 2, 0}, ((HostValue) actual.get(0)).toFloatArray(), 0);
                var keys = ((MapValue) ((SequenceValue) actual.get(1)).elements().getFirst()).entries();
                assertEquals(3, keys.size());
                assertArrayEquals(new float[]{0}, ((HostValue) keys.get(missing)).toFloatArray(), 0);
                assertArrayEquals(new float[]{4}, ((HostValue) keys.get(cat)).toFloatArray(), 0);
                assertArrayEquals(new long[]{0, 9, 0}, ((HostValue) actual.get(2)).toLongArray());
                assertEquals(List.of(cat, "", beta), ((StringTensorValue) actual.get(3)).strings());
                assertArrayEquals(new float[]{1, 0, 0, 0, 0, 1}, ((HostValue) actual.get(4)).toFloatArray(), 0);
                assertArrayEquals(new float[]{3, 4, .5f}, ((HostValue) actual.get(5)).toFloatArray(), 0);
                assertEquals(List.of("positive", "negative", ""), ((StringTensorValue) actual.get(6)).strings());
                assertEquals(List.of("negative", "negative", "nan"), ((StringTensorValue) actual.get(7)).strings());
            }
        }
    }

    @Test void reboundLabelTablesChangeRankWithoutLosingWideKeysAndDefaults() {
        String key = "猫\0", defaultText = "e\u0301";
        long code = (1L << 56) + 3;
        var input = new Port("new_text", new ValueType.Text(Shape.of(2, 2)));
        var table = FittedValues.categoryCodes("old_text", "encoded", Shape.of(3), List.of(key), List.of(code), -3);
        var encoded = FittedValues.rebindLabels(table, input, "codes");
        var encoder = FittedValues.encodeLabels("old_codes", "encoded_text",
                new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.scalar())),
                new FittedValues.NumericLabels(FittedValues.LabelNumber.INT64, List.of(code)),
                new FittedValues.TextLabels(List.of(key)), new FittedValues.TextLabels(List.of(defaultText)),
                FittedModels.FloatingKeyEquality.STORED_BITS);
        var decoded = FittedValues.rebindLabels(encoder, encoded.outputs().getFirst(), "decoded");
        assertThrows(IllegalArgumentException.class, () -> FittedValues.rebindLabels(encoder, input, "bad"));
        var schema = new StateSchema(List.of());
        var root = new Block(List.of(input), List.of(encoded, decoded),
                List.of(encoded.outputs().getFirst(), decoded.outputs().getFirst()));
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var session = Execution.on(runtime).load(artifact).compileInference()) {
            var actual = session.runValues(List.of(StringTensorValue.of(Shape.of(2, 2), List.of(key, "unknown", key, ""))));
            assertArrayEquals(new long[]{code, -3, code, -3}, ((HostValue) actual.getFirst()).toLongArray());
            var text = (StringTensorValue) actual.getLast();
            assertEquals(Shape.of(2, 2), text.shape());
            assertEquals(List.of(key, defaultText, key, defaultText), text.strings());
        }
    }

    @Test void rebindsIntegerNgramsToMatrixRowsWithoutRoundingTheirKeysOrWeights() {
        long first = (1L << 56) + 3;
        var oldType = new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.of(3)));
        var newType = new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.of(2, 3)));
        var table = FittedValues.tfIdf("old", "old_features", oldType, FittedValues.TermWeight.TFIDF, 1, 1, 0,
                new FittedValues.IntegerTokens(List.of(first, first + 1)), List.of(0L), List.of(2L, 0L), List.of(.25f, -2f));
        var input = new Port("new", newType);
        var rebound = FittedValues.rebindTextFeatures(table, List.of(input), "new_features");
        assertThrows(IllegalArgumentException.class, () -> FittedValues.rebindTextFeatures(table,
                List.of(new Port("not_tokens", new ValueType.Text(Shape.of(3)))), "bad"));
        var schema = new StateSchema(List.of());
        var root = new Block(List.of(input), List.of(rebound), rebound.outputs());
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var session = Execution.on(runtime).load(artifact).compileInference()) {
            var result = (HostValue) session.runValues(List.of(HostValue.longs(Shape.of(2, 3),
                    first, first, first + 1, first + 1, first + 1, first - 1))).getFirst();
            assertEquals(Shape.of(2, 3), result.descriptor().shape());
            assertArrayEquals(new float[]{-2f, 0, .5f, -4f, 0, 0}, result.toFloatArray(), 0);
        }
    }

    @Test void nativeJacobianUsesFittedTokenWeightsAtTheReplacementRank() {
        var scalar = Shape.scalar();
        var x = new Port("x", new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, scalar)));
        var tokens = new Port("tokens", new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.unranked())));
        long first = (1L << 56) + 3;
        var table = FittedValues.tfIdf(tokens.name(), "features", tokens.type(), FittedValues.TermWeight.TFIDF, 1, 1, 0,
                new FittedValues.IntegerTokens(List.of(first, first + 1)), List.of(0L), List.of(2L, 0L), List.of(.25f, -2f));
        var loss = StructuredOps.kernel(List.of(x, table.outputs().getFirst()), List.of("loss"),
                args -> List.of(args.getFirst().mul(args.getLast().sum())));
        var objective = StructuredOps.region(List.of(x, tokens), List.of(), List.of(table, loss), loss.outputs());
        var matrix = Shape.of(2, 3);
        var replacement = new Port("replacement", new ValueType.Tensor(new TensorDescriptor(DataType.INT64, matrix)));
        var temporary = new AtomicInteger();
        var root = StructuredAdjoints.jacobianAt(objective, List.of(x, replacement), List.of(0), List.of("derivative"),
                () -> "work_" + temporary.getAndIncrement()).orElseThrow();
        var schema = new StateSchema(List.of());
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var session = Execution.on(runtime).load(artifact).polymorphic().compileInference()) {
            var input = HostValue.floats(scalar, 5);
            var rows = HostValue.longs(matrix, first, first, first + 1, first, first - 1, first + 1);
            var result = (HostValue) session.runValues(List.of(input, rows)).getFirst();
            assertArrayEquals(new float[]{-3.25f}, result.toFloatArray(), 0, provider);
        }
    }

    @Test void nativeJacobianUsesTheSelectedFixedScoreRowAndChecksItsIndex() {
        var scalar = Shape.scalar();
        var x = new Port("x", new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, scalar)));
        var scoreType = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()));
        var scores = new Port("scores", scoreType);
        var row = new Port("row", new ValueType.Tensor(new TensorDescriptor(DataType.INT64, scalar)));
        var zip = FittedValues.zipMap(scores.name(), "rows", scoreType, new FittedValues.TextKeys(List.of("a", "雪")));
        var selected = StructuredOps.sequenceAt("selected", zip.outputs().getFirst(), row);
        var dense = FittedValues.dictVectorizer("selected", "dense", (ValueType.Associative) selected.outputs().getFirst().type(),
                new FittedValues.TextKeys(List.of("雪", "missing", "a")), false);
        var loss = StructuredOps.kernel(List.of(x, dense.outputs().getFirst()), List.of("loss"), args ->
                List.of(args.getFirst().mul(args.getLast().sum())));
        var objective = StructuredOps.region(List.of(x, scores, row), List.of(), List.of(zip, selected, dense, loss), loss.outputs());
        var matrix = Shape.of(2, 2);
        var replacement = new Port("replacement", new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, matrix)));
        var temporary = new AtomicInteger();
        var root = StructuredAdjoints.jacobianAt(objective, List.of(x, replacement, row), List.of(0), List.of("derivative"),
                () -> "work_" + temporary.getAndIncrement()).orElseThrow();
        var schema = new StateSchema(List.of());
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var session = Execution.on(runtime).load(artifact).polymorphic().compileInference()) {
            var input = HostValue.floats(scalar, 5);
            var rows = HostValue.floats(matrix, 3, 5, -2, 11);
            var first = (HostValue) session.runValues(List.of(input, rows, HostValue.longs(scalar, 0))).getFirst();
            var last = (HostValue) session.runValues(List.of(input, rows, HostValue.longs(scalar, -1))).getFirst();
            assertArrayEquals(new float[]{8}, first.toFloatArray(), 0, provider);
            assertArrayEquals(new float[]{9}, last.toFloatArray(), 0, provider);
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(input, rows, HostValue.longs(scalar, -3))), provider);
        }
    }
}
