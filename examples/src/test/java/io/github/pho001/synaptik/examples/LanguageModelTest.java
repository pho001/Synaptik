package io.github.pho001.synaptik.examples;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class LanguageModelTest {
    @Test void windowBoundaryKeepsEverySuccessorAndPadsSequenceAndBatchTailsWithoutTargets() {
        String text = "a b c\nd e f";
        var windows = LanguageModelData.windows(text, LanguageModelData.fit(text), 3, 4);
        var rows = windows.rows();
        assertArrayEquals(new long[]{2, 3, 4}, rows.get(0).get(0).toLongArray());
        assertArrayEquals(new long[]{3, 4, 5}, rows.get(0).get(2).toLongArray());
        assertArrayEquals(new byte[]{1, 1, 1}, rows.get(0).get(1).toByteArray());
        assertArrayEquals(new long[]{5, 6, 0}, rows.get(1).get(0).toLongArray());
        assertArrayEquals(new long[]{6, 7, 0}, rows.get(1).get(2).toLongArray());
        assertArrayEquals(new byte[]{1, 1, 0}, rows.get(1).get(1).toByteArray());
        for (int row = 2; row < 4; row++) {
            assertArrayEquals(new long[3], rows.get(row).get(0).toLongArray());
            assertArrayEquals(new byte[3], rows.get(row).get(1).toByteArray());
            assertArrayEquals(new long[3], rows.get(row).get(2).toLongArray());
        }
        assertEquals(5, windows.transitions());
    }

    @Test void singleTokenCorpusCannotPretendToHaveNextTokenTrainingData() {
        assertThrows(IllegalArgumentException.class,
                () -> LanguageModelData.windows("one", LanguageModelData.fit("one"), 3, 4));
    }

    @Test void ignoredNanPaddingHasZeroLossAndGradientAndDoesNotDiluteValidTokenMean() {
        Tensor logits = Tensor.input(DataType.FLOAT32, Shape.of(1, 3, 3));
        Tensor targets = Tensor.input(DataType.INT64, Shape.of(1, 3));
        Tensor loss = LanguageModel.meanLoss(logits, targets);
        var bindings = Map.of(logits, HostValue.floats(Shape.of(1, 3, 3),
                        0, 0, 0, Float.NaN, Float.NaN, Float.NaN, 0, 0, 0),
                targets, HostValue.longs(Shape.of(1, 3), 1, 0, 2));
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            assertArrayEquals(new float[]{(float) Math.log(3), 0, (float) Math.log(3)},
                    execution.compute(LanguageModel.tokenLosses(logits, targets), bindings).toFloatArray(), 1e-7f);
            var backward = execution.backward(loss, List.of(logits), bindings);
            assertEquals(Math.log(3), backward.objective().toFloatArray()[0], 1e-7);
            assertArrayEquals(new float[]{1f / 6, -1f / 3, 1f / 6, 0, 0, 0, 1f / 6, 1f / 6, -1f / 3},
                    backward.gradients().getFirst().toFloatArray(), 1e-7f);
            float[] allNan = new float[9];
            Arrays.fill(allNan, Float.NaN);
            var ignored = execution.backward(loss, List.of(logits), Map.of(
                    logits, HostValue.floats(Shape.of(1, 3, 3), allNan),
                    targets, HostValue.longs(Shape.of(1, 3), 0, 0, 0)));
            assertEquals(0f, ignored.objective().toFloatArray()[0]);
            assertArrayEquals(new float[9], ignored.gradients().getFirst().toFloatArray());
        }
    }
}
