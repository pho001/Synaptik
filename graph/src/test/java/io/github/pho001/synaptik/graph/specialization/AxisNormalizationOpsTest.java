package io.github.pho001.synaptik.graph.specialization;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.AxisNormalizationOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class AxisNormalizationOpsTest {
    @Test void layerStatisticsKeepPrefixAndAffineCannotWidenSymbolicInput() {
        var batch = new DynamicDimension("batch");
        var width = new DynamicDimension("width");
        var parameterWidth = new DynamicDimension("parameter_width");
        var one = new StaticDimension(1);
        var shape = Shape.ofDimensions(batch, new StaticDimension(2), width);
        var stats = Shape.ofDimensions(batch, one, one);
        var x = Tensor.input(DataType.FLOAT64, shape);
        var scale = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(parameterWidth));
        var bias = Tensor.input(DataType.FLOAT64, stats);
        var result = AxisNormalizationOps.layer(x, scale, bias, -2, DataType.BFLOAT16, 1e-5f);

        assertEquals(shape, result.output().descriptor().shape());
        for (var saved : List.of(result.mean(), result.inverseStandardDeviation())) {
            assertEquals(stats, saved.descriptor().shape());
            assertEquals(DataType.BFLOAT16, saved.descriptor().dataType());
        }
        var captured = GraphCapture.capture(CaptureRequest.forward(
                List.of(result.output(), result.mean(), result.inverseStandardDeviation())).withInputs(List.of(x, scale, bias)));
        for (long size : new long[] {1, 4}) {
            var concrete = GraphSpecializer.specialize(captured,
                    new ShapeBindings(Map.of(batch, 3L, width, 4L, parameterWidth, size)));
            var outputs = concrete.forwardOutputs();
            assertEquals(Shape.of(3, 2, 4), concrete.graph().value(outputs.getFirst()).descriptor().shape());
            assertEquals(Shape.of(3, 1, 1), concrete.graph().value(outputs.get(1)).descriptor().shape());
            assertEquals(Shape.of(3, 1, 1), concrete.graph().value(outputs.get(2)).descriptor().shape());
        }
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(captured,
                new ShapeBindings(Map.of(batch, 3L, width, 1L, parameterWidth, 4L))));
    }
}
