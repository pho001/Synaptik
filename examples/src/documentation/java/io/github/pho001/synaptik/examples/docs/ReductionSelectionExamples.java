package io.github.pho001.synaptik.examples.docs;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.Selection;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.xla.XlaBackend;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/** Initialized canonical examples for reduction, pooling and selection models. */
public final class ReductionSelectionExamples {
    private ReductionSelectionExamples() {}

    /** @return FLOAT32 [2,1] result with each entry 6 */
    public static Tensor sum() {
        // @start region="sum"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        int[] axes = {-1};
        boolean keepDimensions = true;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("sum").sum(axes, keepDimensions).build();
        Tensor output = model.forward(x); // FLOAT32 [2,1], each entry 6
        // @end region="sum"
        return output;
    }

    /** @return FLOAT32 [2,1] result with each entry 2 */
    public static Tensor mean() {
        // @start region="mean"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.bfloat16(2));
        int[] axes = {-1};
        boolean keepDimensions = true;
        PrecisionPolicy policy = PrecisionPolicy.MIXED_BFLOAT16;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("mean").mean(axes, keepDimensions).build();
        Tensor output = model.forward(x); // FLOAT32 [2,1], each entry 2
        // @end region="mean"
        return output;
    }

    /** @return FLOAT32 [2,1] result with each entry 2 */
    public static Tensor min() {
        // @start region="min"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        int[] axes = {-1};
        boolean keepDimensions = true;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("min").min(axes, keepDimensions).build();
        Tensor output = model.forward(x); // FLOAT32 [2,1], each entry 2
        // @end region="min"
        return output;
    }

    /** @return FLOAT32 [2,1] result with each entry 2 */
    public static Tensor max() {
        // @start region="max"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        int[] axes = {-1};
        boolean keepDimensions = true;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("max").max(axes, keepDimensions).build();
        Tensor output = model.forward(x); // FLOAT32 [2,1], each entry 2
        // @end region="max"
        return output;
    }

    /** @return FLOAT32 [2,1] result with each entry 8 */
    public static Tensor prod() {
        // @start region="prod"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        int[] axes = {-1};
        boolean keepDimensions = true;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("prod").prod(axes, keepDimensions).build();
        Tensor output = model.forward(x); // FLOAT32 [2,1], each entry 8
        // @end region="prod"
        return output;
    }

    /** @return FLOAT32 [2,1] result with each entry 2 + log(3) */
    public static Tensor logSumExp() {
        // @start region="logSumExp"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        int[] axes = {-1};
        boolean keepDimensions = true;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("logSumExp").logSumExp(axes, keepDimensions).build();
        Tensor output = model.forward(x); // FLOAT32 [2,1], each entry 2 + log(3)
        // @end region="logSumExp"
        return output;
    }

    /** @return FLOAT32 [2,1] result with each entry 0 */
    public static Tensor variance() {
        // @start region="variance"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        int[] axes = {-1};
        boolean keepDimensions = true;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("variance").variance(axes, keepDimensions).build();
        Tensor output = model.forward(x); // FLOAT32 [2,1], each entry 0
        // @end region="variance"
        return output;
    }

    /** @return FLOAT32 [2,1] result with each entry 0 */
    public static Tensor standardDeviation() {
        // @start region="standardDeviation"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        int[] axes = {-1};
        boolean keepDimensions = true;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("standardDeviation").standardDeviation(axes, keepDimensions).build();
        Tensor output = model.forward(x); // FLOAT32 [2,1], each entry 0
        // @end region="standardDeviation"
        return output;
    }

    /** @return FLOAT32 [2,1] result with each entry 6 */
    public static Tensor l1Norm() {
        // @start region="l1Norm"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        int[] axes = {-1};
        boolean keepDimensions = true;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("l1Norm").l1Norm(axes, keepDimensions).build();
        Tensor output = model.forward(x); // FLOAT32 [2,1], each entry 6
        // @end region="l1Norm"
        return output;
    }

    /** @return FLOAT32 [2,1] result with each entry sqrt(12) */
    public static Tensor l2Norm() {
        // @start region="l2Norm"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        int[] axes = {-1};
        boolean keepDimensions = true;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("l2Norm").l2Norm(axes, keepDimensions).build();
        Tensor output = model.forward(x); // FLOAT32 [2,1], each entry sqrt(12)
        // @end region="l2Norm"
        return output;
    }

    /** @return FLOAT32 [1,1,2] pooled twos */
    public static Tensor maxPool1d() {
        // @start region="maxPool1d"
        Tensor x = Tensor.full(Shape.of(1, 1, 4), ScalarValue.float32(2));
        MaxPool1dAttrs geometry = new MaxPool1dAttrs(2, 2, 0, 1, false);
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("maxPool1d").maxPool1d(geometry).build();
        Tensor output = model.forward(x); // FLOAT32 [1,1,2], all 2; no padding
        // @end region="maxPool1d"
        return output;
    }

    /** @return FLOAT32 [1,1,2,2] pooled twos */
    public static Tensor maxPool2d() {
        // @start region="maxPool2d"
        Tensor x = Tensor.full(Shape.of(1, 1, 4, 4), ScalarValue.float32(2));
        MaxPool2dAttrs geometry = new MaxPool2dAttrs(2, 2, 2, 2, 0, 0, 1, 1, false);
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("maxPool2d").maxPool2d(geometry).build();
        Tensor output = model.forward(x); // FLOAT32 [1,1,2,2], all 2; no padding
        // @end region="maxPool2d"
        return output;
    }

    /** @return FLOAT32 [1,1,2,2,2] pooled twos */
    public static Tensor maxPool3d() {
        // @start region="maxPool3d"
        Tensor x = Tensor.full(Shape.of(1, 1, 4, 4, 4), ScalarValue.float32(2));
        MaxPool3dAttrs geometry = new MaxPool3dAttrs(2, 2, 2, 2, 2, 2, 0, 0, 0, 1, 1, 1, false);
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("maxPool3d").maxPool3d(geometry).build();
        Tensor output = model.forward(x); // FLOAT32 [1,1,2,2,2], all 2; no padding
        // @end region="maxPool3d"
        return output;
    }

    /** @return FLOAT32 [1,1,2] pooled twos */
    public static Tensor averagePool1d() {
        // @start region="averagePool1d"
        Tensor x = Tensor.full(Shape.of(1, 1, 4), ScalarValue.float32(2));
        AveragePool1dAttrs geometry = new AveragePool1dAttrs(2, 2, 0, 1, false);
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("averagePool1d").averagePool1d(geometry).build();
        Tensor output = model.forward(x); // FLOAT32 [1,1,2], all 2; no padding
        // @end region="averagePool1d"
        return output;
    }

    /** @return FLOAT32 [1,1,2,2] pooled twos */
    public static Tensor averagePool2d() {
        // @start region="averagePool2d"
        Tensor x = Tensor.full(Shape.of(1, 1, 4, 4), ScalarValue.float32(2));
        AveragePool2dAttrs geometry = new AveragePool2dAttrs(2, 2, 2, 2, 0, 0, 1, 1, false);
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("averagePool2d").averagePool2d(geometry).build();
        Tensor output = model.forward(x); // FLOAT32 [1,1,2,2], all 2; no padding
        // @end region="averagePool2d"
        return output;
    }

    /** @return FLOAT32 [1,1,2,2,2] pooled twos */
    public static Tensor averagePool3d() {
        // @start region="averagePool3d"
        Tensor x = Tensor.full(Shape.of(1, 1, 4, 4, 4), ScalarValue.float32(2));
        AveragePool3dAttrs geometry = new AveragePool3dAttrs(2, 2, 2, 2, 2, 2, 0, 0, 0, 1, 1, 1, false);
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("averagePool3d").averagePool3d(geometry).build();
        Tensor output = model.forward(x); // FLOAT32 [1,1,2,2,2], all 2; no padding
        // @end region="averagePool3d"
        return output;
    }

    /** @return FLOAT32 [2,3] spatially pooled twos */
    public static Tensor globalAveragePool1d() {
        // @start region="globalAveragePool1d"
        Tensor x = Tensor.full(Shape.of(2, 3, 4), ScalarValue.float32(2));
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("globalAveragePool1d").globalAveragePool1d().build();
        Tensor output = model.forward(x); // FLOAT32 [2,3], all 2; batch/channel retained
        // @end region="globalAveragePool1d"
        return output;
    }

    /** @return FLOAT32 [2,3] spatially pooled twos */
    public static Tensor globalAveragePool2d() {
        // @start region="globalAveragePool2d"
        Tensor x = Tensor.full(Shape.of(2, 3, 4, 4), ScalarValue.float32(2));
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("globalAveragePool2d").globalAveragePool2d().build();
        Tensor output = model.forward(x); // FLOAT32 [2,3], all 2; batch/channel retained
        // @end region="globalAveragePool2d"
        return output;
    }

    /** @return FLOAT32 [2,3] spatially pooled twos */
    public static Tensor globalAveragePool3d() {
        // @start region="globalAveragePool3d"
        Tensor x = Tensor.full(Shape.of(2, 3, 4, 4, 4), ScalarValue.float32(2));
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("globalAveragePool3d").globalAveragePool3d().build();
        Tensor output = model.forward(x); // FLOAT32 [2,3], all 2; batch/channel retained
        // @end region="globalAveragePool3d"
        return output;
    }

    /** @return FLOAT32 [2,3] spatially pooled twos */
    public static Tensor globalMaxPool1d() {
        // @start region="globalMaxPool1d"
        Tensor x = Tensor.full(Shape.of(2, 3, 4), ScalarValue.float32(2));
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("globalMaxPool1d").globalMaxPool1d().build();
        Tensor output = model.forward(x); // FLOAT32 [2,3], all 2; batch/channel retained
        // @end region="globalMaxPool1d"
        return output;
    }

    /** @return FLOAT32 [2,3] spatially pooled twos */
    public static Tensor globalMaxPool2d() {
        // @start region="globalMaxPool2d"
        Tensor x = Tensor.full(Shape.of(2, 3, 4, 4), ScalarValue.float32(2));
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("globalMaxPool2d").globalMaxPool2d().build();
        Tensor output = model.forward(x); // FLOAT32 [2,3], all 2; batch/channel retained
        // @end region="globalMaxPool2d"
        return output;
    }

    /** @return FLOAT32 [2,3] spatially pooled twos */
    public static Tensor globalMaxPool3d() {
        // @start region="globalMaxPool3d"
        Tensor x = Tensor.full(Shape.of(2, 3, 4, 4, 4), ScalarValue.float32(2));
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("globalMaxPool3d").globalMaxPool3d().build();
        Tensor output = model.forward(x); // FLOAT32 [2,3], all 2; batch/channel retained
        // @end region="globalMaxPool3d"
        return output;
    }

    /** @return FLOAT32 [2] = [2,2] */
    public static Tensor select() {
        // @start region="select"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT32);
        int axis = -1;
        long index = -1;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT64;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy).named("select").select(axis, index).build();
        Tensor output = model.forward(x); // FLOAT32 [2] = [2,2]
        // @end region="select"
        return output;
    }

    /** @return BOOL [3] = [false,true,false] */
    public static Tensor oneHot() {
        // @start region="oneHot"
        Tensor x = Tensor.scalar(ScalarValue.int32(1));
        long depth = 3;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy).named("oneHot").oneHot(depth).build();
        Tensor output = model.forward(x); // BOOL [3] = [false,true,false]
        // @end region="oneHot"
        return output;
    }

    /** @return INT64 [2,1] = [[2],[2]] */
    public static Tensor argMax() {
        // @start region="argMax"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT32);
        int axis = -1;
        boolean keepDimensions = true;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("argMax").argMax(axis, keepDimensions).build();
        Tensor output = model.forward(x); // INT64 [2,1] = [[2],[2]]
        // @end region="argMax"
        return output;
    }

    /** @return INT64 [2,1] = [[0],[0]] */
    public static Tensor argMin() {
        // @start region="argMin"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT32);
        int axis = -1;
        boolean keepDimensions = true;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .named("argMin").argMin(axis, keepDimensions).build();
        Tensor output = model.forward(x); // INT64 [2,1] = [[0],[0]]
        // @end region="argMin"
        return output;
    }

    /** @return FLOAT32 [2,2] = [[1,1],[1,1]] */
    public static Tensor gather() {
        // @start region="gather"
        Tensor x = Tensor.iota(Shape.of(3, 2), 0, DataType.INT32).cast(DataType.FLOAT32);
        Tensor indices = Tensor.full(Shape.of(2), ScalarValue.int32(1));
        int axis = 0;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .input("indices", indices.descriptor()).named("gather").gather("indices", axis).build();
        Tensor output = model.forward(List.of(x, indices)).getFirst(); // FLOAT32 [2,2] = [[1,1],[1,1]]
        // @end region="gather"
        return output;
    }

    /** @return FLOAT32 [2,2] = [[1,1],[1,1]] */
    public static Tensor gatherElements() {
        // @start region="gatherElements"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT32);
        Tensor indices = Tensor.full(Shape.of(2, 2), ScalarValue.int32(1));
        int axis = 1;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .input("indices", indices.descriptor()).named("gatherElements").gatherElements("indices", axis).build();
        Tensor output = model.forward(List.of(x, indices)).getFirst(); // FLOAT32 [2,2] = [[1,1],[1,1]]
        // @end region="gatherElements"
        return output;
    }

    /** @return FLOAT32 [2,2] = [[1,1],[1,1]] */
    public static Tensor gatherNd() {
        // @start region="gatherNd"
        Tensor x = Tensor.iota(Shape.of(3, 2), 0, DataType.INT32).cast(DataType.FLOAT32);
        Tensor indices = Tensor.full(Shape.of(2, 1), ScalarValue.int64(1));
        int batchDimensions = 0;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(x.descriptor()).precision(policy)
                .input("indices", indices.descriptor()).named("gatherNd").gatherNd("indices", batchDimensions).build();
        Tensor output = model.forward(List.of(x, indices)).getFirst(); // FLOAT32 [2,2] = [[1,1],[1,1]]
        // @end region="gatherNd"
        return output;
    }

    /** @return [FLOAT32 values [2,2] = [[2,1],[2,1]], INT64 indices [2,2] = [[2,1],[2,1]]] */
    public static List<Tensor> topK() {
        // @start region="topK"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT32);
        long k = 2;
        int axis = -1;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Selection.topK("topK", x.descriptor(), k, axis, policy);
        List<Tensor> output = model.forward(List.of(x)); // [FLOAT32 values [2,2] = [[2,1],[2,1]], INT64 indices [2,2] = [[2,1],[2,1]]]
        // @end region="topK"
        return output;
    }

    /** Invokes every canonical snippet and checks representative CPU values and reverse-mode derivatives. */
    public static void verify() {
        sum();
        mean();
        min();
        max();
        prod();
        logSumExp();
        variance();
        standardDeviation();
        l1Norm();
        l2Norm();
        maxPool1d();
        maxPool2d();
        maxPool3d();
        averagePool1d();
        averagePool2d();
        averagePool3d();
        globalAveragePool1d();
        globalAveragePool2d();
        globalAveragePool3d();
        globalMaxPool1d();
        globalMaxPool2d();
        globalMaxPool3d();
        select();
        oneHot();
        argMax();
        argMin();
        gather();
        gatherElements();
        gatherNd();
        topK();
        Tensor rankTwo = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        try {
            Model.builder().inputExact(rankTwo.descriptor()).globalAveragePool1d().build();
            throw new AssertionError("Global pooling accepted missing spatial axis");
        } catch (IllegalArgumentException expected) {
            // Rank is part of the channels-first pooling contract.
        }
        int[] callerAxes = {1};
        Model copiedAxes = Model.builder().inputExact(rankTwo.descriptor()).precision(PrecisionPolicy.FLOAT32)
                .named("copiedAxes").sum(callerAxes, true).build();
        callerAxes[0] = 0;
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            expect(execution.compute(copiedAxes.forward(rankTwo), Map.of()), Shape.of(2, 1), 6, 6);
            Tensor globalInput = Tensor.input(DataType.FLOAT32, Shape.of(2, 2, 2));
            Model globalAverage = Model.builder().inputExact(globalInput.descriptor())
                    .named("globalAverage").globalAveragePool1d().build();
            Model globalMaximum = Model.builder().inputExact(globalInput.descriptor())
                    .named("globalMaximum").globalMaxPool1d().build();
            Map<Tensor, HostValue> globalFeed = Map.of(globalInput,
                    HostValue.floats(Shape.of(2, 2, 2), 1, 2, 3, 4, 5, 6, 7, 8));
            expect(execution.compute(globalAverage.forward(globalInput), globalFeed),
                    Shape.of(2, 2), 1.5f, 3.5f, 5.5f, 7.5f);
            expect(execution.compute(globalMaximum.forward(globalInput), globalFeed),
                    Shape.of(2, 2), 2, 4, 6, 8);
            var globalGradient = execution.backward(globalAverage.forward(globalInput).sum(),
                    List.of(globalInput), globalFeed);
            expect(globalGradient.gradients().getFirst(), Shape.of(2, 2, 2),
                    .5f, .5f, .5f, .5f, .5f, .5f, .5f, .5f);
            expect(execution.compute(sum(), Map.of()), Shape.of(2, 1), 6, 6);
            expect(execution.compute(mean(), Map.of()), Shape.of(2, 1), 2, 2);
            expect(execution.compute(variance(), Map.of()), Shape.of(2, 1), 0, 0);
            expect(execution.compute(logSumExp(), Map.of()), Shape.of(2, 1),
                    (float) (2 + Math.log(3)), (float) (2 + Math.log(3)));
            expect(execution.compute(averagePool1d(), Map.of()), Shape.of(1, 1, 2), 2, 2);
            expect(execution.compute(globalAveragePool2d(), Map.of()), Shape.of(2, 3), 2, 2, 2, 2, 2, 2);
            expect(execution.compute(gather(), Map.of()), Shape.of(2, 2), 1, 1, 1, 1);
            expect(execution.compute(gatherElements(), Map.of()), Shape.of(2, 2), 1, 1, 1, 1);
            expect(execution.compute(gatherNd(), Map.of()), Shape.of(2, 2), 1, 1, 1, 1);
            List<Tensor> selected = topK();
            expect(execution.compute(selected.get(0), Map.of()), Shape.of(2, 2), 2, 1, 2, 1);
            HostValue indices = execution.compute(selected.get(1), Map.of());
            if (indices.descriptor().dataType() != DataType.INT64
                    || !indices.descriptor().shape().equals(Shape.of(2, 2))
                    || !Arrays.equals(indices.toLongArray(), new long[] {2, 1, 2, 1}))
                throw new AssertionError("topK lost or changed its index output");

            Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
            Model variance = Model.builder().inputExact(x.descriptor()).precision(PrecisionPolicy.FLOAT32)
                    .named("variance").variance(1, true).build();
            var reduced = execution.backward(variance.forward(x).sum(), List.of(x), Map.of(
                    x, HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6)));
            expect(reduced.objective(), Shape.scalar(), 4f / 3);
            expect(reduced.gradients().getFirst(), Shape.of(2, 3), -2f / 3, 0, 2f / 3, -2f / 3, 0, 2f / 3);

            Tensor spatial = Tensor.input(DataType.FLOAT32, Shape.of(1, 1, 4));
            var geometry = new AveragePool1dAttrs(2, 2, 0, 1, false);
            Model average = Model.builder().inputExact(spatial.descriptor()).named("average")
                    .averagePool1d(geometry).build();
            var pooled = execution.backward(average.forward(spatial).sum(), List.of(spatial), Map.of(
                    spatial, HostValue.floats(Shape.of(1, 1, 4), 1, 3, 2, 6)));
            expect(pooled.objective(), Shape.scalar(), 6);
            expect(pooled.gradients().getFirst(), Shape.of(1, 1, 4), .5f, .5f, .5f, .5f);
            Model maximum = Model.builder().inputExact(spatial.descriptor()).named("maximum")
                    .maxPool1d(new MaxPool1dAttrs(2, 2, 0, 1, false)).build();
            var maxima = execution.backward(maximum.forward(spatial).sum(), List.of(spatial), Map.of(
                    spatial, HostValue.floats(Shape.of(1, 1, 4), 1, 3, 2, 6)));
            expect(maxima.objective(), Shape.scalar(), 9);
            expect(maxima.gradients().getFirst(), Shape.of(1, 1, 4), 0, 1, 0, 1);

            Tensor table = Tensor.input(DataType.FLOAT32, Shape.of(3, 2));
            Tensor ids = Tensor.input(DataType.INT32, Shape.of(2));
            Model lookup = Model.builder().inputExact(table.descriptor()).input("ids", ids.descriptor())
                    .named("lookup").gather("ids", 0).build();
            Tensor gathered = lookup.forward(List.of(table, ids)).getFirst();
            var indexed = execution.backward(gathered.sum(), List.of(table), Map.of(
                    table, HostValue.floats(Shape.of(3, 2), 1, 2, 3, 4, 5, 6),
                    ids, HostValue.ints(Shape.of(2), 1, 1)));
            expect(indexed.objective(), Shape.scalar(), 14);
            expect(indexed.gradients().getFirst(), Shape.of(3, 2), 0, 0, 2, 2, 0, 0);
            // Rebind indices on the SAME model; no unbound captured index leaf is allowed.
            expect(execution.compute(gathered, Map.of(
                    table, HostValue.floats(Shape.of(3, 2), 1, 2, 3, 4, 5, 6),
                    ids, HostValue.ints(Shape.of(2), 2, 0))), Shape.of(2, 2), 5, 6, 1, 2);
            Model top = Selection.topK("top", x.descriptor(), 2L, -1, PrecisionPolicy.FLOAT32);
            var ranked = execution.backward(top.forward(List.of(x)).getFirst().sum(), List.of(x), Map.of(
                    x, HostValue.floats(Shape.of(2, 3), 1, 3, 2, 6, 4, 5)));
            expect(ranked.objective(), Shape.scalar(), 16);
            expect(ranked.gradients().getFirst(), Shape.of(2, 3), 0, 1, 1, 1, 0, 1);
        }
    }

    private static void expect(HostValue actual, Shape shape, float... expected) {
        if (actual.descriptor().dataType() != DataType.FLOAT32 || !actual.descriptor().shape().equals(shape))
            throw new AssertionError("Unexpected descriptor: " + actual.descriptor());
        float[] values = actual.toFloatArray();
        if (values.length != expected.length) throw new AssertionError("Unexpected element count");
        for (int i = 0; i < values.length; i++) {
            if (!Float.isFinite(values[i]) || Math.abs(values[i] - expected[i]) > 1e-5f)
                throw new AssertionError("Element " + i + ": expected " + expected[i] + ", got " + values[i]);
        }
    }
}
