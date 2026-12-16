package io.github.pho001.synaptik.examples.docs;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.xla.XlaBackend;
import java.util.List;
import java.util.Map;
import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.ops.*;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.shape.*;
import io.github.pho001.synaptik.tensor.precision.*;
import io.github.pho001.synaptik.tensor.initialization.TensorInitializer;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;

/** Reusable, executable fragments for the symbolic frontend reference. */
public final class FrontendExamples {
    private FrontendExamples() {}

    /** @return an unevaluated FLOAT32 [2,3] constant expression */
    public static Tensor lazyConstants() {
        // @start region="lazyConstants"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        // Before: symbolic FLOAT32 [2,3], mathematical entries all 2; no device allocation.
        Tensor y = x.add(ScalarValue.float32(3));
        // After: symbolic FLOAT32 [2,3], mathematical entries all 5; still not read back.
        // @end region="lazyConstants"
        return y;
    }

    /** @return row sums retaining the reduced dimension */
    public static Tensor sumKeepDimensions() {
        // @start region="sumKeepDimensions"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        // Before: symbolic FLOAT32 [2,3], each row is [2,2,2].
        Tensor rows = x.sum(1, true);
        // After: symbolic FLOAT32 [2,1], mathematical values [[6],[6]].
        // @end region="sumKeepDimensions"
        return rows;
    }

    /** @return a cast and reshaped coordinate expression */
    public static Tensor shapeAndCasting() {
        // @start region="shapeAndCasting"
        Tensor coordinates = Tensor.iota(Shape.of(2, 3), -1, DataType.INT32);
        // Before: symbolic INT32 [2,3], mathematical values [[0,1,2],[0,1,2]].
        Tensor reshaped = coordinates.cast(DataType.FLOAT32).reshape(3, 2);
        // After: symbolic FLOAT32 [3,2], values [[0,1],[2,0],[1,2]] in logical order.
        // @end region="shapeAndCasting"
        return reshaped;
    }

    /** @return a broadcast arithmetic expression with a nonlinear activation */
    public static Tensor elementwise() {
        // @start region="elementwise"
        Tensor x = Tensor.full(Shape.of(2, 1), ScalarValue.float32(-2));
        Tensor bias = Tensor.full(Shape.of(1, 3), ScalarValue.float32(3));
        // Before: FLOAT32 [2,1] entries -2 and FLOAT32 [1,3] entries 3.
        Tensor activated = x.add(bias).relu();
        // After: symbolic FLOAT32 [2,3], every entry 1; broadcast axes share contributions.
        // @end region="elementwise"
        return activated;
    }

    /** @return a gather expression that repeats a source row */
    public static Tensor indexing() {
        // @start region="indexing"
        Tensor table = Tensor.iota(Shape.of(3, 2), 0, DataType.INT32).cast(DataType.FLOAT32);
        Tensor ids = Tensor.full(Shape.of(2), ScalarValue.int32(1));
        // Before: table FLOAT32 [3,2] = [[0,0],[1,1],[2,2]], ids INT32 [2] = [1,1].
        Tensor selected = table.embedding(ids);
        // After: symbolic FLOAT32 [2,2] = [[1,1],[1,1]]; backward adds duplicate-row gradients.
        // @end region="indexing"
        return selected;
    }

    /** @return a matrix product expression */
    public static Tensor linearAlgebra() {
        // @start region="linearAlgebra"
        Tensor left = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        Tensor right = Tensor.full(Shape.of(3, 4), ScalarValue.float32(3));
        // Before: FLOAT32 [2,3] all 2 and [3,4] all 3; contracted extent is 3.
        Tensor product = left.matmul(right);
        // After: symbolic FLOAT32 [2,4], each value 2*3 + 2*3 + 2*3 = 18.
        // @end region="linearAlgebra"
        return product;
    }

    /** @return a stable probability normalization expression */
    public static Tensor normalization() {
        // @start region="normalization"
        Tensor logits = Tensor.full(Shape.of(2, 3), ScalarValue.float32(1000));
        // Before: symbolic FLOAT32 [2,3], each logit 1000.
        Tensor probabilities = logits.softmax(-1);
        // After: symbolic FLOAT32 [2,3], each probability 1/3, not exp(1000)/infinity.
        // @end region="normalization"
        return probabilities;
    }

    /** @return the output of deterministic zero-probability dropout */
    public static Tensor randomState() {
        // @start region="randomState"
        GraphRngState state = GraphRngState.initial(17, 0);
        Tensor x = Tensor.full(Shape.of(2), ScalarValue.float32(4));
        // Before: symbolic FLOAT32 [2] = [4,4]; RNG key/counter are explicit graph values.
        var dropped = x.dropout(0.0, state);
        Tensor output = dropped.output();
        GraphRngState continuation = dropped.nextState();
        // After: output FLOAT32 [2] = [4,4]; pass continuation to the NEXT stochastic call.
        // @end region="randomState"
        return output;
    }

    /** @return one output selected by a structured conditional */
    public static Tensor structuredControl() {
        // @start region="structuredControl"
        Tensor trueFormal = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor falseFormal = Tensor.input(DataType.FLOAT32, Shape.scalar());
        FunctionBody twice = new FunctionBody(List.of(trueFormal), List.of(trueFormal.mul(ScalarValue.float32(2))));
        FunctionBody negative = new FunctionBody(List.of(falseFormal), List.of(falseFormal.neg()));
        Tensor predicate = Tensor.scalar(ScalarValue.bool(true));
        Tensor operand = Tensor.scalar(ScalarValue.float32(3));
        // Before: BOOL [] true and FLOAT32 [] 3; branch formals are lexical placeholders.
        Tensor chosen = If.apply(predicate, List.of(operand), twice, negative).getFirst();
        // After: symbolic FLOAT32 [] 6; execution selects the true branch.
        // @end region="structuredControl"
        return chosen;
    }

    /** Demonstrates every public IfOps.apply call form with initialized operands. */
    public static void opIfOpsApply() {
        // @start region="opIfOpsApply"
        Tensor trueFormal = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor falseFormal = Tensor.input(DataType.FLOAT64, Shape.scalar());
        FunctionBody positive = new FunctionBody(List.of(trueFormal), List.of(trueFormal.add(ScalarValue.float64(1))));
        FunctionBody negative = new FunctionBody(List.of(falseFormal), List.of(falseFormal.neg()));
        Tensor predicate = Tensor.scalar(ScalarValue.bool(true));
        Tensor operand = Tensor.scalar(ScalarValue.float64(2));
        // Before: operand FLOAT64 [] 2 and predicate BOOL [] true; branch formals are scalar leaves. No values have been evaluated.
        var result0 = IfOps.apply(predicate, List.of(operand), positive, negative);
        // After: One FLOAT64 scalar 3; the true closed body adds one to operand two.
        // @end region="opIfOpsApply"
    }

    /** Demonstrates every public ScanOps.apply call form with initialized operands. */
    public static void opScanOpsApply() {
        // @start region="opScanOpsApply"
        Tensor carry = Tensor.input(DataType.FLOAT64, Shape.of(1));
        Tensor step = Tensor.input(DataType.FLOAT64, Shape.of(1));
        Tensor next = carry.add(step);
        ScanBody body = new ScanBody(List.of(carry), List.of(step), List.of(), List.of(next), List.of(next));
        Tensor initial = Tensor.full(Shape.of(1), ScalarValue.float64(0));
        Tensor sequence = Tensor.full(Shape.of(3, 1), ScalarValue.float64(2));
        Tensor validLengths = Tensor.full(Shape.of(1), ScalarValue.int64(2));
        // Before: initial FLOAT64 [1] zero, sequence FLOAT64 [3,1] all2, INT64 [1] valid length2. No values have been evaluated.
        var result0 = ScanOps.apply(List.of(initial), List.of(sequence), List.of(), body, false);
        // After: FLOAT64 final carry [1] 6 and history [3,1] = [[2],[4],[6]].
        var result1 = ScanOps.apply(List.of(initial), List.of(sequence), List.of(), validLengths, 1, List.of(java.util.OptionalInt.of(0)), body, false);
        // After: FLOAT64 final carry [1] 4 and history [3,1] = [[2],[4],[0]]; row length is two.
        // @end region="opScanOpsApply"
    }

    /** Demonstrates every public WhileOps.apply call form with initialized operands. */
    public static void opWhileOpsApply() {
        // @start region="opWhileOpsApply"
        Tensor conditionFormal = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor bodyFormal = Tensor.input(DataType.FLOAT64, Shape.scalar());
        FunctionBody condition = new FunctionBody(List.of(conditionFormal), List.of(conditionFormal.lessThan(Tensor.scalar(ScalarValue.float64(2)))));
        FunctionBody body = new FunctionBody(List.of(bodyFormal), List.of(bodyFormal.add(ScalarValue.float64(1))));
        Tensor initial = Tensor.scalar(ScalarValue.float64(0));
        // Before: initial FLOAT64 [] 0; pre-test carry<2 and same-dtype update carry+1. No values have been evaluated.
        var result0 = WhileOps.apply(List.of(initial), List.of(), condition, body);
        // After: One FLOAT64 scalar 2 after two pre-test iterations; initial carry was zero.
        // @end region="opWhileOpsApply"
    }

    /** Demonstrates every public abs call form with initialized operands. */
    public static void opAbs() {
        // @start region="opAbs"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.abs(x);
        // After: FLOAT64 [2,3], every element 2.
        var result1 = x.abs();
        // After: FLOAT64 [2,3], every element 2.
        // @end region="opAbs"
    }

    /** Demonstrates every public add call form with initialized operands. */
    public static void opAdd() {
        // @start region="opAdd"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; right FLOAT64 [1,3] all 3. No values have been evaluated.
        var result0 = ScalarOps.add(x, ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every element 5; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result1 = ScalarOps.add(x, 3.0);
        // After: FLOAT64 [2,3], every element 5; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result2 = BinaryOps.add(x, right);
        // After: FLOAT64 [2,3], every element 5; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result3 = x.add(right);
        // After: FLOAT64 [2,3], every element 5; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result4 = x.add(ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every element 5; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result5 = x.add(3.0);
        // After: FLOAT64 [2,3], every element 5; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        // @end region="opAdd"
    }

    /** Demonstrates every public addSlice call form with initialized operands. */
    public static void opAddSlice() {
        // @start region="opAddSlice"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor update = Tensor.full(Shape.of(2, 2), ScalarValue.float64(7));
        // Before: x FLOAT64 [2,3] all 2; update FLOAT64 [2,2] all 7. No values have been evaluated.
        var result0 = TransformOps.addSlice(x, update, Shape.of(0, 1));
        // After: FLOAT64 [2,3], each row [2,9,9]; selected region receives additive update 7.
        var result1 = TransformOps.addSlice(x, update, new SliceSpec(List.of(0L), List.of(2L), List.of(1), List.of(1L)));
        // After: FLOAT64 [2,3], each row [9,9,2]; selected region receives additive update 7.
        var result2 = TransformOps.addSlice(x, update, new long[]{0}, new int[]{1}, new long[]{1});
        // After: FLOAT64 [2,3], each row [9,9,2]; selected region receives additive update 7.
        var result3 = x.addSlice(update, Shape.of(0, 1));
        // After: FLOAT64 [2,3], each row [2,9,9]; selected region receives additive update 7.
        var result4 = x.addSlice(update, new long[]{0}, new int[]{1}, new long[]{1});
        // After: FLOAT64 [2,3], each row [9,9,2]; selected region receives additive update 7.
        // @end region="opAddSlice"
    }

    /** Demonstrates every public all call form with initialized operands. */
    public static void opAll() {
        // @start region="opAll"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).greaterThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(0)));
        // Before: x BOOL [2,3], each row [false,true,true]. No values have been evaluated.
        var result0 = ReductionOps.all(x);
        // After: BOOL [], each output false; selected axes follow this overload.
        var result1 = ReductionOps.all(x, new int[]{1});
        // After: BOOL [2], each output false; selected axes follow this overload.
        var result2 = ReductionOps.all(x, 1, true);
        // After: BOOL [2,1], each output false; selected axes follow this overload.
        var result3 = ReductionOps.all(x, new int[]{1}, true);
        // After: BOOL [2,1], each output false; selected axes follow this overload.
        var result4 = x.all();
        // After: BOOL [], each output false; selected axes follow this overload.
        var result5 = x.all(1);
        // After: BOOL [2], each output false; selected axes follow this overload.
        var result6 = x.all(new int[]{1});
        // After: BOOL [2], each output false; selected axes follow this overload.
        var result7 = x.all(1, true);
        // After: BOOL [2,1], each output false; selected axes follow this overload.
        var result8 = x.all(new int[]{1}, true);
        // After: BOOL [2,1], each output false; selected axes follow this overload.
        // @end region="opAll"
    }

    /** Demonstrates every public any call form with initialized operands. */
    public static void opAny() {
        // @start region="opAny"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).greaterThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(0)));
        // Before: x BOOL [2,3], each row [false,true,true]. No values have been evaluated.
        var result0 = ReductionOps.any(x);
        // After: BOOL [], each output true; selected axes follow this overload.
        var result1 = ReductionOps.any(x, new int[]{1});
        // After: BOOL [2], each output true; selected axes follow this overload.
        var result2 = ReductionOps.any(x, 1, true);
        // After: BOOL [2,1], each output true; selected axes follow this overload.
        var result3 = ReductionOps.any(x, new int[]{1}, true);
        // After: BOOL [2,1], each output true; selected axes follow this overload.
        var result4 = x.any();
        // After: BOOL [], each output true; selected axes follow this overload.
        var result5 = x.any(1);
        // After: BOOL [2], each output true; selected axes follow this overload.
        var result6 = x.any(new int[]{1});
        // After: BOOL [2], each output true; selected axes follow this overload.
        var result7 = x.any(1, true);
        // After: BOOL [2,1], each output true; selected axes follow this overload.
        var result8 = x.any(new int[]{1}, true);
        // After: BOOL [2,1], each output true; selected axes follow this overload.
        // @end region="opAny"
    }

    /** Demonstrates every public argMax call form with initialized operands. */
    public static void opArgMax() {
        // @start region="opArgMax"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.argMax(x, 1);
        // After: INT64 [2], all 2.
        var result1 = ReductionOps.argMax(x, 1, true);
        // After: INT64 [2,1], all 2.
        var result2 = ReductionOps.argMax(x, 1, true, ArgExtremaTiePolicy.FIRST_INDEX);
        // After: INT64 [2,1], all 2.
        var result3 = x.argMax(1);
        // After: INT64 [2], all 2.
        var result4 = x.argMax(1, true);
        // After: INT64 [2,1], all 2.
        var result5 = x.argMax(1, true, ArgExtremaTiePolicy.FIRST_INDEX);
        // After: INT64 [2,1], all 2.
        // @end region="opArgMax"
    }

    /** Demonstrates every public argMin call form with initialized operands. */
    public static void opArgMin() {
        // @start region="opArgMin"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.argMin(x, 1);
        // After: INT64 [2], all 0.
        var result1 = ReductionOps.argMin(x, 1, true);
        // After: INT64 [2,1], all 0.
        var result2 = ReductionOps.argMin(x, 1, true, ArgExtremaTiePolicy.FIRST_INDEX);
        // After: INT64 [2,1], all 0.
        var result3 = x.argMin(1);
        // After: INT64 [2], all 0.
        var result4 = x.argMin(1, true);
        // After: INT64 [2,1], all 0.
        var result5 = x.argMin(1, true, ArgExtremaTiePolicy.FIRST_INDEX);
        // After: INT64 [2,1], all 0.
        // @end region="opArgMin"
    }

    /** Demonstrates every public argsort call form with initialized operands. */
    public static void opArgsort() {
        // @start region="opArgsort"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.argsort(x, 1);
        // After: INT64 [2,3], each row [0,1,2].
        var result1 = ReductionOps.argsort(x, 1, true);
        // After: INT64 [2,3], each row [2,1,0].
        var result2 = x.argsort(1);
        // After: INT64 [2,3], each row [0,1,2].
        var result3 = x.argsort(1, true);
        // After: INT64 [2,3], each row [2,1,0].
        // @end region="opArgsort"
    }

    /** Demonstrates every public averagePool1d call form with initialized operands. */
    public static void opAveragePool1d() {
        // @start region="opAveragePool1d"
        Tensor x = Tensor.full(Shape.of(1, 1, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [1,1,3] all 2. No values have been evaluated.
        var result0 = PoolingOps.averagePool1d(x, new AveragePool1dAttrs(2, 1, 0, 1, false));
        // After: FLOAT64 [1,1,2], all 2; constant window maxima and fixed-divisor averages both equal two.
        var result1 = x.averagePool1d(new AveragePool1dAttrs(2, 1, 0, 1, false));
        // After: FLOAT64 [1,1,2], all 2; constant window maxima and fixed-divisor averages both equal two.
        // @end region="opAveragePool1d"
    }

    /** Demonstrates every public averagePool2d call form with initialized operands. */
    public static void opAveragePool2d() {
        // @start region="opAveragePool2d"
        Tensor x = Tensor.full(Shape.of(1, 1, 3, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [1,1,3,3] all 2. No values have been evaluated.
        var result0 = PoolingOps.averagePool2d(x, new AveragePool2dAttrs(2, 2, 1, 1, 0, 0, 1, 1, false));
        // After: FLOAT64 [1,1,2,2], all 2; constant window maxima and fixed-divisor averages both equal two.
        var result1 = x.averagePool2d(new AveragePool2dAttrs(2, 2, 1, 1, 0, 0, 1, 1, false));
        // After: FLOAT64 [1,1,2,2], all 2; constant window maxima and fixed-divisor averages both equal two.
        // @end region="opAveragePool2d"
    }

    /** Demonstrates every public averagePool3d call form with initialized operands. */
    public static void opAveragePool3d() {
        // @start region="opAveragePool3d"
        Tensor x = Tensor.full(Shape.of(1, 1, 3, 3, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [1,1,3,3,3] all 2. No values have been evaluated.
        var result0 = PoolingOps.averagePool3d(x, new AveragePool3dAttrs(2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, false));
        // After: FLOAT64 [1,1,2,2,2], all 2; constant window maxima and fixed-divisor averages both equal two.
        var result1 = x.averagePool3d(new AveragePool3dAttrs(2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, false));
        // After: FLOAT64 [1,1,2,2,2], all 2; constant window maxima and fixed-divisor averages both equal two.
        // @end region="opAveragePool3d"
    }

    /** Demonstrates every public backward call form with initialized operands. */
    public static void opBackward() {
        // @start region="opBackward"
        Tensor x = Tensor.scalar(ScalarValue.float64(2));
        Tensor loss = x.mul(x);
        // Before: x FLOAT64 [] 2 and loss FLOAT64 [] 4, both symbolic. No values have been evaluated.
        var result0 = loss.backward();
        // After: Gradients of scalar loss 4; result.get(x) is symbolic FLOAT64 [] 4, not numerical readback.
        // @end region="opBackward"
    }

    /** Demonstrates every public batchNormInference call form with initialized operands. */
    public static void opBatchNormInference() {
        // @start region="opBatchNormInference"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor scale = Tensor.full(Shape.of(3), ScalarValue.float64(2));
        Tensor bias = Tensor.full(Shape.of(3), ScalarValue.float64(1));
        Tensor runningMean = Tensor.full(Shape.of(3), ScalarValue.float64(0));
        Tensor runningVariance = Tensor.full(Shape.of(3), ScalarValue.float64(1));
        // Before: x FLOAT64 [2,3] all 2; scale FLOAT64 [3] all 2; bias FLOAT64 [3] all 1; runningMean FLOAT64 [3] all 0; runningVariance FLOAT64 [3] all 1. No values have been evaluated.
        var result0 = NormalizationOps.batchNormInference(x, 1, scale, bias, runningMean, runningVariance, ScalarValue.float64(1));
        // After: FLOAT64 [2,3], every value 1+4/sqrt(2), using explicit running mean 0 and variance 1.
        var result1 = x.batchNormInference(1, scale, bias, runningMean, runningVariance, ScalarValue.float64(1));
        // After: FLOAT64 [2,3], every value 1+4/sqrt(2), using explicit running mean 0 and variance 1.
        // @end region="opBatchNormInference"
    }

    /** Demonstrates every public batchNormTraining call form with initialized operands. */
    public static void opBatchNormTraining() {
        // @start region="opBatchNormTraining"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor scale = Tensor.full(Shape.of(3), ScalarValue.float64(2));
        Tensor bias = Tensor.full(Shape.of(3), ScalarValue.float64(1));
        Tensor runningMean = Tensor.full(Shape.of(3), ScalarValue.float64(0));
        Tensor runningVariance = Tensor.full(Shape.of(3), ScalarValue.float64(1));
        // Before: x FLOAT64 [2,3] all 2; scale FLOAT64 [3] all 2; bias FLOAT64 [3] all 1; runningMean FLOAT64 [3] all 0; runningVariance FLOAT64 [3] all 1. No values have been evaluated.
        var result0 = NormalizationOps.batchNormTraining(x, 1, scale, bias, runningMean, runningVariance, ScalarValue.float64(0.5), ScalarValue.float64(1));
        // After: Output FLOAT64 [2,3] all 1; next mean FLOAT64 [3] all 1; next variance FLOAT64 [3] all 1/2.
        var result1 = x.batchNormTraining(1, scale, bias, runningMean, runningVariance, ScalarValue.float64(0.5), ScalarValue.float64(1));
        // After: Output FLOAT64 [2,3] all 1; next mean FLOAT64 [3] all 1; next variance FLOAT64 [3] all 1/2.
        // @end region="opBatchNormTraining"
    }

    /** Demonstrates every public cast call form with initialized operands. */
    public static void opCast() {
        // @start region="opCast"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.cast(x, DataType.FLOAT32);
        // After: FLOAT32 [2,3], every element 2.
        var result1 = x.cast(DataType.FLOAT32);
        // After: FLOAT32 [2,3], every element 2.
        // @end region="opCast"
    }

    /** Demonstrates every public categoricalCrossEntropyWithLogits call form with initialized operands. */
    public static void opCategoricalCrossEntropyWithLogits() {
        // @start region="opCategoricalCrossEntropyWithLogits"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor target = Tensor.full(Shape.of(2), ScalarValue.int32(1));
        // Before: x FLOAT64 [2,3] all 2; target INT32 [2] all 1. No values have been evaluated.
        var result0 = LossOps.categoricalCrossEntropyWithLogits(x, target, 1, LossReduction.MEAN);
        // After: FLOAT64 scalar log(3); equal logits give probability 1/3 for both valid class-1 targets.
        var result1 = LossOps.categoricalCrossEntropyWithLogits(x, target, 1, LossReduction.MEAN, ScalarValue.int32(-1));
        // After: FLOAT64 scalar log(3); equal logits give probability 1/3 for both valid class-1 targets.
        var result2 = x.categoricalCrossEntropyWithLogits(target, 1, LossReduction.MEAN);
        // After: FLOAT64 scalar log(3); equal logits give probability 1/3 for both valid class-1 targets.
        var result3 = x.categoricalCrossEntropyWithLogits(target, 1, LossReduction.MEAN, ScalarValue.int32(-1));
        // After: FLOAT64 scalar log(3); equal logits give probability 1/3 for both valid class-1 targets.
        Tensor denseTarget = Tensor.full(Shape.of(2, 3), ScalarValue.float64(1.0 / 3));
        // Before: dense FLOAT64 [2,3] targets have unit row mass; logits FLOAT64 [2,3] are all 2.
        Tensor denseLoss = x.categoricalCrossEntropyWithLogits(denseTarget, 1, LossReduction.NONE);
        // After: FLOAT64 [2], each value log(3); dense targets are not sparse IDs.
        Tensor ignoredIds = Tensor.stack(0, Tensor.scalar(ScalarValue.int32(1)), Tensor.scalar(ScalarValue.int32(-1)));
        // Before: sparse INT32 [2] IDs [1,-1], with exact ignore ID -1.
        Tensor maskedLoss = x.categoricalCrossEntropyWithLogits(ignoredIds, 1, LossReduction.NONE, ScalarValue.int32(-1));
        // After: FLOAT64 [2] = [log(3),0]; ignored sample contributes neither loss nor gradient.
        // @end region="opCategoricalCrossEntropyWithLogits"
    }

    /** Demonstrates every public ceil call form with initialized operands. */
    public static void opCeil() {
        // @start region="opCeil"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.ceil(x);
        // After: FLOAT64 [2,3], every element 2.
        var result1 = x.ceil();
        // After: FLOAT64 [2,3], every element 2.
        // @end region="opCeil"
    }

    /** Demonstrates every public clamp call form with initialized operands. */
    public static void opClamp() {
        // @start region="opClamp"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = ScalarOps.clamp(x, ScalarValue.float64(1), ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every value 2 remains inside [1,3].
        var result1 = ScalarOps.clamp(x, 1.0, 3.0);
        // After: FLOAT64 [2,3], every value 2 remains inside [1,3].
        var result2 = x.clamp(ScalarValue.float64(1), ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every value 2 remains inside [1,3].
        var result3 = x.clamp(1.0, 3.0);
        // After: FLOAT64 [2,3], every value 2 remains inside [1,3].
        // @end region="opClamp"
    }

    /** Demonstrates every public clampMax call form with initialized operands. */
    public static void opClampMax() {
        // @start region="opClampMax"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = ScalarOps.clampMax(x, ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every value 2 remains inside [1,3].
        var result1 = ScalarOps.clampMax(x, 3.0);
        // After: FLOAT64 [2,3], every value 2 remains inside [1,3].
        var result2 = x.clampMax(ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every value 2 remains inside [1,3].
        var result3 = x.clampMax(3.0);
        // After: FLOAT64 [2,3], every value 2 remains inside [1,3].
        Tensor integers = Tensor.full(Shape.of(2), ScalarValue.int32(4));
        // Before: INT32 [2] = [4,4], exact INT32 upper bound three.
        Tensor clippedIntegers = integers.clampMax(ScalarValue.int32(3));
        // After: INT32 [2] = [3,3]; no implicit conversion or floating gradient is introduced.
        // @end region="opClampMax"
    }

    /** Demonstrates every public clampMin call form with initialized operands. */
    public static void opClampMin() {
        // @start region="opClampMin"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = ScalarOps.clampMin(x, ScalarValue.float64(1));
        // After: FLOAT64 [2,3], every value 2 remains inside [1,3].
        var result1 = ScalarOps.clampMin(x, 1.0);
        // After: FLOAT64 [2,3], every value 2 remains inside [1,3].
        var result2 = x.clampMin(ScalarValue.float64(1));
        // After: FLOAT64 [2,3], every value 2 remains inside [1,3].
        var result3 = x.clampMin(1.0);
        // After: FLOAT64 [2,3], every value 2 remains inside [1,3].
        Tensor integers = Tensor.full(Shape.of(2), ScalarValue.int32(-2));
        // Before: INT32 [2] = [-2,-2], exact INT32 lower bound zero.
        Tensor clippedIntegers = integers.clampMin(ScalarValue.int32(0));
        // After: INT32 [2] = [0,0]; unlike two-bound clamp, this single-bound ScalarValue form is numeric.
        // @end region="opClampMin"
    }

    /** Demonstrates every public concat call form with initialized operands. */
    public static void opConcat() {
        // @start region="opConcat"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor second = Tensor.full(Shape.of(2, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; second FLOAT64 [2,3] all 3. No values have been evaluated.
        var result0 = CompositionOps.concat(0, new Tensor[]{x, second});
        // After: FLOAT64 [4,3], first two rows all 2, last two rows all 3.
        var result1 = Tensor.concat(0, new Tensor[]{x, second});
        // After: FLOAT64 [4,3], first two rows all 2, last two rows all 3.
        // @end region="opConcat"
    }

    /** Demonstrates every public contiguous call form with initialized operands. */
    public static void opContiguous() {
        // @start region="opContiguous"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = TransformOps.contiguous(x);
        // After: FLOAT64 [2,3], all 2; logical descriptor unchanged, no allocation implied.
        var result1 = x.contiguous();
        // After: FLOAT64 [2,3], all 2; logical descriptor unchanged, no allocation implied.
        // @end region="opContiguous"
    }

    /** Demonstrates every public conv1d call form with initialized operands. */
    public static void opConv1d() {
        // @start region="opConv1d"
        Tensor x = Tensor.full(Shape.of(1, 1, 3), ScalarValue.float64(2));
        Tensor weight = Tensor.full(Shape.of(1, 1, 2), ScalarValue.float64(1));
        Tensor bias = Tensor.full(Shape.of(1), ScalarValue.float64(1));
        // Before: x FLOAT64 [1,1,3] all 2; weight FLOAT64 [1,1,2] all 1; bias FLOAT64 [1] all 1. No values have been evaluated.
        var result0 = ConvolutionOps.conv1d(x, weight, new Conv1dAttrs(1, 0, 1, 1));
        // After: FLOAT64 [1,1,2], every value 4 without bias or 5 with rank-one bias.
        var result1 = ConvolutionOps.conv1d(x, weight, bias, new Conv1dAttrs(1, 0, 1, 1));
        // After: FLOAT64 [1,1,2], every value 4 without bias or 5 with rank-one bias.
        var result2 = x.conv1d(weight, new Conv1dAttrs(1, 0, 1, 1));
        // After: FLOAT64 [1,1,2], every value 4 without bias or 5 with rank-one bias.
        var result3 = x.conv1d(weight, bias, new Conv1dAttrs(1, 0, 1, 1));
        // After: FLOAT64 [1,1,2], every value 4 without bias or 5 with rank-one bias.
        // @end region="opConv1d"
    }

    /** Demonstrates every public conv2d call form with initialized operands. */
    public static void opConv2d() {
        // @start region="opConv2d"
        Tensor x = Tensor.full(Shape.of(1, 1, 3, 3), ScalarValue.float64(2));
        Tensor weight = Tensor.full(Shape.of(1, 1, 2, 2), ScalarValue.float64(1));
        Tensor bias = Tensor.full(Shape.of(1), ScalarValue.float64(1));
        // Before: x FLOAT64 [1,1,3,3] all 2; weight FLOAT64 [1,1,2,2] all 1; bias FLOAT64 [1] all 1. No values have been evaluated.
        var result0 = ConvolutionOps.conv2d(x, weight, new Conv2dAttrs(1, 1, 0, 0, 1, 1, 1));
        // After: FLOAT64 [1,1,2,2], every value 8 without bias or 9 with rank-one bias.
        var result1 = ConvolutionOps.conv2d(x, weight, bias, new Conv2dAttrs(1, 1, 0, 0, 1, 1, 1));
        // After: FLOAT64 [1,1,2,2], every value 8 without bias or 9 with rank-one bias.
        var result2 = x.conv2d(weight, new Conv2dAttrs(1, 1, 0, 0, 1, 1, 1));
        // After: FLOAT64 [1,1,2,2], every value 8 without bias or 9 with rank-one bias.
        var result3 = x.conv2d(weight, bias, new Conv2dAttrs(1, 1, 0, 0, 1, 1, 1));
        // After: FLOAT64 [1,1,2,2], every value 8 without bias or 9 with rank-one bias.
        // @end region="opConv2d"
    }

    /** Demonstrates every public conv3d call form with initialized operands. */
    public static void opConv3d() {
        // @start region="opConv3d"
        Tensor x = Tensor.full(Shape.of(1, 1, 3, 3, 3), ScalarValue.float64(2));
        Tensor weight = Tensor.full(Shape.of(1, 1, 2, 2, 2), ScalarValue.float64(1));
        Tensor bias = Tensor.full(Shape.of(1), ScalarValue.float64(1));
        // Before: x FLOAT64 [1,1,3,3,3] all 2; weight FLOAT64 [1,1,2,2,2] all 1; bias FLOAT64 [1] all 1. No values have been evaluated.
        var result0 = ConvolutionOps.conv3d(x, weight, new Conv3dAttrs(1, 1, 1, 0, 0, 0, 1, 1, 1, 1));
        // After: FLOAT64 [1,1,2,2,2], every value 16 without bias or 17 with rank-one bias.
        var result1 = ConvolutionOps.conv3d(x, weight, bias, new Conv3dAttrs(1, 1, 1, 0, 0, 0, 1, 1, 1, 1));
        // After: FLOAT64 [1,1,2,2,2], every value 16 without bias or 17 with rank-one bias.
        var result2 = x.conv3d(weight, new Conv3dAttrs(1, 1, 1, 0, 0, 0, 1, 1, 1, 1));
        // After: FLOAT64 [1,1,2,2,2], every value 16 without bias or 17 with rank-one bias.
        var result3 = x.conv3d(weight, bias, new Conv3dAttrs(1, 1, 1, 0, 0, 0, 1, 1, 1, 1));
        // After: FLOAT64 [1,1,2,2,2], every value 16 without bias or 17 with rank-one bias.
        // @end region="opConv3d"
    }

    /** Demonstrates every public cos call form with initialized operands. */
    public static void opCos() {
        // @start region="opCos"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.cos(x);
        // After: FLOAT64 [2,3], every element cos(2 radians).
        var result1 = x.cos();
        // After: FLOAT64 [2,3], every element cos(2 radians).
        // @end region="opCos"
    }

    /** Demonstrates every public cropToShape call form with initialized operands. */
    public static void opCropToShape() {
        // @start region="opCropToShape"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = TransformOps.cropToShape(x, Shape.of(2, 2), Shape.of(0, 1));
        // After: FLOAT64 [2,2], all 2; crop starts at row 0, column 1 and fits within [2,3].
        var result1 = x.cropToShape(Shape.of(2, 2), Shape.of(0, 1));
        // After: FLOAT64 [2,2], all 2; crop starts at row 0, column 1 and fits within [2,3].
        // @end region="opCropToShape"
    }

    /** Demonstrates every public cumProd call form with initialized operands. */
    public static void opCumProd() {
        // @start region="opCumProd"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.cumProd(x, 1);
        // After: FLOAT64 [2,3], each row [1,2,6] (forward inclusive).
        var result1 = ReductionOps.cumProd(x, 1, true, true);
        // After: FLOAT64 [2,3], each row [6,3,1] (reverse exclusive).
        var result2 = x.cumProd(1);
        // After: FLOAT64 [2,3], each row [1,2,6] (forward inclusive).
        var result3 = x.cumProd(1, true, true);
        // After: FLOAT64 [2,3], each row [6,3,1] (reverse exclusive).
        // @end region="opCumProd"
    }

    /** Demonstrates every public cumSum call form with initialized operands. */
    public static void opCumSum() {
        // @start region="opCumSum"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.cumSum(x, 1);
        // After: FLOAT64 [2,3], each row [1,3,6] (forward inclusive).
        var result1 = ReductionOps.cumSum(x, 1, true, true);
        // After: FLOAT64 [2,3], each row [5,3,0] (reverse exclusive).
        var result2 = x.cumSum(1);
        // After: FLOAT64 [2,3], each row [1,3,6] (forward inclusive).
        var result3 = x.cumSum(1, true, true);
        // After: FLOAT64 [2,3], each row [5,3,0] (reverse exclusive).
        // @end region="opCumSum"
    }

    /** Demonstrates every public descriptor call form with initialized operands. */
    public static void opDescriptor() {
        // @start region="opDescriptor"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = x.descriptor();
        // After: TensorDescriptor(FLOAT64,[2,3]); metadata inspection does not evaluate x.
        // @end region="opDescriptor"
    }

    /** Demonstrates every public div call form with initialized operands. */
    public static void opDiv() {
        // @start region="opDiv"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; right FLOAT64 [1,3] all 3. No values have been evaluated.
        var result0 = ScalarOps.div(x, ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every element 2/3; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result1 = ScalarOps.div(x, 3.0);
        // After: FLOAT64 [2,3], every element 2/3; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result2 = BinaryOps.div(x, right);
        // After: FLOAT64 [2,3], every element 2/3; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result3 = x.div(right);
        // After: FLOAT64 [2,3], every element 2/3; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result4 = x.div(ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every element 2/3; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result5 = x.div(3.0);
        // After: FLOAT64 [2,3], every element 2/3; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        // @end region="opDiv"
    }

    /** Demonstrates every public dropout call form with initialized operands. */
    public static void opDropout() {
        // @start region="opDropout"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        GraphRngState state = GraphRngState.initial(17, 0);
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = RandomOps.dropout(x, 0.0, state);
        // After: FLOAT64 [2,3], all 2 because drop probability is zero; continuation advances by six positions.
        var result1 = x.dropout(0.0, state);
        // After: FLOAT64 [2,3], all 2 because drop probability is zero; continuation advances by six positions.
        // @end region="opDropout"
    }

    /** Demonstrates every public dropoutProducer call form with initialized operands. */
    public static void opDropoutProducer() {
        // @start region="opDropoutProducer"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        GraphRngState state = GraphRngState.initial(17, 0);
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = RandomOps.dropoutProducer(x, 0.0, state.tensor());
        // After: FLOAT64 [2,3], all 2 because drop probability is zero; continuation advances by six positions.
        // @end region="opDropoutProducer"
    }

    /** Demonstrates every public embedding call form with initialized operands. */
    public static void opEmbedding() {
        // @start region="opEmbedding"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor indices = Tensor.full(Shape.of(2), ScalarValue.int32(1));
        // Before: x FLOAT64 [2,3] all 2; indices INT32 [2] all 1. No values have been evaluated.
        var result0 = IndexOps.embedding(x, indices);
        // After: FLOAT64 [2,3], both rows select source row 1; duplicates add in reverse mode.
        var result1 = x.embedding(indices);
        // After: FLOAT64 [2,3], both rows select source row 1; duplicates add in reverse mode.
        // @end region="opEmbedding"
    }

    /** Demonstrates every public equalTo call form with initialized operands. */
    public static void opEqualTo() {
        // @start region="opEqualTo"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; right FLOAT64 [1,3] all 3. No values have been evaluated.
        var result0 = ComparisonOps.equalTo(x, right);
        // After: BOOL [2,3], every comparison is false; no predicate gradient.
        var result1 = x.equalTo(right);
        // After: BOOL [2,3], every comparison is false; no predicate gradient.
        // @end region="opEqualTo"
    }

    /** Demonstrates every public erf call form with initialized operands. */
    public static void opErf() {
        // @start region="opErf"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.erf(x);
        // After: FLOAT64 [2,3], every element erf(2).
        var result1 = x.erf();
        // After: FLOAT64 [2,3], every element erf(2).
        // @end region="opErf"
    }

    /** Demonstrates every public exp call form with initialized operands. */
    public static void opExp() {
        // @start region="opExp"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.exp(x);
        // After: FLOAT64 [2,3], every element exp(2).
        var result1 = x.exp();
        // After: FLOAT64 [2,3], every element exp(2).
        // @end region="opExp"
    }

    /** Demonstrates every public expand call form with initialized operands. */
    public static void opExpand() {
        // @start region="opExpand"
        Tensor x = Tensor.full(Shape.of(2, 1), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,1] all 2. No values have been evaluated.
        var result0 = TransformOps.expand(x, Shape.of(2, 3));
        // After: FLOAT64 [2,3], all 2; singleton columns broadcast three times.
        var result1 = TransformOps.expand(x, new long[]{2, 3});
        // After: FLOAT64 [2,3], all 2; singleton columns broadcast three times.
        var result2 = x.expand(Shape.of(2, 3));
        // After: FLOAT64 [2,3], all 2; singleton columns broadcast three times.
        var result3 = x.expand(new long[]{2, 3});
        // After: FLOAT64 [2,3], all 2; singleton columns broadcast three times.
        // @end region="opExpand"
    }

    /** Demonstrates every public expandDims call form with initialized operands. */
    public static void opExpandDims() {
        // @start region="opExpandDims"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = TransformOps.expandDims(x, -1);
        // After: FLOAT64 [2,3,1], all 2; -1 appends an extent-one axis.
        var result1 = x.expandDims(-1);
        // After: FLOAT64 [2,3,1], all 2; -1 appends an extent-one axis.
        // @end region="opExpandDims"
    }

    /** Demonstrates every public expm1 call form with initialized operands. */
    public static void opExpm1() {
        // @start region="opExpm1"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.expm1(x);
        // After: FLOAT64 [2,3], every element exp(2)-1.
        var result1 = x.expm1();
        // After: FLOAT64 [2,3], every element exp(2)-1.
        // @end region="opExpm1"
    }

    /** Demonstrates every public flip call form with initialized operands. */
    public static void opFlip() {
        // @start region="opFlip"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = TransformOps.flip(x, new int[]{1});
        // After: FLOAT64 [2,3], all 2; the selected column order is reversed.
        var result1 = x.flip(new int[]{1});
        // After: FLOAT64 [2,3], all 2; the selected column order is reversed.
        // @end region="opFlip"
    }

    /** Demonstrates every public floor call form with initialized operands. */
    public static void opFloor() {
        // @start region="opFloor"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.floor(x);
        // After: FLOAT64 [2,3], every element 2.
        var result1 = x.floor();
        // After: FLOAT64 [2,3], every element 2.
        // @end region="opFloor"
    }

    /** Demonstrates every public fold2d call form with initialized operands. */
    public static void opFold2d() {
        // @start region="opFold2d"
        Tensor x = Tensor.full(Shape.of(1, 4, 4), ScalarValue.float64(1));
        // Before: x FLOAT64 [1,4,4] all 1. No values have been evaluated.
        var result0 = WindowOps.fold2d(x, Shape.of(1, 1, 3, 3), new Window2dAttrs(2, 2, 1, 1, 0, 0, 1, 1, false));
        // After: FLOAT64 [1,1,3,3]; values are coordinate coverage counts, products of [1,2,1] across spatial axes.
        var result1 = x.fold2d(Shape.of(1, 1, 3, 3), new Window2dAttrs(2, 2, 1, 1, 0, 0, 1, 1, false));
        // After: FLOAT64 [1,1,3,3]; values are coordinate coverage counts, products of [1,2,1] across spatial axes.
        // @end region="opFold2d"
    }

    /** Demonstrates every public fold3d call form with initialized operands. */
    public static void opFold3d() {
        // @start region="opFold3d"
        Tensor x = Tensor.full(Shape.of(1, 8, 8), ScalarValue.float64(1));
        // Before: x FLOAT64 [1,8,8] all 1. No values have been evaluated.
        var result0 = WindowOps.fold3d(x, Shape.of(1, 1, 3, 3, 3), new Window3dAttrs(2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, false));
        // After: FLOAT64 [1,1,3,3,3]; values are coordinate coverage counts, products of [1,2,1] across spatial axes.
        var result1 = x.fold3d(Shape.of(1, 1, 3, 3, 3), new Window3dAttrs(2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, false));
        // After: FLOAT64 [1,1,3,3,3]; values are coordinate coverage counts, products of [1,2,1] across spatial axes.
        // @end region="opFold3d"
    }

    /** Demonstrates every public foldAxis call form with initialized operands. */
    public static void opFoldAxis() {
        // @start region="opFoldAxis"
        Tensor x = Tensor.full(Shape.of(3, 2), ScalarValue.float64(1));
        // Before: x FLOAT64 [3,2] all 1. No values have been evaluated.
        var result0 = WindowOps.foldAxis(x, -1, 4, 1);
        // After: FLOAT64 [4] = [1,2,2,1]; -1 is axis zero of effective rank input.rank()-1 = 1.
        var result1 = x.foldAxis(-1, 4, 1);
        // After: FLOAT64 [4] = [1,2,2,1]; -1 is axis zero of effective rank input.rank()-1 = 1.
        // @end region="opFoldAxis"
    }

    /** Demonstrates every public full call form with initialized operands. */
    public static void opFull() {
        // @start region="opFull"
        // Before: shape [2,3] and exact FLOAT64 scalar fill 2. No values have been evaluated.
        var result0 = CreationOps.full(Shape.of(2, 3), ScalarValue.float64(2));
        // After: FLOAT64 [2,3], every mathematical entry 2; no storage is populated.
        var result1 = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // After: FLOAT64 [2,3], every mathematical entry 2; no storage is populated.
        // @end region="opFull"
    }

    /** Demonstrates every public gather call form with initialized operands. */
    public static void opGather() {
        // @start region="opGather"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor indices = Tensor.full(Shape.of(2), ScalarValue.int32(1));
        // Before: x FLOAT64 [2,3] all 2; indices INT32 [2] all 1. No values have been evaluated.
        var result0 = IndexOps.gather(x, indices, 0);
        // After: FLOAT64 [2,3], both rows select source row 1; duplicates add in reverse mode.
        var result1 = x.gather(indices, 0);
        // After: FLOAT64 [2,3], both rows select source row 1; duplicates add in reverse mode.
        // @end region="opGather"
    }

    /** Demonstrates every public gatherElements call form with initialized operands. */
    public static void opGatherElements() {
        // @start region="opGatherElements"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor indices = Tensor.full(Shape.of(2, 2), ScalarValue.int32(1));
        // Before: x FLOAT64 [2,3] all 2; indices INT32 [2,2] all 1. No values have been evaluated.
        var result0 = IndexOps.gatherElements(x, indices, 1);
        // After: FLOAT64 [2,2], all 2; index rank matches data and only selected extent differs.
        var result1 = x.gatherElements(indices, 1);
        // After: FLOAT64 [2,2], all 2; index rank matches data and only selected extent differs.
        // @end region="opGatherElements"
    }

    /** Demonstrates every public gatherNd call form with initialized operands. */
    public static void opGatherNd() {
        // @start region="opGatherNd"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor indices = Tensor.full(Shape.of(2, 1), ScalarValue.int32(1));
        // Before: x FLOAT64 [2,3] all 2; indices INT32 [2,1], tuples [[1],[1]]. No values have been evaluated.
        var result0 = IndexOps.gatherNd(x, indices);
        // After: FLOAT64 [2,3], both one-coordinate tuples select source row 1.
        var result1 = IndexOps.gatherNd(x, indices, 0);
        // After: FLOAT64 [2,3], both one-coordinate tuples select source row 1.
        var result2 = x.gatherNd(indices);
        // After: FLOAT64 [2,3], both one-coordinate tuples select source row 1.
        var result3 = x.gatherNd(indices, 0);
        // After: FLOAT64 [2,3], both one-coordinate tuples select source row 1.
        // @end region="opGatherNd"
    }

    /** Demonstrates every public gelu call form with initialized operands. */
    public static void opGelu() {
        // @start region="opGelu"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.gelu(x);
        // After: FLOAT64 [2,3], every element 2*Phi(2).
        var result1 = x.gelu();
        // After: FLOAT64 [2,3], every element 2*Phi(2).
        // @end region="opGelu"
    }

    /** Demonstrates every public geluTanhApproximation call form with initialized operands. */
    public static void opGeluTanhApproximation() {
        // @start region="opGeluTanhApproximation"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.geluTanhApproximation(x);
        // After: FLOAT64 [2,3], every element 1+tanh(sqrt(2/pi)*(2+0.044715*8)).
        var result1 = x.geluTanhApproximation();
        // After: FLOAT64 [2,3], every element 1+tanh(sqrt(2/pi)*(2+0.044715*8)).
        // @end region="opGeluTanhApproximation"
    }

    /** Demonstrates every public greaterOrEqual call form with initialized operands. */
    public static void opGreaterOrEqual() {
        // @start region="opGreaterOrEqual"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; right FLOAT64 [1,3] all 3. No values have been evaluated.
        var result0 = ComparisonOps.greaterOrEqual(x, right);
        // After: BOOL [2,3], every comparison is false; no predicate gradient.
        var result1 = x.greaterOrEqual(right);
        // After: BOOL [2,3], every comparison is false; no predicate gradient.
        // @end region="opGreaterOrEqual"
    }

    /** Demonstrates every public greaterThan call form with initialized operands. */
    public static void opGreaterThan() {
        // @start region="opGreaterThan"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; right FLOAT64 [1,3] all 3. No values have been evaluated.
        var result0 = ComparisonOps.greaterThan(x, right);
        // After: BOOL [2,3], every comparison is false; no predicate gradient.
        var result1 = x.greaterThan(right);
        // After: BOOL [2,3], every comparison is false; no predicate gradient.
        // @end region="opGreaterThan"
    }

    /** Demonstrates every public gru call form with initialized operands. */
    public static void opGru() {
        // @start region="opGru"
        Tensor x = Tensor.full(Shape.of(2, 1, 1), ScalarValue.float64(0));
        Tensor lengths = Tensor.full(Shape.of(1), ScalarValue.int64(2));
        Tensor hidden = Tensor.full(Shape.of(1, 1), ScalarValue.float64(0));
        Tensor cell = Tensor.full(Shape.of(1, 1), ScalarValue.float64(0));
        Tensor inputWeight = Tensor.full(Shape.of(3, 1), ScalarValue.float64(0));
        Tensor hiddenWeight = Tensor.full(Shape.of(3, 1), ScalarValue.float64(0));
        Tensor bias = Tensor.full(Shape.of(3), ScalarValue.float64(0));
        // Before: x FLOAT64 [2,1,1] all 0; lengths INT64 [1] all 2; hidden FLOAT64 [1,1] all 0; cell FLOAT64 [1,1] all 0; inputWeight FLOAT64 [3,1] all 0; hiddenWeight FLOAT64 [3,1] all 0; bias FLOAT64 [3] all 0. No values have been evaluated.
        var result0 = RecurrentOps.gru(List.of(x, lengths, hidden, inputWeight, hiddenWeight, bias), RecurrentDirection.FORWARD);
        // After: FLOAT64 sequence [2,1,1] and final hidden [1,1], all zero; LSTM final cell is also zero. All gate transforms/biases and initial states are zero.
        var result1 = RecurrentScan.gru(x, lengths, hidden, inputWeight, hiddenWeight, RecurrentDirection.FORWARD);
        // After: FLOAT64 sequence [2,1,1] and final hidden [1,1], all zero; LSTM final cell is also zero. All gate transforms/biases and initial states are zero.
        var result2 = RecurrentScan.gru(x, lengths, hidden, inputWeight, hiddenWeight, bias, RecurrentDirection.FORWARD);
        // After: FLOAT64 sequence [2,1,1] and final hidden [1,1], all zero; LSTM final cell is also zero. All gate transforms/biases and initial states are zero.
        // @end region="opGru"
    }

    /** Demonstrates every public initialState call form with initialized operands. */
    public static void opInitialState() {
        // @start region="opInitialState"
        // Before: exact key/counter long bits 17 and 0, without an existing RNG allocation. No values have been evaluated.
        var result0 = RandomOps.initialState(17L, 0L);
        // After: INT64 [2] = [17,0], exact key/counter bits, without sampling.
        // @end region="opInitialState"
    }

    /** Demonstrates every public initialized call form with initialized operands. */
    public static void opInitialized() {
        // @start region="opInitialized"
        TensorInitializer initializer = (shape, type, seed) -> GraphRngState.initial(seed, 0).normal(shape, type).output();
        // Before: shape [2,3], FLOAT64, seed 17 and an explicit normal-initialization recipe. No values have been evaluated.
        var result0 = CreationOps.initialized(Shape.of(2, 3), DataType.FLOAT64, initializer, 17L);
        // After: FLOAT64 [2,3] standard-normal symbolic samples determined by explicit seed 17; no host sampling.
        var result1 = Tensor.initialized(Shape.of(2, 3), DataType.FLOAT64, initializer, 17L);
        // After: FLOAT64 [2,3] standard-normal symbolic samples determined by explicit seed 17; no host sampling.
        // @end region="opInitialized"
    }

    /** Demonstrates every public input call form with initialized operands. */
    public static void opInput() {
        // @start region="opInput"
        // Before: dtype FLOAT64 and shape [2,3]; neither unbound input has supplied values. No values have been evaluated.
        var result0 = Tensor.input(new TensorDescriptor(DataType.FLOAT64, Shape.of(2, 3)));
        // After: Distinct unbound FLOAT64 [2,3] leaves; values are supplied only by future execution bindings.
        var result1 = Tensor.input(DataType.FLOAT64, Shape.of(2, 3));
        // After: Distinct unbound FLOAT64 [2,3] leaves; values are supplied only by future execution bindings.
        // @end region="opInput"
    }

    /** Demonstrates every public iota call form with initialized operands. */
    public static void opIota() {
        // @start region="opIota"
        // Before: shape [2,3], axis 1, requested INT32; no array is allocated. No values have been evaluated.
        var result0 = CreationOps.iota(Shape.of(2, 3), 1, DataType.INT32);
        // After: INT32 [2,3], each row [0,1,2].
        var result1 = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32);
        // After: INT32 [2,3], each row [0,1,2].
        // @end region="opIota"
    }

    /** Demonstrates every public isFinite call form with initialized operands. */
    public static void opIsFinite() {
        // @start region="opIsFinite"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.isFinite(x);
        // After: BOOL [2,3], every element true.
        var result1 = x.isFinite();
        // After: BOOL [2,3], every element true.
        // @end region="opIsFinite"
    }

    /** Demonstrates every public isInf call form with initialized operands. */
    public static void opIsInf() {
        // @start region="opIsInf"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.isInf(x);
        // After: BOOL [2,3], every element false.
        var result1 = x.isInf();
        // After: BOOL [2,3], every element false.
        // @end region="opIsInf"
    }

    /** Demonstrates every public isNaN call form with initialized operands. */
    public static void opIsNaN() {
        // @start region="opIsNaN"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.isNaN(x);
        // After: BOOL [2,3], every element false.
        var result1 = x.isNaN();
        // After: BOOL [2,3], every element false.
        // @end region="opIsNaN"
    }

    /** Demonstrates every public l1Norm call form with initialized operands. */
    public static void opL1Norm() {
        // @start region="opL1Norm"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.l1Norm(x, new int[]{1});
        // After: FLOAT64 [2], each output 6; selected axes follow this overload.
        var result1 = ReductionOps.l1Norm(x, new int[]{1}, true);
        // After: FLOAT64 [2,1], each output 6; selected axes follow this overload.
        var result2 = x.l1Norm(new int[]{1});
        // After: FLOAT64 [2], each output 6; selected axes follow this overload.
        var result3 = x.l1Norm(new int[]{1}, true);
        // After: FLOAT64 [2,1], each output 6; selected axes follow this overload.
        // @end region="opL1Norm"
    }

    /** Demonstrates every public l2Norm call form with initialized operands. */
    public static void opL2Norm() {
        // @start region="opL2Norm"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.l2Norm(x, new int[]{1});
        // After: FLOAT64 [2], each output sqrt(14); selected axes follow this overload.
        var result1 = ReductionOps.l2Norm(x, new int[]{1}, true);
        // After: FLOAT64 [2,1], each output sqrt(14); selected axes follow this overload.
        var result2 = x.l2Norm(new int[]{1});
        // After: FLOAT64 [2], each output sqrt(14); selected axes follow this overload.
        var result3 = x.l2Norm(new int[]{1}, true);
        // After: FLOAT64 [2,1], each output sqrt(14); selected axes follow this overload.
        // @end region="opL2Norm"
    }

    /** Demonstrates every public layerNorm call form with initialized operands. */
    public static void opLayerNorm() {
        // @start region="opLayerNorm"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor scale = Tensor.full(Shape.of(3), ScalarValue.float64(2));
        Tensor bias = Tensor.full(Shape.of(3), ScalarValue.float64(1));
        // Before: x FLOAT64 [2,3] all 2; scale FLOAT64 [3] all 2; bias FLOAT64 [3] all 1. No values have been evaluated.
        var result0 = NormalizationOps.layerNorm(x, Shape.of(3), ScalarValue.float64(1));
        // After: FLOAT64 [2,3], all 0 because every row is constant.
        var result1 = NormalizationOps.layerNorm(x, Shape.of(3), scale, bias, ScalarValue.float64(1));
        // After: FLOAT64 [2,3], all 1 after scale and bias.
        var result2 = x.layerNorm(Shape.of(3), ScalarValue.float64(1));
        // After: FLOAT64 [2,3], all 0 because every row is constant.
        var result3 = x.layerNorm(Shape.of(3), scale, bias, ScalarValue.float64(1));
        // After: FLOAT64 [2,3], all 1 after scale and bias.
        Tensor lowInput = Tensor.full(Shape.of(2, 3), ScalarValue.float16(2));
        ScalarValue fullMetadata = ScalarValue.float32(1);
        // Before: FLOAT16 [2,3] all 2; epsilon must be FLOAT32, not FLOAT16 metadata.
        Tensor lowNormalized = lowInput.layerNorm(Shape.of(3), fullMetadata);
        // After: FLOAT16 [2,3], all 0; scalar metadata does not itself promote the tensor result.
        Tensor fullScale = Tensor.full(Shape.of(3), ScalarValue.float32(1));
        Tensor fullBias = Tensor.full(Shape.of(3), ScalarValue.float32(0));
        // Before: FLOAT16 input, FLOAT32 affine coefficients [3], and FLOAT32 epsilon.
        Tensor promotedNormalized = lowInput.layerNorm(Shape.of(3), fullScale, fullBias, fullMetadata);
        // After: FLOAT32 [2,3], all 0; epsilon follows the promoted input/scale/bias result dtype.
        // @end region="opLayerNorm"
    }

    /** Demonstrates every public lessOrEqual call form with initialized operands. */
    public static void opLessOrEqual() {
        // @start region="opLessOrEqual"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; right FLOAT64 [1,3] all 3. No values have been evaluated.
        var result0 = ComparisonOps.lessOrEqual(x, right);
        // After: BOOL [2,3], every comparison is true; no predicate gradient.
        var result1 = x.lessOrEqual(right);
        // After: BOOL [2,3], every comparison is true; no predicate gradient.
        // @end region="opLessOrEqual"
    }

    /** Demonstrates every public lessThan call form with initialized operands. */
    public static void opLessThan() {
        // @start region="opLessThan"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; right FLOAT64 [1,3] all 3. No values have been evaluated.
        var result0 = ComparisonOps.lessThan(x, right);
        // After: BOOL [2,3], every comparison is true; no predicate gradient.
        var result1 = x.lessThan(right);
        // After: BOOL [2,3], every comparison is true; no predicate gradient.
        // @end region="opLessThan"
    }

    /** Demonstrates every public linear call form with initialized operands. */
    public static void opLinear() {
        // @start region="opLinear"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor weight = Tensor.full(Shape.of(4, 3), ScalarValue.float64(3));
        Tensor bias = Tensor.full(Shape.of(4), ScalarValue.float64(1));
        // Before: x FLOAT64 [2,3] all 2; weight FLOAT64 [4,3] all 3; bias FLOAT64 [4] all 1. No values have been evaluated.
        var result0 = LinearOps.linear(x, weight);
        // After: FLOAT64 [2,4]; no bias gives all 18, rank-one bias [4] adds one to give all 19.
        var result1 = LinearOps.linear(x, weight, bias);
        // After: FLOAT64 [2,4]; no bias gives all 18, rank-one bias [4] adds one to give all 19.
        var result2 = x.linear(weight);
        // After: FLOAT64 [2,4]; no bias gives all 18, rank-one bias [4] adds one to give all 19.
        var result3 = x.linear(weight, bias);
        // After: FLOAT64 [2,4]; no bias gives all 18, rank-one bias [4] adds one to give all 19.
        Tensor integerInput = Tensor.full(Shape.of(2, 3), ScalarValue.int32(2));
        Tensor integerWeight = Tensor.full(Shape.of(4, 3), ScalarValue.int64(3));
        Tensor integerBias = Tensor.full(Shape.of(4), ScalarValue.int32(1));
        // Before: same-category integral input/weight/bias, bias exactly rank one [4].
        Tensor integerOutput = integerInput.linear(integerWeight, integerBias);
        // After: INT64 [2,4], all 19; INT64 weight widens the integral computation without a floating cast.
        // @end region="opLinear"
    }

    /** Demonstrates every public log call form with initialized operands. */
    public static void opLog() {
        // @start region="opLog"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.log(x);
        // After: FLOAT64 [2,3], every element log(2).
        var result1 = x.log();
        // After: FLOAT64 [2,3], every element log(2).
        // @end region="opLog"
    }

    /** Demonstrates every public log1p call form with initialized operands. */
    public static void opLog1p() {
        // @start region="opLog1p"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.log1p(x);
        // After: FLOAT64 [2,3], every element log(3).
        var result1 = x.log1p();
        // After: FLOAT64 [2,3], every element log(3).
        // @end region="opLog1p"
    }

    /** Demonstrates every public logSoftmax call form with initialized operands. */
    public static void opLogSoftmax() {
        // @start region="opLogSoftmax"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = NormalizationOps.logSoftmax(x, 1);
        // After: FLOAT64 [2,3], every log probability -log(3).
        var result1 = x.logSoftmax(1);
        // After: FLOAT64 [2,3], every log probability -log(3).
        // @end region="opLogSoftmax"
    }

    /** Demonstrates every public logSumExp call form with initialized operands. */
    public static void opLogSumExp() {
        // @start region="opLogSumExp"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.logSumExp(x, new int[]{1});
        // After: FLOAT64 [2], each output log(exp(1)+exp(2)+exp(3)); selected axes follow this overload.
        var result1 = ReductionOps.logSumExp(x, new int[]{1}, true);
        // After: FLOAT64 [2,1], each output log(exp(1)+exp(2)+exp(3)); selected axes follow this overload.
        var result2 = x.logSumExp(new int[]{1});
        // After: FLOAT64 [2], each output log(exp(1)+exp(2)+exp(3)); selected axes follow this overload.
        var result3 = x.logSumExp(new int[]{1}, true);
        // After: FLOAT64 [2,1], each output log(exp(1)+exp(2)+exp(3)); selected axes follow this overload.
        // @end region="opLogSumExp"
    }

    /** Demonstrates every public logicalAnd call form with initialized operands. */
    public static void opLogicalAnd() {
        // @start region="opLogicalAnd"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.bool(true));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.bool(false));
        // Before: x BOOL [2,3] all true; right BOOL [1,3] all false. No values have been evaluated.
        var result0 = LogicalOps.logicalAnd(x, right);
        // After: BOOL [2,3], all false.
        var result1 = x.logicalAnd(right);
        // After: BOOL [2,3], all false.
        // @end region="opLogicalAnd"
    }

    /** Demonstrates every public logicalNot call form with initialized operands. */
    public static void opLogicalNot() {
        // @start region="opLogicalNot"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.bool(true));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.bool(false));
        // Before: x BOOL [2,3] all true; right BOOL [1,3] all false. No values have been evaluated.
        var result0 = LogicalOps.logicalNot(x);
        // After: BOOL [2,3], all false.
        var result1 = x.logicalNot();
        // After: BOOL [2,3], all false.
        // @end region="opLogicalNot"
    }

    /** Demonstrates every public logicalOr call form with initialized operands. */
    public static void opLogicalOr() {
        // @start region="opLogicalOr"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.bool(true));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.bool(false));
        // Before: x BOOL [2,3] all true; right BOOL [1,3] all false. No values have been evaluated.
        var result0 = LogicalOps.logicalOr(x, right);
        // After: BOOL [2,3], all true.
        var result1 = x.logicalOr(right);
        // After: BOOL [2,3], all true.
        // @end region="opLogicalOr"
    }

    /** Demonstrates every public lstm call form with initialized operands. */
    public static void opLstm() {
        // @start region="opLstm"
        Tensor x = Tensor.full(Shape.of(2, 1, 1), ScalarValue.float64(0));
        Tensor lengths = Tensor.full(Shape.of(1), ScalarValue.int64(2));
        Tensor hidden = Tensor.full(Shape.of(1, 1), ScalarValue.float64(0));
        Tensor cell = Tensor.full(Shape.of(1, 1), ScalarValue.float64(0));
        Tensor inputWeight = Tensor.full(Shape.of(4, 1), ScalarValue.float64(0));
        Tensor hiddenWeight = Tensor.full(Shape.of(4, 1), ScalarValue.float64(0));
        Tensor bias = Tensor.full(Shape.of(4), ScalarValue.float64(0));
        // Before: x FLOAT64 [2,1,1] all 0; lengths INT64 [1] all 2; hidden FLOAT64 [1,1] all 0; cell FLOAT64 [1,1] all 0; inputWeight FLOAT64 [4,1] all 0; hiddenWeight FLOAT64 [4,1] all 0; bias FLOAT64 [4] all 0. No values have been evaluated.
        var result0 = RecurrentOps.lstm(List.of(x, lengths, hidden, cell, inputWeight, hiddenWeight, bias), RecurrentDirection.FORWARD);
        // After: FLOAT64 sequence [2,1,1] and final hidden [1,1], all zero; LSTM final cell is also zero. All gate transforms/biases and initial states are zero.
        var result1 = RecurrentScan.lstm(x, lengths, hidden, cell, inputWeight, hiddenWeight, RecurrentDirection.FORWARD);
        // After: FLOAT64 sequence [2,1,1] and final hidden [1,1], all zero; LSTM final cell is also zero. All gate transforms/biases and initial states are zero.
        var result2 = RecurrentScan.lstm(x, lengths, hidden, cell, inputWeight, hiddenWeight, bias, RecurrentDirection.FORWARD);
        // After: FLOAT64 sequence [2,1,1] and final hidden [1,1], all zero; LSTM final cell is also zero. All gate transforms/biases and initial states are zero.
        // @end region="opLstm"
    }

    /** Demonstrates every public matmul call form with initialized operands. */
    public static void opMatmul() {
        // @start region="opMatmul"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor right = Tensor.full(Shape.of(3, 4), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; right FLOAT64 [3,4] all 3. No values have been evaluated.
        var result0 = LinearOps.matmul(x, right);
        // After: FLOAT64 [2,4], every value 18 = 3*(2*3).
        var result1 = x.matmul(right);
        // After: FLOAT64 [2,4], every value 18 = 3*(2*3).
        // @end region="opMatmul"
    }

    /** Demonstrates every public max call form with initialized operands. */
    public static void opMax() {
        // @start region="opMax"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.max(x);
        // After: FLOAT64 [], each output 3; selected axes follow this overload.
        var result1 = ReductionOps.max(x, new int[]{1});
        // After: FLOAT64 [2], each output 3; selected axes follow this overload.
        var result2 = ReductionOps.max(x, 1, true);
        // After: FLOAT64 [2,1], each output 3; selected axes follow this overload.
        var result3 = ReductionOps.max(x, new int[]{1}, true);
        // After: FLOAT64 [2,1], each output 3; selected axes follow this overload.
        var result4 = x.max();
        // After: FLOAT64 [], each output 3; selected axes follow this overload.
        var result5 = x.max(1);
        // After: FLOAT64 [2], each output 3; selected axes follow this overload.
        var result6 = x.max(new int[]{1});
        // After: FLOAT64 [2], each output 3; selected axes follow this overload.
        var result7 = x.max(1, true);
        // After: FLOAT64 [2,1], each output 3; selected axes follow this overload.
        var result8 = x.max(new int[]{1}, true);
        // After: FLOAT64 [2,1], each output 3; selected axes follow this overload.
        // @end region="opMax"
    }

    /** Demonstrates every public maxPool1d call form with initialized operands. */
    public static void opMaxPool1d() {
        // @start region="opMaxPool1d"
        Tensor x = Tensor.full(Shape.of(1, 1, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [1,1,3] all 2. No values have been evaluated.
        var result0 = PoolingOps.maxPool1d(x, new MaxPool1dAttrs(2, 1, 0, 1, false));
        // After: FLOAT64 [1,1,2], all 2; constant window maxima and fixed-divisor averages both equal two.
        var result1 = x.maxPool1d(new MaxPool1dAttrs(2, 1, 0, 1, false));
        // After: FLOAT64 [1,1,2], all 2; constant window maxima and fixed-divisor averages both equal two.
        // @end region="opMaxPool1d"
    }

    /** Demonstrates every public maxPool2d call form with initialized operands. */
    public static void opMaxPool2d() {
        // @start region="opMaxPool2d"
        Tensor x = Tensor.full(Shape.of(1, 1, 3, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [1,1,3,3] all 2. No values have been evaluated.
        var result0 = PoolingOps.maxPool2d(x, new MaxPool2dAttrs(2, 2, 1, 1, 0, 0, 1, 1, false));
        // After: FLOAT64 [1,1,2,2], all 2; constant window maxima and fixed-divisor averages both equal two.
        var result1 = x.maxPool2d(new MaxPool2dAttrs(2, 2, 1, 1, 0, 0, 1, 1, false));
        // After: FLOAT64 [1,1,2,2], all 2; constant window maxima and fixed-divisor averages both equal two.
        // @end region="opMaxPool2d"
    }

    /** Demonstrates every public maxPool3d call form with initialized operands. */
    public static void opMaxPool3d() {
        // @start region="opMaxPool3d"
        Tensor x = Tensor.full(Shape.of(1, 1, 3, 3, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [1,1,3,3,3] all 2. No values have been evaluated.
        var result0 = PoolingOps.maxPool3d(x, new MaxPool3dAttrs(2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, false));
        // After: FLOAT64 [1,1,2,2,2], all 2; constant window maxima and fixed-divisor averages both equal two.
        var result1 = x.maxPool3d(new MaxPool3dAttrs(2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, false));
        // After: FLOAT64 [1,1,2,2,2], all 2; constant window maxima and fixed-divisor averages both equal two.
        // @end region="opMaxPool3d"
    }

    /** Demonstrates every public maximum call form with initialized operands. */
    public static void opMaximum() {
        // @start region="opMaximum"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; right FLOAT64 [1,3] all 3. No values have been evaluated.
        var result0 = ScalarOps.maximum(x, ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every element 3; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result1 = ScalarOps.maximum(x, 3.0);
        // After: FLOAT64 [2,3], every element 3; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result2 = BinaryOps.maximum(x, right);
        // After: FLOAT64 [2,3], every element 3; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result3 = x.maximum(right);
        // After: FLOAT64 [2,3], every element 3; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result4 = x.maximum(ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every element 3; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result5 = x.maximum(3.0);
        // After: FLOAT64 [2,3], every element 3; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        // @end region="opMaximum"
    }

    /** Demonstrates every public mean call form with initialized operands. */
    public static void opMean() {
        // @start region="opMean"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.mean(x);
        // After: FLOAT64 [], each output 2; selected axes follow this overload.
        var result1 = ReductionOps.mean(x, new int[]{1});
        // After: FLOAT64 [2], each output 2; selected axes follow this overload.
        var result2 = ReductionOps.mean(x, 1, true);
        // After: FLOAT64 [2,1], each output 2; selected axes follow this overload.
        var result3 = ReductionOps.mean(x, new int[]{1}, true);
        // After: FLOAT64 [2,1], each output 2; selected axes follow this overload.
        var result4 = ReductionOps.mean(x, 1, mask);
        // After: FLOAT64 [2], each output 3/2; mask excludes column 2.
        var result5 = x.mean();
        // After: FLOAT64 [], each output 2; selected axes follow this overload.
        var result6 = x.mean(1);
        // After: FLOAT64 [2], each output 2; selected axes follow this overload.
        var result7 = x.mean(new int[]{1});
        // After: FLOAT64 [2], each output 2; selected axes follow this overload.
        var result8 = x.mean(1, true);
        // After: FLOAT64 [2,1], each output 2; selected axes follow this overload.
        var result9 = x.mean(new int[]{1}, true);
        // After: FLOAT64 [2,1], each output 2; selected axes follow this overload.
        var result10 = x.mean(1, mask);
        // After: FLOAT64 [2], each output 3/2; mask excludes column 2.
        // @end region="opMean"
    }

    /** Demonstrates every public meanSquaredError call form with initialized operands. */
    public static void opMeanSquaredError() {
        // @start region="opMeanSquaredError"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor target = Tensor.full(Shape.of(2, 3), ScalarValue.float64(1));
        // Before: x FLOAT64 [2,3] all 2; target FLOAT64 [2,3] all 1. No values have been evaluated.
        var result0 = LossOps.meanSquaredError(x, target, LossReduction.MEAN);
        // After: FLOAT64 scalar 1: six squared errors of one are averaged.
        var result1 = x.meanSquaredError(target, LossReduction.MEAN);
        // After: FLOAT64 scalar 1: six squared errors of one are averaged.
        // @end region="opMeanSquaredError"
    }

    /** Demonstrates every public min call form with initialized operands. */
    public static void opMin() {
        // @start region="opMin"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.min(x);
        // After: FLOAT64 [], each output 1; selected axes follow this overload.
        var result1 = ReductionOps.min(x, new int[]{1});
        // After: FLOAT64 [2], each output 1; selected axes follow this overload.
        var result2 = ReductionOps.min(x, 1, true);
        // After: FLOAT64 [2,1], each output 1; selected axes follow this overload.
        var result3 = ReductionOps.min(x, new int[]{1}, true);
        // After: FLOAT64 [2,1], each output 1; selected axes follow this overload.
        var result4 = x.min();
        // After: FLOAT64 [], each output 1; selected axes follow this overload.
        var result5 = x.min(1);
        // After: FLOAT64 [2], each output 1; selected axes follow this overload.
        var result6 = x.min(new int[]{1});
        // After: FLOAT64 [2], each output 1; selected axes follow this overload.
        var result7 = x.min(1, true);
        // After: FLOAT64 [2,1], each output 1; selected axes follow this overload.
        var result8 = x.min(new int[]{1}, true);
        // After: FLOAT64 [2,1], each output 1; selected axes follow this overload.
        // @end region="opMin"
    }

    /** Demonstrates every public minimum call form with initialized operands. */
    public static void opMinimum() {
        // @start region="opMinimum"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; right FLOAT64 [1,3] all 3. No values have been evaluated.
        var result0 = ScalarOps.minimum(x, ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every element 2; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result1 = ScalarOps.minimum(x, 3.0);
        // After: FLOAT64 [2,3], every element 2; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result2 = BinaryOps.minimum(x, right);
        // After: FLOAT64 [2,3], every element 2; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result3 = x.minimum(right);
        // After: FLOAT64 [2,3], every element 2; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result4 = x.minimum(ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every element 2; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result5 = x.minimum(3.0);
        // After: FLOAT64 [2,3], every element 2; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        // @end region="opMinimum"
    }

    /** Demonstrates every public mul call form with initialized operands. */
    public static void opMul() {
        // @start region="opMul"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; right FLOAT64 [1,3] all 3. No values have been evaluated.
        var result0 = ScalarOps.mul(x, ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every element 6; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result1 = ScalarOps.mul(x, 3.0);
        // After: FLOAT64 [2,3], every element 6; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result2 = BinaryOps.mul(x, right);
        // After: FLOAT64 [2,3], every element 6; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result3 = x.mul(right);
        // After: FLOAT64 [2,3], every element 6; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result4 = x.mul(ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every element 6; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result5 = x.mul(3.0);
        // After: FLOAT64 [2,3], every element 6; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        // @end region="opMul"
    }

    /** Demonstrates every public neg call form with initialized operands. */
    public static void opNeg() {
        // @start region="opNeg"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.neg(x);
        // After: FLOAT64 [2,3], every element -2.
        var result1 = x.neg();
        // After: FLOAT64 [2,3], every element -2.
        // @end region="opNeg"
    }

    /** Demonstrates every public normal call form with initialized operands. */
    public static void opNormal() {
        // @start region="opNormal"
        GraphRngState state = GraphRngState.initial(17, 0);
        // Before: state INT64 [2] key/counter [17,0], requested FLOAT64 [2,3] sample shape. No values have been evaluated.
        var result0 = RandomOps.normal(Shape.of(2, 3), DataType.FLOAT64, state);
        // After: FLOAT64 [2,3] samples plus INT64 [2] continuation state; uniform is unit-uniform, normal standard-normal.
        // @end region="opNormal"
    }

    /** Demonstrates every public notEqualTo call form with initialized operands. */
    public static void opNotEqualTo() {
        // @start region="opNotEqualTo"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; right FLOAT64 [1,3] all 3. No values have been evaluated.
        var result0 = ComparisonOps.notEqualTo(x, right);
        // After: BOOL [2,3], every comparison is true; no predicate gradient.
        var result1 = x.notEqualTo(right);
        // After: BOOL [2,3], every comparison is true; no predicate gradient.
        // @end region="opNotEqualTo"
    }

    /** Demonstrates every public oneHot call form with initialized operands. */
    public static void opOneHot() {
        // @start region="opOneHot"
        Tensor x = Tensor.full(Shape.of(2), ScalarValue.int32(1));
        // Before: x INT32 [2] all 1. No values have been evaluated.
        var result0 = IndexOps.oneHot(x, 3);
        // After: BOOL [2,3], each row [false,true,false].
        var result1 = x.oneHot(3);
        // After: BOOL [2,3], each row [false,true,false].
        // @end region="opOneHot"
    }

    /** Demonstrates every public onesLike call form with initialized operands. */
    public static void opOnesLike() {
        // @start region="opOnesLike"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = CreationOps.onesLike(x);
        // After: FLOAT64 [2,3], all 1; no data dependency on reference x.
        // @end region="opOnesLike"
    }

    /** Demonstrates every public pad call form with initialized operands. */
    public static void opPad() {
        // @start region="opPad"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = TransformOps.pad(x, new long[]{0, 1}, new long[]{0, 1}, 0.0);
        // After: FLOAT64 [2,5], each row [0,2,2,2,0]; both scalar forms supply a FLOAT64 zero.
        var result1 = TransformOps.pad(x, new long[]{0, 1}, new long[]{0, 1}, ScalarValue.float64(0));
        // After: FLOAT64 [2,5], each row [0,2,2,2,0]; both scalar forms supply a FLOAT64 zero.
        var result2 = x.pad(new long[]{0, 1}, new long[]{0, 1}, 0.0);
        // After: FLOAT64 [2,5], each row [0,2,2,2,0]; both scalar forms supply a FLOAT64 zero.
        var result3 = x.pad(new long[]{0, 1}, new long[]{0, 1}, ScalarValue.float64(0));
        // After: FLOAT64 [2,5], each row [0,2,2,2,0]; both scalar forms supply a FLOAT64 zero.
        // @end region="opPad"
    }

    /** Demonstrates every public permute call form with initialized operands. */
    public static void opPermute() {
        // @start region="opPermute"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = TransformOps.permute(x, new int[]{1, 0});
        // After: FLOAT64 [3,2], all 2; row and column axes swap.
        var result1 = x.permute(new int[]{1, 0});
        // After: FLOAT64 [3,2], all 2; row and column axes swap.
        // @end region="opPermute"
    }

    /** Demonstrates every public pow call form with initialized operands. */
    public static void opPow() {
        // @start region="opPow"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; right FLOAT64 [1,3] all 3. No values have been evaluated.
        var result0 = ScalarOps.pow(x, ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every element 8; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result1 = ScalarOps.pow(x, 3.0);
        // After: FLOAT64 [2,3], every element 8; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result2 = BinaryOps.pow(x, right);
        // After: FLOAT64 [2,3], every element 8; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result3 = x.pow(right);
        // After: FLOAT64 [2,3], every element 8; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result4 = x.pow(ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every element 8; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result5 = x.pow(3.0);
        // After: FLOAT64 [2,3], every element 8; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        // @end region="opPow"
    }

    /** Demonstrates every public prod call form with initialized operands. */
    public static void opProd() {
        // @start region="opProd"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.prod(x);
        // After: FLOAT64 [], each output 36; selected axes follow this overload.
        var result1 = ReductionOps.prod(x, new int[]{1});
        // After: FLOAT64 [2], each output 6; selected axes follow this overload.
        var result2 = ReductionOps.prod(x, 1, true);
        // After: FLOAT64 [2,1], each output 6; selected axes follow this overload.
        var result3 = ReductionOps.prod(x, new int[]{1}, true);
        // After: FLOAT64 [2,1], each output 6; selected axes follow this overload.
        var result4 = x.prod();
        // After: FLOAT64 [], each output 36; selected axes follow this overload.
        var result5 = x.prod(1);
        // After: FLOAT64 [2], each output 6; selected axes follow this overload.
        var result6 = x.prod(new int[]{1});
        // After: FLOAT64 [2], each output 6; selected axes follow this overload.
        var result7 = x.prod(1, true);
        // After: FLOAT64 [2,1], each output 6; selected axes follow this overload.
        var result8 = x.prod(new int[]{1}, true);
        // After: FLOAT64 [2,1], each output 6; selected axes follow this overload.
        // @end region="opProd"
    }

    /** Demonstrates every public provenance call form with initialized operands. */
    public static void opProvenance() {
        // @start region="opProvenance"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = x.provenance();
        // After: Present canonical Full producer output index 0; unlike an unbound input, x has a producer.
        // @end region="opProvenance"
    }

    /** Demonstrates every public reciprocal call form with initialized operands. */
    public static void opReciprocal() {
        // @start region="opReciprocal"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.reciprocal(x);
        // After: FLOAT64 [2,3], every element 1/2.
        var result1 = x.reciprocal();
        // After: FLOAT64 [2,3], every element 1/2.
        // @end region="opReciprocal"
    }

    /** Demonstrates every public relu call form with initialized operands. */
    public static void opRelu() {
        // @start region="opRelu"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.relu(x);
        // After: FLOAT64 [2,3], every element 2.
        var result1 = x.relu();
        // After: FLOAT64 [2,3], every element 2.
        // @end region="opRelu"
    }

    /** Demonstrates every public reshape call form with initialized operands. */
    public static void opReshape() {
        // @start region="opReshape"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = TransformOps.reshape(x, Shape.of(3, 2));
        // After: FLOAT64 [3,2], all 2; six logical elements retain order and -1 infers extent two.
        var result1 = TransformOps.reshape(x, new long[]{3, -1});
        // After: FLOAT64 [3,2], all 2; six logical elements retain order and -1 infers extent two.
        var result2 = x.reshape(Shape.of(3, 2));
        // After: FLOAT64 [3,2], all 2; six logical elements retain order and -1 infers extent two.
        var result3 = x.reshape(new long[]{3, -1});
        // After: FLOAT64 [3,2], all 2; six logical elements retain order and -1 infers extent two.
        // @end region="opReshape"
    }

    /** Demonstrates every public rmsNorm call form with initialized operands. */
    public static void opRmsNorm() {
        // @start region="opRmsNorm"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor scale = Tensor.full(Shape.of(3), ScalarValue.float64(2));
        Tensor bias = Tensor.full(Shape.of(3), ScalarValue.float64(1));
        // Before: x FLOAT64 [2,3] all 2; scale FLOAT64 [3] all 2; bias FLOAT64 [3] all 1. No values have been evaluated.
        var result0 = NormalizationOps.rmsNorm(x, Shape.of(3), ScalarValue.float64(1));
        // After: FLOAT64 [2,3], every value 2/sqrt(5).
        var result1 = NormalizationOps.rmsNorm(x, Shape.of(3), scale, ScalarValue.float64(1));
        // After: FLOAT64 [2,3], every value 4/sqrt(5).
        var result2 = x.rmsNorm(Shape.of(3), ScalarValue.float64(1));
        // After: FLOAT64 [2,3], every value 2/sqrt(5).
        var result3 = x.rmsNorm(Shape.of(3), scale, ScalarValue.float64(1));
        // After: FLOAT64 [2,3], every value 4/sqrt(5).
        // @end region="opRmsNorm"
    }

    /** Demonstrates every public rnn call form with initialized operands. */
    public static void opRnn() {
        // @start region="opRnn"
        Tensor x = Tensor.full(Shape.of(2, 1, 1), ScalarValue.float64(0));
        Tensor lengths = Tensor.full(Shape.of(1), ScalarValue.int64(2));
        Tensor hidden = Tensor.full(Shape.of(1, 1), ScalarValue.float64(0));
        Tensor cell = Tensor.full(Shape.of(1, 1), ScalarValue.float64(0));
        Tensor inputWeight = Tensor.full(Shape.of(1, 1), ScalarValue.float64(0));
        Tensor hiddenWeight = Tensor.full(Shape.of(1, 1), ScalarValue.float64(0));
        Tensor bias = Tensor.full(Shape.of(1), ScalarValue.float64(0));
        // Before: x FLOAT64 [2,1,1] all 0; lengths INT64 [1] all 2; hidden FLOAT64 [1,1] all 0; cell FLOAT64 [1,1] all 0; inputWeight FLOAT64 [1,1] all 0; hiddenWeight FLOAT64 [1,1] all 0; bias FLOAT64 [1] all 0. No values have been evaluated.
        var result0 = RecurrentOps.rnn(List.of(x, lengths, hidden, inputWeight, hiddenWeight, bias), RecurrentDirection.FORWARD);
        // After: FLOAT64 sequence [2,1,1] and final hidden [1,1], all zero; LSTM final cell is also zero. All gate transforms/biases and initial states are zero.
        var result1 = RecurrentScan.rnn(x, lengths, hidden, inputWeight, hiddenWeight, RecurrentDirection.FORWARD);
        // After: FLOAT64 sequence [2,1,1] and final hidden [1,1], all zero; LSTM final cell is also zero. All gate transforms/biases and initial states are zero.
        var result2 = RecurrentScan.rnn(x, lengths, hidden, inputWeight, hiddenWeight, bias, RecurrentDirection.FORWARD);
        // After: FLOAT64 sequence [2,1,1] and final hidden [1,1], all zero; LSTM final cell is also zero. All gate transforms/biases and initial states are zero.
        // @end region="opRnn"
    }

    /** Demonstrates every public rsqrt call form with initialized operands. */
    public static void opRsqrt() {
        // @start region="opRsqrt"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.rsqrt(x);
        // After: FLOAT64 [2,3], every element 1/sqrt(2).
        var result1 = x.rsqrt();
        // After: FLOAT64 [2,3], every element 1/sqrt(2).
        // @end region="opRsqrt"
    }

    /** Demonstrates every public scalar call form with initialized operands. */
    public static void opScalar() {
        // @start region="opScalar"
        // Before: exact FLOAT64 scalar parameter 2, no tensor storage. No values have been evaluated.
        var result0 = CreationOps.scalar(ScalarValue.float64(2));
        // After: FLOAT64 [] scalar 2, one logical element.
        var result1 = Tensor.scalar(ScalarValue.float64(2));
        // After: FLOAT64 [] scalar 2, one logical element.
        // @end region="opScalar"
    }

    /** Demonstrates every public scaledDotProductAttention call form with initialized operands. */
    public static void opScaledDotProductAttention() {
        // @start region="opScaledDotProductAttention"
        Tensor x = Tensor.full(Shape.of(1, 2, 2), ScalarValue.float64(1));
        Tensor key = Tensor.full(Shape.of(1, 3, 2), ScalarValue.float64(1));
        Tensor value = Tensor.full(Shape.of(1, 3, 4), ScalarValue.float64(2));
        Tensor mask = Tensor.full(Shape.of(1, 2, 3), ScalarValue.bool(true));
        ScaledDotProductAttentionParameters parameters = new ScaledDotProductAttentionParameters(java.util.Optional.empty(), false);
        // Before: x FLOAT64 [1,2,2] all 1; key FLOAT64 [1,3,2] all 1; value FLOAT64 [1,3,4] all 2; mask BOOL [1,2,3] all true. No values have been evaluated.
        var result0 = AttentionOps.scaledDotProductAttention(x, key, value);
        // After: FLOAT64 [1,2,4], all 2; internal key probabilities are all 1/3 and are not public result ports in this form.
        var result1 = AttentionOps.scaledDotProductAttention(x, key, value, parameters);
        // After: FLOAT64 [1,2,4], all 2; internal key probabilities are all 1/3 and are not public result ports in this form.
        var result2 = AttentionOps.scaledDotProductAttention(x, key, value, mask);
        // After: FLOAT64 [1,2,4], all 2; internal key probabilities are all 1/3 and are not public result ports in this form.
        var result3 = AttentionOps.scaledDotProductAttention(x, key, value, mask, parameters);
        // After: FLOAT64 [1,2,4], all 2; internal key probabilities are all 1/3 and are not public result ports in this form.
        var result4 = x.scaledDotProductAttention(key, value);
        // After: FLOAT64 [1,2,4], all 2; internal key probabilities are all 1/3 and are not public result ports in this form.
        var result5 = x.scaledDotProductAttention(key, value, parameters);
        // After: FLOAT64 [1,2,4], all 2; internal key probabilities are all 1/3 and are not public result ports in this form.
        var result6 = x.scaledDotProductAttention(key, value, mask);
        // After: FLOAT64 [1,2,4], all 2; internal key probabilities are all 1/3 and are not public result ports in this form.
        var result7 = x.scaledDotProductAttention(key, value, mask, parameters);
        // After: FLOAT64 [1,2,4], all 2; internal key probabilities are all 1/3 and are not public result ports in this form.
        // @end region="opScaledDotProductAttention"
    }

    /** Demonstrates every public scaledDotProductAttentionWithWeights call form with initialized operands. */
    public static void opScaledDotProductAttentionWithWeights() {
        // @start region="opScaledDotProductAttentionWithWeights"
        Tensor x = Tensor.full(Shape.of(1, 2, 2), ScalarValue.float64(1));
        Tensor key = Tensor.full(Shape.of(1, 3, 2), ScalarValue.float64(1));
        Tensor value = Tensor.full(Shape.of(1, 3, 4), ScalarValue.float64(2));
        Tensor mask = Tensor.full(Shape.of(1, 2, 3), ScalarValue.bool(true));
        ScaledDotProductAttentionParameters parameters = new ScaledDotProductAttentionParameters(java.util.Optional.empty(), false);
        // Before: x FLOAT64 [1,2,2] all 1; key FLOAT64 [1,3,2] all 1; value FLOAT64 [1,3,4] all 2; mask BOOL [1,2,3] all true. No values have been evaluated.
        var result0 = AttentionOps.scaledDotProductAttentionWithWeights(x, key, value);
        // After: Output FLOAT64 [1,2,4] all 2, weights FLOAT64 [1,2,3] all 1/3, returned together.
        var result1 = AttentionOps.scaledDotProductAttentionWithWeights(x, key, value, parameters);
        // After: Output FLOAT64 [1,2,4] all 2, weights FLOAT64 [1,2,3] all 1/3, returned together.
        var result2 = AttentionOps.scaledDotProductAttentionWithWeights(x, key, value, mask);
        // After: Output FLOAT64 [1,2,4] all 2, weights FLOAT64 [1,2,3] all 1/3, returned together.
        var result3 = AttentionOps.scaledDotProductAttentionWithWeights(x, key, value, mask, parameters);
        // After: Output FLOAT64 [1,2,4] all 2, weights FLOAT64 [1,2,3] all 1/3, returned together.
        var result4 = x.scaledDotProductAttentionWithWeights(key, value);
        // After: Output FLOAT64 [1,2,4] all 2, weights FLOAT64 [1,2,3] all 1/3, returned together.
        var result5 = x.scaledDotProductAttentionWithWeights(key, value, parameters);
        // After: Output FLOAT64 [1,2,4] all 2, weights FLOAT64 [1,2,3] all 1/3, returned together.
        var result6 = x.scaledDotProductAttentionWithWeights(key, value, mask);
        // After: Output FLOAT64 [1,2,4] all 2, weights FLOAT64 [1,2,3] all 1/3, returned together.
        var result7 = x.scaledDotProductAttentionWithWeights(key, value, mask, parameters);
        // After: Output FLOAT64 [1,2,4] all 2, weights FLOAT64 [1,2,3] all 1/3, returned together.
        // @end region="opScaledDotProductAttentionWithWeights"
    }

    public static void opWeightedValuesSkippingZeros() {
        // @start region="opWeightedValuesSkippingZeros"
        var lane = Shape.of(1, 1, 1, 1);
        var weights = Tensor.concat(3, Tensor.full(lane, ScalarValue.float32(0)), Tensor.full(lane, ScalarValue.float32(2)));
        var values = Tensor.concat(2, Tensor.full(lane, ScalarValue.float32(Float.NaN)), Tensor.full(lane, ScalarValue.float32(3)));
        var attended = AttentionOps.weightedValuesSkippingZeros(weights, values);
        // Symbolic F32[1,1,1,1] representing 6; the dropped NaN does not contribute.
        // @end region="opWeightedValuesSkippingZeros"
    }

    /** Demonstrates every public scatterAdd call form with initialized operands. */
    public static void opScatterAdd() {
        // @start region="opScatterAdd"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor indices = Tensor.full(Shape.of(2), ScalarValue.int32(1));
        Tensor updates = Tensor.full(Shape.of(2, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; indices INT32 [2] all 1; updates FLOAT64 [2,3] all 3. No values have been evaluated.
        var result0 = IndexOps.scatterAdd(x, indices, updates, 0);
        // After: FLOAT64 [2,3], rows [2,2,2] and [8,8,8]; duplicate row-1 updates both add.
        var result1 = x.scatterAdd(indices, updates, 0);
        // After: FLOAT64 [2,3], rows [2,2,2] and [8,8,8]; duplicate row-1 updates both add.
        // @end region="opScatterAdd"
    }

    /** Demonstrates every public scatterElements call form with initialized operands. */
    public static void opScatterElements() {
        // @start region="opScatterElements"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor indices = Tensor.iota(Shape.of(2, 2), 1, DataType.INT32);
        Tensor updates = Tensor.full(Shape.of(2, 2), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; updates FLOAT64 [2,2] all 3; indices INT32 [2,2], each row [0,1]. No values have been evaluated.
        var result0 = IndexOps.scatterElements(x, indices, updates, 1);
        // After: FLOAT64 [2,3], each row [3,3,2]; NONE replaces unique destinations.
        var result1 = IndexOps.scatterElements(x, indices, updates, 1, ScatterReduction.ADD);
        // After: FLOAT64 [2,3], each row [5,5,2]; ADD includes base once.
        var result2 = x.scatterElements(indices, updates, 1);
        // After: FLOAT64 [2,3], each row [3,3,2]; NONE replaces unique destinations.
        var result3 = x.scatterElements(indices, updates, 1, ScatterReduction.ADD);
        // After: FLOAT64 [2,3], each row [5,5,2]; ADD includes base once.
        // @end region="opScatterElements"
    }

    /** Demonstrates every public scatterNd call form with initialized operands. */
    public static void opScatterNd() {
        // @start region="opScatterNd"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor indices = Tensor.iota(Shape.of(2, 1), 0, DataType.INT32);
        Tensor updates = Tensor.full(Shape.of(2, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; updates FLOAT64 [2,3] all 3; indices INT32 [2,1], unique tuples [[0],[1]]. No values have been evaluated.
        var result0 = IndexOps.scatterNd(x, indices, updates);
        // After: FLOAT64 [2,3], each row [3,3,3]; NONE replaces unique destinations.
        var result1 = IndexOps.scatterNd(x, indices, updates, ScatterReduction.ADD);
        // After: FLOAT64 [2,3], each row [5,5,5]; ADD includes base once.
        var result2 = IndexOps.scatterNd(x, indices, updates, ScatterReduction.ADD, 0);
        // After: FLOAT64 [2,3], each row [5,5,5]; ADD includes base once.
        var result3 = x.scatterNd(indices, updates);
        // After: FLOAT64 [2,3], each row [3,3,3]; NONE replaces unique destinations.
        var result4 = x.scatterNd(indices, updates, ScatterReduction.ADD);
        // After: FLOAT64 [2,3], each row [5,5,5]; ADD includes base once.
        var result5 = x.scatterNd(indices, updates, ScatterReduction.ADD, 0);
        // After: FLOAT64 [2,3], each row [5,5,5]; ADD includes base once.
        // @end region="opScatterNd"
    }

    /** Demonstrates every public select call form with initialized operands. */
    public static void opSelect() {
        // @start region="opSelect"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = IndexOps.select(x, 1, -1);
        // After: FLOAT64 [2] = [2,2]; final column selected and its axis removed.
        var result1 = x.select(1, -1);
        // After: FLOAT64 [2] = [2,2]; final column selected and its axis removed.
        // @end region="opSelect"
    }

    /** Demonstrates every public sigmoid call form with initialized operands. */
    public static void opSigmoid() {
        // @start region="opSigmoid"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.sigmoid(x);
        // After: FLOAT64 [2,3], every element 1/(1+exp(-2)).
        var result1 = x.sigmoid();
        // After: FLOAT64 [2,3], every element 1/(1+exp(-2)).
        // @end region="opSigmoid"
    }

    /** Demonstrates every public sign call form with initialized operands. */
    public static void opSign() {
        // @start region="opSign"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.sign(x);
        // After: FLOAT64 [2,3], every element 1.
        var result1 = x.sign();
        // After: FLOAT64 [2,3], every element 1.
        // @end region="opSign"
    }

    /** Demonstrates every public silu call form with initialized operands. */
    public static void opSilu() {
        // @start region="opSilu"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.silu(x);
        // After: FLOAT64 [2,3], every element 2/(1+exp(-2)).
        var result1 = x.silu();
        // After: FLOAT64 [2,3], every element 2/(1+exp(-2)).
        // @end region="opSilu"
    }

    /** Demonstrates every public sin call form with initialized operands. */
    public static void opSin() {
        // @start region="opSin"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.sin(x);
        // After: FLOAT64 [2,3], every element sin(2 radians).
        var result1 = x.sin();
        // After: FLOAT64 [2,3], every element sin(2 radians).
        // @end region="opSin"
    }

    /** Demonstrates every public slice call form with initialized operands. */
    public static void opSlice() {
        // @start region="opSlice"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = TransformOps.slice(x, new long[]{0}, new long[]{2}, new int[]{1}, new long[]{1});
        // After: FLOAT64 [2,2], all 2; select columns 0 and 1 with exclusive endpoint 2 or explicit length 2.
        var result1 = TransformOps.slice(x, new SliceSpec(List.of(0L), List.of(2L), List.of(1), List.of(1L)));
        // After: FLOAT64 [2,2], all 2; select columns 0 and 1 with exclusive endpoint 2 or explicit length 2.
        var result2 = x.slice(new long[]{0}, new long[]{2}, new int[]{1}, new long[]{1});
        // After: FLOAT64 [2,2], all 2; select columns 0 and 1 with exclusive endpoint 2 or explicit length 2.
        // @end region="opSlice"
    }

    /** Demonstrates every public sliceAxis call form with initialized operands. */
    public static void opSliceAxis() {
        // @start region="opSliceAxis"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = TransformOps.sliceAxis(x, 1, 0, 2);
        // After: FLOAT64 [2,2], all 2; select columns 0 and 1 with exclusive endpoint 2 or explicit length 2.
        var result1 = TransformOps.sliceAxis(x, 1, 0, 2, 1);
        // After: FLOAT64 [2,2], all 2; select columns 0 and 1 with exclusive endpoint 2 or explicit length 2.
        var result2 = x.sliceAxis(1, 0, 2);
        // After: FLOAT64 [2,2], all 2; select columns 0 and 1 with exclusive endpoint 2 or explicit length 2.
        var result3 = x.sliceAxis(1, 0, 2, 1);
        // After: FLOAT64 [2,2], all 2; select columns 0 and 1 with exclusive endpoint 2 or explicit length 2.
        // @end region="opSliceAxis"
    }

    /** Demonstrates every public sliceByLength call form with initialized operands. */
    public static void opSliceByLength() {
        // @start region="opSliceByLength"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = TransformOps.sliceByLength(x, new long[]{0}, new long[]{2}, new int[]{1}, new long[]{1});
        // After: FLOAT64 [2,2], all 2; select columns 0 and 1 with exclusive endpoint 2 or explicit length 2.
        var result1 = x.sliceByLength(new long[]{0}, new long[]{2}, new int[]{1}, new long[]{1});
        // After: FLOAT64 [2,2], all 2; select columns 0 and 1 with exclusive endpoint 2 or explicit length 2.
        // @end region="opSliceByLength"
    }

    /** Demonstrates every public sliceUpdate call form with initialized operands. */
    public static void opSliceUpdate() {
        // @start region="opSliceUpdate"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor update = Tensor.full(Shape.of(2, 2), ScalarValue.float64(7));
        // Before: x FLOAT64 [2,3] all 2; update FLOAT64 [2,2] all 7. No values have been evaluated.
        var result0 = TransformOps.sliceUpdate(x, update, new long[]{0}, new int[]{1}, new long[]{1});
        // After: FLOAT64 [2,3], each row [7,7,2]; selected region is replaced.
        var result1 = TransformOps.sliceUpdate(x, update, new SliceSpec(List.of(0L), List.of(2L), List.of(1), List.of(1L)));
        // After: FLOAT64 [2,3], each row [7,7,2]; selected region is replaced.
        var result2 = TransformOps.sliceUpdate(x, update, Shape.of(0, 1));
        // After: FLOAT64 [2,3], each row [2,7,7]; selected region is replaced.
        var result3 = x.sliceUpdate(update, new long[]{0}, new int[]{1}, new long[]{1});
        // After: FLOAT64 [2,3], each row [7,7,2]; selected region is replaced.
        var result4 = x.sliceUpdate(update, Shape.of(0, 1));
        // After: FLOAT64 [2,3], each row [2,7,7]; selected region is replaced.
        // @end region="opSliceUpdate"
    }

    /** Demonstrates every public softmax call form with initialized operands. */
    public static void opSoftmax() {
        // @start region="opSoftmax"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = NormalizationOps.softmax(x, 1);
        // After: FLOAT64 [2,3], every probability 1/3.
        var result1 = x.softmax(1);
        // After: FLOAT64 [2,3], every probability 1/3.
        // @end region="opSoftmax"
    }

    /** Demonstrates every public sort call form with initialized operands. */
    public static void opSort() {
        // @start region="opSort"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.sort(x, 1);
        // After: FLOAT64 [2,3], each row [1,2,3].
        var result1 = ReductionOps.sort(x, 1, true);
        // After: FLOAT64 [2,3], each row [3,2,1].
        var result2 = x.sort(1);
        // After: FLOAT64 [2,3], each row [1,2,3].
        var result3 = x.sort(1, true);
        // After: FLOAT64 [2,3], each row [3,2,1].
        // @end region="opSort"
    }

    /** Demonstrates every public sqrt call form with initialized operands. */
    public static void opSqrt() {
        // @start region="opSqrt"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.sqrt(x);
        // After: FLOAT64 [2,3], every element sqrt(2).
        var result1 = x.sqrt();
        // After: FLOAT64 [2,3], every element sqrt(2).
        // @end region="opSqrt"
    }

    /** Demonstrates every public squeeze call form with initialized operands. */
    public static void opSqueeze() {
        // @start region="opSqueeze"
        Tensor x = Tensor.full(Shape.of(2, 1, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,1,3] all 2. No values have been evaluated.
        var result0 = TransformOps.squeeze(x, 1);
        // After: FLOAT64 [2,3], all 2; the known singleton middle axis disappears.
        var result1 = x.squeeze(1);
        // After: FLOAT64 [2,3], all 2; the known singleton middle axis disappears.
        // @end region="opSqueeze"
    }

    /** Demonstrates every public stack call form with initialized operands. */
    public static void opStack() {
        // @start region="opStack"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor second = Tensor.full(Shape.of(2, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; second FLOAT64 [2,3] all 3. No values have been evaluated.
        var result0 = CompositionOps.stack(0, new Tensor[]{x, second});
        // After: FLOAT64 [2,2,3], leading slice 0 all 2, leading slice 1 all 3.
        var result1 = Tensor.stack(0, new Tensor[]{x, second});
        // After: FLOAT64 [2,2,3], leading slice 0 all 2, leading slice 1 all 3.
        // @end region="opStack"
    }

    /** Demonstrates every public standardDeviation call form with initialized operands. */
    public static void opStandardDeviation() {
        // @start region="opStandardDeviation"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.standardDeviation(x, new int[]{1});
        // After: FLOAT64 [2], each output sqrt(2/3); selected axes follow this overload.
        var result1 = ReductionOps.standardDeviation(x, new int[]{1}, true);
        // After: FLOAT64 [2,1], each output sqrt(2/3); selected axes follow this overload.
        var result2 = ReductionOps.standardDeviation(x, new int[]{1}, true, 1);
        // After: FLOAT64 [2,1], each output 1; selected axes follow this overload.
        var result3 = x.standardDeviation(new int[]{1});
        // After: FLOAT64 [2], each output sqrt(2/3); selected axes follow this overload.
        var result4 = x.standardDeviation(new int[]{1}, true);
        // After: FLOAT64 [2,1], each output sqrt(2/3); selected axes follow this overload.
        var result5 = x.standardDeviation(new int[]{1}, true, 1);
        // After: FLOAT64 [2,1], each output 1; selected axes follow this overload.
        // @end region="opStandardDeviation"
    }

    /** Demonstrates every public sub call form with initialized operands. */
    public static void opSub() {
        // @start region="opSub"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        Tensor right = Tensor.full(Shape.of(1, 3), ScalarValue.float64(3));
        // Before: x FLOAT64 [2,3] all 2; right FLOAT64 [1,3] all 3. No values have been evaluated.
        var result0 = ScalarOps.sub(x, ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every element -1; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result1 = ScalarOps.sub(x, 3.0);
        // After: FLOAT64 [2,3], every element -1; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result2 = BinaryOps.sub(x, right);
        // After: FLOAT64 [2,3], every element -1; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result3 = x.sub(right);
        // After: FLOAT64 [2,3], every element -1; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result4 = x.sub(ScalarValue.float64(3));
        // After: FLOAT64 [2,3], every element -1; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        var result5 = x.sub(3.0);
        // After: FLOAT64 [2,3], every element -1; tensor right broadcasts from [1,3], scalar forms use exact FLOAT64 3.
        // @end region="opSub"
    }

    /** Demonstrates every public sum call form with initialized operands. */
    public static void opSum() {
        // @start region="opSum"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.sum(x);
        // After: FLOAT64 [], each output 12; selected axes follow this overload.
        var result1 = ReductionOps.sum(x, new int[]{1});
        // After: FLOAT64 [2], each output 6; selected axes follow this overload.
        var result2 = ReductionOps.sum(x, 1, true);
        // After: FLOAT64 [2,1], each output 6; selected axes follow this overload.
        var result3 = ReductionOps.sum(x, new int[]{1}, true);
        // After: FLOAT64 [2,1], each output 6; selected axes follow this overload.
        var result4 = ReductionOps.sum(x, 1, mask);
        // After: FLOAT64 [2], each output 3; mask excludes column 2.
        var result5 = x.sum();
        // After: FLOAT64 [], each output 12; selected axes follow this overload.
        var result6 = x.sum(new int[]{1});
        // After: FLOAT64 [2], each output 6; selected axes follow this overload.
        var result7 = x.sum(1, true);
        // After: FLOAT64 [2,1], each output 6; selected axes follow this overload.
        var result8 = x.sum(new int[]{1}, true);
        // After: FLOAT64 [2,1], each output 6; selected axes follow this overload.
        var result9 = x.sum(1);
        // After: FLOAT64 [2], each output 6; selected axes follow this overload.
        var result10 = x.sum(1, mask);
        // After: FLOAT64 [2], each output 3; mask excludes column 2.
        // @end region="opSum"
    }

    /** Demonstrates every public sumToShape call form with initialized operands. */
    public static void opSumToShape() {
        // @start region="opSumToShape"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = ReductionOps.sumToShape(x, Shape.of(3));
        // After: FLOAT64 [3] = [4,4,4]; leading extent two is summed, not reshaped.
        var result1 = x.sumToShape(Shape.of(3));
        // After: FLOAT64 [3] = [4,4,4]; leading extent two is summed, not reshaped.
        // @end region="opSumToShape"
    }

    /** Demonstrates every public tanh call form with initialized operands. */
    public static void opTanh() {
        // @start region="opTanh"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = UnaryOps.tanh(x);
        // After: FLOAT64 [2,3], every element tanh(2).
        var result1 = x.tanh();
        // After: FLOAT64 [2,3], every element tanh(2).
        // @end region="opTanh"
    }

    /** Demonstrates every public tile call form with initialized operands. */
    public static void opTile() {
        // @start region="opTile"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = TransformOps.tile(x, new long[]{1, 2});
        // After: FLOAT64 [2,6], all 2; the three-column pattern repeats twice.
        var result1 = x.tile(new long[]{1, 2});
        // After: FLOAT64 [2,6], all 2; the three-column pattern repeats twice.
        // @end region="opTile"
    }

    /** Demonstrates every public topK call form with initialized operands. */
    public static void opTopK() {
        // @start region="opTopK"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.topK(x, 2, 1);
        // After: Values FLOAT64 [2,2], rows [3,2], indices INT64 [2,2], rows [2,1].
        var result1 = ReductionOps.topK(x, 2, 1, false, true);
        // After: Values FLOAT64 [2,2], rows [1,2], indices INT64 [2,2], rows [0,1].
        var result2 = x.topK(2, 1);
        // After: Values FLOAT64 [2,2], rows [3,2], indices INT64 [2,2], rows [2,1].
        var result3 = x.topK(2, 1, false, true);
        // After: Values FLOAT64 [2,2], rows [1,2], indices INT64 [2,2], rows [0,1].
        // @end region="opTopK"
    }

    /** Demonstrates every public transpose call form with initialized operands. */
    public static void opTranspose() {
        // @start region="opTranspose"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = TransformOps.transpose(x);
        // After: FLOAT64 [3,2], all 2; row and column axes swap.
        var result1 = x.transpose();
        // After: FLOAT64 [3,2], all 2; row and column axes swap.
        // @end region="opTranspose"
    }

    /** Demonstrates every public unfold call form with initialized operands. */
    public static void opUnfold() {
        // @start region="opUnfold"
        Tensor x = Tensor.full(Shape.of(4), ScalarValue.float64(2));
        // Before: x FLOAT64 [4] all 2. No values have been evaluated.
        var result0 = WindowOps.unfold(x, 0, 2, 1);
        // After: FLOAT64 [3,2], every value 2; overlapping pairs start at 0,1,2.
        var result1 = x.unfold(0, 2, 1);
        // After: FLOAT64 [3,2], every value 2; overlapping pairs start at 0,1,2.
        // @end region="opUnfold"
    }

    /** Demonstrates every public unfold2d call form with initialized operands. */
    public static void opUnfold2d() {
        // @start region="opUnfold2d"
        Tensor x = Tensor.full(Shape.of(1, 1, 3, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [1,1,3,3] all 2. No values have been evaluated.
        var result0 = WindowOps.unfold2d(x, new Window2dAttrs(2, 2, 1, 1, 0, 0, 1, 1, false));
        // After: FLOAT64 [1,4,4], every extracted coordinate 2; no padding for this geometry.
        var result1 = WindowOps.unfold2d(x, new Window2dAttrs(2, 2, 1, 1, 0, 0, 1, 1, false), ScalarValue.float64(0));
        // After: FLOAT64 [1,4,4], every extracted coordinate 2; no padding for this geometry.
        var result2 = x.unfold2d(new Window2dAttrs(2, 2, 1, 1, 0, 0, 1, 1, false));
        // After: FLOAT64 [1,4,4], every extracted coordinate 2; no padding for this geometry.
        var result3 = x.unfold2d(new Window2dAttrs(2, 2, 1, 1, 0, 0, 1, 1, false), ScalarValue.float64(0));
        // After: FLOAT64 [1,4,4], every extracted coordinate 2; no padding for this geometry.
        // @end region="opUnfold2d"
    }

    /** Demonstrates every public unfold3d call form with initialized operands. */
    public static void opUnfold3d() {
        // @start region="opUnfold3d"
        Tensor x = Tensor.full(Shape.of(1, 1, 3, 3, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [1,1,3,3,3] all 2. No values have been evaluated.
        var result0 = WindowOps.unfold3d(x, new Window3dAttrs(2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, false));
        // After: FLOAT64 [1,8,8], every extracted coordinate 2; no padding for this geometry.
        var result1 = WindowOps.unfold3d(x, new Window3dAttrs(2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, false), ScalarValue.float64(0));
        // After: FLOAT64 [1,8,8], every extracted coordinate 2; no padding for this geometry.
        var result2 = x.unfold3d(new Window3dAttrs(2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, false));
        // After: FLOAT64 [1,8,8], every extracted coordinate 2; no padding for this geometry.
        var result3 = x.unfold3d(new Window3dAttrs(2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, false), ScalarValue.float64(0));
        // After: FLOAT64 [1,8,8], every extracted coordinate 2; no padding for this geometry.
        // @end region="opUnfold3d"
    }

    /** Demonstrates every public uniform call form with initialized operands. */
    public static void opUniform() {
        // @start region="opUniform"
        GraphRngState state = GraphRngState.initial(17, 0);
        // Before: state INT64 [2] key/counter [17,0], requested FLOAT64 [2,3] sample shape. No values have been evaluated.
        var result0 = RandomOps.uniform(Shape.of(2, 3), DataType.FLOAT64, state);
        // After: FLOAT64 [2,3] samples plus INT64 [2] continuation state; uniform is unit-uniform, normal standard-normal.
        // @end region="opUniform"
    }

    /** Demonstrates every public unstack call form with initialized operands. */
    public static void opUnstack() {
        // @start region="opUnstack"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = CompositionOps.unstack(x, 0);
        // After: Two FLOAT64 [3] tensors, each [2,2,2], returned in row order.
        var result1 = x.unstack(0);
        // After: Two FLOAT64 [3] tensors, each [2,2,2], returned in row order.
        // @end region="opUnstack"
    }

    /** Demonstrates every public variance call form with initialized operands. */
    public static void opVariance() {
        // @start region="opVariance"
        Tensor x = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT64).add(ScalarValue.float64(1));
        Tensor mask = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).lessThan(Tensor.full(Shape.of(2, 3), ScalarValue.int32(2)));
        // Before: x FLOAT64 [2,3], each row [1,2,3]; mask BOOL [2,3], each row [true,true,false]. No values have been evaluated.
        var result0 = ReductionOps.variance(x, new int[]{1});
        // After: FLOAT64 [2], each output 2/3; selected axes follow this overload.
        var result1 = ReductionOps.variance(x, new int[]{1}, true);
        // After: FLOAT64 [2,1], each output 2/3; selected axes follow this overload.
        var result2 = ReductionOps.variance(x, new int[]{1}, true, 1);
        // After: FLOAT64 [2,1], each output 1; selected axes follow this overload.
        var result3 = x.variance(new int[]{1});
        // After: FLOAT64 [2], each output 2/3; selected axes follow this overload.
        var result4 = x.variance(new int[]{1}, true);
        // After: FLOAT64 [2,1], each output 2/3; selected axes follow this overload.
        var result5 = x.variance(new int[]{1}, true, 1);
        // After: FLOAT64 [2,1], each output 1; selected axes follow this overload.
        // @end region="opVariance"
    }

    /** Demonstrates every public where call form with initialized operands. */
    public static void opWhere() {
        // @start region="opWhere"
        Tensor condition = Tensor.full(Shape.of(2, 1), ScalarValue.bool(true));
        Tensor ifTrue = Tensor.full(Shape.of(1, 3), ScalarValue.float64(2));
        Tensor ifFalse = Tensor.full(Shape.of(2, 3), ScalarValue.float64(9));
        // Before: condition BOOL [2,1] all true; ifTrue FLOAT64 [1,3] all 2; ifFalse FLOAT64 [2,3] all 9. No values have been evaluated.
        var result0 = SelectionOps.where(condition, ifTrue, ifFalse);
        // After: FLOAT64 [2,3], every value 2; true condition and branches broadcast.
        var result1 = Tensor.where(condition, ifTrue, ifFalse);
        // After: FLOAT64 [2,3], every value 2; true condition and branches broadcast.
        // @end region="opWhere"
    }

    /** Demonstrates every public zerosLike call form with initialized operands. */
    public static void opZerosLike() {
        // @start region="opZerosLike"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float64(2));
        // Before: x FLOAT64 [2,3] all 2. No values have been evaluated.
        var result0 = CreationOps.zerosLike(x);
        // After: FLOAT64 [2,3], all 0; no data dependency on reference x.
        // @end region="opZerosLike"
    }

    /** Initialized examples for DataType. */
    public static void supportDataType() {
        // @start region="supportDataType"
        DataType type = DataType.FLOAT32;
        // Before: logical dtype metadata, not tensor storage.
        var category = type.category(); // FLOATING
        int width = type.bitWidth(); // 32 logical bits
        boolean floating = type.isFloating(); // true
        boolean integral = type.isIntegral(); // false
        boolean bool = type.isBoolean(); // false
        DataType defaultType = DataType.defaultFloating(); // FLOAT32
        // After: metadata queries do not allocate or convert any tensor elements.
        // @end region="supportDataType"
    }

    /** Initialized examples for DataTypePromotion. */
    public static void supportPromotion() {
        // @start region="supportPromotion"
        // Before: explicit floating/integral dtype pairs; BOOL is not numeric.
        DataType lowPair = DataTypePromotion.promoteFloating(DataType.FLOAT16, DataType.BFLOAT16);
        DataType integers = DataTypePromotion.promoteNumeric(DataType.INT32, DataType.INT64);
        // After: lowPair is FLOAT32; integers is INT64. No tensor conversion has executed.
        // @end region="supportPromotion"
    }

    /** Initialized examples for DataTypeRules. */
    public static void supportDataTypeRules() {
        // @start region="supportDataTypeRules"
        DataType numeric = DataTypeRules.requireNumeric(DataType.INT64, "tokenIds");
        DataType floating = DataTypeRules.requireFloating(DataType.FLOAT32, "activations");
        // Before/after: metadata only; returns INT64 and FLOAT32 unchanged, without casting.
        // The diagnostic strings identify the argument if a category requirement fails.
        // @end region="supportDataTypeRules"
    }

    /** Initialized examples for CastValueConversions. */
    public static void supportScalarCast() {
        // @start region="supportScalarCast"
        ScalarValue integer = ScalarValue.int32(7);
        // Before: exact INT32 scalar parameter 7, not a Tensor.
        ScalarValue floating = CastValueConversions.convert(integer, DataType.FLOAT32);
        // After: exact FLOAT32 scalar parameter 7; original scalar remains INT32.
        // @end region="supportScalarCast"
    }

    /** Initialized examples for Float16Bits. */
    public static void supportFloat16Bits() {
        // @start region="supportFloat16Bits"
        float source = 1.0f;
        // Before: Java FLOAT32 value 1, exactly representable in FLOAT16.
        short bits = Float16Bits.fromFloat(source);
        float decoded = Float16Bits.toFloat(bits);
        short doubleBits = Float16Bits.fromDouble(1.0);
        // After: raw FLOAT16 bits encode 1; decoded is Java float 1. No tensor or device storage.
        // @end region="supportFloat16Bits"
    }

    /** Initialized examples for BFloat16Bits. */
    public static void supportBFloat16Bits() {
        // @start region="supportBFloat16Bits"
        float source = 1.0f;
        // Before: Java FLOAT32 value 1, exactly representable in BFLOAT16.
        short bits = BFloat16Bits.fromFloat(source);
        float decoded = BFloat16Bits.toFloat(bits);
        // After: raw BFLOAT16 bits encode 1; decoded is Java float 1. No tensor or device storage.
        double belowMidpoint = Math.nextDown(0.998046875);
        short rounded = BFloat16Bits.fromDouble(belowMidpoint);
        // After: rounded is 0x3F7F (0.99609375). Rounding through FLOAT32 would produce 0x3F80 (1).
        // @end region="supportBFloat16Bits"
    }

    /** Initialized examples for Float8E4M3Bits. */
    public static void supportFloat8E4M3Bits() {
        // @start region="supportFloat8E4M3Bits"
        float source = 1.0f;
        // Before: Java FLOAT32 value 1, exactly representable in FLOAT8_E4M3.
        byte bits = Float8E4M3Bits.fromFloat(source);
        float decoded = Float8E4M3Bits.toFloat(bits);
        byte doubleBits = Float8E4M3Bits.fromDouble(1.0);
        // After: raw FLOAT8_E4M3 bits encode 1; decoded is Java float 1. No tensor or device storage.
        // @end region="supportFloat8E4M3Bits"
    }

    /** Initialized examples for Float8E5M2Bits. */
    public static void supportFloat8E5M2Bits() {
        // @start region="supportFloat8E5M2Bits"
        float source = 1.0f;
        // Before: Java FLOAT32 value 1, exactly representable in FLOAT8_E5M2.
        byte bits = Float8E5M2Bits.fromFloat(source);
        float decoded = Float8E5M2Bits.toFloat(bits);
        byte doubleBits = Float8E5M2Bits.fromDouble(1.0);
        // After: raw FLOAT8_E5M2 bits encode 1; decoded is Java float 1. No tensor or device storage.
        // @end region="supportFloat8E5M2Bits"
    }

    /** Initialized examples for ScalarValue. */
    public static void supportScalarValue() {
        // @start region="supportScalarValue"
        // Before: exact scalar parameters are separate from rank-zero symbolic Tensor values.
        ScalarValue zero = ScalarValue.zero(DataType.FLOAT32);
        ScalarValue one = ScalarValue.one(DataType.INT64);
        ScalarValue f64 = ScalarValue.float64(2);
        ScalarValue f32 = ScalarValue.float32(2);
        ScalarValue bf16 = ScalarValue.bfloat16(2);
        ScalarValue bf16raw = ScalarValue.bfloat16Bits(BFloat16Bits.fromFloat(2));
        ScalarValue f16 = ScalarValue.float16(2);
        ScalarValue f16raw = ScalarValue.float16Bits(Float16Bits.fromFloat(2));
        ScalarValue e4 = ScalarValue.float8E4m3(2);
        ScalarValue e4raw = ScalarValue.float8E4m3Bits(Float8E4M3Bits.fromFloat(2));
        ScalarValue e5 = ScalarValue.float8E5m2(2);
        ScalarValue e5raw = ScalarValue.float8E5m2Bits(Float8E5M2Bits.fromFloat(2));
        ScalarValue i32 = ScalarValue.int32(2);
        ScalarValue i64 = ScalarValue.int64(2);
        ScalarValue truth = ScalarValue.bool(true);
        var type = f32.dataType(); // FLOAT32
        var a = f64.float64Value(); // double 2
        var b = f32.float32Value(); // float 2
        var c = bf16.bfloat16Bits(); // raw representation of BFLOAT16 2
        var d = f16.float16Bits(); // raw representation of FLOAT16 2
        var e = e4.float8E4m3Bits(); // raw representation of FLOAT8_E4M3 2
        var f = e5.float8E5m2Bits(); // raw representation of FLOAT8_E5M2 2
        var g = i32.int32Value(); // int 2
        var h = i64.int64Value(); // long 2
        var i = truth.booleanValue(); // true
        boolean same = f32.equals(ScalarValue.float32(2)); // true
        int hash = f32.hashCode();
        String diagnostic = f32.toString();
        // After: every typed factory/inspector preserves its own dtype; none implicitly reads another dtype.
        // @end region="supportScalarValue"
    }

    /** Initialized examples for Shape. */
    public static void supportShape() {
        // @start region="supportShape"
        Shape scalar = Shape.scalar();
        Shape matrix = Shape.of(2, 3);
        Shape symbolic = Shape.ofDimensions(new DynamicDimension("B"), new StaticDimension(3));
        // Before: scalar [], static matrix [2,3], symbolic [B,3]; these contain no element values.
        int rank = matrix.rank(); // 2
        var dimensions = matrix.dimensions(); // immutable [2,3]
        Dimension last = matrix.dimension(-1); // static extent 3
        int axis = matrix.normalizeAxis(-1); // 1
        boolean known = matrix.isFullyStatic(); // true
        var maybeCount = matrix.knownElementCount(); // present 6
        long count = matrix.elementCount(); // 6
        long[] sizes = matrix.toLongArray(); // [2,3]
        boolean same = matrix.equals(Shape.of(2, 3)); // true
        int hash = matrix.hashCode();
        String diagnostic = matrix.toString();
        // After: scalar count is one, matrix count six, symbolic count remains unresolved.
        // @end region="supportShape"
    }

    /** Initialized examples for Dimension StaticDimension DynamicDimension. */
    public static void supportDimensions() {
        // @start region="supportDimensions"
        StaticDimension fixed = new StaticDimension(3);
        DynamicDimension batch = new DynamicDimension(" B ");
        // Before: fixed extent 3 and symbolic name with surrounding spaces.
        long size = fixed.size(); // 3
        String symbol = batch.symbol(); // "B", stripped
        boolean isStatic = fixed.isStatic(); // true
        boolean isDynamic = batch.isDynamic(); // true
        var staticSize = fixed.staticSize(); // present 3
        var absentSize = batch.staticSize(); // empty
        var named = batch.dynamicSymbol(); // present "B"
        var unnamed = fixed.dynamicSymbol(); // empty
        // After: metadata describes [B,3]; B is an identity, not a bound runtime integer.
        // @end region="supportDimensions"
    }

    /** Initialized examples for DimensionExpressions DimensionExpression ExpressionDimension. */
    public static void supportDimensionExpressions() {
        // @start region="supportDimensionExpressions"
        DynamicDimension batch = new DynamicDimension("B");
        Dimension sum = DimensionExpressions.add(batch, new StaticDimension(2));
        Dimension offset = DimensionExpressions.addConstant(batch, 2);
        Dimension scaled = DimensionExpressions.multiply(batch, 3L);
        Dimension product = DimensionExpressions.multiply(batch, batch);
        Dimension floor = DimensionExpressions.floorDivide(batch, 2);
        Dimension ceiling = DimensionExpressions.ceilingDivide(batch, 2);
        Dimension unknown = DimensionExpressions.unknown(0, java.util.Optional.of(batch));
        // Before: B is unresolved; expressions are metadata, not tensor values.
        ExpressionDimension expression = (ExpressionDimension) sum;
        var linear = (DimensionExpression.LinearCombination) expression.expression();
        var coefficients = linear.coefficients(); // {B:1}
        long constant = linear.offset(); // 2
        var factors = (DimensionExpression.Product) ((ExpressionDimension) product).expression();
        var powers = factors.factors(); // {B:2}
        long coefficient = factors.coefficient(); // 1
        var floorExpression = (DimensionExpression.FloorDivision) ((ExpressionDimension) floor).expression();
        var ceilingExpression = (DimensionExpression.CeilingDivision) ((ExpressionDimension) ceiling).expression();
        var dividend = floorExpression.dividend(); // B
        long divisor = floorExpression.divisor(); // 2
        var ceilDividend = ceilingExpression.dividend(); // B
        long ceilDivisor = ceilingExpression.divisor(); // 2
        var bounds = (DimensionExpression.Unknown) ((ExpressionDimension) unknown).expression();
        long minimum = bounds.minimum(); // 0
        var maximum = bounds.maximum(); // present B
        boolean same = expression.equals(offset); // structural equality for exact B+2
        int hash = expression.hashCode();
        String diagnostic = expression.toString();
        // After: B+2, 3*B, B*B, floor(B/2), ceil(B/2), and independent constrained unknown 0..B remain unresolved.
        // @end region="supportDimensionExpressions"
    }

    /** Initialized examples for ShapeBroadcast. */
    public static void supportBroadcast() {
        // @start region="supportBroadcast"
        Shape left = Shape.of(2, 1, 3);
        Shape right = Shape.of(4, 3);
        // Before: aligned extents [2,1,3] and [1,4,3]; no tensor values are involved.
        Shape output = ShapeBroadcast.broadcast(left, right);
        // After: [2,4,3]; this is metadata inference, not an allocation or a data copy.
        // @end region="supportBroadcast"
    }

    /** Initialized examples for ShapeReduction. */
    public static void supportShapeReduction() {
        // @start region="supportShapeReduction"
        Shape input = Shape.of(2, 3, 4);
        // Before: shape [2,3,4], raw reduction axes -1 and 0.
        var axes = ShapeReduction.normalizeAxes(input, -1, 0);
        Shape removed = ShapeReduction.reduce(input, axes, false);
        Shape retained = ShapeReduction.reduce(input, axes, true);
        // After: normalized axes [2,0], removed [3], retained [1,3,1]; no tensor elements evaluated.
        // @end region="supportShapeReduction"
    }

    /** Initialized examples for ShapeTransforms. */
    public static void supportShapeTransforms() {
        // @start region="supportShapeTransforms"
        Shape input = Shape.of(2, 1, 3);
        // Before: logical [2,1,3], six elements; helper calls never allocate tensor storage.
        int append = ShapeTransforms.normalizeInsertionAxis(input, -1); // 3
        Shape inserted = ShapeTransforms.expandDims(input, -1); // [2,1,3,1]
        Shape squeezed = ShapeTransforms.squeeze(input, 1); // [2,3]
        Shape inferred = ShapeTransforms.resolveReshape(input, 3, -1); // [3,2]
        Shape reshaped = ShapeTransforms.reshape(input, Shape.of(3, 2)); // [3,2]
        Shape expanded = ShapeTransforms.expand(input, Shape.of(2, 4, 3)); // [2,4,3]
        Shape reduced = ShapeTransforms.sumToShape(Shape.of(2, 4, 3), Shape.of(1, 3));
        // After: reduced [1,3]; leading axes collapse and aligned target singleton extent stays one.
        // @end region="supportShapeTransforms"
    }

    /** Initialized examples for Autocast. */
    public static void supportAutocast() {
        // @start region="supportAutocast"
        Tensor x = Tensor.full(Shape.of(1, 1), ScalarValue.float32(2));
        // Before: FLOAT32 [1,1] = [[2]], no autocast scope.
        Tensor low = Autocast.to(DataType.FLOAT16).call(() -> x.matmul(x));
        Tensor full = Autocast.disabled().call(() -> x.matmul(x));
        Autocast.to(DataType.BFLOAT16).run(() -> {
            boolean enabled = Autocast.isEnabled(); // true
            var current = Autocast.currentType(); // present BFLOAT16
            Tensor scoped = x.matmul(x); // BFLOAT16 [1,1], mathematical value 4
        });
        // After: low is FLOAT16 [1,1] = [[4]], full FLOAT32 [1,1] = [[4]]; scope does not mutate x.
        // @end region="supportAutocast"
    }

    /** Initialized examples for AutocastRules. */
    public static void supportAutocastRules() {
        // @start region="supportAutocastRules"
        Tensor x = Tensor.full(Shape.of(1, 1), ScalarValue.float32(2));
        Tensor lowInput = x.cast(DataType.FLOAT16);
        // Before: x FLOAT32 [1,1], lowInput FLOAT16 [1,1], both mathematical value 2.
        Autocast.to(DataType.FLOAT16).run(() -> {
            var low = AutocastRules.lowPrecision(List.of(x)); // FLOAT16 operand
            var full = AutocastRules.fullPrecision(List.of(lowInput)); // FLOAT32 operand
            DataType compute = AutocastRules.computeType(DataType.FLOAT32); // FLOAT16
            var producer = AutocastRules.produce(new LinearOperation.Matmul(), List.of(x, x));
            // After: producer.output(0) FLOAT16 [1,1], mathematical value 4.
        });
        // After scope: x remains FLOAT32, and no tensor values have been numerically evaluated.
        // @end region="supportAutocastRules"
    }

    /** Initialized examples for TensorInitializer. */
    public static void supportInitializer() {
        // @start region="supportInitializer"
        TensorInitializer initializer = (shape, type, seed) ->
                GraphRngState.initial(seed, 0).normal(shape, type).output();
        // Before: shape [2,3], requested FLOAT32, explicit seed 17.
        Tensor result = initializer.initialize(Shape.of(2, 3), DataType.FLOAT32, 17);
        // After: symbolic FLOAT32 [2,3] standard-normal samples from the explicit graph RNG; no host sampling.
        // @end region="supportInitializer"
    }

    /** Initialized examples for MetricValue. */
    public static void supportMetric() {
        // @start region="supportMetric"
        Tensor values = Tensor.full(Shape.of(2), ScalarValue.float32(2));
        Tensor mask = Tensor.iota(Shape.of(2), 0, DataType.INT32).lessThan(Tensor.full(Shape.of(2), ScalarValue.int32(1)));
        // Before: values FLOAT32 [2] = [2,2], mask BOOL [2] = [true,false].
        MetricValue all = MetricValue.mean(values);
        MetricValue selected = MetricValue.mean(values, mask);
        MetricValue copied = new MetricValue(selected.total(), selected.count());
        Tensor total = all.total(); // FLOAT32 [] = 4
        Tensor count = all.count(); // INT64 [] = 2
        // After: selected/copy total FLOAT32 [] 2 and count INT64 [] 1; averages are computed by consumers.
        // @end region="supportMetric"
    }

    /** Initialized examples for TensorDescriptor TensorProducer TensorProvenance TensorExpressions StructuredScopes. */
    public static void supportProducer() {
        // @start region="supportProducer"
        TensorDescriptor descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        Tensor input = Tensor.input(descriptor);
        Operation operation = new Operation.Full(Shape.of(2), ScalarValue.float32(2));
        TensorProducer producer = new TensorProducer(operation, List.of());
        Tensor constant = producer.output(0);
        // Before: input is unbound FLOAT32 [2]; constant is symbolic FLOAT32 [2] = [2,2].
        var dtype = descriptor.dataType(); // FLOAT32
        var shape = descriptor.shape(); // [2]
        var storedOperation = producer.operation(); // same Full operation
        var dependencies = producer.inputs(); // empty
        var descriptors = producer.outputDescriptors(); // one FLOAT32 [2]
        var outputs = producer.outputs(); // one canonical Tensor
        TensorProvenance provenance = new TensorProvenance(producer, 0);
        var owner = provenance.producer(); // same producer
        int port = provenance.outputIndex(); // 0
        Tensor square = input.mul(input);
        var replayed = TensorExpressions.substitute(List.of(square), Map.of(input, constant));
        StructuredScopes.validate(replayed);
        // After: replayed first output FLOAT32 [2] = [4,4], original input remains unbound.
        var local = TensorExpressions.isolate(List.of(square, constant));
        if (local.getFirst() != square || local.getLast() == constant)
            throw new AssertionError("Expected the original input square and a body-local constant");
        // @end region="supportProducer"
    }

    /** Initialized examples for Gradients. */
    public static void supportGradients() {
        // @start region="supportGradients"
        Tensor x = Tensor.scalar(ScalarValue.float32(3));
        Tensor loss = x.mul(x);
        // Before: x FLOAT32 [] 3; symbolic loss FLOAT32 [] 9.
        Gradients built = loss.backward();
        Tensor derivative = built.get(x); // FLOAT32 [] 6
        Tensor root = built.output(); // same loss
        var derivatives = built.asMap(); // identity-keyed derivative graph, including root seed
        var existingRecipes = built.primalBindings();
        Gradients copied = new Gradients(root, derivatives);
        Gradients.PrimalBinding recipe = new Gradients.PrimalBinding(List.of(loss), List.of(x.mul(x)), List.of(x));
        Gradients replayable = new Gradients(root, derivatives, List.of(recipe));
        var originals = recipe.originals(); // public loss identity
        var replacements = recipe.replacements(); // descriptor-identical private loss expression
        var shared = recipe.shared(); // common x dependency
        // After: all gradient containers preserve symbolic d(loss)/dx = 6 and do not run a backend.
        // @end region="supportGradients"
    }

    /** Initialized examples for FunctionBody. */
    public static void supportFunctionBody() {
        // @start region="supportFunctionBody"
        Tensor formal = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Tensor output = formal.mul(ScalarValue.float32(2));
        // Before: one unbound FLOAT32 [2] formal; output means elementwise twice the supplied input.
        FunctionBody body = new FunctionBody(List.of(formal), List.of(output));
        Tensor replayFormal = Tensor.input(DataType.FLOAT32, Shape.of(2));
        FunctionBody replay = FunctionBody.recomputing(List.of(replayFormal), List.of(replayFormal.mul(ScalarValue.float32(2))));
        var formals = body.formals(); // one positional leaf
        var outputs = body.outputs(); // one symbolic FLOAT32 [2]
        var retained = body.retainedValues();
        var producers = body.producers();
        var inputTypes = body.inputDescriptors(); // [FLOAT32 [2]]
        var outputTypes = body.outputDescriptors(); // [FLOAT32 [2]]
        if (!inputTypes.equals(outputTypes) || !replay.retainedValues().isEmpty()) {
            throw new AssertionError("Closed-body descriptors or recomputation policy changed");
        }
        // After: body/replay describe the same closed function; replay selects recomputation, not a host callback.
        // @end region="supportFunctionBody"
    }

    /** Initialized examples for GraphRngState RandomResult DropoutResult. */
    public static void supportRngResults() {
        // @start region="supportRngResults"
        GraphRngState state = GraphRngState.initial(17, 0);
        GraphRngState wrapped = GraphRngState.fromTensor(state.tensor());
        Tensor input = Tensor.full(Shape.of(2), ScalarValue.float32(4));
        // Before: exact INT64 [2] key/counter [17,0], FLOAT32 [2] input [4,4].
        RandomResult uniform = wrapped.uniform(Shape.of(2), DataType.FLOAT32);
        RandomResult normal = uniform.nextState().normal(Shape.of(2), DataType.FLOAT32);
        DropoutResult dropout = normal.nextState().dropout(input, 0.0);
        RandomResult copiedSample = new RandomResult(uniform.output(), uniform.nextState());
        DropoutResult copiedDropout = new DropoutResult(dropout.output(), dropout.nextState());
        Tensor sampled = copiedSample.output(); // symbolic FLOAT32 [2] unit-uniform values
        GraphRngState afterSample = copiedSample.nextState();
        Tensor kept = copiedDropout.output(); // FLOAT32 [2] = [4,4]
        GraphRngState afterDropout = copiedDropout.nextState();
        // After: state is not mutated; uniform consumes two, normal two, dropout two counter positions.
        // @end region="supportRngResults"
    }

    /** Initialized examples for TopKResult. */
    public static void supportTopKResult() {
        // @start region="supportTopKResult"
        Tensor input = Tensor.iota(Shape.of(3), 0, DataType.INT32).cast(DataType.FLOAT32);
        // Before: FLOAT32 [3] = [0,1,2].
        TopKResult selected = input.topK(2, 0);
        TopKResult copied = new TopKResult(selected.values(), selected.indices());
        Tensor values = copied.values(); // FLOAT32 [2] = [2,1]
        Tensor indices = copied.indices(); // INT64 [2] = [2,1]
        // After: values and source-index positions remain separate symbolic result ports.
        // @end region="supportTopKResult"
    }

    /** Initialized examples for ScaledDotProductAttentionResult. */
    public static void supportAttentionResult() {
        // @start region="supportAttentionResult"
        Tensor query = Tensor.full(Shape.of(1, 2), ScalarValue.float32(1));
        Tensor key = Tensor.full(Shape.of(3, 2), ScalarValue.float32(1));
        Tensor value = Tensor.full(Shape.of(3, 4), ScalarValue.float32(2));
        // Before: FLOAT32 Q[1,2], K[3,2] all 1, V[3,4] all 2.
        var computed = query.scaledDotProductAttentionWithWeights(key, value);
        var copied = new ScaledDotProductAttentionResult(computed.output(), computed.weights());
        Tensor output = copied.output(); // FLOAT32 [1,4], all 2
        Tensor weights = copied.weights(); // FLOAT32 [1,3], all 1/3
        // After: both outputs refer to the same attention probability calculation.
        // @end region="supportAttentionResult"
    }

    /** Initialized examples for BatchNormTrainingResult. */
    public static void supportBatchNormResult() {
        // @start region="supportBatchNormResult"
        Tensor input = Tensor.full(Shape.of(2, 1), ScalarValue.float32(2));
        Tensor scale = Tensor.full(Shape.of(1), ScalarValue.float32(1));
        Tensor bias = Tensor.full(Shape.of(1), ScalarValue.float32(0));
        Tensor mean = Tensor.full(Shape.of(1), ScalarValue.float32(0));
        Tensor variance = Tensor.full(Shape.of(1), ScalarValue.float32(1));
        // Before: FLOAT32 input [2,1] = [[2],[2]], running mean [0], variance [1].
        var computed = input.batchNormTraining(1, scale, bias, mean, variance, ScalarValue.float32(0.5f), ScalarValue.float32(1));
        var copied = new BatchNormTrainingResult(computed.output(), computed.nextRunningMean(), computed.nextRunningVariance());
        Tensor output = copied.output(); // FLOAT32 [2,1] = [[0],[0]]
        Tensor nextMean = copied.nextRunningMean(); // FLOAT32 [1] = [1]
        Tensor nextVariance = copied.nextRunningVariance(); // FLOAT32 [1] = [0.5]
        // After: old running statistics are unchanged; the returned tensors describe explicit updates.
        // @end region="supportBatchNormResult"
    }

    /** Initialized examples for If. */
    public static void supportIf() {
        // @start region="supportIf"
        Tensor trueFormal = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor falseFormal = Tensor.input(DataType.FLOAT32, Shape.scalar());
        FunctionBody positive = new FunctionBody(List.of(trueFormal), List.of(trueFormal.mul(ScalarValue.float32(2))));
        FunctionBody negative = new FunctionBody(List.of(falseFormal), List.of(falseFormal.neg()));
        Tensor predicate = Tensor.scalar(ScalarValue.bool(true));
        Tensor operand = Tensor.scalar(ScalarValue.float32(3));
        // Before: BOOL [] true and FLOAT32 [] 3; both branch signatures are FLOAT32 [] -> FLOAT32 [].
        var result = If.apply(predicate, List.of(operand), positive, negative);
        StructuredScopes.validate(result); // Each branch owns distinct formal leaves.
        // After: one FLOAT32 [] output 6 from the selected true branch; no elementwise broadcast is involved.
        // @end region="supportIf"
    }

    /** Initialized examples for While. */
    public static void supportWhile() {
        // @start region="supportWhile"
        Tensor conditionFormal = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor bodyFormal = Tensor.input(DataType.FLOAT32, Shape.scalar());
        FunctionBody condition = new FunctionBody(List.of(conditionFormal), List.of(conditionFormal.lessThan(Tensor.scalar(ScalarValue.float32(2)))));
        FunctionBody body = new FunctionBody(List.of(bodyFormal), List.of(bodyFormal.add(ScalarValue.float32(1))));
        Tensor initial = Tensor.scalar(ScalarValue.float32(0));
        // Before: FLOAT32 [] carry zero, condition carry<2, update carry+1, no invariants.
        var explicitInvariants = While.apply(List.of(initial), List.of(), condition, body);
        var convenience = While.apply(List.of(initial), condition, body);
        StructuredScopes.validate(explicitInvariants);
        StructuredScopes.validate(convenience);
        // After: both forms describe FLOAT32 [] 2 after two iterations; no host loop is executed.
        // @end region="supportWhile"
    }

    /** Initialized examples for Scan ScanBody ScanResult. */
    public static void supportScan() {
        // @start region="supportScan"
        Tensor carry = Tensor.input(DataType.FLOAT32, Shape.of(1));
        Tensor step = Tensor.input(DataType.FLOAT32, Shape.of(1));
        Tensor next = carry.add(step);
        ScanBody body = new ScanBody(List.of(carry), List.of(step), List.of(), List.of(next), List.of(next));
        ScanActivity activity = new ScanActivity(1, List.of(true), List.of(List.of(0)), false, Map.of(), Map.of(), Map.of());
        Tensor trackedCarry = Tensor.input(DataType.FLOAT32, Shape.of(1));
        Tensor trackedStep = Tensor.input(DataType.FLOAT32, Shape.of(1));
        Tensor trackedNext = trackedCarry.add(trackedStep);
        ScanBody tracked = new ScanBody(List.of(trackedCarry), List.of(trackedStep), List.of(), List.of(trackedNext), List.of(trackedNext), activity);
        var carryFormals = body.carry();
        var steps = body.step();
        var invariants = body.invariants();
        var nextCarry = body.nextCarry();
        var emissions = body.emissions();
        var retained = body.retainedValues();
        var producers = body.producers();
        var presence = tracked.activity();
        var formals = body.formals();
        var identities = ScanBody.<Tensor>identitySet();
        identities.add(carry);
        ScanBody.requireShape(Shape.ofDimensions(new DynamicDimension("B"), new StaticDimension(2)), new DynamicDimension("B"));
        Tensor initial = Tensor.full(Shape.of(1), ScalarValue.float32(0));
        Tensor sequence = Tensor.full(Shape.of(3, 1), ScalarValue.float32(2));
        Tensor lengths = Tensor.full(Shape.of(1), ScalarValue.int64(2));
        // Before: initial FLOAT32 [1] zero; sequence FLOAT32 [3,1] all 2; valid prefix length INT64 [1] two.
        ScanResult all = Scan.apply(List.of(initial), List.of(sequence), List.of(), body, false);
        ScanResult masked = Scan.apply(List.of(initial), List.of(sequence), List.of(), lengths, 1, List.of(java.util.OptionalInt.of(0)), body, false);
        ScanResult copied = new ScanResult(masked.finalCarry(), masked.outputs(), masked.residuals());
        var terminal = copied.finalCarry(); // FLOAT32 [1] = [4]
        var history = copied.outputs(); // FLOAT32 [3,1] = [[2],[4],[0]]
        var residuals = copied.residuals(); // saved symbolic histories, not new public emissions
        Scan.ValueSemantics semantics = new Scan.ValueSemantics(java.util.OptionalInt.of(0), false, List.of(0));
        var rowAxis = semantics.rowAxis();
        boolean isTerminal = semantics.terminal();
        var contributors = semantics.directInputs();
        // After: all-valid final carry is [6]; masked final carry [4] preserves the last valid row state.
        // @end region="supportScan"
    }

    /** Initialized examples for RecurrentScan RecurrentScanResult LstmRecurrentScanResult. */
    public static void supportRecurrentResults() {
        // @start region="supportRecurrentResults"
        Tensor input = Tensor.full(Shape.of(2, 1, 1), ScalarValue.float32(0));
        Tensor lengths = Tensor.full(Shape.of(1), ScalarValue.int64(2));
        Tensor hidden = Tensor.full(Shape.of(1, 1), ScalarValue.float32(0));
        Tensor cell = Tensor.full(Shape.of(1, 1), ScalarValue.float32(0));
        Tensor rnnWeight = Tensor.full(Shape.of(1, 1), ScalarValue.float32(0));
        Tensor gruWeight = Tensor.full(Shape.of(3, 1), ScalarValue.float32(0));
        Tensor lstmWeight = Tensor.full(Shape.of(4, 1), ScalarValue.float32(0));
        // Before: FLOAT32 [T=2,B=1,F=1] zero sequence, zero hidden/cell, zero packed gate weights.
        var rnn = RecurrentScan.rnn(input, lengths, hidden, rnnWeight, rnnWeight, RecurrentDirection.FORWARD);
        var gru = RecurrentScan.gru(input, lengths, hidden, gruWeight, gruWeight, RecurrentDirection.FORWARD);
        var lstm = RecurrentScan.lstm(input, lengths, hidden, cell, lstmWeight, lstmWeight, RecurrentDirection.FORWARD);
        var rnnCopy = new RecurrentScanResult(rnn.outputs(), rnn.finalHidden());
        var lstmCopy = new LstmRecurrentScanResult(lstm.outputs(), lstm.finalHidden(), lstm.finalCell());
        Tensor outputs = rnnCopy.outputs(); // FLOAT32 [2,1,1], all zero
        Tensor finalHidden = rnnCopy.finalHidden(); // FLOAT32 [1,1], zero
        Tensor lstmOutputs = lstmCopy.outputs();
        Tensor lstmHidden = lstmCopy.finalHidden();
        Tensor finalCell = lstmCopy.finalCell(); // FLOAT32 [1,1], zero
        // After: RNN, GRU and LSTM outputs/states are all zero; result records do not own mutable state.
        // @end region="supportRecurrentResults"
    }

    /**
     * Runs numerical CPU examples and compares independent expected forward/gradient values.
     * Owns and closes its runtime; failures are assertion errors, never silent skips.
     */
    public static void verify() {
        // Construct every canonical call form before the representative real CPU assertions.
        opIfOpsApply();
        opScanOpsApply();
        opWhileOpsApply();
        opAbs();
        opAdd();
        opAddSlice();
        opAll();
        opAny();
        opArgMax();
        opArgMin();
        opArgsort();
        opAveragePool1d();
        opAveragePool2d();
        opAveragePool3d();
        opBackward();
        opBatchNormInference();
        opBatchNormTraining();
        opCast();
        opCategoricalCrossEntropyWithLogits();
        opCeil();
        opClamp();
        opClampMax();
        opClampMin();
        opConcat();
        opContiguous();
        opConv1d();
        opConv2d();
        opConv3d();
        opCos();
        opCropToShape();
        opCumProd();
        opCumSum();
        opDescriptor();
        opDiv();
        opDropout();
        opDropoutProducer();
        opEmbedding();
        opEqualTo();
        opErf();
        opExp();
        opExpand();
        opExpandDims();
        opExpm1();
        opFlip();
        opFloor();
        opFold2d();
        opFold3d();
        opFoldAxis();
        opFull();
        opGather();
        opGatherElements();
        opGatherNd();
        opGelu();
        opGeluTanhApproximation();
        opGreaterOrEqual();
        opGreaterThan();
        opGru();
        opInitialState();
        opInitialized();
        opInput();
        opIota();
        opIsFinite();
        opIsInf();
        opIsNaN();
        opL1Norm();
        opL2Norm();
        opLayerNorm();
        opLessOrEqual();
        opLessThan();
        opLinear();
        opLog();
        opLog1p();
        opLogSoftmax();
        opLogSumExp();
        opLogicalAnd();
        opLogicalNot();
        opLogicalOr();
        opLstm();
        opMatmul();
        opMax();
        opMaxPool1d();
        opMaxPool2d();
        opMaxPool3d();
        opMaximum();
        opMean();
        opMeanSquaredError();
        opMin();
        opMinimum();
        opMul();
        opNeg();
        opNormal();
        opNotEqualTo();
        opOneHot();
        opOnesLike();
        opPad();
        opPermute();
        opPow();
        opProd();
        opProvenance();
        opReciprocal();
        opRelu();
        opReshape();
        opRmsNorm();
        opRnn();
        opRsqrt();
        opScalar();
        opScaledDotProductAttention();
        opScaledDotProductAttentionWithWeights();
        opWeightedValuesSkippingZeros();
        opScatterAdd();
        opScatterElements();
        opScatterNd();
        opSelect();
        opSigmoid();
        opSign();
        opSilu();
        opSin();
        opSlice();
        opSliceAxis();
        opSliceByLength();
        opSliceUpdate();
        opSoftmax();
        opSort();
        opSqrt();
        opSqueeze();
        opStack();
        opStandardDeviation();
        opSub();
        opSum();
        opSumToShape();
        opTanh();
        opTile();
        opTopK();
        opTranspose();
        opUnfold();
        opUnfold2d();
        opUnfold3d();
        opUniform();
        opUnstack();
        opVariance();
        opWhere();
        opZerosLike();
        supportDataType();
        supportPromotion();
        supportDataTypeRules();
        supportScalarCast();
        supportFloat16Bits();
        supportBFloat16Bits();
        supportFloat8E4M3Bits();
        supportFloat8E5M2Bits();
        supportScalarValue();
        supportShape();
        supportDimensions();
        supportDimensionExpressions();
        supportBroadcast();
        supportShapeReduction();
        supportShapeTransforms();
        supportAutocast();
        supportAutocastRules();
        supportInitializer();
        supportMetric();
        supportProducer();
        supportGradients();
        supportFunctionBody();
        supportRngResults();
        supportTopKResult();
        supportAttentionResult();
        supportBatchNormResult();
        supportIf();
        supportWhile();
        supportScan();
        supportRecurrentResults();
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            expect(execution.compute(lazyConstants(), Map.of()), Shape.of(2, 3), 5, 5, 5, 5, 5, 5);
            expect(execution.compute(sumKeepDimensions(), Map.of()), Shape.of(2, 1), 6, 6);
            expect(execution.compute(shapeAndCasting(), Map.of()), Shape.of(3, 2), 0, 1, 2, 0, 1, 2);
            expect(execution.compute(elementwise(), Map.of()), Shape.of(2, 3), 1, 1, 1, 1, 1, 1);
            expect(execution.compute(indexing(), Map.of()), Shape.of(2, 2), 1, 1, 1, 1);
            expect(execution.compute(linearAlgebra(), Map.of()), Shape.of(2, 4), 18, 18, 18, 18, 18, 18, 18, 18);
            expect(execution.compute(normalization(), Map.of()), Shape.of(2, 3),
                    1f / 3, 1f / 3, 1f / 3, 1f / 3, 1f / 3, 1f / 3);
            expect(execution.compute(randomState(), Map.of()), Shape.of(2), 4, 4);
            expect(execution.compute(structuredControl(), Map.of()), Shape.scalar(), 6);

            Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
            Tensor bias = Tensor.input(DataType.FLOAT32, Shape.of(3));
            Tensor centered = x.add(bias);
            Tensor loss = centered.mul(centered).sum();
            var result = execution.backward(loss, List.of(x, bias), Map.of(
                    x, HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6),
                    bias, HostValue.floats(Shape.of(3), 1, -1, 0)));
            // z=[[2,1,3],[5,4,6]]; loss=4+1+9+25+16+36=91.
            // dL/dx=2*z; dL/db is the sum of the two broadcast rows.
            expect(result.objective(), Shape.scalar(), 91);
            expect(result.gradients().get(0), Shape.of(2, 3), 4, 2, 6, 10, 8, 12);
            expect(result.gradients().get(1), Shape.of(3), 14, 10, 18);

            Tensor table = Tensor.input(DataType.FLOAT32, Shape.of(3, 2));
            Tensor ids = Tensor.full(Shape.of(2), ScalarValue.int32(1));
            var lookup = execution.backward(table.embedding(ids).sum(), List.of(table), Map.of(
                    table, HostValue.floats(Shape.of(3, 2), 1, 2, 3, 4, 5, 6)));
            expect(lookup.objective(), Shape.scalar(), 14);
            expect(lookup.gradients().getFirst(), Shape.of(3, 2), 0, 0, 2, 2, 0, 0);
        }
    }

    private static void expect(HostValue actual, Shape shape, float... expected) {
        if (!actual.descriptor().shape().equals(shape) || actual.descriptor().dataType() != DataType.FLOAT32) {
            throw new AssertionError("Unexpected descriptor: " + actual.descriptor());
        }
        float[] values = actual.toFloatArray();
        if (values.length != expected.length) throw new AssertionError("Unexpected element count");
        for (int i = 0; i < values.length; i++) {
            if (!Float.isFinite(values[i]) || Math.abs(values[i] - expected[i]) > 1e-5f) {
                throw new AssertionError("Element " + i + ": expected " + expected[i] + ", got " + values[i]);
            }
        }
    }
}
