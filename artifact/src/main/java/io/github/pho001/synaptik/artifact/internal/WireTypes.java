package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.GraphAnnotations;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.TrainingProgram;
import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.graph.capture.*;
import io.github.pho001.synaptik.graph.ir.*;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps;
import io.github.pho001.synaptik.tensor.shape.*;
import io.github.pho001.synaptik.training.*;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import java.lang.reflect.*;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.*;

/** Closed wire vocabulary. IDs are permanent: append entries, never renumber or reuse an ID. */
final class WireTypes {
    static final int STRUCTURED_GRAPH_ID = 880;
    static final int STATEFUL_TRAINING_ID = 903;
    static final int VALUE_STEP_ID = 907;
    static final int STORED_INPUT_ID = 908;
    static final int RUNTIME_GRID_SAMPLE_ID = 914;
    static final int RUNTIME_GRID_SAMPLE_VJP_ID = 917;
    static final int FOURIER_ID = 918;
    static final Map<Integer, Entry> BY_ID = new HashMap<>();
    static final Map<Class<?>, Entry> BY_CLASS = new HashMap<>();

    // Freeze prior layouts independently of the current record definitions.
    private record V1Model(StatefulGraph inference, Optional<TrainingProgram> training,
                           Map<Dimension, Long> dimensions) {}
    private record V4Model(StatefulGraph inference, Optional<TrainingProgram> training,
                           Map<Dimension, Long> dimensions, Optional<EvaluationProgram> evaluation) {}
    private record V5Model(StatefulGraph inference, Optional<TrainingProgram> training,
                           Map<Dimension, Long> dimensions, Optional<EvaluationProgram> evaluation,
                           Optional<ModelStructure> structure) {}
    private record V6Model(StatefulGraph inference, Optional<TrainingProgram> training,
                           Map<Dimension, Long> dimensions, Optional<EvaluationProgram> evaluation,
                           Optional<ModelStructure> structure, Optional<ModelProgram.PortNames> portNames) {}
    private record V7Model(StatefulGraph inference, Optional<TrainingProgram> training,
                           Map<Dimension, Long> dimensions, Optional<EvaluationProgram> evaluation,
                           Optional<ModelStructure> structure, Optional<ModelProgram.PortNames> portNames,
                           Optional<ModelMetadata> metadata) {}
    private record V8Model(StatefulGraph inference, Optional<TrainingProgram> training,
                           Map<Dimension, Long> dimensions, Optional<EvaluationProgram> evaluation,
                           Optional<ModelStructure> structure, Optional<ModelProgram.PortNames> portNames,
                           Optional<ModelMetadata> metadata, List<ModelProgram.InputDefault> inputDefaults) {}
    private record V9Model(StatefulGraph inference, Optional<TrainingProgram> training,
                           Map<Dimension, Long> dimensions, Optional<EvaluationProgram> evaluation,
                           Optional<ModelStructure> structure, Optional<ModelProgram.PortNames> portNames,
                           Optional<ModelMetadata> metadata, List<ModelProgram.InputDefault> inputDefaults,
                           Optional<GraphAnnotations> annotations) {}
    private record V10Model(Optional<StatefulGraph> tensorInference, Optional<TrainingProgram> training,
                            Map<Dimension, Long> dimensions, Optional<EvaluationProgram> evaluation,
                            Optional<ModelStructure> structure, Optional<ModelProgram.PortNames> portNames,
                            Optional<ModelMetadata> metadata, List<ModelProgram.InputDefault> inputDefaults,
                            Optional<GraphAnnotations> annotations, Optional<StructuredGraph> structuredInference) {}
    private record V11Algorithm(String name, Optional<StatefulTraining.Step> initialization,
                                Optional<StatefulTraining.Step> update) {}
    private record V12StatefulTraining(StateSchema schema, Map<String, String> resetSources,
                                       List<StatefulTraining.Algorithm> algorithms) {}
    private record V13Step(StatefulGraph graph, List<String> inputs, List<String> outputs,
                           Map<Integer, String> inferenceOutputs) {}
    private record V13Annotations(Map<Integer, GraphAnnotations.Node> nodes,
                                  List<GraphAnnotations.DeviceConfiguration> configurations) {}
    private record V13Block(List<StructuredGraph.Port> inputs, List<StructuredGraph.Step> steps,
                            List<StructuredGraph.Port> outputs) {}
    private record V14Block(List<StructuredGraph.Port> inputs, List<StructuredGraph.Step> steps,
                            List<StructuredGraph.Port> outputs, Optional<GraphAnnotations.Region> description) {}
    private record V1Training(StatefulGraph graph, StateSchema modelSchema, Optimizer optimizer,
                              List<String> parameters, Optional<LossScaling> lossScaling) {}
    private record V2Training(StatefulGraph graph, StateSchema modelSchema, Optimizer optimizer,
                              List<String> parameters, Optional<LossScaling> lossScaling,
                              List<String> metrics) {}
    private record V3Training(StatefulGraph graph, StateSchema modelSchema, Optimizer optimizer,
                              List<String> parameters, Optional<LossScaling> lossScaling,
                              List<String> metrics, Optional<LearningRateSchedule> learningRate) {}
    private record OldSgd(double learningRate, double momentum, double weightDecay) {}

    static {
        register(1, String.class);
        register(2, Boolean.class);
        register(3, Integer.class);
        register(4, Long.class);
        register(5, Float.class);
        register(6, Double.class);
        register(7, List.class);
        register(8, Map.class);
        register(9, Optional.class);
        register(10, OptionalInt.class);
        register(11, Shape.class);
        register(12, ScalarValue.class);
        register(13, StateSchema.class);
        register(14, ExpressionDimension.class);
        register(20, StaticDimension.class);
        register(21, DynamicDimension.class);
        register(22, TensorDescriptor.class);
        register(23, StateEntry.class);
        register(24, Graph.class);
        register(25, GraphValue.class);
        register(26, GraphNode.class);
        register(27, ValueId.class);
        register(28, NodeId.class);
        register(29, GraphRegion.class);
        register(30, GraphOperation.Primitive.class);
        register(31, GraphOperation.If.class);
        register(32, GraphOperation.While.class);
        register(33, GraphOperation.Scan.class);
        register(34, GraphScanActivity.class);
        register(35, GraphScanActivity.Merge.class);
        register(36, CapturedGraph.class);
        register(37, GradientPublication.class);
        register(38, StatefulGraph.class);
        register(39, StateBinding.class);
        register(40, ModelProgram.class);
        register(41, TrainingProgram.class);
        register(42, Sgd.class);
        register(43, AdamW.class);
        register(44, LossScaling.class);
        register(45, EvaluationProgram.class);
        register(46, ModelProgram.PortNames.class);
        register(47, GraphOperation.RuntimeIf.class);
        register(48, GraphOperation.RuntimeLoop.class);
        register(49, ModelMetadata.class);
        register(50, DataType.class);
        register(51, StateRole.class);
        register(52, ArgExtremaTiePolicy.class);
        register(53, LossReduction.class);
        register(54, ScatterReduction.class);
        register(55, RecurrentDirection.class);
        register(60, SliceSpec.class);
        register(61, ScaledDotProductAttentionParameters.class);
        register(62, Conv1dAttrs.class);
        register(63, Conv2dAttrs.class);
        register(64, Conv3dAttrs.class);
        register(65, MaxPool1dAttrs.class);
        register(66, MaxPool2dAttrs.class);
        register(67, MaxPool3dAttrs.class);
        register(68, AveragePool1dAttrs.class);
        register(69, AveragePool2dAttrs.class);
        register(70, AveragePool3dAttrs.class);
        register(71, Window2dAttrs.class);
        register(72, Window3dAttrs.class);
        register(100, Operation.Add.class);
        register(101, Operation.Sub.class);
        register(102, Operation.Mul.class);
        register(103, Operation.Div.class);
        register(104, Operation.Neg.class);
        register(105, Operation.Reciprocal.class);
        register(106, Operation.Exp.class);
        register(107, Operation.Log.class);
        register(108, Operation.Sqrt.class);
        register(109, Operation.Sum.class);
        register(110, Operation.Reshape.class);
        register(111, Operation.Expand.class);
        register(112, Operation.SumToShape.class);
        register(113, Operation.ExpandDims.class);
        register(114, Operation.Squeeze.class);
        register(115, Operation.Cast.class);
        register(116, Operation.Full.class);
        register(200, ElementwiseOperation.Minimum.class);
        register(201, ElementwiseOperation.Maximum.class);
        register(202, ElementwiseOperation.Pow.class);
        register(203, ElementwiseOperation.Abs.class);
        register(204, ElementwiseOperation.Log1p.class);
        register(205, ElementwiseOperation.Expm1.class);
        register(206, ElementwiseOperation.Erf.class);
        register(207, ElementwiseOperation.Rsqrt.class);
        register(208, ElementwiseOperation.Floor.class);
        register(209, ElementwiseOperation.Ceil.class);
        register(210, ElementwiseOperation.Sign.class);
        register(211, ElementwiseOperation.Relu.class);
        register(212, ElementwiseOperation.Sigmoid.class);
        register(213, ElementwiseOperation.Tanh.class);
        register(214, ElementwiseOperation.Gelu.class);
        register(215, ElementwiseOperation.GeluTanhApproximation.class);
        register(216, ElementwiseOperation.Silu.class);
        register(217, ElementwiseOperation.GreaterThan.class);
        register(218, ElementwiseOperation.GreaterOrEqual.class);
        register(219, ElementwiseOperation.LessThan.class);
        register(220, ElementwiseOperation.LessOrEqual.class);
        register(221, ElementwiseOperation.EqualTo.class);
        register(222, ElementwiseOperation.NotEqualTo.class);
        register(223, ElementwiseOperation.LogicalAnd.class);
        register(224, ElementwiseOperation.LogicalOr.class);
        register(225, ElementwiseOperation.LogicalNot.class);
        register(226, ElementwiseOperation.IsFinite.class);
        register(227, ElementwiseOperation.IsNaN.class);
        register(228, ElementwiseOperation.IsInf.class);
        register(229, ElementwiseOperation.Where.class);
        register(230, ElementwiseOperation.ScalarAdd.class);
        register(231, ElementwiseOperation.ScalarSub.class);
        register(232, ElementwiseOperation.ScalarMul.class);
        register(233, ElementwiseOperation.ScalarDiv.class);
        register(234, ElementwiseOperation.ScalarMinimum.class);
        register(235, ElementwiseOperation.ScalarMaximum.class);
        register(236, ElementwiseOperation.ScalarPow.class);
        register(237, ElementwiseOperation.Clamp.class);
        register(300, ReductionOperation.Mean.class);
        register(301, ReductionOperation.Prod.class);
        register(302, ReductionOperation.Min.class);
        register(303, ReductionOperation.Max.class);
        register(304, ReductionOperation.All.class);
        register(305, ReductionOperation.Any.class);
        register(306, ReductionOperation.LogSumExp.class);
        register(307, ReductionOperation.L1Norm.class);
        register(308, ReductionOperation.L2Norm.class);
        register(309, ReductionOperation.Variance.class);
        register(310, ReductionOperation.StandardDeviation.class);
        register(311, ReductionOperation.MaskedSum.class);
        register(312, ReductionOperation.MaskedMean.class);
        register(313, ReductionOperation.ArgMin.class);
        register(314, ReductionOperation.ArgMax.class);
        register(315, ReductionOperation.CumSum.class);
        register(316, ReductionOperation.CumProd.class);
        register(317, ReductionOperation.Sort.class);
        register(318, ReductionOperation.Argsort.class);
        register(319, ReductionOperation.TopK.class);
        register(400, IndexOperation.Permute.class);
        register(401, IndexOperation.Contiguous.class);
        register(402, IndexOperation.Slice.class);
        register(403, IndexOperation.SliceUpdate.class);
        register(404, IndexOperation.Crop.class);
        register(405, IndexOperation.PrefixUpdate.class);
        register(406, IndexOperation.Select.class);
        register(407, IndexOperation.Gather.class);
        register(408, IndexOperation.GatherElements.class);
        register(409, IndexOperation.GatherNd.class);
        register(410, IndexOperation.ScatterAdd.class);
        register(411, IndexOperation.ScatterElements.class);
        register(412, IndexOperation.ScatterNd.class);
        register(413, IndexOperation.OneHot.class);
        register(414, IndexOperation.Concat.class);
        register(415, IndexOperation.Stack.class);
        register(416, IndexOperation.Pad.class);
        register(417, IndexOperation.Tile.class);
        register(500, LinearOperation.Matmul.class);
        register(502, LinearOperation.Contract.class);
        register(600, SpatialOperation.Conv2d.class);
        register(601, SpatialOperation.Conv3d.class);
        register(602, SpatialOperation.MaxPool2d.class);
        register(603, SpatialOperation.MaxPool3d.class);
        register(604, SpatialOperation.AveragePool2d.class);
        register(605, SpatialOperation.AveragePool3d.class);
        register(606, SpatialOperation.UnfoldAxis.class);
        register(607, SpatialOperation.FoldAxis.class);
        register(608, SpatialOperation.Unfold2d.class);
        register(609, SpatialOperation.PaddedUnfold2d.class);
        register(610, SpatialOperation.Fold2d.class);
        register(611, SpatialOperation.Unfold3d.class);
        register(612, SpatialOperation.PaddedUnfold3d.class);
        register(613, SpatialOperation.Fold3d.class);
        register(614, SpatialOperation.Conv2dInputGrad.class);
        register(615, SpatialOperation.Conv2dWeightGrad.class);
        register(616, SpatialOperation.Conv3dInputGrad.class);
        register(617, SpatialOperation.Conv3dWeightGrad.class);
        register(618, SpatialOperation.MaxPool2dGrad.class);
        register(619, SpatialOperation.MaxPool2dGather.class);
        register(620, SpatialOperation.MaxPool3dGrad.class);
        register(621, SpatialOperation.MaxPool3dGather.class);
        register(622, SpatialOperation.WindowSum2d.class);
        register(623, SpatialOperation.WindowSum3d.class);
        register(624, SpatialOperation.WindowSum2dTranspose.class);
        register(625, SpatialOperation.WindowSum3dTranspose.class);
        register(700, NeuralOperation.Softmax.class);
        register(701, NeuralOperation.LogSoftmax.class);
        register(702, NeuralOperation.LayerNorm.class);
        register(703, NeuralOperation.AffineLayerNorm.class);
        register(704, NeuralOperation.RmsNorm.class);
        register(705, NeuralOperation.AffineRmsNorm.class);
        register(706, NeuralOperation.BatchNormInference.class);
        register(707, NeuralOperation.BatchNormTraining.class);
        register(708, NeuralOperation.MeanSquaredError.class);
        register(709, NeuralOperation.DenseCategoricalCrossEntropyWithLogits.class);
        register(710, NeuralOperation.IndexCategoricalCrossEntropyWithLogits.class);
        register(711, NeuralOperation.ScaledDotProductAttention.class);
        register(802, StructuredOperation.RngState.class);
        register(803, StructuredOperation.Dropout.class);
        register(805, StructuredOperation.Rnn.class);
        register(806, StructuredOperation.Gru.class);
        register(807, StructuredOperation.Lstm.class);
        register(808, LearningRateSchedule.Constant.class);
        register(809, LearningRateSchedule.WarmupCosine.class);
        register(810, ElementwiseOperation.Sin.class);
        register(811, ElementwiseOperation.Cos.class);
        register(812, Adam.class);
        register(813, ParameterGroup.class);
        register(814, StructuredOperation.RandomUniform.class);
        register(815, StructuredOperation.RandomNormal.class);
        register(816, IndexOperation.Iota.class);
        register(817, ModelStructure.class);
        register(818, LayerInfo.class);
        register(819, IndexOperation.ShapeOf.class);
        register(820, IndexOperation.ExpandChecked.class);
        register(821, IndexOperation.ReshapeChecked.class);
        register(822, Operation.SumWithAxes.class);
        register(823, Operation.ReshapeFromShape.class);
        register(824, Operation.ExpandFromShape.class);
        register(825, Operation.FullFromShape.class);
        register(826, Operation.SliceFromBounds.class);
        register(827, Operation.SliceByDescriptor.class);
        register(828, Operation.SliceAxis.class);
        register(829, Operation.SliceBound.class);
        register(830, ElementwiseOperation.PositiveIntDivide.class);
        register(831, SpatialOperation.SameConvolution.class);
        register(832, SpatialOperation.DescriptorPool.class);
        register(833, SpatialOperation.PoolAxis.class);
        register(834, SpatialOperation.PoolPadding.class);
        register(835, SpatialOperation.PoolReduction.class);
        register(836, IndexOperation.DescriptorRange.class);
        register(837, Operation.TopKFromK.class);
        register(838, StructuredOperation.DropoutWithMode.class);
        register(839, ElementwiseOperation.FloatUnary.class);
        register(840, ElementwiseOperation.Bitwise.class);
        register(841, ElementwiseOperation.NumericBinary.class);
        register(842, ElementwiseOperation.BitCast.class);
        register(843, Operation.IotaFromSize.class);
        register(844, IndexOperation.ReverseSequence.class);
        register(845, IndexOperation.BoundaryPad.class);
        register(846, IndexOperation.PadMode.class);
        register(847, Operation.PadFromSizes.class);
        register(848, Operation.ShapeTransformFrom.class);
        register(849, Operation.ShapeTransform.class);
        register(850, IndexOperation.TupleWidth.class);
        register(851, Operation.ReduceWithAxes.class);
        register(852, Operation.ReduceKind.class);
        register(853, Operation.CumulativeWithAxis.class);
        register(854, ReductionOperation.Reduce.class);
        register(855, LinearOperation.Determinant.class);
        register(856, LinearOperation.Diagonal.class);
        register(857, SpatialOperation.ConvolutionAxis.class);
        register(858, SpatialOperation.Convolution.class);
        register(859, SpatialOperation.TransposedConvolution.Axis.class);
        register(860, SpatialOperation.TransposedConvolution.class);
        register(861, SpatialOperation.IndexedMaxPool.class);
        register(862, SpatialOperation.MaxUnpool.class);
        register(863, StructuredOperation.RandomDraw.class);
        register(864, IndexOperation.NarrowIntegerCast.class);
        register(865, NarrowInteger.class);
        register(866, EncodedDataType.class);
        register(867, IndexOperation.EncodedCast.class);
        register(868, IndexOperation.CastRounding.class);
        register(869, IndexOperation.UnsignedBinary.class);
        register(870, IndexOperation.UnsignedKind.class);
        register(871, IndexOperation.LogicalBitCast.class);
        register(872, ModelProgram.InputDefault.class);
        register(873, GraphAnnotations.class);
        register(874, GraphAnnotations.Node.class);
        register(875, GraphAnnotations.DeviceConfiguration.class);
        register(876, GraphAnnotations.Placement.class);
        register(877, GraphAnnotations.Sharding.class);
        register(878, GraphAnnotations.Axis.class);
        register(879, GraphAnnotations.Split.class);
        register(STRUCTURED_GRAPH_ID, StructuredGraph.class);
        register(881, StructuredGraph.Block.class);
        register(882, StructuredGraph.Port.class);
        register(883, StructuredGraph.Kernel.class);
        register(884, StructuredGraph.Builtin.class);
        register(885, StructuredGraph.Kind.class);
        register(886, StructuredGraph.If.class);
        register(887, StructuredGraph.Loop.class);
        register(888, StructuredGraph.SequenceMap.class);
        register(889, ValueType.Tensor.class);
        register(890, ValueType.Sequence.class);
        register(891, ValueType.OptionalValue.class);
        register(892, ValueType.Associative.class);
        register(893, ValueType.KeyType.class);
        register(894, ValueType.Sparse.class);
        register(895, ValueType.Text.class);
        register(896, ValueType.Complex.class);
        register(897, ValueType.ComplexPrecision.class);
        register(898, StructuredGraph.ValueConstant.class);
        register(899, StructuredGraph.ValueOperation.class);
        register(900, StructuredGraph.ValueKind.class);
        register(901, ValueType.SparseSpecial.class);
        register(902, StructuredGraph.Scan.class);
        register(STATEFUL_TRAINING_ID, StatefulTraining.class);
        register(904, StatefulTraining.Algorithm.class);
        register(905, StatefulTraining.Step.class);
        register(906, StructuredGraph.Annotated.class);
        register(VALUE_STEP_ID, StatefulTraining.ValueStep.class);
        register(STORED_INPUT_ID, StructuredGraph.StoredInput.class);
        register(909, StoredValue.Text.class);
        register(910, StoredValue.Sparse.class);
        register(911, StoredValue.Bytes.class);
        register(912, GraphAnnotations.Region.class);
        register(913, GraphAnnotations.Quantization.class);
        register(RUNTIME_GRID_SAMPLE_ID, Operation.RuntimeGridSample.class);
        register(915, GridSampleOps.Mode.class);
        register(916, GridSampleOps.Padding.class);
        register(RUNTIME_GRID_SAMPLE_VJP_ID, Operation.RuntimeGridSampleVjp.class);
        register(FOURIER_ID, LinearOperation.Fourier.class);
        for (Entry entry : BY_ID.values())
            for (RecordComponent component : entry.components) requireDeclaredType(component.getGenericType());
    }

    private WireTypes() {}

    static Entry entry(Object value) {
        Class<?> type = value instanceof List<?> ? List.class : value instanceof Map<?, ?> ? Map.class
                : value instanceof Optional<?> ? Optional.class : value.getClass();
        return BY_CLASS.get(type);
    }

    private static void register(int id, Class<?> type) {
        Entry entry = new Entry(id, type);
        if (BY_ID.put(id, entry) != null || BY_CLASS.put(type, entry) != null)
            throw new ExceptionInInitializerError("duplicate wire registration");
    }

    private static void requireDeclaredType(Type type) {
        if (type instanceof ParameterizedType parameterized) {
            Type raw = parameterized.getRawType();
            if (raw != List.class && raw != Map.class && raw != Optional.class)
                throw new ExceptionInInitializerError("unsupported generic component: " + type);
            for (Type argument : parameterized.getActualTypeArguments()) requireDeclaredType(argument);
        } else if (type instanceof Class<?> cls) {
            if (cls == List.class || cls == Map.class || cls == Optional.class)
                throw new ExceptionInInitializerError("raw generic component: " + type);
            if (cls == boolean.class || cls == int.class || cls == long.class || cls == float.class
                    || cls == double.class || BY_CLASS.containsKey(cls) || cls == Operation.class
                    || cls == GraphOperation.class || cls == Dimension.class || cls == Optimizer.class
                    || cls == LearningRateSchedule.class || cls == ValueType.class
                    || cls == ValueType.SparseTensor.class || cls == StoredValue.class
                    || cls == StructuredGraph.Step.class || cls == StatefulTraining.Phase.class) return;
            throw new ExceptionInInitializerError("unregistered component: " + type);
        } else throw new ExceptionInInitializerError("unsupported component type: " + type);
    }

    static final class Entry {
        final int id;
        final Class<?> type;
        final RecordComponent[] components;
        final Type[] componentTypes;
        final Method[] accessors;
        final Constructor<?> constructor;
        final byte[] fingerprint;
        final byte[] legacyFingerprint;
        final Type[] legacyComponentTypes;
        final byte[] v2Fingerprint;
        final Type[] v2ComponentTypes;
        final byte[] v3Fingerprint;
        final Type[] v3ComponentTypes;
        final byte[] v4Fingerprint;
        final Type[] v4ComponentTypes;
        final byte[] v5Fingerprint;
        final Type[] v5ComponentTypes;
        final byte[] v6Fingerprint;
        final Type[] v6ComponentTypes;
        final byte[] v7Fingerprint;
        final Type[] v7ComponentTypes;
        final byte[] v8Fingerprint;
        final Type[] v8ComponentTypes;
        final byte[] v9Fingerprint;
        final Type[] v9ComponentTypes;
        final byte[] v10Fingerprint;
        final Type[] v10ComponentTypes;
        final byte[] v11Fingerprint;
        final Type[] v11ComponentTypes;
        final byte[] v13Fingerprint;
        final Type[] v13ComponentTypes;
        final byte[] v14BlockFingerprint;
        final Type[] v14BlockComponentTypes;
        final Map<String, Object> enumValues;

        Entry(int id, Class<?> type) {
            this.id = id;
            this.type = type;
            RecordComponent[] declared = type.isRecord() ? type.getRecordComponents() : new RecordComponent[0];
            // These records have Java-only components outside their current wire contracts.
            // TensorDescriptor encodes the logical dtype in its first slot. ModelStructure stores
            // only legacy inspection; authored identities and anchors belong to the future source section.
            if (type == TensorDescriptor.class) components = Arrays.copyOf(declared, 2);
            else if (type == ModelStructure.class) components = Arrays.copyOf(declared, 3);
            else components = declared;
            componentTypes = new Type[components.length];
            accessors = new Method[components.length];
            var signature = new StringBuilder(type.getName());
            RecordComponent[] legacy = id == 40 ? V1Model.class.getRecordComponents()
                    : id == 41 ? V1Training.class.getRecordComponents()
                    : id == 42 ? OldSgd.class.getRecordComponents() : components;
            legacyComponentTypes = Arrays.stream(legacy).map(RecordComponent::getGenericType).toArray(Type[]::new);
            var legacySignature = new StringBuilder(type.getName());
            for (var component : legacy) {
                legacySignature.append('\n').append(component.getName()).append(':')
                        .append(component.getGenericType().getTypeName());
            }
            RecordComponent[] v2 = id == 40 ? V4Model.class.getRecordComponents()
                    : id == 41 ? V2Training.class.getRecordComponents()
                    : id == 42 ? OldSgd.class.getRecordComponents() : components;
            v2ComponentTypes = Arrays.stream(v2).map(RecordComponent::getGenericType).toArray(Type[]::new);
            var v2Signature = new StringBuilder(type.getName());
            for (var component : v2) {
                v2Signature.append('\n').append(component.getName()).append(':')
                        .append(component.getGenericType().getTypeName());
            }
            RecordComponent[] v3 = id == 40 ? V4Model.class.getRecordComponents()
                    : id == 41 ? V3Training.class.getRecordComponents()
                    : id == 42 ? OldSgd.class.getRecordComponents() : components;
            v3ComponentTypes = Arrays.stream(v3).map(RecordComponent::getGenericType).toArray(Type[]::new);
            var v3Signature = new StringBuilder(type.getName());
            for (var component : v3) {
                v3Signature.append('\n').append(component.getName()).append(':')
                        .append(component.getGenericType().getTypeName());
            }
            RecordComponent[] v4 = id == 40 ? V4Model.class.getRecordComponents() : components;
            v4ComponentTypes = Arrays.stream(v4).map(RecordComponent::getGenericType).toArray(Type[]::new);
            var v4Signature = new StringBuilder(type.getName());
            for (var component : v4) {
                v4Signature.append('\n').append(component.getName()).append(':')
                        .append(component.getGenericType().getTypeName());
            }
            RecordComponent[] v5 = id == 40 ? V5Model.class.getRecordComponents() : components;
            v5ComponentTypes = Arrays.stream(v5).map(RecordComponent::getGenericType).toArray(Type[]::new);
            var v5Signature = new StringBuilder(type.getName());
            for (var component : v5) {
                v5Signature.append('\n').append(component.getName()).append(':')
                        .append(component.getGenericType().getTypeName());
            }
            Class<?>[] arguments = new Class<?>[components.length];
            for (int i = 0; i < components.length; i++) {
                var component = components[i];
                componentTypes[i] = component.getGenericType();
                accessors[i] = component.getAccessor();
                arguments[i] = component.getType();
                signature.append('\n').append(component.getName()).append(':')
                        .append(component.getGenericType().getTypeName());
            }
            try {
                constructor = type.isRecord() ? type.getConstructor(arguments) : null;
                fingerprint = MessageDigest.getInstance("SHA-256")
                        .digest(signature.toString().getBytes(StandardCharsets.UTF_8));
                legacyFingerprint = MessageDigest.getInstance("SHA-256")
                        .digest(legacySignature.toString().getBytes(StandardCharsets.UTF_8));
                v2Fingerprint = MessageDigest.getInstance("SHA-256")
                        .digest(v2Signature.toString().getBytes(StandardCharsets.UTF_8));
                v3Fingerprint = MessageDigest.getInstance("SHA-256")
                        .digest(v3Signature.toString().getBytes(StandardCharsets.UTF_8));
                v4Fingerprint = MessageDigest.getInstance("SHA-256")
                        .digest(v4Signature.toString().getBytes(StandardCharsets.UTF_8));
                v5Fingerprint = MessageDigest.getInstance("SHA-256")
                        .digest(v5Signature.toString().getBytes(StandardCharsets.UTF_8));
                if (type == ModelProgram.class) {
                    var v6 = V6Model.class.getRecordComponents();
                    v6ComponentTypes = Arrays.stream(v6).map(RecordComponent::getGenericType).toArray(Type[]::new);
                    var v6Signature = new StringBuilder(type.getName());
                    for (var component : v6) {
                        v6Signature.append('\n').append(component.getName()).append(':')
                                .append(component.getGenericType().getTypeName());
                    }
                    v6Fingerprint = MessageDigest.getInstance("SHA-256")
                            .digest(v6Signature.toString().getBytes(StandardCharsets.UTF_8));
                    var v7 = V7Model.class.getRecordComponents();
                    v7ComponentTypes = Arrays.stream(v7).map(RecordComponent::getGenericType).toArray(Type[]::new);
                    var v7Signature = new StringBuilder(type.getName());
                    for (var component : v7) {
                        v7Signature.append('\n').append(component.getName()).append(':')
                                .append(component.getGenericType().getTypeName());
                    }
                    v7Fingerprint = MessageDigest.getInstance("SHA-256")
                            .digest(v7Signature.toString().getBytes(StandardCharsets.UTF_8));
                    var v8 = V8Model.class.getRecordComponents();
                    v8ComponentTypes = Arrays.stream(v8).map(RecordComponent::getGenericType).toArray(Type[]::new);
                    var v8Signature = new StringBuilder(type.getName());
                    for (var component : v8) {
                        v8Signature.append('\n').append(component.getName()).append(':')
                                .append(component.getGenericType().getTypeName());
                    }
                    v8Fingerprint = MessageDigest.getInstance("SHA-256")
                            .digest(v8Signature.toString().getBytes(StandardCharsets.UTF_8));
                    var v9 = V9Model.class.getRecordComponents();
                    v9ComponentTypes = Arrays.stream(v9).map(RecordComponent::getGenericType).toArray(Type[]::new);
                    var v9Signature = new StringBuilder(type.getName());
                    for (var component : v9) {
                        v9Signature.append('\n').append(component.getName()).append(':')
                                .append(component.getGenericType().getTypeName());
                    }
                    v9Fingerprint = MessageDigest.getInstance("SHA-256")
                            .digest(v9Signature.toString().getBytes(StandardCharsets.UTF_8));
                    var v10 = V10Model.class.getRecordComponents();
                    v10ComponentTypes = Arrays.stream(v10).map(RecordComponent::getGenericType).toArray(Type[]::new);
                    var v10Signature = new StringBuilder(type.getName());
                    for (var component : v10) {
                        v10Signature.append('\n').append(component.getName()).append(':')
                                .append(component.getGenericType().getTypeName());
                    }
                    v10Fingerprint = MessageDigest.getInstance("SHA-256")
                            .digest(v10Signature.toString().getBytes(StandardCharsets.UTF_8));
                } else {
                    v6ComponentTypes = componentTypes;
                    v6Fingerprint = fingerprint;
                    v7ComponentTypes = componentTypes;
                    v7Fingerprint = fingerprint;
                    v8ComponentTypes = componentTypes;
                    v8Fingerprint = fingerprint;
                    v9ComponentTypes = componentTypes;
                    v9Fingerprint = fingerprint;
                    v10ComponentTypes = componentTypes;
                    v10Fingerprint = fingerprint;
                }
                if (type == StatefulTraining.Algorithm.class || type == StatefulTraining.class) {
                    var v11 = (type == StatefulTraining.class
                            ? V12StatefulTraining.class : V11Algorithm.class).getRecordComponents();
                    v11ComponentTypes = Arrays.stream(v11).map(RecordComponent::getGenericType).toArray(Type[]::new);
                    var v11Signature = new StringBuilder(type.getName());
                    for (var component : v11) {
                        v11Signature.append('\n').append(component.getName()).append(':')
                                .append(component.getGenericType().getTypeName());
                    }
                    v11Fingerprint = MessageDigest.getInstance("SHA-256")
                            .digest(v11Signature.toString().getBytes(StandardCharsets.UTF_8));
                } else {
                    v11ComponentTypes = componentTypes;
                    v11Fingerprint = fingerprint;
                }
                if (type == StatefulTraining.Step.class || type == GraphAnnotations.class || type == StructuredGraph.Block.class) {
                    var v13 = (type == GraphAnnotations.class ? V13Annotations.class
                            : type == StructuredGraph.Block.class ? V13Block.class : V13Step.class).getRecordComponents();
                    v13ComponentTypes = Arrays.stream(v13).map(RecordComponent::getGenericType).toArray(Type[]::new);
                    var v13Signature = new StringBuilder(type.getName());
                    for (var component : v13)
                        v13Signature.append('\n').append(component.getName()).append(':').append(component.getGenericType().getTypeName());
                    v13Fingerprint = MessageDigest.getInstance("SHA-256")
                            .digest(v13Signature.toString().getBytes(StandardCharsets.UTF_8));
                } else {
                    v13Fingerprint = fingerprint;
                    v13ComponentTypes = componentTypes;
                }
                if (type == StructuredGraph.Block.class) {
                    var v14 = V14Block.class.getRecordComponents();
                    v14BlockComponentTypes = Arrays.stream(v14).map(RecordComponent::getGenericType).toArray(Type[]::new);
                    var v14Signature = new StringBuilder(type.getName());
                    for (var component : v14)
                        v14Signature.append('\n').append(component.getName()).append(':').append(component.getGenericType().getTypeName());
                    v14BlockFingerprint = MessageDigest.getInstance("SHA-256")
                            .digest(v14Signature.toString().getBytes(StandardCharsets.UTF_8));
                } else {
                    v14BlockFingerprint = fingerprint;
                    v14BlockComponentTypes = componentTypes;
                }
            } catch (ReflectiveOperationException | NoSuchAlgorithmException exception) {
                throw new ExceptionInInitializerError(exception);
            }
            var values = new LinkedHashMap<String, Object>();
            if (type.isEnum())
                for (Object value : type.getEnumConstants()) values.put(((Enum<?>) value).name(), value);
            enumValues = Map.copyOf(values);
        }

        byte[] fingerprint(int version) {
            if (version < ProgramCodec.PHASE_SHAPES_VERSION
                    && (type == StatefulTraining.Step.class || type == GraphAnnotations.class || type == StructuredGraph.Block.class))
                return v13Fingerprint;
            if (version < ProgramCodec.QUANTIZATION_ANNOTATIONS_VERSION && type == StructuredGraph.Block.class)
                return v14BlockFingerprint;
            return switch (version) {
                case 1 -> legacyFingerprint;
                case 2 -> v2Fingerprint;
                case 3 -> v3Fingerprint;
                case 4 -> v4Fingerprint;
                case ProgramCodec.UNNAMED_VERSION -> v5Fingerprint;
                case ProgramCodec.NAMED_VERSION -> v6Fingerprint;
                case ProgramCodec.METADATA_VERSION -> v7Fingerprint;
                case ProgramCodec.INPUT_DEFAULTS_VERSION -> v8Fingerprint;
                case ProgramCodec.ANNOTATIONS_VERSION -> v9Fingerprint;
                case ProgramCodec.STRUCTURED_VERSION -> v10Fingerprint;
                case ProgramCodec.STATEFUL_TRAINING_VERSION -> v11Fingerprint;
                case ProgramCodec.VALUE_TRAINING_VERSION -> type == StatefulTraining.class ? v11Fingerprint : fingerprint;
                default -> fingerprint;
            };
        }

        Type[] componentTypes(int version) {
            if (version < ProgramCodec.PHASE_SHAPES_VERSION
                    && (type == StatefulTraining.Step.class || type == GraphAnnotations.class || type == StructuredGraph.Block.class))
                return v13ComponentTypes;
            if (version < ProgramCodec.QUANTIZATION_ANNOTATIONS_VERSION && type == StructuredGraph.Block.class)
                return v14BlockComponentTypes;
            return switch (version) {
                case 1 -> legacyComponentTypes;
                case 2 -> v2ComponentTypes;
                case 3 -> v3ComponentTypes;
                case 4 -> v4ComponentTypes;
                case ProgramCodec.UNNAMED_VERSION -> v5ComponentTypes;
                case ProgramCodec.NAMED_VERSION -> v6ComponentTypes;
                case ProgramCodec.METADATA_VERSION -> v7ComponentTypes;
                case ProgramCodec.INPUT_DEFAULTS_VERSION -> v8ComponentTypes;
                case ProgramCodec.ANNOTATIONS_VERSION -> v9ComponentTypes;
                case ProgramCodec.STRUCTURED_VERSION -> v10ComponentTypes;
                case ProgramCodec.STATEFUL_TRAINING_VERSION -> v11ComponentTypes;
                case ProgramCodec.VALUE_TRAINING_VERSION -> type == StatefulTraining.class ? v11ComponentTypes : componentTypes;
                default -> componentTypes;
            };
        }
    }
}
