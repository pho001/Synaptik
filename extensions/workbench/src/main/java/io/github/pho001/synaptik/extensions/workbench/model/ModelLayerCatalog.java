package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.extensions.catalog.LayerPreset;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.NetworkBlockStyle;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.Arrays;
import java.util.Locale;
import java.util.Set;

import static io.github.pho001.synaptik.extensions.workbench.ui.graph.NetworkBlockStyle.*;

enum ModelLayerCatalog {
    LINEAR("Core", "Linear", LayerPreset.LINEAR),
    EMBEDDING("Core", "Embedding", LayerPreset.EMBEDDING),
    FEED_FORWARD("Core", "Feed Forward", LayerPreset.FEED_FORWARD),
    DROPOUT("Core", "Dropout", LayerPreset.DROPOUT),
    IDENTITY("Core", "Identity", LayerPreset.IDENTITY),

    RELU("Activations", "ReLU", LayerPreset.RELU),
    LEAKY_RELU("Activations", "Leaky ReLU", LayerPreset.LEAKY_RELU),
    GELU("Activations", "GELU", LayerPreset.GELU),
    SILU("Activations", "SiLU", LayerPreset.SILU),
    ELU("Activations", "ELU", LayerPreset.ELU),
    SIGMOID("Activations", "Sigmoid", LayerPreset.SIGMOID),
    TANH("Activations", "Tanh", LayerPreset.TANH),
    SOFTPLUS("Activations", "Softplus", LayerPreset.SOFTPLUS),
    SOFTMAX("Activations", "Softmax", LayerPreset.SOFTMAX),
    LOG_SOFTMAX("Activations", "Log Softmax", LayerPreset.LOG_SOFTMAX),

    LAYER_NORM("Normalization", "Layer Norm", LayerPreset.LAYER_NORM),
    RMS_NORM("Normalization", "RMS Norm", LayerPreset.RMS_NORM),
    BATCH_NORM("Normalization", "Batch Norm", LayerPreset.BATCH_NORM),

    SELF_ATTENTION("Attention & Transformers", "Self-Attention", LayerPreset.SELF_ATTENTION),
    TRANSFORMER_ENCODER("Attention & Transformers", "Transformer Encoder", LayerPreset.TRANSFORMER_ENCODER),
    TRANSFORMER_DECODER("Attention & Transformers", "Transformer Decoder", LayerPreset.TRANSFORMER_DECODER),
    LEARNED_POSITIONS("Attention & Transformers", "Learned Positions", LayerPreset.LEARNED_POSITIONS),
    ROTARY_POSITIONS("Attention & Transformers", "Rotary Positions", LayerPreset.ROTARY_POSITIONS),

    CONV_1D("Convolution", "Conv1D", LayerPreset.CONV_1D),
    CONV_2D("Convolution", "Conv2D", LayerPreset.CONV_2D),
    CONV_3D("Convolution", "Conv3D", LayerPreset.CONV_3D),

    MAX_POOL_1D("Pooling", "Max Pool 1D", LayerPreset.MAX_POOL_1D),
    MAX_POOL_2D("Pooling", "Max Pool 2D", LayerPreset.MAX_POOL_2D),
    MAX_POOL_3D("Pooling", "Max Pool 3D", LayerPreset.MAX_POOL_3D),
    AVG_POOL_1D("Pooling", "Average Pool 1D", LayerPreset.AVG_POOL_1D),
    AVG_POOL_2D("Pooling", "Average Pool 2D", LayerPreset.AVG_POOL_2D),
    AVG_POOL_3D("Pooling", "Average Pool 3D", LayerPreset.AVG_POOL_3D),
    GLOBAL_AVG_POOL("Pooling", "Global Average Pool 2D", LayerPreset.GLOBAL_AVG_POOL_2D),
    GLOBAL_MAX_POOL("Pooling", "Global Max Pool 2D", LayerPreset.GLOBAL_MAX_POOL_2D),

    RNN("Recurrent", "RNN", LayerPreset.RNN),
    GRU("Recurrent", "GRU", LayerPreset.GRU),
    LSTM("Recurrent", "LSTM", LayerPreset.LSTM),

    FLATTEN("Tensor Shape", "Flatten", LayerPreset.FLATTEN),
    RESHAPE("Tensor Shape", "Reshape", LayerPreset.RESHAPE),
    PERMUTE("Tensor Shape", "Permute", LayerPreset.PERMUTE),
    SQUEEZE("Tensor Shape", "Squeeze", LayerPreset.SQUEEZE),
    EXPAND_DIMS("Tensor Shape", "Expand Dimensions", LayerPreset.EXPAND_DIMS),
    EXPAND("Tensor Shape", "Expand", LayerPreset.EXPAND),
    TILE("Tensor Shape", "Tile", LayerPreset.TILE),
    PAD("Tensor Shape", "Pad", LayerPreset.PAD),
    CAST("Tensor Shape", "Cast", LayerPreset.CAST),

    SLICE("Indexing", "Slice", LayerPreset.SLICE),
    SELECT("Indexing", "Select", LayerPreset.SELECT),
    GATHER("Indexing", "Gather", LayerPreset.GATHER),
    GATHER_ELEMENTS("Indexing", "Gather Elements", LayerPreset.GATHER_ELEMENTS),
    GATHER_ND("Indexing", "Gather ND", LayerPreset.GATHER_ND),
    ONE_HOT("Indexing", "One Hot", LayerPreset.ONE_HOT),
    ARG_MAX("Indexing", "Arg Max", LayerPreset.ARG_MAX),
    ARG_MIN("Indexing", "Arg Min", LayerPreset.ARG_MIN),
    TOP_K("Indexing", "Top K", LayerPreset.TOP_K),
    LAST_TIME_STEP("Indexing", "Last Time Step", LayerPreset.LAST_TIME_STEP),

    ADD("Tensor Operations", "Add", LayerPreset.ADD),
    SUBTRACT("Tensor Operations", "Subtract", LayerPreset.SUBTRACT),
    MULTIPLY("Tensor Operations", "Multiply", LayerPreset.MULTIPLY),
    DIVIDE("Tensor Operations", "Divide", LayerPreset.DIVIDE),
    GREATER_THAN("Tensor Operations", "Greater Than", LayerPreset.GREATER_THAN),
    CONCAT("Tensor Operations", "Concat", LayerPreset.CONCAT),
    STACK("Tensor Operations", "Stack", LayerPreset.STACK),
    CLIP("Tensor Operations", "Clip", LayerPreset.CLIP),
    LOG("Tensor Operations", "Log", LayerPreset.LOG),
    EXP("Tensor Operations", "Exp", LayerPreset.EXP),
    SCALE("Tensor Operations", "Scale and Shift", LayerPreset.SCALE),
    ZEROS_LIKE("Tensor Operations", "Zeros Like", LayerPreset.ZEROS_LIKE),
    ONES_LIKE("Tensor Operations", "Ones Like", LayerPreset.ONES_LIKE),
    FULL("Tensor Operations", "Full", LayerPreset.FULL),
    IOTA("Tensor Operations", "Iota", LayerPreset.IOTA),
    SUM("Reductions", "Sum", LayerPreset.SUM),
    MEAN("Reductions", "Mean", LayerPreset.MEAN),
    MIN("Reductions", "Min", LayerPreset.MIN),
    MAX("Reductions", "Max", LayerPreset.MAX),
    PROD("Reductions", "Product", LayerPreset.PROD),
    LOG_SUM_EXP("Reductions", "Log Sum Exp", LayerPreset.LOG_SUM_EXP),
    VARIANCE("Reductions", "Variance", LayerPreset.VARIANCE),
    STD("Reductions", "Standard Deviation", LayerPreset.STD),
    L1_NORM("Reductions", "L1 Norm", LayerPreset.L1_NORM),
    L2_NORM("Reductions", "L2 Norm", LayerPreset.L2_NORM),

    IF("Control Flow", "If", LayerPreset.IF),
    WHILE("Control Flow", "While", LayerPreset.WHILE),
    SCAN("Control Flow", "Scan", LayerPreset.SCAN);

    enum Section {
        LAYERS("Layers"), TENSOR_OPS("Tensor Ops"), CONTROL_FLOW("Control Flow");

        final String label;
        Section(String label) { this.label = label; }
    }

    final String category;
    private final String label;
    private final LayerPreset preset;

    ModelLayerCatalog(String category, String label, LayerPreset preset) {
        this.category = category;
        this.label = label;
        this.preset = preset;
    }

    Model nativeLayer(String name, TensorDescriptor input, PrecisionPolicy precision) {
        // A newly placed Workbench Linear keeps the width of the port selected for placement.
        return preset.build(name, preset.prototypeInputs(input, precision), precision, input);
    }

    String keywords() {
        var aliases = this == LINEAR ? " dense fully connected" : "";
        return (label + " " + category + " " + section().label + " " + name().replace("_", "") + aliases).toLowerCase(Locale.ROOT);
    }

    Section section() {
        return switch (category) {
            case "Tensor Shape", "Indexing", "Tensor Operations", "Reductions" -> Section.TENSOR_OPS;
            case "Control Flow" -> Section.CONTROL_FLOW;
            default -> Section.LAYERS;
        };
    }

    String onnxOperator() {
        return switch (this) {
            case LINEAR -> "Gemm";
            case RELU -> "Relu";
            case LEAKY_RELU -> "LeakyRelu";
            case BATCH_NORM -> "BatchNormalization";
            case LAYER_NORM -> "LayerNormalization";
            case PERMUTE -> "Transpose";
            case EXPAND_DIMS -> "Unsqueeze";
            case SELECT, LAST_TIME_STEP -> "Gather";
            case SUBTRACT -> "Sub";
            case MULTIPLY -> "Mul";
            case DIVIDE -> "Div";
            case GREATER_THAN -> "Greater";
            case WHILE -> "Loop";
            default -> label.replace(" ", "");
        };
    }

    @Override public String toString() { return label; }

    private static final Set<String> CONTROL = Set.of("Conditional", "If", "While", "Loop", "Scan", "Repeat");
    private static final Set<String> ONNX_LAYER_KINDS = Set.of("Conv", "ConvTranspose", "Gemm", "MaxPool", "AveragePool",
            "GlobalAveragePool", "GlobalMaxPool", "InstanceNormalization", "GroupNormalization", "HardSigmoid", "HardSwish");
    private static final Set<String> NATIVE_OP_KINDS = Set.of("sliceaxis", "scaleshift", "matmul", "residualadd");

    static NetworkBlockStyle styleOf(ModelStructure structure) {
        if (structure == null) return null;
        if (structure.attributes().containsKey("onnxInitializer")) return INITIALIZER;
        String kind = structure.layer().kind();
        if (kind.equals("Group")) return GROUP;
        if (CONTROL.contains(kind)) return FLOW;
        if (structure.attributes().containsKey("onnxNode")) {
            return ONNX_LAYER_KINDS.contains(kind) || Arrays.stream(ModelLayerCatalog.values())
                    .anyMatch(entry -> entry.section() == ModelLayerCatalog.Section.LAYERS && entry.onnxOperator().equals(kind)) ? LAYER : OP;
        }
        String normalized = kind.toLowerCase(Locale.ROOT);
        return NATIVE_OP_KINDS.contains(normalized) || Arrays.stream(ModelLayerCatalog.values())
                .anyMatch(entry -> entry.section() == ModelLayerCatalog.Section.TENSOR_OPS
                        && entry.name().replace("_", "").equalsIgnoreCase(kind)) ? OP : LAYER;
    }

    static NetworkBlockStyle styleFor(ModelLayerCatalog.Section section) {
        return switch (section) {
            case LAYERS -> LAYER;
            case TENSOR_OPS -> OP;
            case CONTROL_FLOW -> FLOW;
        };
    }
}
