"""Generate small batches of deterministic ONNX operator behavior witnesses."""
import argparse
import csv
from math import erf, exp, expm1, inf, log, log1p, nan, tanh
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
from onnx import SequenceProto, TensorProto, defs, helper

from catalog import TOLERANCE, dump, inventory, pinned, sha256, source_identity
from ml_fixtures import DOMAIN, F32, F64, I64, port, tensor


def save_fixture(root, fixture, model, inputs, outputs, datasets):
    folder = root / fixture
    folder.mkdir(parents=True)
    (folder / "model.onnx").write_bytes(model.SerializeToString(deterministic=True))
    for index, (data, wanted) in enumerate(datasets):
        dataset = folder / f"test_data_set_{index}"
        dataset.mkdir()
        for prefix, ports, arrays in (("input", inputs, data), ("output", outputs, wanted)):
            for i, (info, value) in enumerate(zip(ports, arrays, strict=True)):
                proto = tensor(info.name, info.type.tensor_type.elem_type, value) if info.type.HasField("tensor_type") else value
                (dataset / f"{prefix}_{i}.pb").write_bytes(proto.SerializeToString(deterministic=True))


def write_fixtures(root, batch=1):
    def save(name, op, version, inputs, output, feed, expected, *, domain="", slots=None,
             extra_datasets=(), fixture_path=None, input_slots=None, ir_version=10,
             tail=(), initializers=(), **attrs):
        outputs = [output] if slots is None else output
        node = helper.make_node(op, [value.name for value in inputs] if input_slots is None else input_slots,
                                [value.name for value in outputs] if slots is None else slots, domain=domain, **attrs)
        graph = helper.make_graph([node, *tail], name, inputs, outputs, initializer=initializers)
        imports = [helper.make_opsetid("", 20), helper.make_opsetid(domain, version)] if domain else [helper.make_opsetid("", version)]
        model = helper.make_model(graph, opset_imports=imports, ir_version=ir_version)
        datasets = ((data, [wanted] if slots is None else wanted)
                    for data, wanted in ((feed, expected), *extra_datasets))
        save_fixture(root, fixture_path or f"synaptik/test_behavior_{name}", model, inputs, outputs, datasets)

    if batch == 2:
        write_second_batch(save)
        return
    if batch == 3:
        write_third_batch(save)
        return
    if batch == 4:
        write_fourth_batch(save)
        return
    if batch == 5:
        write_fifth_batch(save)
        return
    if batch == 6:
        write_sixth_batch(save)
        return
    if batch == 7:
        write_seventh_batch(save)
        return
    if batch == 8:
        write_eighth_batch(save)
        return
    if batch == 9:
        write_ninth_batch(save)
        return
    if batch == 10:
        write_tenth_batch(save)
        return
    if batch == 11:
        write_eleventh_batch(save)
        return
    if batch == 12:
        write_twelfth_batch(save)
        return
    if batch == 13:
        write_thirteenth_batch(save)
        return
    if batch == 14:
        write_fourteenth_batch(save)
        return
    if batch == 15:
        write_fifteenth_batch(save)
        return
    if batch == 16:
        write_sixteenth_batch(save)
        return
    if batch == 17:
        write_seventeenth_batch(save)
        return
    if batch == 18:
        write_eighteenth_batch(save)
        return
    if batch == 19:
        write_historical_contract_witnesses(save)
        return
    if batch == 20:
        write_order_and_shape_witnesses(save)
        return
    if batch == 21:
        write_quantization_witnesses(save)
        return
    if batch == 22:
        write_resampling_witnesses(save)
        return
    if batch == 23:
        write_spatial_window_witnesses(save)
        return
    if batch == 24:
        write_shared_schema_witnesses(root, save)
        return

    save("scatternd16_mul_collision", "ScatterND", 16,
         [port("data", F32, [2]), port("indices", I64, [2, 1]), port("updates", F32, [2])],
         port("y", F32, [2]), [[2, 9], [[0], [-2]], [3, 5]], [30, 9], reduction="mul")

    save("labelencoder2_signed_zero", "LabelEncoder", 2,
         [port("x", F32, [3])], port("y", I64, [3]), [[-0.0, +0.0, 1.0]], [7, -1, -1],
         domain=DOMAIN, keys_floats=[-0.0], values_int64s=[7], default_int64=-1)

    bf16 = TensorProto.BFLOAT16
    save("maxroipool22_bfloat16_negative", "MaxRoiPool", 22,
         [port("image", bf16, [1, 1, 2, 2]), port("rois", bf16, [1, 5])],
         port("y", bf16, [1, 1, 1, 1]), [[[[[-6, -4], [-5, -2]]]], [[0, 0, 0, 1, 1]]],
         [[[[-2]]]], pooled_shape=[1, 1])

    save("featurevectorizer1_rank_one", "FeatureVectorizer", 1,
         [port("row", F32, [2]), port("matrix", F32, [1, 2])], port("y", F32, [1, 5]),
         [[1, 2], [[3, 4]]], [[1, 2, 3, 4, 0]], domain=DOMAIN, inputdimensions=[2, 3])

    save("linearregressor1_logistic", "LinearRegressor", 1,
         [port("x", F32, [2, 1])], port("y", F32, [2, 1]), [[[0], [2]]],
         [[1 / (1 + exp(.5))], [1 / (1 + exp(-.5))]], domain=DOMAIN,
         coefficients=[.5], intercepts=[-.5], post_transform="LOGISTIC")


def write_second_batch(save):
    save("averagepool19_dilated_padding", "AveragePool", 19,
         [port("x", F32, [1, 1, 5])], port("y", F32, [1, 1, 2]),
         [[[[1, 3, 7, 9, 13]]]], [[[3, 6]]],
         kernel_shape=[2], strides=[2], dilations=[2], pads=[1, 0], count_include_pad=0)

    normalized = [[[-1, 5 / 3], [-4, -2]], [[1 / 3, 3], [0, 2]]]
    save("batchnormalization14_omitted_training_mean", "BatchNormalization", 14,
         [port("x", F32, [2, 2, 2]), *(port(name, F32, [2]) for name in ("scale", "bias", "mean", "var"))],
         [port("y", F32, [2, 2, 2]), port("running_var", F32, [2])],
         [[[[1, 5], [2, 4]], [[3, 7], [6, 8]]], [2, 3], [1, -1], [8, 20], [9, 13]],
         [normalized, [6, 7]], slots=["y", "", "running_var"], training_mode=1, epsilon=4., momentum=.25)

    x = [[[[i]] for i in range(1, 9)]]
    save("depthtospace11_crd", "DepthToSpace", 11,
         [port("x", F32, [1, 8, 1, 1])], port("y", F32, [1, 2, 2, 2]),
         [x], [[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]], blocksize=2, mode="CRD")

    bf16 = TensorProto.BFLOAT16
    save("globallppool22_bfloat16_odd_order", "GlobalLpPool", 22,
         [port("x", bf16, [1, 2, 2, 2])], port("y", bf16, [1, 2, 1, 1]),
         [[[[[-2, 1], [-3, 0]], [[-4, 0], [0, 0]]]]], [[[[36 ** (1 / 3)]], [[4]]]], p=3)

    save("labelencoder1_ordinals", "LabelEncoder", 1,
         [port("codes", I64, [2, 2])], port("y", TensorProto.STRING, [2, 2]),
         [[[2, 0], [3, -1]]], [["猫", "čaj"], ["?", "?"]],
         domain=DOMAIN, classes_strings=["čaj", "žába", "猫"], default_string="?")


def write_third_batch(save):
    save("hardmax1_flatten_first_tie", "Hardmax", 1, [port("x", F32, [1, 2, 2])], port("y", F32, [1, 2, 2]),
         [[[[0, 5], [5, 3]]]], [[[0, 1], [0, 0]]], axis=1)

    complex64 = TensorProto.COMPLEX64
    save("split11_complex_attribute", "Split", 11, [port("x", complex64, [2, 4])],
         [port(name, complex64, [2, width]) for name, width in (("a", 1), ("b", 2), ("c", 1))],
         [[[-1j, 2 + 3j, 4 - 5j, 6j], [-7 + 8j, 9j, -10j, 11 - 12j]]],
         [[[-1j], [-7 + 8j]], [[2 + 3j, 4 - 5j], [9j, -10j]], [[6j], [11 - 12j]]],
         slots=["a", "b", "c"], split=[1, 2, 1], axis=-1)

    u4 = TensorProto.UINT4
    save("constantofshape21_uint4_odd_and_empty", "ConstantOfShape", 21,
         [port("shape", I64, [1])], port("y", u4, [None]), [[3]], [13, 13, 13],
         extra_datasets=(([[0]], []),), value=tensor("", u4, [13]))

    # The existing standalone Dropout law checks the mask/data relationship and
    # rate rather than demanding the same seed-to-bit mapping in different runtimes.
    x = [float((i % 17) - 8) for i in range(256)]
    ratio = .25
    sampler = Random(2024)
    mask = [sampler.random() >= ratio for _ in x]
    data = [v / (1 - ratio) if keep else 0 for v, keep in zip(x, mask, strict=True)]
    boolean = TensorProto.BOOL
    save("dropout12_training_mask", "Dropout", 12,
         [port("x", F32, [256]), port("ratio", F32, []), port("training", boolean, [])],
         [port("y", F32, [256]), port("mask", boolean, [256])], [x, ratio, True], [data, mask],
         extra_datasets=(([x, ratio, False], [x, [True] * len(x)]),),
         slots=["y", "mask"], fixture_path="node/test_training_dropout_mask", seed=2024)

    # Rounding either the threshold or the input to FLOAT32 sends both finite samples to the same leaf.
    save("treeensembleregressor3_double_threshold", "TreeEnsembleRegressor", 3,
         [port("x", F64, [3, 1])], port("y", F32, [3, 1]),
         [[[1 + 2 ** -27], [1 + 2 ** -25], [float("nan")]]], [[2.25], [5.25], [2.25]],
         domain=DOMAIN, n_targets=1, aggregate_function="SUM", post_transform="NONE",
         nodes_treeids=[0, 0, 0], nodes_nodeids=[0, 1, 2], nodes_featureids=[0, 0, 0],
         nodes_modes=["BRANCH_LEQ", "LEAF", "LEAF"], nodes_truenodeids=[1, 0, 0], nodes_falsenodeids=[2, 0, 0],
         nodes_missing_value_tracks_true=[1, 0, 0],
         nodes_values_as_tensor=tensor("", F64, [1 + 2 ** -26, 0, 0]),
         target_treeids=[0, 0], target_nodeids=[1, 2], target_ids=[0, 0],
         target_weights_as_tensor=tensor("", F64, [2, 5]), base_values_as_tensor=tensor("", F64, [.25]))


def write_fourth_batch(save):
    u64 = TensorProto.UINT64
    sign = 2 ** 63
    cap = sign + 7
    save("clip12_uint64_upper_only", "Clip", 12,
         [port("x", u64, [5]), port("upper", u64, [])], port("y", u64, [5]),
         [[0, sign - 1, sign, sign + 23, 2 ** 64 - 1], cap], [0, sign - 1, sign, cap, cap],
         input_slots=["x", "", "upper"])

    text, boolean = TensorProto.STRING, TensorProto.BOOL
    words = [["a", "e\u0301", "猫\0", "ignored", "tail"], ["b", "čaj", "🫖", "ignored", "tail"]]
    save("compress11_short_text_mask", "Compress", 11,
         [port("words", text, [2, 5]), port("keep", boolean, [3])], port("y", text, [2, None]),
         [words, [False, True, True]], [["e\u0301", "猫\0"], ["čaj", "🫖"]],
         extra_datasets=(([words, [False, False, False]], [[], []]),), axis=-1)

    save("gridsample16_bilinear_half_pixel", "GridSample", 16,
         [port("x", F32, [1, 1, 2, 2]), port("grid", F32, [1, 1, 3, 2])], port("y", F32, [1, 1, 1, 3]),
         [[[[[2, 6], [10, 14]]]], [[[[0, 0], [1, -1], [.5, -.5]]]]], [[[[8, 1.5, 6]]]],
         mode="bilinear", padding_mode="zeros", align_corners=0)

    u4 = TensorProto.UINT4
    row = [1, 8, 13, 3]
    save("pad21_uint4_crop_and_wrap", "Pad", 21,
         [port("x", u4, [4]), port("pads", I64, [2])], port("y", u4, [None]),
         [row, [2, -1]], [8, 13, 1, 8, 13],
         extra_datasets=(([row, [-1, 4]], [8, 13, 3, 8, 13, 3, 8]),), mode="wrap")

    # With the chosen gates, each reverse update is (previous + tanh(input)) / 2.
    frames, start = [[1, 2, 3], [-1, .5, -2]], [.25, -.5]
    histories, finals = [], []
    for row, h in zip(frames, start, strict=True):
        steps = []
        for value in reversed(row):
            h = (h + tanh(value)) / 2
            steps.append([[h]])
        histories.append(steps[::-1])
        finals.append([[h]])
    save("gru14_batch_major_reverse", "GRU", 14,
         [port("x", F32, [2, 3, 1]), port("w", F32, [1, 3, 1]), port("r", F32, [1, 3, 1]),
          port("start", F32, [2, 1, 1])],
         [port("history", F32, [2, 3, 1, 1]), port("final", F32, [2, 1, 1])],
         [[[[v] for v in row] for row in frames], [[[0], [0], [1]]], [[[0], [0], [0]]], [[[v]] for v in start]],
         [histories, finals], input_slots=["x", "w", "r", "", "", "start"], slots=["history", "final"],
         direction="reverse", hidden_size=1, layout=1)


def write_fifth_batch(save):
    pool_input = [[[[1, 8, 90, 3], [99, 99, 99, 99], [7, 4, 91, 9]],
                   [[1, 2, 90, 6], [99, 99, 99, 99], [8, 7, 90, 5]]]]
    save("maxpool10_dilated_column_major", "MaxPool", 10, [port("x", F32, [1, 2, 3, 4])],
         [port("y", F32, [1, 2, 1, 2]), port("indices", I64, [1, 2, 1, 2])],
         [pool_input], [[[[[8, 9]], [[8, 6]]]], [[[[3, 11]], [[14, 21]]]]], slots=["y", "indices"],
         kernel_shape=[2, 2], dilations=[2, 1], strides=[2, 3], ceil_mode=1, storage_order=1)

    large = float(2 ** 54 + 4)
    save("mod10_broadcast_fmod", "Mod", 10, [port("a", F64, [None, 1]), port("b", F64, [3])],
         port("y", F64, [None, 3]), [[[-5.5], [5.5]], [3., -3., 2.]], [[-2.5, -2.5, -1.5], [2.5, 2.5, 1.5]],
         extra_datasets=(([[[large], [-large]], [3., -3., 2.]], [[2., 2., 0.], [-2., -2., 0.]]),), fmod=1)

    images = [[[[0, 2, 4], [4, 6, 8], [8, 10, 12]]], [[[16, 18, 20], [20, 22, 24], [24, 26, 28]]]]
    save("roialign16_default_half_pixel", "RoiAlign", 16,
         [port("x", F32, [2, 1, 3, 3]), port("rois", F32, [2, 4]), port("batch_indices", I64, [2])],
         port("y", F32, [2, 1, 1, 1]), [images, [[1, 1, 3, 3], [1, 1, 1.5, 1.5]], [1, 0]],
         [[[[25]]], [[[4.5]]]])

    i32 = TensorProto.INT32
    save("scatterelements16_add_aliasing_indices", "ScatterElements", 16,
         [port("data", i32, [2, 3]), port("indices", i32, [2, 3]), port("updates", i32, [2, 3])],
         port("y", i32, [2, 3]), [[[10, 20, 30], [40, 50, 60]], [[-1, 2, 0], [1, -2, 2]],
                                  [[2, 3, -4], [7, 11, 13]]], [[6, 20, 35], [40, 68, 73]], axis=-1, reduction="add")

    complex_type = TensorProto.COMPLEX128
    values = [[1+2j, 3+4j, 5+6j, 7+8j, 9+10j], [11+12j, 13+14j, 15+16j, 17+18j, 19+20j]]
    save("slice10_complex_reverse_and_empty", "Slice", 10,
         [port("x", complex_type, [2, 5]), *(port(name, I64, [1]) for name in ("starts", "ends", "axes", "steps"))],
         port("y", complex_type, [2, None]), [values, [2 ** 63 - 1], [-(2 ** 63)], [-1], [-2]],
         [[9+10j, 5+6j, 1+2j], [19+20j, 15+16j, 11+12j]],
         extra_datasets=(([values, [4], [1], [-1], [2]], [[], []]),))


def write_sixth_batch(save):
    features = [1, 1, 2]
    save("batchnorm7_nonspatial_inference", "BatchNormalization", 7,
         [port("x", F32, [2, 1, 1, 2]), *(port(name, F32, features) for name in ("scale", "bias", "mean", "var"))],
         port("y", F32, [2, 1, 1, 2]),
         [[[[[3, 21]]], [[[5, 29]]]], [[[2, 3]]], [[[0, 1]]], [[[1, 17]]], [[[4, 16]]]],
         [[[[2, 4]]], [[[4, 10]]]], spatial=0, epsilon=0.)

    u64 = TensorProto.UINT64
    sign = 2 ** 63
    save("bitshift11_unsigned_broadcast", "BitShift", 11,
         [port("x", u64, [2, 1]), port("shifts", u64, [3])], port("y", u64, [2, 3]),
         [[[sign + 3], [2 * sign - 1]], [0, 1, 63]],
         [[sign + 3, sign // 2 + 1, 1], [2 * sign - 1, sign - 1, 1]], direction="RIGHT")

    e4m3fn = TensorProto.FLOAT8E4M3FN
    save("castlike21_float8_unsaturated", "CastLike", 21,
         [port("x", F32, [6]), port("like", e4m3fn, [2])], port("y", e4m3fn, [6]),
         [[1.0625, 1.1875, 448, -448, 1000, -1000], [15, -16]],
         [1., 1.25, 448, -448, nan, nan], saturate=0)

    save("reducelogsumexp13_extremes", "ReduceLogSumExp", 13,
         [port("x", F64, [4, 4])], port("y", F64, [4]),
         [[[800, 800, 800, 799], [-inf] * 4, [inf, 1, -inf, 0], [-800] * 4]],
         [800 + log(3 + exp(-1)), -inf, inf, -800 + log(4)], axes=[-1], keepdims=0)

    save("softmaxcrossentropyloss12_weighted_ignore", "SoftmaxCrossEntropyLoss", 12,
         [port("scores", F64, [1, 2, 3]), port("labels", I64, [1, 3]), port("weights", F64, [2])],
         [port("loss", F64, []), port("log_prob", F64, [1, 2, 3])],
         [[[[0, 0, log(7)], [log(3), log(7), 0]]], [[0, -7, 1]], [1, 3]],
         [(log(4) + 3 * log(8)) / 4, [[[-log(4), -log(8), log(7 / 8)], [log(3 / 4), log(7 / 8), -log(8)]]]],
         slots=["loss", "log_prob"], ignore_index=-7, reduction="mean")


def write_seventh_batch(save):
    rows = [[[0, log(2)], [log(3), log(4)]], [[0, 0], [0, log(5)]]]
    normalized = [[[log(.1), log(.2)], [log(.3), log(.4)]],
                  [[log(1 / 8), log(1 / 8)], [log(1 / 8), log(5 / 8)]]]
    save("logsoftmax11_default_flatten", "LogSoftmax", 11,
         [port("x", F64, [2, 2, 2])], port("y", F64, [2, 2, 2]), [rows], normalized)

    frames, initial_c = [[0, 1, -1], [1, .5, 0]], [.5, -.5]
    histories, final_c = [], []
    for row, c in zip(frames, initial_c, strict=True):
        steps = []
        for value in row:
            i = 1 / (1 + exp(-.5 * c))
            f = 1 / (1 + exp(-.25 * c))
            c = f * c + i * tanh(value)
            steps.append([[tanh(c) / (1 + exp(-c))]])
        histories.append(steps)
        final_c.append([[c]])
    save("lstm14_batch_major_peepholes", "LSTM", 14,
         [port("x", F32, [2, 3, 1]), port("w", F32, [1, 4, 1]), port("r", F32, [1, 4, 1]),
          port("start", F32, [2, 1, 1]), port("p", F32, [1, 3])],
         [port("history", F32, [2, 3, 1, 1]), port("cell", F32, [2, 1, 1])],
         [[[[v] for v in row] for row in frames], [[[0], [0], [0], [1]]], [[[0]] * 4],
          [[[v]] for v in initial_c], [[.5, 1, .25]]],
         [histories, final_c], input_slots=["x", "w", "r", "", "", "", "start", "p"],
         slots=["history", "", "cell"], hidden_size=1, layout=1)

    pooled, indices = [[[-2, 7]]], [[[1, 3]]]
    save("maxunpool9_explicit_shape_overrides_pads", "MaxUnpool", 9,
         [port("x", F32, [1, 1, 2]), port("indices", I64, [1, 1, 2]), port("shape", I64, [3])],
         port("y", F32, [1, 1, None]), [pooled, indices, [1, 1, 4]], [[[0, -2, 0, 7]]],
         extra_datasets=(([pooled, indices, [1, 1, 5]], [[[0, -2, 0, 7, 0]]]),),
         kernel_shape=[2], strides=[2], pads=[1, 0])

    save("nonzero9_complex_scalar", "NonZero", 9,
         [port("x", TensorProto.COMPLEX64, [])], port("indices", I64, [0, None]),
         [1j], np.empty((0, 1), dtype=np.int64),
         extra_datasets=(([complex(-0., -0.)], np.empty((0, 0), dtype=np.int64)),))

    magnitude = 250001
    save("pow12_mixed_integer_exact", "Pow", 12,
         [port("x", I64, [2, 1]), port("n", TensorProto.INT32, [3])], port("y", I64, [2, 3]),
         [[[magnitude], [-magnitude]], [0, 1, 3]],
         [[1, magnitude, magnitude ** 3], [1, -magnitude, -(magnitude ** 3)]])


def write_eighth_batch(save):
    save("averagepool10_partial_ceil_window", "AveragePool", 10,
         [port("x", F32, [1, 1, None])], port("y", F32, [1, 1, 2]),
         [[[[2, 4, 8, 16]]]], [[[14 / 3, 12]]],
         extra_datasets=(([[[[2, 4, 8, 16, 32]]]], [[[14 / 3, 56 / 3]]]),),
         kernel_shape=[3], strides=[2], ceil_mode=1, count_include_pad=1)

    text = TensorProto.STRING
    data = [["a\0", "", "猫"], ["čaj", "β", "🫖"]]
    save("gather11_rank_two_text_indices", "Gather", 11,
         [port("x", text, [2, 3]), port("i", TensorProto.INT32, [2, None])], port("y", text, [2, 2, None]),
         [data, [[-1, -3], [1, -1]]], [[["猫", "a\0"], ["", "猫"]], [["🫖", "čaj"], ["β", "🫖"]]],
         extra_datasets=(([data, [[], []]], [[[], []], [[], []]]),), axis=-1)

    save("reshape1_attribute_copies_runtime_extent", "Reshape", 1,
         [port("x", F64, [None, 2, 2])], port("y", F64, [None, 4]),
         [[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]], [[1, 2, 3, 4], [5, 6, 7, 8]],
         extra_datasets=(([[[[9, 8], [7, 6]]]], [[9, 8, 7, 6]]),), shape=[0, -1])

    i4 = TensorProto.INT4
    save("transpose21_packed_int4_default", "Transpose", 21,
         [port("x", i4, [1, 3, 5])], port("y", i4, [5, 3, 1]),
         [[[[-8, -7, -6, -5, -4], [-3, -2, -1, 0, 1], [2, 3, 4, 5, 7]]]],
         [[[-8], [-3], [2]], [[-7], [-2], [3]], [[-6], [-1], [4]], [[-5], [0], [5]], [[-4], [1], [7]]])

    def probabilities(logits):
        weights = [exp(x) for x in logits]
        total = sum(weights)
        return [weight / total for weight in weights]

    true_scores = probabilities([2.25, 1, -.5])
    false_scores = probabilities([.25, 2, -.5])
    save("treeensembleclassifier1_softmax_missing_route", "TreeEnsembleClassifier", 1,
         [port("x", F32, [3, 1])], [port("label", text, [3]), port("scores", F32, [3, 3])],
         [[[-1], [0], [nan]]], [["žába", "中", "žába"], [true_scores, false_scores, true_scores]],
         domain=DOMAIN, slots=["label", "scores"], classlabels_strings=["žába", "中", "čaj"], post_transform="SOFTMAX",
         base_values=[.25, 0., .5], nodes_treeids=[0, 0, 0], nodes_nodeids=[0, 1, 2], nodes_featureids=[0, 0, 0],
         nodes_modes=["BRANCH_LT", "LEAF", "LEAF"], nodes_values=[0., 0., 0.],
         nodes_truenodeids=[1, 0, 0], nodes_falsenodeids=[2, 0, 0], nodes_missing_value_tracks_true=[1, 0, 0],
         class_treeids=[0] * 6, class_nodeids=[1, 1, 1, 2, 2, 2], class_ids=[0, 1, 2] * 2,
         class_weights=[2., 1., -1., 0., 2., -1.])


def write_ninth_batch(save):
    save("isinf10_negative_only", "IsInf", 10,
         [port("x", F64, [6])], port("y", TensorProto.BOOL, [6]),
         [[-inf, inf, nan, -1e308, 1e308, -0.]], [True, False, False, False, False, False], detect_positive=0)

    logits = [-1000., -8., -1., 0., 1., 8., 1000.]
    save("mish18_signed_large_and_central", "Mish", 18,
         [port("x", F64, [7])], port("y", F64, [7]), [logits],
         [x * tanh(max(x, 0.) + log1p(exp(-abs(x)))) for x in logits])

    log_probs = [[[[-log(4), 0.], [-log(2), -log(8)]],
                  [[-log(4), -inf], [-log(2), log(5 / 8)]],
                  [[-log(2), -inf], [-inf, -log(4)]]]]
    save("negativeloglikelihoodloss12_weighted_spatial_none", "NegativeLogLikelihoodLoss", 12,
         [port("x", F64, [1, 3, 2, 2]), port("labels", TensorProto.INT32, [1, 2, 2]), port("weights", F64, [3])],
         port("y", F64, [1, 2, 2]), [log_probs, [[[1, 99], [2, 0]]], [1., 4., 2.]],
         [[[4 * log(4), 0.], [inf, log(8)]]], reduction="none", ignore_index=99)

    f4 = TensorProto.FLOAT4E2M1
    data = [[[-6, 1.5]], [[-.5, 4]]]
    widths = [1, 0, 0, 1]
    save("pad23_float4_default_value_dynamic_axes", "Pad", 23,
         [port("x", f4, [2, 1, 2]), port("pads", I64, [4]), port("axes", TensorProto.INT32, [2])],
         port("y", f4, [3, 1, 3]), [data, widths, [-1, 0]], [[[0, -6, 1.5]], [[0, -.5, 4]], [[0, 0, 0]]],
         extra_datasets=(([data, widths, [0, -1]], [[[0, 0, 0]], [[-6, 1.5, 0]], [[-.5, 4, 0]]]),),
         input_slots=["x", "pads", "", "axes"], ir_version=11)

    f16 = TensorProto.FLOAT16
    save("prelu7_per_channel_slopes", "PRelu", 7,
         [port("x", f16, [2, 2, 3]), port("slope", f16, [2, 1])], port("y", f16, [2, 2, 3]),
         [[[[-4, 0, 3], [3, -4, 0]], [[2, -8, 0], [-1, 0, 4]]], [[.25], [-2]]],
         [[[-1, 0, 3], [3, 8, 0]], [[2, -2, 0], [2, 0, 4]]])


def write_tenth_batch(save):
    text = TensorProto.STRING
    words = ["", "čaj\0猫", "🫖"]
    save("constant12_utf8_string_list", "Constant", 12, [], port("y", text, [3]),
         [], words, value_strings=words)

    pivot = 2 ** 53
    lhs = [[[pivot - 1, pivot], [pivot + 1, pivot], [pivot, -pivot - 1]],
           [[pivot, pivot - 1], [pivot + 2, pivot + 1], [-pivot - 1, -pivot]]]
    save("equal1_legacy_axis_int64", "Equal", 1,
         [port("a", I64, [2, 3, 2]), port("b", I64, [3])], port("y", TensorProto.BOOL, [2, 3, 2]),
         [lhs, [pivot - 1, pivot + 1, -pivot - 1]],
         [[[True, False], [True, False], [False, True]], [[False, True], [False, True], [True, False]]],
         axis=1, broadcast=1)

    u64 = TensorProto.UINT64
    sign, limit = 2 ** 63, 2 ** 64 - 1
    save("reducemax12_uint64_kept_axes", "ReduceMax", 12,
         [port("x", u64, [2, 2, 2])], port("y", u64, [1, 2, 1]),
         [[[[sign - 1, sign + 1], [sign + 19, 0]], [[1, 2], [limit, limit - 1]]]],
         [[[sign + 1], [limit]]], axes=[-1, 0])

    c128 = TensorProto.COMPLEX128
    values = [[[1+2j, 3+4j], [5+6j, 7+8j]], [[9+10j, 11+12j], [13+14j, 15+16j]]]
    replacements = [[-17+18j, 19-20j], [21+22j, -23-24j]]
    save("scatternd13_complex_suffix_replacement", "ScatterND", 13,
         [port("x", c128, [2, 2, 2]), port("i", I64, [None, 2]), port("updates", c128, [None, 2])],
         port("y", c128, [2, 2, 2]), [values, [[-1, 0], [0, -1]], replacements],
         [[values[0][0], replacements[1]], [replacements[0], values[1][1]]],
         extra_datasets=(([values, np.empty((0, 2), dtype=np.int64), np.empty((0, 2), dtype=np.complex128)], values),))

    bf16 = TensorProto.BFLOAT16
    save("spacetodepth13_bfloat16_block_then_channel", "SpaceToDepth", 13,
         [port("x", bf16, [1, 2, 2, 4])], port("y", bf16, [1, 8, 1, 2]),
         [[[[[1, 2, 3, 4], [5, 6, 7, 8]], [[11, 12, 13, 14], [15, 16, 17, 18]]]]],
         [[[[1, 3]], [[11, 13]], [[2, 4]], [[12, 14]], [[5, 7]], [[15, 17]], [[6, 8]], [[16, 18]]]], blocksize=2)


def write_eleventh_batch(save):
    u64 = TensorProto.UINT64
    sign = 2 ** 63
    save("argmin11_unsigned_first_tie", "ArgMin", 11,
         [port("x", u64, [None, 4])], port("y", I64, [None]),
         [[[sign + 1, sign, sign, sign + 2], [sign - 1, sign, sign - 1, 0]]], [1, 3],
         extra_datasets=(([np.empty((0, 4), dtype=np.uint64)], []),), axis=-1, keepdims=0)

    save("cast1_legacy_bool_name", "Cast", 1,
         [port("x", F64, [6])], port("y", TensorProto.BOOL, [6]),
         [[-2.25, -0., 0., 1e-300, -1e-300, 3.5]], [True, False, False, True, True, True], to="BOOL")

    f4 = TensorProto.FLOAT4E2M1
    rows = [[0, -.5, 1.5], [-2, 4, -6]]
    save("flatten23_float4_zero_prefix_product", "Flatten", 23,
         [port("x", f4, [None, 2, 3])], port("y", f4, [None, 3]), [[rows]], rows,
         extra_datasets=(([np.empty((0, 2, 3))], np.empty((0, 3))),), axis=-1, ir_version=11)

    save("lppool18_dilated_same_lower", "LpPool", 18,
         [port("x", F64, [1, 1, 4])], port("y", F64, [1, 1, 2]),
         [[[[1, -2, 99, -3]]]], [[[2, 35 ** (1 / 3)]]],
         auto_pad="SAME_LOWER", kernel_shape=[2], strides=[2], dilations=[2], p=3)

    bf16 = TensorProto.BFLOAT16
    sample = Random(103)
    draws = [[sample.uniform(-3.5, 2.25) for _ in range(32)] for _ in range(16)]
    save("randomuniform22_bfloat16_shifted_interval", "RandomUniform", 22,
         [], port("y", bf16, [16, 32]), [], draws, dtype=bf16, shape=[16, 32], low=-3.5, high=2.25, seed=-2.5)


def write_twelfth_batch(save):
    c64 = TensorProto.COMPLEX64
    head, middle, tail = [[1+2j, 3+4j], [5+6j, 7+8j]], [[9+10j], [11+12j]], [[-1+2j], [3-4j]]
    save("concat11_complex_variadic_dynamic_middle", "Concat", 11,
         [port("head", c64, [2, 2]), port("middle", c64, [2, None]), port("tail", c64, [2, 1])],
         port("y", c64, [2, None]), [head, middle, tail],
         [[1+2j, 3+4j, 9+10j, -1+2j], [5+6j, 7+8j, 11+12j, 3-4j]],
         extra_datasets=(([head, [[], []], tail], [[1+2j, 3+4j, -1+2j], [5+6j, 7+8j, 3-4j]]),), axis=-1)

    boolean = TensorProto.BOOL
    save("lessorequal12_unordered_broadcast", "LessOrEqual", 12,
         [port("a", F32, [4, 1]), port("b", F32, [4])], port("y", boolean, [4, 4]),
         [[[-inf], [-0.], [inf], [nan]], [-inf, 0., inf, nan]],
         [[True, True, True, False], [False, True, True, False], [False, False, True, False], [False] * 4])

    frames = [.5, -1., 2.]
    histories, final_hidden, final_cell = [], [], []
    for scale, cell, steps in ((1, .25, frames), (-1, -.5, reversed(frames))):
        history = []
        for value in steps:
            cell = (cell + tanh(scale * value)) / 2
            history.append([[tanh(cell) / 2]])
        histories.append(history if scale == 1 else history[::-1])
        final_hidden.append(history[-1])
        final_cell.append([[cell]])
    save("lstm7_bidirectional_sequence_major", "LSTM", 7,
         [port("x", F64, [3, 1, 1]), port("w", F64, [2, 4, 1]), port("r", F64, [2, 4, 1]),
          port("start", F64, [2, 1, 1])],
         [port("history", F64, [3, 2, 1, 1]), port("hidden", F64, [2, 1, 1]), port("cell", F64, [2, 1, 1])],
         [[[[v]] for v in frames], [[[0], [0], [0], [1]], [[0], [0], [0], [-1]]], [[[0]] * 4] * 2, [[[.25]], [[-.5]]]],
         [list(zip(*histories, strict=True)), final_hidden, final_cell],
         input_slots=["x", "w", "r", "", "", "", "start"], slots=["history", "hidden", "cell"],
         direction="bidirectional", hidden_size=1)

    flags = [True, False, False, True, False]
    save("pad13_bool_crop_before_reflect", "Pad", 13,
         [port("x", boolean, [5]), port("pads", I64, [2])], port("y", boolean, [None]),
         [flags, [-1, 2]], [False, False, True, False, True, False],
         extra_datasets=(([flags, [2, -2]], [False, False, True, False, False]),), mode="reflect")

    save("thresholdedrelu10_negative_strict_cutoff", "ThresholdedRelu", 10,
         [port("x", F32, [8])], port("y", F32, [8]),
         [[-inf, -1., -.5, -.25, 0., .5, inf, nan]], [0., 0., 0., -.25, 0., .5, inf, 0.], alpha=-.5)


def write_thirteenth_batch(save):
    c64 = TensorProto.COMPLEX64
    data = [[1+2j, 3+4j], [5+6j, 7+8j]]
    save("compress9_complex_flattened_prefix", "Compress", 9,
         [port("x", c64, [2, 2]), port("condition", TensorProto.BOOL, [None])], port("y", c64, [None]),
         [data, [False, True, True]], [3+4j, 5+6j], extra_datasets=(([data, []], []),))

    f16 = TensorProto.FLOAT16
    values = [[-2, 0, 1.5], [3, -4, .25]]
    save("dropout6_zero_ratio_numeric_mask", "Dropout", 6,
         [port("x", f16, [2, 3])], [port("y", f16, [2, 3]), port("mask", f16, [2, 3])],
         [values], [values, [[1, 1, 1], [1, 1, 1]]], slots=["y", "mask"], ratio=0.)

    bf16 = TensorProto.BFLOAT16
    sample = Random(107)
    draws = [[sample.normalvariate(-2., .75) for _ in range(16)] for _ in range(32)]
    save("randomnormal22_bfloat16_shifted_scaled", "RandomNormal", 22,
         [], port("y", bf16, [32, 16]), [], draws, dtype=bf16, shape=[32, 16], mean=-2., scale=.75, seed=3.25)

    save("reduceprod13_bfloat16_empty_axis", "ReduceProd", 13,
         [port("x", bf16, [2, None, 2])], port("y", bf16, [2, 2]),
         [[[[2, -1], [-3, 4], [2, 0]], [[-2, 2], [-2, 3], [2, 4]]]], [[-12, 0], [8, 24]],
         extra_datasets=(([np.empty((2, 0, 2))], [[1, 1], [1, 1]]),), axes=[1], keepdims=0)

    scores = [[[800, 800 + log(2)], [800 + log(3), 800 + log(4)]],
              [[-800, -800], [-800, -800 + log(5)]]]
    save("softmax11_negative_axis_large_logits", "Softmax", 11,
         [port("x", F64, [2, 2, 2])], port("y", F64, [2, 2, 2]),
         [scores], [[[.1, .2], [.3, .4]], [[1 / 8, 1 / 8], [1 / 8, 5 / 8]]], axis=-2)


def write_fourteenth_batch(save):
    u16 = TensorProto.UINT16
    save("cast6_unsigned_truncation", "Cast", 6,
         [port("x", F64, [7])], port("y", u16, [7]),
         [[0., 2 ** -10, 1.99, 256 - 2 ** -30, 32768.75, 65535 - 2 ** -20, 65535.]],
         [0, 0, 1, 255, 32768, 65534, 65535], to=u16)

    save("hardsigmoid1_negative_slope", "HardSigmoid", 1,
         [port("x", F64, [9])], port("y", F64, [9]),
         [[-inf, -4., -3., -1., 0., 1., 4., inf, nan]],
         [1., 1., 1., .5, .25, 0., 0., 0., nan], alpha=-.25, beta=.25)

    text = TensorProto.STRING
    sequence_port = helper.make_tensor_sequence_value_info

    def sequence(name, members):
        return SequenceProto(name=name, elem_type=SequenceProto.TENSOR,
                             tensor_values=[tensor("", text, member) for member in members])

    members = [["čaj\0猫"], [], ["", "🫖"]]
    save("identity14_text_sequence_empty_members", "Identity", 14,
         [sequence_port("x", text, [None])], sequence_port("y", text, [None]),
         [sequence("x", members)], sequence("y", members),
         extra_datasets=(([sequence("x", [])], sequence("y", [])),))

    u64 = TensorProto.UINT64
    sign = 2 ** 63
    save("min12_variadic_unsigned_broadcast", "Min", 12,
         [port("a", u64, [2, 1]), port("b", u64, [3]), port("c", u64, [1, 3])], port("y", u64, [2, 3]),
         [[[sign + 5], [sign - 1]], [sign + 6, 3, sign - 2], [[sign + 4, sign + 9, sign + 8]]],
         [[sign + 4, 3, sign - 2], [sign - 1, 3, sign - 2]])

    magnitude = 100000001
    save("reducesumsquare13_int64_nonadjacent_axes", "ReduceSumSquare", 13,
         [port("x", I64, [2, 2, 2])], port("y", I64, [2]),
         [[[[magnitude, -2], [3, -4]], [[1, -1], [5, 0]]]],
         [magnitude ** 2 + 6, 50], axes=[-1, 0], keepdims=0)


def write_fifteenth_batch(save):
    a = [[[2., -6.], [8., -4.]], [[1., 0.], [-1., 0.]]]
    save("div1_middle_axis_signed_zero_divisor", "Div", 1,
         [port("a", F64, [2, 2, 2]), port("b", F64, [2])], port("y", F64, [2, 2, 2]),
         [a, [2., -4.]], [[[1., -3.], [-2., 1.]], [[.5, 0.], [.25, 0.]]],
         extra_datasets=(([a, [-0., 0.]], [[[-inf, inf], [inf, -inf]], [[-inf, nan], [-inf, nan]]]),),
         broadcast=1, axis=1)

    x = [-inf, -3., -1.25, -.03125, 0., .03125, .5, 1.25, inf, nan]
    save("erf9_double_center_and_tails", "Erf", 9,
         [port("x", F64, [10])], port("y", F64, [10]), [x], [erf(value) for value in x])

    e8m0 = TensorProto.FLOAT8E8M0
    data = [[[2 ** -10, .25], [.5, 1]], [[2, 8], [2 ** 30, nan]]]
    save("flatten24_e8m0_zero_split", "Flatten", 24,
         [port("x", e8m0, [2, 2, 2])], port("y", e8m0, [1, 8]),
         [data], [[2 ** -10, .25, .5, 1, 2, 8, 2 ** 30, nan]], axis=0, ir_version=12)

    save("lppool11_l1_asymmetric_spatial_pads", "LpPool", 11,
         [port("x", F32, [1, 1, 2, 3])], port("y", F32, [1, 1, 2, 2]),
         [[[[[-2, 3, 7], [4, -5, 8]]]]], [[[[5, 7], [14, 15]]]],
         kernel_shape=[2, 2], strides=[1, 2], pads=[1, 0, 0, 1], p=1)

    sign = 2 ** 63
    save("reducemean11_signed_exact_mean", "ReduceMean", 11,
         [port("x", I64, [2, 2, 2])], port("y", I64, [2]),
         [[[[sign - 5, sign - 3], [-4, -3]], [[sign - 7, sign - 9], [-2, 0]]]],
         [sign - 6, -2], axes=[-1, 0], keepdims=0)


def write_sixteenth_batch(save):
    alpha = 1024.
    x = [-inf, -1024., -.125, -(2 ** -16), 0., 2 ** -16, 2., inf, nan]
    save("celu12_large_alpha_near_zero", "Celu", 12,
         [port("x", F32, [9])], port("y", F32, [9]), [x],
         [alpha * expm1(value / alpha) if value < 0 else value for value in x], alpha=alpha)

    save("clip1_asymmetric_attribute_bounds", "Clip", 1,
         [port("x", F64, [8])], port("y", F64, [8]),
         [[-inf, -1e308, -.25, -.125, 3.5, 1e308, inf, nan]],
         [-.25, -.25, -.25, -.125, 3.5, 3.5, 3.5, nan], min=-.25, max=3.5)

    c128 = TensorProto.COMPLEX128
    packed = [1+2j, -3+4j, 5-6j, 7+8j, -9-10j, 11+12j, 13-14j, -15+16j]
    save("depthtospace13_complex_dcr_default", "DepthToSpace", 13,
         [port("x", c128, [1, 8, 1, 1])], port("y", c128, [1, 2, 2, 2]),
         [[[[[v]] for v in packed]]],
         [[[[1+2j, 5-6j], [-9-10j, 13-14j]], [[-3+4j, 7+8j], [11+12j, -15+16j]]]], blocksize=2)

    u64 = TensorProto.UINT64
    sign = 2 ** 63
    save("reducel113_unsigned_and_empty_axis", "ReduceL1", 13,
         [port("x", u64, [2, None])], port("y", u64, [2, 1]),
         [[[sign + 5, 7], [sign - 9, 6]]], [[sign + 12], [sign - 3]],
         extra_datasets=(([np.empty((2, 0), dtype=np.uint64)], [[0], [0]]),), axes=[-1])

    u4 = TensorProto.UINT4
    save("size21_uint4_logical_element_count", "Size", 21,
         [port("x", u4, [None, 3])], port("y", I64, []),
         [[[1, 8, 15], [0, 2, 7], [6, 9, 13]]], 9,
         extra_datasets=(([np.empty((0, 3))], 0),))


def write_seventeenth_batch(save):
    i4 = TensorProto.INT4
    data = [[[-8, 7, -1]], [[0, 1, -3]], [[5, -6, 2]]]
    save("flatten21_int4_axis_at_rank", "Flatten", 21,
         [port("x", i4, [None, 1, 3])], port("y", i4, [None, 1]),
         [data], [[-8], [7], [-1], [0], [1], [-3], [5], [-6], [2]],
         extra_datasets=(([np.empty((0, 1, 3))], np.empty((0, 1))),), axis=3)

    f16 = TensorProto.FLOAT16
    save("globallppool2_half_finite_large_norm", "GlobalLpPool", 2,
         [port("x", f16, [2, 2, 2, 2])], port("y", f16, [2, 2, 1, 1]),
         [[[[[-300, 400], [0, 0]], [[-4, 3], [0, 0]]], [[[0, -5], [12, 0]], [[-6, 0], [0, 8]]]]],
         [[[[500]], [[5]]], [[[13]], [[10]]]])

    save("prelu1_legacy_channel_vector", "PRelu", 1,
         [port("x", F64, [1, 2, 1, 3]), port("slope", F64, [2])], port("y", F64, [1, 2, 1, 3]),
         [[[[[-4, 0, 3]], [[3, -4, -1]]]], [.5, -2.]], [[[[-2, 0, 3]], [[3, 8, 2]]]])

    bf16 = TensorProto.BFLOAT16
    save("reducelogsum13_sum_then_log_domain", "ReduceLogSum", 13,
         [port("x", bf16, [4, None])], port("y", bf16, [4]),
         [[[2, -1, 7], [1, -1, 0], [-2, 1, -1], [inf, 2, 1]]], [log(8), -inf, nan, inf],
         extra_datasets=(([np.empty((4, 0))], [-inf] * 4),), axes=[-1], keepdims=0)

    save("shape1_text_zero_extent_keeps_tail", "Shape", 1,
         [port("x", TensorProto.STRING, [None, 2, None])], port("y", I64, [3]),
         [[[["a", "b"], ["c", "d"]]]], [1, 2, 2],
         extra_datasets=(([np.empty((0, 2, 5), dtype=object)], [0, 2, 5]),))


def write_eighteenth_batch(save):
    boolean = TensorProto.BOOL
    flags = [[True, False, True], [False, True, True]]
    save("and1_legacy_leading_axis", "And", 1,
         [port("a", boolean, [2, 3]), port("b", boolean, [2])], port("y", boolean, [2, 3]),
         [flags, [True, False]], [[True, False, True], [False, False, False]],
         extra_datasets=(([flags, [False, True]], [[False, False, False], [False, True, True]]),),
         broadcast=1, axis=0)

    f16 = TensorProto.FLOAT16
    save("mean8_half_multidirectional_broadcast", "Mean", 8,
         [port("a", f16, [2, 1]), port("b", f16, [3]), port("c", f16, [1, 3])], port("y", f16, [2, 3]),
         [[[49152], [-49152]], [49152, 0, -49152], [[24576, 12288, -24576]]],
         [[40960, 20480, -8192], [8192, -12288, -40960]])

    pivot = 2 ** 53
    save("prelu9_int64_broadcast_exact", "PRelu", 9,
         [port("x", I64, [2, 3]), port("slope", I64, [3])], port("y", I64, [2, 3]),
         [[[-pivot - 3, -3, -5], [pivot + 5, -1, 8]], [-1, 0, 2]],
         [[pivot + 3, 0, -10], [pivot + 5, 0, 8]])

    save("reducel213_integer_nonperfect_and_empty", "ReduceL2", 13,
         [port("x", I64, [4, None])], port("y", I64, [4]),
         [[[1, 1], [3, 4], [-7, 1], [2, -2]]], [1, 5, 7, 2],
         extra_datasets=(([np.empty((4, 0), dtype=np.int64)], [0] * 4),), axes=[-1], keepdims=0)

    save("size1_complex_scalar_is_one", "Size", 1,
         [port("x", TensorProto.COMPLEX64, [])], port("y", I64, []),
         [0j], 1, extra_datasets=(([complex(nan, inf)], 1),))


def write_historical_contract_witnesses(save):
    save("concat1_implicit_axis", "Concat", 1,
         [port("a", F32, [2, 1]), port("b", F32, [2, 2])], port("y", F32, [2, 3]),
         [[[10], [20]], [[1, 2], [3, 4]]], [[10, 1, 2], [20, 3, 4]])

    save("dropout1_inference_ignores_ratio", "Dropout", 1,
         [port("x", F32, [4])], port("y", F32, [4]),
         [[2, -4, 8, 16]], [2, -4, 8, 16], is_test=2, ratio=.75)

    complex64 = TensorProto.COMPLEX64
    data = np.arange(12, dtype=np.float32) + 1j * np.arange(-12, 0, dtype=np.float32)
    save("flatten11_complex_negative_axis", "Flatten", 11,
         [port("x", complex64, [2, 2, 3])], port("y", complex64, [4, 3]),
         [data.reshape(2, 2, 3)], data.reshape(4, 3), axis=-1)

    bf16, boolean = TensorProto.BFLOAT16, TensorProto.BOOL
    save("isnan13_bfloat16_not_infinity", "IsNaN", 13,
         [port("x", bf16, [6])], port("y", boolean, [6]),
         [[nan, -inf, 0, inf, -1.5, -nan]], [True, False, False, False, False, True])

    uint8 = TensorProto.UINT8
    save("reducemin12_unsigned_extrema", "ReduceMin", 12,
         [port("x", uint8, [2, 3])], port("y", uint8, [2]),
         [[[255, 7, 128], [250, 137, 231]]], [7, 137], axes=[-1], keepdims=0)

    save("reducemin13_bfloat16_empty_identity", "ReduceMin", 13,
         [port("x", bf16, [2, None])], port("y", bf16, [2]),
         [[[-1.5, 2], [5, 4]]], [-1.5, 4],
         extra_datasets=(([np.empty((2, 0), dtype=np.float32)], [inf, inf]),),
         axes=[-1], keepdims=0)

    pivot = 2 ** 53
    save("reducesum11_negative_attribute_axis", "ReduceSum", 11,
         [port("x", I64, [2, 2, 2])], port("y", I64, [2, 2, 1]),
         [[[[pivot, 1], [pivot, -pivot + 3]], [[-8, 2], [5, 17]]]],
         [[[pivot + 1], [3]], [[-6], [22]]], axes=[-1])

    text = TensorProto.STRING
    words = [["a", "b", "c"], ["x", "y", "z"]]
    save("scatterelements11_text_replacement", "ScatterElements", 11,
         [port("data", text, [2, 3]), port("indices", I64, [1, None]), port("updates", text, [1, None])],
         port("y", text, [2, 3]), [words, [[-1, 0]], [["猫", "ž"]]], [["ž", "b", "猫"], words[1]],
         extra_datasets=(([words, np.empty((1, 0), dtype=np.int64), np.empty((1, 0), dtype=object)], words),),
         axis=-1)

    # Center both branches so the oracle tolerance distinguishes even the small v1→v6 default changes.
    alpha, gamma = (float(np.float32(v)) for v in (1.6732, 1.0507))
    save("selu1_historical_defaults", "Selu", 1,
         [port("x", F64, [2])], [port("y", F64, [2])], [[-100, 2]], [[0, 0]], slots=["activated"],
         tail=(helper.make_node("Sub", ["activated", "baseline"], ["y"]),),
         initializers=(tensor("baseline", F64, [-alpha * gamma, 2 * gamma]),))


def write_order_and_shape_witnesses(save):
    u64 = TensorProto.UINT64
    sign = 2 ** 63
    max_u64 = 2 ** 64 - 1
    prefix = [[max_u64, max_u64, 3], [sign + 1, 2, sign + 4]]
    save("cumsum14_uint64_reverse_exclusive", "CumSum", 14,
         [port("x", u64, [2, 3]), port("axis", I64, [])], port("y", u64, [2, 3]),
         [prefix, -1], [[2, 3, 0], [sign + 6, sign + 4, 0]],
         extra_datasets=(([prefix, 0], [prefix[1], [0, 0, 0]]),), exclusive=1, reverse=1)

    pivot = 2 ** 53
    candidates = [[sign + 5, pivot + 2, pivot + 1, pivot + 1, 0],
                  [max_u64, sign + 2, sign + 1, sign + 1, sign + 3]]
    save("topk24_uint64_smallest_runtime_tie", "TopK", 24,
         [port("x", u64, [2, 5]), port("k", I64, [1])],
         [port("values", u64, [2, None]), port("indices", I64, [2, None])],
         [candidates, [2]], [[[0, pivot + 1], [sign + 1, sign + 1]], [[4, 2], [2, 3]]],
         extra_datasets=(([candidates, [4]], [
             [[0, pivot + 1, pivot + 1, pivot + 2], [sign + 1, sign + 1, sign + 2, sign + 3]],
             [[4, 2, 3, 1], [2, 3, 1, 4]]]),),
         slots=["values", "indices"], axis=-1, largest=0, sorted=1)

    columns = [[sign + 1, 0, sign + 1, 0, sign + 1], [9, max_u64, 9, 1, 7]]
    repeated = [[max_u64] * 5, [3] * 5]
    save("unique28_uint64_lexicographic_columns", "Unique", 28,
         [port("x", u64, [2, 5])], [port("values", u64, [2, None]), port("first", I64, [None]),
                                  port("inverse", I64, [5]), port("counts", I64, [None])],
         [columns], [[[0, 0, sign + 1, sign + 1], [1, max_u64, 7, 9]], [3, 1, 4, 0], [3, 1, 3, 0, 2], [1, 1, 1, 2]],
         extra_datasets=(([repeated], [[[max_u64], [3]], [0], [0] * 5, [5]]),),
         slots=["values", "first", "inverse", "counts"], ir_version=14, axis=-1, sorted=1)

    c64 = TensorProto.COMPLEX64
    data = [[[1+11j, 2+12j], [3+13j, 4+14j], [5+15j, 6+16j]],
            [[7+17j, 8+18j], [9+19j, 10+20j], [11+21j, 12+22j]]]
    save("gathernd13_complex_batched_slices", "GatherND", 13,
         [port("x", c64, [2, 3, 2]), port("indices", I64, [2, None, 1])], port("y", c64, [2, None, 2]),
         [data, [[[-1], [0]], [[0], [-2]]]], [[data[0][2], data[0][0]], [data[1][0], data[1][1]]],
         extra_datasets=(([data, np.empty((2, 0, 1), dtype=np.int64)], np.empty((2, 0, 2), dtype=np.complex64)),),
         batch_dims=1)

    text = TensorProto.STRING
    delimiter = "🐱::"
    save("stringsplit20_multicodepoint_delimiter_runtime_width", "StringSplit", 20,
         [port("x", text, [4])], [port("tokens", text, [4, None]), port("counts", I64, [4])],
         [[f"猫{delimiter}{delimiter}β{delimiter}δ", "plain", f"{delimiter}尾", ""]],
         [[["猫", "", f"β{delimiter}δ"], ["plain", "", ""], ["", "尾", ""], ["", "", ""]], [3, 1, 2, 1]],
         extra_datasets=(([["単", "x", "", "π"]], [[["単"], ["x"], [""], ["π"]], [1, 1, 1, 1]]),),
         slots=["tokens", "counts"], delimiter=delimiter, maxsplit=2)


def write_quantization_witnesses(save):
    i8, u8, i32 = TensorProto.INT8, TensorProto.UINT8, TensorProto.INT32
    half = 2 ** 24
    save("quantizelinear28_int32_halfway_exact", "QuantizeLinear", 28,
         [port("x", i32, [8]), port("scale", i32, []), port("zero", i8, [])], port("y", i8, [8]),
         [[half - 1, half, half + 1, 3 * half - 1, 3 * half, 3 * half + 1, -half - 1, -3 * half + 1],
          2 * half, 5], [5, 5, 6, 6, 7, 7, 4, 4], ir_version=14)

    f16 = TensorProto.FLOAT16
    save("quantizelinear23_explicit_half_precision", "QuantizeLinear", 23,
         [port("x", F32, [6]), port("scale", F32, []), port("zero", i8, [])], port("y", i8, [6]),
         [[.5001, -1.4999, 2.5002, -2.5002, 127.75, -160], 1, 3],
         [3, 1, 5, 1, 127, -128], precision=f16)

    i2, e8, bf16 = TensorProto.INT2, TensorProto.FLOAT8E8M0, TensorProto.BFLOAT16
    save("dequantizelinear28_int2_e8m0_partial_block", "DequantizeLinear", 28,
         [port("x", i2, [2, 5]), port("scale", e8, [2, 2]), port("zero", i2, [2, 2])],
         port("y", bf16, [2, 5]),
         [[[-2, -1, 1, 0, -2], [1, 0, -2, 1, -1]], [[2, .25], [.5, 4]], [[-1, 1], [0, -2]]],
         [[-2, 0, 4, -.25, -.75], [.5, 0, -1, 12, 4]], ir_version=14,
         axis=-1, block_size=3, output_dtype=bf16)

    save("qlinearmatmul21_batched_row_column_parameters", "QLinearMatMul", 21,
         [port("a", u8, [2, 2, 3]), port("as", F32, [2, 2, 1]), port("az", u8, [2, 2, 1]),
          port("b", i8, [1, 3, 2]), port("bs", F32, [1, 1, 2]), port("bz", i8, [1, 1, 2]),
          port("ys", F32, []), port("yz", u8, [])], port("y", u8, [2, 2, 2]),
         [[[[11, 12, 9], [20, 23, 21]], [[28, 31, 30], [44, 39, 42]]],
          [[[.5], [1]], [[2], [.25]]], [[[10], [20]], [[30], [40]]],
          [[[-1, 3], [-4, 5], [1, 0]]], [[[.5, 2]]], [[[-3, 2]]], .5, 10],
         [[[8, 28], [11, 38]], [[0, 18], [14, 7]]])

    save("qlinearconv10_grouped_dilated_padding", "QLinearConv", 10,
         [port("x", u8, [1, 2, 1, 4]), port("xs", F32, []), port("xz", u8, []),
          port("w", i8, [2, 1, 1, 2]), port("ws", F32, [2]), port("wz", i8, [2]),
          port("ys", F32, []), port("yz", i8, []), port("bias", i32, [2])],
         port("y", i8, [1, 2, 1, 2]),
         [[[[[13, 15, 11, 10]], [[8, 12, 13, 16]]]], .5, 11,
          [[[[-1, -3]]], [[[5, 4]]]], [.5, 2], [-2, 3], .5, -4, [1, -2]],
         [[[[-6, -1]], [[-6, 6]]]], group=2, auto_pad="SAME_LOWER", dilations=[1, 2], strides=[1, 2])


def write_resampling_witnesses(save):
    save("resize19_symmetric_fractional_scale", "Resize", 19,
         [port("x", F64, [3]), port("scales", F32, [1])], port("y", F64, [None]),
         [[0, 6, 12], [1.5]], [0, 4, 8, 12], input_slots=["x", "", "scales"],
         mode="linear", coordinate_transformation_mode="half_pixel_symmetric",
         extra_datasets=(([[0, 6, 12], [.5]], [6]),))

    image = [[1, 5, 9], [10, 30, 50]]
    save("resize19_reversed_crop", "Resize", 19,
         [port("x", F32, [2, 3]), port("roi", F32, [2]), port("sizes", I64, [1])], port("y", F32, [2, None]),
         [image, [1.25, -.25], [5]], [[99, 8, 5, 2, 99], [99, 45, 30, 15, 99]],
         input_slots=["x", "roi", "", "sizes"], axes=[-1], mode="linear",
         coordinate_transformation_mode="tf_crop_and_resize", extrapolation_value=99.,
         extra_datasets=(([image, [-.5, 1], [1]], [[3], [20]]),))

    # Separable source: the two axes have independent exact Keys kernel weights.
    vertical = np.array([0, 4, 0, 4], dtype=np.float64)
    horizontal = np.array([1, 3], dtype=np.float64)
    save("resize19_anisotropic_cubic_antialias", "Resize", 19,
         [port("x", F64, [4, 2]), port("scales", F32, [2])], port("y", F64, [2, 4]),
         [np.outer(vertical, horizontal), [2, .5]],
         np.outer([396 / 245, 584 / 245], [8 / 11, 213 / 146, 371 / 146, 36 / 11]),
         input_slots=["x", "", "scales"], axes=[-1, 0], mode="cubic", antialias=1, exclude_outside=1)

    # At half a pixel the two central weights are 19/32 and the two outer weights -3/32.
    volume = np.zeros((1, 2, 2, 3, 4), dtype=np.float32)
    volume[0, 0, 1, 0, 1] = 64
    volume[0, 1, 0, 1, 0] = -32
    save("gridsample22_tricubic_zero_taps", "GridSample", 22,
         [port("x", F32, [1, 2, 2, 3, 4]), port("grid", F32, [1, 1, 1, 3, 3])], port("y", F32, [1, 2, 1, 1, 3]),
         [volume, [[[[[-1, -.5, 0], [0, -.5, 0], [-2, -.5, 0]]]]]],
         [[[[[0, 6859 / 512, 0]]], [[[-361 / 32, 1083 / 1024, 1083 / 1024]]]]],
         mode="cubic", padding_mode="zeros", align_corners=1)

    theta = [[[2, 3, 5, 7], [-1, 4, 2, -3], [6, -2, 3, 1]]]
    save("affinegrid20_volumetric_singletons", "AffineGrid", 20,
         [port("theta", F32, [1, 3, 4]), port("size", I64, [5])], port("grid", F32, [1, None, None, None, 3]),
         [theta, [1, 9, 1, 2, 3]],
         [[[[[25 / 6, -13 / 3, -2], [11 / 2, -5, 2], [41 / 6, -17 / 3, 6]],
            [[43 / 6, -1 / 3, -4], [17 / 2, -1, 0], [59 / 6, -5 / 3, 4]]]]],
         extra_datasets=(([theta, [1, 2, 2, 1, 1]], [[[[[4.5, -4, -.5]]], [[[9.5, -2, 2.5]]]]]),))


def write_spatial_window_witnesses(save):
    # Offset groups span two input channels; convolution groups span three.
    x = np.arange(1, 7, dtype=np.float32).reshape(1, 6, 1, 1) * np.array([[1, 2], [3, 4]])
    w = np.array([[1, 2, 3], [4, -1, 2]], dtype=np.float32).reshape(2, 3, 1, 1)
    offsets = np.broadcast_to(np.array([0, 0, .5, -.5, 0, 1]).reshape(1, 6, 1, 1), (1, 6, 2, 2))
    mask = [[[[1, 1], [1, 1]], [[1, 2], [0, 1]], [[1, 1], [2, 1]]]]
    save("deformconv19_crossing_offset_groups", "DeformConv", 19,
         [port("x", F32, [1, 6, 2, 2]), port("w", F32, [2, 3, 1, 1]), port("offset", F32, [1, 6, 2, 2]),
          port("bias", F32, [2]), port("mask", F32, [1, 3, 2, 2])], port("y", F32, [1, 2, 2, 2]),
         [x, w, offsets, [1, -2], mask], [[[[15, 56], [16, 36.75]], [[28, 78], [54, 26]]]],
         group=2, offset_group=3,
         extra_datasets=(([x, w, np.zeros_like(offsets), [1, -2], mask],
                          [[[[15, 47], [16, 57]], [[21, 76], [40, 90]]]]),))

    # Three-dimensional folding: only the width taps overlap; some rows scatter nowhere.
    invalid = complex(nan, nan)
    columns = [[[invalid, invalid, invalid, invalid, 1+2j, 3+4j],
                [invalid, invalid, invalid, 10-1j, 20-2j, 30-3j],
                [invalid, 100+1j, 200+2j, invalid, 400+4j, 500+5j],
                [7-1j, 8-2j, 9-3j, 70-7j, 80-8j, 90-9j]]]
    c128 = TensorProto.COMPLEX128
    save("col2im18_volumetric_complex_dilated", "Col2Im", 18,
         [port("columns", c128, [1, 4, 6]), port("image", I64, [3]), port("block", I64, [3])],
         port("y", c128, [1, 1, 3, 1, 3]), [columns, [3, 1, 3], [2, 1, 2]],
         [[[[[11+1j, 23+2j, 30-3j]], [[107, 208, 9-3j]], [[470-3j, 580-3j, 90-9j]]]]],
         pads=[1, 0, 1, 0, 0, 0], dilations=[2, 1, 1])

    save("convtranspose22_same_odd_crop", "ConvTranspose", 22,
         [port("x", F64, [1, 1, 2, 2]), port("w", F64, [1, 1, 3, 1]), port("bias", F64, [1])],
         [port("upper", F64, [1, 1, 4, 2]), port("lower", F64, [1, 1, 4, 2])],
         [[[[[1, 2], [3, 4]]]], [[[[2], [-1], [3]]]], [-1]],
         [[[[[1, 3], [-2, -3], [8, 13], [-4, -5]]]], [[[[-2, -3], [8, 13], [-4, -5], [8, 11]]]]],
         slots=["upper"], strides=[2, 1], auto_pad="SAME_UPPER",
         tail=(helper.make_node("ConvTranspose", ["x", "w", "bias"], ["lower"],
                                strides=[2, 1], auto_pad="SAME_LOWER"),))

    u8, i8, i32 = TensorProto.UINT8, TensorProto.INT8, TensorProto.INT32
    save("convinteger10_grouped_dilated_nonzero_points", "ConvInteger", 10,
         [port("x", u8, [1, 2, 1, 4]), port("w", i8, [2, 1, 1, 2]), port("xz", u8, []), port("wz", i8, [2])],
         port("y", i32, [1, 2, 1, 3]),
         [[[[[10, 12, 8, 15]], [[7, 10, 14, 9]]]], [[[[-1, 4]]], [[[0, 1]]]], 10, [1, -2]],
         [[[[6, -6, 11]], [[0, 6, -3]]]], group=2, dilations=[1, 2], pads=[0, 1, 0, 0])


def write_shared_schema_witnesses(root, save):
    """Direct witnesses for the history audit's shared schemas, grouped by source opset."""
    audit = Path(__file__).with_name("historical_schema_gaps.tsv")
    with audit.open(encoding="utf-8", newline="") as stream:
        targets = {row["schema"] for row in csv.DictReader(stream, delimiter="\t") if row["decision"] == "shared"}
    resolved = set()

    def record(op, opset):
        version = defs.get_schema(op, opset).since_version
        schema = f"ai.onnx::{op}@{version}"
        if version != opset or schema in resolved or schema not in targets:
            raise ValueError(f"{op} at opset {opset} does not resolve to a distinct target: {schema}")
        resolved.add(schema)

    random_source = np.ones((32, 64), dtype=np.int32)
    samples = np.random.default_rng(42).uniform(-2, 3, random_source.shape)
    record("RandomUniformLike", 1)
    # Keep one stochastic output isolated so only this fixture uses a distribution oracle.
    save("history_opset_01_uniform_like", "RandomUniformLike", 1,
         [port("x", TensorProto.INT32, random_source.shape)], port("y", F64, random_source.shape),
         [random_source], samples, dtype=F64, low=-2., high=3., seed=7.,
         ir_version=3, fixture_path="synaptik/test_history_opset_01_uniform_like")

    for opset in sorted({int(schema.rsplit("@", 1)[1]) for schema in targets}):
        inputs, outputs, nodes, data, wanted = [], [], [], [], []

        def case(op, feed, expected, *, dtype=F32, input_types=None, output_type=None, **attrs):
            record(op, opset)
            input_types = [dtype] * len(feed) if input_types is None else input_types
            names = [f"{op}_x{i}" for i in range(len(feed))]
            inputs.extend(port(name, typ, np.shape(value))
                          for name, typ, value in zip(names, input_types, feed, strict=True))
            outputs.append(port(op, dtype if output_type is None else output_type, np.shape(expected)))
            nodes.append(helper.make_node(op, names, [op], **attrs))
            data.extend(feed)
            wanted.append(expected)

        shared_schema_cases(opset, case)
        name = f"test_history_opset_{opset:02}"
        model = helper.make_model(helper.make_graph(nodes, name, inputs, outputs),
                                  opset_imports=[helper.make_opsetid("", opset)], ir_version=3 if opset < 8 else 10)
        save_fixture(root, f"synaptik/{name}", model, inputs, outputs, [(data, wanted)])

    if resolved != targets:
        raise ValueError(f"Uncovered historical schemas: {sorted(targets - resolved)}")


def shared_schema_cases(opset, case):
    x = np.array([-3.5, -1.25, .25, 2.5], dtype=np.float32)
    if opset in (1, 6):
        positive = np.array([.25, 1, 2, 4], dtype=np.float32)
        for op, function in (("Ceil", np.ceil), ("Floor", np.floor), ("Reciprocal", np.reciprocal)):
            case(op, [x], function(x))
        case("Log", [positive], np.log(positive))
        if opset == 1:
            case("Abs", [x], np.abs(x))
            case("Elu", [x], np.where(x < 0, .5 * np.expm1(x), x), alpha=.5)
            case("Exp", [x], np.exp(x))
            case("Neg", [x], -x)
            case("Relu", [x], np.maximum(x, 0))
            case("Sigmoid", [x], 1 / (1 + np.exp(-x)))
            case("Softsign", [x], x / (1 + np.abs(x)))
            case("Sqrt", [positive], np.sqrt(positive))
            case("Tanh", [x], np.tanh(x))
            a, b, c = np.array([[-4, 8], [5, -2], [1, 6]], dtype=np.float32)
            for op, expected in (("Max", [5, 8]), ("Mean", [2/3, 4]), ("Min", [-4, -2]), ("Sum", [2, 12])):
                case(op, [a, b, c], expected)
            case("Mul", [a, b], [-20, -16])
            case("Greater", [a, b], [False, True], output_type=TensorProto.BOOL)
            case("Less", [a, b], [True, False], output_type=TensorProto.BOOL)
            case("Or", [[False, False, True], [False, True, False]], [False, True, True], dtype=TensorProto.BOOL)
            case("GlobalMaxPool", [[[[[-3, -7]], [[5, 2]]]]], [[[[-3]], [[5]]]])
            case("BatchNormalization", [[[[[1, 3]], [[0, 4]]]], [2, 3], [1, -1], [1, 2], [4, 1]],
                 [[[[1, 3]], [[-7, 5]]]], is_test=1, epsilon=0., consumed_inputs=[0, 0, 0, 0, 0])

    if opset in (1, 11):
        extrema = [[2, 2, 7, 7], [9, 9, 1, 1]]
        case("ArgMax", [extrema], [2, 0], output_type=I64, axis=1 if opset == 1 else -1, keepdims=0)
        if opset == 1:
            case("ArgMin", [extrema], [0, 2], output_type=I64, axis=1, keepdims=0)
        reductions = np.array([[-3, 4], [6, -1]], dtype=np.float32)
        values = {
            "ReduceL1": [7, 7], "ReduceL2": [5, 37**.5], "ReduceLogSum": [0, log(5)],
            "ReduceLogSumExp": np.logaddexp.reduce(reductions, axis=1), "ReduceProd": [-12, -6],
            "ReduceSumSquare": [25, 37],
        }
        if opset == 1:
            values.update(ReduceMax=[4, 6], ReduceMin=[-3, -1])
        for op, expected in values.items():
            case(op, [reductions], expected, axes=[1 if opset == 1 else -1], keepdims=0)

    if opset == 2:
        case("LpPool", [[[[[-3, 4, 0], [6, 8, 15]]]]], [[[[5, 4], [10, 17]]]], kernel_shape=[1, 2], p=2)
    if opset == 7:
        case("Pow", [[[-2], [3]], [1, 2, 3]], [[-2, 4, -8], [3, 9, 27]])
        case("Sin", [x], np.sin(x))
        case("Tan", [x], np.tan(x))
    if opset in (7, 9):
        dtype, low, high = (F32, -2, 3) if opset == 7 else (TensorProto.UINT64, 5, 2**63 + 1)
        values = [[[low], [high]], [low, high]]
        case("Greater", values, [[False, False], [True, False]], dtype=dtype, output_type=TensorProto.BOOL)
        case("Less", values, [[False, True], [False, False]], dtype=dtype, output_type=TensorProto.BOOL)
    if opset in (7, 11):
        k = 2 ** 53
        case("Equal", [[[k], [k+1]], [k+1, k]], [[False, True], [True, False]],
             dtype=I64 if opset == 7 else TensorProto.UINT64, output_type=TensorProto.BOOL)
    if opset == 9:
        complex_data = np.array([1+2j, -3+4j, 5-6j, -7j, 2j, 11]).reshape(1, 2, 3)
        case("Flatten", [complex_data], complex_data.reshape(2, 3), dtype=TensorProto.COMPLEX64, axis=2)
        case("IsNaN", [[nan, -inf, 0, inf]], [True, False, False, False], output_type=TensorProto.BOOL)
    if opset == 11:
        case("MaxPool", [[[[[-5, -2, -3], [6, -8, 4]]]]], [[[[-2, -2], [6, 4]]]], kernel_shape=[1, 2])
    if opset == 12:
        case("GreaterOrEqual", [[[-1], [2]], [-1, 3]], [[True, False], [True, False]], output_type=TensorProto.BOOL)
        case("Max", [[[250], [2]], [128, 3]], [[250, 250], [128, 3]], dtype=TensorProto.UINT8)
    if opset == 13:
        bf16 = TensorProto.BFLOAT16
        case("Mul", [x, [2, 4, 8, -2]], [-7, -5, 2, -5], dtype=bf16)
        case("Relu", [x], np.maximum(x, 0), dtype=bf16)
        case("ScatterElements", [[[1, 2, 3], [4, 5, 6]], [[-1, 0]], [[.5, 8]]],
             [[8, 2, .5], [4, 5, 6]], dtype=bf16, input_types=[bf16, I64, bf16], axis=-1)
    if opset == 14:
        x = np.array([-4, -3, -1, 0, 1, 3, 4], dtype=np.float32)
        case("HardSwish", [x], x * np.clip(x/6 + .5, 0, 1))
    if opset == 24:
        case("Size", [[[1, 2, 4], [.5, 8, 16]]], 6, dtype=TensorProto.FLOAT8E8M0, output_type=I64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=range(1, 25), default=1)
    args = parser.parse_args()
    output = args.output
    pinned()
    if output.exists():
        parser.error(f"refusing to overwrite existing corpus: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="onnx-behavior-", dir=output.parent) as temp:
        root = Path(temp) / "corpus"
        write_fixtures(root, args.batch)
        fixtures = inventory(root)
        files = [{"path": path.relative_to(root).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size,
                  "role": "model" if path.suffix == ".onnx" else "dataset", "origin": "synaptik-behavior"}
                 for path in sorted(root.rglob("*")) if path.is_file()]
        dump(root / "manifest.json", {"format_version": 1, "source": source_identity(), "acquisition": "local-behavior",
                                      "tolerance": TOLERANCE, "fixtures": fixtures, "fixture_count": len(fixtures), "files": files})
        root.rename(output)
    print(f"Generated {len(fixtures)} targeted fixtures in {output}")


if __name__ == "__main__":
    main()
