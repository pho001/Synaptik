"""Small multi-shape fixtures with expected values derived from the ONNX contract."""
from pathlib import Path

import numpy as np
from onnx import AttributeProto, DeviceConfigurationProto, TensorProto, TrainingInfoProto, helper, numpy_helper


def write_descriptor_fixtures(root: Path):
    def port(name, shape, dtype=TensorProto.FLOAT):
        return helper.make_tensor_value_info(name, dtype, shape)

    def int64(name, value):
        return numpy_helper.from_array(np.array(value, dtype=np.int64), name)

    def fixture(name, inputs, outputs, nodes, initializers, datasets, *, opset=17, ir_version=8,
                functions=(), other_opsets=(), sparse_initializers=(), configurations=(), training_info=()):
        folder = root / "synaptik" / name
        folder.mkdir(parents=True)
        # Before IR4, initializers must be declared as graph inputs, not in dataset inputs.
        graph_inputs = inputs + [port(t.name, t.dims, t.data_type) for t in initializers] if ir_version <= 3 else inputs
        graph = helper.make_graph(nodes, name, graph_inputs, outputs, initializer=initializers,
                                  sparse_initializer=sparse_initializers)
        model = helper.make_model(graph, functions=functions,
                                  opset_imports=[helper.make_opsetid("", opset), *other_opsets] if ir_version >= 3 else [],
                                  ir_version=ir_version)
        model.configuration.extend(configurations)
        model.training_info.extend(training_info)
        (folder / "model.onnx").write_bytes(model.SerializeToString(deterministic=True))
        for index, (input_values, output_values) in enumerate(datasets):
            data = folder / f"test_data_set_{index}"
            data.mkdir()
            for prefix, ports, arrays in (("input", inputs, input_values), ("output", outputs, output_values)):
                for slot, (info, value) in enumerate(zip(ports, arrays, strict=True)):
                    dtype = helper.tensor_dtype_to_np_dtype(info.type.tensor_type.elem_type)
                    tensor = numpy_helper.from_array(np.asarray(value, dtype=dtype), info.name)
                    (data / f"{prefix}_{slot}.pb").write_bytes(tensor.SerializeToString(deterministic=True))

    node = helper.make_node
    i64 = TensorProto.INT64
    for early_ir in (1, 2):
        leaky = node("LeakyRelu", ["x"], ["activation"], alpha=.25)
        if early_ir == 1:
            leaky.attribute[0].ClearField("type")
        fixture(f"test_implicit_opset_ir{early_ir}", [port("x", [2])], [port("out", [2])],
                [leaky, node("Add", ["activation", "bias"], ["out"])],
                [numpy_helper.from_array(np.asarray([1, 3], dtype=np.float32), "bias")],
                [(([-8, 4],), ([-1, 7],))], opset=1, ir_version=early_ir)

    fixture("test_symbolic_broadcast", [port("x", [None]), port("y", [None])],
            [port("sum", [None]), port("expanded", [None])],
            [node("Add", ["x", "y"], ["sum"]), node("Shape", ["y"], ["target"]),
             node("Expand", ["x", "target"], ["expanded"])], [],
            [(([5], [1, 2, 3]), ([6, 7, 8], [5, 5, 5])),
             (([1, 2, 3], [5]), ([6, 7, 8], [1, 2, 3])), (([], [5]), ([], []))])

    fixture("test_symbolic_reshape", [port("x", ["N"])], [port("out", [None, 2])],
            [node("Reshape", ["x", "shape"], ["out"])], [int64("shape", [-1, 2])],
            [(([1, 2],), ([[1, 2]],)), (([1, 2, 3, 4],), ([[1, 2], [3, 4]],))])

    fixture("test_symbolic_range_division", [port("x", ["N"])],
            [port("filled", [None]), port("coordinates", [None], i64)],
            [node("Shape", ["x"], ["extents"]), node("Div", ["extents", "two"], ["half"]),
             node("ConstantOfShape", ["half"], ["filled"]), node("Size", ["x"], ["size"]),
             node("Range", ["zero", "size", "two"], ["coordinates"])], [int64("two", 2), int64("zero", 0)],
            [(([],), ([], [])), (([1],), ([], [0])), (([1, 2, 3, 4, 5],), ([0, 0], [0, 2, 4]))])

    fixture("test_symbolic_slice", [port("x", ["N"])], [port("out", [None]), port("length", [1], i64)],
            [node("Shape", ["x"], ["limit"]), node("Slice", ["x", "start", "limit", "axis", "step"], ["out"]),
             node("Shape", ["out"], ["length"])],
            [int64("start", [1]), int64("axis", [0]), int64("step", [2])],
            [(([],), ([], [0])), (([1, 2, 3],), ([2], [1])), (([1, 2, 3, 4, 5, 6],), ([2, 4, 6], [3]))])

    fixture("test_symbolic_same_convolution", [port("x", [1, 1, "W"])],
            [port("upper", [1, 1, None]), port("lower", [1, 1, None])],
            [node("Conv", ["x", "kernel"], ["upper"], auto_pad="SAME_UPPER", strides=[2]),
             node("Conv", ["x", "kernel"], ["lower"], auto_pad="SAME_LOWER", strides=[2])],
            [numpy_helper.from_array(np.array([[[1, 10, 100]]], dtype=np.float32), "kernel")],
            [(([[[1, 2, 3]]],), ([[[210, 32]]], [[[210, 32]]])),
             (([[[1, 2, 3, 4]]],), ([[[321, 43]]], [[[210, 432]]]))])

    fixture("test_symbolic_same_pool", [port("x", [1, 1, "W"])],
            [port(name, [1, 1, None]) for name in ("upper", "include", "exclude")],
            [node("MaxPool", ["x"], ["upper"], auto_pad="SAME_UPPER", kernel_shape=[3], strides=[2]),
             node("AveragePool", ["x"], ["include"], auto_pad="SAME_UPPER", kernel_shape=[3], strides=[2],
                  count_include_pad=1),
             node("AveragePool", ["x"], ["exclude"], auto_pad="SAME_LOWER", kernel_shape=[3], strides=[2])], [],
            [(([[[1, 2, 3]]],), ([[[2, 3]]], [[[1, 5 / 3]]], [[[1.5, 2.5]]])),
             (([[[1, 2, 3, 4]]],), ([[[3, 4]]], [[[2, 7 / 3]]], [[[1.5, 3]]]))])

    fixture("test_symbolic_ceil_pool", [port("x", [1, 1, "W"])],
            [port("maximum", [1, 1, None]), port("average", [1, 1, None]), port("shape", [3], i64)],
            [node("MaxPool", ["x"], ["maximum"], kernel_shape=[3], strides=[2], ceil_mode=1),
             node("AveragePool", ["x"], ["average"], kernel_shape=[3], strides=[2], ceil_mode=1),
             node("Shape", ["average"], ["shape"])], [],
            [(([[[1, 2, 3]]],), ([[[3]]], [[[2]]], [1, 1, 1])),
             (([[[1, 2, 3, 4]]],), ([[[3, 4]]], [[[2, 3.5]]], [1, 1, 2]))])

    fixture("test_symbolic_general_range", [port("x", ["N"]), port("y", ["M"])],
            [port("forward", [None], i64), port("backward", [None], i64)],
            [node("Size", ["x"], ["x_size"]), node("Add", ["x_size", "offset"], ["start"]),
             node("Size", ["y"], ["limit"]), node("Range", ["start", "limit", "up"], ["forward"]),
             node("Range", ["start", "limit", "down"], ["backward"])],
            [int64("offset", -2), int64("up", 2), int64("down", -2)],
            [(([], [0, 0, 0]), ([-2, 0, 2], [])), (([0] * 7, [0]), ([], [5, 3])),
             (([0, 0], []), ([], []))])

    fixture("test_symbolic_variable_reshape", [port("x", ["N"]), port("y", ["M"])],
            [port("out", [None, None])],
            [node("Shape", ["y"], ["divisor"]), node("Concat", ["divisor", "infer"], ["target"], axis=0),
             node("Reshape", ["x", "target"], ["out"])], [int64("infer", [-1])],
            [(([1, 2, 3, 4, 5, 6], [0, 0]), ([[1, 2, 3], [4, 5, 6]],)),
             (([1, 2, 3, 4, 5, 6], [0, 0, 0]), ([[1, 2], [3, 4], [5, 6]],)),
             (([1, 2], []), ([[1], [2]],)), (([], [0, 0, 0]), (np.empty((3, 0)),))])

    fixture("test_symbolic_annotation_equality", [port("x", ["N"]), port("y", ["M"])],
            [port("left", ["match"]), port("right", ["match"])],
            [node("Concat", ["x", "one"], ["left"], axis=0), node("Concat", ["y", "y"], ["right"], axis=0)],
            [numpy_helper.from_array(np.array([1], dtype=np.float32), "one")],
            [(([2, 3, 4], [5, 6]), ([2, 3, 4, 1], [5, 6, 5, 6])),
             (([2, 3, 4, 5, 6], [7, 8, 9]), ([2, 3, 4, 5, 6, 1], [7, 8, 9, 7, 8, 9]))])

    boolean = TensorProto.BOOL
    inner_then = helper.make_graph(
        [node("Gather", ["doubled", "index"], ["selected"]),
         node("Add", ["selected", "offset"], ["adjusted"])],
        "inner_then", [], [port("selected", [1]), port("adjusted", [1])],
        initializer=[numpy_helper.from_array(np.array([4], dtype=np.float32), "offset")])
    inner_else = helper.make_graph(
        [node("Neg", ["fallback"], ["fallback_negative"]),
         node("Identity", ["fallback"], ["fallback_original"])],
        "inner_else", [], [port("fallback_negative", [1]), port("fallback_original", [1])])
    outer_then = helper.make_graph(
        [node("Add", ["data", "data"], ["doubled"]),
         node("If", ["inner"], ["inner_first", "inner_second"],
              then_branch=inner_then, else_branch=inner_else)],
        "outer_then", [], [port("inner_first", [1]), port("inner_second", [1])])
    outer_else = helper.make_graph(
        [node("Neg", ["other"], ["other_negative"]),
         node("Add", ["other", "other"], ["other_doubled"])],
        "outer_else", [], [port("other_negative", [1]), port("other_doubled", [1])])
    # Index 2 is out of bounds, but every dataset that reaches Gather supplies a valid index.
    fixture("test_control_if_nested",
            [port("outer", [1], boolean), port("inner", [], boolean), port("data", [2]),
             port("index", [1], i64), port("fallback", [1]), port("other", [1])],
            [port("first", [1]), port("second", [1])],
            [node("If", ["outer"], ["first", "second"], then_branch=outer_then, else_branch=outer_else)], [],
            [(([True], True, [3, 7], [1], [9], [5]), ([14], [18])),
             (([True], False, [3, 7], [2], [9], [5]), ([-9], [9])),
             (([False], True, [3, 7], [2], [9], [5]), ([-5], [10]))])

    mixed_scan = helper.make_graph(
        [node("Add", ["left", "right"], ["pair"]),
         node("Add", ["old_sum", "pair"], ["new_sum"]),
         node("Sub", ["old_diff", "right"], ["new_diff"]),
         node("Identity", ["new_sum"], ["sum_step"]),
         node("Identity", ["new_diff"], ["diff_step"])],
        "mixed_axes_step", [port(name, [2]) for name in ("old_sum", "old_diff", "left", "right")],
        [port(name, [2]) for name in ("new_sum", "new_diff", "sum_step", "diff_step")])
    fixture("test_control_scan_mixed_axes",
            [port("s", [2]), port("d", [2]), port("x", [2, 3]), port("y", [3, 2])],
            [port("sum", [2]), port("diff", [2]), port("sh", [2, 3]), port("dh", [3, 2])],
            [node("Scan", ["s", "d", "x", "y"], ["sum", "diff", "sh", "dh"], body=mixed_scan,
                  num_scan_inputs=2, scan_input_axes=[-1, 0], scan_input_directions=[0, 1],
                  scan_output_axes=[-1, 0], scan_output_directions=[1, 0])], [],
            [(([0, 0], [100, 200], [[1, 2, 3], [4, 5, 6]], [[10, 20], [30, 40], [50, 60]]),
              ([96, 135], [10, 80], [[96, 83, 51], [135, 109, 64]], [[50, 140], [20, 100], [10, 80]]))])

    legacy_scan = helper.make_graph(
        [node("Add", ["left", "right"], ["pair"]), node("Add", ["old", "pair"], ["next"]),
         node("Identity", ["next"], ["step"])],
        "legacy_step", [port(name, [2]) for name in ("old", "left", "right")],
        [port("next", [2]), port("step", [2])])
    fixture("test_control_scan8_lengths",
            [port("lengths", [3], i64), port("initial", [3, 2]), port("x", [3, 3, 2]), port("y", [3, 3, 2])],
            [port("final", [3, 2]), port("history", [3, 3, 2])],
            [node("Scan", ["lengths", "initial", "x", "y"], ["final", "history"], body=legacy_scan,
                  num_scan_inputs=2, directions=[0, 1])], [],
            [(([2, 0, 3], [[0, 0], [7, 8], [1, 2]],
               [[[1, 2], [3, 4], [9, 9]], [[1, 2], [3, 4], [5, 6]], [[1, 1], [2, 2], [3, 3]]],
               [[[10, 20], [30, 40], [90, 90]], [[9, 9], [9, 9], [9, 9]], [[4, 5], [6, 7], [8, 9]]]),
              ([[44, 66], [7, 8], [25, 29]],
               [[[31, 42], [44, 66], [0, 0]], [[0, 0], [0, 0], [0, 0]], [[10, 12], [18, 21], [25, 29]]]))], opset=8)

    loop_body = helper.make_graph(
        [node("Identity", ["active"], ["continue"]), node("Add", ["old_sum", "inc"], ["new_sum"]),
         node("Mul", ["old_prod", "factor"], ["new_prod"]), node("Identity", ["new_sum"], ["sum_step"]),
         node("Identity", ["new_prod"], ["prod_step"])],
        "loop_step", [port("index", [], i64), port("active", [], boolean),
                      port("old_sum", [2]), port("old_prod", [2])],
        [port("continue", [], boolean), port("new_sum", [2]), port("new_prod", [2]),
         port("sum_step", [2]), port("prod_step", [2])])
    fixture("test_control_loop_histories",
            [port("count", [], i64), port("s", [2]), port("p", [2]), port("inc", [2]), port("factor", [2])],
            [port("sum", [2]), port("prod", [2]), port("sh", [None, 2]), port("ph", [None, 2])],
            [node("Loop", ["count", "", "s", "p"], ["sum", "prod", "sh", "ph"], body=loop_body)], [],
            [((2, [1, 2], [3, 4], [5, 6], [2, 3]), ([11, 14], [12, 36], [[6, 8], [11, 14]], [[6, 12], [12, 36]])),
             ((1, [0, 0], [2, 4], [1, 2], [3, 4]), ([1, 2], [6, 16], [[1, 2]], [[6, 16]]))])

    def recurrent(name, op, x, w, r, *, opset, b=None, lengths=None, h0=None, c0=None, p=None,
                  outputs=("Y", "Y_h"), dtype=TensorProto.FLOAT, **attrs):
        # Iterate each batch member separately in the time-major coordinate system.
        # A reverse direction walks only the valid prefix, writing at the original indices.
        np_dtype = helper.tensor_dtype_to_np_dtype(dtype)
        x, w, r, b, h0, c0, p = (
            None if a is None else np.asarray(a, dtype=np_dtype).astype(np.float64)
            for a in (x, w, r, b, h0, c0, p))
        time, batch, _ = x.shape
        directions, gates, hidden = r.shape
        state_shape = (directions, batch, hidden)
        y, yh, yc = np.zeros((time, *state_shape)), np.zeros(state_shape), np.zeros(state_shape)
        clip = attrs.get("clip")

        def activate(name, value, parameter_index=0):
            if clip is not None:
                value = np.clip(value, -clip, clip)
            if name == "Affine":
                return attrs["activation_alpha"][parameter_index] * value + attrs["activation_beta"][parameter_index]
            if name == "Relu":
                return np.maximum(0, value)
            if name == "Sigmoid":
                return 1 / (1 + np.exp(-value))
            assert name == "Tanh", name
            return np.tanh(value)

        for d in range(directions):
            reverse = attrs.get("direction") == "reverse" or d == 1
            wb, rb = np.split(b[d], 2) if b is not None else (np.zeros(gates), np.zeros(gates))
            if p is not None:
                pi, po, pf = np.split(p[d], 3)
            for j, size in enumerate(lengths if lengths is not None else [time] * batch):
                if size == 0:
                    # No hidden or cell output is produced by an empty prefix, even with nonzero initial states.
                    continue
                h = h0[d, j] if h0 is not None else np.zeros(hidden)
                c = c0[d, j] if c0 is not None else np.zeros(hidden)
                indices = range(size - 1, -1, -1) if reverse else range(size)
                for t in indices:
                    wx = w[d] @ x[t, j] + wb
                    if op == "RNN":
                        fn = attrs.get("activations", ["Tanh"] * directions)[d]
                        h = activate(fn, wx + r[d] @ h + rb, d)
                    elif op == "GRU":
                        f, g = attrs.get("activations", ("Sigmoid", "Tanh"))
                        wz, wr, wh = np.split(wx, 3)
                        rz, rr, rh = np.split(r[d], 3)
                        bz, br, bh = np.split(rb, 3)
                        update = activate(f, wz + rz @ h + bz)
                        reset = activate(f, wr + rr @ h + br)
                        if attrs.get("linear_before_reset", 0):
                            candidate = activate(g, wh + reset * (rh @ h + bh))
                        else:
                            candidate = activate(g, wh + rh @ (reset * h) + bh)
                        h = update * h + (1 - update) * candidate
                    else:
                        i, o, f, k = np.split(wx + r[d] @ h + rb, 4)
                        input_gate = activate("Sigmoid", i + pi * c)
                        forget_gate = (1 - input_gate if attrs.get("input_forget")
                                       else activate("Sigmoid", f + pf * c))
                        c = forget_gate * c + input_gate * activate("Tanh", k)
                        output_gate = activate("Sigmoid", o + po * c)
                        h = output_gate * np.tanh(c)  # h(Ct) takes the unclipped cell state.
                    y[t, d, j] = h
                yh[d, j], yc[d, j] = h, c

        if attrs.get("layout") == 1:
            x, y = x.swapaxes(0, 1), y.transpose(2, 0, 1, 3)
            yh, yc = yh.swapaxes(0, 1), yc.swapaxes(0, 1)
            h0 = h0.swapaxes(0, 1) if h0 is not None else None
            c0 = c0.swapaxes(0, 1) if c0 is not None else None

        data = {"X": x, "W": w, "R": r, "B": b, "sequence_lens": lengths, "initial_h": h0}
        if op == "LSTM":
            data.update(initial_c=c0, P=p)
        input_names = list(data)
        while data[input_names[-1]] is None:
            input_names.pop()
        public = [(key, np.asarray(data[key])) for key in ("X", "sequence_lens", "initial_h", "initial_c")
                  if data.get(key) is not None]
        expected = dict(Y=y, Y_h=yh, Y_c=yc)
        output_values = [expected[key] for key in outputs if key]
        fixture("test_recurrent_" + name,
                [port(key, a.shape, TensorProto.INT32 if key == "sequence_lens" else dtype) for key, a in public],
                [port(key, expected[key].shape, dtype) for key in outputs if key],
                [node(op, [key if data[key] is not None else "" for key in input_names], outputs,
                      hidden_size=hidden, **attrs)],
                [numpy_helper.from_array(np.asarray(data[key], dtype=np_dtype), key)
                 for key in ("W", "R", "B", "P") if data.get(key) is not None],
                [(tuple(a for _, a in public), output_values)],
                opset=opset, ir_version=3 if opset < 8 else 10 if opset == 22 else 8)

    recurrent_x = np.array([[[0.25, -0.5], [1.5, 0.75], [8, -4]],
                            [[-1.5, 0.75], [0.5, -0.75], [-7, 9]],
                            [[12, -8], [-0.75, 0.25], [6, -5]],
                            [[-16, 7], [0.25, 1.25], [-9, 8]]])
    mixed_lengths = [2, 4, 0]
    single_feature = recurrent_x[..., :1]
    rnn_initial = [[[0.5], [-0.25], [1.5]]]
    recurrent("rnn1", "RNN", single_feature, [[[0.75]]], [[[-0.5]]],
              opset=1, output_sequence=1)
    recurrent("rnn7_reverse", "RNN", single_feature, [[[0.75]]], [[[-0.5]]],
              opset=7, direction="reverse", lengths=mixed_lengths, h0=rnn_initial)
    # RNN activation parameters are indexed by direction, including the unused Tanh entry.
    recurrent("rnn14_bidirectional", "RNN", recurrent_x,
              [[[0.75, -0.125]], [[-0.5, 0.875]]], [[[-0.5]], [[0.625]]],
              opset=14, direction="bidirectional", layout=1, lengths=mixed_lengths,
              h0=rnn_initial + [[[-0.75], [0.625], [-1.75]]],
              b=[[0.125, -0.375], [-0.25, 0.5]], clip=0.625,
              activations=["Tanh", "Affine"], activation_alpha=[5.0, -0.625], activation_beta=[-4.0, 0.125])

    gru_w = [[[0.25, -0.5], [-0.75, 0.125], [0.5, 0.25], [-0.25, 0.875], [0.75, -0.375], [-0.5, 0.625]]]
    gru_r = [[[0.125, -0.25], [0.375, 0.5], [-0.625, 0.25], [0.125, -0.375], [0.75, -0.5], [0.25, 0.625]]]
    gru_b = [[0.0625, -0.125, 0.25, 0.125, -0.125, 0.375, -0.25, 0.125, -0.125, -0.25, 0.5, -0.375]]
    gru_h = [[[0.625, -0.375], [-0.75, 0.25], [1.25, -0.875]]]
    recurrent("gru1", "GRU", recurrent_x[:2], gru_w, gru_r,
              opset=1, b=gru_b, h0=gru_h, outputs=("", "Y_h"))
    recurrent("gru3_linear_before_reset", "GRU", recurrent_x[:2], gru_w, gru_r,
              opset=3, b=gru_b, h0=gru_h, output_sequence=1, linear_before_reset=1)
    # GRU consumes activation parameters only for functions that use them.
    recurrent("gru7_reset_before_linear", "GRU", recurrent_x, gru_w, gru_r,
              opset=7, b=gru_b, h0=gru_h, direction="reverse", lengths=mixed_lengths, linear_before_reset=0,
              activations=["Sigmoid", "Affine"], activation_alpha=[0.75], activation_beta=[-0.125])

    lstm_w = [[[0.5], [-0.125], [0.875], [0.75]]]
    lstm_r = [[[0.375], [-0.5], [-0.125], [0.25]]]
    lstm_b = [[0.25, 0.375, -0.375, 0.125, 0.125, -0.25, -0.125, 0.25]]
    lstm_p = [[0.75, -0.25, -0.625]]
    lstm_c = [[[2.0], [-2.25], [1.5]]]
    recurrent("lstm1", "LSTM", single_feature[:2], lstm_w, lstm_r, opset=1,
              b=lstm_b, p=lstm_p, h0=rnn_initial, c0=lstm_c, output_sequence=1, outputs=("Y", "Y_h", "Y_c"))
    recurrent("lstm22_coupled", "LSTM", single_feature, lstm_w, lstm_r, opset=22,
              b=lstm_b, p=lstm_p, h0=rnn_initial, c0=lstm_c, lengths=mixed_lengths,
              clip=0.375, input_forget=1, outputs=("Y", "", "Y_c"))

    # The binary fractions stay exact in BFLOAT16 and the reference evaluator checks the
    # normalized model's Casts without relying on its higher-level recurrent kernel.
    recurrent("rnn22_bfloat16", "RNN", single_feature[:3, :2], [[[1.5]]], [[[-0.5]]],
              opset=22, dtype=TensorProto.BFLOAT16, h0=[[[-0.25], [0.5]]], activations=["Relu"])

    values = np.array([[[-100.], [-10.], [-2.], [0.], [1.], [100.]]], dtype=np.float64)
    cases = [
        ("LeakyRelu", np.where(values < 0, 0.01 * values, values), {}),
        ("ThresholdedRelu", np.where(values < 1, 0, values), {}),
        ("Elu", np.where(values < 0, np.expm1(values), values), {}),
        ("ScaledTanh", 1.5 * np.tanh(0.25 * values), {"activation_alpha": [1.5], "activation_beta": [0.25]}),
        ("HardSigmoid", np.clip(0.2 * values + 0.5, 0, 1), {}),
        ("Softsign", values / (1 + np.abs(values)), {}),
        ("Softplus", np.logaddexp(0, values), {}),
    ]
    fixture("test_recurrent_rnn_activations", [port("X", values.shape)],
            [port(name, values.shape) for name, _, _ in cases],
            [node("RNN", ["X", "W", "R"], ["", name], hidden_size=1, activations=[name], **attrs)
             for name, _, attrs in cases],
            [numpy_helper.from_array(np.ones((1, 1, 1), dtype=np.float32), "W"),
             numpy_helper.from_array(np.zeros((1, 1, 1), dtype=np.float32), "R")],
            [((values,), tuple(expected for _, expected, _ in cases))])

    # These attributes give row starts -1, 1, 3 and column starts 0, 3.
    # Ceil mode includes the last row but ignores a third start in right padding.
    plane = np.array([[80, 81, 82, 83, 84, 85],
                      [-6, 90, -3, -9, 91, -8],
                      [86, 87, 88, 89, 94, 95],
                      [-3, 92, -7, -4, 93, -1]], dtype=np.float32)
    planes = np.arange(4).reshape(2, 2)
    pool_x = plane - 100 * planes[..., None, None]
    pool_shape = (2, 2, 3, 2)
    pooled = np.empty(pool_shape, dtype=np.float32)
    pool_indices = [np.empty(pool_shape, dtype=np.int64) for _ in range(2)]
    for oh, rows in enumerate(((1,), (1, 3), (3,))):
        for ow, cols in enumerate(((0, 2), (3, 5))):
            points = np.array([(h, w) for h in rows for w in cols])
            window = pool_x[..., points[:, 0], points[:, 1]]
            # At (oh=1, ow=0), (1,2) wins over (3,0) even in column-major order.
            first = window.argmax(axis=-1)
            pooled[..., oh, ow] = np.take_along_axis(window, first[..., None], axis=-1)[..., 0]
            for order, indices in zip(("C", "F"), pool_indices):
                spatial_index = np.ravel_multi_index(tuple(points[first].transpose(2, 0, 1)),
                                                     plane.shape, order=order)
                indices[..., oh, ow] = planes * plane.size + spatial_index
    fixture("test_multi_output_maxpool_indices", [port("x", pool_x.shape)],
            [port("row_values", pool_shape), port("row_indices", pool_shape, i64),
             port("col_values", pool_shape), port("col_indices", pool_shape, i64)],
            [node("MaxPool", ["x"], [prefix + "_values", prefix + "_indices"],
                  kernel_shape=[2, 2], strides=[2, 3], dilations=[2, 2], pads=[1, 0, 1, 1],
                  ceil_mode=1, storage_order=order) for order, prefix in enumerate(("row", "col"))],
            [], [((pool_x,), (pooled, pool_indices[0], pooled, pool_indices[1]))], opset=22, ir_version=10)

    norm_x = np.array([[[0, 4, 7], [3, -2, 9]], [[1, -3, 8], [4, 6, -5]]], dtype=np.float32)
    norm_parameters = {"scale": [1.5, -0.75], "bias": [0.25, 3.5], "mean": [12, -5], "var": [4, 16]}
    norm_init = [numpy_helper.from_array(np.array(value, dtype=np.float32), key)
                 for key, value in norm_parameters.items()]
    norm_inputs = ["x", *norm_parameters]
    epsilon, momentum = 0.25, 0.75
    saved_mean = norm_x.mean(axis=(0, 2))
    saved_var = norm_x.var(axis=(0, 2))
    centered = norm_x - saved_mean[:, None]
    y = centered / np.sqrt(saved_var[:, None] + epsilon)
    y = y * np.array(norm_parameters["scale"])[:, None] + np.array(norm_parameters["bias"])[:, None]
    running_mean = momentum * np.array(norm_parameters["mean"]) + (1 - momentum) * saved_mean
    running_var = momentum * np.array(norm_parameters["var"]) + (1 - momentum) * saved_var
    fixture("test_multi_output_batchnorm_training_optional", [port("x", norm_x.shape)],
            [port("y_mean", norm_x.shape), port("running_mean", [2]),
             port("y_var", norm_x.shape), port("running_var", [2])],
            [node("BatchNormalization", norm_inputs, ["y_mean", "running_mean", ""],
                  training_mode=1, epsilon=epsilon, momentum=momentum),
             node("BatchNormalization", norm_inputs, ["y_var", "", "running_var"],
                  training_mode=1, epsilon=epsilon, momentum=momentum)],
            norm_init, [((norm_x,), (y, running_mean, y, running_var))])
    # The @9 schema exposes saved batch statistics separately from the running averages.
    legacy_outputs = ["y", "running_mean", "running_var", "saved_mean", "saved_var"]
    fixture("test_multi_output_batchnorm9_saved_stats", [port("x", norm_x.shape)],
            [port("y", norm_x.shape)] + [port(name, [2]) for name in legacy_outputs[1:]],
            [node("BatchNormalization", norm_inputs, legacy_outputs, epsilon=epsilon, momentum=momentum)],
            norm_init, [((norm_x,), (y, running_mean, running_var, saved_mean, saved_var))], opset=9)

    top_x = np.array([[7, 1, 7, 7, -3], [3, 3, -3, 3, 0],
                      [-4, 9, 4, 9, 5], [7, 9, 8, 2, 9]], dtype=np.float32)
    for top_opset, axis in ((1, -1), (10, -2)):
        indices = np.take(np.argsort(-top_x, axis=axis, kind="stable"), [0, 1], axis=axis)
        values = np.take_along_axis(top_x, indices, axis=axis)
        args = ["x"] if top_opset == 1 else ["x", "k"]
        attrs = {"k": 2} if top_opset == 1 else {}
        inits = [] if top_opset == 1 else [int64("k", [2])]
        fixture(f"test_multi_output_topk{top_opset}", [port("x", top_x.shape)],
                [port("values", values.shape), port("indices", indices.shape, i64)],
                [node("TopK", args, ["values", "indices"], axis=axis, **attrs)],
                inits, [((top_x,), (values, indices))], opset=top_opset, ir_version=3 if top_opset == 1 else 8)

    drop_x = np.arange(-5, 9, dtype=np.float32).reshape(2, 7)
    mask = np.ones(drop_x.shape, dtype=bool)
    parts = np.split(drop_x, [3, 6], axis=-1)
    fixture("test_multi_output_dropout_and_split", [port("x", drop_x.shape)],
            [port("train_mask", drop_x.shape, boolean), port("inference", drop_x.shape),
             port("inference_mask", drop_x.shape, boolean),
             *[port(name, part.shape) for name, part in zip(("first", "second", "last"), parts)]],
            [node("Dropout", ["x", "zero_ratio", "training"], ["train", "train_mask"]),
             node("Dropout", ["x"], ["inference", "inference_mask"]),
             node("Split", ["train"], ["first", "second", "last"], axis=-1, num_outputs=3)],
            [numpy_helper.from_array(np.array(0, dtype=np.float32), "zero_ratio"),
             numpy_helper.from_array(np.array(True), "training")],
            [((drop_x,), (mask, drop_x, mask, *parts))], opset=18)
    # @7's typed schema requires a floating mask even though the reference kernel returns Bool.
    fixture("test_multi_output_dropout7_float_mask", [port("x", drop_x.shape)],
            [port("y", drop_x.shape), port("mask", drop_x.shape)],
            [node("Dropout", ["x"], ["y", "mask"], ratio=0.0)],
            [], [((drop_x,), (drop_x, np.ones_like(drop_x)))], opset=7, ir_version=3)

    legacy_parts = np.split(drop_x, [1, 1], axis=0)
    fixture("test_multi_output_split1_tensor_lengths", [port("x", drop_x.shape)],
            [port(name, part.shape) for name, part in zip(("front", "empty", "back"), legacy_parts)],
            [node("Split", ["x", "lengths"], ["front", "empty", "back"])],
            [numpy_helper.from_array(np.array([1, 0, 1], dtype=np.float32), "lengths")],
            [((drop_x,), tuple(legacy_parts))], opset=1, ir_version=3)

    round_x = np.array([-np.inf, -3.5, -2.5, -1.5, -0.5, -0.25, -0., 0., 0.25, 0.5,
                        1.5, 2.5, 3.5, np.inf, np.nan], dtype=np.float32)
    rounded = np.rint(round_x)
    # Distinguish zero signs via signed infinities without changing the oracle's zero policy.
    with np.errstate(divide="ignore"):
        round_reciprocal = np.reciprocal(rounded)
    fixture("test_pointwise_round_signed_zero", [port("x", round_x.shape)],
            [port("rounded", round_x.shape), port("reciprocal", round_x.shape),
             port("exact", round_x.shape, boolean)],
            [node("Round", ["x"], ["rounded"]), node("Reciprocal", ["rounded"], ["reciprocal"]),
             node("Equal", ["rounded", "nearest_even"], ["exact"])],
            [numpy_helper.from_array(rounded, "nearest_even")],
            [((round_x,), (rounded, round_reciprocal, ~np.isnan(rounded)))])

    f64 = TensorProto.DOUBLE
    inverse_x = np.array([-np.inf, -20, -2, -1, -0.5, -0., 0., 0.5, 1, 2, 20, np.inf, np.nan],
                         dtype=np.float64)
    inverse_ops = (("Asin", np.arcsin), ("Acos", np.arccos), ("Atan", np.arctan),
                   ("Sinh", np.sinh), ("Cosh", np.cosh), ("Tanh", np.tanh),
                   ("Asinh", np.arcsinh), ("Acosh", np.arccosh), ("Atanh", np.arctanh))
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse_outputs = tuple(evaluate(inverse_x) for _, evaluate in inverse_ops)
    fixture("test_pointwise_inverse_hyperbolic_f64", [port("x", inverse_x.shape, f64)],
            [port(op.lower(), inverse_x.shape, f64) for op, _ in inverse_ops],
            [node(op, ["x"], [op.lower()]) for op, _ in inverse_ops], [],
            [((inverse_x,), inverse_outputs)])

    xor_lhs = np.array([[[False, True], [False, False], [True, False]],
                        [[True, True], [False, True], [False, False]]])
    xor_rhs = np.array([True, True, False])
    activation_x = np.array([-4, -1, 0, 1, 4], dtype=np.float32)
    activation_cases = (
        ("HardSigmoid", {"alpha": 0.375, "beta": 0.25}, np.clip(0.375 * activation_x + 0.25, 0, 1)),
        ("LeakyRelu", {"alpha": 0.125}, np.where(activation_x < 0, 0.125 * activation_x, activation_x)),
        ("Elu", {"alpha": 1.5}, np.where(activation_x < 0, 1.5 * np.expm1(activation_x), activation_x)),
        ("Selu", {"alpha": 1.25, "gamma": 0.75},
         0.75 * np.where(activation_x < 0, 1.25 * np.expm1(activation_x), activation_x)),
    )
    fixture("test_pointwise_legacy6",
            [port("lhs", xor_lhs.shape, boolean), port("rhs", xor_rhs.shape, boolean), port("x", activation_x.shape)],
            [port("xor", xor_lhs.shape, boolean),
             *[port(op.lower(), activation_x.shape) for op, _, _ in activation_cases]],
            [node("Xor", ["lhs", "rhs"], ["xor"], broadcast=1, axis=1),
             *[node(op, ["x"], [op.lower()], **attrs) for op, attrs, _ in activation_cases]], [],
            [((xor_lhs, xor_rhs, activation_x),
              (np.logical_xor(xor_lhs, xor_rhs[None, :, None]), *[expected for _, _, expected in activation_cases]))],
            opset=6, ir_version=3)

    bfloat16 = TensorProto.BFLOAT16
    classified = np.array([-np.inf, -1, -0., 0., 1, np.inf, np.nan], dtype=np.float32)
    bits_lhs = np.array([[np.iinfo(np.int64).min], [-2]], dtype=np.int64)
    bits_rhs = np.array([[-1, 0, 0x4000000000000001, 3]], dtype=np.int64)
    bit_ops = (("BitwiseAnd", np.bitwise_and), ("BitwiseOr", np.bitwise_or), ("BitwiseXor", np.bitwise_xor))
    mask_outputs = (np.isneginf(classified), np.isposinf(classified), np.zeros(classified.shape, dtype=bool),
                    np.isinf(classified), np.isnan(classified))
    bit_outputs = tuple(evaluate(bits_lhs, bits_rhs) for _, evaluate in bit_ops)
    fixture("test_pointwise_classification_bitwise",
            [port("x", classified.shape), port("bf", classified.shape, bfloat16),
             port("lhs", bits_lhs.shape, i64), port("rhs", bits_rhs.shape, i64)],
            [*[port(name, classified.shape, boolean) for name in ("negative", "positive", "neither", "both", "nan")],
             *[port(op.lower(), value.shape, i64) for (op, _), value in zip(bit_ops, bit_outputs)],
             port("bitwisenot", bits_lhs.shape, i64)],
            [node("IsInf", ["x"], ["negative"], detect_positive=0),
             node("IsInf", ["x"], ["positive"], detect_negative=0),
             node("IsInf", ["x"], ["neither"], detect_positive=0, detect_negative=0),
             node("IsInf", ["bf"], ["both"]), node("IsNaN", ["bf"], ["nan"]),
             *[node(op, ["lhs", "rhs"], [op.lower()]) for op, _ in bit_ops],
             node("BitwiseNot", ["lhs"], ["bitwisenot"])], [],
            [((classified, classified, bits_lhs, bits_rhs),
              (*mask_outputs, *bit_outputs, np.bitwise_not(bits_lhs)))], opset=20, ir_version=9)

    def truncating_quotient(a, b):
        a, b = int(a), int(b)
        magnitude = abs(a) // abs(b)
        return -magnitude if (a < 0) != (b < 0) else magnitude

    # Compute the quotient with Python integers, never through floating point.
    truncating_divide = np.frompyfunc(truncating_quotient, 2, 1)
    i32 = TensorProto.INT32
    for dtype, tensor_type, wide in ((np.int32, i32, 2**31 - 1), (np.int64, i64, 2**53 + 1)):
        lhs = np.array([-7, 7, 2, -2, wide - 1, wide, -wide, np.iinfo(dtype).min], dtype=dtype)[:, None]
        rhs = np.array([[1, 3, -3, wide]], dtype=dtype)
        quotient = truncating_divide(lhs, rhs).astype(dtype)
        inputs = [port("lhs", lhs.shape, tensor_type), port("rhs", rhs.shape, tensor_type)]
        fixture(f"test_elementwise_div_{dtype.__name__}", inputs, [port("result", quotient.shape, tensor_type)],
                [node("Div", ["lhs", "rhs"], ["result"])], [], [((lhs, rhs), (quotient,))])
        fixture(f"test_elementwise_mod_{dtype.__name__}", inputs,
                [port("floor", quotient.shape, tensor_type), port("trunc", quotient.shape, tensor_type)],
                [node("Mod", ["lhs", "rhs"], ["floor"]), node("Mod", ["lhs", "rhs"], ["trunc"], fmod=1)],
                [], [((lhs, rhs), (np.remainder(lhs, rhs), lhs - quotient * rhs))], opset=28)

        signed_x = np.array([-wide, -257, -1, 0, 1, wide], dtype=dtype)
        fixture(f"test_elementwise_abs_relu_{dtype.__name__}",
                [port("x", signed_x.shape, tensor_type)],
                [port("abs", signed_x.shape, tensor_type), port("relu", signed_x.shape, tensor_type)],
                [node("Abs", ["x"], ["abs"]), node("Relu", ["x"], ["relu"])],
                [], [((signed_x,), (np.abs(signed_x), np.maximum(signed_x, 0)))])

    legacy_lhs = np.array([[[-7, 7], [2**53 + 1, -2**53 - 1], [-5, 5]],
                           [[-2, 2], [-8, 8], [-9, 9]]], dtype=np.int64)
    legacy_rhs = np.array([3, 1, -4], dtype=np.int64)
    legacy_quotient = truncating_divide(legacy_lhs, legacy_rhs[None, :, None]).astype(np.int64)
    fixture("test_elementwise_div6_axis", [port("lhs", legacy_lhs.shape, i64), port("rhs", legacy_rhs.shape, i64)],
            [port("result", legacy_lhs.shape, i64)],
            [node("Div", ["lhs", "rhs"], ["result"], broadcast=1, axis=1)],
            [], [((legacy_lhs, legacy_rhs), (legacy_quotient,))], opset=6, ir_version=3)

    for dtype, tensor_type in ((np.float32, TensorProto.FLOAT), (np.float64, f64)):
        lhs = np.array([0., -0., 6., -6., -5.5, 5.5, -3., 3., -1., 1.,
                        np.inf, -np.inf, 1., 1., np.nan, 1.], dtype=dtype)
        rhs = np.array([-2., 2., -2., 2., 2., -2., np.inf, np.inf, -np.inf, -np.inf,
                        2., 2., 0., -0., 2., np.nan], dtype=dtype)
        with np.errstate(divide="ignore", invalid="ignore"):
            floor, trunc = np.remainder(lhs, rhs), np.fmod(lhs, rhs)
            # Reciprocals distinguish zero signs without changing the floating comparison policy.
            values = (floor, trunc, np.reciprocal(floor), np.reciprocal(trunc))
        names = ["floor", "trunc", "floor_reciprocal", "trunc_reciprocal"]
        fixture(f"test_elementwise_mod28_{dtype.__name__}",
                [port("lhs", lhs.shape, tensor_type), port("rhs", rhs.shape, tensor_type)],
                [port(name, lhs.shape, tensor_type) for name in names],
                [node("Mod", ["lhs", "rhs"], ["floor"], fmod=0),
                 node("Mod", ["lhs", "rhs"], ["trunc"], fmod=1),
                 node("Reciprocal", ["floor"], ["floor_reciprocal"]),
                 node("Reciprocal", ["trunc"], ["trunc_reciprocal"])],
                [], [((lhs, rhs), values)], opset=28)

    tiny = np.nextafter(np.float64(0), np.float64(1))
    extreme_lhs = np.array([np.finfo(np.float64).max, -np.finfo(np.float64).max, 7 * tiny, -7 * tiny])
    extreme_rhs = np.array([0.3, 0.3, 3 * tiny, 3 * tiny])
    fixture("test_elementwise_mod28_exact_f64", [port("lhs", (4,), f64), port("rhs", (4,), f64)],
            [port("floor_bits", (4,), i64), port("trunc_bits", (4,), i64)],
            [node("Mod", ["lhs", "rhs"], ["floor"]), node("Mod", ["lhs", "rhs"], ["trunc"], fmod=1),
             node("BitCast", ["floor"], ["floor_bits"], to=i64), node("BitCast", ["trunc"], ["trunc_bits"], to=i64)],
            [], [((extreme_lhs, extreme_rhs),
                  (np.remainder(extreme_lhs, extreme_rhs).view(np.int64), np.fmod(extreme_lhs, extreme_rhs).view(np.int64)))],
            opset=28)

    pow_cases = (
        ("float32_int64", TensorProto.FLOAT, i64,
         np.array([[-1.], [-0.], [2.]], dtype=np.float32),
         np.array([[-3, -2, 0, 3]], dtype=np.int64)),
        ("int32_float32", i32, TensorProto.FLOAT,
         np.array([[0], [2], [9]], dtype=np.int32),
         np.array([[0., 0.5, 2.5]], dtype=np.float32)),
        ("int64_float32", i64, TensorProto.FLOAT,
         np.array([[2], [16]], dtype=np.int64),
         np.array([[-1., 0.5, 2.5]], dtype=np.float32)),
        ("int64_int64_exact", i64, i64,
         np.array([-1, -1, -1, 2**53 + 1, -2**53 - 1, 3, 2, 0], dtype=np.int64),
         np.array([2**53 + 1, 2**53 + 2, np.iinfo(np.int64).max, 1, 1, 37, 62, 0], dtype=np.int64)),
    )
    for name, base_type, exponent_type, base, exponent in pow_cases:
        with np.errstate(divide="ignore"):
            expected = np.power(base, exponent).astype(base.dtype)
        fixture(f"test_elementwise_pow_{name}",
                [port("base", base.shape, base_type), port("exponent", exponent.shape, exponent_type)],
                [port("result", expected.shape, base_type)], [node("Pow", ["base", "exponent"], ["result"])],
                [], [((base, exponent), (expected,))])

    # These exponents are exactly distinguishable by the reference's widened computation,
    # but differ in parity after conversion to float32.
    parity_base = np.array([[-1.], [-0.]], dtype=np.float32)
    parity_exponent = np.array([[2**24 + 1, 2**24 + 2]], dtype=np.int64)
    parity_power = np.power(parity_base, parity_exponent).astype(parity_base.dtype)
    with np.errstate(divide="ignore"):
        parity_reciprocal = np.reciprocal(parity_power)
    fixture("test_elementwise_pow_float32_int64_parity",
            [port("base", parity_base.shape), port("exponent", parity_exponent.shape, i64)],
            [port("result", parity_power.shape), port("reciprocal", parity_power.shape)],
            [node("Pow", ["base", "exponent"], ["result"]), node("Reciprocal", ["result"], ["reciprocal"])],
            [], [((parity_base, parity_exponent), (parity_power, parity_reciprocal))])

    mean_x = np.array([[1., 2., -3.], [4., -5., 6.]], dtype=np.float64)
    mean_y = np.array([[2.], [-3.]], dtype=np.float64)
    mean_z = np.array([-4., 8., 2.], dtype=np.float64)
    for name, opset, arrays in (
        ("mean6_equal_shapes", 6, (mean_x, np.broadcast_to(mean_y, mean_x.shape),
                                   np.broadcast_to(mean_z, mean_x.shape))),
        ("mean13_broadcast", 13, (mean_y, mean_z, np.array(0.5, dtype=np.float64))),
    ):
        expected = np.mean(np.broadcast_arrays(*arrays), axis=0)
        fixture(f"test_elementwise_{name}",
                [port(port_name, value.shape, f64) for port_name, value in zip(("x", "y", "z"), arrays)],
                [port("result", expected.shape, f64)], [node("Mean", ["x", "y", "z"], ["result"])],
                [], [(arrays, (expected,))], opset=opset, ir_version=3 if opset == 6 else 8)

    for dtype, tensor_type in ((np.int32, i32), (np.int64, i64)):
        width = np.iinfo(dtype).bits
        lhs = np.array([[-3], [3], [np.iinfo(dtype).min]], dtype=dtype)
        rhs = np.array([[np.iinfo(dtype).min, -1, 0, 1, width - 1, width, width + 1,
                         np.iinfo(dtype).max]], dtype=dtype)
        sign, mask = 1 << (width - 1), (1 << width) - 1
        left = np.array([[(((int(a) << int(b)) + sign) & mask) - sign if 0 <= b < width else 0
                          for b in rhs[0]] for a in lhs[:, 0]], dtype=dtype)
        right = np.array([[int(a) >> (int(b) if 0 <= b < width else width)
                           for b in rhs[0]] for a in lhs[:, 0]], dtype=dtype)
        fixture(f"test_elementwise_bitshift28_{dtype.__name__}",
                [port("lhs", lhs.shape, tensor_type), port("rhs", rhs.shape, tensor_type)],
                [port("left", left.shape, tensor_type), port("right", right.shape, tensor_type)],
                [node("BitShift", ["lhs", "rhs"], ["left"], direction="LEFT"),
                 node("BitShift", ["lhs", "rhs"], ["right"], direction="RIGHT")],
                [], [((lhs, rhs), (left, right))], opset=28)

    cast_cases = (
        (np.uint32, np.int32, np.float32, i32, TensorProto.FLOAT,
         [0, 0x80000000, 1, 0x3f800001, 0xbf800001, 0x7f800000, 0xff800000, 0x7fc12345]),
        (np.uint64, np.int64, np.float64, i64, f64,
         [0, 0x8000000000000000, 1, 0x3ff0000000000001, 0xbff0000000000001,
          0x7ff0000000000000, 0xfff0000000000000, 0x7ff8123456789abc]),
    )
    for unsigned, signed, floating, int_type, float_type, patterns in cast_cases:
        floats = np.array(patterns, dtype=unsigned).reshape(2, 4).view(floating)
        ints = np.array(patterns[::-1], dtype=unsigned).reshape(2, 4).view(signed)
        fixture(f"test_elementwise_bitcast26_{floating.__name__}",
                [port("floats", floats.shape, float_type), port("ints", ints.shape, int_type)],
                [port("int_bits", floats.shape, int_type), port("float_bits", ints.shape, float_type),
                 port("round_trip_bits", ints.shape, int_type)],
                [node("BitCast", ["floats"], ["int_bits"], to=int_type),
                 node("BitCast", ["ints"], ["float_bits"], to=float_type),
                 # Observe exact float encodings, including the NaN payload and zero signs.
                 node("BitCast", ["float_bits"], ["round_trip_bits"], to=int_type)],
                [], [((floats, ints), (floats.view(signed), ints.view(floating), ints))], opset=26)

    element_data = port("data", ["B", "H", "W"])
    element_indices = port("indices", ["I", "J", "K"], i32)
    first_grid = np.arange(24).reshape(2, 3, 4)
    second_grid = np.arange(18).reshape(3, 2, 3)
    fixture("test_indexing_gather_elements_smaller_nonaxis", [element_data, element_indices],
            [port("out", ["I", "J", "K"])], [node("GatherElements", ["data", "indices"], ["out"], axis=-2)], [],
            [((first_grid, [[[-1, 0], [1, -3]]]), ([[[8, 1], [4, 1]]],)),
             ((second_grid, [[[-1], [0], [-2]], [[0], [-1], [1]]]), ([[[3], [0], [0]], [[6], [9], [9]]],))],
            opset=11)

    fixture("test_indexing_scatter_elements_smaller_nonaxis",
            [element_data, element_indices, port("updates", ["I", "J", "K"])],
            [port("out", ["B", "H", "W"])],
            [node("ScatterElements", ["data", "indices", "updates"], ["out"], axis=-2, reduction="none")], [],
            [((first_grid, [[[-1, 0], [0, -1]]], [[[90, 80], [70, 60]]]),
              ([[[70, 80, 2, 3], [4, 5, 6, 7], [90, 60, 10, 11]], first_grid[1]],)),
             ((second_grid, [[[-2]], [[-1]]], [[[-7]], [[-9]]]),
              ([[[-7, 1, 2], [3, 4, 5]], [[6, 7, 8], [-9, 10, 11]], second_grid[2]],))],
            opset=18)

    fixture("test_indexing_scatter9",
            [port("data", [2, 4]), port("indices", [1, 2], i32), port("updates", [1, 2])],
            [port("out", [2, 4])], [node("Scatter", ["data", "indices", "updates"], ["out"], axis=1)], [],
            [(([[0, 1, 2, 3], [4, 5, 6, 7]], [[3, 1]], [[-5, 9]]), ([[0, 9, 2, -5], [4, 5, 6, 7]],))],
            opset=9, ir_version=4)

    reductions = ("add", "mul", "min", "max")
    fixture("test_indexing_scatter_elements_duplicate_reductions",
            [port("data", [2, 3]), port("indices", [2, 3], i32), port("updates", [2, 3])],
            [port(reduction, [2, 3]) for reduction in reductions],
            [node("ScatterElements", ["data", "indices", "updates"], [reduction], axis=1, reduction=reduction)
             for reduction in reductions], [],
            [(([[2, 9, 5], [3, 6, 12]], [[-1, 2, 0], [1, -2, -1]], [[3, 7, 11], [-2, 4, 2]]),
              ([[13, 9, 15], [3, 8, 14]], [[22, 9, 105], [3, -48, 24]],
               [[2, 9, 3], [3, -2, 2]], [[11, 9, 7], [3, 6, 12]]))],
            opset=18)

    fixture("test_indexing_gathernd11_negative_tuples",
            [port("data", [2, 3, 2]), port("indices", [2, 2, 2], i64)],
            [port("out", [2, 2, 2])], [node("GatherND", ["data", "indices"], ["out"])], [],
            [((np.arange(12).reshape(2, 3, 2), [[[-1, -1], [-2, 1]], [[0, -3], [1, 0]]]),
              ([[[10, 11], [2, 3]], [[0, 1], [6, 7]]],))],
            opset=11)
    fixture("test_indexing_gathernd12_batch_dims",
            [port("data", [2, 2, 3, 2]), port("indices", [2, 2, 2, 1], i64)],
            [port("out", [2, 2, 2, 2])], [node("GatherND", ["data", "indices"], ["out"], batch_dims=2)], [],
            [((np.arange(24).reshape(2, 2, 3, 2), [[[[-1], [0]], [[0], [1]]], [[[-2], [-3]], [[2], [-2]]]]),
              ([[[[4, 5], [0, 1]], [[6, 7], [8, 9]]], [[[14, 15], [12, 13]], [[22, 23], [20, 21]]]],))],
            opset=12)

    scatter_grid = np.arange(12).reshape(3, 2, 2)
    fixture("test_indexing_scatternd11_unique",
            [port("data", [3, 2, 2]), port("indices", [2, 2], i64), port("updates", [2, 2])],
            [port("out", [3, 2, 2])], [node("ScatterND", ["data", "indices", "updates"], ["out"])], [],
            [((scatter_grid, [[-1, 0], [0, -1]], [[12, -2], [11, -1]]),
              ([[[0, 1], [11, -1]], [[4, 5], [6, 7]], [[12, -2], [10, 11]]],))],
            opset=11)
    fixture("test_indexing_scatternd_duplicate_reductions",
            [port("data", [3, 2, 2]), port("indices", [3, 2], i64), port("updates", [3, 2])],
            [port(reduction, [3, 2, 2]) for reduction in reductions],
            [node("ScatterND", ["data", "indices", "updates"], [reduction], reduction=reduction)
             for reduction in reductions], [],
            [((scatter_grid, [[-1, 0], [2, -2], [0, -1]], [[12, -2], [3, 4], [11, -1]]),
              ([[[0, 1], [13, 2]], [[4, 5], [6, 7]], [[23, 11], [10, 11]]],
               [[[0, 1], [22, -3]], [[4, 5], [6, 7]], [[288, -72], [10, 11]]],
               [[[0, 1], [2, -1]], [[4, 5], [6, 7]], [[3, -2], [10, 11]]],
               [[[0, 1], [11, 3]], [[4, 5], [6, 7]], [[12, 9], [10, 11]]]))],
            opset=18)

    # Multiple logical channels distinguish the block/channel ordering of DCR and CRD.
    packed = np.arange(16).reshape(1, 8, 1, 2)
    dcr = [[[[0, 4, 1, 5], [8, 12, 9, 13]], [[2, 6, 3, 7], [10, 14, 11, 15]]]]
    crd = [[[[0, 2, 1, 3], [4, 6, 5, 7]], [[8, 10, 9, 11], [12, 14, 13, 15]]]]
    fixture("test_indexing_depth_space_legacy_dcr",
            [port("data", packed.shape)], [port("spatial", [1, 2, 2, 4]), port("round_trip", packed.shape)],
            [node("DepthToSpace", ["data"], ["spatial"], blocksize=2),
             node("SpaceToDepth", ["spatial"], ["round_trip"], blocksize=2)],
            [], [((packed,), (dcr, packed))], opset=10)
    fixture("test_indexing_depth_space28_modes",
            [port("data", packed.shape)],
            [port("dcr", [1, 2, 2, 4]), port("crd", [1, 2, 2, 4]),
             port("dcr_round_trip", packed.shape), port("crd_round_trip", packed.shape)],
            [node("DepthToSpace", ["data"], ["dcr"], blocksize=2, mode="DCR"),
             node("DepthToSpace", ["data"], ["crd"], blocksize=2, mode="CRD"),
             node("SpaceToDepth", ["dcr"], ["dcr_round_trip"], blocksize=2, mode="DCR"),
             node("SpaceToDepth", ["crd"], ["crd_round_trip"], blocksize=2, mode="CRD")],
            [], [((packed,), (dcr, crd, packed, packed))], opset=28)

    def depth_to_space_crd(x):
        batch, channels, h, w = x.shape
        n, c, y, z = np.indices((batch, channels // 4, 2 * h, 2 * w))
        return x[n, c * 4 + y % 2 * 2 + z % 2, y // 2, z // 2]

    shapes = ((1, 8, 1, 2), (2, 4, 2, 1))
    samples = [np.arange(np.prod(shape)).reshape(shape) for shape in shapes]
    fixture("test_indexing_depth_space_symbolic", [port("data", ["N", "C", "H", "W"])],
            [port("spatial", ["N", None, None, None]), port("round_trip", ["N", "C", "H", "W"])],
            [node("DepthToSpace", ["data"], ["spatial"], blocksize=2, mode="CRD"),
             node("SpaceToDepth", ["spatial"], ["round_trip"], blocksize=2, mode="CRD")],
            [], [((sample,), (depth_to_space_crd(sample), sample)) for sample in samples], opset=28)

    fixture("test_indexing_eyelike_offset_dtype", [port("data", ["Rows", "Cols"])],
            [port("above", ["Rows", "Cols"], i32), port("below", ["Rows", "Cols"])],
            [node("EyeLike", ["data"], ["above"], k=2, dtype=i32), node("EyeLike", ["data"], ["below"], k=-1)],
            [], [((np.arange(rows * cols).reshape(rows, cols),),
                  (np.eye(rows, cols, k=2), np.eye(rows, cols, k=-1))) for rows, cols in ((2, 4), (3, 2))],
            opset=9, ir_version=4)

    hot_indices = np.array([[-5, -4, -1, 0], [2, 3, 4, 8]], dtype=np.int64)
    off_value, on_value = -2.5, 7.25
    for opset in (9, 11):
        effective = hot_indices if opset == 9 else np.where(hot_indices < 0, hot_indices + 4, hot_indices)
        expected = np.where(effective[:, None, :] == np.arange(4)[None, :, None], on_value, off_value)
        fixture(f"test_indexing_onehot{opset}_index_bounds",
                [port("indices", [2, 4], i64), port("values", [2])], [port("out", [2, 4, 4])],
                [node("OneHot", ["indices", "depth", "values"], ["out"], axis=-2)], [int64("depth", 4)],
                [((hot_indices, [off_value, on_value]), (expected,))], opset=opset, ir_version=4 if opset == 9 else 8)

    varying_ids = np.array([-1, 1, 6], dtype=np.int64)
    varying_values = np.array([-2.5, 7.25], dtype=np.float32)
    fixture("test_indexing_onehot_runtime_depth",
            [port("indices", [3], i64), port("depth", [], i64), port("values", [2])],
            [port("out", [None, 3])], [node("OneHot", ["indices", "depth", "values"], ["out"], axis=0)], [],
            [((varying_ids, np.int64(depth), varying_values),
              (np.where(np.arange(depth)[:, None] == np.where(varying_ids < 0, varying_ids + depth, varying_ids),
                        varying_values[1], varying_values[0]),)) for depth in (3, 5)],
            opset=11)

    sequence = np.arange(24, dtype=np.float32).reshape(3, 4, 2) / 4
    for name, opset, dtype, time_major in (
        ("reverse_sequence10_batch", 10, TensorProto.FLOAT, False),
        ("reverse_sequence10_time", 10, TensorProto.FLOAT, True),
        ("reverse_sequence28_bfloat16", 28, TensorProto.BFLOAT16, False),
    ):
        sequence_shape = ["T", "B", 2] if time_major else ["B", "T", 2]
        axes_attrs = {} if time_major else {"batch_axis": 0, "time_axis": 1}
        datasets = []
        for x, lengths in ((sequence, [0, 4, 2]), (sequence, [3, 0, 1]), (sequence[:2, :3], [3, 2])):
            times = np.arange(x.shape[1])[None, :]
            prefix = np.asarray(lengths)[:, None]
            order = np.where(times < prefix, prefix - times - 1, times)
            expected = x[np.arange(x.shape[0])[:, None], order]
            if time_major:
                x, expected = x.swapaxes(0, 1), expected.swapaxes(0, 1)
            datasets.append(((x, lengths), (expected,)))
        fixture(f"test_shape_index_{name}", [port("x", sequence_shape, dtype), port("lengths", ["B"], i64)],
                [port("out", sequence_shape, dtype)],
                [node("ReverseSequence", ["x", "lengths"], ["out"], **axes_attrs)], [], datasets, opset=opset)

    def padded(x, pads, mode, axes=None, value=0):
        if axes is None:
            axes = range(x.ndim)
        before, after = np.split(np.asarray(pads), 2)
        widths = [(0, 0)] * x.ndim
        for axis, low, high in zip(axes, before, after, strict=True):
            widths[axis] = (low, high)
        # NumPy does not accept negative widths: crop the original data before padding.
        crop = tuple(slice(max(-low, 0), extent - max(-high, 0))
                     for extent, (low, high) in zip(x.shape, widths, strict=True))
        positive = [(max(low, 0), max(high, 0)) for low, high in widths]
        kwargs = {"constant_values": value} if mode == "constant" else {}
        return np.pad(x[crop], positive, mode=mode, **kwargs)

    pad_grid = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
    pad_axes = [2, -3]
    for mode, opset in (("edge", 18), ("reflect", 18), ("wrap", 19)):
        runtime_axes = mode == "wrap"
        inputs = [port("x", pad_grid.shape), port("pads", [4], i64)]
        if runtime_axes:
            inputs.append(port("axes", [2], i32))
        axes_cases = (pad_axes, [1, -1]) if runtime_axes else (pad_axes, pad_axes)
        datasets = []
        for pads, axes in zip(([-1, 1, 2, 0], [1, 0, 0, -1]), axes_cases, strict=True):
            feeds = (pad_grid, pads, axes) if runtime_axes else (pad_grid, pads)
            datasets.append((feeds, (padded(pad_grid, pads, mode, axes),)))
        fixture(f"test_shape_index_pad{opset}_{mode}", inputs, [port("out", [None, None, None])],
                [node("Pad", ["x", "pads", "", "axes"], ["out"], mode=mode)],
                [] if runtime_axes else [int64("axes", pad_axes)], datasets, opset=opset)

    pad_plane = pad_grid[:, 0, :]
    fixture("test_shape_index_pad11_runtime_fill",
            [port("x", pad_plane.shape), port("pads", [4], i64), port("value", [])],
            [port("out", [None, None])], [node("Pad", ["x", "pads", "value"], ["out"])], [],
            [((pad_plane, pads, value), (padded(pad_plane, pads, "constant", value=value),))
             for pads, value in (([1, 0, 0, 2], -2.5), ([0, -1, 1, 1], 4.25))], opset=11)

    for opset, attr, mode, pads, value in (
        (1, "paddings", "constant", [1, 2, 0, 1], -1.5),
        (2, "pads", "edge", [0, 1, 2, 0], 0.0),
    ):
        expected = padded(pad_plane, pads, mode, value=value)
        fixture(f"test_shape_index_pad{opset}_attributes", [port("x", pad_plane.shape)],
                [port("out", expected.shape)],
                [node("Pad", ["x"], ["out"], mode=mode, value=value, **{attr: pads})],
                [], [((pad_plane,), (expected,))], opset=opset, ir_version=3)

    tile_data = np.arange(6, dtype=np.float32).reshape(2, 3)
    fixture("test_shape_index_tile6_runtime_repeats",
            [port("x", tile_data.shape), port("repeats", [2], i64)], [port("out", [None, None])],
            [node("Tile", ["x", "repeats"], ["out"])], [],
            [((tile_data, repeats), (np.tile(tile_data, repeats),)) for repeats in ((2, 3), (0, 2), (3, 0))],
            opset=6, ir_version=3)

    # Tile-1's actual schema binds both scalar controls to the same floating type as x.
    repeats, axis = 3, 1
    expected = np.tile(tile_data, (1, repeats))
    fixture("test_shape_index_tile1_scalars", [port("x", tile_data.shape)], [port("out", expected.shape)],
            [node("Tile", ["x", "repeats", "axis"], ["out"])],
            [numpy_helper.from_array(np.asarray(repeats, dtype=np.float32), "repeats"),
             numpy_helper.from_array(np.asarray(axis, dtype=np.float32), "axis")],
            [((tile_data,), (expected,))], opset=1, ir_version=3)

    for kind, shape, cases, output_rank, transform in (
        ("Squeeze", (1, 2, 1, 3, 1), ((-1, 0), (2, 0)), 3, np.squeeze),
        ("Unsqueeze", (2, 3), ((-1, 1), (2, -4)), 4, np.expand_dims),
    ):
        data = tile_data.reshape(shape)
        fixture(f"test_shape_index_{kind.lower()}13_runtime_axes",
                [port("x", shape), port("axes", [2], i64)], [port("out", [None] * output_rank)],
                [node(kind, ["x", "axes"], ["out"])], [],
                [((data, axes), (transform(data, axis=axes),)) for axes in cases], opset=13)

    fixture("test_shape_index_tile1_runtime_scalars",
            [port("x", tile_data.shape), port("repeats", []), port("axis", [])],
            [port("out", [None, None])], [node("Tile", ["x", "repeats", "axis"], ["out"])], [],
            [((tile_data, count, axis), (np.tile(tile_data, dimensions),))
             for count, axis, dimensions in ((2, 0, (2, 1)), (3, -1, (1, 3)))], opset=1, ir_version=3)
    fixture("test_shape_index_squeeze_symbolic_all",
            [port("x", [None, None, None])], [port("out", [None, None])],
            [node("Squeeze", ["x"], ["out"])], [],
            [((tile_data.reshape(shape),), (tile_data,)) for shape in ((1, 2, 3), (2, 3, 1))], opset=13)
    fixture("test_shape_index_pad19_variable_arity",
            [port("x", pad_plane.shape), port("pads", [None], i64), port("axes", [None], i32)],
            [port("out", [None, None])], [node("Pad", ["x", "pads", "", "axes"], ["out"], mode="wrap")], [],
            [((pad_plane, widths, axes), (padded(pad_plane, widths, "wrap", axes),))
             for widths, axes in (([-1, 2], [1]), ([1, 0, 1, -1], [1, 0]))], opset=19)
    fixture("test_shape_index_gathernd_symbolic_tuple_width",
            [port("x", tile_data.shape), port("tuples", [2, "K"], i64)], [port("out", [2, 3])],
            [node("GatherND", ["x", "tuples"], ["out"])], [],
            [((tile_data, [[-1], [0]]), (tile_data[[1, 0]],))], opset=13)
    fixture("test_shape_index_scatternd_empty_tuples",
            [port("x", tile_data.shape), port("tuples", [2, "K"], i64), port("patches", [2, 2, 3])],
            [port("out", tile_data.shape)], [node("ScatterND", ["x", "tuples", "patches"], ["out"], reduction="add")], [],
            [((tile_data, np.empty((2, 0), dtype=np.int64), np.stack([tile_data + 10, tile_data * -2])),
              (np.full_like(tile_data, 10),))], opset=18)

    fixture("test_shape_index_squeeze11_symbolic_selected",
            [port("x", [2, "Singleton", 3])], [port("out", list(tile_data.shape))],
            [node("Squeeze", ["x"], ["out"], axes=[-2])], [],
            [((tile_data[:, None, :],), (tile_data,))], opset=11)
    fixture("test_shape_index_unsqueeze1_attribute",
            [port("x", tile_data.shape)], [port("out", [1, 2, 1, 3])],
            [node("Unsqueeze", ["x"], ["out"], axes=[2, 0])], [],
            [((tile_data,), (tile_data[None, :, None, :],))], opset=1, ir_version=3)

    large = 1 << 62
    arg_data = np.array([[-large, -large - 1, -large - 1, -3],
                         [large, large + 1, 1, large + 1],
                         [-large, -large + 1, -large + 1, -large]], dtype=np.int64)
    arg_cases = (
        ("min_first", "ArgMin", 1, 0, [[1], [2], [0]]),
        ("min_last", "ArgMin", 0, 1, [2, 2, 3]),
        ("max_first", "ArgMax", 0, 0, [3, 1, 1]),
        ("max_last", "ArgMax", 1, 1, [[3], [3], [2]]),
    )
    fixture("test_reduction_arg_indices_ties_int64", [port("x", arg_data.shape, i64)],
            [port(name, [3, 1] if keep else [3], i64) for name, _, keep, _, _ in arg_cases],
            [node(kind, ["x"], [name], axis=-1, keepdims=keep, select_last_index=last)
             for name, kind, keep, last, _ in arg_cases],
            [], [((arg_data,), tuple(expected for _, _, _, _, expected in arg_cases))], opset=12)

    scan = np.array([[2, -3, 5], [7, 11, -13]], dtype=np.int32)
    for width, axis_type in ((32, i32), (64, i64)):
        fixture(f"test_reduction_cumsum_runtime_int{width}_axis",
                [port("x", ["Rows", "Cols"], i32), port("axis", [], axis_type)],
                [port("out", ["Rows", "Cols"], i32)],
                [node("CumSum", ["x", "axis"], ["out"], reverse=1, exclusive=1)], [],
                [((scan, 0), ([[7, 11, -13], [0, 0, 0]],)),
                 ((scan, -1), ([[2, 5, 0], [-2, -13, 0]],)),
                 ((scan[:, :1], -1), ([[0], [0]],)),
                 ((scan[:, :0], -1), (scan[:, :0],))], opset=11)

    hardmax_data = [[[-3, 8, 8], [8, 7, -1]], [[0, 1, 2], [3, 1, 3]]]
    for name, opset, attributes, expected in (
        ("hardmax11_flatten", 11, {}, [[[0, 1, 0], [0, 0, 0]], [[0, 0, 0], [1, 0, 0]]]),
        ("hardmax13_single_axis", 13, {"axis": -2}, [[[0, 1, 1], [1, 0, 0]], [[0, 1, 0], [1, 0, 1]]]),
    ):
        fixture(f"test_reduction_{name}", [port("x", [2, 2, 3])], [port("out", [2, 2, 3])],
                [node("Hardmax", ["x"], ["out"], **attributes)], [],
                [((hardmax_data,), (expected,))], opset=opset)

    reduction_data = np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 8 - 1
    reduction_cases = (
        ("sum", "ReduceSum", np.sum),
        ("mean", "ReduceMean", np.mean),
        ("product", "ReduceProd", np.prod),
        ("min", "ReduceMin", np.min),
        ("max", "ReduceMax", np.max),
    )
    fixture("test_reduction_runtime_axes18_keepdims",
            [port("x", reduction_data.shape), port("axes", [None], i64)],
            [port(name, [None, None, None]) for name, _, _ in reduction_cases],
            [node(kind, ["x", "axes"], [name]) for name, kind, _ in reduction_cases], [],
            [((reduction_data, axes),
              tuple(compute(reduction_data, axis=axes or None, keepdims=True)
                    for _, _, compute in reduction_cases)) for axes in ((2, -3), (1,), ())], opset=18)
    fixture("test_reduction_runtime_axes18_dropdims",
            [port("x", reduction_data.shape), port("axes", [2], i64)], [port("out", [None])],
            [node("ReduceMean", ["x", "axes"], ["out"], keepdims=0)], [],
            [((reduction_data, axes), (np.mean(reduction_data, axis=axes),))
             for axes in ((2, -3), (1, -1))], opset=18)

    # An empty axes vector skips only the reduction step of this composite op.
    fixture("test_reduction_sumsquare18_runtime_empty_axes_noop",
            [port("x", reduction_data.shape), port("axes", [None], i64)], [port("out", [None, None, None])],
            [node("ReduceSumSquare", ["x", "axes"], ["out"], noop_with_empty_axes=1)], [],
            [((reduction_data, axes), (np.sum(np.square(reduction_data), axis=axes, keepdims=True),))
             for axes in ((-2,), ())], opset=18)

    bool_data = np.array([[True, True, True], [False, True, False], [False, False, False]])
    fixture("test_reduction_bool_extrema20", [port("x", ["Rows", "Cols"], boolean)],
            [port(name, ["Rows"], boolean) for name in ("minimum", "maximum")],
            [node("ReduceMin", ["x", "axes"], ["minimum"], keepdims=0),
             node("ReduceMax", ["x", "axes"], ["maximum"], keepdims=0)], [int64("axes", [-1])],
            [((x,), (np.all(x, axis=-1), np.any(x, axis=-1))) for x in (bool_data, bool_data[:, :0])], opset=20)

    empty_cases = (
        ("sum", "ReduceSum", 0),
        ("product", "ReduceProd", 1),
        ("min", "ReduceMin", np.inf),
        ("max", "ReduceMax", -np.inf),
        ("log_sum_exp", "ReduceLogSumExp", -np.inf),
    )
    fixture("test_reduction_empty_identities18", [port("x", ["Rows", "Cols"])],
            [port(name, ["Rows", 1]) for name, _, _ in empty_cases],
            [node(kind, ["x", "axes"], [name]) for name, kind, _ in empty_cases], [int64("axes", [-1])],
            [((np.empty((rows, cols)),), tuple(np.full((rows, 1), identity) for _, _, identity in empty_cases))
             for rows, cols in ((2, 0), (0, 3))], opset=18)

    product_data = np.array([[-2, 0, 5], [7, -3, -2]], dtype=np.int64)
    fixture("test_reduction_cumprod26_runtime_axis",
            [port("x", ["Rows", "Cols"], i64), port("axis", [], i64)],
            [port("out", ["Rows", "Cols"], i64)],
            [node("CumProd", ["x", "axis"], ["out"], reverse=1, exclusive=1)], [],
            [((product_data, 0), ([[7, -3, -2], [1, 1, 1]],)),
             ((product_data, -1), ([[0, 5, 1], [6, -2, 1]],)),
             ((product_data[:, :0], -1), (product_data[:, :0],))], opset=26)

    h = 1 << 53  # Integer means beyond this threshold can lose precision through FP64.
    mean_data = np.array([[h + 1, h + 1, h + 2], [-h - 1, -h - 1, -h - 2],
                          [h + 1, -h, 4], [-h - 1, h, -4], [4 * h + 7, -h, 2]], dtype=np.int64)
    fixture("test_reduction_mean18_exact_int64", [port("x", mean_data.shape, i64), port("axes", [1], i64)],
            [port("out", [None], i64)], [node("ReduceMean", ["x", "axes"], ["out"], keepdims=0)], [],
            [((mean_data, [-1]), ([h + 1, -h - 1, 1, -1, h + 3],)),
             ((mean_data, [0]), ([(4 * h + 7) // 5, -(h // 5), 0],))], opset=18)

    older_integer = np.array([[1, 4], [0, 16]], dtype=np.int64)
    fixture("test_reduction_historical_int64_norm_and_logs", [port("x", older_integer.shape, i64)],
            [port(name, [2], i64) for name in ("l2", "log", "logexp")],
            [node(kind, ["x", "axes"], [name], keepdims=0) for kind, name in
             (("ReduceL2", "l2"), ("ReduceLogSum", "log"), ("ReduceLogSumExp", "logexp"))],
            [int64("axes", [-1])], [((older_integer,), ([4, 16], [1, 2], [4, 16]))], opset=18)

    tiny = np.asarray([1], dtype=np.uint32).view(np.float32)[0]
    zero_keys = np.array([[0., -0., tiny, -tiny], [-0., 0., -0., 0.]], dtype=np.float32)
    fixture("test_reduction_signed_zero_ties", [port("x", zero_keys.shape)],
            [port("values", [2, 2]), port("indices", [2, 2], i64), port("last_min", [2], i64)],
            [node("TopK", ["x", "k"], ["values", "indices"], sorted=0),
             node("ArgMin", ["x"], ["last_min"], axis=-1, keepdims=0, select_last_index=1)],
            [int64("k", [2])], [((zero_keys,), ([[tiny, 0.], [-0., 0.]], [[2, 0], [0, 1]], [3, 3]))], opset=13)

    fixture("test_reduction_hardmax_symbolic_empty", [port("x", ["Rows", "Cols"])],
            [port("out", ["Rows", "Cols"])], [node("Hardmax", ["x"], ["out"])], [],
            [((x,), (x,)) for x in (np.empty((2, 0)), np.empty((0, 3)))] +
            [((np.array([[2, 2, 1], [-10, -3, -5]]),), ([[1, 0, 0], [0, 1, 0]],))], opset=13)

    def quantized_pair(version, x, scale, zero, quantized, restored, *, storage=TensorProto.INT8,
                       input_type=TensorProto.FLOAT, scale_type=TensorProto.FLOAT, output_type=TensorProto.FLOAT,
                       layout=None, quantization=None, dequantization=None):
        layout = {} if layout is None else layout
        ir_version = 13 if version >= 25 else 12 if version >= 24 else 10 if version >= 21 else 9 if version >= 19 else 7
        fixture(f"test_quantization_history_{version}",
                [port("x", np.shape(x), input_type), port("scale", np.shape(scale), scale_type),
                 port("zero", np.shape(zero), storage)],
                [port("q", np.shape(x), storage), port("y", np.shape(x), output_type)],
                [node("QuantizeLinear", ["x", "scale", "zero"], ["q"], **layout, **(quantization or {})),
                 node("DequantizeLinear", ["q", "scale", "zero"], ["y"], **layout, **(dequantization or {}))],
                [], [((x, scale, zero), (quantized, restored))], opset=version, ir_version=ir_version)

    # Every revision selects a changed contract, not just the same node in a newer envelope.
    quantized_pair(10, [-600, -3, -1, 1, 3, 600], 2, 13, [0, 11, 13, 13, 15, 255],
                   [-26, -4, 0, 0, 4, 484], storage=TensorProto.UINT8)
    quantized_pair(13, [[-3, 14, .75], [5, -14, -.75]], [2, 4, .5], [1, -2, 3],
                   [[-1, 2, 5], [3, -6, 1]], [[-4, 16, 1], [4, -16, -1]], layout={"axis": -1})
    quantized_pair(19, [-1.25, .75, 60], .5, 2, [0, 4, 122], [-1, 1, 60],
                   input_type=TensorProto.FLOAT16, scale_type=TensorProto.FLOAT16, output_type=TensorProto.FLOAT16)
    quantized_pair(21, [[1, 5, 6], [-30, 2, 60]], [[2, 3], [1, 4]], [[1, -2], [0, 3]],
                   [[1, 3, 0], [-8, 2, 7]], [[0, 4, 6], [-8, 2, 16]], storage=TensorProto.INT4,
                   layout={"axis": -1, "block_size": 2})
    quantized_pair(23, [.5001, -1.5001], 1, 1, [2, -1], [1, -2], scale_type=TensorProto.FLOAT16,
                   quantization={"precision": TensorProto.FLOAT}, dequantization={"output_dtype": TensorProto.FLOAT})
    quantized_pair(24, [.125, 3, 12], [.25, 2, 4], [0, -1, 2], [0, 1, 5], [0, 4, 12],
                   scale_type=TensorProto.FLOAT8E8M0, layout={"axis": 0},
                   dequantization={"output_dtype": TensorProto.FLOAT})
    quantized_pair(25, [-10, -1.5, -.5, .5, 1.5, 10], 1, -1, [-2, -2, -1, -1, 1, 1],
                   [-1, -1, 0, 0, 2, 2], storage=TensorProto.INT2)

    bf16 = TensorProto.BFLOAT16
    pivot = [[0, 2], [3, 4]]
    singular = [[1, 2], [2, 4]]
    det_matrices = (
        (np.array([pivot, singular]), [-6, 0]),
        (np.array([[[0, 1, 0], [0, 0, 2], [3, 0, 0]]]), [6]),
        (np.array([[[-3]], [[5]]]), [-3, 5]),
        (np.empty((2, 0, 0)), [1, 1]),
        (np.empty((0, 2, 2)), []),
    )
    for suffix, dtype, version in (("float", TensorProto.FLOAT, 11), ("f16", TensorProto.FLOAT16, 11),
                                   ("bf16", bf16, 22)):
        fixture(f"test_linear_det_{suffix}", [port("x", ["B", "N", "N"], dtype)], [port("out", ["B"], dtype)],
                [node("Det", ["x"], ["out"])], [],
                [((x,), (out,)) for x, out in det_matrices], opset=version)
    fixture("test_linear_det_scalar", [port("x", ["N", "N"])], [port("out", [])],
            [node("Det", ["x"], ["out"])], [],
            [((pivot,), (-6,)), ((singular,), (0,)), ((np.empty((0, 0)),), (1,))], opset=11)

    fixture("test_linear_einsum_implicit", [port("x", ["K", 2]), port("y", ["K", 3])], [port("out", [3, 2])],
            [node("Einsum", ["x", "y"], ["out"], equation="zb, zA")], [],
            [(([[1, 2], [3, 4]], [[2, 1, 3], [1, 0, 2]]), ([[5, 8], [1, 2], [9, 14]],)),
             ((np.empty((0, 2)), np.empty((0, 3))), (np.zeros((3, 2)),))], opset=12)

    fixture("test_linear_einsum_int64_diagonal", [port("x", ["N", "N"], i64)],
            [port("diagonal", ["N"], i64), port("trace", [], i64)],
            [node("Einsum", ["x"], [name], equation=equation)
             for name, equation in (("diagonal", "ii->i"), ("trace", "ii->"))], [],
            [(([[2**53 + 1, 7], [8, -2]],), ([2**53 + 1, -2], 2**53 - 1)),
             ((np.empty((0, 0), dtype=np.int64),), ([], 0))], opset=12)
    fixture("test_linear_einsum_bf16_diagonal", [port("x", [2, 3, 2], bf16)], [port("out", [3, 2], bf16)],
            [node("Einsum", ["x"], ["out"], equation="iji->ji")], [],
            [(([[[1, 9], [2, 8], [3, 7]], [[6, 4], [5, -2], [0, -3]]],),
              ([[1, 4], [2, -2], [3, -3]],))], opset=28)

    ellipsis_a = np.array([[[1, 2]], [[3, 4]]])
    ellipsis_b = np.array([[[2, 1], [1, 3], [4, 0]]])
    ellipsis_c = np.array([[[1, -1]]])
    for suffix, dtype, version in (("float", TensorProto.FLOAT, 12), ("bf16", bf16, 28)):
        fixture(f"test_linear_einsum_ellipsis_{suffix}",
                [port("a", ["B", 1, "K"], dtype), port("b", [1, 3, "K"], dtype), port("c", [1, 1, "K"], dtype)],
                [port("out", ["B", 3], dtype)],
                [node("Einsum", ["a", "b", "c"], ["out"], equation="...i,...i,...i->...")], [],
                [((ellipsis_a, ellipsis_b, ellipsis_c), ([[0, -5, 4], [2, -9, 12]],)),
                 ((ellipsis_a[:0], ellipsis_b, ellipsis_c), (np.empty((0, 3)),)),
                 ((ellipsis_a[..., :0], ellipsis_b[..., :0], ellipsis_c[..., :0]), (np.zeros((2, 3)),))],
                opset=version)

    trilu_x = np.array([[[1, 2, 3], [4, 5, 6]], [[-1, -2, -3], [-4, -5, -6]]])
    fixture("test_linear_trilu_runtime_diagonal", [port("x", ["B", "M", "N"], i64), port("k", [], i64)],
            [port(name, ["B", "M", "N"], i64) for name in ("upper", "lower")],
            [node("Trilu", ["x", "k"], ["upper"]), node("Trilu", ["x", "k"], ["lower"], upper=0)], [],
            [((trilu_x, 1), ([[[0, 2, 3], [0, 0, 6]], [[0, -2, -3], [0, 0, -6]]],
                            [[[1, 2, 0], [4, 5, 6]], [[-1, -2, 0], [-4, -5, -6]]])),
             ((trilu_x, -1), (trilu_x, [[[0, 0, 0], [4, 0, 0]], [[0, 0, 0], [-4, 0, 0]]])),
             ((trilu_x[:, :0, :], 0), (trilu_x[:, :0, :], trilu_x[:, :0, :]))], opset=14)

    gemm_a = [[1, 4], [2, 5], [3, 6]]
    gemm_b = [[1, 0, 2], [-1, 1, 0]]
    for version in (1, 6, 7, 9, 11, 13):
        dtype = i64 if version == 9 else TensorProto.FLOAT
        alpha, beta = (2., -3.) if dtype == i64 else (0.5, -2.)
        expected = [[8, 11], [26, 11]] if dtype == i64 else [[-0.5, 6.5], [4, 6.5]]
        attrs = {"broadcast": 1} if version < 7 else {}
        fixture(f"test_linear_gemm_opset{version}",
                [port("a", [3, 2], dtype), port("b", [2, 3], dtype), port("c", [2], dtype)],
                [port("out", [2, 2], dtype)],
                [node("Gemm", ["a", "b", "c"], ["out"], transA=1, transB=1, alpha=alpha, beta=beta, **attrs)], [],
                [((gemm_a, gemm_b, [2, -3]), (expected,))], opset=version, ir_version=3 if version < 9 else 8)
    fixture("test_linear_gemm_no_bias", [port("a", [3, 2]), port("b", [2, 3])], [port("out", [2, 2])],
            [node("Gemm", ["a", "b"], ["out"], transA=1, transB=1, alpha=-0.5, beta=2.)], [],
            [((gemm_a, gemm_b), ([[-3.5, -0.5], [-8, -0.5]],))], opset=11)
    fixture("test_linear_gemm_legacy_exact_symbolic_bias",
            [port("a", ["M", 2]), port("b", [2, "N"]), port("c", ["BiasM", "BiasN"])],
            [port("out", ["M", "N"])],
            [node("Gemm", ["a", "b", "c"], ["out"], alpha=0.5, beta=2.)], [],
            [(([[1, 2], [3, 4]], [[2, -2, 4], [1, 3, 2]], [[1, 2, 3], [4, 5, 6]]),
              ([[4, 6, 10], [13, 13, 22]],))], opset=6, ir_version=3)
    fixture("test_linear_gemm_fractional_integral_coefficients",
            [port("a", [1, 2], i32), port("b", [2, 1], i32), port("c", [1], i32)],
            [port("out", [1, 1], i32)], [node("Gemm", ["a", "b", "c"], ["out"], alpha=0.5, beta=-0.5)], [],
            [(([[2, 3]], [[3], [1]], [3]), ([[3]],)),
             (([[-1, 0]], [[3], [1]], [2]), ([[-2]],))], opset=13)

    fixture("test_linear_matmul_int64_vectors", [port("a", ["K"], i64), port("b", ["K"], i64)],
            [port("out", [], i64)], [node("MatMul", ["a", "b"], ["out"])], [],
            [(([2**53 + 1, 3], [1, -2]), (2**53 - 5,)), (([], []), (0,))], opset=9)
    fixture("test_linear_matmul_vector_batch", [port("a", ["K"]), port("b", ["B", "K", 2])],
            [port("out", ["B", 2])], [node("MatMul", ["a", "b"], ["out"])], [],
            [(([2, -1], [[[1, 2], [3, 4]], [[0, 5], [-2, 1]]]), ([[-1, 0], [2, 9]],)),
             (([], np.empty((2, 0, 2))), (np.zeros((2, 2)),)),
             (([2, -1], np.empty((0, 2, 2))), (np.empty((0, 2)),))], opset=13)

    spatial_x = np.arange(1, 5).reshape(1, 1, 2, 2, 1, 1)
    fixture("test_spatial_conv_symbolic_nd",
            [port("x", spatial_x.shape), port("w", [1, 1, "K", 1, 1, 1])],
            [port("out", [1, 1, None, 2, 1, 1])], [node("Conv", ["x", "w"], ["out"])], [],
            [((spatial_x, np.array([2, 3]).reshape(1, 1, 2, 1, 1, 1)), (np.array([11, 16]).reshape(1, 1, 1, 2, 1, 1),)),
             ((spatial_x, np.array([5]).reshape(1, 1, 1, 1, 1, 1)), (spatial_x * 5,))])
    fixture("test_spatial_maxpool_nd",
            [port("x", spatial_x.shape)], [port("out", [1, 1, 1, 2, 1, 1]), port("indices", [1, 1, 1, 2, 1, 1], i64)],
            [node("MaxPool", ["x"], ["out", "indices"], kernel_shape=[2, 1, 1, 1])], [],
            [((spatial_x,), (spatial_x[:, :, 1:], np.array([2, 3]).reshape(1, 1, 1, 2, 1, 1)))])

    for name, dtype, opset in (("legacy", TensorProto.FLOAT, 1), ("bf16", bf16, 22)):
        fixture(f"test_spatial_convtranspose_grouped_{name}",
                [port("x", [1, 4, 1], dtype), port("w", [4, 1, "K"], dtype), port("b", [2], dtype)],
                [port("out", [1, 2, "K"], dtype)], [node("ConvTranspose", ["x", "w", "b"], ["out"], group=2)], [],
                [(([[[2], [1], [4], [3]]], [[[1, 2]], [[-1, 3]], [[10, 1]], [[1, -1]]], [1, -2]),
                  ([[[2, 8], [41, -1]]],))], opset=opset, ir_version=3 if opset == 1 else 10)
    fixture("test_spatial_convtranspose_asymmetric_output_padding",
            [port("x", [1, 1, "W"]), port("w", [1, 1, 2])], [port("out", [1, 1, None])],
            [node("ConvTranspose", ["x", "w"], ["out"], strides=[2], dilations=[2], pads=[1, 0], output_padding=[1])], [],
            [(([[[1, 2]]], [[[1, 10]]]), ([[[0, 12, 0, 20, 0]]],)),
             (([[[1]]], [[[1, 10]]]), ([[[0, 10, 0]]],))], opset=11)
    fixture("test_spatial_convtranspose_explicit_shape_overrides_pads",
            [port("x", [1, 1, "W"]), port("w", [1, 1, 3])], [port("out", [1, 1, 4])],
            [node("ConvTranspose", ["x", "w"], ["out"], strides=[2], pads=[2, 2], output_shape=[4])], [],
            [(([[[1, 2]]], [[[1, 10, 100]]]), ([[[10, 102, 20, 200]]],))], opset=11)

    fixture("test_spatial_lppool_float_p_legacy", [port("x", [1, 1, 2])],
            [port("local", [1, 1, 1]), port("global", [1, 1, 1])],
            [node("LpPool", ["x"], ["local"], kernel_shape=[2], p=1.5),
             node("GlobalLpPool", ["x"], ["global"], p=1.5)], [],
            [(([[[1, -4]]],), ([[[9 ** (2/3)]]], [[[9 ** (2/3)]]]))], opset=1, ir_version=3)
    fixture("test_spatial_lppool_dilated_ceil", [port("x", [1, 1, "W"], bf16)], [port("out", [1, 1, None], bf16)],
            [node("LpPool", ["x"], ["out"], kernel_shape=[2], strides=[2], dilations=[2], ceil_mode=1, p=1)], [],
            [(([[[1, -2, 3, -4]]],), ([[[4, 3]]],))], opset=22, ir_version=10)
    fixture("test_spatial_maxunpool_runtime_shape",
            [port("x", [1, 1, 2]), port("indices", [1, 1, 2], i64), port("size", [3], i64)],
            [port("out", [1, 1, None])],
            [node("MaxUnpool", ["x", "indices", "size"], ["out"], kernel_shape=[2], strides=[2])], [],
            [(([[[7, -3]]], [[[1, 3]]], [1, 1, 5]), ([[[0, 7, 0, -3, 0]]],)),
             (([[[7, -3]]], [[[1, 3]]], [1, 1, 2]), ([[[0, 7]]],)),
             (([[[7, -3]]], [[[1, 1]]], [1, 1, 2]), ([[[0, -3]]],))], opset=11)
    fixture("test_spatial_deformconv_1d_fractional",
            [port("x", [1, 1, "W"]), port("w", [1, 1, 1]), port("offset", [1, 1, "W"]),
             port("b", [1]), port("mask", [1, 1, "W"])],
            [port("out", [1, 1, "W"])],
            [node("DeformConv", ["x", "w", "offset", "b", "mask"], ["out"])], [],
            [(([[[2, 4, 6, 8]]], [[[2]]], [[[.5, .5, .5, .5]]], [1], [[[1, 2, 0, 1]]]),
              ([[[7, 21, 1, 9]]],))], opset=19, ir_version=10)

    f16, f64 = TensorProto.FLOAT16, TensorProto.DOUBLE
    layer_x = np.arange(0, 8, 2, dtype=np.float32).reshape(1, 2, 2)
    layer_s = np.array([[2], [3]], dtype=np.float16)
    layer_y = ((layer_x - 3) / 3).astype(np.float16) * layer_s + np.float16(.5)
    fixture("test_normalization_layer_fp16_broadcast_stats",
            [port("x", ["Batch", 2, 2], f16), port("scale", [2, 1], f16), port("bias", [], f16)],
            [port("y", ["Batch", 2, 2], f16), port("mean", ["Batch", 1, 1]), port("inv", ["Batch", 1, 1])],
            [node("LayerNormalization", ["x", "scale", "bias"], ["y", "mean", "inv"], axis=1, epsilon=4.)], [],
            [((layer_x, layer_s, .5), (layer_y, [[[3]]], [[[1/3]]]))], opset=17)
    fixture("test_normalization_layer_bf16_stash",
            [port("x", [1, 2]), port("scale", [])], [port("y", [1, 2]), port("inv", [1, 1], bf16)],
            [node("LayerNormalization", ["x", "scale", ""], ["y", "", "inv"], epsilon=3., stash_type=16)], [],
            [(([[1, 3]], 2), ([[-1, 1]], [[.5]]))], opset=17)
    fixture("test_normalization_rms_mixed_types",
            [port("x", [1, 2], f16), port("scale", [2], f64)], [port("y", [1, 2], f64)],
            [node("RMSNormalization", ["x", "scale"], ["y"], epsilon=1.5, stash_type=11)], [],
            [(([[1, 2]], [2, 3]), ([[1, 3]],))], opset=23, ir_version=10)

    group_x = [[[1], [3], [2], [6]]]
    fixture("test_normalization_group18_group_affine", [port("x", [1, 4, 1]), port("s", [2]), port("b", [2])],
            [port("y", [1, 4, 1])], [node("GroupNormalization", ["x", "s", "b"], ["y"], num_groups=2, epsilon=0.)], [],
            [((group_x, [2, 3], [10, -1]), ([[[8], [12], [-4], [2]]],))], opset=18)
    fixture("test_normalization_group21_symbolic_channels",
            [port("x", [1, "Channels", 1], f64), port("s", ["Channels"], f64), port("b", ["Channels"], f64)],
            [port("y", [1, "Channels", 1], f64)],
            [node("GroupNormalization", ["x", "s", "b"], ["y"], num_groups=2, epsilon=0., stash_type=11)], [],
            [((group_x, [2, 3, 4, 5], [10, -1, 1, 2]), ([[[8], [2], [-3], [7]]],)),
             (([[[1], [2], [3], [1], [2], [3]]], [1] * 6, [0] * 6),
              (np.tile(np.asarray([-1, 0, 1]) * np.sqrt(1.5), 2).reshape(1, 6, 1),))], opset=21, ir_version=10)
    for suffix, version, dtype in (("v1", 1, TensorProto.FLOAT), ("bf16", 22, bf16)):
        shape = [1, 2, 1, 2]
        attrs = {"consumed_inputs": [0, 0, 0]} if version == 1 else {}
        fixture(f"test_normalization_instance_{suffix}", [port("x", shape, dtype), port("s", [2], dtype), port("b", [2], dtype)],
                [port("y", shape, dtype)], [node("InstanceNormalization", ["x", "s", "b"], ["y"], epsilon=0., **attrs)], [],
                [(([[[[-1, 1]], [[2, 6]]]], [2, 3], [1, -1]), ([[[[-1, 3]], [[-4, 2]]]],))],
                opset=version, ir_version=3 if version == 1 else 10)
    fixture("test_normalization_lrn_even_window_v1", [port("x", [1, "C"])], [port("y", [1, "C"])],
            [node("LRN", ["x"], ["y"], size=2, alpha=2., beta=1., bias=1.)], [],
            [(([[1, 2, 3]],), ([[1/6, 2/14, 3/10]],)), (([[2]],), ([[2/5]],))], opset=1, ir_version=3)
    fixture("test_normalization_lp_stable_scale", [port("x", [3, 2], f64)], [port("y", [3, 2], f64)],
            [node("LpNormalization", ["x"], ["y"], p=2)], [],
            [(([[1e300, 1e300], [0., 0.], [1e-300, -1e-300]],),
              (np.array([[1, 1], [0, 0], [1, -1]]) / np.sqrt(2),))], opset=1, ir_version=3)
    fixture("test_normalization_mvn_v9_constant_channel", [port("x", [1, 2, 1, 2])], [port("y", [1, 2, 1, 2])],
            [node("MeanVarianceNormalization", ["x"], ["y"])], [],
            [(([[[[1, 3]], [[5, 5]]]],), ([[[[-1, 1]], [[0, 0]]]],))], opset=9)
    fixture("test_normalization_mvn_symbolic_axis", [port("x", [1, "W"], f64)], [port("y", [1, "W"], f64)],
            [node("MeanVarianceNormalization", ["x"], ["y"], axes=[-1])], [],
            [(([[1e12 + 1, 1e12 + 3]],), ([[-1, 1]],)), (([[1]],), ([[0]],))], opset=13)
    fixture("test_normalization_batch_mixed_singleton",
            [port("x", [1, 2], f16), port("s", [2], f64), port("b", [2], f64),
             port("previous_mean", [2], bf16), port("previous_var", [2], bf16)],
            [port("y", [1, 2], f16), port("running_mean", [2], bf16), port("running_var", [2], bf16)],
            [node("BatchNormalization", ["x", "s", "b", "previous_mean", "previous_var"],
                  ["y", "running_mean", "running_var"], training_mode=1, epsilon=1., momentum=.5)], [],
            [(([[6, 10]], [2, 3], [2, 3], [2, 2], [4, 8]), ([[2, 3]], [4, 6], [2, 4]))], opset=15)

    i32 = TensorProto.INT32
    fixture("test_image_center_crop_pad_runtime",
            [port("x", [1, "H", "W"], i32), port("sizes", [2], i32)], [port("y", [1, None, None], i32)],
            [node("CenterCropPad", ["x", "sizes"], ["y"], axes=[-1, 1])], [],
            [((np.arange(1, 11).reshape(1, 5, 2), [3, 2]), ([[[3, 4, 0], [5, 6, 0]]],)),
             ((np.zeros((1, 0, 1)), [2, 2]), (np.zeros((1, 2, 2)),)),
             (([[[1, 2, 3]]], [2, 0]), (np.zeros((1, 0, 2)),))], opset=18)

    pixels = [[[[1, 2], [3, 4]]]]
    for version, attrs in ((1, {"height_scale": 2., "width_scale": 2.}), (7, {"scales": [1., 1., 2., 2.]})):
        fixture(f"test_image_upsample_v{version}", [port("x", [1, 1, 2, 2])], [port("y", [1, 1, 4, 4])],
                [node("Upsample", ["x"], ["y"], **attrs)], [],
                [((pixels,), ([[[[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 4, 4], [3, 3, 4, 4]]]],))],
                opset=version, ir_version=3)
    fixture("test_image_resize10_fractional_scale", [port("x", [3]), port("scale", [1])], [port("y", [None])],
            [node("Resize", ["x", "scale"], ["y"])], [],
            [(([3, 10, 20], [1.5]), ([3, 3, 10, 20],)), (([3, 10, 20], [.5]), ([3],))], opset=10)
    fixture("test_image_resize11_unshifted_ceil", [port("x", [3]), port("roi", [0]), port("scale", [1])],
            [port("y", [6])],
            [node("Resize", ["x", "roi", "scale"], ["y"], coordinate_transformation_mode="tf_half_pixel_for_nn",
                  nearest_mode="ceil")], [], [(([3, 10, 20], [], [2]), ([10, 10, 20, 20, 20, 20],))], opset=11)
    fixture("test_image_resize13_omitted_scale_and_roi", [port("x", [2]), port("size", [1], i64)], [port("y", [None])],
            [node("Resize", ["x", "", "", "size"], ["y"])], [],
            [(([3, 5], [4]), ([3, 3, 5, 5],)), (([3, 5], [1]), ([3],))], opset=13)
    fixture("test_image_resize18_aspect_not_larger", [port("x", [2, 3]), port("size", [2], i64)], [port("y", [3, 4])],
            [node("Resize", ["x", "", "", "size"], ["y"], axes=[-2, -1], coordinate_transformation_mode="asymmetric",
                  nearest_mode="floor", keep_aspect_ratio_policy="not_larger")], [],
            [(([[1, 2, 3], [4, 5, 6]], [4, 4]), ([[1, 1, 2, 3], [1, 1, 2, 3], [4, 4, 5, 6]],))], opset=18)
    fixture("test_image_resize_runtime_roi", [port("x", ["W"]), port("roi", [2]), port("size", [1], i64)],
            [port("y", [None])],
            [node("Resize", ["x", "roi", "", "size"], ["y"], mode="linear",
                  coordinate_transformation_mode="tf_crop_and_resize", extrapolation_value=9.)], [],
            [(([1, 2, 3], [-.5, 1.5], [3]), ([9, 2, 9],)),
             (([2, 6], [0., 1.], [1]), ([4],))], opset=19)
    large_labels = [[[[2**60 + 1, 2**60 + 2, 2**60 + 3]]]]
    fixture("test_image_grid_nearest_int64_ties", [port("x", [1, 1, 1, 3], i64), port("grid", [1, 1, 5, 2], f64)],
            [port("y", [1, 1, 1, 5], i64)],
            [node("GridSample", ["x", "grid"], ["y"], align_corners=1, mode="nearest")], [],
            [((large_labels, [[[[-1, 0], [-.5, 0], [.5, 0], [1, 0], [3, 0]]]]),
              ([[[[2**60 + 1, 2**60 + 1, 2**60 + 3, 2**60 + 3, 0]]]],))], opset=20)
    identity_theta = [[[1, 0, 0], [0, 1, 0]]]
    fixture("test_image_affine_grid_runtime_extent", [port("theta", ["N", 2, 3]), port("size", [4], i64)],
            [port("grid", ["N", None, None, 2])], [node("AffineGrid", ["theta", "size"], ["grid"])], [],
            [((identity_theta, [1, 3, 2, 3]), ([[[[-2/3, -.5], [0, -.5], [2/3, -.5]],
                                                 [[-2/3, .5], [0, .5], [2/3, .5]]]],)),
             ((identity_theta, [1, 1, 1, 1]), ([[[[0, 0]]]],))], opset=20)
    fixture("test_image_roi_align_v10", [port("x", [1, 1, 2, 2]), port("boxes", ["R", 4]), port("batch", ["R"], i64)],
            [port("y", ["R", 1, 1, 1])], [node("RoiAlign", ["x", "boxes", "batch"], ["y"])], [],
            [((pixels, [[0, 0, 1, 1]], [0]), ([[[[2.5]]]],))], opset=10)
    fixture("test_image_max_roi_pool_v1",
            [port("x", [1, 1, "Height", "Width"]), port("boxes", ["R", 5])], [port("y", ["R", 1, 2, 2])],
            [node("MaxRoiPool", ["x", "boxes"], ["y"], pooled_shape=[2, 2])], [],
            [((-np.arange(1, 13).reshape(1, 1, 3, 4), [[0, 0, 0, 3, 2], [0, 5, 7, 6, 8]]),
              ([[[[-1, -3], [-5, -7]]], [[[0, 0], [0, 0]]]],))], opset=1, ir_version=3)

    def packed(values):
        return np.stack((values.real, values.imag), axis=-1)

    signal = np.arange(1, 7, dtype=np.float32).reshape(2, 3, 1)
    fixture("test_signal_dft_runtime_axis_and_length", [port("x", [2, 3, 1]), port("length", [], i64), port("axis", [], i64)],
            [port("spectrum", [None, None, 2])], [node("DFT", ["x", "length", "axis"], ["spectrum"])], [],
            [((signal, length, axis), (packed(np.fft.fft(signal[..., 0], n=length, axis=resolved)),))
             for length, axis, resolved in [(4, 0, 0), (2, -2, 1)]], opset=20, ir_version=10)
    prime_signal = (np.arange(37, dtype=np.float64) % 7 - 2).reshape(1, 37, 1)
    fixture("test_signal_dft_prime_length", [port("x", [1, 37, 1], f64)], [port("spectrum", [1, 37, 2], f64)],
            [node("DFT", ["x"], ["spectrum"])], [],
            [((prime_signal,), (packed(np.fft.fft(prime_signal[..., 0], axis=1)),))], opset=17)
    fixture("test_signal_stft_default_symbolic_length", [port("x", [1, "Time", 1]), port("hop", [], i32)],
            [port("y", [1, 1, None, 2])], [node("STFT", ["x", "hop"], ["y"])], [],
            [((np.arange(n).reshape(1, n, 1), 2), (packed(np.fft.rfft(np.arange(n))).reshape(1, 1, n//2 + 1, 2),))
             for n in (3, 5)], opset=17)
    fixture("test_signal_stft_complex_window_runtime",
            [port("x", [1, 3, 2]), port("hop", [], i32), port("window", [None]), port("length", [], i32)],
            [port("y", [1, None, None, 2])], [node("STFT", ["x", "hop", "window", "length"], ["y"], onesided=0)], [],
            [(([[[1, 2], [3, 4], [5, 6]]], 1, [1, 2], 2), ([[[[7, 10], [-5, -6]], [[13, 16], [-7, -8]]]],)),
             (([[[1, 2], [3, 4], [5, 6]]], 2, [3] * 4, 4), (np.empty((1, 0, 4, 2)),))], opset=17)
    fixture("test_signal_range_descending_runtime",
            [port("start", [], f64), port("end", [], f64), port("step", [], f64)], [port("values", [None], f64)],
            [node("Range", ["start", "end", "step"], ["values"])], [],
            [((2., -1., -.75), ([2., 1.25, .5, -.25],)), ((-1., 2., -.75), ([],))], opset=11)

    rng = np.random.default_rng(103)
    samples = 4096
    fixture("test_random_uniform_v1", [], [port("y", [samples])],
            [node("RandomUniform", [], ["y"], shape=[samples], low=-2., high=3., seed=9.)], [],
            [((), (rng.uniform(-2, 3, samples),))], opset=1, ir_version=3)
    fixture("test_random_normal_double_v1", [], [port("y", [samples], f64)],
            [node("RandomNormal", [], ["y"], shape=[samples], dtype=f64, mean=1.5, scale=.75, seed=10.)], [],
            [((), (rng.normal(1.5, .75, samples),))], opset=1, ir_version=3)
    fixture("test_random_uniform_like_bfloat16_v22", [port("x", ["N", 2], i32)], [port("y", ["N", 2], bf16)],
            [node("RandomUniformLike", ["x"], ["y"], dtype=bf16, low=-1., high=3., seed=11.)], [],
            [((np.ones((samples // 2, 2)),), (rng.uniform(-1, 3, (samples // 2, 2)),)),
             ((np.empty((0, 2)),), (np.empty((0, 2)),))], opset=22, ir_version=10)
    fixture("test_random_normal_like_float16_v1", [port("x", ["N"], f16)], [port("y", ["N"], f16)],
            [node("RandomNormalLike", ["x"], ["y"], mean=-1., scale=.75, seed=12.)], [],
            [((np.zeros(samples),), (rng.normal(-1, .75, samples),))], opset=1, ir_version=3)
    fixture("test_random_normal_like_bfloat16_v22", [port("x", ["N"], bf16)], [port("y", ["N"])],
            [node("RandomNormalLike", ["x"], ["y"], dtype=TensorProto.FLOAT, mean=2., scale=.5, seed=14.)], [],
            [((np.zeros(samples),), (rng.normal(2, .5, samples),))], opset=22, ir_version=10)
    scalar_uniform = node("RandomUniform", [], ["y"], low=-1., high=2., seed=13.)
    scalar_uniform.attribute.append(helper.make_attribute("shape", [], attr_type=AttributeProto.INTS))
    fixture("test_random_uniform_scalar", [], [port("y", [])], [scalar_uniform], [],
            [((), (0.,))], opset=17)
    fixture("test_random_normal_point_mass", [], [port("y", [7], f64)],
            [node("RandomNormal", [], ["y"], shape=[7], dtype=f64, mean=-3., scale=0., seed=15.)], [],
            [((), (np.full(7, -3.),))], opset=17)
    probabilities = np.repeat([0., .125, .875, 1.], samples)
    fixture("test_random_bernoulli_cohorts_v15", [port("p", ["N"])], [port("y", ["N"], TensorProto.BOOL)],
            [node("Bernoulli", ["p"], ["y"], dtype=TensorProto.BOOL, seed=16.)], [],
            [((probabilities,), (rng.random(probabilities.shape) < probabilities,))], opset=15)
    probabilities = np.repeat([0., .25, 1.], samples)
    fixture("test_random_bernoulli_bfloat16_v22", [port("p", ["N"], bf16)], [port("y", ["N"], i64)],
            [node("Bernoulli", ["p"], ["y"], dtype=i64, seed=17.)], [],
            [((probabilities,), (rng.random(probabilities.shape) < probabilities,))], opset=22, ir_version=10)
    logits = np.array([[1000., 1000. + np.log(3.), -np.inf], [-np.inf, 42., -np.inf]])
    fixture("test_random_multinomial_symbolic_v7", [port("logits", ["B", "C"], f64)], [port("y", ["B", samples], i32)],
            [node("Multinomial", ["logits"], ["y"], sample_size=samples, seed=18.)], [],
            [((logits,), (np.stack((rng.choice(3, samples, p=[.25, .75, 0]), np.ones(samples))),)),
             (([[0, -np.inf, -np.inf, 0]],), (rng.choice([0, 3], (1, samples)),))], opset=7, ir_version=3)
    fixture("test_random_multinomial_bfloat16_v22", [port("logits", ["B", 3], bf16)], [port("y", ["B", samples], i64)],
            [node("Multinomial", ["logits"], ["y"], dtype=i64, sample_size=samples, seed=19.)], [],
            [(([[0, -np.inf, 0]],), (rng.choice([0, 2], (1, samples)),))], opset=22, ir_version=10)

    boxes = [[[1, 1, 0, 0], [0, 0, 1, 1], [0, 1, 1, 2], [0, 0, 0, 1]]]
    scores = [[[.75, .75, .5, .25], [0., -.5, 1., .75]]]
    empty_rows = np.empty((0, 3), dtype=np.int64)
    nms_inputs = [port("boxes", ["B", "N", 4]), port("scores", ["B", "C", "N"])]
    nms_outputs = [port("selected", [None, 3], i64)]
    fixture("test_detection_nms_runtime_controls_v11",
            nms_inputs + [port("limit", [], i64), port("iou", []), port("threshold", [])],
            nms_outputs + [port("selected_scores", [None])],
            [node("NonMaxSuppression", ["boxes", "scores", "limit", "iou", "threshold"], ["selected"]),
             node("GatherND", ["scores", "selected"], ["selected_scores"])], [],
            [((boxes, scores, 3, 0., .25), ([[0, 0, 0], [0, 0, 2], [0, 1, 2], [0, 1, 3]], [.75, .5, 1., .75])),
             ((boxes, scores, 1, 1., .5), ([[0, 0, 0], [0, 1, 2]], [.75, 1.])),
             ((boxes, scores, 4, 0., 1.), (empty_rows, [])),
             ((boxes, scores, 4, 1., .5), ([[0, 0, 0], [0, 0, 1], [0, 1, 2], [0, 1, 3]], [.75, .75, 1., .75])),
             ((np.empty((1, 0, 4)), np.empty((1, 2, 0)), 4, 0., 0.), (empty_rows, []))],
            opset=11)
    # Opset 10 does not have GatherND. Omitted thresholds must keep negative scores.
    center_boxes = [[[.5, .5, 1., 1.], [.5, .5, 1., 1.], [2., 2., 1., 1.]]]
    fixture("test_detection_nms_center_omitted_thresholds_v10",
            nms_inputs + [port("limit", [1], i64)], nms_outputs,
            [node("NonMaxSuppression", ["boxes", "scores", "limit"], ["selected"], center_point_box=1)], [],
            [((center_boxes, [[[-.25, -.25, -1.]]], [4]), ([[0, 0, 0], [0, 0, 2]],)),
             ((center_boxes, [[[-.25, -.25, -1.]]], [-1]), (empty_rows,)),
             ((np.empty((0, 3, 4)), np.empty((0, 1, 3)), [4]), (empty_rows,)),
             ((center_boxes, np.empty((1, 0, 3)), [4]), (empty_rows,))],
            opset=10)
    fixture("test_detection_nms_omitted_limit", nms_inputs, nms_outputs,
            [node("NonMaxSuppression", ["boxes", "scores"], ["selected"])], [],
            [((boxes, scores), (empty_rows,))], opset=11)

    fixture("test_dynamic_nonzero_range_chain",
            [port("x", [2, 3]), port("start", [], i64), port("step", [], i64)],
            [port("coordinates", [2, None], i64), port("values", [None], i64)],
            [node("NonZero", ["x"], ["coordinates"]), node("Shape", ["coordinates"], ["shape"]),
             node("Gather", ["shape", "column_axis"], ["end"], axis=0),
             node("Range", ["start", "end", "step"], ["values"])], [int64("column_axis", 1)],
            [(([[0, 1, 2], [0, 0, 3]], -1, 2), ([[0, 0, 1], [1, 2, 2]], [-1, 1])),
             ((np.zeros((2, 3)), 0, 1), (np.empty((2, 0)), [])),
             (([[5, 0, 0], [7, 0, 0]], 7, -2), ([[0, 1], [0, 0]], [7, 5, 3]))])
    small = helper.make_graph([node("Identity", ["left"], ["a"])], "small", [], [port("a", [2])])
    large = helper.make_graph([node("Identity", ["right"], ["b"])], "large", [], [port("b", [3])])
    fixture("test_dynamic_if_different_extents",
            [port("cond", [], TensorProto.BOOL), port("left", [2]), port("right", [3])],
            [port("out", [None]), port("size", [], i64)],
            [node("If", ["cond"], ["out"], then_branch=small, else_branch=large), node("Size", ["out"], ["size"])],
            [], [((True, [3, 4], [6, 7, 8]), ([3, 4], 2)), ((False, [3, 4], [6, 7, 8]), ([6, 7, 8], 3))])
    fixture("test_dynamic_unique_axis_v11", [port("x", [None, 2])],
            [port("values", [None, 2]), port("first", [None], i64), port("reverse", [None], i64), port("counts", [None], i64)],
            [node("Unique", ["x"], ["values", "first", "reverse", "counts"], axis=0, sorted=0)], [],
            [(([[1, 4], [0, 3], [1, 4], [0, 4]],), ([[1, 4], [0, 3], [0, 4]], [0, 1, 3], [0, 1, 0, 2], [2, 1, 1])),
             ((np.empty((0, 2)),), (np.empty((0, 2)), [], [], []))], opset=11)
    append_step = helper.make_graph(
        [node("Unsqueeze", ["i", "axis"], ["item"]), node("Concat", ["prev", "item"], ["next"], axis=0),
         node("Size", ["next"], ["size"]), node("Less", ["size", "stop"], ["keep"])],
        "append", [port("i", [], i64), port("active", [], TensorProto.BOOL), port("prev", [None], i64)],
        [port("keep", [], TensorProto.BOOL), port("next", [None], i64)], [int64("axis", [0])])
    fixture("test_dynamic_loop_changing_carry",
            [port("limit", [], i64), port("enabled", [], TensorProto.BOOL), port("initial", [None], i64),
             port("stop", [], i64)], [port("final", [None], i64), port("length", [], i64)],
            [node("Loop", ["limit", "enabled", "initial"], ["final"], body=append_step),
             node("Size", ["final"], ["length"])], [],
            [((9, True, [99], 4), ([99, 0, 1, 2], 4)), ((2, True, [], 9), ([0, 1], 2)),
             ((0, True, [19, 21], 9), ([19, 21], 2)), ((5, False, [], 9), ([], 0))])

    branch_matrix = helper.make_graph([node("Identity", ["matrix"], ["matrix_value"])], "matrix", [],
                                      [port("matrix_value", [2, 3], i64)])
    branch_vector = helper.make_graph([node("Identity", ["vector"], ["vector_value"])], "vector", [],
                                      [port("vector_value", [3], i64)])
    fixture("test_dynamic_runtime_rank_if",
            [port("cond", [], TensorProto.BOOL), port("matrix", [2, 3], i64), port("vector", [3], i64)],
            [port("shape", [None], i64), port("sum", [], i64)],
            [node("If", ["cond"], ["selected"], then_branch=branch_matrix, else_branch=branch_vector),
             node("Transpose", ["selected"], ["transposed"]), node("Shape", ["transposed"], ["shape"]),
             node("Reshape", ["transposed", "shape"], ["reshaped"]), node("ReduceSum", ["reshaped"], ["sum"], keepdims=0)], [],
            [((True, [[1, 2, 3], [4, 5, 6]], [7, 8, 9]), ([3, 2], 21)),
             ((False, [[1, 2, 3], [4, 5, 6]], [7, 8, 9]), ([3], 24))])

    changing_rank = helper.make_graph(
        [node("Identity", ["active"], ["continue"]), node("Unsqueeze", ["carry", "axis"], ["next"])],
        "grow_rank", [port("i", [], i64), port("active", [], TensorProto.BOOL), port("carry", None, i64)],
        [port("continue", [], TensorProto.BOOL), port("next", None, i64)], [int64("axis", [0])])
    fixture("test_dynamic_runtime_rank_loop",
            [port("limit", [], i64), port("enabled", [], TensorProto.BOOL), port("initial", [2], i64)],
            [port("shape", [None], i64)],
            [node("Loop", ["limit", "enabled", "initial"], ["result"], body=changing_rank),
             node("Shape", ["result"], ["shape"])], [],
            [((0, True, [5, 17]), ([2],)), ((3, True, [5, 17]), ([1, 1, 1, 2],))])

    dynamic_scan8 = helper.make_graph(
        [node("Reshape", ["row", "requested"], ["reshaped"]), node("ReduceSum", ["reshaped"], ["sum"], keepdims=0),
         node("Mul", ["state", "two"], ["twice"]), node("Add", ["twice", "sum"], ["next"])],
        "scan8_dynamic_body", [port("state", [2], i64), port("row", [4], i64), port("requested", [2], i64)],
        [port("next", [2], i64)], [int64("two", 2)])
    fixture("test_dynamic_scan8_reshape",
            [port("lengths", [2], i64), port("initial", [2, 2], i64),
             port("rows", [2, 3, 4], i64), port("targets", [2, 3, 2], i64)], [port("final", [2, 2], i64)],
            [node("Scan", ["lengths", "initial", "rows", "targets"], ["final"],
                  num_scan_inputs=2, directions=[1, 0], body=dynamic_scan8)], [],
            [(([2, 0], [[1, 2], [3, 4]],
               [[[1, 2, 3, 4], [5, 6, 7, 8], [0, 0, 0, 0]], [[0, 0, 0, 0]] * 3],
               [[[2, 2], [1, 4], [3, 3]], [[3, 3]] * 3]), ([[66, 70], [3, 4]],))], opset=8)

    local = helper.make_opsetid("synaptik.test", 1)
    standard = helper.make_opsetid("", 17)
    inner = helper.make_function(local.domain, "Double", ["a"], ["b"], [node("Add", ["a", "a"], ["b"])], [standard])
    outer = helper.make_function(local.domain, "ShiftDouble", ["a", "shift"], ["b"],
                                 [node("Double", ["a"], ["twice"], domain=local.domain), node("Add", ["twice", "shift"], ["b"])],
                                 [local, standard])
    yes = helper.make_graph([node("ShiftDouble", ["x", "offset"], ["result"], domain=local.domain)],
                            "function_branch", [], [port("result", [2])])
    no = helper.make_graph([node("Neg", ["x"], ["result"])], "negated_branch", [], [port("result", [2])])
    fixture("test_model_format_nested_functions",
            [port("condition", [], TensorProto.BOOL), port("x", [2]), port("offset", [2])], [port("result", [2])],
            [node("If", ["condition"], ["result"], then_branch=yes, else_branch=no)], [],
            [((True, [3, -2], [5, 10]), ([11, 6],)), ((False, [3, -2], [5, 10]), ([-3, 2],))],
            functions=[inner, outer], other_opsets=[local])

    sparse = helper.make_sparse_tensor(numpy_helper.from_array(np.array([2., -5.], dtype=np.float32), "weights"),
                                       int64("", [[0, 1], [1, 2]]), [2, 3])
    fixture("test_model_format_sparse_initializer", [port("data", [2, 3])], [port("result", [2, 3])],
            [node("Add", ["data", "weights"], ["result"])], [],
            [(([[1, 1, 1], [1, 1, 1]],), ([[1, 3, 1], [1, 1, -4]],))], sparse_initializers=[sparse])

    training = helper.make_opsetid("ai.onnx.preview.training", 1)
    fixture("test_model_format_gradient", [port("x", []), port("evaluation", []), port("scale", [])],
            [port("slope", [])],
            [node("Mul", ["x", "x"], ["square"]), node("Mul", ["square", "scale"], ["loss"]),
             node("Gradient", ["evaluation", "scale"], ["slope"], domain=training.domain,
                  xs=["x"], zs=["scale"], y="loss")], [],
            [((12, 3, 2), (12,)), ((0, -4, 3), (-24,))], other_opsets=[training])

    ml = helper.make_opsetid("ai.onnx.ml", 4)
    fixture("test_model_format_numeric_ml", [port("codes", [3], i64), port("features", [2, 2])],
            [port("onehot", [3, 3]), port("labels", [2], i64), port("scores", [2, 3])],
            [node("LabelEncoder", ["codes"], ["mapped"], domain=ml.domain,
                  keys_tensor=int64("keys", [10, 20]), values_tensor=int64("values", [1, 3]), default_int64=-5),
             node("OneHotEncoder", ["mapped"], ["onehot"], domain=ml.domain, cats_int64s=[1, 2, 3]),
             node("LinearClassifier", ["features"], ["labels", "scores"], domain=ml.domain,
                  coefficients=[1., 0., 0., 1., -1., -1.], intercepts=[0., 0., 0.], classlabels_ints=[10, 20, 30])],
            [], [(([10, 20, 90], [[8, 4], [-1, -2]]),
                  ([[1, 0, 0], [0, 0, 1], [0, 0, 0]], [10, 30], [[8, 4, -12], [-1, -2, 3]]))],
            other_opsets=[ml])

    fixture("test_model_format_string_onehot", [port("tokens", [3], TensorProto.STRING)],
            [port("encoded", [3, 2])],
            [node("OneHotEncoder", ["tokens"], ["encoded"], domain=ml.domain, cats_strings=["čaj", "紅茶"], zeros=1)],
            [], [((["紅茶", "other", "čaj"],), ([[0, 1], [0, 0], [1, 0]],))], other_opsets=[ml])

    init = helper.make_graph([node("Identity", ["baseline"], ["initial"])], "initialization", [], [port("initial", [])],
                             [helper.make_tensor("baseline", TensorProto.FLOAT, [], [4.])])
    algorithm = helper.make_graph([node("Sub", ["product", "target"], ["updated"])], "update",
                                  [port("target", [])], [port("updated", [])])
    training_info = TrainingInfoProto(initialization=init, algorithm=algorithm)
    training_info.initialization_binding.add(key="weight", value="initial")
    training_info.update_binding.add(key="weight", value="updated")
    fixture("test_model_format_training_info", [port("x", [])], [port("y", [])],
            [node("Mul", ["weight", "x"], ["product"]), node("Identity", ["product"], ["y"])],
            [helper.make_tensor("weight", TensorProto.FLOAT, [], [2.])],
            [((3.,), (6.,)), ((-2.,), (-4.,))], training_info=[training_info])

    label = port("label", [], TensorProto.STRING)
    words = helper.make_tensor_sequence_value_info("words", TensorProto.STRING, [])
    value_phase = helper.make_graph(
        [node("SequenceAt", ["words", "position"], ["label"]), node("Add", ["weight", "offset"], ["updated"])],
        "value_update", [words, port("position", [], i64), port("offset", [])], [label, port("updated", [])],
        [int64("position", 0), helper.make_tensor("offset", TensorProto.FLOAT, [], [1.])])
    value_info = TrainingInfoProto(initialization=init, algorithm=value_phase)
    value_info.initialization_binding.add(key="weight", value="initial")
    value_info.update_binding.add(key="weight", value="updated")
    fixture("test_model_format_training_value_phase", [port("x", [])], [port("y", [])],
            [node("Mul", ["weight", "x"], ["y"])], [helper.make_tensor("weight", TensorProto.FLOAT, [], [2.])],
            [((3.,), (6.,)), ((-2.,), (-4.,))], opset=18, training_info=[value_info])

    fixture("test_model_format_overridable_initializer", [port("bias", [2]), port("x", [2])],
            [port("y", [2])], [node("Add", ["x", "bias"], ["y"])],
            [numpy_helper.from_array(np.array([50., 60.], dtype=np.float32), "bias")],
            [(([2, 3], [4, 6]), ([6, 9],)), (([0, -6], [4, 6]), ([4, 0],))])

    placed_add = node("Add", ["x", "y"], ["sum"], name="placed_add", doc_string="Advisory two-CPU layout")
    allocation = placed_add.device_configurations.add(configuration_id="two_cpu", pipeline_stage=0)
    spec = allocation.sharding_spec.add(tensor_name="sum", device=[0, 1])
    spec.sharded_dim.add(axis=0).simple_sharding.add(dim_value=4, num_shards=2)
    fixture("test_model_format_sharding_hint", [port("x", [4]), port("y", [4])],
            [port("sum", [4])], [placed_add], [],
            [(([1, 2, 3, 4], [5, 6, 7, 8]), ([6, 8, 10, 12],))],
            ir_version=11, configurations=[DeviceConfigurationProto(name="two_cpu", num_devices=2, device=["cpu:0", "cpu:1"])])

    yes = helper.make_graph([placed_add], "placed_branch", [], [port("sum", [4])])
    no = helper.make_graph([node("Neg", ["x"], ["negative"])], "unplaced_branch", [], [port("negative", [4])])
    fixture("test_model_format_regional_sharding", [port("cond", [], TensorProto.BOOL), port("x", [4]), port("y", [4])],
            [port("result", [4])], [node("If", ["cond"], ["result"], then_branch=yes, else_branch=no)], [],
            [((True, [1, 2, 3, 4], [5, 6, 7, 8]), ([6, 8, 10, 12],)),
             ((False, [1, 2, 3, 4], [5, 6, 7, 8]), ([-1, -2, -3, -4],))],
            ir_version=11, configurations=[DeviceConfigurationProto(name="two_cpu", num_devices=2, device=["cpu:0", "cpu:1"])])

    preview = helper.make_opsetid("ai.onnx.preview", 1)
    fixture("test_model_format_dynamic_flex_heads",
            [port("q", [1, "Q", 1, 1]), port("k", [1, "KV", 1, 1]), port("v", [1, "KV", 1, 1])],
            [port("y", [1, "Q", 1, 1])], [node("FlexAttention", ["q", "k", "v"], ["y"], domain=preview.domain)], [],
            [((np.zeros((1, 4, 1, 1)), np.zeros((1, 2, 1, 1)), [[[[4]], [[9]]]]), ([[[[4]], [[4]], [[9]], [[9]]]],)),
             ((np.zeros((1, 6, 1, 1)), np.zeros((1, 2, 1, 1)), [[[[4]], [[9]]]]),
              ([[[[4]], [[4]], [[4]], [[9]], [[9]], [[9]]]],))],
            other_opsets=[preview])

    historical_ml = helper.make_opsetid("ai.onnx.ml", 1)
    fixture("test_model_format_historical_tree", [port("x", [2, 1])], [port("y", [2, 1])],
            [node("TreeEnsembleRegressor", ["x"], ["y"], domain=historical_ml.domain, n_targets=1,
                  nodes_treeids=[0, 0, 0], nodes_nodeids=[0, 1, 2], nodes_featureids=[0, 0, 0],
                  nodes_modes=["BRANCH_LEQ", "LEAF", "LEAF"], nodes_values=[0., 0., 0.],
                  nodes_truenodeids=[1, 0, 0], nodes_falsenodeids=[2, 0, 0],
                  target_treeids=[0, 0], target_nodeids=[1, 2], target_ids=[0, 0],
                  target_weights=[2., 5.], base_values=[.5])], [],
            [(([[-1], [3]],), ([[2.5], [5.5]],))], other_opsets=[historical_ml])

    fixture("test_model_format_svm_rbf", [port("x", [2, 2])], [port("y", [2, 1])],
            [node("SVMRegressor", ["x"], ["y"], domain=historical_ml.domain, kernel_type="RBF",
                  kernel_params=[.5, 0., 0.], n_supports=1, support_vectors=[0., 0.],
                  coefficients=[2.], rho=[.5])], [],
            [(([[0, 0], [2, 0]],), ([[2.5], [.5 + 2. * np.exp(-2.)]],))], other_opsets=[historical_ml])
