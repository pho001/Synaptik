"""Small fixtures for the native non-dense value ABI."""
from pathlib import Path

import numpy as np
from onnx import MapProto, OptionalProto, SequenceProto, TensorProto, helper, numpy_helper


def write_value_fixtures(root: Path):
    def tensor(name, array, dtype):
        return numpy_helper.from_array(np.asarray(array, dtype=dtype), name)

    def save(name, inputs, outputs, nodes, feed, expected, *, ml=False, sparse=(), opset=20):
        folder = root / "synaptik" / f"test_native_values_{name}"
        dataset = folder / "test_data_set_0"
        dataset.mkdir(parents=True, exist_ok=True)
        graph = helper.make_graph(nodes, name, inputs, outputs, sparse_initializer=sparse)
        imports = [helper.make_opsetid("", opset)]
        if ml:
            imports.append(helper.make_opsetid("ai.onnx.ml", 4))
        model = helper.make_model(graph, opset_imports=imports, ir_version=10)
        (folder / "model.onnx").write_bytes(model.SerializeToString(deterministic=True))
        for prefix, values in (("input", feed), ("output", expected)):
            for index, value in enumerate(values):
                (dataset / f"{prefix}_{index}.pb").write_bytes(value.SerializeToString(deterministic=True))

    def mapping(name, key_type, keys, values):
        result = MapProto(name=name, key_type=key_type)
        if key_type == TensorProto.STRING:
            result.string_keys.extend(key.encode("utf-8") for key in keys)
        else:
            result.keys.extend(keys)
        result.values.elem_type = SequenceProto.TENSOR
        result.values.tensor_values.extend(tensor("", v, np.float32) for v in values)
        return result

    port = helper.make_tensor_value_info

    def sequence(name, values, dtype):
        return SequenceProto(name=name, elem_type=SequenceProto.TENSOR,
                             tensor_values=[tensor("", value, dtype) for value in values])

    scalar_float_seq = helper.make_sequence_type_proto(helper.make_tensor_type_proto(TensorProto.FLOAT, []))
    scalar_bool_seq = helper.make_sequence_type_proto(helper.make_tensor_type_proto(TensorProto.BOOL, []))
    map_body = helper.make_graph([
        helper.make_node("Add", ["ax", "by"], ["sum"]),
        helper.make_node("Add", ["sum", "d"], ["sum_with_bias"]),
        helper.make_node("Greater", ["ax", "by"], ["greater"]),
    ], "map_body", [port(name, TensorProto.FLOAT, []) for name in ("ax", "by", "d")],
        [port("sum_with_bias", TensorProto.FLOAT, []), port("greater", TensorProto.BOOL, [])])
    save("sequence_map_mixed", [helper.make_value_info(name, scalar_float_seq) for name in ("a", "b")]
         + [port("bias", TensorProto.FLOAT, [])],
         [helper.make_value_info("sums", scalar_float_seq), helper.make_value_info("comparisons", scalar_bool_seq)],
         [helper.make_node("SequenceMap", ["a", "b", "bias"], ["sums", "comparisons"], body=map_body)],
         [sequence("a", [1, 3], np.float32), sequence("b", [2, 1], np.float32), tensor("bias", 1, np.float32)],
         [sequence("sums", [4, 5], np.float32), sequence("comparisons", [False, True], bool)], opset=18)

    members = helper.make_sequence_type_proto(helper.make_tensor_type_proto(TensorProto.FLOAT, None))
    opt = helper.make_optional_type_proto(members)
    then = helper.make_graph([
        helper.make_node("OptionalGetElement", ["carry"], ["existing"]),
        helper.make_node("SequenceInsert", ["existing", "member"], ["append"]),
    ], "append_branch", [], [helper.make_value_info("append", members)])
    otherwise = helper.make_graph([helper.make_node("SequenceConstruct", ["member"], ["create"])],
                                  "create_branch", [], [helper.make_value_info("create", members)])
    loop_body = helper.make_graph([
        helper.make_node("OptionalHasElement", ["carry"], ["has"]),
        helper.make_node("If", ["has"], ["seq"], then_branch=then, else_branch=otherwise),
        helper.make_node("Optional", ["seq"], ["next"]),
        helper.make_node("Identity", ["condition"], ["again"]),
    ], "optional_body", [port("i", TensorProto.INT64, []), port("condition", TensorProto.BOOL, []),
                          helper.make_value_info("carry", opt)],
        [port("again", TensorProto.BOOL, []), helper.make_value_info("next", opt)])
    save("optional_loop_if", [port("count", TensorProto.INT64, []), port("enabled", TensorProto.BOOL, []),
                              helper.make_value_info("initial", opt), port("member", TensorProto.FLOAT, [2])],
         [helper.make_value_info("out", opt)],
         [helper.make_node("Loop", ["count", "enabled", "initial"], ["out"], body=loop_body)],
         [tensor("count", 2, np.int64), tensor("enabled", True, bool),
          helper.make_optional("initial", OptionalProto.UNDEFINED, None), tensor("member", [7, 11], np.float32)],
         [helper.make_optional("out", OptionalProto.SEQUENCE, sequence("", [[7, 11], [7, 11]], np.float32))], opset=18)

    map_type = helper.make_map_type_proto(TensorProto.STRING, helper.make_tensor_type_proto(TensorProto.FLOAT, []))
    result = SequenceProto(name="mapped", elem_type=SequenceProto.MAP)
    labels = ["kočka", "犬"]
    scores = np.asarray([[1, -3], [0.25, 0.75]], dtype=np.float32)
    for row in scores:
        result.map_values.append(mapping("", TensorProto.STRING, labels, -row))
    save("zipmap", [port("x", TensorProto.FLOAT, [2, 2])],
         [helper.make_value_info("mapped", helper.make_sequence_type_proto(map_type))],
         [helper.make_node("Neg", ["x"], ["scores"]),
          helper.make_node("ZipMap", ["scores"], ["mapped"], domain="ai.onnx.ml", classlabels_strings=labels)],
         [tensor("x", scores, np.float32)], [result], ml=True)

    save("dict_vectorizer", [helper.make_value_info("features", map_type)], [port("out", TensorProto.FLOAT, [2])],
         [helper.make_node("DictVectorizer", ["features"], ["out"], domain="ai.onnx.ml", string_vocabulary=labels[::-1])],
         [mapping("features", TensorProto.STRING, labels, [5, -3])], [tensor("out", [-3, 5], np.float32)], ml=True)

    complex_input = np.asarray([[1 + 2j, -3 + 4j, 0 + 9j], [5 - 1j, 2 + 7j, -8 - 3j]], dtype=np.complex64)
    mask = np.asarray([[True, False, True]], dtype=bool)
    replacement = np.asarray(10 - 5j, dtype=np.complex64)
    save("complex", [port("x", TensorProto.COMPLEX64, [2, 3]), port("mask", TensorProto.BOOL, [1, 3])],
         [port("out", TensorProto.COMPLEX64, [3, 2])],
         [helper.make_node("Constant", [], ["replacement"], value=tensor("", replacement, np.complex64)),
          helper.make_node("Where", ["mask", "x", "replacement"], ["selected"]),
          helper.make_node("Transpose", ["selected"], ["out"], perm=[1, 0])],
         [tensor("x", complex_input, np.complex64), tensor("mask", mask, bool)],
         [tensor("out", np.where(mask, complex_input, replacement).transpose(), np.complex64)])

    positions = [[0, 1], [1, 3]]
    sparse = helper.make_sparse_tensor(tensor("out", [-7, 0], np.float32), tensor("", positions, np.int64), [2, 5])
    save("sparse", [], [helper.make_sparse_tensor_value_info("out", TensorProto.FLOAT, [2, 5])], [], [], [sparse], sparse=[sparse])

    for name, dtype, elements, values in (
        ("string", TensorProto.STRING, ["ž\0猫", ""], object),
        ("complex64", TensorProto.COMPLEX64, [-3 + 4j, 0], np.complex64),
        ("complex128", TensorProto.COMPLEX128, [2 - 3j, -1 + 0.5j], np.complex128),
    ):
        initializer = helper.make_sparse_tensor(tensor("out", elements, values), tensor("", positions, np.int64), [2, 5])
        save(f"sparse_{name}", [], [helper.make_sparse_tensor_value_info("out", dtype, [2, 5])],
             [], [], [initializer], sparse=[initializer])

    text = np.array([["one", "犬", ""], ["a", "b", "🙂"]], dtype=object)
    rows = np.array([[2, 0], [1, 2]], dtype=np.int64)
    repeats = np.array([1, 2], dtype=np.int64)
    expected_text = np.tile(np.take_along_axis(text, rows, axis=1), repeats)
    save("string_indexing", [port("x", TensorProto.STRING, [2, 3]), port("indices", TensorProto.INT64, [2, 2]),
                             port("repeats", TensorProto.INT64, [2])],
         [port("out", TensorProto.STRING, [2, 4])],
         [helper.make_node("GatherElements", ["x", "indices"], ["selected"], axis=-1),
          helper.make_node("Tile", ["selected", "repeats"], ["out"])],
         [tensor("x", text, object), tensor("indices", rows, np.int64), tensor("repeats", repeats, np.int64)],
         [tensor("out", expected_text, object)])

    pads = np.array([0, 1, 0, 1], dtype=np.int64)
    ends = np.array([2, 2], dtype=np.int64)
    starts = np.zeros(2, dtype=np.int64)
    expected_complex = np.pad(complex_input[:, :2], ((0, 0), (1, 1)), mode="edge")
    save("complex_updates", [port("x", TensorProto.COMPLEX64, [2, 3]), port("starts", TensorProto.INT64, [2]),
                              port("ends", TensorProto.INT64, [2]), port("pads", TensorProto.INT64, [4])],
         [port("out", TensorProto.COMPLEX64, [2, 4])],
         [helper.make_node("Slice", ["x", "starts", "ends"], ["selected"]),
          helper.make_node("Pad", ["selected", "pads"], ["out"], mode="edge")],
         [tensor("x", complex_input, np.complex64), tensor("starts", starts, np.int64), tensor("ends", ends, np.int64),
          tensor("pads", pads, np.int64)], [tensor("out", expected_complex, np.complex64)])

    texts = ["-7", "3", "11"]
    save("string_cast", [port("x", TensorProto.STRING, [3])],
         [port("out", TensorProto.STRING, [3])],
         [helper.make_node("Cast", ["x"], ["ints"], to=TensorProto.INT64),
          helper.make_node("Neg", ["ints"], ["negated"]),
          helper.make_node("CastLike", ["negated", "x"], ["out"])],
         [tensor("x", texts, object)], [tensor("out", ["7", "-3", "-11"], object)])

    words = [["b", "a", "b", "c"], ["a", "a", "b", "a"]]
    save("tfidf_text", [port("x", TensorProto.STRING, [2, 4])], [port("out", TensorProto.FLOAT, [2, 3])],
         [helper.make_node("TfIdfVectorizer", ["x"], ["out"], mode="TF", min_gram_length=1, max_gram_length=2,
                           max_skip_count=0, ngram_counts=[0, 2], ngram_indexes=[0, 1, 2],
                           pool_strings=["a", "b", "a", "b"])],
         [tensor("x", words, object)], [tensor("out", [[1, 2, 1], [3, 1, 1]], np.float32)])

    lanes = np.asarray([2 + 1j, -1 + 3j, 2 + 1j, -1 + 1j, -1 + 3j], dtype=np.complex64)
    distinct, indices, inverse, counts = np.unique(lanes, return_index=True, return_inverse=True, return_counts=True)
    save("unique_complex", [port("x", TensorProto.COMPLEX64, [5])],
         [port("y", TensorProto.COMPLEX64, [3]), port("first", TensorProto.INT64, [3]),
          port("inverse", TensorProto.INT64, [5]), port("counts", TensorProto.INT64, [3])],
         [helper.make_node("Unique", ["x"], ["y", "first", "inverse", "counts"])],
         [tensor("x", lanes, np.complex64)],
         [tensor("y", distinct, np.complex64), tensor("first", indices, np.int64),
          tensor("inverse", inverse, np.int64), tensor("counts", counts, np.int64)])

    save("resize_text", [port("x", TensorProto.STRING, [2, 2]), port("sizes", TensorProto.INT64, [1])],
         [port("out", TensorProto.STRING, [2, 4])],
         [helper.make_node("Resize", ["x", "", "", "sizes"], ["out"], axes=[1], mode="nearest",
                           coordinate_transformation_mode="asymmetric", nearest_mode="floor")],
         [tensor("x", [["ž", "狗"], ["", "🙂"]], object), tensor("sizes", [4], np.int64)],
         [tensor("out", [["ž", "ž", "狗", "狗"], ["", "", "🙂", "🙂"]], object)])

    save("resize_complex", [port("x", TensorProto.COMPLEX128, [2]), port("scales", TensorProto.FLOAT, [1])],
         [port("out", TensorProto.COMPLEX128, [4])],
         [helper.make_node("Resize", ["x", "", "scales"], ["out"], mode="linear", coordinate_transformation_mode="asymmetric")],
         [tensor("x", [2j, 2 + 6j], np.complex128), tensor("scales", [2], np.float32)],
         [tensor("out", [2j, 1 + 4j, 2 + 6j, 2 + 6j], np.complex128)])

    vector = port("element", TensorProto.STRING, [2])
    body = helper.make_graph([helper.make_node("Identity", ["element"], ["emit"])], "body",
                             [vector], [port("emit", TensorProto.STRING, [2])])
    scan_text = np.array([["ž", "", "🙂"], ["a", "b", "猫"]], dtype=object)
    save("scan_text", [port("x", TensorProto.STRING, [2, 3])], [port("out", TensorProto.STRING, [2, 3])],
         [helper.make_node("Scan", ["x"], ["out"], body=body, num_scan_inputs=1,
                           scan_input_axes=[1], scan_output_axes=[1], scan_input_directions=[1])],
         [tensor("x", scan_text, object)], [tensor("out", np.flip(scan_text, axis=1), object)])

    # A nontrivial recurrence and both direction flags, pinned to the schema revisions
    # absent from the upstream data. The final state is independent of output order.
    scalar = lambda name: port(name, TensorProto.FLOAT, [])
    body = helper.make_graph([helper.make_node("Add", ["state", "item"], ["next"]),
                              helper.make_node("Identity", ["next"], ["emit"])], "accumulate",
                             [scalar("state"), scalar("item")], [scalar("next"), scalar("emit")])
    for version in (11, 16, 19, 21, 23, 24):
        save(f"scan_history_{version}", [scalar("seed"), port("x", TensorProto.FLOAT, [3])],
             [scalar("final"), port("history", TensorProto.FLOAT, [3])],
             [helper.make_node("Scan", ["seed", "x"], ["final", "history"], body=body, num_scan_inputs=1,
                               scan_input_directions=[1], scan_output_directions=[1])],
             [tensor("seed", 7, np.float32), tensor("x", [2, 3, 5], np.float32)],
             [tensor("final", 17, np.float32), tensor("history", [17, 15, 12], np.float32)], opset=version)

    then = helper.make_graph([helper.make_node("Sub", ["x", "y"], ["result"])], "subtract",
                             [], [scalar("result")])
    otherwise = helper.make_graph([helper.make_node("Add", ["x", "y"], ["result"])], "add",
                                  [], [scalar("result")])
    predicate = port("condition", TensorProto.BOOL, [])
    for version in (1, 21, 23, 24, 25):
        selected = version % 2 == 1
        save(f"if_history_{version}", [predicate, scalar("x"), scalar("y")], [scalar("out")],
             [helper.make_node("If", ["condition"], ["out"], then_branch=then, else_branch=otherwise)],
             [tensor("condition", selected, bool), tensor("x", 4, np.float32), tensor("y", 9, np.float32)],
             [tensor("out", -5 if selected else 13, np.float32)], opset=version)

    loop = helper.make_graph([helper.make_node("Identity", ["condition"], ["continue"]),
                              helper.make_node("Add", ["state", "bias"], ["next"])], "accumulate_bias",
                             [port("step", TensorProto.INT64, []), predicate, scalar("state")],
                             [port("continue", TensorProto.BOOL, []), scalar("next")])
    for version in (1, 19, 21, 23, 24):
        save(f"loop_history_{version}", [port("limit", TensorProto.INT64, []), predicate, scalar("seed"), scalar("bias")],
             [scalar("out")],
             [helper.make_node("Loop", ["limit", "condition", "seed"], ["out"], body=loop)],
             [tensor("limit", 3, np.int64), tensor("condition", True, bool),
              tensor("seed", -2, np.float32), tensor("bias", 3, np.float32)],
             [tensor("out", 7, np.float32)], opset=version)

    outputs = [port("present", TensorProto.BOOL, []), scalar("out")]
    for version in (18, 28):
        # The direct input is new in 18; 28 also exercises the constructor at that revision.
        name = "x" if version == 18 else "wrapped"
        nodes = [] if name == "x" else [helper.make_node("Optional", ["x"], [name])]
        nodes.extend([helper.make_node("OptionalHasElement", [name], ["present"]),
                      helper.make_node("OptionalGetElement", [name], ["out"])])
        save(f"optional_history_{version}", [scalar("x")], outputs, nodes, [tensor("x", -7, np.float32)],
             [tensor("present", True, bool), tensor("out", -7, np.float32)], opset=version)

    body = helper.make_graph([helper.make_node("Identity", ["element"], ["emit"]),
                              helper.make_node("Identity", ["lane"], ["emitComplex"])], "batched",
                             [port("element", TensorProto.STRING, []), port("lane", TensorProto.COMPLEX64, [])],
                             [port("emit", TensorProto.STRING, []), port("emitComplex", TensorProto.COMPLEX64, [])])
    data = np.array([[1 + 2j, -3 + 2j, 3j], [2 - 3j, -1j, 4j]], dtype=np.complex64)
    save("scan8_mixed", [port("lengths", TensorProto.INT64, [2]), port("x", TensorProto.STRING, [2, 3]),
                         port("z", TensorProto.COMPLEX64, [2, 3])],
         [port("out", TensorProto.STRING, [2, 3]), port("outComplex", TensorProto.COMPLEX64, [2, 3])],
         [helper.make_node("Scan", ["lengths", "x", "z"], ["out", "outComplex"], body=body,
                           num_scan_inputs=2, directions=[1, 1])],
         [tensor("lengths", [0, 2], np.int64), tensor("x", scan_text, object), tensor("z", data, np.complex64)],
         [tensor("out", [["", "", ""], ["b", "a", ""]], object),
          tensor("outComplex", [[0, 0, 0], [-1j, 2 - 3j, 0]], np.complex64)], opset=8)

    x = [[-2], [0], [2]]
    labels = ["žába", "猫"]
    classifier_input = [port("x", TensorProto.FLOAT, [3, 1])]
    classifier_outputs = [port("label", TensorProto.STRING, [3]), port("score", TensorProto.FLOAT, [3, 2])]
    save("classifier_linear_text", classifier_input, classifier_outputs,
         [helper.make_node("LinearClassifier", ["x"], ["label", "score"], domain="ai.onnx.ml",
                           classlabels_strings=labels, coefficients=[-1., 1.], intercepts=[0., 0.])],
         [tensor("x", x, np.float32)], [tensor("label", [labels[0], labels[0], labels[1]], object),
                                       tensor("score", [[2, -2], [0, 0], [-2, 2]], np.float32)], ml=True)

    save("classifier_svm_text", classifier_input, classifier_outputs,
         [helper.make_node("SVMClassifier", ["x"], ["label", "score"], domain="ai.onnx.ml",
                           classlabels_strings=labels, coefficients=[1., 1.], support_vectors=[1., 0.],
                           vectors_per_class=[1, 1], rho=[0.])],
         [tensor("x", x, np.float32)], [tensor("label", [labels[1], labels[1], labels[0]], object),
                                       tensor("score", [[2, -2], [0, 0], [-2, 2]], np.float32)], ml=True)

    save("classifier_tree_text", classifier_input, classifier_outputs,
         [helper.make_node("TreeEnsembleClassifier", ["x"], ["label", "score"], domain="ai.onnx.ml",
                           classlabels_strings=labels, nodes_treeids=[0, 0, 0], nodes_nodeids=[0, 1, 2],
                           nodes_featureids=[0, 0, 0], nodes_values=[0., 0., 0.], nodes_modes=["BRANCH_LEQ", "LEAF", "LEAF"],
                           nodes_truenodeids=[1, 0, 0], nodes_falsenodeids=[2, 0, 0],
                           class_ids=[0, 0], class_treeids=[0, 0], class_nodeids=[1, 2], class_weights=[.5, .75])],
         [tensor("x", x, np.float32)], [tensor("label", [labels[0], labels[0], labels[1]], object),
                                       tensor("score", [[.5, .5], [.5, .5], [.25, .75]], np.float32)], ml=True)
