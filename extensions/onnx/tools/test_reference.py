"""Small, local tests for the independent oracle (no backend dependency)."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

import reference
import random_reference


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "model.onnx"
        self.export = self.root / "export.onnx"
        self.data = self.root / "test_data_set_0"
        self.data.mkdir()
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])
        self.model = helper.make_model(helper.make_graph([helper.make_node("Identity", ["x"], ["y"])],
                                                         "oracle-test", [x], [y]),
                                       opset_imports=[helper.make_opsetid("", 28)], ir_version=14)
        self.save()
        for prefix, name in (("input_", "x"), ("output_", "y")):
            self.write_value(prefix, numpy_helper.from_array(np.array([1, 2], dtype=np.float32), name))

    def test_ml_text_labels_do_not_strip_terminal_nul(self):
        x = helper.make_tensor_value_info("codes", TensorProto.INT64, [2])
        y = helper.make_tensor_value_info("values", TensorProto.STRING, [2])
        def vector(name, word):
            return numpy_helper.from_array(np.array([word], dtype=object), name)

        for table in ({"values_strings": ["猫\0"], "default_string": "e\u0301\0"},
                      {"values_tensor": vector("values", "猫\0"), "default_tensor": vector("default", "e\u0301\0")}):
            node = helper.make_node("LabelEncoder", ["codes"], ["values"], domain="ai.onnx.ml",
                                    keys_int64s=[(1 << 56) + 1], **table)
            model = helper.make_model(helper.make_graph([node], "strings", [x], [y]),
                                      opset_imports=[helper.make_opsetid("ai.onnx.ml", 4)], ir_version=9)
            values, = reference.evaluator(model).run(["values"], {"codes": np.array([(1 << 56) + 1, -1], np.int64)})
            self.assertEqual(values.tolist(), ["猫\0", "e\u0301\0"])
        expected = vector("expected", "e\u0301\0")
        declared = helper.make_tensor_value_info("expected", TensorProto.STRING, [1])
        self.assertEqual(reference.decode(expected, declared.type, self.root).tolist(), ["e\u0301\0"])

    def test_deterministic_behavior_witnesses(self):
        from behavior_fixtures import write_fixtures
        write_fixtures(self.root)
        models = sorted(self.root.glob("synaptik/*/model.onnx"))
        self.assertEqual(len(models), 5)
        for source in models:
            with self.subTest(fixture=source.parent.name):
                reference.check(source, source)
                self.assertEqual(reference.run(source, source), 1)

        # A v4 export with the same float key must be rejected against the v2 dataset:
        # v4 treats both signed zeros as the same key.
        source = self.root / "synaptik" / "test_behavior_labelencoder2_signed_zero" / "model.onnx"
        changed = onnx.load(source)
        next(imported for imported in changed.opset_import if imported.domain == "ai.onnx.ml").version = 4
        onnx.save(changed, self.export)
        reference.check(self.export, source)
        with self.assertRaisesRegex(ValueError, "Exact integer/bool/string output differs"):
            reference.run(self.export, source)

    def save(self, exported=None):
        onnx.save(self.model, self.source)
        onnx.save(self.model if exported is None else exported, self.export)

    def write_value(self, prefix, proto, index=0):
        (self.data / f"{prefix}{index}.pb").write_bytes(proto.SerializeToString())

    def cli(self, command):
        return subprocess.run([sys.executable, str(Path(reference.__file__)), command,
                               str(self.export), str(self.source)], capture_output=True, text=True)

    def test_valid_cli(self):
        for command in ("check", "run"):
            result = self.cli(command)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertIn("passed", result.stdout)

    def test_selu_infinite_alpha_distinguishes_the_schema_body_from_the_python_operator(self):
        x = np.array([-1., -0., 0., 1.], dtype=np.float64)
        node = helper.make_node("Selu", ["X"], ["Y"], alpha=np.inf, gamma=2.)
        inputs = [helper.make_tensor_value_info("X", TensorProto.DOUBLE, x.shape)]
        outputs = [helper.make_tensor_value_info("Y", TensorProto.DOUBLE, x.shape)]
        graph = helper.make_graph([node], "selu", inputs, outputs)
        for opset in (6, 22):
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
            body = onnx.defs.get_schema("Selu", opset).function_body
            with self.subTest(opset=opset), np.errstate(invalid="ignore"):
                actual, = ReferenceEvaluator(body).run(None, {"X": x}, attributes={"alpha": np.inf, "gamma": 2.})
                python, = ReferenceEvaluator(model).run(None, {"X": x})
                np.testing.assert_equal(actual, [np.nan, -0., 0., 2.])
                self.assertTrue(np.signbit(actual[1]))
                np.testing.assert_equal(python, [-np.inf, np.nan, np.nan, 2.])

    def test_single_label_support_vector_classifier_has_no_score_in_the_pinned_oracle(self):
        node = helper.make_node("SVMClassifier", ["x"], ["label", "scores"], domain="ai.onnx.ml",
                                classlabels_ints=[99], coefficients=[1.0], rho=[0.0],
                                support_vectors=[1.0, 2.0], vectors_per_class=[1])
        inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])]
        outputs = [helper.make_tensor_value_info("label", TensorProto.INT64, [1]),
                   helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, None])]
        model = helper.make_model(helper.make_graph([node], "unary-svc", inputs, outputs),
                                  opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("ai.onnx.ml", 1)])
        onnx.checker.check_model(model)
        execute = reference.evaluator(model)
        with self.assertRaisesRegex(NotImplementedError, "n_classes=0"):
            execute.run(None, {"x": np.asarray([[1.0, 2.0]], dtype=np.float32)})

    def test_gather_elements_collects_from_smaller_non_axis_prefixes(self):
        data = np.arange(10, 100, 10, dtype=np.int32).reshape(3, 3)
        indices = np.array([[-1, 0], [1, 2]], dtype=np.int64)
        expected = np.array([[30, 10], [50, 60]], dtype=np.int32)
        inputs = [helper.make_tensor_value_info("data", TensorProto.INT32, data.shape),
                  helper.make_tensor_value_info("indices", TensorProto.INT64, indices.shape)]
        outputs = [helper.make_tensor_value_info("result", TensorProto.INT32, indices.shape)]
        node = helper.make_node("GatherElements", ["data", "indices"], ["result"], axis=-1)
        self.model.graph.CopyFrom(helper.make_graph([node], "gather-narrow", inputs, outputs))
        self.save()
        self.write_value("input_", numpy_helper.from_array(data, "data"))
        self.write_value("input_", numpy_helper.from_array(indices, "indices"), index=1)
        self.write_value("output_", numpy_helper.from_array(expected, "result"))
        result = self.cli("run")
        self.assertEqual(0, result.returncode, result.stderr)

    def test_loop_stacks_matrix_histories_and_keeps_empty_shape(self):
        matrix = np.arange(6, dtype=np.float32).reshape(2, 3)
        info = helper.make_tensor_value_info
        body = helper.make_graph(
            [helper.make_node("Constant", [], ["stop"], value=numpy_helper.from_array(np.asarray(False))),
             helper.make_node("Identity", ["tile"], ["row"])], "matrix-body",
            [info("iteration", TensorProto.INT64, []), info("active", TensorProto.BOOL, [])],
            [info("stop", TensorProto.BOOL, []), info("row", TensorProto.FLOAT, [2, 3])])
        graph = helper.make_graph(
            [helper.make_node("Loop", ["count", ""], ["all"], body=body),
             helper.make_node("Loop", ["count", "condition"], ["while_active"], body=body)], "matrix-history",
            [info("count", TensorProto.INT64, []), info("condition", TensorProto.BOOL, []),
             info("tile", TensorProto.FLOAT, [2, 3])],
            [info("all", TensorProto.FLOAT, [None, 2, 3]), info("while_active", TensorProto.FLOAT, [None, 2, 3])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 28)], ir_version=14)
        onnx.checker.check_model(model)
        execute = reference.evaluator(model)
        for flag, steps in ((False, 0), (True, 1)):
            with self.subTest(condition=flag):
                all_values, active = execute.run(None, {"count": np.asarray(2, dtype=np.int64),
                                                       "condition": np.asarray(flag), "tile": matrix})
                np.testing.assert_array_equal(all_values, np.stack([matrix, matrix]))
                np.testing.assert_array_equal(active, all_values[:steps])

    def test_pad_crops_before_reflection_on_selected_axis(self):
        data = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.int32)
        inputs = [helper.make_tensor_value_info("x", TensorProto.INT32, data.shape)]
        outputs = [helper.make_tensor_value_info("y", TensorProto.INT32, [2, 4])]
        node = helper.make_node("Pad", ["x", "pads", "", "axes"], ["y"], mode="reflect")
        constants = [numpy_helper.from_array(np.asarray(value, dtype=np.int64), name)
                     for name, value in (("pads", [-1, 2]), ("axes", [-1]))]
        self.model.graph.CopyFrom(helper.make_graph([node], "signed-pad", inputs, outputs, constants))
        self.save()
        self.write_value("input_", numpy_helper.from_array(data, "x"))
        expected = np.array([[20, 30, 20, 30], [50, 60, 50, 60]], dtype=np.int32)
        self.write_value("output_", numpy_helper.from_array(expected, "y"))
        self.assertEqual(1, reference.run(self.export, self.source))

    def test_integer_mean_neither_overflows_nor_rounds_through_float64(self):
        data = np.array([2**63 - 1, 2**63 - 3], dtype=np.int64)
        ports = [helper.make_tensor_value_info("x", TensorProto.INT64, [2])]
        outputs = [helper.make_tensor_value_info("y", TensorProto.INT64, [])]
        node = helper.make_node("ReduceMean", ["x"], ["y"], keepdims=0)
        self.model.graph.CopyFrom(helper.make_graph([node], "wide-mean", ports, outputs))
        self.save()
        self.write_value("input_", numpy_helper.from_array(data, "x"))
        self.write_value("output_", numpy_helper.from_array(np.asarray(2**63 - 2, dtype=np.int64), "y"))
        self.assertEqual(1, reference.run(self.export, self.source))

    def test_logsumexp_preserves_negative_infinity(self):
        data = np.array([[-np.inf, -np.inf], [0, np.inf]], dtype=np.float32)
        ports = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])]
        outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])]
        node = helper.make_node("ReduceLogSumExp", ["x", "axes"], ["y"], keepdims=0)
        axes = numpy_helper.from_array(np.array([-1], dtype=np.int64), "axes")
        self.model.graph.CopyFrom(helper.make_graph([node], "infinite-logsumexp", ports, outputs, [axes]))
        self.save()
        self.write_value("input_", numpy_helper.from_array(data, "x"))
        self.write_value("output_", numpy_helper.from_array(np.array([-np.inf, np.inf], dtype=np.float32), "y"))
        self.assertEqual(1, reference.run(self.export, self.source))

    def test_invalid_model_rejected_by_cli(self):
        broken = onnx.ModelProto()
        broken.CopyFrom(self.model)
        broken.graph.node[0].op_type = "NotAnOnnxOperator"
        self.save(broken)
        result = self.cli("check")
        self.assertNotEqual(0, result.returncode)
        self.assertIn("ValidationError", result.stderr)

    def test_changed_numeric_output_rejected_by_cli(self):
        changed = onnx.ModelProto()
        changed.CopyFrom(self.model)
        changed.graph.node[0].op_type = "Neg"
        self.save(changed)
        result = self.cli("run")
        self.assertNotEqual(0, result.returncode)
        self.assertIn("Floating output differs", result.stderr)

    def dropout_fixture(self, name="test_training_dropout_mask", ratio=0.5, training=True):
        self.source = self.root / "node" / name / "model.onnx"
        self.data = self.source.parent / "test_data_set_0"
        self.data.mkdir(parents=True)
        count = 60
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [count])
        r = helper.make_tensor_value_info("r", TensorProto.FLOAT, [])
        t = helper.make_tensor_value_info("t", TensorProto.BOOL, [])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [count])
        mask = helper.make_tensor_value_info("mask", TensorProto.BOOL, [count])
        node = helper.make_node("Dropout", ["x", "r", "t"], ["y", "mask"], seed=7)
        self.model = helper.make_model(helper.make_graph([node], "training-dropout", [x, r, t], [y, mask]),
                                       opset_imports=[helper.make_opsetid("", 28)], ir_version=14)
        self.save()
        data = np.arange(1, count + 1, dtype=np.float32)
        for i, (name, value) in enumerate((("x", data), ("r", np.float32(ratio)), ("t", np.bool_(training)))):
            self.write_value("input_", numpy_helper.from_array(np.asarray(value), name), i)
        # Complement the evaluator's mask to prove stochastic evidence does not compare literal masks.
        other = np.random.RandomState(7).uniform(size=count) < 0.5
        self.write_value("output_", numpy_helper.from_array(other * data * 2, "y"))
        self.write_value("output_", numpy_helper.from_array(other, "mask"), 1)

    def test_official_training_dropout_accepts_an_independent_mask(self):
        self.dropout_fixture()
        self.assertEqual(1, reference.run(self.export, self.source))

    def test_training_dropout_fixtures_still_compare_deterministic_outputs(self):
        for name, ratio, training in (("test_training_dropout_zero_ratio_mask", 0, True),
                                      ("test_training_dropout_default_mask", 0.5, False)):
            with self.subTest(name=name):
                self.dropout_fixture(name, ratio, training)
                with self.assertRaisesRegex(ValueError, "Floating output differs"):
                    reference.run(self.export, self.source)

    def test_unrelated_training_dropout_fixture_still_compares_literally(self):
        self.dropout_fixture("test_training_dropout_mask_custom")
        with self.assertRaisesRegex(ValueError, "Floating output differs"):
            reference.run(self.export, self.source)

    def test_dropout_oracle_detects_incorrect_scaling_mask_and_rate(self):
        data = np.arange(128, dtype=np.float32)
        keep = data % 4 == 1
        output = np.where(keep, data * 4, 0)
        for actual in ([output], [output, keep]):
            reference.compare_training_dropout(data, 0.75, actual)
        with self.assertRaisesRegex(ValueError, "Floating output differs"):
            reference.compare_training_dropout(data, 0.75, [output / 2, keep])
        with self.assertRaisesRegex(ValueError, "Expected zero Dropout output"):
            reference.compare_training_dropout(data, 0.75, [output, np.roll(keep, 1)])
        with self.assertRaisesRegex(ValueError, "Dropout mask dtype/shape differs"):
            reference.compare_training_dropout(data, 0.75, [output, keep.astype(np.int32)])
        for actual in ([np.zeros_like(data)], [np.zeros_like(data), np.zeros(data.shape, dtype=bool)]):
            with self.assertRaisesRegex(ValueError, "Dropout rate differs"):
                reference.compare_training_dropout(data, 0.75, actual)

    def test_changed_port_order_rejected(self):
        z = helper.make_tensor_value_info("z", TensorProto.FLOAT, [2])
        self.model.graph.output.append(z)
        self.model.graph.node.append(helper.make_node("Neg", ["x"], ["z"]))
        changed = onnx.ModelProto()
        changed.CopyFrom(self.model)
        changed.graph.output.reverse()
        self.save(changed)
        result = self.cli("check")
        self.assertNotEqual(0, result.returncode)
        self.assertIn("names/order/types/shapes changed", result.stderr)

    def test_changed_port_type_rejected(self):
        changed = onnx.ModelProto()
        changed.CopyFrom(self.model)
        changed.graph.output[0].type.tensor_type.elem_type = TensorProto.INT64
        changed.graph.node[0].op_type = "Cast"
        changed.graph.node[0].attribute.append(helper.make_attribute("to", TensorProto.INT64))
        self.save(changed)
        result = self.cli("check")
        self.assertNotEqual(0, result.returncode)
        self.assertIn("names/order/types/shapes changed", result.stderr)

    def test_symbolic_port_equalities_are_preserved(self):
        for port in (self.model.graph.input[0], self.model.graph.output[0]):
            port.type.tensor_type.shape.dim[0].dim_param = "batch"
        changed = onnx.ModelProto()
        changed.CopyFrom(self.model)
        for port in (changed.graph.input[0], changed.graph.output[0]):
            port.type.tensor_type.shape.dim[0].dim_param = "renamed"
        self.save(changed)
        reference.check(self.export, self.source)
        changed.graph.output[0].type.tensor_type.shape.dim[0].dim_param = "unrelated"
        self.save(changed)
        with self.assertRaisesRegex(ValueError, "names/order/types/shapes changed"):
            reference.check(self.export, self.source)

    def test_large_integer_comparison_is_exact(self):
        value = np.array([2**60], dtype=np.int64)
        reference.compare(value, value.copy())
        with self.assertRaisesRegex(ValueError, "Exact"):
            reference.compare(value, value + 1)

    def test_actual_dtype_shape_and_float_rules(self):
        want = np.array([np.nan, np.inf, -np.inf, 0], dtype=np.float32)
        reference.compare(want, want.copy())
        with self.assertRaisesRegex(ValueError, "Floating"):
            reference.compare(want, np.array([np.nan, -np.inf, -np.inf, 0], dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "dtype/shape"):
            reference.compare(want, want.astype(np.float64))
        with self.assertRaisesRegex(ValueError, "dtype/shape"):
            reference.compare(want, want.reshape(2, 2))
        with self.assertRaisesRegex(ValueError, "Exact"):
            reference.compare(np.array([True]), np.array([False]))

    def test_missing_numbered_file_and_wrong_name(self):
        (self.data / "input_0.pb").rename(self.data / "input_1.pb")
        with self.assertRaisesRegex(ValueError, "missing.*input_0"):
            reference.run(self.export, self.source)
        (self.data / "input_1.pb").rename(self.data / "input_0.pb")
        self.write_value("input_", numpy_helper.from_array(np.array([1, 2], dtype=np.float32), "wrong"))
        with self.assertRaisesRegex(ValueError, "port name"):
            reference.run(self.export, self.source)

    def test_declared_dtype_rejected(self):
        self.write_value("input_", numpy_helper.from_array(np.array([1, 2], dtype=np.int64), "x"))
        with self.assertRaisesRegex(ValueError, "Declared dtype"):
            reference.run(self.export, self.source)

    def test_sequence_optional_and_sparse_decoding(self):
        tensor_type = helper.make_tensor_type_proto(TensorProto.FLOAT, [2])
        sequence_type = helper.make_sequence_type_proto(tensor_type)
        sequence = numpy_helper.from_list([np.array([1, 2], dtype=np.float32)], "sequence")
        decoded = reference.decode(sequence, sequence_type, self.root)
        reference.compare([np.array([1, 2], dtype=np.float32)], decoded)
        optional_type = helper.make_optional_type_proto(sequence_type)
        optional = numpy_helper.from_optional([np.array([1, 2], dtype=np.float32)])
        reference.compare(decoded, reference.decode(optional, optional_type, self.root))
        empty = onnx.OptionalProto()
        self.assertIsNone(reference.decode(empty, optional_type, self.root))
        sparse_type = onnx.TypeProto()
        sparse_type.sparse_tensor_type.elem_type = TensorProto.FLOAT
        sparse_type.sparse_tensor_type.shape.dim.add().dim_value = 2
        sparse = helper.make_sparse_tensor(numpy_helper.from_array(np.array([3], dtype=np.float32)),
                                          numpy_helper.from_array(np.array([1], dtype=np.int64)), [2])
        value = reference.decode(sparse, sparse_type, self.root)
        np.testing.assert_array_equal(reference.dense_sparse(value), np.array([0, 3], dtype=np.float32))
        reference.compare(value, reference.decode(sparse, sparse_type, self.root))

    def test_sequence_cli_execution(self):
        tensor_type = helper.make_tensor_type_proto(TensorProto.FLOAT, [2])
        sequence_type = helper.make_sequence_type_proto(tensor_type)
        self.model.graph.input[0].type.CopyFrom(sequence_type)
        self.model.graph.output[0].type.CopyFrom(sequence_type)
        self.save()
        for prefix, name in (("input_", "x"), ("output_", "y")):
            self.write_value(prefix, numpy_helper.from_list([np.array([1, 2], dtype=np.float32)], name))
        result = self.cli("run")
        self.assertEqual(0, result.returncode, result.stderr)

    def test_sequence_map_pairs_each_sequence_and_preserves_empty_output_columns(self):
        from value_fixtures import write_value_fixtures
        write_value_fixtures(self.root)
        source = self.root / "synaptik" / "test_native_values_sequence_map_mixed" / "model.onnx"
        self.assertEqual(1, reference.run(source, source))
        model = reference.evaluator(onnx.load(source))
        self.assertEqual([[], []], model.run(None, {"a": [], "b": [], "bias": np.array(1, dtype=np.float32)}))
        with self.assertRaisesRegex(ValueError, "equal length"):
            model.run(None, {"a": [np.array(1, dtype=np.float32)], "b": [], "bias": np.array(1, dtype=np.float32)})

    def test_optional_constructors_distinguish_absent_from_present_empty_sequence(self):
        sequence = helper.make_sequence_type_proto(helper.make_tensor_type_proto(TensorProto.FLOAT, None))
        result_type = helper.make_optional_type_proto(sequence)
        results = [helper.make_value_info(name, result_type) for name in ("absent", "present")]
        nodes = [helper.make_node("Optional", [], ["absent"], type=sequence),
                 helper.make_node("SequenceEmpty", [], ["empty"], dtype=TensorProto.FLOAT),
                 helper.make_node("Optional", ["empty"], ["present"])]
        self.model.graph.CopyFrom(helper.make_graph(nodes, "optionals", [], results))
        (self.data / "input_0.pb").unlink()
        self.write_value("output_", numpy_helper.from_optional(None, "absent"), 0)
        present = onnx.OptionalProto(name="present", elem_type=onnx.OptionalProto.SEQUENCE)
        present.sequence_value.elem_type = onnx.SequenceProto.TENSOR
        self.write_value("output_", present, 1)
        self.save()
        result = self.cli("run")
        self.assertEqual(0, result.returncode, result.stderr)

    def test_initializer_public_input_ir_rules(self):
        initializer = numpy_helper.from_array(np.array([1, 2], dtype=np.float32), "x")
        self.model.graph.initializer.append(initializer)
        self.model.ir_version = 3
        self.assertEqual([], reference.public_inputs(self.model))
        self.model.ir_version = 4
        self.assertEqual(["x"], [v.name for v in reference.public_inputs(self.model)])

    def random_fixture(self, op, expected, feed=None, **attrs):
        inputs = []
        if feed is None:
            (self.data / "input_0.pb").unlink(missing_ok=True)
        else:
            inputs = [helper.make_tensor_value_info("x", helper.np_dtype_to_tensor_dtype(feed.dtype), feed.shape)]
            self.write_value("input_", numpy_helper.from_array(feed, "x"))
        outputs = [helper.make_tensor_value_info("y", helper.np_dtype_to_tensor_dtype(expected.dtype), expected.shape)]
        scalar = attrs.get("shape") == []
        if scalar:
            del attrs["shape"]
        node = helper.make_node(op, [v.name for v in inputs], ["y"], **attrs)
        if scalar:
            node.attribute.append(helper.make_attribute("shape", [], attr_type=onnx.AttributeProto.INTS))
        self.model.graph.CopyFrom(helper.make_graph([node], "random-test", inputs, outputs))
        self.write_value("output_", numpy_helper.from_array(expected, "y"))
        self.save()

    def test_uniform_uses_original_law_for_decomposed_export(self):
        size = 4096
        fixture = np.full(size, 2, dtype=np.float64)
        self.random_fixture("RandomUniform", fixture, shape=[size], low=-2.0, high=6.0,
                            dtype=TensorProto.DOUBLE, seed=-3.5)
        # The export may use a different seed and a Like node instead of the original shaped draw.
        shape_source = numpy_helper.from_array(np.zeros(size, dtype=np.float64), "shape_source")
        exported = onnx.ModelProto()
        exported.CopyFrom(self.model)
        exported.graph.CopyFrom(helper.make_graph([
            helper.make_node("RandomUniformLike", ["shape_source"], ["y"], low=-2.0, high=6.0, seed=1.5)
        ], "decomposition", [], self.model.graph.output, [shape_source]))
        self.save(exported)
        reference.check(self.export, self.source)
        self.assertEqual(1, reference.run(self.export, self.source))

        def constant(value):
            return helper.make_node("Constant", [], ["y"], value=numpy_helper.from_array(np.full_like(fixture, value)))

        for value, error in [(2, "Uniform distribution"), (6, "outside bounds"), (7, "outside bounds")]:
            exported.graph.node[0].CopyFrom(constant(value))
            self.save(exported)
            with self.assertRaisesRegex(ValueError, error):
                reference.run(self.export, self.source)

    def test_normal_like_uses_dtype_override_and_rejects_wrong_scale(self):
        shape = (2, 2048)
        self.random_fixture("RandomNormalLike", np.zeros(shape, dtype=np.float64), np.ones(shape, dtype=np.int32),
                            dtype=TensorProto.DOUBLE, mean=-2.0, scale=3.0, seed=2.5)
        self.assertEqual(1, reference.run(self.export, self.source))
        exported = onnx.ModelProto()
        exported.CopyFrom(self.model)
        for attr in exported.graph.node[0].attribute:
            if attr.name == "scale":
                attr.f = 0.75
        self.save(exported)
        with self.assertRaisesRegex(ValueError, "Normal distribution"):
            reference.run(self.export, self.source)

    def test_scalar_or_empty_draws_and_degenerate_exactness(self):
        self.random_fixture("RandomUniform", np.array(2.0, dtype=np.float32), shape=[], low=2.0, high=2.0, seed=0.0)
        self.assertEqual(1, reference.run(self.export, self.source))
        self.random_fixture("RandomNormalLike", np.array(-2.0, dtype=np.float32), np.array(4.0, dtype=np.float32),
                            mean=-2.0, scale=0.0, seed=0.0)
        self.assertEqual(1, reference.run(self.export, self.source))
        self.random_fixture("RandomNormal", np.empty((0, 3), dtype=np.float32), shape=[0, 3])
        self.assertEqual(1, reference.run(self.export, self.source))
        with self.assertRaisesRegex(ValueError, "point mass"):
            random_reference.continuous(np.array(-1.999, dtype=np.float32), False, -2, 0)

    def test_bernoulli_enforces_support_endpoints_and_conditional_frequencies(self):
        feed = np.array([0, 1, *([0.25] * 1024), *([0.75] * 1024)], dtype=np.float32)
        draws = np.array([0, 1, *([1, 0, 0, 0] * 256), *([1, 1, 1, 0] * 256)], dtype=np.int32)
        self.random_fixture("Bernoulli", draws, feed, dtype=TensorProto.INT32, seed=0.0)
        self.assertEqual(1, reference.run(self.export, self.source))
        law = ("Bernoulli", {"dtype": TensorProto.INT32})
        for index, value, error in [(0, 1, "endpoint"), (2, 2, "outside")]:
            bad = draws.copy()
            bad[index] = value
            with self.assertRaisesRegex(ValueError, error):
                random_reference.compare(law, [feed], draws, bad)
        bad = draws.copy()
        bad[2:] = 1 - bad[2:]
        with self.assertRaisesRegex(ValueError, "frequency"):
            random_reference.compare(law, [feed], draws, bad)

    def test_multinomial_checks_logits_and_per_row_category_counts(self):
        logits = np.array([[1000, 1000, -np.inf], [-np.inf, -1000, -1000]], dtype=np.float64)
        draws = np.array([[0, 1] * 1024, [1, 2] * 1024], dtype=np.int64)
        attrs = {"dtype": TensorProto.INT64, "sample_size": draws.shape[1], "seed": 0.0}
        self.random_fixture("Multinomial", draws, logits, **attrs)
        self.assertEqual(1, reference.run(self.export, self.source))
        law = ("Multinomial", attrs)
        for value, error in [(0, "frequency"), (2, "zero-probability"), (3, "outside class range")]:
            bad = draws.copy()
            bad[0, :] = value
            with self.assertRaisesRegex(ValueError, error):
                random_reference.compare(law, [logits], draws, bad)

    def test_only_named_and_wired_bernoulli_expansion_gets_its_law(self):
        outputs = list(self.model.graph.output)
        inputs = reference.public_inputs(self.model)
        self.model.graph.CopyFrom(helper.make_graph([
            helper.make_node("RandomUniformLike", ["x"], ["u"], low=0.0, high=1.0),
            helper.make_node("Greater", ["u", "x"], ["b"]),
            helper.make_node("Cast", ["b"], ["y"], to=TensorProto.FLOAT),
        ], "expanded", inputs, outputs))
        path = self.root / "node" / "test_bernoulli_expanded" / "model.onnx"
        law = random_reference.fixture(path, self.model, inputs, outputs)
        self.assertEqual("ComplementBernoulli", law[0])
        p = np.array([0, 1], dtype=np.float32)
        random_reference.compare(law, [p], p, 1 - p)
        with self.assertRaisesRegex(ValueError, "endpoint"):
            random_reference.compare(law, [p], p, p)
        self.assertIsNone(random_reference.fixture(self.source, self.model, inputs, outputs))
        self.model.graph.node[1].input[:] = ["x", "u"]
        self.assertIsNone(random_reference.fixture(path, self.model, inputs, outputs))

    def test_training_model_inference_does_not_initialize_and_export_keeps_the_algorithms(self):
        graph = self.model.graph
        graph.initializer.append(helper.make_tensor("weight", TensorProto.FLOAT, [2], [0, 0]))
        graph.node[0].CopyFrom(helper.make_node("Add", ["x", "weight"], ["y"]))
        initialization = helper.make_graph(
            [helper.make_node("Identity", ["fresh"], ["initial"])], "initialize", [],
            [helper.make_tensor_value_info("initial", TensorProto.FLOAT, [2])],
            [helper.make_tensor("fresh", TensorProto.FLOAT, [2], [7, 7])])
        info = self.model.training_info.add(initialization=initialization)
        info.initialization_binding.add(key="weight", value="initial")
        self.save()
        self.assertEqual(1, reference.run(self.export, self.source))
        reference.check(self.export, self.source)
        exported = onnx.ModelProto()
        exported.CopyFrom(self.model)
        exported.ClearField("training_info")
        self.save(exported)
        with self.assertRaisesRegex(ValueError, "Number of training algorithms changed"):
            reference.check(self.export, self.source)


if __name__ == "__main__":
    unittest.main()
