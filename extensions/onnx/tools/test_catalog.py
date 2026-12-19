"""Small deterministic regressions; no network or corpus generation."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper, numpy_helper

import catalog
from reference import check_signature


def schema(name, since, until, domain=""):
    return {"id": catalog.schema_key(domain, name, since), "domain": domain,
            "name": name, "since": since, "until": until, "branches": [],
            "inputs": [], "outputs": [], "attributes": {}}


def inventory_catalog():
    return {"source": {"commit": catalog.COMMIT, "version": catalog.VERSION}, "tolerance": catalog.TOLERANCE,
            "version_matrix": {}, "ir_versions": [{"version": 13}, {"version": 14}], "type_schema": {},
            "schemas": [schema("Add", 6, 6), schema("Add", 7, 12),
                        schema("Add", 13, 13), schema("Add", 14, 28),
                        schema("Identity", 14, 28)]}


def add_ownership(expectations=()):
    return {"source": {"commit": catalog.COMMIT, "version": catalog.VERSION},
            "contracts": [{"id": "add"}], "ir": [],
            "incoming": [{"schema": "ai.onnx::Add@14", "contract": "add",
                          "expectations": list(expectations)}],
            "outgoing": [{"symbol": "Tensor.add", "contract": "add",
                          "schemas": ["ai.onnx::Add@14"], "export_kind": "direct"}]}


def model_with_node(op="Add", opset=14):
    inputs = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1])
              for name in ("x", "y")]
    output = helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT, [1])
    node = helper.make_node(op, ["x", "y"] if op == "Add" else ["x"], ["z"])
    return helper.make_model(helper.make_graph([node], "small", inputs, [output]),
                             opset_imports=[helper.make_opsetid("", opset)])


def write_fixture(root, name="node/test_small", model=None):
    folder = root / name
    folder.mkdir(parents=True)
    onnx.save(model if model is not None else model_with_node(), folder / "model.onnx")
    dataset = folder / "test_data_set_0"
    dataset.mkdir()
    for name in ("input_0.pb", "input_1.pb", "output_0.pb"):
        (dataset / name).write_bytes(numpy_helper.from_array(np.array([1], dtype=np.float32)).SerializeToString())
    return folder


def manifest(root, fixtures=None):
    files = [{"path": path.relative_to(root).as_posix(), "sha256": catalog.sha256(path)}
             for path in sorted(root.rglob("*")) if path.is_file() and path.name != "manifest.json"]
    catalog.dump(root / "manifest.json", {"fixtures": fixtures if fixtures is not None else catalog.inventory(root),
                                         "files": files, "source": {"version": catalog.VERSION, "commit": catalog.COMMIT}})


def results(path, rows, modern=False):
    columns = ["fixture", "stage", "detail"]
    if modern:
        columns += list(catalog.STAGES) + ["model_sha256", "corpus_sha256"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


class CatalogTests(unittest.TestCase):
    def test_inverse_dft_fixture_rounds_after_wide_cancellation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "node/test_dft_inverse"
            dataset = folder / "test_data_set_0"
            dataset.mkdir(parents=True)
            signal = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 4, 2])
            axis = helper.make_tensor_value_info("axis", onnx.TensorProto.INT64, [])
            result = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 4, 2])
            node = helper.make_node("DFT", ["x", "", "axis"], ["y"], inverse=1)
            model = helper.make_model(helper.make_graph([node], "inverse", [signal, axis], [result]),
                                      opset_imports=[helper.make_opsetid("", 20)])
            onnx.save(model, folder / "model.onnx")
            bins = np.array([[[0, 2**24], [0, 2**24], [0, 1], [0, 0]]], dtype=np.float32)
            (dataset / "input_0.pb").write_bytes(catalog.serialize_value(bins, signal))
            (dataset / "input_1.pb").write_bytes(catalog.serialize_value(np.array(1, dtype=np.int64), axis))
            expected = dataset / "output_0.pb"
            expected.write_bytes(catalog.serialize_value(np.zeros_like(bins), result))

            old_hash = catalog.sha256(expected)
            self.assertEqual({expected.relative_to(root).as_posix(): old_hash},
                             catalog.stabilize_inverse_dft_references(root))
            output = numpy_helper.to_array(onnx.load_tensor(expected))
            self.assertEqual(np.dtype(np.float32), output.dtype)
            # At the Nyquist bin the imaginary contributions are +2^24, -2^24,
            # +1, and 0. Dropping the unit before cancellation would give zero.
            self.assertEqual(0.25, output[0, 2, 1])

    def test_pinned_ownership_assigns_every_wire_schema_without_claiming_coverage(self):
        inventory = catalog.make_catalog()
        schemas = {schema["id"]: schema["migration"] for schema in inventory["schemas"]}
        for key, contract in {
            "ai.onnx::SequenceMap@17": "sequence-map", "ai.onnx::Loop@16": "optional-loop",
            "ai.onnx::If@16": "optional-loop", "ai.onnx::DFT@17": "dft",
            "ai.onnx::DFT@20": "dft", "ai.onnx::Resize@19": "resize",
            "ai.onnx.ml::Scaler@1": "ml-classifier-pipeline",
            "ai.onnx.ml::LinearClassifier@1": "ml-classifier-pipeline",
            "ai.onnx.ml::SVMClassifier@1": "fitted-support-vectors",
            "ai.onnx::ConstantOfShape@25": "shape-values",
            "ai.onnx.preview.training::Gradient@1": "runtime-stochastic-adjoints",
            "ai.onnx::Dropout@10": "fixed-dropout", "ai.onnx::Dropout@13": "runtime-stochastic-adjoints",
            "ai.onnx.preview::FlexAttention@1": "transformer-state",
        }.items():
            self.assertEqual({"contract": contract, "status": "open"}, schemas[key])
        svm = next(schema for schema in inventory["schemas"] if schema["id"] == "ai.onnx.ml::SVMClassifier@1")
        one_label = next(branch for branch in svm["branches"] if branch["id"] == "contract/single-label-support-vectors")
        self.assertEqual("missing-test", one_label["status"])
        self.assertEqual("single-label-support-vector-classifier", one_label["contract"])
        self.assertNotIn("witnesses", one_label)
        self.assertEqual(0, inventory["ownership"]["unmapped_schemas"])
        self.assertEqual(0, inventory["ownership"]["unmapped_ir"])
        self.assertEqual("open", inventory["ownership"]["ir"]["IR@1"]["status"])
        self.assertEqual("annotations", inventory["ownership"]["ir"]["GraphProto.quantization_annotation"]["contract"])
        self.assertEqual("ir-values", inventory["ownership"]["ir"]["TypeProto.Tensor.elem_type"]["contract"])
        self.assertEqual("wire-graph", inventory["ownership"]["ir"]["NodeProto.doc_string"]["contract"])

    def test_preview_optimizer_operators_are_separate_from_public_native_configurations(self):
        inventory = catalog.make_catalog()
        ownership = inventory["ownership"]
        incoming = "optimizer-transitions"
        native = "native-optimizer-configurations"
        self.assertEqual("extensions:onnx", ownership["contracts"][incoming]["module"])
        self.assertEqual([], ownership["contracts"][incoming]["symbols"])
        self.assertEqual({f"ai.onnx.preview.training::{op}@1" for op in ("Adagrad", "Adam", "Momentum")},
                         {row["id"] for row in inventory["schemas"] if row["migration"]["contract"] == incoming})
        self.assertEqual("training", ownership["contracts"][native]["module"])
        configurations = {"Sgd", "Adam", "AdamW"}
        self.assertEqual(configurations, set(ownership["contracts"][native]["symbols"]))
        manifest = catalog.NATIVE_API_PATH.read_text(encoding="utf-8")
        self.assertNotIn(".FunctionalOptimizers", manifest)
        for symbol in configurations | {"Optimizer", "ParameterGroup"}:
            self.assertNotIn(f"APPLICATION TYPE io.github.pho001.synaptik.training.{symbol} ", manifest)
            self.assertIn(f"APPLICATION TYPE io.github.pho001.synaptik.training.optimizer.{symbol} ", manifest)
        outgoing = {row["symbol"]: row for row in ownership["outgoing"] if row["contract"] == native}
        self.assertEqual(configurations, outgoing.keys())
        for symbol, row in outgoing.items():
            with self.subTest(symbol=symbol):
                declaration = f"io.github.pho001.synaptik.training.optimizer.{symbol}"
                self.assertEqual([declaration], row["declarations"])
                self.assertEqual("training", row["native_module"])
                self.assertEqual("not-expressible", row["export_kind"])
                self.assertEqual([], row["schemas"])
        self.assertFalse(any(row["contract"] == incoming for row in ownership["outgoing"]))

    def test_authored_activations_share_tensor_wire_forms(self):
        outgoing = {entry["symbol"]: entry for entry in catalog.make_catalog()["ownership"]["outgoing"]}
        for method, canonical, schemas in (
                ("identity", None, ("Identity@16",)),
                ("relu", "ElementwiseOperation.Relu", ("Relu@14",)),
                ("tanh", "ElementwiseOperation.Tanh", ("Tanh@13",)),
                ("sigmoid", "ElementwiseOperation.Sigmoid", ("Sigmoid@13",)),
                ("gelu", "ElementwiseOperation.Gelu", ("Gelu@20",)),
                ("geluTanhApproximation", "ElementwiseOperation.Gelu", ("Gelu@20",)),
                ("silu", "ElementwiseOperation.Silu", ("Swish@24",)),
                ("leakyRelu", "ActivationOps.leakyRelu", ("Less@13", "Where@16", "Mul@14")),
                ("elu", "ActivationOps.elu", ("Less@13", "Exp@13", "Log@13", "Where@16")),
                ("softplus", "ActivationOps.softplus", ("Where@16", "Log@13")),
                ("softmax", "NeuralOperation.Softmax", ("Softmax@13",)),
                ("logSoftmax", "NeuralOperation.LogSoftmax", ("LogSoftmax@13",))):
            with self.subTest(method=method):
                row = outgoing["ModelBuilder." + method]
                self.assertTrue({"ai.onnx::" + schema for schema in schemas}.issubset(row["schemas"]))
                self.assertEqual(canonical, row.get("same_export_form_as"))
                if canonical is not None:
                    self.assertNotIn("witness", row)
                self.assertNotIn("Activations." + method, outgoing)
        for method in ("withActivationParameter", "withActivationAxis", "withGeluApproximation"):
            self.assertNotIn("ModelRevision." + method, outgoing)

    def test_native_operations_and_authoring_are_inventoried_without_inferred_writer_results(self):
        inventory = catalog.make_catalog()["ownership"]
        outgoing = {entry["symbol"]: entry for entry in inventory["outgoing"]}
        unclassified = sorted(symbol for symbol, entry in outgoing.items()
                              if entry["export_kind"] == "unclassified")
        self.assertEqual([], unclassified, f"Missing export classifications: {', '.join(unclassified)}")
        for key, module, surface in [
            ("SpatialOperation.DescriptorPool", "tensor", "operation"),
            ("GraphOperation.RuntimeLoop", "graph", "operation"),
            ("Scan.applyBatchedRuntime", "tensor", "authoring"),
            ("RuntimeSliceWindow.reduce", "tensor", "authoring"),
            ("StructuredGraph.Kind.SEQUENCE_AT", "artifact", "value-operation"),
            ("StructuredGraph.ValueKind.MAP_PACK", "artifact", "value-operation"),
            ("StatefulTraining.ValueStep", "artifact", "operation"),
            ("ModelBuilder.relu", "nn", "authoring"),
        ]:
            with self.subTest(key=key):
                entry = outgoing[key]
                self.assertEqual((module, surface), (entry["native_module"], entry["surface"]))
                self.assertEqual("open", entry["export_profiles"]["standard"])
                self.assertTrue(all("io.github.pho001.synaptik." in name for name in entry["declarations"]))
        self.assertEqual("custom-domain-only", outgoing["StructuredGraph.ValueKind.MAP_PACK"]["export_kind"])
        self.assertEqual([], outgoing["StructuredGraph.ValueKind.MAP_PACK"]["schemas"])
        self.assertEqual("native-symbolic-ceil-pool", outgoing["SpatialOperation.DescriptorPool"]["witness"])
        self.assertEqual("native-explicit-dropout", outgoing["RandomOps.dropout"]["witness"])
        self.assertEqual("native-unit-slice-window", outgoing["RuntimeSliceWindow.reduce"]["witness"])
        self.assertEqual("FittedValues.zipMap", outgoing["FittedValues.rebindZipMap"]["same_export_form_as"])
        self.assertEqual("native-rebound-zipmap", outgoing["FittedValues.zipMap"]["witness"])
        self.assertEqual("not-expressible", outgoing["StateCapture.capture"]["export_kind"])
        alias = outgoing["CollectionAdjoints.unpackSequenceRegion"]
        canonical = outgoing["StructuredGraph.ValueKind.SEQUENCE_UNPACK_GRADIENT"]
        self.assertEqual(canonical["symbol"], alias["same_export_form_as"])
        self.assertEqual(canonical["export_kind"], alias["export_kind"])
        self.assertNotIn("witness", alias)
        with self.assertRaisesRegex(ValueError, "unknown native operation declarations"):
            catalog.join_ownership(inventory_catalog(), add_ownership(), {})

        declarations = {"Tensor.add": {"symbol": "Tensor.add"}, "Tensor.square": {"symbol": "Tensor.square"}}
        unassigned = catalog.join_ownership(inventory_catalog(), add_ownership(), declarations)["ownership"]["outgoing"]
        square = next(entry for entry in unassigned if entry["symbol"] == "Tensor.square")
        self.assertEqual("unclassified", square["export_kind"])
        self.assertEqual("open", square["export_profiles"]["standard"])

    def test_outgoing_entries_distinguish_authoring_from_wire_forms(self):
        outgoing = {row["symbol"]: row for row in catalog.make_catalog()["ownership"]["outgoing"]}
        for symbol, kind in (
                ("ChirpZ.plan", "host-construction"),
                ("ChirpZ.transform", "authoring-composition"),
                ("GraphOperation.Alias", "missing-writer"),
                ("StateCapture.captureUpdatesWithValues", "not-expressible")):
            with self.subTest(symbol=symbol):
                row = outgoing[symbol]
                self.assertEqual(kind, row["export_kind"])
                self.assertEqual([], row["schemas"])
                self.assertEqual("open", row["export_profiles"]["standard"])
                self.assertNotIn("witness", row)

        alias = outgoing["Fourier.hfft"]
        self.assertEqual("Fourier.hfftn", alias["same_export_form_as"])
        self.assertEqual([], alias["schemas"])
        self.assertNotIn("witness", alias)

        ownership = add_ownership()
        ownership["outgoing"][0]["export_kind"] = "authoring-composition"
        ownership["outgoing"][0]["scope"] = "Builds a tensor graph; only its constituent operations can be written."
        with self.assertRaisesRegex(ValueError, "standalone schemas"):
            catalog.join_ownership(inventory_catalog(), ownership)

    def test_single_opset_decomposition_histories_share_a_wire_opset(self):
        inventory = catalog.make_catalog()
        outgoing = {row["symbol"]: row for row in inventory["ownership"]["outgoing"]}
        schemas = {row["id"]: row for row in inventory["schemas"]}
        for symbol, opset, essential in (
                ("AttentionOps.weightedValuesSkippingZeros", 17, {"Cast", "Where", "Mul", "ReduceSum"}),
                ("ChannelNormalizationOps.groupNormRawMoments", 18, {"Reshape", "ReduceMean", "Mul", "Sub"}),
                ("Filters.applyFir", 17, {"Pad", "Slice", "Reshape", "Conv"}),
                ("FourierOps.decompose", 17, {"Reshape", "Mod", "MatMul"}),
                ("Kalman.filter", 17, {"Scan", "Slice", "Concat"}),
                ("Kalman.smooth", 17, {"Scan", "Slice", "Concat", "Where"}),
                ("Signal.istft", 20, {"DFT", "Reshape", "ScatterND", "Where"}),
                ("TensorBlocks.scaleShift", 17, {"Mul", "Add"}),
                ("TransformerOps.rotary", 17, {"Exp", "Cos", "Sin", "Mul", "Sub", "Add"}),
                ("TransformerOps.rotatePairs", 17, {"Reshape", "Mul", "Sub", "Add", "Concat"}),
                ("Waveforms.maxLengthSequence", 17, {"Scan", "Where", "Concat"})):
            with self.subTest(symbol=symbol, opset=opset):
                row = outgoing[symbol]
                self.assertEqual("standard-decomposition", row["export_kind"])
                histories = [schemas[key] for key in row["schemas"]]
                self.assertTrue(essential <= {history["name"] for history in histories})
                incompatible = [history["id"] for history in histories
                                if not history["since"] <= opset <= history["until"]]
                self.assertEqual([], incompatible, f"Not active at opset {opset}: {', '.join(incompatible)}")

    def test_model_builder_owns_migrated_layer_export_forms(self):
        outgoing = {row["symbol"]: row for row in catalog.make_catalog()["ownership"]["outgoing"]}
        for method, contract, schema in (
                ("linear", "linear-algebra", "MatMul@13"),
                ("embedding", "signed-index", "Gather@13"),
                ("layerNorm", "normalization", "ReduceMean@18"),
                ("rmsNorm", "normalization", "ReduceMean@18"),
                ("batchNorm", "normalization", "BatchNormalization@15"),
                ("groupNorm", "normalization", "Reshape@14"),
                ("instanceNorm", "normalization", "ReduceMean@18"),
                ("conv1d", "spatial-kernels", "Conv@22"),
                ("conv2d", "spatial-kernels", "Conv@22"),
                ("conv3d", "spatial-kernels", "Conv@22"),
                ("convTranspose", "spatial-kernels", "ConvTranspose@22")):
            with self.subTest(method=method):
                row = outgoing["ModelBuilder." + method]
                self.assertEqual(("nn", "authoring", contract),
                                 (row["native_module"], row["surface"], row["contract"]))
                self.assertIn("ai.onnx::" + schema, row["schemas"])
                self.assertNotIn("Layers." + method, outgoing)
        for prefix, pool_schemas in (("maxPool", ("MaxPool@12",)), ("averagePool", ("AveragePool@22",)),
                                     ("globalMaxPool", ("ReduceMax@13", "ReduceMax@18", "ReduceMax@20")),
                                     ("globalAveragePool", ("ReduceMean@13", "ReduceMean@18"))):
            for rank in (1, 2, 3):
                method = f"{prefix}{rank}d"
                with self.subTest(method=method):
                    schemas = outgoing["ModelBuilder." + method]["schemas"]
                    for schema in pool_schemas:
                        self.assertIn("ai.onnx::" + schema, schemas)
                    self.assertIn("ai.onnx::Cast@13", schemas)
                    self.assertNotIn("Pooling." + method, outgoing)
                    self.assertNotIn("Layers." + method, outgoing)
        self.assertIn("ai.onnx::Gather@13", outgoing["EmbeddingBuilder.build"]["schemas"])
        self.assertIn("ai.onnx::Identity@16", outgoing["ModelBuilder.dropout"]["schemas"])
        self.assertEqual("standard-decomposition", outgoing["ModelBuilder.then"]["export_kind"])
        self.assertEqual([
            "io.github.pho001.synaptik.nn.model.ModelBuilder"
            "#then(java.util.function.UnaryOperator<io.github.pho001.synaptik.tensor.Tensor>)"
            ":io.github.pho001.synaptik.nn.model.ModelBuilder"
        ], outgoing["ModelBuilder.then"]["declarations"])
        self.assertIn("ai.onnx::Gather@13", outgoing["Positions.learned"]["schemas"])
        self.assertIn("ai.onnx::Cos@22", outgoing["Positions.rotaryModel"]["schemas"])
        for method, operation, schema in (("squeeze", "Operation.Squeeze", "Squeeze@13"),
                                          ("expandDims", "Operation.ExpandDims", "Unsqueeze@13"),
                                          ("permute", "IndexOperation.Permute", "Transpose@13"),
                                          ("reshape", "Operation.Reshape", "Reshape@14"),
                                          ("expand", "Operation.Expand", "Expand@13"),
                                          ("flatten", "TransformOps.flattenRange", "Reshape@14"),
                                          ("tile", "IndexOperation.Tile", "Tile@13"),
                                          ("sliceAxis", "IndexOperation.Slice", "Slice@13"),
                                          ("pad", "IndexOperation.Pad", "Pad@13"),
                                          ("cast", "Operation.Cast", "Cast@13")):
            with self.subTest(method=method):
                row = outgoing["ModelBuilder." + method]
                self.assertEqual(operation, row["same_export_form_as"])
                self.assertIn("ai.onnx::" + schema, row["schemas"])
                self.assertNotIn("Transforms." + method, outgoing)
        for method, operation, schema in (("zerosLike", "CreationOps.zerosLike", "ConstantOfShape@25"),
                                          ("onesLike", "CreationOps.zerosLike", "ConstantOfShape@25"),
                                          ("full", "Operation.Full", "ConstantOfShape@20"),
                                          ("iota", "IndexOperation.Iota", "Range@11")):
            with self.subTest(method=method):
                row = outgoing["ModelBuilder." + method]
                self.assertEqual(operation, row["same_export_form_as"])
                self.assertIn("ai.onnx::" + schema, row["schemas"])
                self.assertNotIn("Constants." + method, outgoing)
        for method, operation, schema in (("select", "IndexOperation.Select", "Gather@13"),
                                          ("oneHot", "IndexOperation.OneHot", "Equal@13"),
                                          ("argMax", "ReductionOperation.ArgMax", "ArgMax@13"),
                                          ("argMin", "ReductionOperation.ArgMin", "ArgMin@13"),
                                          ("gather", "IndexOperation.Gather", "Gather@13"),
                                          ("gatherElements", "IndexOperation.GatherElements", "GatherElements@13"),
                                          ("gatherNd", "IndexOperation.GatherNd", "GatherND@13")):
            with self.subTest(method=method):
                row = outgoing["ModelBuilder." + method]
                self.assertEqual(operation, row["same_export_form_as"])
                self.assertIn("ai.onnx::" + schema, row["schemas"])
                self.assertNotIn("Selection." + method, outgoing)

    def test_authored_reductions_share_existing_wire_forms_without_witnesses(self):
        outgoing = {row["symbol"]: row for row in catalog.make_catalog()["ownership"]["outgoing"]}
        for method, operation, schema, kind in (
                ("sum", "Operation.Sum", "ReduceSum@13", "direct"),
                ("mean", "ReductionOperation.Mean", "ReduceMean@18", "direct"),
                ("min", "ReductionOperation.Min", "ReduceMin@20", "direct"),
                ("max", "ReductionOperation.Max", "ReduceMax@20", "direct"),
                ("prod", "ReductionOperation.Prod", "ReduceProd@18", "direct"),
                ("logSumExp", "ReductionOperation.LogSumExp", "ReduceLogSumExp@28", "direct"),
                ("l1Norm", "ReductionOperation.L1Norm", "ReduceL1@18", "direct"),
                ("l2Norm", "ReductionOperation.L2Norm", "ReduceL2@18", "direct"),
                ("variance", "ReductionOps.variance", "Sub@14", "standard-decomposition"),
                ("standardDeviation", "ReductionOps.standardDeviation", "Sqrt@13", "standard-decomposition")):
            with self.subTest(method=method):
                row = outgoing["ModelBuilder." + method]
                self.assertEqual(operation, row["same_export_form_as"])
                self.assertEqual(("nn", "authoring", "reduction-order", kind),
                                 (row["native_module"], row["surface"], row["contract"], row["export_kind"]))
                self.assertIn("ai.onnx::" + schema, row["schemas"])
                self.assertNotIn("witness", row)
                self.assertNotIn("Reductions." + method, outgoing)

    def test_configuration_is_visible_without_counting_a_nonexistent_export_form(self):
        inventory = catalog.make_catalog()["ownership"]
        configuration = {row["symbol"]: row for row in inventory["configuration"]}
        outgoing = {row["symbol"]: row for row in inventory["outgoing"]}
        for key in ("Resize.sizes", "ResizeOptions.defaults", "ResizeGeometry.selectedAxes",
                    "Image.channelPackingShape", "CollectionAdjoints.packedSequenceType",
                    "ValueFeatureOps.checkZipScores", "ValueFeatureOps.labelType"):
            with self.subTest(key=key):
                self.assertIn(key, configuration)
                self.assertNotIn(key, outgoing)
                self.assertNotIn("export_profiles", configuration[key])
        self.assertIn("Resize.plan", outgoing)  # Its plan contains an actual output expression.
        self.assertIn("StructuredAdjoints.sequenceJacobianAt", outgoing)
        with self.assertRaisesRegex(ValueError, "configuration cannot declare an export form"):
            catalog.join_ownership(inventory_catalog(), add_ownership(),
                                   {"Tensor.add": {"symbol": "Tensor.add", "surface": "configuration"}})

    def test_every_structured_instruction_kind_has_an_explicit_export_form(self):
        outgoing = {entry["symbol"]: entry for entry in catalog.make_catalog()["ownership"]["outgoing"]}
        kinds = [entry for entry in outgoing.values() if entry.get("surface") == "value-operation"]
        self.assertEqual([], [entry["symbol"] for entry in kinds if entry["status"] == "unclassified"])
        for symbol, classification, schemas in (
                ("VALUE_PAD", "direct", ["ai.onnx::Pad@18", "ai.onnx::Pad@19"]),
                ("VALUE_CAST_LIKE", "standard-decomposition", ["ai.onnx::CastLike@15", "ai.onnx::Cast@28"]),
                ("MAP_UNPACK_GRADIENT", "custom-domain-only", [])):
            with self.subTest(symbol=symbol):
                entry = outgoing["StructuredGraph.ValueKind." + symbol]
                self.assertEqual((classification, schemas), (entry["export_kind"], entry["schemas"]))
                self.assertEqual("open", entry["export_profiles"]["standard"])
                self.assertNotIn("witness", entry)

    def test_native_index_variants_have_an_explicit_form_without_assuming_full_coverage(self):
        index = {row["symbol"]: row for row in catalog.make_catalog()["ownership"]["outgoing"]
                 if row["symbol"].startswith("IndexOperation.") and row.get("surface") == "operation"}
        self.assertEqual([], [name for name, row in index.items() if row["status"] == "unclassified"])
        for name in ("TupleWidth", "ReverseSequence", "OneHot"):
            with self.subTest(name=name):
                row = index["IndexOperation." + name]
                self.assertEqual("standard-decomposition", row["export_kind"])
                self.assertEqual("open", row["export_profiles"]["standard"])
                self.assertIn("witness", row)
        self.assertNotIn("witness", index["IndexOperation.DescriptorRange"])

    def test_ownership_join_rejects_unknown_and_duplicate_keys(self):
        for target, data, error in [
            ("incoming", {"schema": "ai.onnx::Add@99", "contract": "add"}, "unknown ownership schema"),
            ("incoming", {"schema": "ai.onnx::Add@14", "contract": "add"}, "duplicate ownership schema"),
            ("outgoing", {"symbol": "Tensor.add", "contract": "add"}, "duplicate native operation"),
            ("outgoing", {"symbol": "Tensor.mul", "authoring_aliases": ["Tensor.add"]}, "duplicate native operation"),
            ("outgoing", {"symbol": "bad", "contract": "add", "schemas": ["ai.onnx::Add@99"]},
             "unknown or duplicate bad schema"),
            ("contracts", {"id": "orphan"}, "unreferenced migration contract"),
            ("ir", {"key": "GraphProto.nonexistent", "contract": "add"}, "unknown ownership IR"),
        ]:
            with self.subTest(target=target, error=error):
                ownership = add_ownership()
                ownership[target].append(data)
                with self.assertRaisesRegex(ValueError, error):
                    catalog.join_ownership(inventory_catalog(), ownership)
        actual = inventory_catalog()
        actual["schemas"].append(actual["schemas"][0])
        with self.assertRaisesRegex(ValueError, "duplicate catalog schema"):
            catalog.join_ownership(actual, add_ownership())
        branch = {"id": "contract/exact-model", "expected": "specific configuration"}
        with self.assertRaisesRegex(ValueError, "duplicate .* branch"):
            catalog.join_ownership(inventory_catalog(), add_ownership([branch, branch]))

    def test_family_assignments_cannot_hide_unknown_or_ambiguous_keys(self):
        for field, groups, diagnostic in [
            ("schema_families", [{"domain": "", "operators": ["Unknown"], "contract": "add"}],
             "unknown ownership schema families"),
            ("schema_families", [{"domain": "", "operators": ["Add", "Add"], "contract": "add"}],
             "duplicate ownership schema family"),
            ("ir_families", [{"messages": ["UnknownProto"], "contract": "add"}], "unknown ownership IR family"),
            ("ir_families", [{"messages": ["GraphProto", "GraphProto"], "contract": "add"}],
             "duplicate ownership IR family"),
        ]:
            with self.subTest(field=field, diagnostic=diagnostic):
                with self.assertRaisesRegex(ValueError, diagnostic):
                    catalog.join_ownership(inventory_catalog(), {**add_ownership(), field: groups})

    def test_migration_facets_do_not_promote_import_to_native_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "corpus"
            root.mkdir()
            folder = write_fixture(root)
            manifest(root)
            report_path = Path(temporary) / "results.tsv"
            row = {"fixture": "node/test_small", "stage": "passed", "detail": "",
                   **dict.fromkeys(catalog.STAGES, "passed"),
                   "model_sha256": catalog.sha256(folder / "model.onnx"),
                   "corpus_sha256": catalog.sha256(root / "manifest.json")}
            results(report_path, [row], modern=True)
            inventory = catalog.join_ownership(inventory_catalog(), add_ownership([
                {"id": "contract/exact-fixture", "expected": "An exact version, node, and port combination",
                 "witnesses": [{"fixture": "node/test_small", "node": "graph/node[0]/Add", "opset": 14,
                                "ports": {"inputs": ["tensor(float)", "tensor(float)"], "outputs": ["tensor(float)"]}}]},
                {"id": "contract/mixed-types", "expected": "Directly observe a mixed input combination",
                 "witnesses": [{"fixture": "node/test_small", "ports": {"inputs": ["tensor(float)", "tensor(double)"]}}]},
                {"id": "contract/reject-invalid", "expected": "independent rejection test"},
                {"id": "contract/wrong-node", "expected": "an exact node",
                 "witnesses": [{"fixture": "node/test_small", "node": "graph/node[1]/Add"}]},
            ]))
            report = catalog.make_report(inventory, root, [("xla", report_path)])
            field_rows = {entry["field"]: entry for entry in report["ir_field_matrix"]}
            self.assertEqual({"model": ["node/test_small"], "fixture_data": []},
                             field_rows["NodeProto.op_type"]["passing_fixtures_with_field"])
            self.assertEqual({"model": [], "fixture_data": ["node/test_small"]},
                             field_rows["TensorProto.raw_data"]["passing_fixtures_with_field"])
            self.assertEqual("missing-test", field_rows["GraphProto.quantization_annotation"]["status"])
            matrix = {row["schema"]: row for row in report["matrix"]}
            latest = matrix["ai.onnx::Add@14"]
            facets = latest["migration"]["facets"]
            self.assertEqual("evidenced", facets["incoming_schema"]["status"])
            self.assertEqual("evidenced", facets["backend"]["status"])
            self.assertEqual("open", facets["native_construction"]["status"])
            self.assertEqual("open", facets["outgoing_native_operation"]["status"])
            self.assertEqual("open", facets["import_origin_export_profiles"]["standard"]["status"])
            self.assertEqual("open", matrix["ai.onnx::Add@13"]["migration"]["facets"]["backend"]["status"])
            branches = {branch["id"]: branch["status"] for branch in latest["branches"]}
            self.assertEqual({"contract/exact-fixture": "passing", "contract/reject-invalid": "missing-test",
                              "contract/wrong-node": "missing-test", "contract/mixed-types": "missing-test"}, branches)
            self.assertEqual({"opset": 14, "ports": {"inputs": ["tensor(float)", "tensor(float)"],
                                                   "outputs": ["tensor(float)"]}, "attributes": {}},
                             latest["evidence"][0]["wire_configuration"])
            self.assertFalse(latest["branch_coverage_complete"])
            provenance = report["results"][0]["provenance"]
            self.assertTrue(provenance["identity_matches"])
            self.assertEqual(["test_data_set_0"], provenance["available_datasets"])
            for key in ("measured_dataset", "oracle", "synaptik_revision", "export_profile"):
                self.assertIsNone(provenance[key])
            results(report_path, [dict(row, model_sha256="wrong")], modern=True)
            report = catalog.make_report(inventory, root, [("xla", report_path)])
            latest = next(r for r in report["matrix"] if r["schema"] == "ai.onnx::Add@14")
            self.assertEqual("open", latest["migration"]["facets"]["backend"]["status"])
            self.assertTrue(all(b["status"] == "missing-test" for b in latest["branches"]))
            self.assertNotIn("wire_configuration", latest["evidence"][0])

    def test_native_export_witness_comes_only_from_passing_independent_authoring_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_fixture(root)
            manifest(root)
            incoming = root / "xla.tsv"
            results(incoming, [], modern=True)
            ownership = add_ownership()
            ownership["outgoing"][0]["witness"] = "native-add"
            inventory = catalog.join_ownership(inventory_catalog(), ownership)
            junit = root / "TEST-native-add.xml"
            text = ('<testsuite name="NativeAdd" failures="{failures}" errors="0" skipped="0">'
                    '<testcase name="nativeAdd"/><system-out>onnx-native-evidence\tnative-add\t'
                    + "a" * 64 + "\t" + "b" * 64 + "\t" + "c" * 40 + "\t" + "d" * 64 + '\n</system-out></testsuite>')
            junit.write_text(text.format(failures=0))
            report = catalog.make_report(inventory, root, [("xla", incoming)], native_evidence_dir=root)
            self.assertEqual("a" * 64, report["native_export_evidence"][0]["model_sha256"])
            self.assertEqual("c" * 40, report["native_export_evidence"][0]["synaptik_revision"])
            self.assertTrue(report["native_export_evidence"][0]["oracle"].endswith("+bundle@sha256:" + "d" * 64))
            self.assertEqual(catalog.sha256(junit), report["native_export_evidence"][0]["report_sha256"])
            entry = report["ownership"]["outgoing"][0]
            self.assertEqual("evidenced", entry["native_construction"])
            self.assertEqual({"xla": "evidenced", "iree": "evidenced"}, entry["backend"])
            self.assertEqual("evidenced", entry["export_profiles"]["standard"])
            self.assertEqual("open", entry["export_profiles"]["custom-domain"])
            self.assertEqual("open", entry["status"])
            self.assertTrue(all(row["status"] == "missing-test" for row in report["matrix"]))
            junit.write_text(text.format(failures=1))
            with self.assertRaisesRegex(ValueError, "no passing native export witnesses"):
                catalog.make_report(inventory, root, [("xla", incoming)], native_evidence_dir=root)

    def test_early_history_evidence_is_not_native_construction_or_pinned_fixture_coverage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_fixture(root)
            manifest(root)
            incoming = root / "xla.tsv"
            results(incoming, [])
            inventory = inventory_catalog()
            inventory["ir_versions"] += [{"version": 1}, {"version": 2}]
            junit = root / "TEST-early.xml"
            line = "\t".join(("onnx-early-ir-evidence", "1", "a" * 64, "b" * 64, "c" * 64, "d" * 40))
            text = ('<testsuite name="Early" failures="{failures}" errors="0" skipped="0">'
                    '<testcase name="history"/><system-out>' + line + '\n</system-out></testsuite>')
            junit.write_text(text.format(failures=0))
            report = catalog.make_report(inventory, root, [("xla", incoming)], ir_evidence_dir=root)
            self.assertEqual([], report["native_export_evidence"])
            self.assertTrue(all(row["status"] == "missing-test" for row in report["matrix"]))
            row = next(row for row in report["ir_matrix"] if row["version"] == 1)
            self.assertEqual(("passing", "a" * 64, []), (row["status"], row["authored_witness"], row["fixtures"]))
            self.assertTrue(all(row["status"] == "missing-test" for row in report["ir_matrix"] if row["version"] == 2))
            self.assertEqual("b" * 64, report["early_ir_evidence"][0]["export_sha256"])
            junit.write_text(text.format(failures=1))
            with self.assertRaisesRegex(ValueError, "no passing early IR witnesses"):
                catalog.make_report(inventory, root, [("xla", incoming)], ir_evidence_dir=root)

    def test_only_anonymous_output_dimensions_may_be_refined(self):
        def model(output):
            x = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, ["B", 2])
            y = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, output)
            return helper.make_model(helper.make_graph([helper.make_node("Identity", ["x"], ["y"])],
                                                        "port-contract", [x], [y]))

        check_signature(model(["B", None]), model(["B", 2]))
        with self.assertRaisesRegex(ValueError, "Public names/order/types/shapes changed"):
            check_signature(model(["B", None]), model(["C", 2]))
        with self.assertRaisesRegex(ValueError, "Public names/order/types/shapes changed"):
            check_signature(model(["B", 2]), model(["B", None]))
        with self.assertRaisesRegex(ValueError, "Public names/order/types/shapes changed"):
            check_signature(model(["B", None]), model(["B", None, 2]))

    def test_historical_schema_uses_opset_not_latest(self):
        index = catalog.schema_index(inventory_catalog())
        self.assertEqual(7, catalog.resolve_schema(index, "", "Add", 12)["since"])
        self.assertEqual(13, catalog.resolve_schema(index, "ai.onnx", "Add", 13)["since"])
        self.assertEqual(14, catalog.resolve_schema(index, "", "Add", 28)["since"])
        self.assertIsNone(catalog.resolve_schema(index, "", "Add", 29))

    def test_pre_ir3_graph_uses_the_implicit_default_domain_opset(self):
        inventory = inventory_catalog()
        inventory["schemas"].append(schema("Add", 1, 5))
        for ir in (1, 2):
            model = model_with_node(opset=1)
            model.ir_version = ir
            del model.opset_import[:]
            evidence, _, errors = catalog.inspect_model(model, inventory)
            self.assertFalse(errors)
            self.assertEqual(["ai.onnx::Add@1"], [row["schema"] for row in evidence])

    def test_function_has_own_opset_and_nested_graph_inherits_it(self):
        nested = helper.make_graph([helper.make_node("Add", ["x", "y"], ["z"])], "body", [], [])
        node = helper.make_node("Add", ["x", "y"], ["z"], body=nested)
        function = helper.make_function("local", "F", ["x", "y"], ["z"], [node],
                                        opset_imports=[helper.make_opsetid("", 6)])
        model = model_with_node(opset=14)
        model.functions.append(function)
        evidence, _, errors = catalog.inspect_model(model, inventory_catalog())
        self.assertFalse(errors)
        self.assertEqual([14], [e["opset"] for e in evidence if e["path"].startswith("graph/")])
        function_nodes = [e for e in evidence if e["path"].startswith("function/")]
        self.assertEqual(2, len(function_nodes))
        self.assertTrue(all(e["schema"] == "ai.onnx::Add@6" for e in function_nodes))

    def test_initializer_types_follow_lexical_bindings(self):
        f32 = onnx.TensorProto.FLOAT
        outer = [helper.make_tensor("dense", onnx.TensorProto.INT64, [1], [1]),
                 helper.make_tensor("sparse", onnx.TensorProto.INT64, [1], [1]),
                 helper.make_tensor("capture", onnx.TensorProto.BOOL, [1], [True]),
                 helper.make_tensor("unknown", onnx.TensorProto.UINT8, [1], [1])]
        body = helper.make_graph(
            [helper.make_node("Identity", [name], [f"out_{name}"])
             for name in ("dense", "sparse", "capture", "unknown")],
            "body", [helper.make_empty_tensor_value_info("unknown")],
            [helper.make_empty_tensor_value_info(f"out_{name}")
             for name in ("dense", "sparse", "capture", "unknown")],
            initializer=[helper.make_tensor("dense", f32, [1], [1])],
            sparse_initializer=[helper.make_sparse_tensor(
                helper.make_tensor("sparse", onnx.TensorProto.INT16, [1], [1]),
                helper.make_tensor("indices", onnx.TensorProto.INT64, [1], [0]), [1])])
        graph = helper.make_graph(
            [helper.make_node("Identity", ["dense"], ["out"], body=body)], "parent", [],
            [helper.make_tensor_value_info("out", onnx.TensorProto.INT64, [1])], initializer=outer)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
        training = model.training_info.add()
        training.algorithm.CopyFrom(helper.make_graph(
            [helper.make_node("Identity", ["dense"], ["updated"])], "training", [],
            [helper.make_tensor_value_info("updated", onnx.TensorProto.INT64, [1])]))
        evidence, _, errors = catalog.inspect_model(model, inventory_catalog())
        self.assertFalse(errors)
        self.assertEqual([["tensor(int64)"], ["tensor(float)"], ["sparse_tensor(int16)"],
                          ["tensor(bool)"], [None], ["tensor(int64)"]],
                         [node["input_types"] for node in evidence])

    def test_shape_inference_only_supplies_missing_intermediate_types(self):
        f32 = onnx.TensorProto.FLOAT
        weights = numpy_helper.from_array(np.array([1], dtype=np.float32), name="weights")
        onnx.external_data_helper.set_external_data(weights, "unavailable.bin")
        weights.ClearField("raw_data")

        def branch(name):
            return helper.make_graph(
                [helper.make_node("Identity", ["a"], [f"{name}_mid"]),
                 helper.make_node("Identity", [f"{name}_mid"], [f"{name}_out"])],
                name, [], [helper.make_tensor_value_info(f"{name}_out", f32, [1])])

        explicit = helper.make_tensor_value_info("explicit", f32, ["N"])
        graph = helper.make_graph(
            [helper.make_node("Identity", ["weights"], ["a"]),
             helper.make_node("If", ["cond"], ["b"], then_branch=branch("then"), else_branch=branch("else")),
             helper.make_node("Identity", ["b"], ["explicit"]),
             helper.make_node("Identity", ["explicit"], ["out"])],
            "inference", [helper.make_tensor_value_info("cond", onnx.TensorProto.BOOL, [])],
            [helper.make_empty_tensor_value_info("out")], initializer=[weights],
            value_info=[helper.make_tensor_value_info("a", onnx.TensorProto.UNDEFINED, [1]), explicit])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)])
        before = model.SerializeToString(deterministic=True)
        inventory = inventory_catalog()
        inventory["schemas"].append(schema("If", 16, 18))
        evidence, features, errors = catalog.inspect_model(model, inventory)
        self.assertFalse(errors)
        nodes = {node["path"]: node for node in evidence}
        self.assertEqual(["tensor(float)"], nodes["graph/node[0]/Identity"]["input_types"])
        self.assertEqual(["tensor(float)"], nodes["graph/node[0]/Identity"]["output_types"])
        self.assertEqual(["tensor(float)"], nodes["graph/node[2]/Identity"]["input_types"])
        self.assertEqual([None], nodes["graph/node[3]/Identity"]["output_types"])
        for name in ("then", "else"):
            prefix = f"graph/node[1]/If/{name}_branch[0]"
            self.assertEqual(["tensor(float)"], nodes[f"{prefix}/node[1]/Identity"]["input_types"])
        signatures = next(feature["values"] for feature in features if feature["path"] == "graph")
        self.assertIn(catalog.proto_dict(explicit), signatures)
        self.assertEqual(before, model.SerializeToString(deterministic=True))

        with patch.object(onnx.shape_inference, "infer_shapes", side_effect=RuntimeError("unavailable")):
            evidence, _, errors = catalog.inspect_model(model, inventory)
        self.assertFalse(errors)
        self.assertEqual(["tensor(float)"], evidence[0]["input_types"])
        self.assertEqual([None], evidence[0]["output_types"])
        self.assertEqual(["tensor(float)"], evidence[-1]["input_types"])

    def test_missing_function_import_does_not_inherit_model_import(self):
        function = helper.make_function("local", "F", ["x", "y"], ["z"],
                                        [helper.make_node("Add", ["x", "y"], ["z"])],
                                        opset_imports=[])
        model = model_with_node()
        model.functions.append(function)
        _, _, errors = catalog.inspect_model(model, inventory_catalog())
        self.assertTrue(any("missing opset import" in error for error in errors))

    def test_legacy_pass_never_becomes_validated_support(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "corpus"
            root.mkdir()
            write_fixture(root)
            manifest(root)
            report_path = Path(temporary) / "legacy.tsv"
            results(report_path, [{"fixture": "node/test_small", "stage": "passed", "detail": ""}])
            report = catalog.make_report(inventory_catalog(), root, [("xla", report_path)])
            row = next(row for row in report["matrix"] if row["schema"] == "ai.onnx::Add@14")
            self.assertEqual("missing-test", row["status"])
            self.assertIn("legacy", report["results"][0]["reason"])

    def test_missing_malformed_and_absent_result_fixtures_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "corpus"
            bad = root / "node/test_bad"
            bad.mkdir(parents=True)
            (bad / "model.onnx").write_bytes(b"\xffmalformed")
            missing = {"fixture": "node/test_deleted", "kind": "node", "model": "node/test_deleted/model.onnx"}
            manifest(root, catalog.inventory(root) + [missing])
            report_path = Path(temporary) / "results.tsv"
            results(report_path, [{"fixture": "node/test_elsewhere", "stage": "passed", "detail": "historic"}])
            report = catalog.make_report(inventory_catalog(), root, [("xla", report_path)])
            fixtures = {fixture["fixture"]: fixture for fixture in report["fixtures"]}
            self.assertEqual({"node/test_bad", "node/test_deleted", "node/test_elsewhere"}, set(fixtures))
            self.assertTrue(all(f["errors"] for f in fixtures.values()))
            self.assertEqual(3, len(report["results"]))
            self.assertEqual("historic", report["results"][0]["source_row"]["detail"])
            totals = report["summary"]["backends"]["xla"]
            self.assertEqual({"missing-test": 3}, totals["fixture_statuses"])
            self.assertEqual({"not-run": 2, "passed": 1}, totals["terminal_stages"])
            self.assertEqual({}, totals["failed_stages"])

    def test_non_tensor_data_is_classified_from_public_signature(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "node/test_sequence"
            dataset = folder / "test_data_set_0"
            dataset.mkdir(parents=True)
            inp = helper.make_tensor_sequence_value_info("x", onnx.TensorProto.FLOAT, [1])
            out = helper.make_tensor_sequence_value_info("z", onnx.TensorProto.FLOAT, [1])
            model = helper.make_model(helper.make_graph([helper.make_node("Identity", ["x"], ["z"])],
                                                        "sequence", [inp], [out]),
                                      opset_imports=[helper.make_opsetid("", 16)])
            onnx.save(model, folder / "model.onnx")
            data = numpy_helper.from_list([np.array([1], dtype=np.float32)]).SerializeToString()
            (dataset / "input_0.pb").write_bytes(data)
            (dataset / "output_0.pb").write_bytes(data)
            fixture = catalog.inspect_fixture(root, catalog.inventory(root)[0], inventory_catalog())
            self.assertFalse(fixture["errors"])
            data_features = [feature for feature in fixture["features"] if feature["kind"] == "fixture_data_type"]
            self.assertEqual(["sequence_type", "sequence_type"], [feature["type"] for feature in data_features])
            self.assertEqual("seq(tensor(float))", data_features[0]["schema_type"])

    def test_full_stages_require_matching_model_and_corpus_identity(self):
        fixture = {"model_sha256": "model", "errors": []}
        row = {"stage": "passed", **{stage: "passed" for stage in catalog.STAGES}}
        self.assertEqual("missing-test", catalog.result_status(row, fixture, "corpus")[0])
        row.update({"model_sha256": "model", "corpus_sha256": "corpus"})
        self.assertEqual("passing", catalog.result_status(row, fixture, "corpus")[0])
        row["reference"] = "unsupported"
        self.assertEqual("missing-test", catalog.result_status(row, fixture, "corpus")[0])

    def test_historical_schema_rows_remain_untested_with_modern_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "corpus"
            root.mkdir()
            folder = write_fixture(root)
            manifest(root)
            report_path = Path(temporary) / "results.tsv"
            row = {"fixture": "node/test_small", "stage": "passed", "detail": "",
                   **{stage: "passed" for stage in catalog.STAGES},
                   "model_sha256": catalog.sha256(folder / "model.onnx"),
                   "corpus_sha256": catalog.sha256(root / "manifest.json")}
            results(report_path, [row], modern=True)
            report = catalog.make_report(inventory_catalog(), root, [("xla", report_path)])
            matrix = {row["schema"]: row for row in report["matrix"]}
            self.assertEqual(["node/test_small"], matrix["ai.onnx::Add@14"]["tested_fixtures"])
            self.assertEqual([], matrix["ai.onnx::Add@13"]["tested_fixtures"])
            self.assertEqual([(13, "missing-test"), (14, "passing")],
                             [(row["version"], row["status"]) for row in report["ir_matrix"]])
            self.assertEqual("passing", matrix["ai.onnx::Add@14"]["status"])
            self.assertEqual("missing-test", matrix["ai.onnx::Add@13"]["status"])
            self.assertEqual(5, len(matrix))
            self.assertFalse(matrix["ai.onnx::Add@14"]["branch_coverage_complete"])
            totals = report["summary"]["backends"]["xla"]
            self.assertEqual({"passing": 1}, totals["fixture_statuses"])
            self.assertEqual({"missing-test": 4, "passing": 1}, totals["matrix_statuses"])

    def test_overlay_replaces_an_exact_fixture_without_counting_it_twice(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "corpus"
            folder = write_fixture(root)
            manifest(root)
            base, targeted = (Path(temporary) / name for name in ("base.tsv", "targeted.tsv"))
            passing = {"fixture": "node/test_small", "stage": "passed", "detail": "",
                       **{stage: "passed" for stage in catalog.STAGES},
                       "model_sha256": catalog.sha256(folder / "model.onnx"),
                       "corpus_sha256": catalog.sha256(root / "manifest.json")}
            results(base, [dict(passing, stage="native", native="failed")], modern=True)
            results(targeted, [passing], modern=True)
            report = catalog.make_report(inventory_catalog(), root, [("iree", base)], [("iree", targeted)])
            [observed] = report["results"]
            self.assertEqual(["node/test_small"],
                             next(r for r in report["matrix"] if r["schema"] == "ai.onnx::Add@14")["tested_fixtures"])
            self.assertEqual("passing", observed["status"])
            self.assertEqual(str(targeted), observed["source_report"])
            self.assertEqual([str(base)], observed["supersedes_reports"])
            self.assertEqual({"passed": 1}, report["summary"]["backends"]["iree"]["terminal_stages"])
            results(targeted, [dict(passing, corpus_sha256="different")], modern=True)
            with self.assertRaisesRegex(ValueError, "mismatched overlay evidence"):
                catalog.make_report(inventory_catalog(), root, [("iree", base)], [("iree", targeted)])

    def test_light_sources_are_aliases_only_when_the_model_matches(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "corpus"
            real = write_fixture(root, "real/test_small")
            url = "onnx/backend/test/data/light/light_small.onnx"
            (real / "data.json").write_text(json.dumps({"url": url}))
            light = root / "light/light_small.onnx"
            light.parent.mkdir()
            light.write_bytes((real / "model.onnx").read_bytes())
            path = Path(temporary) / "empty.tsv"
            results(path, [])
            manifest(root)
            report = catalog.make_report(inventory_catalog(), root, [("iree", path)])
            entries = {r["fixture"]: r for r in report["results"]}
            self.assertEqual("real/test_small", entries["light/light_small"]["alias_of"])
            self.assertEqual({"alias": 1, "missing-test": 1}, report["summary"]["backends"]["iree"]["fixture_statuses"])
            changed = model_with_node()
            changed.doc_string = "Different bytes in ONNX Light"
            onnx.save(changed, light)
            manifest(root)
            report = catalog.make_report(inventory_catalog(), root, [("iree", path)])
            self.assertEqual({"missing-test": 2}, report["summary"]["backends"]["iree"]["fixture_statuses"])

    def test_variadic_branches_include_all_named_actual_ports(self):
        float_type, int_type = "tensor(float)", "tensor(int64)"
        string_type, bool_type = "tensor(string)", "tensor(bool)"
        variadic = {"types": [float_type, int_type, string_type, bool_type],
                    "option": "Variadic", "min_arity": 1}
        item = {"inputs": [{"types": [float_type], "option": "Single"}, variadic],
                "outputs": [variadic], "attributes": {}}
        node = {"inputs": ["fixed", "first", "", "later"], "outputs": ["first", "later"],
                "input_types": [float_type, bool_type, float_type, int_type],
                "output_types": [bool_type, string_type], "attributes": {}}
        seen = {branch["id"] for branch in catalog.branch_expectations(item)
                if branch["dimension"] == "type" and catalog.branch_observed(branch, item, node)}
        self.assertEqual({f"inputs/0/type/{float_type}", f"inputs/1/type/{bool_type}", f"inputs/1/type/{int_type}",
                          f"outputs/0/type/{bool_type}", f"outputs/0/type/{string_type}"}, seen)

    def test_type_counts_and_audit_only_credit_exact_passing_fixtures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "corpus"
            folder = write_fixture(root)
            manifest(root)
            inventory = inventory_catalog()
            item = inventory["schemas"][3]
            item["inputs"] = [{"types": ["tensor(float)", "tensor(double)"], "option": "Single"}]
            item["branches"] = catalog.branch_expectations(item)
            xla, iree = (Path(temporary) / f"{name}.tsv" for name in ("xla", "iree"))
            passing = {"fixture": "node/test_small", "stage": "passed", "detail": "",
                       **{stage: "passed" for stage in catalog.STAGES},
                       "model_sha256": catalog.sha256(folder / "model.onnx"),
                       "corpus_sha256": catalog.sha256(root / "manifest.json")}
            results(xla, [passing], modern=True)
            results(iree, [dict(passing, model_sha256="different")], modern=True)
            report = catalog.make_report(inventory, root, [("xla", xla), ("iree", iree)])
            summary = report["summary"]["backends"]
            self.assertEqual({"passing": 1, "missing-test": 1}, summary["xla"]["type_branch_statuses"])
            self.assertEqual({"passing": 0, "missing-test": 2}, summary["iree"]["type_branch_statuses"])
            self.assertEqual(2, summary["xla"]["untested_branches"])

            audit = Path(temporary) / "audits" / "types.tsv"
            catalog._write_type_audit(audit, report)
            with audit.open(newline="") as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual([
                ("ai.onnx::Add@14", "iree", "inputs/0", "tensor(float)", "missing-test", []),
                ("ai.onnx::Add@14", "iree", "inputs/0", "tensor(double)", "missing-test", []),
                ("ai.onnx::Add@14", "xla", "inputs/0", "tensor(float)", "passing", ["node/test_small"]),
                ("ai.onnx::Add@14", "xla", "inputs/0", "tensor(double)", "missing-test", []),
            ], [(row["schema"], row["backend"], row["port"], row["type"], row["status"],
                 json.loads(row["fixtures"])) for row in rows])

    def test_unknown_attribute_values_and_shapes_remain_missing(self):
        item = {"inputs": [{"types": ["tensor(float)"], "option": "Optional"}], "outputs": [],
                "attributes": {"axis": {"required": False}}}
        branches = catalog.branch_expectations(item)
        node = {"inputs": ["x"], "outputs": [], "input_types": ["tensor(float)"],
                "output_types": [], "attributes": {"axis": {"i": "1"}}}
        self.assertTrue(catalog.branch_observed(branches[0], item, node))
        for branch in branches:
            if branch["dimension"] in ("attribute_values", "shape_and_values"):
                self.assertFalse(catalog.branch_observed(branch, item, node))

    def test_existing_corpus_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sentinel = root / "sentinel"
            sentinel.write_text("untouched")
            with self.assertRaisesRegex(ValueError, "overwrite"):
                catalog.acquire_corpus(root)
            self.assertEqual("untouched", sentinel.read_text())


if __name__ == "__main__":
    unittest.main()
