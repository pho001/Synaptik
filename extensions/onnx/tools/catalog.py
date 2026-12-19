#!/usr/bin/env python3
"""Pinned ONNX corpus, exhaustive schema inventory, and evidence-only parity reports."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from collections import Counter, defaultdict
import xml.etree.ElementTree as ET
from pathlib import Path

import onnx
from google.protobuf.json_format import MessageToDict

from descriptor_fixtures import write_descriptor_fixtures
from reference import TOLERANCE_POLICY as TOLERANCE, fixture_input_ports
from value_fixtures import write_value_fixtures

VERSION = "1.23.2"
COMMIT = "e1ac8e74b620bbdc7ba07f0440806bd93f651a28"
SOURCE_URL = f"https://github.com/onnx/onnx/tree/{COMMIT}"
ARCHIVE_URL = f"https://codeload.github.com/onnx/onnx/tar.gz/{COMMIT}"
STAGES = ("fixture_load", "import", "artifact", "native", "export", "checker",
          "reference", "reimport", "roundtrip")
OWNERSHIP_PATH = Path(__file__).with_name("native_ownership.json")
NATIVE_API_PATH = Path(__file__).resolve().parents[3] / "api" / "public-api.txt"
BACKENDS = ("xla", "iree")
EXPORT_PROFILES = ("standard", "custom-domain", "standard-inference-only",
                   "custom-domain-inference-only")
# These entry points produce constituent expressions or host results, not a wire form.
AUTHORING_ONLY_EXPORT_KINDS = {"authoring-composition", "host-construction"}
EXPORT_KINDS = {"direct", "standard-decomposition", "missing-writer", "custom-domain-only",
                "not-expressible", *AUTHORING_ONLY_EXPORT_KINDS}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=True)
        stream.write("\n")


def pinned():
    if onnx.__version__ != VERSION:
        raise ValueError(f"requires onnx=={VERSION}; installed {onnx.__version__}")


def source_identity():
    return {"project": "onnx/onnx", "version": VERSION, "commit": COMMIT,
            "url": SOURCE_URL, "license": "Apache-2.0",
            "distribution": {name: importlib.metadata.version(name) for name in
                             ("onnx", "numpy", "protobuf", "typing_extensions", "ml_dtypes")}}


def domain_name(domain):
    return "" if domain == "ai.onnx" else domain


def schema_key(domain, name, since):
    return f"{domain or 'ai.onnx'}::{name}@{since}"


def proto_dict(proto):
    return MessageToDict(proto, preserving_proto_field_name=True)


def type_metadata(descriptor, seen=None):
    """Expose the published protobuf type schema, including non-tensor types."""
    seen = set() if seen is None else seen
    if descriptor.full_name in seen:
        return {"reference": descriptor.full_name}
    seen = seen | {descriptor.full_name}
    fields = []
    for field in descriptor.fields:
        item = {"name": field.name, "number": field.number,
                "wire_type": field.type, "repeated": field.is_repeated,
                "oneof": field.containing_oneof.name if field.containing_oneof else None}
        if field.enum_type:
            item["enum"] = {v.name: v.number for v in field.enum_type.values}
        if field.message_type:
            item["message"] = type_metadata(field.message_type, seen)
        fields.append(item)
    return {"name": descriptor.full_name, "fields": fields}


def formal_parameter(param):
    return {"name": param.name, "type": param.type_str,
            "types": sorted(param.types), "option": str(param.option).split(".")[-1],
            "min_arity": param.min_arity, "homogeneous": param.is_homogeneous,
            "differentiation": str(param.differentiation_category),
            "description": param.description}


def branch_expectations(schema):
    branches = []
    for direction in ("inputs", "outputs"):
        for index, param in enumerate(schema[direction]):
            for typ in param["types"]:
                branches.append({"id": f"{direction}/{index}/type/{typ}", "dimension": "type",
                                 "expected": typ, "status": "missing-test"})
            if param["option"] != "Single":
                for value in ("omitted", "present") if param["option"] == "Optional" else ("minimum", "additional"):
                    branches.append({"id": f"{direction}/{index}/arity/{value}",
                                     "dimension": "arity", "expected": value, "status": "missing-test"})
    for name, attr in schema["attributes"].items():
        for value in ("present",) if attr["required"] else ("omitted", "present"):
            branches.append({"id": f"attribute/{name}/{value}", "dimension": "attribute_presence",
                             "expected": value, "status": "missing-test"})
        branches.append({"id": f"attribute/{name}/values", "dimension": "attribute_values",
                         "expected": "all documented value/range/interaction branches (not inferred)",
                         "status": "missing-test"})
    branches.append({"id": "shape-and-value-configurations", "dimension": "shape_and_values",
                     "expected": "documented shape, value, and cross-parameter branches",
                     "status": "missing-test"})
    return branches


def unique_index(rows, key, label):
    result = {}
    for row in rows:
        value = key(row)
        if value in result:
            raise ValueError(f"duplicate {label} key: {value}")
        result[value] = row
    return result


def ir_fields():
    def visit(descriptor, prefix):
        for field in descriptor.fields:
            yield f"{prefix}.{field.name}", {"number": field.number, "type": field.type,
                                             "repeated": field.is_repeated, "required": field.is_required,
                                             "has_presence": field.has_presence}
        for child in descriptor.nested_types:
            yield from visit(child, f"{prefix}.{child.name}")

    descriptors = onnx.onnx_ml_pb2.DESCRIPTOR.message_types_by_name.values()
    value_descriptors = (getattr(onnx, name).DESCRIPTOR for name in ("SequenceProto", "MapProto", "OptionalProto"))
    return dict(field for d in (*descriptors, *value_descriptors) for field in visit(d, d.name))


def native_surface(path):
    """Discover native operation variants and authoring entry points, independent of ONNX."""
    namespace = "io.github.pho001.synaptik."
    entries = [line.split(maxsplit=2)[1:] for line in path.read_text(encoding="utf-8").splitlines()
               if line.startswith(("APPLICATION TYPE ", "APPLICATION ENUM ", "APPLICATION METHOD "))]
    types = dict(declaration.split(maxsplit=1) for kind, declaration in entries if kind == "TYPE")
    families = ("tensor.operation.Operation", "graph.ir.GraphOperation", "artifact.StructuredGraph.Step",
                "artifact.StatefulTraining.Phase", "training.optimizer.Optimizer")
    pending = [namespace + name for name in families]
    variants = set()
    while pending:
        symbol = pending.pop()
        if symbol in variants:
            continue
        _, marker, permits = types[symbol].partition(" permits ")
        if marker:
            pending.extend(permits.split(","))
        else:
            variants.add(symbol)

    configuration_types = {
        "boolean", "int[]", "void",
        namespace + "artifact.ValueType",
        namespace + "tensor.shape.Dimension", namespace + "tensor.shape.Shape",
        namespace + "image.Resize.Target", namespace + "image.ResizeGeometry.Plan",
        namespace + "image.ResizeOptions",
    }
    selected = {}
    for kind, declaration in entries:
        if kind == "METHOD":
            # Generic wildcards and type bounds can contain spaces; modifiers start after the return type.
            signature, flags = re.split(r" (?=(?:abstract|default|final|native|public|protected|static|synchronized)\b)",
                                        declaration, maxsplit=1)
        else:
            signature, flags = declaration.split(maxsplit=1)
        owner, _, remainder = signature.partition("#")
        if not owner.startswith(namespace):
            continue
        qualified = owner.removeprefix(namespace)
        module, _, path_name = qualified.partition(".")
        name = re.sub(r"^(?:[a-z]\w*\.)+", "", qualified)
        if kind == "TYPE" and owner in variants:
            key, surface = name, "operation"
        elif kind == "ENUM" and path_name in {"StructuredGraph.Kind", "StructuredGraph.ValueKind"}:
            key, surface = name + "." + remainder.split(":", 1)[0], "value-operation"
        elif kind == "METHOD":
            member, returns = remainder.split("):", 1)
            method = re.split(r"[<(]", member, maxsplit=1)[0]
            transition = (path_name in {"capture.StateCapture", "StatefulTraining.Builder"}
                          or path_name == "ModelProgram" and method == "withStatefulTraining")
            authoring = ("static" in flags.split()
                         and (module in {"signal", "image", "ml"} or name.endswith(("Ops", "Adjoints"))
                              or name in {"Autograd", "RuntimeAutograd", "StructuredRandom", "ConfiguredRecurrentScan", "If", "While", "Scan"})
                         or module == "tensor" and name == "Tensor" and returns == namespace + "tensor.Tensor"
                         or module == "tensor" and path_name == "ops.RuntimeSliceWindow"
                         or module == "nn" and path_name.startswith("layers.")
                         and returns == namespace + "nn.model.Model"
                         or qualified == "nn.model.ModelBuilder" and method in {
                             "rnn", "gru", "lstm", "linear", "embedding", "conv1d", "conv2d", "conv3d", "convTranspose",
                             "maxPool1d", "maxPool2d", "maxPool3d", "averagePool1d", "averagePool2d", "averagePool3d",
                             "globalAveragePool1d", "globalAveragePool2d", "globalAveragePool3d",
                             "globalMaxPool1d", "globalMaxPool2d", "globalMaxPool3d",
                             "layerNorm", "rmsNorm", "batchNorm", "groupNorm", "instanceNorm", "dropout",
                             "identity", "relu", "tanh", "sigmoid", "gelu", "geluTanhApproximation", "silu", "leakyRelu", "elu",
                             "softplus", "softmax", "logSoftmax", "sum", "mean", "min", "max", "prod",
                             "logSumExp", "variance", "standardDeviation", "l1Norm", "l2Norm",
                             "squeeze", "expandDims", "permute", "reshape", "expand", "flatten", "tile", "sliceAxis", "pad", "cast",
                             "zerosLike", "onesLike", "full", "iota", "select", "oneHot", "argMax", "argMin",
                             "gather", "gatherElements", "gatherNd", "topKValues", "topKIndices"}
                         or qualified == "nn.model.ModelBuilder" and method == "then"
                         and member.startswith("then(java.util.function.UnaryOperator<"))
            if method in {"values", "valueOf"} or not (transition or authoring):
                continue
            key, surface = name + "." + method, "state-transition" if transition else "authoring"
            if not transition and (returns in configuration_types or returns.startswith(namespace + "artifact.ValueType.")):
                surface = "configuration"
        else:
            continue
        entry = selected.setdefault(key, {"symbol": key, "native_module": module,
                                          "surface": surface, "declarations": []})
        if module != entry["native_module"]:
            raise ValueError(f"ambiguous native surface symbol: {key}")
        if entry["surface"] == "configuration" and surface != "configuration":
            entry["surface"] = surface  # At least one overload emits a graph value.
        entry["declarations"].append(signature)
    return selected


def join_ownership(catalog, ownership, native_declarations=None):
    """Join exact historical keys; unmapped inventory is explicitly open."""
    source = {"version": VERSION, "commit": COMMIT}
    if ownership["source"] != source or any(catalog["source"].get(k) != v for k, v in source.items()):
        raise ValueError("ownership and catalog must identify the pinned ONNX source")
    schemas = unique_index(catalog["schemas"], lambda s: s["id"], "catalog schema")
    bindings = unique_index(ownership["incoming"], lambda s: s["schema"], "ownership schema")
    contracts = unique_index(ownership["contracts"], lambda c: c["id"], "migration contract")
    native_rows = []
    for configured in ownership["outgoing"]:
        canonical = dict(configured)
        aliases = canonical.pop("authoring_aliases", ())
        native_rows.append(canonical)
        for symbol in aliases:
            alias = {**canonical, "symbol": symbol, "same_export_form_as": canonical["symbol"]}
            # A shared lowering classifies a writer; it does not prove that an alias authored the witness.
            alias.pop("witness", None)
            native_rows.append(alias)
    native = unique_index(native_rows, lambda n: n["symbol"], "native operation")
    family_rows = [{"key": (domain_name(group["domain"]), name), "contract": group["contract"]}
                   for group in ownership.get("schema_families", ()) for name in group["operators"]]
    families = unique_index(family_rows, lambda row: row["key"], "ownership schema family")
    known_families = {(domain_name(s["domain"]), s["name"]) for s in schemas.values()}
    if unknown := families.keys() - known_families:
        raise ValueError(f"unknown ownership schema families: {sorted(unknown)}")
    fields = unique_index(ownership["ir"], lambda f: f["key"], "ownership IR")
    proto_fields = ir_fields()
    versions = unique_index(catalog["ir_versions"], lambda v: v["version"], "IR version")
    valid_ir = proto_fields.keys() | {f"IR@{v}" for v in versions}
    ir_groups = {}
    for group in ownership.get("ir_families", ()):
        for prefix in group["messages"]:
            matched = {key for key in valid_ir if key.startswith(prefix + ".")}
            if not matched:
                raise ValueError(f"unknown ownership IR family: {prefix}")
            for key in matched:
                if key in ir_groups:
                    raise ValueError(f"duplicate ownership IR family key: {key}")
                ir_groups[key] = group
    for label, unknown in (("ownership schema", bindings.keys() - schemas.keys()),
                           ("ownership IR", fields.keys() - valid_ir)):
        if unknown:
            raise ValueError(f"unknown {label} keys: {', '.join(sorted(unknown))}")
    referenced = set()

    def use_contract(row):
        ident = row["contract"]
        if ident not in contracts:
            raise ValueError(f"unknown migration contract key: {ident}")
        referenced.add(ident)
        return ident

    incoming = []
    for key, schema in schemas.items():
        if key != schema_key(domain_name(schema["domain"]), schema["name"], schema["since"]):
            raise ValueError(f"inconsistent catalog schema key: {key}")
        binding = bindings.get(key)
        branches = unique_index(schema["branches"], lambda b: b["id"], f"{key} branch")
        family = families.get((domain_name(schema["domain"]), schema["name"]))
        family_contract = use_contract(family) if family is not None else None
        contract = use_contract(binding) if binding else family_contract
        for item in (binding or {}).get("expectations", []):
            branch_id = item["id"]
            if branch_id in branches:
                raise ValueError(f"duplicate {key} branch key: {branch_id}")
            if not branch_id.startswith("contract/"):
                raise ValueError(f"unknown {key} branch key: {branch_id}")
            if "contract" in item:
                use_contract(item)
            for witness in item.get("witnesses", []):
                unknown = witness.get("attributes", {}).keys() - schema["attributes"].keys()
                if unknown:
                    raise ValueError(f"unknown {key}/{branch_id} witness attributes: {sorted(unknown)}")
                ports = witness.get("ports", {})
                if not isinstance(ports, dict):
                    raise ValueError(f"invalid {key}/{branch_id} witness port types")
                for direction, expected in ports.items():
                    if (direction not in ("inputs", "outputs") or not isinstance(expected, list)
                            or any(slot is not None and (not isinstance(slot, str) or slot == "?") for slot in expected)):
                        raise ValueError(f"invalid {key}/{branch_id} witness port types: {direction}")
                if "opset" in witness and (type(witness["opset"]) is not int
                                          or not schema["since"] <= witness["opset"] <= schema["until"]):
                    raise ValueError(f"invalid {key}/{branch_id} witness opset")
            branches[branch_id] = {**item, "dimension": "explicit_configuration",
                                   "status": "missing-test"}
        incoming.append({**schema, "branches": list(branches.values()),
                         "migration": {"contract": contract, "status": "open" if contract else "unmapped"}})

    outgoing = []
    configuration = []
    if native_declarations is not None:
        for symbol in native:
            # A named composition refers to two or more authoring entry points.
            if unknown := set(symbol.split(" → ")) - native_declarations.keys():
                raise ValueError(f"unknown native operation declarations for {symbol}: {sorted(unknown)}")
            if metadata_only := {part for part in symbol.split(" → ")
                                 if native_declarations[part].get("surface") == "configuration"}:
                raise ValueError(f"configuration cannot declare an export form for {symbol}: {sorted(metadata_only)}")
    for entry in native.values():
        use_contract(entry)
        unknown = set(entry["schemas"]) - schemas.keys()
        if unknown or len(set(entry["schemas"])) != len(entry["schemas"]):
            raise ValueError(f"unknown or duplicate {entry['symbol']} schema keys: {entry['schemas']}")
        if entry["export_kind"] not in EXPORT_KINDS:
            raise ValueError(f"unknown export kind for {entry['symbol']}: {entry['export_kind']}")
        if entry["export_kind"] in AUTHORING_ONLY_EXPORT_KINDS and (entry["schemas"] or not entry.get("scope")):
            raise ValueError(f"standalone schemas or missing scope for {entry['symbol']}")
        if entry["export_kind"] in {"custom-domain-only", "not-expressible"} and not entry.get("observable"):
            raise ValueError(f"missing observable restriction for {entry['symbol']}")
        outgoing.append({**entry, "status": "open", "native_construction": "open",
                         "backend": dict.fromkeys(BACKENDS, "open"),
                         "export_profiles": dict.fromkeys(EXPORT_PROFILES, "open")})
    if native_declarations is not None:
        explicit = {entry["symbol"]: entry for entry in outgoing}
        for symbol, declaration in sorted(native_declarations.items()):
            if symbol in explicit:
                explicit[symbol].update(declaration)
                continue
            if declaration.get("surface") == "configuration":
                configuration.append(declaration)
                continue
            outgoing.append({**declaration, "contract": None, "schemas": [], "status": "unclassified",
                             "export_kind": "unclassified", "native_construction": "open",
                             "backend": dict.fromkeys(BACKENDS, "open"),
                             "export_profiles": dict.fromkeys(EXPORT_PROFILES, "open")})

    ir = {}
    for key in sorted(valid_ir):
        group = ir_groups.get(key)
        family_contract = use_contract(group) if group is not None else None
        contract = use_contract(fields[key]) if key in fields else family_contract
        ir[key] = {**proto_fields.get(key, {}), "contract": contract,
                   "status": "open" if contract else "unmapped"}
    if unreferenced := contracts.keys() - referenced:
        raise ValueError(f"unreferenced migration contract keys: {', '.join(sorted(unreferenced))}")
    return {**catalog, "schemas": incoming,
            "ownership": {"source": source, "contracts": contracts, "outgoing": outgoing, "ir": ir,
                          "configuration": configuration,
                          "status": "open",
                          "unmapped_schemas": sum(s["migration"]["status"] == "unmapped" for s in incoming),
                          "unmapped_ir": sum(f["status"] == "unmapped" for f in ir.values()),
                          "unclassified_outgoing": sum(n["status"] == "unclassified" for n in outgoing),
                          "native_surface_sha256": sha256(NATIVE_API_PATH) if native_declarations is not None else None,
                          "interpretation": "Migration assignments and candidate export forms, not support or parity claims."}}


def make_catalog():
    pinned()
    versions = onnx.defs.C.schema_version_map()
    schemas = sorted(onnx.defs.get_all_schemas_with_history(),
                     key=lambda s: (s.domain, s.name, s.since_version))
    histories = defaultdict(list)
    for schema in schemas:
        histories[(schema.domain, schema.name)].append(schema.since_version)
    result = []
    for schema in schemas:
        history = histories[(schema.domain, schema.name)]
        index = history.index(schema.since_version)
        until = history[index + 1] - 1 if index + 1 < len(history) else versions[schema.domain][1]
        attrs = {}
        for name, attr in sorted(schema.attributes.items()):
            default = attr.default_value
            attrs[name] = {"type": str(attr.type), "required": attr.required,
                           "description": attr.description,
                           "default": proto_dict(default) if default.ByteSize() else None}
        functions = []
        for opset in sorted(schema.function_opset_versions):
            body = onnx.FunctionProto()
            body.ParseFromString(schema.get_function_with_opset_version(opset))
            functions.append({"opset": opset, "body": proto_dict(body)})
        item = {"id": schema_key(schema.domain, schema.name, schema.since_version),
                "domain": schema.domain, "name": schema.name, "since": schema.since_version,
                "until": until, "deprecated": schema.deprecated,
                "support_level": str(schema.support_level), "documentation": schema.doc,
                "arity": {"min_input": schema.min_input, "max_input": schema.max_input,
                          "min_output": schema.min_output, "max_output": schema.max_output},
                "inputs": [formal_parameter(p) for p in schema.inputs],
                "outputs": [formal_parameter(p) for p in schema.outputs],
                "attributes": attrs,
                "type_constraints": [{"parameter": p.type_param_str,
                                      "allowed_types": sorted(p.allowed_type_strs),
                                      "description": p.description} for p in schema.type_constraints],
                "shape_inference": schema.has_type_and_shape_inference_function,
                "data_propagation": schema.has_data_propagation_function,
                "determinism": str(schema.node_determinism), "functions": functions,
                "has_function": schema.has_function,
                "context_dependent_function": schema.has_context_dependent_function,
                "context_dependent_function_opsets": sorted(schema.context_dependent_function_opset_versions),
                "all_function_opsets": sorted(schema.all_function_opset_versions),
                "backend_requirements": {"status": "unverified", "requirements": [],
                                         "reason": "native Synaptik capabilities require independent evidence"},
                "status": "missing-test"}
        item["branches"] = branch_expectations(item)
        result.append(item)
    ir_names = {v.number: v.name for v in onnx.onnx_ml_pb2.DESCRIPTOR.enum_types_by_name["Version"].values}
    inventory = {"format_version": 1, "source": source_identity(), "tolerance": TOLERANCE,
            "version_matrix": {"ir_target": onnx.IR_VERSION, "domains": {
                d: {"minimum": first, "target": last,
                    "minimum_ir_from_onnx_version_table": {
                        str(opset): onnx.helper.OP_SET_ID_VERSION_MAP.get((d or "ai.onnx", opset))
                        for opset in range(first, last + 1)}}
                for d, (first, last) in sorted(versions.items())}},
            "ir_versions": [{"version": v, "published_name": ir_names[v],
                             "status": "missing-test"} for v in range(1, onnx.IR_VERSION + 1)],
            "type_schema": {name: type_metadata(getattr(onnx, name).DESCRIPTOR) for name in
                            ("TypeProto", "TensorProto", "SparseTensorProto", "SequenceProto", "MapProto", "OptionalProto")},
            "schemas": result, "schema_count": len(result),
            "interpretation": "Inventory and tested-configuration evidence, not an implementation/support declaration."}
    return join_ownership(inventory, json.loads(OWNERSHIP_PATH.read_text(encoding="utf-8")),
                          native_surface(NATIVE_API_PATH))


def copy_data(source, output):
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if not path.is_file() or path.suffix in (".py", ".pyc") or "__pycache__" in relative.parts:
            continue
        if path.is_symlink():
            raise ValueError(f"refusing fixture symlink: {path}")
        target = output / relative
        if target.exists():
            if sha256(target) != sha256(path):
                raise ValueError(f"conflicting fixture bytes: {relative}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)


def serialize_value(value, info):
    from onnx import numpy_helper
    if hasattr(value, "SerializeToString"):
        return value.SerializeToString(deterministic=True)
    kind = info.type.WhichOneof("value")
    converters = {"tensor_type": numpy_helper.from_array, "sequence_type": numpy_helper.from_list,
                  "map_type": numpy_helper.from_dict, "optional_type": numpy_helper.from_optional}
    if kind not in converters:
        raise ValueError(f"cannot serialize fixture type {kind}")
    return converters[kind](value, name=info.name).SerializeToString(deterministic=True)


def generate_nodes(output):
    from onnx.backend.test.loader import load_node_model_tests
    cases = sorted(load_node_model_tests(), key=lambda c: c.name)
    for case in cases:
        folder = output / "node" / case.name
        if folder.exists():
            continue
        folder.mkdir(parents=True)
        if case.model is None or case.data_sets is None:
            raise ValueError(f"upstream node case has no local data: {case.name}")
        (folder / "model.onnx").write_bytes(case.model.SerializeToString(deterministic=True))
        for i, (inputs, outputs) in enumerate(case.data_sets):
            dataset = folder / f"test_data_set_{i}"
            dataset.mkdir()
            for direction, values, infos in (("input", inputs, case.model.graph.input),
                                              ("output", outputs, case.model.graph.output)):
                if len(values) != len(infos):
                    raise ValueError(f"dataset arity mismatch: {case.name}/{direction}")
                for j, (value, info) in enumerate(zip(values, infos)):
                    (dataset / f"{direction}_{j}.pb").write_bytes(serialize_value(value, info))
    return len(cases)


def stabilize_inverse_dft_references(root):
    """Keep the upstream inputs, but round the inverse transform only at the output."""
    from onnx import numpy_helper
    from onnx.reference import ReferenceEvaluator

    replaced = {}
    for name in ("test_dft_inverse", "test_dft_inverse_opset19"):
        folder = root / "node" / name
        if not (folder / "model.onnx").is_file():
            continue
        model = onnx.load(folder / "model.onnx", load_external_data=False)
        evaluator = ReferenceEvaluator(model)
        signal = model.graph.input[0].name
        for dataset in sorted(folder.glob("test_data_set_*")):
            inputs = {info.name: numpy_helper.to_array(onnx.TensorProto.FromString(
                (dataset / f"input_{i}.pb").read_bytes()))
                for i, info in enumerate(model.graph.input)}
            dtype = inputs[signal].dtype
            # The pinned fixture generator accumulates in complex64. Near
            # cancellation the expected lane then varies with the host FFT kernel.
            inputs[signal] = inputs[signal].astype("float64")
            [expected] = evaluator.run(None, inputs)
            path = dataset / "output_0.pb"
            replaced[path.relative_to(root).as_posix()] = sha256(path)
            path.write_bytes(serialize_value(expected.astype(dtype), model.graph.output[0]))
    return replaced


def materialize_light(root):
    """Use upstream deterministic inputs and STORED expected outputs only."""
    import numpy as np
    from onnx import numpy_helper
    materialized = []
    for descriptor in sorted((root / "real").glob("*/data.json")):
        metadata = json.loads(descriptor.read_text())
        url = metadata.get("url", "")
        prefix = "onnx/backend/test/data/"
        if not url.startswith(prefix + "light/"):
            continue
        source = root / url[len(prefix):]
        if not source.is_file():
            continue
        model = onnx.load(source, load_external_data=False)
        outputs = [source.with_name(f"{source.stem}_output_{i}.pb")
                   for i in range(len(model.graph.output))]
        if not all(path.is_file() for path in outputs):
            continue
        inits = {value.name for value in model.graph.initializer}
        inputs = [value for value in model.graph.input if value.name not in inits]
        if any(value.type.WhichOneof("value") != "tensor_type" or
               value.type.tensor_type.elem_type != onnx.TensorProto.FLOAT for value in inputs):
            continue
        folder = descriptor.parent
        if (folder / "model.onnx").exists():
            continue
        shutil.copyfile(source, folder / "model.onnx")
        dataset = folder / "test_data_set_0"
        dataset.mkdir()
        for i, info in enumerate(inputs):
            shape = tuple(d.dim_value if d.HasField("dim_value") else 1
                          for d in info.type.tensor_type.shape.dim)
            size = int(np.prod(shape, dtype=np.int64))
            data = (np.arange(size).reshape(shape) / size).astype(np.float32)
            (dataset / f"input_{i}.pb").write_bytes(
                numpy_helper.from_array(data).SerializeToString(deterministic=True))
        for i, path in enumerate(outputs):
            shutil.copyfile(path, dataset / f"output_{i}.pb")
        materialized.append(folder.relative_to(root).as_posix())
    return materialized


def inventory(root):
    fixtures = []
    for kind in sorted(root.iterdir()):
        if not kind.is_dir() or kind.name in ("licenses", "__pycache__"):
            continue
        for folder in sorted(kind.iterdir()):
            if folder.is_dir():
                model = folder / "model.onnx"
                metadata, errors = {}, []
                if (folder / "data.json").exists():
                    try:
                        metadata = json.loads((folder / "data.json").read_text())
                    except (ValueError, OSError) as error:
                        errors.append(f"malformed data.json: {error}")
                fixtures.append({"fixture": folder.relative_to(root).as_posix(), "kind": kind.name,
                                 "model": model.relative_to(root).as_posix(),
                                 "availability": "local" if model.is_file() else "unavailable",
                                 "reason": "" if model.is_file() else "model data absent; remote data not downloaded",
                                 "metadata": metadata, "errors": errors})
            elif folder.suffix == ".onnx":
                fixtures.append({"fixture": folder.relative_to(root).with_suffix("").as_posix(),
                                 "kind": kind.name, "model": folder.relative_to(root).as_posix(),
                                 "availability": "local", "metadata": {}, "errors": [],
                                 "reason": "standalone light fixture; dataset availability checked separately"})
    return fixtures


def acquire_corpus(output, source=None):
    pinned()
    output = Path(output)
    if output.exists():
        raise ValueError(f"refusing to overwrite existing corpus: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="onnx-corpus-", dir=output.parent) as temporary:
        temporary = Path(temporary)
        archive_hash = None
        if source:
            source = Path(source).resolve()
            revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
            if revision != COMMIT:
                raise ValueError(f"source revision {revision} != {COMMIT}")
            dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=all",
                                             "--", "onnx/backend/test/data", "LICENSE", "LICENSES", "NOTICE"], text=True)
            if dirty:
                raise ValueError("source fixture/license tree is modified or untracked")
        else:
            archive = temporary / "source.tar.gz"
            with urllib.request.urlopen(ARCHIVE_URL, timeout=120) as response, archive.open("xb") as stream:
                shutil.copyfileobj(response, stream)
            archive_hash = sha256(archive)
            source = temporary / "source"
            source.mkdir()
            with tarfile.open(archive, "r:gz") as tar:
                for member in tar:
                    relative = Path(*Path(member.name).parts[1:])
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError("unsafe source archive path")
                    if not (relative.as_posix().startswith("onnx/backend/test/data/") or
                            (relative.parts and relative.parts[0] in ("LICENSE", "LICENSES", "NOTICE"))):
                        continue
                    if member.isdir():
                        continue
                    if not member.isfile():
                        raise ValueError(f"unsupported archive member: {member.name}")
                    target = source / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as stream, target.open("xb") as dest:
                        shutil.copyfileobj(stream, dest)
        staged = temporary / "corpus"
        staged.mkdir()
        source_data = source / "onnx/backend/test/data"
        if not source_data.is_dir():
            raise ValueError("pinned source has no backend/test/data")
        copy_data(source_data, staged)
        wheel_data = Path(onnx.__file__).parent / "backend/test/data"
        copy_data(wheel_data, staged)
        generated = generate_nodes(staged) if not (staged / "node").is_dir() else 0
        stable_dft = stabilize_inverse_dft_references(staged)
        light_materialized = materialize_light(staged)
        write_descriptor_fixtures(staged)
        write_value_fixtures(staged)
        licenses = staged / "licenses"
        licenses.mkdir()
        for name in ("LICENSE", "LICENSES", "NOTICE"):
            path = source / name
            if path.is_file():
                shutil.copyfile(path, licenses / name)
            elif path.is_dir():
                shutil.copytree(path, licenses / name)
        dist = importlib.metadata.distribution("onnx")
        for file in dist.files or []:
            if ".dist-info/licenses/" in str(file):
                target = licenses / "wheel" / str(file).split(".dist-info/licenses/", 1)[1]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(dist.locate_file(file), target)
        if not (licenses / "LICENSE").exists():
            raise ValueError("source license is absent")
        files = []
        for path in sorted(staged.rglob("*")):
            if path.is_file():
                rel = path.relative_to(staged).as_posix()
                role = "license" if rel.startswith("licenses/") else (
                    "model" if path.suffix == ".onnx" else "dataset" if path.suffix == ".pb" else "external-or-metadata")
                files.append({"path": rel, "sha256": sha256(path), "bytes": path.stat().st_size, "role": role,
                              "origin": "synaptik-descriptor-regression" if rel.startswith("synaptik/") else
                              "generated-pinned-wheel" if generated and rel.startswith("node/") else
                              "upstream-light-materialization-stored-outputs" if any(rel.startswith(f + "/") for f in light_materialized) else "pinned-source-or-wheel"})
                if rel in stable_dft:
                    files[-1].update(origin="pinned-reference-float64-ifft", upstream_sha256=stable_dft[rel])
        fixtures = inventory(staged)
        manifest = {"format_version": 1, "source": source_identity(), "archive_url": ARCHIVE_URL,
                    "archive_sha256": archive_hash, "acquisition": "verified-git-checkout" if source and archive_hash is None else "pinned-commit-archive",
                    "node_acquisition": "upstream seeded generator from pinned wheel" if generated else "copied package/source data",
                    "generated_node_count": generated, "tolerance": TOLERANCE,
                    "light_materialized": light_materialized,
                    "remote_policy": "unavailable remote data retained as descriptors; no implicit downloads",
                    "files": files, "fixtures": fixtures, "fixture_count": len(fixtures)}
        dump(staged / "manifest.json", manifest)
        staged.rename(output)
    return manifest


def schema_index(catalog):
    result = defaultdict(list)
    for schema in catalog["schemas"]:
        result[(domain_name(schema["domain"]), schema["name"])].append(schema)
    for history in result.values():
        history.sort(key=lambda s: s["since"])
    return result


def resolve_schema(index, domain, name, opset):
    candidates = [s for s in index.get((domain_name(domain), name), [])
                  if s["since"] <= opset <= s["until"]]
    return candidates[-1] if candidates else None


def _tensor_type(data_type, kind="tensor"):
    if data_type == onnx.TensorProto.UNDEFINED:
        return None
    return f"{kind}({onnx.TensorProto.DataType.Name(data_type).lower()})"


def value_type(info):
    if info is None:
        return None
    kind = info.WhichOneof("value")
    if kind == "tensor_type":
        return _tensor_type(info.tensor_type.elem_type)
    if kind == "sparse_tensor_type":
        return _tensor_type(info.sparse_tensor_type.elem_type, "sparse_tensor")
    if kind == "sequence_type":
        element = value_type(info.sequence_type.elem_type)
        return f"seq({element})" if element else None
    if kind == "optional_type":
        element = value_type(info.optional_type.elem_type)
        return f"optional({element})" if element else None
    if kind == "map_type":
        element = value_type(info.map_type.value_type)
        if element and info.map_type.key_type != onnx.TensorProto.UNDEFINED:
            key = onnx.TensorProto.DataType.Name(info.map_type.key_type).lower()
            return f"map({key},{element})"
        return None
    return kind


def _attribute_graphs(attr):
    if attr.type == onnx.AttributeProto.GRAPH:
        return (attr.g,)
    if attr.type == onnx.AttributeProto.GRAPHS:
        return attr.graphs
    return ()


def _needs_intermediate_types(graph):
    declared = {v.name for v in graph.input} | {v.name for v in graph.output}
    declared.update(v.name for v in graph.value_info if value_type(v.type) is not None)
    return any(any(name and name not in declared for name in node.output)
               or any(_needs_intermediate_types(body) for attr in node.attribute
                      for body in _attribute_graphs(attr))
               for node in graph.node)


def inspect_model(model, catalog):
    index = schema_index(catalog)
    evidence, errors, features = [], [], []
    functions = {(domain_name(f.domain), f.name, f.overload): f for f in model.functions}
    called = set()

    inferred_graph = None
    if _needs_intermediate_types(model.graph):
        try:
            # The in-memory API returns a new proto; no path or external tensor data is loaded.
            inferred_graph = onnx.shape_inference.infer_shapes(model, data_prop=False).graph
        except (onnx.shape_inference.InferenceError, onnx.checker.ValidationError, RuntimeError, ValueError):
            pass  # Missing inference is not an inspection failure or type evidence.

    def walk_graph(graph, imports, location, inherited=None, inferred=None):
        bindings = {v.name: None for v in graph.input}
        bindings.update((t.name, _tensor_type(t.data_type)) for t in graph.initializer)
        bindings.update((t.values.name, _tensor_type(t.values.data_type, "sparse_tensor"))
                        for t in graph.sparse_initializer)
        infos = [*graph.input, *graph.output, *graph.value_info]
        return walk(graph.node, imports, location, infos, bindings, inherited, inferred)

    def walk_function(function, key):
        called.add(key)
        dom, name, overload = key
        imports = {domain_name(o.domain): o.version for o in function.opset_import}
        walk(function.node, imports, f"function/{dom}/{name}/{overload}",
             function.value_info, dict.fromkeys(function.input))

    def walk(nodes, imports, location, infos, bindings, inherited=None, inferred=None):
        types = dict(inherited or {})
        produced = {name for node in nodes for name in node.output if name}
        if inferred is not None and (produced | bindings.keys()) & types.keys():
            # ONNX inference may reuse inherited TypeProtos for a shadowing local name.
            inferred = None
        types.update(bindings)
        declared = {v.name: dtype for v in infos if v.name and (dtype := value_type(v.type)) is not None}
        for name in (types.keys() & declared.keys()) - produced:
            types[name] = declared[name]
        inferred_types = {}
        if inferred is not None:
            public = {v.name for v in inferred.input} | {v.name for v in inferred.output}
            inferred_types = {v.name: value_type(v.type) for v in inferred.value_info
                              if v.name not in public and v.name not in declared}
        features.append({"kind": "value_signatures", "path": location,
                         "values": [proto_dict(v) for v in infos]})
        for i, node in enumerate(nodes):
            path = f"{location}/node[{i}]/{node.op_type}"
            dom = domain_name(node.domain)
            attrs = {a.name: proto_dict(a) for a in node.attribute}
            record = {"path": path, "domain": dom, "name": node.op_type,
                      "opset": imports.get(dom), "inputs": list(node.input), "outputs": list(node.output),
                      "input_types": [types.get(n) if n else None for n in node.input],
                      "output_types": [declared.get(n, inferred_types.get(n)) if n else None for n in node.output],
                      "attributes": attrs}
            function = functions.get((dom, node.op_type, node.overload))
            if function:
                record["local_function"] = True
                key = (dom, function.name, function.overload)
                if key not in called:
                    walk_function(function, key)
            elif dom not in imports:
                errors.append(f"{path}: missing opset import for domain {dom!r}")
            else:
                schema = resolve_schema(index, dom, node.op_type, imports[dom])
                if schema is None:
                    errors.append(f"{path}: unresolved schema at opset {imports[dom]}")
                else:
                    record["schema"] = schema["id"]
            evidence.append(record)
            for k, attr in enumerate(node.attribute):
                inferred_graphs = _attribute_graphs(inferred.node[i].attribute[k]) if inferred is not None else ()
                for j, graph in enumerate(_attribute_graphs(attr)):
                    child_path = f"{path}/{attr.name}[{j}]"
                    features.append({"kind": "nested_graph", "path": child_path})
                    child = inferred_graphs[j] if inferred is not None else None
                    walk_graph(graph, imports, child_path, types, child)
            # Node results bind after attribute graphs have captured the enclosing scope.
            types.update((name, typ) for name, typ in zip(node.output, record["output_types"]) if name)
        return types

    imports = {domain_name(o.domain): o.version for o in model.opset_import}
    if model.ir_version in (1, 2) and not imports:
        imports[domain_name("")] = 1  # Pre-IR3 models use the implicit standard domain.
    graph_types = walk_graph(model.graph, imports, "graph", inferred=inferred_graph)
    for i, training in enumerate(model.training_info):
        for name in ("initialization", "algorithm"):
            if training.HasField(name):
                graph = getattr(training, name)
                walk_graph(graph, imports, f"training[{i}]/{name}", graph_types if name == "algorithm" else None)
    # Uncalled function bodies are also part of the artifact and keep their own imports.
    for key, function in sorted(functions.items()):
        if key not in called:
            walk_function(function, key)
        for attr in function.attribute_proto:
            for i, graph in enumerate(_attribute_graphs(attr)):
                walk_graph(graph, {domain_name(o.domain): o.version for o in function.opset_import},
                           f"function/{function.domain}/{function.name}/default/{attr.name}[{i}]")
    features.extend([{"kind": "ir_version", "value": model.ir_version},
                     {"kind": "opset_imports", "value": imports},
                     {"kind": "local_functions", "value": len(model.functions)}])
    return evidence, features, errors


def present_wire_fields(root, observed):
    pending = [root]
    while pending:
        message = pending.pop()
        prefix = message.DESCRIPTOR.full_name.removeprefix("onnx.")
        for field in message.DESCRIPTOR.fields:
            if field.is_repeated:
                contents = getattr(message, field.name)
                if not contents:
                    continue
                if field.message_type is not None:
                    pending.extend(contents)
            else:
                present = (message.HasField(field.name) if field.has_presence
                           else getattr(message, field.name) != field.default_value)
                if not present:
                    continue
                if field.message_type is not None:
                    pending.append(getattr(message, field.name))
            observed.add(f"{prefix}.{field.name}")


def inspect_fixture(root, fixture, catalog):
    result = dict(fixture)
    result.update({"schema_evidence": [], "features": [], "errors": list(fixture.get("errors", []))})
    model_fields, dataset_fields = set(), set()
    model_path = root / fixture["model"]
    try:
        if not model_path.resolve().is_relative_to(root.resolve()):
            raise ValueError("model path is outside the corpus")
        model = onnx.load(model_path, load_external_data=False)
        present_wire_fields(model, model_fields)
        result["model_sha256"] = sha256(model_path)
        evidence, features, errors = inspect_model(model, catalog)
        result["schema_evidence"] = evidence
        result["features"] = features
        result["errors"].extend(errors)
        # Include initializer types and external-file availability independently of node resolution.
        from onnx.external_data_helper import _get_all_tensors
        for tensor in _get_all_tensors(model):
            result["features"].append({"kind": "tensor_data_type", "value": tensor.data_type, "name": tensor.name})
            if tensor.data_location == onnx.TensorProto.EXTERNAL:
                for entry in tensor.external_data:
                    if entry.key == "location":
                        external = (model_path.parent / entry.value).resolve()
                        if not external.is_relative_to(root.resolve()) or not external.is_file():
                            result["errors"].append(f"missing/unsafe external tensor data: {entry.value}")
        datasets = sorted(model_path.parent.glob("test_data_set_*")) if model_path.name == "model.onnx" else []
        result["datasets"] = [dataset.name for dataset in datasets]
        if not datasets:
            result["errors"].append("fixture dataset absent")
        for dataset in datasets:
            for direction, infos in (("input", fixture_input_ports(model, dataset)), ("output", list(model.graph.output))):
                expected = {f"{direction}_{i}.pb" for i in range(len(infos))}
                actual = {p.name for p in dataset.glob(f"{direction}_*.pb")}
                if actual != expected:
                    result["errors"].append(f"{dataset.name}: {direction} files mismatch expected={sorted(expected)} actual={sorted(actual)}")
                for i, info in enumerate(infos):
                    kind = info.type.WhichOneof("value")
                    result["features"].append({"kind": "fixture_data_type", "direction": direction,
                                               "index": i, "type": kind, "schema_type": value_type(info.type)})
                    proto_class = {"tensor_type": onnx.TensorProto, "sequence_type": onnx.SequenceProto,
                                   "map_type": onnx.MapProto, "optional_type": onnx.OptionalProto,
                                   "sparse_tensor_type": onnx.SparseTensorProto}.get(kind)
                    file = dataset / f"{direction}_{i}.pb"
                    if proto_class and file.is_file():
                        try:
                            value = proto_class()
                            value.ParseFromString(file.read_bytes())
                            if not value.ByteSize() and kind != "optional_type":
                                raise ValueError("empty protobuf")
                            present_wire_fields(value, dataset_fields)
                        except Exception as error:
                            result["errors"].append(f"{file.relative_to(root)}: malformed {kind}: {error}")
                    elif not proto_class:
                        result["errors"].append(f"unrecognized fixture data type: {kind}")
    except Exception as error:
        result["errors"].append(f"model unreadable: {type(error).__name__}: {error}")
    result["wire_fields"] = {"model": sorted(model_fields), "fixture_data": sorted(dataset_fields)}
    return result


def read_results(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not reader.fieldnames or not {"fixture", "stage", "detail"}.issubset(reader.fieldnames):
            raise ValueError(f"invalid result header: {path}")
        rows = []
        for row in reader:
            row = dict(row)
            if None in row or any(value is None for value in row.values()):
                row["_parse_error"] = "malformed TSV row: field count differs from header"
            rows.append(row)
        return rows


def result_status(row, fixture, corpus_hash):
    if row.get("_parse_error"):
        return "failing", row["_parse_error"]
    stages = {stage: row.get(stage, "") for stage in STAGES}
    if any(value == "failed" for value in stages.values()):
        return "failing", "reported terminal/stage failure"
    if row.get("stage") == "unsupported" or any(value == "unsupported" for value in stages.values()):
        return "missing-test", "unsupported fixture/stage is an open capability gap"
    if row.get("stage") != "passed":
        return "failing", "reported terminal failure"
    if not all(value == "passed" for value in stages.values()):
        return "missing-test", "legacy or incomplete stage evidence; independent validation not established"
    if fixture is None:
        return "missing-test", "result fixture is absent from corpus"
    if fixture["errors"]:
        return "failing", "fixture inspection errors"
    if row.get("model_sha256") != fixture.get("model_sha256") or row.get("corpus_sha256") != corpus_hash:
        return "missing-test", "model/corpus identity absent or mismatched"
    return "passing", "all independent stages passed for this exact tested configuration"


def ordered_port_types(node, direction):
    """Use null for an empty wire slot and '?' for a named port with no discovered type."""
    return [(typ or "?") if name else None
            for name, typ in zip(node[direction], node[f"{direction[:-1]}_types"], strict=True)]


def observed_configuration(node):
    """Record a passing node's joint wire configuration without assuming missing types."""
    inline_types = {"INT", "FLOAT", "STRING", "INTS", "FLOATS", "STRINGS"}
    attributes = {}
    for name, attr in node["attributes"].items():
        canonical = json.dumps(attr, sort_keys=True, separators=(",", ":")).encode("utf-8")
        attributes[name] = (attr if attr.get("type") in inline_types and len(canonical) <= 512 else
                            {"type": attr.get("type"), "sha256": hashlib.sha256(canonical).hexdigest()})
    return {"opset": node["opset"], "ports": {direction: ordered_port_types(node, direction)
                                              for direction in ("inputs", "outputs")},
            "attributes": attributes}


def branch_observed(branch, schema, node, fixture=None):
    ident = branch["id"]
    if branch["dimension"] == "explicit_configuration":
        return any(
            fixture == witness["fixture"]
            and ("node" not in witness or node["path"] == witness["node"])
            and ("opset" not in witness or node["opset"] == witness["opset"])
            and all(ordered_port_types(node, direction) == expected
                    for direction, expected in witness.get("ports", {}).items())
            and all(node["attributes"].get(name) == value
                    for name, value in witness.get("attributes", {}).items())
            for witness in branch.get("witnesses", ())
        )
    if branch["dimension"] == "attribute_presence":
        _, name, state = ident.split("/")
        return (name in node["attributes"]) == (state == "present")
    if branch["dimension"] == "type":
        direction, position, _, expected = ident.split("/", 3)
        values = node[direction]
        observed = node["input_types" if direction == "inputs" else "output_types"]
        index = int(position)
        variadic = schema[direction][index]["option"] == "Variadic"
        stop = len(values) if variadic else min(index + 1, len(values))
        return any(values[i] and observed[i] == expected for i in range(index, stop))
    if branch["dimension"] == "arity":
        direction, position, _, expected = ident.split("/")
        values = node[direction]
        index = int(position)
        if expected in ("omitted", "present"):
            present = index < len(values) and bool(values[index])
            return present == (expected == "present")
        minimum = schema[direction][index]["min_arity"]
        count = sum(bool(v) for v in values[index:])
        return count == minimum if expected == "minimum" else count > minimum
    return False


def aggregate_status(statuses):
    available = set(statuses)
    return "failing" if "failing" in available else "passing" if "passing" in available else "missing-test"


def result_fixture(row):
    name = (row.get("fixture") or "").replace("\\", "/")
    while name.startswith("./"):
        name = name[2:]
    return name


def light_aliases(fixtures):
    standalone = {f["model"]: f for f in fixtures.values() if f.get("kind") == "light"}
    prefix = "onnx/backend/test/data/light/"
    for real in fixtures.values():
        metadata = real.get("metadata")
        if real.get("kind") != "real" or real["errors"] or not isinstance(metadata, dict):
            continue
        url = metadata.get("url", "")
        if not isinstance(url, str) or not url.startswith(prefix):
            continue
        asset = standalone.get("light/" + url[len(prefix):])
        if (asset and asset["errors"] == ["fixture dataset absent"] and real.get("model_sha256")
                and asset.get("model_sha256") == real["model_sha256"]):
            asset["alias_of"] = real["fixture"]


def overlay_results(results, overlays, fixtures, corpus_hash):
    positions = {(r["backend"], r["fixture"]): i for i, r in enumerate(results)}
    if len(positions) != len(results):
        raise ValueError("result overlays require one baseline row per backend and fixture")
    for backend, path in overlays:
        seen = set()
        for row in read_results(path):
            name = result_fixture(row)
            key = (backend, name)
            if key in seen or key not in positions:
                raise ValueError(f"duplicate or missing baseline row for overlay {backend}/{name}: {path}")
            seen.add(key)
            position = positions[key]
            prior = results[position]
            digest = fixtures[name].get("model_sha256")
            if (not digest or row.get("_parse_error")
                    or any(row.get(stage) not in ("passed", "failed", "unsupported", "not-run") for stage in STAGES)
                    or any(r.get("model_sha256") != digest or r.get("corpus_sha256") != corpus_hash
                           for r in (row, prior["source_row"]))):
                raise ValueError(f"incomplete or mismatched overlay evidence for {backend}/{name}: {path}")
            status, reason = result_status(row, fixtures[name], corpus_hash)
            results[position] = {"backend": backend, "source_report": str(path), "fixture": name,
                                 "source_row": row, "status": status, "reason": reason,
                                 "supersedes_reports": [*prior.get("supersedes_reports", []), prior["source_report"]]}


def result_provenance(result, fixture, source, corpus_hash, tolerance, corpus_valid):
    row = result["source_row"] or {}
    identity_matches = bool(corpus_valid and not fixture["errors"] and not row.get("_parse_error")
                            and fixture.get("model_sha256")
                            and row.get("model_sha256") == fixture["model_sha256"]
                            and row.get("corpus_sha256") == corpus_hash)
    return {"fixture": result["fixture"], "backend": result["backend"], "source_report": result["source_report"],
            "source": source, "model_sha256": fixture.get("model_sha256"), "corpus_sha256": corpus_hash,
            "identity_matches": identity_matches, "available_datasets": fixture.get("datasets", []),
            "measured_dataset": row.get("dataset") or None, "oracle": row.get("oracle") or None,
            "tolerance_policy": tolerance, "synaptik_revision": row.get("synaptik_revision") or None,
            "export_profile": row.get("export_profile") or None}


def migration_evidence(results):
    def facet(stage):
        passed, failed = set(), set()
        for result in results:
            if not result.get("provenance", {}).get("identity_matches"):
                continue
            value = (result["source_row"] or {}).get(stage)
            if value == "passed":
                passed.add(result["fixture"])
            elif value == "failed":
                failed.add(result["fixture"])
        return {"status": "failing" if failed else "evidenced" if passed else "open",
                "passing_fixtures": sorted(passed), "failing_fixtures": sorted(failed)}

    profiles = {profile: sorted({
        result["fixture"] for result in results
        if result["status"] == "passing" and result["provenance"]["export_profile"] == profile
    }) for profile in EXPORT_PROFILES}
    return {"native_construction": {"status": "open"},
            "scope": "Results for fixtures that contain this schema; no per-node execution claim.",
            "incoming_schema": facet("import"), "backend": facet("native"),
            "outgoing_native_operation": {"status": "open"},
            "import_origin_export_profiles": {
                profile: {"status": "evidenced" if fixtures else "open", "fixtures": fixtures}
                for profile, fixtures in profiles.items()}}



def passing_junit(directory, purpose):
    reports = sorted(Path(directory).glob("TEST-*.xml"))
    if not reports:
        raise ValueError(f"no Gradle JUnit reports in {purpose} directory: {directory}")
    for path in reports:
        try:
            suite = ET.parse(path).getroot()
        except ET.ParseError as error:
            raise ValueError(f"invalid Gradle JUnit report: {path}: {error}") from error
        if (suite.tag != "testsuite" or not suite.findall("testcase")
                or any(suite.get(key) != "0" for key in ("failures", "errors", "skipped"))):
            continue
        yield path, suite


def oracle_identity(script, bundle):
    identity = f"onnx-python-{VERSION}:reference.py@sha256:{script}"
    return identity + f"+bundle@sha256:{bundle[0]}" if bundle else identity


def native_export_evidence(directory):
    """Read explicit native-first witnesses from passing Gradle JUnit reports, not fixture imports."""
    evidence = []
    for path, suite in passing_junit(directory, "native evidence"):
        for line in (suite.findtext("system-out") or "").splitlines():
            if not line.startswith("onnx-native-evidence\t"):
                continue
            parts = line.split("\t")
            if (len(parts) not in (5, 6) or not re.fullmatch(r"[a-z0-9-]+", parts[1])
                    or not all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in parts[2:4] + parts[5:])
                    or parts[4] and not re.fullmatch(r"[0-9a-fA-F]{40}", parts[4])):
                raise ValueError(f"invalid native export evidence in {path}: {line}")
            _, witness, model, script, revision, *bundle = parts
            evidence.append({"witness": witness, "model_sha256": model, "suite": suite.get("name"),
                             "source_report": str(path), "report_sha256": sha256(path),
                             "synaptik_revision": revision or None,
                             "oracle": oracle_identity(script, bundle),
                             "export_profile": "standard", "backends": list(BACKENDS),
                             "stages": dict.fromkeys(("native_construction", "artifact", "native", "export",
                                                     "checker", "reference", "reimport", "roundtrip"), "passed")})
    if not evidence:
        raise ValueError(f"no passing native export witnesses in {directory}; run tests with -PonnxNativeOracle")
    return unique_index(evidence, lambda witness: witness["witness"], "native export witness")


def early_ir_evidence(directory):
    """Read authored wire history separately from the pinned corpus and native-first construction."""
    evidence = []
    for path, suite in passing_junit(directory, "early IR evidence"):
        for line in (suite.findtext("system-out") or "").splitlines():
            if not line.startswith("onnx-early-ir-evidence\t"):
                continue
            parts = line.split("\t")
            if (len(parts) not in (6, 7) or parts[1] not in ("1", "2")
                    or not all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in parts[2:5] + parts[6:])
                    or parts[5] and not re.fullmatch(r"[0-9a-fA-F]{40}", parts[5])):
                raise ValueError(f"invalid early IR evidence in {path}: {line}")
            _, version, source, export, script, revision, *bundle = parts
            evidence.append({"version": int(version), "model_sha256": source, "export_sha256": export,
                             "suite": suite.get("name"), "source_report": str(path), "report_sha256": sha256(path),
                             "synaptik_revision": revision or None,
                             "oracle": oracle_identity(script, bundle),
                             "export_profile": "standard", "backends": list(BACKENDS),
                             "stages": dict.fromkeys(("import", "artifact", "native", "export", "checker",
                                                     "reference", "reimport", "roundtrip"), "passed")})
    if not evidence:
        raise ValueError(f"no passing early IR witnesses in {directory}; run OnnxEarlyIrTest with -PonnxNativeOracle")
    return unique_index(evidence, lambda witness: witness["version"], "early IR version")


def outgoing_evidence(ownership, witnesses):
    outgoing = []
    for entry in ownership["outgoing"]:
        evidence = witnesses.get(entry.get("witness"))
        if evidence is None:
            outgoing.append(entry)
            continue
        outgoing.append({**entry, "native_construction": "evidenced", "evidence": evidence["witness"],
                         "backend": dict.fromkeys(evidence["backends"], "evidenced"),
                         "export_profiles": {**entry["export_profiles"], evidence["export_profile"]: "evidenced"}})
    return {**ownership, "outgoing": outgoing}

def make_report(catalog, root, result_paths, overlay_paths=(), native_evidence_dir=None, ir_evidence_dir=None):
    root = Path(root)
    schemas = unique_index(catalog["schemas"], lambda s: s["id"], "catalog schema")
    for key, schema in schemas.items():
        unique_index(schema["branches"], lambda b: b["id"], f"{key} branch")
    manifest_path = root / "manifest.json"
    manifest, corpus_errors = {}, []
    try:
        manifest = json.loads(manifest_path.read_text())
        if not isinstance(manifest, dict):
            raise ValueError("manifest must be an object")
        if not isinstance(manifest.get("fixtures"), list) or not isinstance(manifest.get("files"), list):
            raise ValueError("manifest fixtures/files must be arrays")
        if any(not isinstance(f, dict) or not isinstance(f.get("fixture"), str) or
               not isinstance(f.get("model"), str) for f in manifest["fixtures"]):
            raise ValueError("malformed manifest fixture entry")
        if any(not isinstance(f, dict) or not isinstance(f.get("path"), str) or
               not isinstance(f.get("sha256"), str) for f in manifest["files"]):
            raise ValueError("malformed manifest file entry")
        corpus_hash = sha256(manifest_path)
    except (OSError, ValueError) as error:
        corpus_hash = None
        manifest = {}
        corpus_errors.append(f"manifest unavailable/malformed: {error}")
    # Preserve manifest entries even if their directories/model files were deleted.
    listed = {f["fixture"]: f for f in manifest.get("fixtures", [])}
    if root.is_dir():
        for item in inventory(root):
            listed.setdefault(item["fixture"], item)
    fixtures = {name: inspect_fixture(root, item, catalog) for name, item in sorted(listed.items())}
    integrity_errors = []
    for file in manifest.get("files", []):
        path = root / file["path"]
        if not path.is_file() or not path.resolve().is_relative_to(root.resolve()) or sha256(path) != file["sha256"]:
            integrity_errors.append(f"manifest file missing/changed/unsafe: {file['path']}")
    manifest_paths = {file["path"] for file in manifest.get("files", [])}
    if root.is_dir() and manifest:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path != manifest_path:
                relative = path.relative_to(root).as_posix()
                if relative not in manifest_paths:
                    integrity_errors.append(f"unmanifested corpus file: {relative}")
    corpus_errors.extend(integrity_errors)
    for label, source in (("catalog", catalog.get("source", {})), ("corpus", manifest.get("source", {}))):
        if source.get("commit") != COMMIT or source.get("version") != VERSION:
            corpus_errors.append(f"{label} source identity does not match pinned ONNX version/commit")
    corpus_valid = not corpus_errors
    if corpus_valid:
        light_aliases(fixtures)
    results = []
    backends = []
    for backend, path in result_paths:
        if backend not in backends:
            backends.append(backend)
        try:
            rows = read_results(path)
        except (OSError, ValueError) as error:
            corpus_errors.append(f"{backend} result unreadable {path}: {error}")
            rows = []
        for row in rows:
            fixture_name = result_fixture(row)
            fixture = fixtures.get(fixture_name)
            status, reason = result_status(row, fixture, corpus_hash)
            if status == "passing" and not corpus_valid:
                status, reason = "missing-test", "corpus integrity/identity unavailable"
            results.append({"backend": backend, "source_report": str(path), "fixture": fixture_name,
                            "source_row": row, "status": status, "reason": reason})
            if fixture is None:
                fixtures[fixture_name] = {"fixture": fixture_name, "kind": "unknown", "schema_evidence": [],
                                          "features": [], "errors": ["result fixture absent from corpus"],
                                          "availability": "unavailable"}
    if overlay_paths:
        if not corpus_valid:
            raise ValueError("result overlays require an intact pinned corpus and catalog")
        overlay_results(results, overlay_paths, fixtures, corpus_hash)
    # Include absent execution rows explicitly, not just the fixtures seen in TSVs.
    present = {(r["backend"], r["fixture"]) for r in results}
    for backend in backends:
        for name in sorted(fixtures):
            if (backend, name) not in present:
                alias = fixtures[name].get("alias_of")
                if alias is not None:
                    results.append({"backend": backend, "fixture": name, "source_report": None, "source_row": None,
                                    "status": "alias", "alias_of": alias, "reason": "same model; data and results under the real fixture"})
                    continue
                results.append({"backend": backend, "fixture": name, "source_report": None, "source_row": None,
                                "status": "missing-test", "reason": "no backend result for fixture"})
    by_schema = defaultdict(list)
    by_ir = defaultdict(list)
    by_field = defaultdict(set)
    for result in results:
        if result["status"] == "alias":
            continue
        fixture = fixtures[result["fixture"]]
        if result["source_row"] is not None:
            result["provenance"] = result_provenance(result, fixture, manifest.get("source"), corpus_hash,
                                                     catalog["tolerance"], corpus_valid)
        if result["status"] == "passing" and result["provenance"]["identity_matches"]:
            for origin, fields in fixture.get("wire_fields", {}).items():
                for field in fields:
                    by_field[field, result["backend"], origin].add(result["fixture"])
        for feature in fixture["features"]:
            if feature["kind"] == "ir_version":
                by_ir[result["backend"], feature["value"]].append(result)
        for node in fixture["schema_evidence"]:
            if "schema" in node:
                by_schema[(result["backend"], node["schema"])].append((result, node))
    matrix = []
    for schema in schemas.values():
        for backend in sorted(backends):
            evidence = by_schema[(backend, schema["id"])]
            tested_fixtures = sorted({r["fixture"] for r, _ in evidence if r["source_row"] is not None})
            status = aggregate_status(r["status"] for r, _ in evidence)
            branches = []
            for branch in schema["branches"]:
                tested = sorted({r["fixture"] for r, node in evidence
                                 if r["status"] == "passing" and branch_observed(branch, schema, node, r["fixture"])})
                branches.append({**branch, "status": "passing" if tested else "missing-test", "fixtures": tested,
                                 "interpretation": "observed in a validated fixture artifact; no execution-path or exhaustive branch claim"})
            matrix.append({"schema": schema["id"], "backend": backend, "status": status,
                           "reason": ("fixture configuration evidence only; untested branches remain open" if tested_fixtures
                                      else "no backend result for fixtures resolving to this schema" if evidence
                                      else "no fixture resolves to this historical schema version"),
                           "tested_fixtures": tested_fixtures,
                           "evidence": [{"fixture": r["fixture"], "node": n["path"], "status": r["status"],
                                         "reason": r["reason"], "stages": {s: (r["source_row"] or {}).get(s, "not-run") for s in STAGES},
                                         **({"wire_configuration": observed_configuration(n)} if r["status"] == "passing" else {})}
                                        for r, n in evidence], "branches": branches,
                           "branch_coverage_complete": False})
            if "migration" in schema:
                matrix[-1]["migration"] = {**schema["migration"],
                                           "facets": migration_evidence([r for r, _ in evidence])}
    historical = early_ir_evidence(ir_evidence_dir) if ir_evidence_dir is not None else {}
    ir_matrix = []
    for ir in catalog["ir_versions"]:
        version = ir["version"]
        for backend in sorted(backends):
            evidence = by_ir[backend, version]
            authored = historical.get(version)
            validated = authored is not None and backend in authored["backends"]
            status = aggregate_status(r["status"] for r in evidence)
            ir_matrix.append({"version": version, "backend": backend,
                              "status": "passing" if status == "missing-test" and validated else status,
                              "authored_witness": authored["model_sha256"] if validated else None,
                              "fixtures": [{"fixture": r["fixture"], "status": r["status"],
                                            "reason": r["reason"]} for r in evidence]})
    ir_field_matrix = []
    for field, template in catalog.get("ownership", {}).get("ir", {}).items():
        if "number" not in template:  # IR version evidence has its own table.
            continue
        for backend in sorted(backends):
            observed = {origin: sorted(by_field[field, backend, origin]) for origin in ("model", "fixture_data")}
            ir_field_matrix.append({"field": field, "backend": backend, "contract": template["contract"],
                                    "status": "observed" if any(observed.values()) else "missing-test",
                                    "passing_fixtures_with_field": observed})
    by_backend = {}
    for backend in sorted(backends):
        fixture_rows = [row for row in results if row["backend"] == backend]
        schema_rows = [row for row in matrix if row["backend"] == backend]
        terminal = Counter((row["source_row"] or {}).get("stage")
                           or ("alias" if row["status"] == "alias" else "not-run") for row in fixture_rows)
        type_statuses = Counter(branch["status"] for row in schema_rows for branch in row["branches"]
                                if branch["dimension"] == "type")
        by_backend[backend] = {
            "fixture_statuses": dict(sorted(Counter(row["status"] for row in fixture_rows).items())),
            "terminal_stages": dict(sorted(terminal.items())),
            "failed_stages": {stage: count for stage in STAGES
                              if (count := sum((row["source_row"] or {}).get(stage) == "failed" for row in fixture_rows))},
            "matrix_statuses": dict(sorted(Counter(row["status"] for row in schema_rows).items())),
            "type_branch_statuses": {status: type_statuses[status] for status in ("passing", "missing-test")},
            "untested_branches": sum(branch["status"] == "missing-test" for row in schema_rows for branch in row["branches"]),
        }
    witnesses = native_export_evidence(native_evidence_dir) if native_evidence_dir is not None else {}
    return {"format_version": 1, "source": catalog["source"], "tolerance": catalog["tolerance"],
            "version_matrix": catalog["version_matrix"], "ir_versions": catalog["ir_versions"], "ir_matrix": ir_matrix,
            "ir_field_matrix": ir_field_matrix,
            "ir_field_interpretation": "Wire presence in input models or fixture values with a passing run; not proof of field retention or every historical behavior.",
            "type_schema": catalog["type_schema"], "schemas": catalog["schemas"],
            **({"ownership": outgoing_evidence(catalog["ownership"], witnesses)} if "ownership" in catalog else {}),
            "native_export_evidence": list(witnesses.values()),
            "early_ir_evidence": list(historical.values()),
            "corpus_sha256": corpus_hash, "corpus_errors": corpus_errors,
            "fixtures": [fixtures[n] for n in sorted(fixtures)], "results": results, "matrix": matrix,
            "summary": {"schemas": len(catalog["schemas"]), "fixtures": len(fixtures), "matrix_rows": len(matrix),
                        "backends": by_backend,
                        "statuses": dict(sorted(Counter(row["status"] for row in matrix).items()))},
            "interpretation": "Native Synaptik implementation gaps remain open. Python is independent reference validation only. Passing fixtures do not prove all types, attributes, arities, shapes, or values."}


def report_paths(values):
    paths = []
    for value in values:
        backend, separator, path = value.partition("=")
        if not separator or not backend or not path:
            raise ValueError(f"expected BACKEND=TSV: {value}")
        paths.append((backend, Path(path)))
    return paths


def _write_type_audit(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("schema", "backend", "port", "type", "status", "fixtures"))
        for row in report["matrix"]:
            for branch in row["branches"]:
                if branch["dimension"] == "type":
                    direction, position, _, _ = branch["id"].split("/", 3)
                    writer.writerow((row["schema"], row["backend"], f"{direction}/{position}", branch["expected"],
                                     branch["status"], json.dumps(branch["fixtures"])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    corpus = sub.add_parser("corpus", help="acquire pinned source/wheel fixtures without overwriting")
    corpus.add_argument("--output", required=True, type=Path)
    corpus.add_argument("--source", type=Path, help="clean git checkout at the pinned ONNX commit")
    catalog = sub.add_parser("catalog", help="enumerate all published schema history and types")
    catalog.add_argument("--output", required=True, type=Path)
    report = sub.add_parser("report", help="correlate exact fixture/stage evidence with schema history")
    report.add_argument("--catalog", required=True, type=Path)
    report.add_argument("--corpus", required=True, type=Path)
    report.add_argument("--result", action="append", required=True, metavar="BACKEND=TSV")
    report.add_argument("--overlay", action="append", default=[], metavar="BACKEND=TSV",
                        help="replace measured rows with subsequent matching fixture evidence")
    report.add_argument("--native-evidence", type=Path,
                        help="JUnit report directory from native authoring tests with independent oracle enabled")
    report.add_argument("--ir-evidence", type=Path, help="JUnit reports from independently checked early IR round trips")
    report.add_argument("--output", required=True, type=Path)
    report.add_argument("--tsv", required=True, type=Path)
    report.add_argument("--types-tsv", type=Path, help="audit each dtype branch and its validated fixture names")
    args = parser.parse_args(argv)
    try:
        pinned()
        if args.command == "corpus":
            result = acquire_corpus(args.output, args.source)
            print(json.dumps({"fixtures": result["fixture_count"], "files": len(result["files"]),
                              "generated_nodes": result["generated_node_count"]}, sort_keys=True))
        elif args.command == "catalog":
            result = make_catalog()
            args.output.parent.mkdir(parents=True, exist_ok=True)
            dump(args.output, result)
            print(json.dumps({"schemas": result["schema_count"]}, sort_keys=True))
        else:
            result = make_report(json.loads(args.catalog.read_text()), args.corpus,
                                 report_paths(args.result), report_paths(args.overlay), args.native_evidence, args.ir_evidence)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.tsv.parent.mkdir(parents=True, exist_ok=True)
            dump(args.output, result)
            with args.tsv.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
                writer.writerow(("schema", "backend", "status", "tested_fixtures", "missing_branches", "reason"))
                for row in result["matrix"]:
                    writer.writerow((row["schema"], row["backend"], row["status"],
                                     len(row["tested_fixtures"]),
                                     sum(b["status"] == "missing-test" for b in row["branches"]), row["reason"]))
            if args.types_tsv is not None:
                _write_type_audit(args.types_tsv, result)
            print(json.dumps(result["summary"], sort_keys=True))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
