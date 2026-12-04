"""Generate a targeted ai.onnx.ml audit corpus, separate from the pinned backend tests."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from onnx import MapProto, SequenceProto, TensorProto, helper, numpy_helper

from catalog import TOLERANCE, dump, inventory, pinned, sha256, source_identity

DOMAIN = "ai.onnx.ml"
F32, F64, I64, TEXT = TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.INT64, TensorProto.STRING
port = helper.make_tensor_value_info


def ml(op, inputs, output, **attrs):
    return helper.make_node(op, inputs, [output], domain=DOMAIN, **attrs)


def tensor(name, dtype, values):
    return numpy_helper.from_array(np.asarray(values, dtype=helper.tensor_dtype_to_np_dtype(dtype)), name)


def map_port(name, dtype):
    return helper.make_value_info(name, helper.make_map_type_proto(I64, helper.make_tensor_type_proto(dtype, [])))


def mapping(name, dtype, entries):
    return MapProto(name=name, key_type=I64, keys=list(entries), values=SequenceProto(
        elem_type=SequenceProto.TENSOR, tensor_values=[tensor("", dtype, value) for value in entries.values()]))


def write_fixtures(root):
    def save(name, inputs, outputs, nodes, feed, expected, *, additional=()):
        graph = helper.make_graph(nodes, name, inputs, outputs)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid(DOMAIN, 1)],
                                  ir_version=10)
        folder = root / "synaptik" / f"test_ml_audit_{name}"
        folder.mkdir(parents=True)
        (folder / "model.onnx").write_bytes(model.SerializeToString(deterministic=True))
        for index, (feed, expected) in enumerate(((feed, expected), *additional)):
            dataset = folder / f"test_data_set_{index}"
            dataset.mkdir()
            for prefix, ports, arrays in (("input", inputs, feed), ("output", outputs, expected)):
                for i, (info, value) in enumerate(zip(ports, arrays, strict=True)):
                    proto = value if info.type.HasField("map_type") else tensor(info.name, info.type.tensor_type.elem_type, value)
                    (dataset / f"{prefix}_{i}.pb").write_bytes(proto.SerializeToString(deterministic=True))

    save("castmap", [map_port("numbers", F32), map_port("positions", F32), map_port("words", TEXT)],
         [port("dense", F32, [3]), port("sparse", I64, [5]), port("text", TEXT, [2])],
         [ml("CastMap", ["numbers"], "dense"),
          ml("CastMap", ["positions"], "sparse", map_form="SPARSE", max_map=5, cast_to="TO_INT64"),
          ml("CastMap", ["words"], "text", cast_to="TO_STRING")],
         [mapping("numbers", F32, {2**53 + 1: 1.5, 2**53: 8., -4: -2.25}),
          mapping("positions", F32, {3: -2.75, 1: 3.75}), mapping("words", TEXT, {7: "猫", -11: "žába"})],
         [[-2.25, 8., 1.5], [0, 3, 0, -2, 0], ["žába", "猫"]])

    big = 2**53 + 1
    categories = {"cats_strings": ["žába", "猫"], "cats_int64s": [big, -7]}
    save("categorymapper", [port("words", TEXT, [2, 2]), port("codes", I64, [3])],
         [port("encoded", I64, [2, 2]), port("decoded", TEXT, [3])],
         [ml("CategoryMapper", ["words"], "encoded", default_int64=42, **categories),
          ml("CategoryMapper", ["codes"], "decoded", default_string="neznámé", **categories)],
         [[['猫', 'unknown'], ['žába', '']], [big, big - 1, -7]],
         [[[-7, 42], [big, 42]], ["žába", "neznámé", "猫"]])

    save("featurevectorizer", [port("short", F32, [2, 2]), port("long", F32, [2, 3])], [port("y", F32, [2, 5])],
         [ml("FeatureVectorizer", ["short", "long"], "y", inputdimensions=[3, 2])],
         [[[1, 2], [3, 4]], [[10, 20, 99], [30, 40, 98]]],
         [[[1, 2, 0, 10, 20], [3, 4, 0, 30, 40]]])

    save("imputer", [port("reals", F64, [2, 2]), port("ints", I64, [2, 2])],
         [port("replaced_reals", F64, [2, 2]), port("replaced_ints", I64, [2, 2])],
         [ml("Imputer", ["reals"], "replaced_reals", replaced_value_float=float("nan"), imputed_value_floats=[3., -2.]),
          ml("Imputer", ["ints"], "replaced_ints", replaced_value_int64=big, imputed_value_int64s=[-7])],
         [[[float("nan"), 5], [-4, float("nan")]], [[big, big - 1], [big + 1, big]]],
         [[[3, 5], [-4, -2]], [[-7, big - 1], [big + 1, -7]]])

    save("linearregressor", [port("x", F32, [2, 2])], [port("y", F32, [2, 2])],
         [ml("LinearRegressor", ["x"], "y", targets=2, coefficients=[1.5, -2., -3., .5], intercepts=[.25, 4.])],
         [[[2, 3], [-1, 4]]], [[[-2.75, -.5], [-9.25, 9.]]])

    norms = ("MAX", "L1", "L2")
    save("normalizer", [port("x", F32, [2, 2])], [port(norm, F32, [2, 2]) for norm in norms],
         [ml("Normalizer", ["x"], norm, norm=norm) for norm in norms],
         [[[-3, 4], [0, 0]]], [[[-.75, 1], [0, 0]], [[-3/7, 4/7], [0, 0]], [[-.6, .8], [0, 0]]])

    # Keep an all-negative row, a mixed row whose largest magnitude is negative, and a nonzero row with max == 0.
    save("normalizer_max_signed_formula", [port("x", F32, [1, 2])], [port("y", F32, [1, 2])],
         [ml("Normalizer", ["x"], "y", norm="MAX")], [[[-2, -1]]], [[[2, 1]]],
         additional=(
             ([[[-4, 3]]], [[[-4 / 3, 1]]]),
             ([[[-3, 0]]], [[[-3, 0]]]),
         ))

    save("scaler", [port("x", F32, [2, 2])], [port("per_feature", F32, [2, 2]), port("broadcast", F32, [2, 2])],
         [ml("Scaler", ["x"], "per_feature", offset=[1., 3.], scale=[-2., 0.]),
          ml("Scaler", ["x"], "broadcast", offset=[-2.], scale=[.5])],
         [[[3, 5], [0, 8]]], [[[-4, 0], [2, 0]], [[2.5, 3.5], [1, 5]]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    pinned()
    if output.exists():
        parser.error(f"refusing to overwrite existing corpus: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="onnx-ml-audit-", dir=output.parent) as temp:
        root = Path(temp) / "corpus"
        write_fixtures(root)
        fixtures = inventory(root)
        files = [{"path": path.relative_to(root).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size,
                  "role": "model" if path.suffix == ".onnx" else "dataset", "origin": "synaptik-ml-audit"}
                 for path in sorted(root.rglob("*")) if path.is_file()]
        dump(root / "manifest.json", {"format_version": 1, "source": source_identity(), "acquisition": "local-ml-audit",
                                      "tolerance": TOLERANCE, "fixtures": fixtures, "fixture_count": len(fixtures), "files": files})
        root.rename(output)
    print(f"Generated {len(fixtures)} targeted fixtures in {output}")


if __name__ == "__main__":
    main()
