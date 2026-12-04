#!/usr/bin/env python3
"""Generate a separate ONNX 1.23.2 corpus of representative dtype probes (not a full matrix)."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

from catalog import TOLERANCE, dump, inventory, pinned, sha256, source_identity


DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "build" / "onnx-type-probes"
ORACLE_EXCLUSIONS = {
    "GridSample": "STRING interpolation and out-of-bounds STRING zeros padding are excluded; "
                  "the pinned evaluator interpolates arithmetically and uses numeric zero for padding.",
    "QLinearMatMul": "Only integer pairs are used: the pinned evaluator casts operands to int32 "
                     "and uses numpy.iinfo for the output, which cannot model general FP8 pairs.",
    "BitCast": "Only schema-valid, equal-width pairs are used. NumPy storage itemsize alone does not "
               "certify an ONNX logical-width pair; FP6 is not in the pinned BitCast schema.",
    "PRelu/Einsum": "PRelu has no 8/16-bit integer branch; Einsum tests those narrower integers instead. "
                    "BFLOAT16 Einsum uses the conformance oracle's NumPy adapter.",
}


def tensor(name, dtype, values):
    return numpy_helper.from_array(np.asarray(values, dtype=helper.tensor_dtype_to_np_dtype(dtype)), name)


def port(value):
    return helper.make_tensor_value_info(value.name, value.data_type, value.dims)


def write_fixtures(root):
    node = helper.make_node

    def save(name, opset, nodes, inputs, output, *, intermediates=(), ir_version=10):
        name = f"test_type_probe_{name}"
        directory = root / "synaptik" / name
        graph = helper.make_graph(nodes, name, [port(value) for value in inputs], [port(output)],
                                  value_info=list(intermediates))
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=ir_version)
        onnx.checker.check_model(model, full_check=True)
        dataset = directory / "test_data_set_0"
        dataset.mkdir(parents=True)
        (directory / "model.onnx").write_bytes(model.SerializeToString(deterministic=True))
        for index, value in enumerate(inputs):
            (dataset / f"input_{index}.pb").write_bytes(value.SerializeToString(deterministic=True))
        (dataset / "output_0.pb").write_bytes(output.SerializeToString(deterministic=True))

    for dtype in (T.INT8, T.INT16, T.UINT8, T.UINT16, T.UINT32, T.UINT64, T.FLOAT16, T.BFLOAT16):
        # In the widest unsigned cases, the contraction result still has its high bit set.
        leading = {T.UINT32: 2**31, T.UINT64: 2**63}.get(dtype, 2)
        second = -3 if dtype in (T.INT8, T.INT16, T.FLOAT16, T.BFLOAT16) else 3
        save(f"einsum_{T.DataType.Name(dtype).lower()}", 28,
             [node("Einsum", ["a", "b"], ["out"], equation="ij,jk->ik")],
             [tensor("a", dtype, [[leading, second], [4, 1]]), tensor("b", dtype, [[1], [2]])],
             tensor("out", dtype, [[leading + (6 if second > 0 else -6)], [6]]), ir_version=14)

    for dtype, x, slope, expected in (
        (T.UINT32, [2**31, 2**32 - 1, 0], 3, [2**31, 2**32 - 1, 0]),
        (T.UINT64, [2**63, 2**64 - 1, 0], 3, [2**63, 2**64 - 1, 0]),
        (T.FLOAT16, [-4, 3, 0], .5, [-2, 3, 0]),
        (T.BFLOAT16, [-4, 3, 0], .5, [-2, 3, 0]),
    ):
        save(f"prelu_{T.DataType.Name(dtype).lower()}", 16,
             [node("PRelu", ["x", "slope"], ["out"])],
             [tensor("x", dtype, x), tensor("slope", dtype, slope)], tensor("out", dtype, expected))

    for dtype, lanes in (
        (T.UINT32, [2**32 - 1, 2, 2**31, 9, 1, 3]),
        (T.UINT64, [2**64 - 1, 2, 2**63 + 1, 9, 1, 3]),
        (T.INT8, [-128, 2, -3, 9, 1, 127]),
        (T.UINT16, [65535, 2, 32769, 9, 1, 3]),
        (T.FLOAT16, [-1.5, 2, .5, 9, 1, 3]),
        (T.BFLOAT16, [-1.5, 2, .5, 9, 1, 3]),
        (T.COMPLEX64, [-1 + 2j, 4, 3 - 1j, 9, 1, 3 + 2j]),
        (T.COMPLEX128, [-1 + 2j, 4, 3 - 1j, 9, 1, 3 + 2j]),
        (T.STRING, ["犬", "unused", "ž\0猫", "unused", "", "🙂"]),
    ):
        a, b, c, d, e, f = lanes
        # Broadcast the condition over rows, then gather the columns in order 2, 0, 1.
        save(f"where_gather_{T.DataType.Name(dtype).lower()}", 16,
             [node("Where", ["condition", "x", "fallback"], ["selected"]),
              node("Gather", ["selected", "indices"], ["out"], axis=1)],
             [tensor("condition", T.BOOL, [[True, False, True]]),
              tensor("x", dtype, [[a, b, c], [d, a, e]]), tensor("fallback", dtype, [[f, e, a], [e, f, b]]),
              tensor("indices", T.INT64, [-1, 0, 1])], tensor("out", dtype, [[c, a, e], [e, d, f]]),
             intermediates=[helper.make_tensor_value_info("selected", dtype, [2, 3])])

    for dtype in (T.COMPLEX64, T.COMPLEX128):
        for mode in ("nearest", "linear", "cubic"):
            # A symmetric center averages all four corners for both interpolators with border padding.
            values = [[1 + 2j, 3 - 2j], [-5 + 4j, 9 + 8j]]
            coordinates = [[[1, -1], [-1, 1], [0, 0]]]
            result = [3 - 2j, -5 + 4j, 1 + 2j if mode == "nearest" else 2 + 3j]
            save(f"grid_sample_{T.DataType.Name(dtype).lower()}_{mode}", 22,
                 [node("GridSample", ["x", "grid"], ["out"], mode=mode, align_corners=1, padding_mode="border")],
                 [tensor("x", dtype, [[values]]), tensor("grid", T.FLOAT, [coordinates])],
                 tensor("out", dtype, [[[result]]]), ir_version=11)

    save("grid_sample_string_nearest", 22,
         [node("GridSample", ["x", "grid"], ["out"], mode="nearest", align_corners=1, padding_mode="border")],
         [tensor("x", T.STRING, [[[["左上", "右上"], ["左下", "右下"]]]]),
          tensor("grid", T.FLOAT, [[[[1, -1], [-1, 1]]]])],
         tensor("out", T.STRING, [[[["右上", "左下"]]]]), ir_version=11)

    for dtype, bits_type, x, expected in (
        (T.FLOAT8E8M0, T.UINT8, [[.5, 1, 2], [4, 8, 16]], [[126, 129], [127, 130], [128, 131]]),
        (T.FLOAT4E2M1, T.UINT4, [[.5, 1, 1.5], [-2, -3, 6]], [[1, 12], [2, 13], [3, 7]]),
    ):
        # Verify movement and read back exact encoding lanes, not floating tolerances.
        save(f"transpose_bitcast_{T.DataType.Name(dtype).lower()}", 26,
             [node("Transpose", ["x"], ["transposed"], perm=[1, 0]),
              node("BitCast", ["transposed"], ["out"], to=bits_type)],
             [tensor("x", dtype, x)], tensor("out", bits_type, expected),
             intermediates=[helper.make_tensor_value_info("transposed", dtype, [3, 2])], ir_version=13)

    for dtype in (T.FLOAT4E2M1, T.FLOAT6E2M3, T.FLOAT6E3M2):
        save(f"dequantize_{T.DataType.Name(dtype).lower()}", 28,
             [node("DequantizeLinear", ["x", "scale"], ["out"], output_dtype=T.FLOAT)],
             [tensor("x", dtype, [1, -2, .5]), tensor("scale", T.FLOAT, 2)],
             tensor("out", T.FLOAT, [2, -4, 1]), ir_version=14)

    for dtype in (T.FLOAT6E2M3, T.FLOAT6E3M2):
        # Each column has distinct scales and zero points. Block size 2 leaves a partial final block on axis 0.
        save(f"dequantize_{T.DataType.Name(dtype).lower()}_blocked_zero_point", 28,
             [node("DequantizeLinear", ["x", "scale", "zero"], ["out"], axis=-2, block_size=2)],
             [tensor("x", dtype, [[1, -2], [-.5, 3.5], [2, -1.5], [5, 0], [-7, .25]]),
              tensor("scale", T.FLOAT, [[2, .5], [.25, 4], [.5, 2]]),
              tensor("zero", dtype, [[.5, -1], [-2, 1], [-4, .5]])],
             tensor("out", T.FLOAT, [[1, -.5], [-2, 2.25], [1, -10], [1.75, -4], [-1.5, -.5]]),
             ir_version=14)

    for a_type, b_type, y_type, a, b, az, bz, yz, result in (
        # (a - az) @ (b - bz) is -7, and the scale ratio is 1.
        (T.UINT8, T.INT8, T.UINT8, [6, 3], [-3, 1], 4, 0, 20, 13),
        # (a - az) @ (b - bz) is -1, and the scale ratio is 1.
        (T.INT8, T.UINT8, T.INT8, [-3, 2], [6, 5], -1, 4, -10, -11),
    ):
        inputs = [tensor("a", a_type, [a]), tensor("as", T.FLOAT, .5), tensor("az", a_type, az),
                  tensor("b", b_type, [[b[0]], [b[1]]]), tensor("bs", T.FLOAT, .5), tensor("bz", b_type, bz),
                  tensor("ys", T.FLOAT, .25), tensor("yz", y_type, yz)]
        pair = f"{T.DataType.Name(a_type).lower()}_{T.DataType.Name(b_type).lower()}"
        for version in (10, 21):
            suffix = f"opset10_{pair}" if version == 10 else pair
            save(f"qlinear_matmul_{suffix}", version,
                 [node("QLinearMatMul", [value.name for value in inputs], ["out"])],
                 inputs, tensor("out", y_type, [[result]]))

    # Four triples cover every pair of input/filter/output signedness, not all eight triples.
    # A 1x1 kernel makes the dot products independent of the convolution implementation.
    centered_x = np.array([-4, 1, 120], dtype=np.int32).reshape(1, 1, 1, 3)
    centered_w = np.array([5, -2], dtype=np.int32).reshape(2, 1, 1, 1)
    for x_type, w_type, y_type, channelwise, with_bias in (
        (T.UINT8, T.UINT8, T.UINT8, False, False),
        (T.UINT8, T.INT8, T.INT8, True, True),
        (T.INT8, T.UINT8, T.INT8, False, True),
        (T.INT8, T.INT8, T.UINT8, True, False),
    ):
        xz = 7 if x_type == T.UINT8 else -3
        wz = 17 if w_type == T.UINT8 else -5
        yz = 5 if y_type == T.UINT8 else -3
        offsets = np.array([wz, wz + 2]) if channelwise else np.array(wz)
        scales = np.array([.5, 2], dtype=np.float32) if channelwise else np.array(.5, dtype=np.float32)
        raw_w = centered_w + offsets.reshape((-1, 1, 1, 1))
        inputs = [tensor("x", x_type, centered_x + xz), tensor("xs", T.FLOAT, .5), tensor("xz", x_type, xz),
                  tensor("w", w_type, raw_w), tensor("ws", T.FLOAT, scales), tensor("wz", w_type, offsets),
                  tensor("ys", T.FLOAT, .5), tensor("yz", y_type, yz)]
        accum = centered_x * centered_w.reshape(1, 2, 1, 1)
        if with_bias:
            bias = np.array([0, -1], dtype=np.int32)
            inputs.append(tensor("bias", T.INT32, bias))
            accum += bias.reshape(1, 2, 1, 1)
        bounds = np.iinfo(helper.tensor_dtype_to_np_dtype(y_type))
        # QLinearConv's pinned oracle shifts before ties-to-even rounding. An odd
        # output zero point makes this distinguishable from QLinearMatMul's rule.
        result = np.clip(np.rint(accum * scales.reshape(1, -1, 1, 1) + yz), bounds.min, bounds.max)
        types = "_".join(T.DataType.Name(t).lower() for t in (x_type, w_type, y_type))
        save(f"qlinear_conv_{types}", 10, [node("QLinearConv", [value.name for value in inputs], ["out"])],
             inputs, tensor("out", y_type, result))


def generate(output):
    pinned()
    if output.exists():
        raise ValueError(f"refusing to overwrite existing corpus: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="onnx-type-probes-", dir=output.parent) as temporary:
        staged = Path(temporary) / "corpus"
        write_fixtures(staged)
        fixtures = inventory(staged)
        files = [{"path": p.relative_to(staged).as_posix(), "sha256": sha256(p), "bytes": p.stat().st_size,
                  "role": "model" if p.suffix == ".onnx" else "dataset", "origin": "synaptik-type-probe"}
                 for p in sorted(staged.rglob("*")) if p.is_file()]
        dump(staged / "manifest.json", {"format_version": 1, "source": source_identity(), "tolerance": TOLERANCE,
                                       "acquisition": "local dtype probes with manually derived outputs",
                                       "oracle_exclusions": ORACLE_EXCLUSIONS, "files": files,
                                       "fixtures": fixtures, "fixture_count": len(fixtures)})
        staged.rename(output)
    return len(fixtures)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="new corpus directory (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        count = generate(args.output)
    except (OSError, ValueError, onnx.checker.ValidationError, onnx.shape_inference.InferenceError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps({"fixtures": count, "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
