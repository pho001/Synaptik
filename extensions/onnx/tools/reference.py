#!/usr/bin/env python3
"""Independent ONNX conformance oracle. Tolerance policy: synaptik-onnx-v1."""
import argparse
from itertools import count
from math import ceil, prod
from pathlib import Path
import re
import sys

import numpy as np
import onnx
from onnx import numpy_helper
from onnx.external_data_helper import load_external_data_for_model
from onnx.reference import ReferenceEvaluator
from onnx.reference.ops.op_batch_normalization import BatchNormalization_6 as PinnedLegacyBatchNormalization
from onnx.reference.ops.op_cast import Cast_24 as PinnedCast
from onnx.reference.ops.op_center_crop_pad import CenterCropPad as PinnedCenterCropPad
from onnx.reference.ops.op_clip import Clip_6 as PinnedAttributeClip
from onnx.reference.ops.op_concat import Concat as PinnedConcat
from onnx.reference.ops.op_grid_sample import GridSample as PinnedGridSample
from onnx.reference.ops.op_hardmax import Hardmax as PinnedHardmax
from onnx.reference.ops.op_reshape import reshape_reference_implementation
from onnx.reference.ops.op_selu import Selu as PinnedSelu
from onnx.reference.ops.op_softmax import Softmax as PinnedSoftmax
from onnx.reference.op_run import OpRun, SparseTensor

import random_reference
from spatial_reference import (ConvTranspose, GlobalLpPool, LegacyNonSpatialBatchNormalization, LpPool,
                               MaxPool, MaxRoiPool, MaxUnpool)
from typed_reference import (CastMap, CategoryMapper, FeatureVectorizer, LabelEncoder, LinearRegressor,
                             Loop, Normalizer, Resize, Scan, TreeEnsembleRegressor, utf8_tensor)

TOLERANCE_VERSION = "synaptik-onnx-v1"
ABSOLUTE_TOLERANCE = 1e-7
RELATIVE_TOLERANCE = {"bfloat16": 2**-6, "float16": 2**-9, "float32": 1e-3, "float64": 1e-3}
# Same exact fixture allowlist as OnnxConformance.java; deterministic datasets still compare literally.
TRAINING_DROPOUT = re.compile(r"test_training_dropout(?:_default(?:_mask)?|_mask|_zero_ratio(?:_mask)?)?")
TOLERANCE_POLICY = {
    "version": TOLERANCE_VERSION, "atol": ABSOLUTE_TOLERANCE,
    "rtol_by_dtype": RELATIVE_TOLERANCE, "default_rtol": 1e-3,
    "equal_nan": True, "infinities": "same sign only", "non_floating": "exact",
    "operator_overrides": {}, "fixture_overrides": "recorded as upstream metadata; not applied",
    "random_policy": {
        "version": random_reference.POLICY,
        "scope": "standalone Bernoulli, Multinomial, RandomUniform/Normal and Like; named Bernoulli expansions",
        "comparison": "descriptor, endpoints and support; independent frequency and quantile counts",
        "minimum_count_samples": random_reference.MIN_SAMPLES, "count_allowance": "6 standard deviations + 8",
        "reference_evaluator": "NumPy operators for missing Multinomial and random scalar, precision and seed fixes",
    },
}


class UnsupportedFixture(ValueError):
    pass


class FixtureEvaluator(ReferenceEvaluator):
    """The pinned initializer loader treats SparseTensorProto as TensorProto."""

    def _init(self):
        sparse = [value for value in self.inits_ if isinstance(value, onnx.SparseTensorProto)]
        self.inits_ = [value for value in self.inits_ if not isinstance(value, onnx.SparseTensorProto)]
        super()._init()
        for proto in sparse:
            value = SparseTensor(numpy_helper.to_array(proto.values), numpy_helper.to_array(proto.indices), tuple(proto.dims))
            name = proto.values.name
            annotation = self.all_types_.get(name)
            self.rt_inits_[name] = value if annotation is not None and annotation.HasField("sparse_tensor_type") else dense_sparse(value)

    def _load_impl(self, node, input_types=None):
        version = self.opsets.get(node.domain, 0)
        if node.domain == "" and node.op_type == "And" and 1 <= version < 7:
            return LegacyAnd
        if node.domain == "" and node.op_type == "Clip" and 1 <= version < 6:
            return LegacyClip
        if node.domain == "" and node.op_type == "Concat" and 1 <= version < 4:
            return LegacyConcat
        if node.domain == "" and node.op_type == "Div" and 1 <= version < 7:
            return LegacyDiv
        if (node.domain == "" and node.op_type == "Dropout" and 1 <= version < 7
                and len(node.output) == 1 and any(a.name == "is_test" and a.i != 0 for a in node.attribute)):
            return LegacyInferenceDropout
        if (node.domain == "" and node.op_type == "Dropout" and version == 6
                and any(a.name == "ratio" and a.f == 0 for a in node.attribute)
                and not any(a.name == "is_test" and a.i != 0 for a in node.attribute)):
            return LegacyZeroRatioDropout
        if node.domain == "" and node.op_type == "Equal" and 1 <= version < 7:
            return LegacyEqual
        if node.domain == "" and node.op_type == "LogSoftmax" and version < 13:
            return LegacyLogSoftmax
        if node.domain == "" and node.op_type == "Mean" and version >= 8:
            return BroadcastMean
        if node.domain == "" and node.op_type == "Softmax" and 1 <= version < 13:
            return LegacySoftmax
        if node.domain == "" and node.op_type == "Selu" and 1 <= version < 6:
            return LegacySelu
        if node.domain == "" and node.op_type == "Reshape" and 1 <= version < 5:
            return LegacyReshape
        if (node.domain == "" and node.op_type == "BatchNormalization" and 1 <= version < 6
                and len(node.output) == 1 and any(a.name == "is_test" and a.i != 0 for a in node.attribute)
                and not any(a.name == "spatial" and a.i == 0 for a in node.attribute)):
            return LegacySpatialBatchNormalization
        if (node.domain == "" and node.op_type == "BatchNormalization" and 7 <= version < 9
                and len(node.output) == 1 and any(a.name == "spatial" and a.i == 0 for a in node.attribute)):
            return LegacyNonSpatialBatchNormalization
        return super()._load_impl(node, input_types)


class BroadcastMean(OpRun):
    """The pinned in-place sum cannot expand the first operand or hold a large half-precision sum."""

    def _run(self, *inputs):
        dtype = inputs[0].dtype
        work = np.float32 if dtype.name in ("float16", "bfloat16") else dtype
        total = inputs[0].astype(work, copy=False)
        for value in inputs[1:]:
            total = total + value.astype(work, copy=False)
        return ((total / len(inputs)).astype(dtype, copy=False),)


class LegacySpatialBatchNormalization(PinnedLegacyBatchNormalization):
    """The pinned evaluator has no schema binding for opset 1 spatial inference."""

    op_schema = onnx.defs.get_schema("BatchNormalization", 1)

    def _run(self, *inputs, consumed_inputs=None, **attrs):
        return super()._run(*inputs, **attrs)


class LegacyAnd(OpRun):
    """Pre-7 And can align the right operand on a nontrailing axis."""

    op_schema = onnx.defs.get_schema("And", 1)

    def _run(self, a, b, axis=None, broadcast=0):
        return (np.logical_and(a, legacy_rhs(a, b, axis, broadcast, "And")),)


class LegacyClip(PinnedAttributeClip):
    """Use the original attribute schema with the pinned attribute-based Clip kernel."""

    op_schema = onnx.defs.get_schema("Clip", 1)

    def _run(self, data, min=None, max=None, consumed_inputs=None):
        limit = float(np.finfo(np.float32).max)
        return super()._run(data, min=-limit if min is None else min, max=limit if max is None else max)


class LegacyConcat(PinnedConcat):
    """The earliest Concat defaults to axis 1; newer schemas require an explicit axis."""

    op_schema = onnx.defs.get_schema("Concat", 1)

    def _run(self, *inputs, axis=None):
        return super()._run(*inputs, axis=1 if axis is None else axis)


class LegacyInferenceDropout(OpRun):
    """An explicit pre-7 test-mode attribute makes the single output an identity."""

    op_schema = onnx.defs.get_schema("Dropout", 1)

    def _run(self, x, ratio=None, is_test=None, consumed_inputs=None):
        return (x,)


class LegacySelu(PinnedSelu):
    """Use the original rounded alpha and gamma rather than the more precise opset-6 defaults."""

    op_schema = onnx.defs.get_schema("Selu", 1)

    def _run(self, x, alpha=None, gamma=None, consumed_inputs=None):
        return super()._run(x, alpha=alpha, gamma=gamma)


class LegacyZeroRatioDropout(OpRun):
    """The pinned evaluator has no version 6 training mask in the input dtype."""

    op_schema = onnx.defs.get_schema("Dropout", 6)

    def _run(self, x, ratio=None, is_test=None):
        return (x, np.ones_like(x)) if len(self.onnx_node.output) == 2 else (x,)


def legacy_rhs(a, b, axis, broadcast, name):
    if not broadcast:
        if a.shape != b.shape:
            raise ValueError(f"{name} requires identical shapes with broadcast disabled")
        return b
    if b.size == 1:
        return b.reshape(())
    axis = a.ndim - b.ndim if axis is None else axis
    stop = axis + b.ndim
    if axis < 0 or stop > a.ndim or a.shape[axis:stop] != b.shape:
        raise ValueError(f"{name} broadcast requires a matching contiguous span of the left shape")
    return b.reshape((1,) * axis + b.shape + (1,) * (a.ndim - stop))


class LegacyDiv(OpRun):
    """Pre-7 Div aligns the divisor to an explicit axis of the dividend."""

    op_schema = onnx.defs.get_schema("Div", 1)

    def _run(self, a, b, axis=None, broadcast=0, consumed_inputs=None):
        divisor = legacy_rhs(a, b, axis, broadcast, "Div")
        return (np.divide(a, divisor),)


class LegacyEqual(OpRun):
    """Old Equal aligns the smaller operand at the specified axis, not always at the end."""

    op_schema = onnx.defs.get_schema("Equal", 1)

    def _run(self, a, b, axis=None, broadcast=0):
        return (np.equal(a, legacy_rhs(a, b, axis, broadcast, "Equal")),)


class LegacyLogSoftmax(OpRun):
    """Opsets before 13 normalize the entire flattened suffix, not one axis."""

    op_schema = onnx.defs.get_schema("LogSoftmax", 11)

    def _run(self, x, axis=1):
        axis %= x.ndim
        rows = x.astype(np.float64, copy=False).reshape(prod(x.shape[:axis]), prod(x.shape[axis:]))
        normalizer = np.logaddexp.reduce(rows, axis=1, keepdims=True, initial=-np.inf)
        return ((rows - normalizer).reshape(x.shape).astype(x.dtype),)


class LegacySoftmax(PinnedSoftmax):
    """Normalize each flattened suffix, retaining the original output shape."""

    op_schema = onnx.defs.get_schema("Softmax", 11)

    def _run(self, x, axis=1):
        rows = x.reshape(prod(x.shape[:axis]), prod(x.shape[axis:]))
        result, = super()._run(rows, axis=1)
        return (result.reshape(x.shape),)


class LegacyReshape(OpRun):
    """Opsets before 5 supply the shape as an attribute, not a second input."""

    op_schema = onnx.defs.get_schema("Reshape", 1)

    def _run(self, data, shape, consumed_inputs=None):
        return (reshape_reference_implementation(data, np.asarray(shape, dtype=np.int64)),)


class ZipMap(OpRun):
    """Zip each score row with its class labels; ONNX 1.23.2 has no reference implementation."""
    op_domain = "ai.onnx.ml"

    def _run(self, data, classlabels_int64s=None, classlabels_strings=None):
        labels = classlabels_int64s if classlabels_int64s is not None else classlabels_strings
        rows = np.atleast_2d(data)
        if rows.ndim != 2 or labels is None or len(labels) != rows.shape[1]:
            raise ValueError("ZipMap label count differs from the number of scores")
        return ([{name: np.asarray(score) for name, score in zip(labels, row, strict=True)} for row in rows],)


class OptionalBox(list):
    # The pinned evaluator accepts lists but rejects None as a node result.
    # Mark the wrapper so a present empty sequence is distinct from absence.
    def copy(self):
        return OptionalBox(self)


def optional_member(value):
    return value[0] if isinstance(value, OptionalBox) else value


class Optional(OpRun):
    def _run(self, x=None, type=None):  # noqa: A002 - ONNX attribute name
        return (OptionalBox([x]),)


class OptionalHasElement(OpRun):
    def _run(self, x=None):
        return (np.array(optional_member(x) is not None),)


class OptionalGetElement(OpRun):
    def _run(self, x):
        value = optional_member(x)
        if value is None:
            raise ValueError("The requested optional input has no value.")
        return (value,)



class SequenceMap(OpRun):
    """The pinned evaluator pairs only the special two-input case and fails on empty sequences."""

    def need_context(self):
        return True

    def _run(self, input_sequence, *additional_inputs, body=None, context=None, attributes=None, bindings=None):
        args = (input_sequence, *additional_inputs)
        size = len(input_sequence)
        if any(isinstance(arg, list) and len(arg) != size for arg in additional_inputs):
            raise ValueError("SequenceMap input sequences must have equal length")
        columns = tuple([] for _ in body.output_names)
        feed = dict(context or {})
        for row in range(size):
            for name, arg in zip(body.input_names, args, strict=True):
                feed[name] = arg[row] if isinstance(arg, list) else arg
            for column, value in zip(columns, self._run_body(feed, attributes=attributes, bindings=bindings), strict=True):
                column.append(value)
        return columns

def unwrap_optionals(value, declared):
    if declared.HasField("optional_type"):
        value = optional_member(value)
        return None if value is None else unwrap_optionals(value, declared.optional_type.elem_type)
    if isinstance(value, OptionalBox):
        raise TypeError("An optional cannot be published through a non-optional port")
    if declared.HasField("sequence_type") and isinstance(value, list):
        return [unwrap_optionals(item, declared.sequence_type.elem_type) for item in value]
    if declared.HasField("map_type") and isinstance(value, dict):
        return {key: unwrap_optionals(item, declared.map_type.value_type) for key, item in value.items()}
    if (declared.HasField("tensor_type") and declared.tensor_type.elem_type == onnx.TensorProto.STRING
            and isinstance(value, (np.ndarray, np.str_)) and value.dtype.kind == "U"):
        # The pinned evaluator returns a NumPy Unicode scalar for scalar StringConcat.
        # ONNX uses the same STRING type for Unicode arrays and object storage.
        return np.asarray(value, dtype=object)
    return value


class GatherElements(OpRun):
    """ONNX 1.23.2's evaluator rejects legal smaller non-axis index extents."""

    def _run(self, data, indices, axis=0):
        if data.ndim != indices.ndim or not -data.ndim <= axis < data.ndim:
            raise ValueError("GatherElements needs equal ranks and an in-range axis")
        axis %= data.ndim
        if any(i != axis and count > data.shape[i] for i, count in enumerate(indices.shape)):
            raise ValueError("GatherElements indices exceed a non-axis extent")
        crop = tuple(slice(None) if i == axis else slice(count) for i, count in enumerate(indices.shape))
        return (np.take_along_axis(data[crop], indices, axis=axis),)


class Pad(OpRun):
    """Crop before extending; the pinned evaluator passes negative widths to numpy.pad."""

    def _run(self, data, pads, constant_value=None, axes=None, mode="constant"):
        selected = list(range(data.ndim)) if axes is None else [int(axis) for axis in axes]
        begins, ends = np.split(pads, 2)
        crop = [slice(None)] * data.ndim
        widths = [(0, 0)] * data.ndim
        for axis, begin, end in zip(selected, begins, ends, strict=True):
            stop = data.shape[axis] + min(int(end), 0)
            crop[axis] = slice(max(0, -int(begin)), stop)
            widths[axis] = (max(0, int(begin)), max(0, int(end)))
        cropped = data[tuple(crop)]
        if not any(left or right for left, right in widths):
            return (cropped,)
        default = "" if data.dtype.kind in "OSU" else 0
        options = {"constant_values": default if constant_value is None else constant_value.item()} if mode == "constant" else {}
        return (np.pad(cropped, widths, mode=mode, **options),)


class CenterCropPad(PinnedCenterCropPad):
    """Use the schema function's implicit Pad value for strings, not NumPy object zero."""

    def _run(self, input_data, shape, axes=None):
        if input_data.dtype.kind not in "OSU":
            return super()._run(input_data, shape, axes)
        selected = range(input_data.ndim) if axes is None else axes
        crop = [slice(None)] * input_data.ndim
        widths = [(0, 0)] * input_data.ndim
        for axis, size in zip(selected, shape, strict=True):
            old, size = input_data.shape[axis], int(size)
            remove, add = max(old - size, 0), max(size - old, 0)
            crop[axis] = slice(remove // 2, old - (remove + 1) // 2)
            widths[axis] = (add // 2, (add + 1) // 2)
        return (np.pad(input_data[tuple(crop)], widths, constant_values=""),)


def reduction_axes(data, axes, noop):
    axes = () if axes is None else tuple(map(int, axes))
    return axes if axes or noop else tuple(range(data.ndim))


class ReduceMean(OpRun):
    """Avoid fixed-width sum overflow and float64 rounding for integral data."""

    def _run(self, data, axes=None, keepdims=1, noop_with_empty_axes=0):
        axes = reduction_axes(data, axes, noop_with_empty_axes)
        keep = bool(keepdims)
        if not np.issubdtype(data.dtype, np.integer):
            return (np.asarray(np.mean(data, axis=axes, keepdims=keep, dtype=data.dtype)),)
        count = prod(data.shape[axis] for axis in axes)
        if count == 0:
            # The ONNX result of an empty mean is undefined.
            return (np.asarray(np.mean(data, axis=axes, keepdims=keep, dtype=data.dtype)),)
        total = np.asarray(np.sum(data, axis=axes, keepdims=keep, dtype=object), dtype=object)
        quotient = np.where(total < 0, -((-total) // count), total // count)
        return (quotient.astype(data.dtype),)


class ReduceLogSumExp(OpRun):
    """The pinned evaluator computes -inf - -inf for an all-negative-infinity slice."""

    def _run(self, data, axes=None, keepdims=1, noop_with_empty_axes=0):
        axes = reduction_axes(data, axes, noop_with_empty_axes)
        work = data.astype(np.float64, copy=False)
        result = np.logaddexp.reduce(work, axis=axes, initial=-np.inf, keepdims=bool(keepdims))
        return (np.asarray(result, dtype=data.dtype),)


class Det(OpRun):
    """NumPy's linear algebra does not accept half or bfloat16 arrays."""

    def _run(self, data):
        work = data.astype(np.float32) if data.dtype.name in ("float16", "bfloat16") else data
        return (np.asarray(np.linalg.det(work), dtype=data.dtype),)


class Einsum(OpRun):
    """NumPy's einsum does not accept bfloat16 arrays."""

    def _run(self, *data, equation=None):
        work = tuple(x.astype(np.float32) for x in data) if data[0].dtype.name == "bfloat16" else data
        return (np.asarray(np.einsum(equation, *work), dtype=data[0].dtype),)


def public_inputs(model):
    # IR3 requires initializer declarations as inputs, but they are saved state.
    # IR4+ declarations are public overridable inputs and must not be removed.
    initializers = {t.name for t in model.graph.initializer}
    initializers.update(t.values.name for t in model.graph.sparse_initializer)
    return [v for v in model.graph.input if model.ir_version >= 4 or v.name not in initializers]


def fixture_input_ports(model, directory):
    ports = public_inputs(model)
    initializer_names = {t.name for t in model.graph.initializer} | {t.values.name for t in model.graph.sparse_initializer}
    required = [value for value in ports if value.name not in initializer_names]
    if len(required) != len(ports):
        files = {p.name for p in directory.glob("input_*.pb")}
        if files == {f"input_{i}.pb" for i in range(len(required))}:
            return required
    return ports


def type_signature(t, dimension):
    kind = t.WhichOneof("value")
    if kind in ("tensor_type", "sparse_tensor_type"):
        value = getattr(t, kind)
        shape = None if not value.HasField("shape") else tuple(map(dimension, value.shape.dim))
        return kind, value.elem_type, shape
    if kind in ("sequence_type", "optional_type"):
        return kind, type_signature(getattr(t, kind).elem_type, dimension)
    if kind == "map_type":
        return kind, t.map_type.key_type, type_signature(t.map_type.value_type, dimension)
    raise UnsupportedFixture(f"Unsupported declared type: {kind}")


def signature(model, unspecified_outputs=False):
    ids, symbols = count(), {}

    def dimension(dim):
        if dim.HasField("dim_value"):
            return dim.dim_value
        # Compare the equality constraints across both input and output ports,
        # without requiring identical spelling of symbolic names.
        name = dim.dim_param
        if not name:
            return ("dynamic", next(ids))
        if name not in symbols:
            symbols[name] = next(ids)
        return ("dynamic", symbols[name])

    def output_dimension(dim):
        if unspecified_outputs and dim.WhichOneof("value") is None:
            return ("unspecified",)
        return dimension(dim)

    return (tuple((v.name, type_signature(v.type, dimension)) for v in public_inputs(model)),
            tuple((v.name, type_signature(v.type, output_dimension)) for v in model.graph.output))


def check_signature(original, exported):
    before, after = signature(original, unspecified_outputs=True), signature(exported)
    forward, reverse = {}, {}

    def compatible(expected, actual):
        if expected == ("unspecified",):
            # An anonymous result extent constrains neither its size nor another port.
            return isinstance(actual, int) or isinstance(actual, tuple) and actual[:1] == ("dynamic",)
        if isinstance(expected, tuple) and expected[:1] == ("dynamic",):
            if not isinstance(actual, tuple) or actual[:1] != ("dynamic",):
                return False
            return forward.setdefault(expected, actual) == actual and reverse.setdefault(actual, expected) == expected
        if isinstance(expected, tuple):
            return (isinstance(actual, tuple) and len(expected) == len(actual)
                    and all(compatible(a, b) for a, b in zip(expected, actual)))
        return expected == actual

    if not compatible(before, after):
        raise ValueError(f"Public names/order/types/shapes changed: {before!r} != {after!r}")
    if len(original.training_info) != len(exported.training_info):
        raise ValueError("Number of training algorithms changed")


def check(export, source):
    onnx.checker.check_model(str(export), full_check=True)
    check_signature(onnx.load(source, load_external_data=False), onnx.load(export, load_external_data=False))


def decode(proto, declared, base):
    kind = declared.WhichOneof("value")
    if kind == "tensor_type":
        result = (utf8_tensor(proto) if proto.data_type == onnx.TensorProto.STRING
                  else numpy_helper.to_array(proto, base_dir=str(base)))
    elif kind == "sparse_tensor_type":
        result = SparseTensor(numpy_helper.to_array(proto.values, base_dir=str(base)),
                              numpy_helper.to_array(proto.indices, base_dir=str(base)), tuple(proto.dims))
    elif kind == "map_type":
        mapping = declared.map_type
        if proto.key_type != mapping.key_type or not proto.HasField("values"):
            raise ValueError("Map protobuf key type or values differ from graph declaration")
        if proto.key_type == onnx.TensorProto.STRING:
            if proto.keys:
                raise ValueError("Map protobuf contains unexpected integer keys")
            keys = [key.decode("utf-8") for key in proto.string_keys]
        else:
            if proto.string_keys:
                raise ValueError("Map protobuf contains unexpected string keys")
            keys = list(proto.keys)
            if proto.key_type == onnx.TensorProto.UINT64:
                keys = [key & (2**64 - 1) for key in keys]
        if len(set(keys)) != len(keys):
            raise ValueError("Map protobuf repeats a key")
        element = onnx.helper.make_sequence_type_proto(mapping.value_type)
        result = dict(zip(keys, decode(proto.values, element, base), strict=True))
    elif kind == "sequence_type":
        element = declared.sequence_type.elem_type
        fields = {"tensor_type": (onnx.SequenceProto.TENSOR, "tensor_values"),
                  "sparse_tensor_type": (onnx.SequenceProto.SPARSE_TENSOR, "sparse_tensor_values"),
                  "sequence_type": (onnx.SequenceProto.SEQUENCE, "sequence_values"),
                  "map_type": (onnx.SequenceProto.MAP, "map_values"),
                  "optional_type": (onnx.SequenceProto.OPTIONAL, "optional_values")}
        child = element.WhichOneof("value")
        if child not in fields:
            raise UnsupportedFixture(f"Unsupported sequence element type: {child}")
        code, field = fields[child]
        if proto.elem_type != code:
            raise ValueError("Sequence protobuf element type differs from graph declaration")
        result = [decode(v, element, base) for v in getattr(proto, field)]
    elif kind == "optional_type":
        element = declared.optional_type.elem_type
        if proto.elem_type == onnx.OptionalProto.UNDEFINED:
            return None
        fields = {"tensor_type": (onnx.OptionalProto.TENSOR, "tensor_value"),
                  "sparse_tensor_type": (onnx.OptionalProto.SPARSE_TENSOR, "sparse_tensor_value"),
                  "sequence_type": (onnx.OptionalProto.SEQUENCE, "sequence_value"),
                  "map_type": (onnx.OptionalProto.MAP, "map_value"),
                  "optional_type": (onnx.OptionalProto.OPTIONAL, "optional_value")}
        child = element.WhichOneof("value")
        if child not in fields:
            raise UnsupportedFixture(f"Unsupported optional element type: {child}")
        code, field = fields[child]
        if proto.elem_type != code or not proto.HasField(field):
            raise ValueError("Optional protobuf element type/value differs from graph declaration")
        result = decode(getattr(proto, field), element, base)
    else:
        raise UnsupportedFixture(f"Unsupported fixture value type: {kind}")
    validate_value(result, declared)
    return result


def validate_value(value, declared):
    kind = declared.WhichOneof("value")
    if kind == "optional_type":
        if value is not None:
            validate_value(value, declared.optional_type.elem_type)
    elif kind == "sequence_type":
        if not isinstance(value, list):
            raise TypeError("Expected sequence value")
        for item in value:
            validate_value(item, declared.sequence_type.elem_type)
    elif kind == "map_type":
        if not isinstance(value, dict):
            raise TypeError("Expected a map")
        mapping = declared.map_type
        if mapping.key_type == onnx.TensorProto.STRING:
            if any(not isinstance(key, str) for key in value):
                raise TypeError("Expected string map keys")
        else:
            bounds = np.iinfo(onnx.helper.tensor_dtype_to_np_dtype(mapping.key_type))
            if any(not isinstance(key, (int, np.integer)) or not bounds.min <= key <= bounds.max for key in value):
                raise TypeError("Map key outside its declared integer range")
        for item in value.values():
            validate_value(item, mapping.value_type)
    elif kind in ("tensor_type", "sparse_tensor_type"):
        if kind == "sparse_tensor_type" and not isinstance(value, SparseTensor):
            raise TypeError("Expected sparse reference value")
        tensor = getattr(declared, kind)
        expected = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type))
        if value.dtype != expected:
            raise ValueError(f"Declared dtype {expected}, actual {value.dtype}")
        if tensor.HasField("shape"):
            dims = tensor.shape.dim
            if len(value.shape) != len(dims) or any(d.HasField("dim_value") and d.dim_value != n
                                                    for d, n in zip(dims, value.shape)):
                raise ValueError(f"Declared shape differs from actual {value.shape}")
    else:
        raise UnsupportedFixture(f"Unsupported reference value type: {kind}")


def values(directory, prefix, declarations):
    files = {p.name for p in directory.glob(prefix + "*.pb")}
    expected = {f"{prefix}{i}.pb" for i in range(len(declarations))}
    if files != expected:
        raise ValueError(f"{directory}: {prefix} files: missing {sorted(expected-files)}, extra {sorted(files-expected)}")
    classes = {"tensor_type": onnx.TensorProto, "sequence_type": onnx.SequenceProto,
               "optional_type": onnx.OptionalProto, "sparse_tensor_type": onnx.SparseTensorProto, "map_type": onnx.MapProto}
    result = []
    for i, declaration in enumerate(declarations):
        kind = declaration.type.WhichOneof("value")
        if kind not in classes:
            raise UnsupportedFixture(f"Unsupported fixture declaration: {kind}")
        proto = classes[kind]()
        proto.ParseFromString((directory / f"{prefix}{i}.pb").read_bytes())
        name = proto.values.name if kind == "sparse_tensor_type" else proto.name
        if name and name != declaration.name:
            raise ValueError(f"Dataset port name {name!r} differs from {declaration.name!r}")
        result.append(decode(proto, declaration.type, directory))
    return result


def dense_sparse(value):
    result = np.full(value.shape, "", dtype=value.dtype) if value.dtype.kind in "OSU" else np.zeros(value.shape, dtype=value.dtype)
    indices = value.indices
    if indices.ndim == 1:
        result.flat[indices] = value.values
    elif indices.ndim == 2 and indices.shape[1] == len(value.shape):
        result[tuple(indices.T)] = value.values
    else:
        raise ValueError("Malformed sparse indices")
    return result


def sparse_indices(value):
    index = value.indices
    if index.ndim == 1:
        return index
    if index.ndim != 2 or index.shape[1] != len(value.shape):
        raise ValueError("Malformed sparse indices")
    if index.shape[0] == 0 or not value.shape:
        return np.zeros(index.shape[0], dtype=np.int64)
    return np.ravel_multi_index(tuple(index.T), value.shape)


def compare(expected, actual):
    if expected is None or actual is None:
        if expected is not None or actual is not None:
            raise ValueError("Optional presence differs")
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError("Sequence length/type differs")
        for a, b in zip(expected, actual):
            compare(a, b)
        return
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise ValueError("Map keys differ")
        for key in expected:
            compare(expected[key], np.asarray(actual[key]) if isinstance(actual[key], np.generic) else actual[key])
        return
    if isinstance(expected, SparseTensor):
        if not isinstance(actual, SparseTensor) or expected.shape != actual.shape:
            raise ValueError("Sparse value type/shape differs")
        compare(sparse_indices(expected), sparse_indices(actual))
        compare(expected.values, actual.values)
        return
    if not isinstance(actual, np.ndarray) or expected.dtype != actual.dtype or expected.shape != actual.shape:
        raise ValueError(f"Output dtype/shape differs: expected {expected.dtype}/{expected.shape}, actual {getattr(actual, 'dtype', type(actual))}/{getattr(actual, 'shape', None)}")
    if np.issubdtype(expected.dtype, np.complexfloating):
        compare(expected.real, actual.real)
        compare(expected.imag, actual.imag)
        return
    floating = np.issubdtype(expected.dtype, np.floating) or expected.dtype.name.startswith(("bfloat16", "float4", "float6", "float8"))
    if not floating:
        if not np.array_equal(expected, actual):
            raise ValueError("Exact integer/bool/string output differs")
        return
    relative = RELATIVE_TOLERANCE.get(expected.dtype.name, TOLERANCE_POLICY["default_rtol"])
    # Equal signed infinities pass, NaNs match only NaNs, signed zeros compare equal.
    a, b = expected.astype(np.float64), actual.astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        equal = (a == b) | (np.isnan(a) & np.isnan(b)) | (
            np.isfinite(a) & np.isfinite(b) & (np.abs(a-b) <= ABSOLUTE_TOLERANCE + relative*np.abs(a)))
    if not np.all(equal):
        raise ValueError(f"Floating output differs ({TOLERANCE_VERSION})")


def training_dropout_fixture(source, original, inputs, outputs):
    if source.parent.parent.name != "node" or TRAINING_DROPOUT.fullmatch(source.parent.name) is None:
        return False
    nodes = original.graph.node
    if len(nodes) != 1 or len(inputs) != 3 or len(outputs) not in (1, 2):
        return False
    node = nodes[0]
    return (node.domain == "" and node.op_type == "Dropout"
            and list(node.input) == [port.name for port in inputs]
            and list(node.output) == [port.name for port in outputs]
            and [port.type.tensor_type.elem_type for port in inputs]
            == [onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT, onnx.TensorProto.BOOL])


def compare_training_dropout(data, ratio, actual):
    """Validate the transfer function and a binomial bound without reproducing any RNG."""
    output = actual[0]
    if output.shape != data.shape or output.dtype != data.dtype:
        raise ValueError("Dropout output dtype/shape differs")
    if not np.all(np.isfinite(data)):
        raise ValueError("Expected finite Dropout fixture input")
    if len(actual) == 2:
        keep = actual[1]
        if keep.shape != data.shape or keep.dtype != np.bool_:
            raise ValueError("Dropout mask dtype/shape differs")
        sampled, dropped = keep.size, np.count_nonzero(~keep)
    else:
        keep = output != 0
        # Without a mask, zeros in X reveal nothing about the random draw.
        sampled = np.count_nonzero(data)
        dropped = np.count_nonzero((data != 0) & ~keep)
    if np.any(output[~keep | (data == 0)] != 0):
        raise ValueError("Expected zero Dropout output for dropped or zero inputs")
    expected = np.where(keep, data.astype(np.float64) / (1 - ratio), 0).astype(data.dtype)
    compare(expected, output)
    mean = sampled * ratio
    if abs(dropped - mean) > 4 * np.sqrt(mean * (1 - ratio)):
        raise ValueError(f"Dropout rate differs: dropped {dropped}/{sampled}, ratio {ratio}")


class Cast(PinnedCast):
    """Translate legacy dtype names and parse six-bit formats via a standard real dtype."""

    def _run(self, x, to=None, saturate=None, round_mode=None):
        if isinstance(to, str):
            to = onnx.TensorProto.DataType.Value(to)
        if x.dtype.kind in "OSU" and to in (onnx.TensorProto.FLOAT6E2M3, onnx.TensorProto.FLOAT6E3M2):
            x = x.astype(np.float64)
        return super()._run(x, to=to, saturate=saturate, round_mode=round_mode)


class Flatten(OpRun):
    """Compute both products explicitly; NumPy cannot infer -1 beside a zero dimension."""

    def _run(self, x, axis=1):
        if not -x.ndim <= axis <= x.ndim:
            raise ValueError(f"Flatten axis {axis} is outside the input rank {x.ndim}")
        return (x.reshape(prod(x.shape[:axis]), prod(x.shape[axis:])),)


class Hardmax(PinnedHardmax):
    """Opsets before 13 select one maximum over the flattened trailing dimensions."""

    def _run(self, x, axis=None):
        opsets = self.run_params["opsets"]
        if opsets.get("", opsets.get("ai.onnx", 13)) >= 13:
            return super()._run(x, axis=axis)
        if not x.size:
            return (x,)
        if axis is None:
            axis = self.axis if any(attr.name == "axis" for attr in self.onnx_node.attribute) else 1
        if axis < 0:
            axis += x.ndim
        rows = x.reshape(prod(x.shape[:axis]), -1)
        result, = super()._run(rows, axis=1)
        return (result.reshape(x.shape),)


class GridSample(PinnedGridSample):
    """Translate the 2-D interpolation names used before opset 20."""

    def _run(self, x, grid, mode=None, padding_mode=None, align_corners=None):
        opsets = self.run_params["opsets"]
        if opsets.get("", opsets.get("ai.onnx", 20)) < 20:
            mode = mode or self.mode
            mode = {"bilinear": "linear", "bicubic": "cubic"}.get(mode, mode)
        return super()._run(x, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)


def evaluator(model):
    return FixtureEvaluator(model, new_ops=[GatherElements, Pad, CenterCropPad, ReduceMean, ReduceLogSumExp, Det, Einsum, Loop, Scan, Resize,
                                           Cast, ConvTranspose, Flatten, GlobalLpPool, GridSample, Hardmax, LpPool, MaxPool, MaxRoiPool, MaxUnpool,
                                           Optional, OptionalHasElement, OptionalGetElement, SequenceMap, ZipMap, CastMap, CategoryMapper,
                                           FeatureVectorizer, LabelEncoder, LinearRegressor, Normalizer, TreeEnsembleRegressor,
                                           *random_reference.REFERENCE_OPS])


def run(export, source):
    original, exported = onnx.load(source, load_external_data=False), onnx.load(export)
    check_signature(original, exported)
    inputs, outputs = public_inputs(original), list(original.graph.output)
    training_dropout = training_dropout_fixture(source, original, inputs, outputs)
    random_law = random_reference.fixture(source, original, inputs, outputs)
    execute = evaluator(exported)
    datasets = sorted(p for p in source.parent.iterdir() if p.is_dir() and p.name.startswith("test_data_set_"))
    if not datasets:
        raise ValueError("No local datasets")
    for directory in datasets:
        supplied = fixture_input_ports(original, directory)
        feed = values(directory, "input_", supplied)
        expected = values(directory, "output_", outputs)
        actual = execute.run([v.name for v in outputs], dict(zip((v.name for v in supplied), feed, strict=True)))
        if len(actual) != len(expected):
            raise ValueError("Output arity differs")
        actual = [unwrap_optionals(got, declaration.type) for declaration, got in zip(outputs, actual)]
        for declaration, got in zip(outputs, actual):
            validate_value(got, declaration.type)
        if random_law is not None:
            random_reference.compare(random_law, feed, expected[0], actual[0])
        elif training_dropout and bool(feed[2]) and 0 < float(feed[1]) < 1:
            compare_training_dropout(feed[0], float(feed[1]), actual)
        else:
            for want, got in zip(expected, actual):
                compare(want, got)
    return len(datasets)


def splitmix_word(key, position):
    word = (1 << 64) - 1
    z = (key + 0x9E3779B97F4A7C15 * (position + 1)) & word
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & word
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & word
    return z ^ (z >> 31)


def native_fixture(case):
    """Public contracts and analytical samples specified independently of the emitted graph."""
    f = onnx.TensorProto.FLOAT
    i = onnx.TensorProto.INT64
    b = onnx.TensorProto.BOOL
    d = onnx.TensorProto.DOUBLE

    def tensor(dtype, *shape):
        return "tensor_type", dtype, shape

    def array(value, dtype=np.float32):
        return np.asarray(value, dtype=dtype)

    if case == "sequence-map-optional-loop":
        floats = ("sequence_type", tensor(f))
        flags = ("sequence_type", tensor(b))
        carry = ("optional_type", floats)
        inputs = (("a", floats), ("b", floats), ("bias", tensor(f)), ("limit", tensor(i)),
                  ("enabled", tensor(b)), ("initial", carry))
        outputs = (("sums", floats), ("gt_rows", flags), ("final_state", carry))
        return (inputs, outputs), [
            (([array(1), array(3)], [array(2), array(1)], array(1), array(2, np.int64),
              array(True, bool), OptionalBox([None])),
             ([array(4), array(5)], [array(False, bool), array(True, bool)], [array(1), array(1)])),
            (([], [], array(1), array(0, np.int64), array(True, bool), OptionalBox([[]])),
             ([], [], [])),
        ]
    if case == "native-packed-optional-control":
        optional = ("optional_type", ("sequence_type", tensor(f)))
        inputs = (("point", optional), ("limit", tensor(i)), ("x", tensor(f)))
        outputs = (("value", tensor(f)), ("dx", tensor(f)))
        datasets = []
        for members, limit, x in ((None, 0, 4), (None, 2, 4), ([5], 0, 4), ([], 1, -3)):
            if limit:
                value, dx = 2 * x, 2
            elif members is None:
                value, dx = x * x, 2 * x
            else:
                value, dx = 2 * members[-1], 0
            wire = None if members is None else [array(item) for item in members]
            datasets.append(((OptionalBox([wire]), array(limit, np.int64), array(x)), (array(value), array(dx))))
        return (inputs, outputs), datasets
    if case == "scaler-linear-classifier":
        inputs = (("features", tensor(f, 3, 2)),)
        outputs = (("label", tensor(i, 3)), ("scores", tensor(f, 3, 2)))
        return (inputs, outputs), [
            ((array([[2, 1], [0, -1], [1, -1]]),),
             (array([2**54 + 3, -(2**63) + 3, -(2**63) + 3], np.int64),
              array([[-1, 1], [2, -2], [0, 0]]))),
        ]
    if case == "native-dynamic-linear-classifier":
        batch, features = ("dynamic", 0), ("dynamic", 1)
        inputs = (("features", tensor(d, batch, features)),)
        outputs = (("label", tensor(i, batch)), ("scores", tensor(f, batch, 2)))
        weights = array([1., 0., 1., .5], np.float64)
        labels = array([-(2 ** 63) + 3, 2 ** 54 + 3], np.int64)
        datasets = []
        for x in (array([[16777216., 1.]], np.float64),
                  array([[1., 7., 2., 6.], [-4., 7., 1., 0.]], np.float64), np.empty((0, 2), np.float64)):
            raw = x @ weights.reshape(-1, x.shape[1]).T
            scores = np.column_stack((-raw[:, 0], raw[:, 0])).astype(np.float32) if raw.shape[1] == 1 else raw
            datasets.append(((x,), (labels[np.argmax(scores, axis=1)], scores.astype(np.float32))))
        return (inputs, outputs), datasets
    if case == "native-rebound-fitted-labels":
        rows = ("dynamic", 0)
        text = onnx.TensorProto.STRING
        inputs = (("words", tensor(text, rows, 2)),)
        outputs = (("codes", tensor(i, rows, 2)), ("labels", tensor(text, rows, 2)))
        key, fallback, wide = "猫\0", "e\u0301\0", (1 << 56) + 3
        data = np.array([[key, ""], ["unknown", key]], dtype=object)
        expected_codes = np.array([[wide, -3], [-3, wide]], dtype=np.int64)
        expected_labels = np.array([[key, fallback], [fallback, key]], dtype=object)
        return (inputs, outputs), [
            ((data,), (expected_codes, expected_labels)),
            ((data[:0],), (expected_codes[:0], expected_labels[:0])),
        ]
    if case == "native-svm":
        inputs = (("features", tensor(f, 3, 2)),)
        outputs = (("label", tensor(i, 3)), ("scores", tensor(f, 3, 2)))
        features = array([[0, 1], [-2, 1], [1, 1]])
        # Linear kernels against [1,0] and [-1,0], with coefficients [+1,-1] and zero bias.
        margin = 2 * features[:, 0]
        labels = np.where(margin > 0, np.int64(2**54 + 1), np.int64(99))
        return (inputs, outputs), [((features,), (labels, np.column_stack((-margin, margin))))]
    if case == "native-tree-member-routing":
        rows = ("dynamic", 0)
        inputs = (("features", tensor(d, rows, 1)),)
        outputs = (("scores", tensor(d, rows, 2)),)
        datasets = []
        for values in ([2., 0., np.nextafter(2., np.inf), np.nan, np.inf, -3.], [-0.], []):
            x = np.asarray(values, dtype=np.float64)
            # Nonmembers take both false leaves; members take both true leaves.
            # Missing values take the first true and the second false leaf, both for target 0.
            scores = np.tile([-2., -3.], (len(x), 1))
            scores[np.isin(x, [-0., 2.])] = [4., 8.]
            scores[np.isnan(x)] = [4. - 2., 0.]
            datasets.append(((x[:, None],), (scores,)))
        return (inputs, outputs), datasets
    if case == "native-svm-rbf-regression":
        inputs = (("features", tensor(f, 4, 2)),)
        outputs = (("scores", tensor(f, 4, 1)),)
        features = array([[1, 0], [-1, 2], [0, 1], [2, 0]])
        supports = array([[1, 0], [-1, 2]], np.float64)
        squared_distances = np.sum((features[:, None, :] - supports[None, :, :]) ** 2, axis=2)
        scores = np.exp(-.5 * squared_distances) @ array([[1.5], [-.75]], np.float64) + .25
        return (inputs, outputs), [((features,), (scores.astype(np.float32),))]
    if case == "native-optimizer-transitions":
        inputs = (("rate", tensor(f)), ("step", tensor(i)),
                  ("x32", tensor(f, 2)), ("x64", tensor(d, 2)),
                  ("g32", tensor(f)), ("g64", tensor(d)),
                  ("v32", tensor(f, 2)), ("v64", tensor(d, 2)),
                  ("h32", tensor(f, 2)), ("h64", tensor(d, 2)))
        bases = ("ada_x", "ada_h", "adam_x", "adam_v", "adam_h", "nesterov_x", "nesterov_v",
                 "standard_x", "standard_v")
        outputs = tuple((base + width, tensor(dtype, 2))
                        for base in bases for width, dtype in (("32", f), ("64", d)))
        p, q = array([2, -3]), array([4, -1.5], np.float64)
        gf, gd = array(-.5), array(1e-8, np.float64)
        vf, vd = array([.5, -.25]), array([0, .001], np.float64)
        hf, hd = array([3, .25]), array([0, .25], np.float64)
        rate = array(.125)

        def transitions(x, gradient, velocity, history, step):
            alpha, beta, eps = map(float, map(np.float32, (.9, .999, 1e-6)))
            work = x.astype(np.float64)
            accum = history + float(gradient)**2
            first = alpha * velocity + (1 - alpha) * float(gradient)
            second = beta * history + (1 - beta) * float(gradient)**2
            corrected = 1 if step == 0 else np.sqrt(1 - beta**step) / (1 - alpha**step)
            regularized = float(gradient) + .125 * work
            momentum = .5 * velocity + (1 if step == 0 else .25) * regularized
            return tuple(np.asarray(a, dtype=x.dtype) for a in (
                work - float(rate) * gradient / (np.sqrt(accum) + eps), accum,
                work - float(rate) * corrected * first / (np.sqrt(second) + eps), first, second,
                work - float(rate) * (regularized + .5 * momentum), momentum,
                work - float(rate) * momentum, momentum))

        return (inputs, outputs), [
            ((rate, array(step, np.int64), p, q, gf, gd, vf, vd, hf, hd),
             tuple(item for group in zip(transitions(p, gf, vf, hf, step),
                                         transitions(q, gd, vd, hd, step), strict=True) for item in group))
            for step in (0, 3)]
    if case == "neural-losses":
        inputs = (("p", tensor(d, 2)), ("t", tensor(d, 2)), ("logits", tensor(d, 2, 3)),
                  ("dense", tensor(d, 2, 3)), ("labels", tensor(i, 2)))
        outputs = (("mse", tensor(d)), ("dense_loss", tensor(d, 2)), ("dense_mean", tensor(d)),
                   ("index_loss", tensor(d, 2)), ("index_mean", tensor(d)))
        ln3 = np.log(3)
        return (inputs, outputs), [
            ((array([3, -2], np.float64), array([1, 1], np.float64),
              array([[np.nan, np.inf, -np.inf], [0, 0, 0]], np.float64),
              array([[0, -0.0, 0], [2, 1, 0]], np.float64), array([-(2**63), 2], np.int64)),
             (array(6.5, np.float64), array([0, 3 * ln3], np.float64), array(1.5 * ln3, np.float64),
              array([0, ln3], np.float64), array(ln3, np.float64))),
        ]
    if case == "neural-rank32-attention":
        data, weights = (1,) * 30 + (2, 1), (1,) * 30 + (2, 2)
        inputs = (("q", tensor(d, *data)), ("k", tensor(d, *data)), ("v", tensor(d, *data)),
                  ("mask", tensor(b, *weights)))
        outputs = (("output", tensor(d, *data)), ("weights", tensor(d, *weights)),
                   ("dq", tensor(d, *data)), ("dk", tensor(d, *data)), ("dv", tensor(d, *data)))
        zero = np.zeros(data, dtype=np.float64)
        return (inputs, outputs), [
            ((zero, zero, array([2, np.nan], np.float64).reshape(data), array([True, False, False, False], bool).reshape(weights)),
             (array([2, 0], np.float64).reshape(data), array([1, 0, 0, 0], np.float64).reshape(weights),
              zero, zero, array([1, 0], np.float64).reshape(data))),
        ]
    if case == "neural-symbolic-attention-batches":
        a, bdim, joined = (("dynamic", slot) for slot in range(3))
        inputs = (("q", tensor(d, a, 2, 1)), ("k", tensor(d, 1, 2, 1)), ("v", tensor(d, bdim, 2, 1)))
        outputs = (("output", tensor(d, joined, 2, 1)), ("weights", tensor(d, joined, 2, 2)))
        zero = np.zeros((1, 2, 1), dtype=np.float64)
        values = array([2, 6, 4, 8, -4, 0], np.float64).reshape(3, 2, 1)
        causal = array([[1, 0], [.5, .5]], np.float64)
        empty = np.empty((0, 2, 1), dtype=np.float64)
        return (inputs, outputs), [
            ((zero, zero, values), (causal @ values, np.broadcast_to(causal, (3, 2, 2)))),
            ((empty, zero, np.full_like(zero, np.nan)), (empty, np.empty((0, 2, 2), dtype=np.float64))),
        ]
    if case == "neural-attention":
        inputs = (("q", tensor(d, 2, 1)), ("k", tensor(d, 3, 1)), ("v", tensor(d, 2, 3, 1)),
                  ("mask", tensor(b, 1, 2, 3)))
        outputs = (("output", tensor(d, 2, 2, 1)), ("weights", tensor(d, 2, 2, 3)))
        return (inputs, outputs), [
            ((array([[1], [np.nan]], np.float64), array([[0], [np.nan], [0]], np.float64),
              array([[[2], [np.nan], [np.inf]], [[5], [np.nan], [np.inf]]], np.float64),
              array([[[True, True, True], [False, False, True]]], bool)),
             (array([[[2], [0]], [[5], [0]]], np.float64),
              array([[[1, 0, 0], [0, 0, 0]], [[1, 0, 0], [0, 0, 0]]], np.float64))),
        ]
    if case == "native-flex-attention":
        query_type, kv_type, modifier_type = tensor(f, 1, 2, 1, 1), tensor(f, 1, 1, 2, 1), tensor(d, 1, 1, 1, 2)
        inputs = tuple((f"input_{index}", signature) for index, signature in
                       enumerate((query_type, kv_type, kv_type, modifier_type, modifier_type)))
        outputs = tuple((f"output_{index}", signature) for index, signature in
                        enumerate((query_type, modifier_type, modifier_type, kv_type)))
        values = array([2, 8]).reshape(1, 1, 2, 1)
        bias = array([0, np.log(3)], np.float64).reshape(1, 1, 1, 2)
        multiplier = array([2, 1], np.float64).reshape(1, 1, 1, 2)

        def evaluate(query_heads, keys):
            query, key = array(query_heads).reshape(1, 2, 1, 1), array(keys).reshape(1, 1, 2, 1)
            scores = query.astype(np.float64) @ key.astype(np.float64).swapaxes(-2, -1) + bias
            exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
            probabilities = exp / exp.sum(axis=-1, keepdims=True)
            weighted = probabilities * multiplier
            result = weighted @ values
            d_probability = values.swapaxes(-2, -1) * multiplier
            d_bias = probabilities * (d_probability - result)
            d_multiplier = probabilities * values.swapaxes(-2, -1)
            d_value = weighted.sum(axis=1, keepdims=True).swapaxes(-2, -1)
            return ((query, key, values, bias, multiplier),
                    (result.astype(np.float32), d_bias.sum(axis=1, keepdims=True),
                     d_multiplier.sum(axis=1, keepdims=True), d_value.astype(np.float32)))

        return (inputs, outputs), [evaluate([0, 0], [0, 0]), evaluate([1, -1], [.5, -.25])]
    if case == "native-sequence-pack-layout":
        inputs = (("sequence", ("sequence_type", ("tensor_type", f, None))),)
        outputs = (("data", tensor(f, ("dynamic", 0))),) + tuple(
            (name, tensor(i, ("dynamic", position))) for position, name in
            enumerate(("lane_offsets", "dimensions", "shape_offsets"), 1))
        rows = [array(7), np.empty((0, 3), dtype=np.float32), array([[-0.0, 13]])]
        return (inputs, outputs), [
            ((rows,), (array([7, -0.0, 13]),) +
             tuple(array(part, np.int64) for part in ([0, 1, 1, 3], [0, 3, 1, 2], [0, 0, 2, 4]))),
            (([],), (array([]),) + tuple(array(part, np.int64) for part in ([0], [], [0]))),
        ]
    if case == "native-sequence-unpack":
        sequence = ("sequence_type", ("tensor_type", f, None))
        inputs = (("sequence", sequence), ("gradient", tensor(f, ("dynamic", 0), ("dynamic", 1))))
        outputs = (("members", sequence),)
        rows = [array(7), np.empty((0, 3), dtype=np.float32), array([[11, 13]])]
        grad = array([[5, 7, 11], [13, 17, 19]])
        def unpack(packed):
            return [packed[:, 0], packed[:, 1:1].reshape(len(packed), 0, 3),
                    packed[:, 1:].reshape(len(packed), 1, 2)]
        return (inputs, outputs), [
            ((rows, grad), (unpack(grad),)),
            ((rows, grad[:0]), (unpack(grad[:0]),)),
            (([], grad[:, :0]), ([],)),
        ]
    if case == "native-sequence-addresses":
        inputs = (("sequence", ("sequence_type", ("tensor_type", f, None))), ("offset", tensor(i)))
        outputs = (("addresses", ("sequence_type", ("tensor_type", i, None))),)
        rows = [array(7), np.empty((0, 3), dtype=np.float32), array([[11, 13]])]
        maximum = 2**63 - 1
        expected = [array(maximum - 2, np.int64), np.empty((0, 3), dtype=np.int64),
                    array([[maximum - 1, maximum]], np.int64)]
        return (inputs, outputs), [((rows, array(maximum - 2, np.int64)), (expected,)),
                                   (([], array(maximum, np.int64)), ([],))]
    if case == "native-sequence-jacobians":
        sequence = ("sequence_type", ("tensor_type", f, None))
        inputs = (("point", sequence), ("position", tensor(i)))
        outputs = (("selected", sequence), ("stacked", sequence))
        def jacobians(rows, position):
            width = rows[0].size
            identity = np.eye(width, dtype=np.float32)
            labels = np.arange(len(rows))
            selected = [identity * (position % len(rows) == j) for j in labels]
            stacked = [identity[:, None, :] * (labels[None, :, None] == j) for j in labels]
            return (rows, array(position, np.int64)), (selected, stacked)
        return (inputs, outputs), [jacobians([array([3, 7]), array([11, 17])], -1),
                                   jacobians([array([]), array([])], 0)]
    if case == "native-sequence-map-jacobians":
        sequence = ("sequence_type", ("tensor_type", f, None))
        inputs = (("rows", sequence), ("scale", tensor(f)))
        outputs = (("drows", sequence), ("dscale", tensor(f, ("dynamic", 0))))
        datasets = []
        for rows, scale in (([array([2, -1]), np.empty((0, 3), np.float32), array(5)], 3), ([], 9)):
            flat = np.concatenate([row.reshape(-1) for row in rows]) if rows else array([])
            dx = np.eye(flat.size, dtype=np.float32) * scale + 2 * flat
            members = []
            start = 0
            for row in rows:
                end = start + row.size
                members.append(dx[:, start:end].reshape((flat.size, *row.shape)))
                start = end
            datasets.append(((rows, array(scale)), (members, flat)))
        return (inputs, outputs), datasets
    if case == "native-axis-scatter-add-f16":
        value = tensor(onnx.TensorProto.FLOAT16, 2, 2)
        inputs = (("data", value), ("indices", tensor(onnx.TensorProto.INT32, 2)), ("updates", value))
        outputs = (("result", value),)
        data = array([[1, -0.0], [2, -0.0]], np.float16)
        positions = array([0, 0], np.int32)
        updates = array([[2**-11, 2**-11], [2**-10, 2**-10]], np.float16)
        expected = data.copy()
        expected[:, 0] = data[:, 0].astype(np.float32) + updates.sum(axis=1, dtype=np.float32)
        return (inputs, outputs), [((data, positions, updates), (expected,))]
    if case == "native-checked-iota":
        inputs = (("length", tensor(i)),)
        outputs = (("indices", tensor(i, ("dynamic", 0))),)
        return (inputs, outputs), [((array(n, np.int64),), (np.arange(n, dtype=np.int64),)) for n in (5, 0, 2)]
    if case == "native-checked-expand":
        data = tensor(f, ("dynamic", 0), 3)
        inputs = (("data", data), ("requested", tensor(i, 2)))
        outputs = (("result", data),)
        values = array([[-0., 2., 3.], [4., 5., 6.]])
        return (inputs, outputs), [((values[:n], array([n, 1], np.int64)), (values[:n],)) for n in (2, 0)]
    if case == "native-checked-tuple-width":
        inputs = (("tuples", tensor(i, ("dynamic", 0), ("dynamic", 1))),)
        outputs = (("checked", tensor(i, ("dynamic", 0), 2)),)
        tuples = array([[-2**63, -1], [3, 2**63 - 1]], np.int64)
        return (inputs, outputs), [((tuples[:n],), (tuples[:n],)) for n in (2, 0)]
    if case == "native-strict-one-hot":
        n = ("dynamic", 0)
        signature = ((("indices", tensor(i, n)),), (("mask", tensor(onnx.TensorProto.BOOL, n, 3)),))
        classes = np.eye(3, dtype=bool)
        return signature, [((indices,), (classes[indices],)) for indices in (array([2, 0, 2], np.int64), array([], np.int64))]
    if case == "native-checked-reverse":
        f8 = onnx.TensorProto.FLOAT8E5M2
        dtype = onnx.helper.tensor_dtype_to_np_dtype(f8)
        frame = tensor(f8, ("dynamic", 0), 1, ("dynamic", 1))
        inputs = (("frames", frame), ("lengths", tensor(i, ("dynamic", 2))))
        outputs = (("result", frame),)
        raw = np.array([0x80, 0x7d, 0x3c, 0xfc, 0x7e, 0], np.uint8).reshape(3, 1, 2)
        want = raw.copy()
        want[:, :, 0] = raw[::-1, :, 0]
        want[:2, :, 1] = raw[1::-1, :, 1]
        return (inputs, outputs), [((raw.view(dtype), array([3, 2], np.int64)), (want.view(dtype),)),
                                   ((raw[:0].view(dtype), array([0, 0], np.int64)), (raw[:0].view(dtype),))]
    if case == "native-runtime-pad-adjoints":
        matrix = tensor(f, 2, 3)
        inputs = (("data", matrix), ("fill", tensor(f)), ("pads", tensor(i, 2)), ("axis", tensor(i, 1)),
                  ("seed", tensor(f, ("dynamic", 0), ("dynamic", 1))))
        outputs = (("d_constant", matrix), ("d_fill", tensor(f)), ("d_edge", matrix))
        source = array([[1, 2, 3], [4, 5, 6]])
        datasets = []
        for axis, (left, right), seed in ((-1, (-1, 2), array([[1, 2, 3, 4], [5, 6, 7, 8]])),
                                          (0, (1, -1), array([[-1, 2, 7], [-2, 4, 8]]))):
            selected = axis % source.ndim
            first, stop = max(0, -left), source.shape[selected] + min(0, right)
            constant, nearest = np.zeros_like(source), np.zeros_like(source)
            fill_grad = 0.0
            for index in np.ndindex(seed.shape):
                address = first + index[selected] - max(0, left)
                if first <= address < stop:
                    constant[index[:selected] + (address,) + index[selected + 1:]] += seed[index]
                else:
                    fill_grad += seed[index]
                address = min(stop - 1, max(first, address))
                nearest[index[:selected] + (address,) + index[selected + 1:]] += seed[index]
            datasets.append(((source, array(9), array([left, right], np.int64), array([axis], np.int64), seed),
                             (constant, array(fill_grad), nearest)))
        return (inputs, outputs), datasets
    if case == "native-runtime-slice-tile-adjoints":
        matrix = tensor(f, 2, 4)
        inputs = (("data", matrix), *((name, tensor(i, 1)) for name in ("starts", "ends", "axes", "steps")),
                  ("repeats", tensor(i, 2)), ("seed", tensor(f, ("dynamic", 0), ("dynamic", 1))))
        outputs = (("selected", tensor(f, ("dynamic", 2), ("dynamic", 3))), ("dx", matrix))
        source = np.arange(1, 9, dtype=np.float32).reshape(2, 4)
        datasets = []
        for start, end, axis, step, repeats in ((-1, -2**63, -1, -2, (1, 2)), (0, 1, 0, 1, (2, 1)),
                                                (3, 1, 1, 1, (2, 1))):
            selected = [slice(None)] * source.ndim
            selected[axis] = slice(start, end, step)
            selected = tuple(selected)
            addresses = np.arange(source.size).reshape(source.shape)
            routed = np.tile(addresses[selected], repeats)
            seed = np.arange(1, routed.size + 1, dtype=np.float32).reshape(routed.shape)
            gradient = np.zeros_like(source)
            np.add.at(gradient.ravel(), routed, seed)
            datasets.append(((source, *(array([v], np.int64) for v in (start, end, axis, step)),
                              array(repeats, np.int64), seed), (np.tile(source[selected], repeats), gradient)))
        return (inputs, outputs), datasets
    if case == "native-runtime-axis-normalization":
        flat = tensor(f, 8)
        inputs = (("data", flat), ("sizes", tensor(i, ("dynamic", 0))), ("scale", tensor(f, ("dynamic", 1))))
        outputs = (("layer", flat), ("rms", flat), ("mean", tensor(f, ("dynamic", 2))), ("dx", flat))
        source = array([1, 3, 1, 3, 2, 6, 2, 6])
        datasets = []
        for sizes, scale in (((2, 4), array([2])), ((2, 2, 2), array([2, -1]))):
            data = source.reshape(sizes)
            axes = (-2, -1)
            mean = np.mean(data, axis=axes, keepdims=True)
            centered = data - mean
            sigma = np.sqrt(np.mean(centered**2, axis=axes, keepdims=True) + 3)
            rms = np.sqrt(np.mean(data**2, axis=axes, keepdims=True) + 3)
            seed = np.broadcast_to(scale, sizes)
            dx_layer = (seed - seed.mean(axis=axes, keepdims=True)
                        - centered * (seed * centered).mean(axis=axes, keepdims=True) / sigma**2) / sigma
            dx_rms = seed / rms - data * (seed * data).mean(axis=axes, keepdims=True) / rms**3
            datasets.append(((source, array(sizes, np.int64), scale),
                             tuple(value.ravel() for value in (centered / sigma * scale, data / rms * scale, mean, dx_layer + dx_rms))))
        return (inputs, outputs), datasets
    if case == "native-encoded-padding":
        n = ("dynamic", 0)
        inputs, outputs = [("pads", tensor(i, 2))], []
        datasets = [([np.array([2, -1], np.int64)], []), ([np.array([2, 0], np.int64)], [])]
        for slot, (kind, codes, fill) in enumerate(((onnx.TensorProto.FLOAT8E5M2, [0x80, 0x7d, 0x7e], 0x7f),
                                                    (onnx.TensorProto.FLOAT6E2M3, [0x20, 0x1f, 0x3e], 0x20))):
            dtype = onnx.helper.tensor_dtype_to_np_dtype(kind)
            inputs.extend(((f"data{slot}", tensor(kind, n)), (f"fill{slot}", tensor(kind))))
            for name in ("fixed", "boundary", "runtime"):
                outputs.append((f"{name}{slot}", tensor(kind, ("dynamic", 2 if name == "runtime" else 1))))
            for size, (feed, expect) in zip((3, 0), datasets, strict=True):
                data = np.array(codes[:size], np.uint8)
                fill_code = np.array(fill, np.uint8)
                feed.extend([data.view(dtype), fill_code.view(dtype)])
                fixed = np.pad(data, (1, 2), constant_values=fill).view(dtype)
                dynamic = np.pad(data[:-1] if size else data, (2, 0), constant_values=fill).view(dtype)
                expect.extend((fixed, fixed, dynamic))
        return (tuple(inputs), tuple(outputs)), [(tuple(feed), tuple(expect)) for feed, expect in datasets]
    if case == "native-strict-runtime-extent":
        inputs = (("flat", tensor(i, 6)), ("dims", tensor(i, ("dynamic", 0))))
        outputs = (("extent", tensor(i)),)
        flat = np.arange(1, 7, dtype=np.int64)
        return (inputs, outputs), [
            ((flat, array(sizes, np.int64)), (array(flat.reshape(sizes).shape[-2], np.int64),))
            for sizes in ((2, 3), (1, 3, 2))
        ]
    if case == "native-strict-axis-gather":
        n = ("dynamic", 0)
        inputs = (("data", tensor(i, n, 3)), ("positions", tensor(onnx.TensorProto.INT32, 2)))
        outputs = (("picked", tensor(i, n, 2)),)
        data = array([[11, 13, 17], [19, 23, 29]], np.int64)
        positions = array([2, 0], np.int32)
        return (inputs, outputs), [((data[:rows], positions), (data[:rows, positions],)) for rows in (2, 0)]
    if case == "native-strict-vector-gather":
        inputs = (("data", tensor(i, ("dynamic", 0))), ("positions", tensor(onnx.TensorProto.INT32, 2)))
        outputs = (("picked", tensor(i, 2)),)
        data = array([11, 13, 17], np.int64)
        positions = array([2, 0], np.int32)
        return (inputs, outputs), [((data, positions), (data[positions],))]
    if case == "native-strict-gather-nd":
        w = ("dynamic", 0)
        inputs = (("data", tensor(i, 2, 3, w)), ("indices", tensor(onnx.TensorProto.INT32, 2, 2, 1)))
        outputs = (("picked", tensor(i, 2, 2, w)),)
        data = np.arange(1, 13, dtype=np.int64).reshape(2, 3, 2)
        indices = array([2, 0, 1, 2], np.int32).reshape(2, 2, 1)
        return (inputs, outputs), [
            ((data[..., :width], indices), (data[np.arange(2)[:, None], indices[..., 0], :width],))
            for width in (2, 0)
        ]
    if case == "native-prefix-update":
        inputs = (("base", tensor(f, ("dynamic", 0), 3)),
                  ("patch", tensor(f, ("dynamic", 1), ("dynamic", 2))))
        outputs = (("result", tensor(f, ("dynamic", 0), 3)),)
        nan = array(0x7fc0002a, np.uint32).view(np.float32)
        base = array([[-0.0, nan, 1], [2, nan, 3], [4, 5, 6]])
        patch = array([[-0.0], [7]])
        expected = base.copy()
        expected[1:3, 1:2] = patch
        return (inputs, outputs), [((base, patch), (expected,)),
                                    ((base, np.empty((0, 2), np.float32)), (base,))]
    if case == "native-strided-update":
        batch, width = ("dynamic", 0), ("dynamic", 1)
        base_type = tensor(f, 3, batch, width)
        inputs = (("base", base_type), ("patch", tensor(f, 2, batch, 2)))
        outputs = (("result", base_type),)
        base = np.arange(15, dtype=np.float32).reshape(3, 1, 5)
        base.flat[0] = array(0x7fc0002a, np.uint32).view(np.float32)
        base.flat[1] = -0.0
        patch = array([101, -0.0, 103, 104]).reshape(2, 1, 2)
        expected = base.copy()
        expected[np.ix_([0, 2], [0], [4, 2])] = patch
        empty, empty_patch = base[:, :0], patch[:, :0]
        return (inputs, outputs), [((base, patch), (expected,)), ((empty, empty_patch), (empty,))]
    if case in ("native-batched-scatter", "native-batched-scatter-dynamic"):
        batch, feature, index_batch = ("dynamic", 0), ("dynamic", 1), ("dynamic", 2)
        queries = ("dynamic", 3) if case.endswith("-dynamic") else 2
        data = tensor(f, batch, 3, feature)
        indices = tensor(onnx.TensorProto.INT32, index_batch, queries, 1)
        inputs = (("base", data), ("replace", indices), ("add", indices),
                  ("patch", tensor(f, index_batch, queries, feature)),
                  ("whole", tensor(onnx.TensorProto.INT32, index_batch, 0)))
        outputs = (("replaced", data), ("added", data), ("entire", data))
        base = np.arange(1, 13, dtype=np.float32).reshape(2, 3, 2)
        base[0, 0, 0] = -0.0
        replace = np.array([[2, 0], [1, 2]], np.int32)
        add = np.array([[2, 2], [0, 0]], np.int32)
        patch = np.array([[[1, 10], [2, 20]], [[3, 30], [4, 40]]], np.float32)
        whole = np.empty((2, 0), np.int32)
        replaced, added = base.copy(), base.copy()
        rows = np.arange(2)[:, None]
        replaced[rows, replace] = patch
        np.add.at(added, (rows, add), patch)
        datasets = [((base, replace[..., None], add[..., None], patch, whole), (replaced, added, -base)),
                    ((base[..., :0], replace[..., None], add[..., None], patch[..., :0], whole),
                     (replaced[..., :0], added[..., :0], -base[..., :0]))]
        if case.endswith("-dynamic"):
            datasets.append(((base, replace[:, :0, None], add[:, :0, None], patch[:, :0], whole), (base, base, -base)))
        return (inputs, outputs), datasets
    if case.startswith("native-exact-scatter-extrema-"):
        storage = case.removeprefix("native-exact-scatter-extrema-")
        code, words, infinity, max_nan, min_nan = {
            "float8-e4m3": (onnx.TensorProto.FLOAT8E4M3FN, np.uint8, 0x7e, 0xff, 0x7f),
            "float8-e5m2": (onnx.TensorProto.FLOAT8E5M2, np.uint8, 0x7c, 0xff, 0x7f),
            "float16": (onnx.TensorProto.FLOAT16, np.uint16, 0x7c00, 0xffff, 0x7fff),
            "bfloat16": (onnx.TensorProto.BFLOAT16, np.uint16, 0x7f80, 0xffff, 0x7fff),
            "float32": (f, np.uint32, 0x7f800000, 0x7fffffff, 0xffffffff),
            "float64": (d, np.uint64, 0x7ff0000000000000, 0x7fffffffffffffff, 0xffffffffffffffff),
        }[storage]
        dtype = onnx.helper.tensor_dtype_to_np_dtype(code)
        sign = 1 << (np.dtype(words).itemsize * 8 - 1)
        data = array([sign, 0, 1, sign | 1, infinity | (1 if words == np.uint8 else 7),
                      sign | infinity | (3 if words == np.uint8 else 13)], words).view(dtype)
        updates = array([0, sign, sign, infinity | (3 if words == np.uint8 else 11), 0, 0], words).view(dtype)
        indices = array([0, 1, 2, 3, 4, 0], np.int32)

        def reduce(maximum):
            result = data.copy()
            raw, new = result.view(words), updates.view(words)
            for lane, dest in enumerate(indices):
                a, b = float(result[dest]), float(updates[lane])
                if np.isnan(a) or np.isnan(b):
                    raw[dest] = max_nan if maximum else min_nan
                elif a == b == 0:
                    raw[dest] = int(raw[dest]) & int(new[lane]) if maximum else int(raw[dest]) | int(new[lane])
                elif (b > a if maximum else b < a):
                    raw[dest] = new[lane]
            return result

        queries = ("dynamic", 0)
        wire_code = onnx.TensorProto.INT8 if words == np.uint8 else code
        inputs = (("data", tensor(wire_code, 6)), ("indices", tensor(onnx.TensorProto.INT32, queries)),
                  ("updates", tensor(wire_code, queries)))
        outputs = (("maximum", tensor(wire_code, 6)), ("minimum", tensor(wire_code, 6)))
        def port(values):
            return values.view(np.int8) if words == np.uint8 else values

        return (inputs, outputs), [((port(data), indices, port(updates)), (port(reduce(True)), port(reduce(False)))),
                                   ((port(data), indices[:0], port(updates[:0])), (port(data), port(data)))]
    if case.startswith("native-scatter-extrema-vjp-"):
        half = case.endswith("-float16")
        code = onnx.TensorProto.FLOAT16 if half else onnx.TensorProto.BFLOAT16
        dtype = onnx.helper.tensor_dtype_to_np_dtype(code)
        tied = 2048 if half else 256
        base = array([1, 2, 1], dtype)
        indices = np.zeros(tied + 1, np.int32)
        indices[-1] = 1
        patch = np.ones(tied + 1, dtype)
        seed = array([1, 2, 2], dtype)
        shared = 1 / (tied + 1)
        d_patch = np.full(tied + 1, shared, dtype)
        d_patch[-1] = 0
        inputs = (("data", tensor(code, 3)), ("indices", tensor(onnx.TensorProto.INT32, tied + 1)),
                  ("updates", tensor(code, tied + 1)), ("seed", tensor(code, 3)))
        outputs = (("d_data", tensor(code, 3)), ("d_updates", tensor(code, tied + 1)))
        return (inputs, outputs), [((base, indices, patch, seed), (array([shared, 2, 2], dtype), d_patch))]
    if case in ("native-strict-scatter-elements", "native-strict-scatter-elements-runtime"):
        n, queries = ("dynamic", 0), ("dynamic", 1)
        base_type, positions_type = tensor(f, n, 4), tensor(onnx.TensorProto.INT32, n, queries)
        inputs = (("base", base_type), ("positions", positions_type), ("reducing", positions_type),
                  ("patches", tensor(f, n, queries)))
        runtime_rank = case.endswith("-runtime")
        if runtime_rank:
            inputs += (("shape", tensor(i, ("dynamic", 2))),)
        base = array([[-0.0, 2, 3, 4], [5, -0.0, 7, 8]])
        positions = array([[3, 1, 0], [1, 3, 2]], np.int32)
        reducing = array([[2, 2, 3], [1, 1, 0]], np.int32)
        patches = array([[10, 20, -0.0], [30, 40, 50]])
        datasets = []
        for length in (3, 0):
            idx, add, values = (tensor[:, :length] for tensor in (positions, reducing, patches))
            replaced, summed = base.copy(), base.copy()
            np.put_along_axis(replaced, idx, values, axis=-1)
            np.add.at(summed, (np.arange(base.shape[0])[:, None], add), values)
            feed = (base, idx, add, values)
            if runtime_rank:
                feed += (array(idx.shape, np.int64),)
            datasets.append((feed, (replaced, summed)))
        return (inputs, (("replaced", base_type), ("added", base_type))), datasets
    if case == "native-runtime-scatter-product-vjp":
        base, seed = array([2, 3, 5, 7]), array([1, 2, 3, 4])
        base_type = tensor(f, 4)
        inputs = (("base", base_type), ("coordinates", tensor(i, ("dynamic", 0))),
                  ("index_shape", tensor(i, ("dynamic", 1))), ("values", tensor(f, ("dynamic", 2))),
                  ("update_shape", tensor(i, ("dynamic", 3))), ("seed", base_type))
        outputs = (("d_base", base_type), ("d_values", tensor(f, ("dynamic", 2))))
        datasets = []
        for indices, dims, values, patch_shape in (
                ([0, 0, 1, 1, 2, 2], [6, 1], [4, -2, 0, 3, 0, 0], [6]),
                ([], [2, 0], [0, 3, 4, 1, 5, 0, -2, 1], [2, 4])):
            values = array(values)
            if dims[-1] == 0:
                destinations = np.tile(np.arange(base.size), dims[0])
            else:
                destinations = np.array(indices)
            d_base, d_values = np.empty_like(base), np.empty_like(values)
            for dest in range(base.size):
                lanes = np.flatnonzero(destinations == dest)
                d_base[dest] = seed[dest] * np.prod(values[lanes])
                for lane in lanes:
                    d_values[lane] = seed[dest] * base[dest] * np.prod(values[lanes[lanes != lane]])
            feed = (base, array(indices, np.int64), array(dims, np.int64), values, array(patch_shape, np.int64), seed)
            datasets.append((feed, (d_base, d_values)))
        return (inputs, outputs), datasets
    if case == "native-runtime-scatter-tuples":
        base_type = tensor(f, 2, 3)
        inputs = (("base", base_type), ("coordinates", tensor(i, ("dynamic", 0))),
                  ("index_shape", tensor(i, ("dynamic", 1))), ("values", tensor(f, ("dynamic", 2))),
                  ("update_shape", tensor(i, ("dynamic", 3))))
        base = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
        datasets = []
        for indices, dims, values, result_dims in (
                ([1, 2, 0, 1], [2, 2], [90, 80], [2]),
                ([1, 0], [2, 1, 1], [91, 92, 93, 81, 82, 83], [2, 1, 3]),
                ([], [1, 0], [6, 5, 4, 3, 2, 1], [1, 2, 3]),
                ([], [0, 2], [], [0])):
            feed = (base, array(indices, np.int64), array(dims, np.int64), array(values), array(result_dims, np.int64))
            tuples, updates = feed[1].reshape(dims), feed[3].reshape(result_dims)
            expected = base.copy()
            for point in np.ndindex(tuples.shape[:-1]):
                expected[tuple(tuples[point])] = updates[point]
            datasets.append((feed, (expected,)))
        return (inputs, (("result", base_type),)), datasets
    if case == "native-unbatched-scatter-replacement":
        width, count, whole_count = (("dynamic", j) for j in range(3))
        data = tensor(f, 2, 3, width)
        inputs = (("data", data), ("positions", tensor(onnx.TensorProto.INT32, count, 2)),
                  ("patches", tensor(f, count, width)), ("whole", tensor(i, whole_count, 0)),
                  ("full", tensor(f, whole_count, 2, 3, width)))
        base = np.arange(1, 13, dtype=np.float32).reshape(2, 3, 2)
        base[0, 0, 0] = -0.0
        positions = array([[1, 2], [0, 1], [1, 0]], np.int32)
        patches = array([[21, 22], [31, 32], [41, 42]])
        whole = np.empty((1, 0), np.int64)
        full = np.arange(12, 0, -1, dtype=np.float32).reshape(1, 2, 3, 2)
        expected = base.copy()
        expected[positions[:, 0], positions[:, 1]] = patches
        return (inputs, (("result", data), ("whole_result", data))), [
            ((base, positions, patches, whole, full), (expected, full[0])),
            ((base[..., :0], positions, patches[:, :0], whole, full[..., :0]), (base[..., :0], base[..., :0])),
            ((base, positions[:0], patches[:0], whole[:0], full[:0]), (base, base)),
        ]
    if case == "native-batched-scatter-tuples":
        data = tensor(f, 2, 3, 2)
        queries = ("dynamic", 0)
        inputs = (("base", data), ("positions", tensor(onnx.TensorProto.INT64, 2, queries, 2, 2)),
                  ("patch", tensor(f, 2, queries, 2)))
        base = np.arange(11, 23, dtype=np.float32).reshape(2, 3, 2)
        positions = np.array([[[2, 0], [0, 0], [1, 0], [0, 1]], [[1, 1], [2, 1], [1, 0], [0, 1]]],
                             np.int64).reshape(2, 2, 2, 2)
        patch = np.arange(1, 9, dtype=np.float32).reshape(2, 2, 2)
        expected = base.copy()
        expected[np.arange(2)[:, None, None], positions[..., 0], positions[..., 1]] = patch
        return (inputs, (("result", data),)), [((base, positions, patch), (expected,))]
    if case == "native-unbroadcast":
        batches, features, wanted = ("dynamic", 0), ("dynamic", 1), ("dynamic", 2)
        target = tensor(f, wanted, features)
        inputs = (("data", tensor(f, batches, 3, features)), ("target", target))
        outputs = (("unbroadcast", target), ("fixed", tensor(f, 3, features)))
        data = np.arange(1, 13, dtype=np.float32).reshape(2, 3, 2)
        same = np.zeros((3, 2), np.float32)
        singleton = np.zeros((1, 2), np.float32)
        fixed = data.sum(axis=0)
        return (inputs, outputs), [((data, singleton), (data.sum(axis=(0, 1), keepdims=False)[None], fixed)),
                                    ((data, same), (fixed, fixed)),
                                    ((data[:0], singleton), (singleton, same))]
    if case in ("native-runtime-sum-gradient", "native-runtime-mean-gradient"):
        matrix = tensor(f, 2, 2)
        inputs = (("data", matrix), ("axes", tensor(onnx.TensorProto.INT64, 1)))
        outputs = (("loss", tensor(f)), ("gradient", matrix), ("curvature", matrix))
        data = np.arange(1, 5, dtype=np.float32).reshape(2, 2)
        datasets = []
        for axis in (-1, 0):
            n = data.shape[axis]
            divisor = n if case == "native-runtime-mean-gradient" else 1
            reduced = data.sum(axis=axis, keepdims=True) / divisor
            gradient = np.broadcast_to(2 * reduced / divisor, data.shape)
            curvature = np.full_like(data, 2 * n / divisor ** 2)
            datasets.append(((data, np.array([axis], np.int64)), (np.square(reduced).sum(), gradient, curvature)))
        return (inputs, outputs), datasets
    if case == "native-runtime-reduction-extrema-vjp":
        matrix = tensor(f, 2, 3)
        inputs = (("data", matrix), ("axes", tensor(i, ("dynamic", 0))), ("seed", tensor(f, ("dynamic", 1))),
                  ("seed_shape", tensor(i, ("dynamic", 2))))
        outputs = (("d_min", matrix), ("d_max", matrix))
        data = array([[3, 3, 1], [-2, 5, -2]])
        cotangent = array([6, 10])
        results = []
        for reduction in (np.min, np.max):
            winners = data == reduction(data, axis=1, keepdims=True)
            results.append(array(winners * cotangent[:, None] / winners.sum(axis=1, keepdims=True)))
        direct = array([[-1, 2, 3], [4, 5, 6]])
        return (inputs, outputs), [
            ((data, array([-1], np.int64), cotangent, array([2], np.int64)), tuple(results)),
            ((array([[np.nan, 2, 3], [4, 5, 6]]), array([], np.int64), direct.ravel(), array([2, 3], np.int64)),
             (direct, direct)),
        ]
    if case == "native-runtime-reduce-product-vjp":
        matrix = tensor(f, ("dynamic", 0), ("dynamic", 1))
        inputs = (("data", matrix), ("axes", tensor(i, ("dynamic", 2))), ("seed", tensor(f, ("dynamic", 3))),
                  ("seed_shape", tensor(i, ("dynamic", 4))))
        data = array([[np.inf, 0], [2, 4], [3, 7]])
        seed = array([5, -2])
        along_columns = np.empty_like(data)
        for row, column in np.ndindex(data.shape):
            along_columns[row, column] = seed[column] * np.prod(np.delete(data[:, column], row))
        square = array([[2, 0], [3, 4]])
        global_product = array([3 * np.prod(np.delete(square.flatten(), lane)) for lane in range(square.size)])
        empty = np.empty((2, 0), np.float32)
        return (inputs, (("gradient", matrix),)), [
            ((data, array([0], np.int64), seed, array([2], np.int64)), (along_columns,)),
            ((square, array([], np.int64), array([3]), array([], np.int64)), (global_product.reshape(square.shape),)),
            ((empty, array([-1], np.int64), array([3, 4]), array([2], np.int64)), (empty,)),
        ]
    if case == "native-runtime-composite-reduction-vjp":
        matrix = tensor(f, 2, 2)
        inputs = (("data", matrix), ("axes", tensor(i, ("dynamic", 0))), ("seed", tensor(f, ("dynamic", 1))),
                  ("seed_shape", tensor(i, ("dynamic", 2))))
        outputs = tuple((f"d_{name}", matrix) for name in ("l1", "l2", "log", "lse", "square"))
        data = array([[-3, 4], [0, 0]])
        datasets = []
        for axes, seed in (((-1,), array([10, -6])), ((), array([[6, -8], [1, -2]]))):
            weights = np.expand_dims(seed, -1) if axes else seed
            norm = np.linalg.norm(data, axis=axes, keepdims=True) if axes else np.abs(data)
            total = data.sum(axis=axes, keepdims=True)
            if axes:
                exp = np.exp(data - data.max(axis=axes, keepdims=True))
                probabilities = exp / exp.sum(axis=axes, keepdims=True)
            else:
                probabilities = np.ones_like(data)
            with np.errstate(divide="ignore", invalid="ignore"):
                expected = (weights * np.sign(data), weights * np.divide(data, norm, where=norm > 0, out=np.zeros_like(data)),
                            np.broadcast_to(weights / total, data.shape), weights * probabilities, 2 * weights * data)
            datasets.append(((data, array(axes, np.int64), seed.ravel(), array(seed.shape, np.int64)), expected))
        return (inputs, outputs), datasets
    if case == "native-runtime-topk-adjoints":
        matrix, selection = tensor(f, 2, 4), tensor(i, 2, ("dynamic", 1))
        inputs = (("data", matrix), ("k", tensor(i, 1)), ("seed", tensor(f, 2, ("dynamic", 0))))
        outputs = (("selected", selection), ("gradient", matrix), ("jacobian", tensor(f, 2, ("dynamic", 1), 2, 4)))
        data = array([[3, 7, 7, 2], [1, 9, 4, 7]])
        order = np.argsort(data, axis=0, kind="stable")
        ordered = np.take_along_axis(data, order, 0)
        datasets = []
        for k, seed in ((2, array([[2, -3], [4, 5]])), (3, array([[2, -3, 7], [4, 5, -8]]))):
            selected = np.sort(np.argsort(-ordered, axis=1, kind="stable")[:, :k], axis=1)
            gradient = np.zeros_like(data)
            jacobian = np.zeros((2, k, 2, 4), np.float32)
            for row, at in np.ndindex(selected.shape):
                column = selected[row, at]
                source = order[row, column]
                gradient[source, column] += seed[row, at]
                jacobian[row, at, source, column] = 1
            datasets.append(((data, array([k], np.int64), seed), (selected, gradient, jacobian)))
        return (inputs, outputs), datasets
    if case == "native-runtime-rank-topk":
        data = array([0, -0.0, 1, -1, 0, 0, 4, 2])
        inputs = (("data", tensor(f, 8)), ("sizes", tensor(i, ("dynamic", 0))), ("k", tensor(i, 1)))
        outputs = (("selected", tensor(i, ("dynamic", 1))), ("empty_shape", tensor(i, ("dynamic", 2))),
                   ("gradient", tensor(f, 8)))
        datasets = []
        for shape in ((2, 4), (1, 4, 2)):
            classes = np.moveaxis(data.reshape(shape), 1, -1)
            addresses = np.moveaxis(np.arange(data.size).reshape(shape), 1, -1)
            selected = np.empty(classes.shape[:-1] + (2,), np.int64)
            derivative = np.zeros_like(data)
            for sample in np.ndindex(classes.shape[:-1]):
                row = classes[sample]
                choice = sorted(range(len(row)), key=lambda lane: (-row[lane], np.signbit(row[lane]), lane))[:2]
                selected[sample] = choice
                derivative[addresses[sample][choice]] = 1
            datasets.append(((data, array(shape, np.int64), array([2], np.int64)),
                             (np.moveaxis(selected, -1, 1).ravel(), array((shape[0], 0, *shape[2:]), np.int64), derivative)))
        return (inputs, outputs), datasets
    if case == "native-stored-order":
        i64 = onnx.TensorProto.INT64
        inputs = (("data", tensor(f, 2, 4)),)
        outputs = tuple((f"out_{i}", tensor(t, 2, 2)) for i, t in enumerate((f, i64, f, i64)))
        tiny = np.nextafter(np.float32(0), np.float32(1))
        data = np.array([[0, -0.0, tiny, -tiny], [-0.0, 0, -0.0, 0]], np.float32)
        native = np.array([[2, 0], [1, 3]], np.int64)
        tied = np.array([[2, 0], [0, 1]], np.int64)
        return (inputs, outputs), [((data,), (np.take_along_axis(data, native, 1), native,
                                              np.take_along_axis(data, tied, 1), tied))]
    if case == "native-symbolic-sort":
        i64 = onnx.TensorProto.INT64
        row = tensor(i64, ("dynamic", 0))
        lo, hi = np.iinfo(np.int64).min, np.iinfo(np.int64).max
        datasets = []
        for data in (np.empty(0, np.int64), np.array([hi, lo, hi, lo], np.int64)):
            ascending = np.argsort(data, kind="stable")
            descending = sorted(range(data.size), key=lambda i: int(data[i]), reverse=True)
            datasets.append(((data,), (data[descending], ascending)))
        return ((("data", row),), (("out_0", row), ("out_1", row))), datasets
    if case == "native-hardmax":
        row = tensor(f, ("dynamic", 0))
        tiny = np.nextafter(np.float32(0), np.float32(1))
        vectors = (np.array([-0.0, 0.0, -1, -2], np.float32),
                   np.array([0, tiny, -tiny, -0.0], np.float32), np.empty((0,), np.float32))
        results = []
        for value in vectors:
            want = np.zeros_like(value)
            if value.size:
                want[np.argmax(value)] = 1
            results.append(((value,), (want,)))
        return ((("data", row),), (("out_0", row),)), results
    if case.startswith("native-encoded-order-"):
        name = case.removeprefix("native-encoded-order-").upper()
        tag = getattr(onnx.TensorProto, name)
        dtype = onnx.helper.tensor_dtype_to_np_dtype(tag)
        if name.startswith("UINT"):
            high = 1 << (int(name[4:]) - 1)
            data = np.array([2 * high - 1, high, 0, high + 1, 1, 2 * high - 1], dtype)
            ascending, descending = [2, 4, 1, 3, 0, 5], [0, 5, 3, 1, 4, 2]
            minimum, maximum = 2, 5
        elif name == "FLOAT8E5M2":
            data = np.array([0, 0x80, 0x7d, 0x7e, 0xfc, 1], np.uint8).view(dtype)
            ascending, descending = [4, 1, 0, 5, 2, 3], [2, 3, 5, 0, 1, 4]
            minimum, maximum = 2, 3
        else:
            data = np.array([0, 32, 30, 31, 63, 1], np.uint8).view(dtype)
            ascending, descending = [4, 1, 0, 5, 2, 3], [3, 2, 5, 0, 1, 4]
            minimum, maximum = 4, 3
        n, k = ("dynamic", 0), ("dynamic", 1)
        signature = [tensor(tag, n), tensor(i, n), tensor(tag, 3), tensor(i, 3), tensor(i), tensor(i), tensor(tag, k), tensor(i, k)]
        outputs = tuple((f"out_{j}", typ) for j, typ in enumerate(signature))
        datasets = []
        for size in (6, 3):
            order = np.array([lane for lane in ascending if lane < size], np.int64)
            desc = np.array([lane for lane in descending if lane < size], np.int64)
            lo = minimum if size == 6 else 2 if name != "FLOAT6E3M2" else 1
            hi = maximum if size == 6 else 0 if name.startswith("UINT") else 2
            chosen = data[:size]
            datasets.append(((chosen,), (chosen[order], order, chosen[desc[:3]], desc[:3],
                                          np.array(lo, np.int64), np.array(hi, np.int64), chosen[desc[:-1]], desc[:-1])))
        return ((("data", tensor(tag, n)),), outputs), datasets
    if case == "native-encoded-cache-update":
        formats = [
            (onnx.TensorProto.FLOAT8E5M2, [0, 1, 0x7d, 0x80, 0, 3, 0x7f, 0x80, 0, 6], [0x80, 0xff, 5, 7, 0xfe, 0x80]),
            (onnx.TensorProto.FLOAT6E2M3, [0, 1, 32, 63, 2, 5, 32, 0, 62, 6], [32, 17, 0, 7, 41, 32]),
        ]
        inputs, outputs = [("starts", tensor(i, 2))], []
        values = []
        for index, (tag, base, patch) in enumerate(formats):
            inputs.extend(((f"base{index}", tensor(tag, 2, 1, 5)), (f"patch{index}", tensor(tag, 2, 1, 3))))
            outputs.extend(((f"wrapped{index}", tensor(tag, 2, 1, 5)), (f"prefix{index}", tensor(tag, 2, 1, 5))))
            dtype = onnx.helper.tensor_dtype_to_np_dtype(tag)
            values.append((array(base, np.uint8).view(dtype).reshape(2, 1, 5), array(patch, np.uint8).view(dtype).reshape(2, 1, 3)))
        datasets = []
        for starts in ((-(1 << 63), (1 << 63) - 2), (-1, 3)):
            feeds, results = [array(starts, np.int64)], []
            for base, patch in values:
                feeds.extend((base, patch))
                output = base.copy()
                for row, start in enumerate(starts):
                    output[row, 0, [(start + j) % 5 for j in range(3)]] = patch[row, 0]
                results.extend((output, np.concatenate((patch, base[:, :, 3:]), axis=2)))
            datasets.append((tuple(feeds), tuple(results)))
        return (tuple(inputs), tuple(outputs)), datasets
    if case == "native-logical-movement":
        formats = [
            ("FLOAT8E5M2", [0x7e, 0x80, 0xfc, 0], 0x7d),
            ("FLOAT8E8M0", [255, 0, 1, 254], 127),
            ("FLOAT4E2M1", [8, 7, 0, 15], 3),
            ("FLOAT6E2M3", [32, 63, 0, 31], 5),
            ("FLOAT6E3M2", [32, 63, 0, 31], 9),
            ("UINT2", [3, 0, 2, 1], 1),
            ("INT4", [-8, -1, 0, 7], -3),
        ]
        mask = np.array([True, True, False, False])
        indices = np.array([3, 0], np.int64)
        inputs, outputs = [("mask", tensor(b, 4)), ("indices", tensor(i, 2))], []
        feeds, expected = [mask, indices], []
        for j, (name, codes, replacement) in enumerate(formats):
            tag = getattr(onnx.TensorProto, name)
            dtype = onnx.helper.tensor_dtype_to_np_dtype(tag)
            data_type = np.uint8 if name.startswith("FLOAT") else np.int32
            base, patch = np.array(codes, data_type), np.array([replacement], data_type)
            updated = base.copy()
            updated[1:2] = patch
            chosen = np.where(mask, updated, base[::-1])
            strided = chosen[1:3].copy()
            strided[1::-2] = patch
            edited = base.copy()
            edited[indices] = chosen[1:3]
            edited[indices[0]] = base[indices[1]]
            gathered = np.concatenate((edited[indices], np.repeat(edited[2], 2)))
            indexed = np.stack((gathered, np.tile(base[indices], 2))).T.reshape((2, 4))
            inputs.extend(((f"base{j}", tensor(tag, 4)), (f"patch{j}", tensor(tag, 1))))
            outputs.extend(((f"chosen{j}", tensor(tag, 4)), (f"strided{j}", tensor(tag, 2)),
                            (f"indexed{j}", tensor(tag, 2, 4)), (f"shape{j}", tensor(onnx.TensorProto.INT32, 2))))
            def encode(value):
                return value.view(dtype) if data_type == np.uint8 else value.astype(dtype)
            feeds.extend((encode(base), encode(patch)))
            expected.extend((encode(chosen), encode(strided), encode(indexed), np.array(indexed.shape, np.int32)))
        return (tuple(inputs), tuple(outputs)), [(tuple(feeds), tuple(expected))]
    if case == "native-ragged-runtime-tape":
        inputs = (("count", tensor(i)), ("input", tensor(f, ("dynamic", 0))), ("enabled", tensor(b)))
        outputs = (("primal", tensor(f, ("dynamic", 1))),
                   ("jacobian", tensor(f, ("dynamic", 1), ("dynamic", 0))),
                   ("vjp", tensor(f, ("dynamic", 0))))
        datasets = []
        for data in (array([3, 7]), array([3, 7, -2])):
            for enabled in (False, True):
                for n in (0, 2):
                    value, jacobian = data, np.eye(len(data), dtype=np.float32)
                    for _ in range(n):
                        if enabled:
                            # Each loop visit constructs the same local cursor, independently of prior visits.
                            mask = np.array([(splitmix_word(19, lane) >> 11) >= (1 << 52)
                                             for lane in range(len(value))], dtype=np.bool_)
                            value = np.where(mask, value * 2, 0)
                            jacobian = np.where(mask[:, None], jacobian * 2, 0)
                        value = np.concatenate([value, array([1])])
                        jacobian = np.pad(jacobian, ((0, 1), (0, 0)))
                    datasets.append(((array(n, np.int64), data, array(enabled, bool)),
                                     (value, jacobian, jacobian.T @ value)))
        return (inputs, outputs), datasets
    if case == "native-explicit-packed-rng-map":
        n = ("dynamic", 0)
        inputs = (("x", tensor(f, n)), ("training", tensor(b)), ("cursor", tensor(i, 2)))
        outputs = (("y", tensor(f, n)), ("first_mask", tensor(b, n)), ("second_mask", tensor(b, n)),
                   ("successor", tensor(i, 2)), ("gradient", tensor(f, n)))
        datasets = []
        for x in (array([]), array([3, -5, 11, 7]), array([-7])):
            for active in (False, True):
                for key, start in ((17, -2), (911, (1 << 40) + 11)):
                    keep = lambda pos: not active or splitmix_word(key, pos) >= 1 << 63
                    first = array([keep(start + j) for j in range(len(x))], bool)
                    second = array([keep(start + len(x) + j) for j in range(len(x))], bool)
                    derivative = np.where(first & second, np.float32(4 if active else 1), np.float32(0))
                    y = np.where(derivative != 0, x * derivative, np.float32(0))
                    successor = start + (2 * len(x) if active else 0)
                    datasets.append(((x, array(active, bool), array([key, start], np.int64)),
                                     (y, first, second, array([key, successor], np.int64), derivative)))
        return (inputs, outputs), datasets
    if case == "native-threaded-structured-cursor":
        inputs = (("gate", ("optional_type", tensor(f))), ("base", tensor(f)), ("trip", tensor(i)),
                  ("values", tensor(f, 3)), ("cursor", tensor(i, 2)))
        outputs = (("chosen", tensor(f)), ("history", tensor(f, ("dynamic", 0))), ("reversed", tensor(f, 3)),
                   ("successor", tensor(i, 2)))
        datasets = []
        for enabled in (False, True):
            for length in (0, 1, 7):
                key, start = 17, -2
                cursor = start

                def drop(value):
                    nonlocal cursor
                    kept = splitmix_word(key, cursor) >= 1 << 63
                    cursor += 1
                    return value * 2 if kept else 0

                chosen = drop(3) if enabled else 3
                history = [drop(3) for _ in range(min(length, 2))]
                reversed_rows = [drop(value) for value in (11, 5, 2)]
                datasets.append(((OptionalBox([array(3) if enabled else None]), array(3), array(length, np.int64),
                                  array([2, 5, 11]), array([key, start], np.int64)),
                                 (array(chosen), array(history), array(reversed_rows), array([key, cursor], np.int64))))
        return (inputs, outputs), datasets
    if case == "native-threaded-sequence-map":
        rows = "sequence_type", tensor(f, ("dynamic", 0))
        labels = "sequence_type", tensor(onnx.TensorProto.STRING)
        inputs = (("rows", rows), ("labels", labels), ("bias", tensor(f)), ("cursor", tensor(i, 2)))
        outputs = (("samples", rows), ("copied_labels", labels), ("successor", tensor(i, 2)))
        datasets = []
        for values, words in (([], []), ([[5, -11], [], [21]], ["β\0", "", "猫"]), ([[7]], ["🐈"])):
            for key, start in ((17, -2), (911, (1 << 40) + 11)):
                cursor, expected = start, []
                for row in values:
                    expected.append(array([2 * (value + 2) if splitmix_word(key, cursor + j) >= 1 << 63 else 0
                                           for j, value in enumerate(row)]))
                    cursor += len(row)
                strings = [array(word.encode(), object) for word in words]
                datasets.append((([array(row) for row in values], strings, array(2), array([key, start], np.int64)),
                                 (expected, strings, array([key, cursor], np.int64))))
        return (inputs, outputs), datasets
    if case == "native-threaded-batched-scan":
        batch, time = ("dynamic", 0), ("dynamic", 1)
        text = onnx.TensorProto.STRING
        inputs = (("lengths", tensor(i, batch)), ("initial", tensor(f, batch)), ("values", tensor(f, batch, time)),
                  ("labels", tensor(text, batch, time)), ("cursor", tensor(i, 2)))
        outputs = (("sums", tensor(f, batch)), ("samples", tensor(f, batch, time)), ("words", tensor(text, batch, time)),
                   ("successor", tensor(i, 2)))
        datasets = []
        for lengths, width in (([0, 2, 3], 3), ([0, 0], 0), ([], 3), ([1, 0, 2], 4)):
            count, key, start = len(lengths), 17, -2
            values = (np.arange(count * width, dtype=np.float32) + 2).reshape(count, width)
            labels = array([f"猫\0{j}" for j in range(count * width)], object).reshape(count, width)
            sums = (np.arange(count, dtype=np.float32) - 7)
            observed = np.zeros_like(values)
            words = np.full((count, width), "", object)
            cursor = start
            for row, limit in enumerate(lengths):
                for dest, source in enumerate(reversed(range(limit))):
                    if splitmix_word(key, cursor) >= 1 << 63:
                        observed[row, dest] = 2 * values[row, source]
                    words[row, dest] = labels[row, source]
                    cursor += 1
            datasets.append(((array(lengths, np.int64), sums, values, labels, array([key, start], np.int64)),
                             (sums + observed.sum(axis=1), observed, words, array([key, cursor], np.int64))))
        return (inputs, outputs), datasets
    if case == "native-unsigned-contraction":
        inputs, outputs, values, expected = [], [], [], []
        for bits, dtype, tag in ((32, np.uint32, onnx.TensorProto.UINT32), (64, np.uint64, onnx.TensorProto.UINT64)):
            modulus = 1 << bits
            mask = modulus - 1
            a = [[mask, 0, 1], [modulus // 2, 2, 0]]
            b = [3, 5, 1]
            inputs.extend(((f"a{bits}", tensor(tag, 2, 3)), (f"b{bits}", tensor(tag, 3))))
            outputs.extend(((f"dot{bits}", tensor(tag, 2)), (f"not{bits}", tensor(tag, 2, 3)),
                            (f"sign{bits}", tensor(tag, 2, 3))))
            values.extend((array(a, dtype), array(b, dtype)))
            expected.extend((array([sum(x * y for x, y in zip(row, b, strict=True)) & mask for row in a], dtype),
                             array([[mask ^ x for x in row] for row in a], dtype), array(array(a, dtype) != 0, dtype)))
        return (tuple(inputs), tuple(outputs)), [(tuple(values), tuple(expected))]
    if case == "native-unsigned-mean":
        formats = ((32, np.uint32, onnx.TensorProto.UINT32), (64, np.uint64, onnx.TensorProto.UINT64))
        inputs = tuple((f"a{bits}", tensor(tag, 2, 2)) for bits, _, tag in formats) + (("axes", tensor(i, ("dynamic", 0))),)
        outputs = []
        for position, (bits, _, tag) in enumerate(formats):
            start = 1 + 4 * position
            outputs.extend(((f"fixed{bits}", tensor(tag, 2)),
                            (f"mean{bits}", tensor(tag, ("dynamic", start), ("dynamic", start + 1))),
                            (f"noop{bits}", tensor(tag, ("dynamic", start + 2), ("dynamic", start + 3)))))
        values = tuple(array([[(1 << bits) - 1, (1 << bits) - 3], [0, 4]], dtype) for bits, dtype, _ in formats)
        datasets = []
        for reduced in (-1, 0, None):
            expected = []
            for value in values:
                lanes = value.astype(object)
                row = (lanes.sum(axis=-1) // 2).astype(value.dtype)
                count = lanes.size if reduced is None else lanes.shape[reduced]
                mean = (lanes.sum(axis=reduced, keepdims=True) // count).astype(value.dtype)
                expected.extend((row, mean, value if reduced is None else mean))
            datasets.append((values + (array([] if reduced is None else [reduced], np.int64),), tuple(expected)))
        return (inputs, tuple(outputs)), datasets
    if case == "native-transposed-convolution-adjoint":
        data = tensor(f, 1, 2, ("dynamic", 0))
        weights, bias, cotangent = tensor(f, 2, 1, 2), tensor(f, 2), tensor(f, 1, 2, 5)
        inputs = (("x", data), ("w", weights), ("bias", bias), ("seed", cotangent))
        outputs = (("dx", data), ("dw", weights), ("db", bias))
        x = array([[[1, 4, 8], [2, 6, 9]]])
        w, b = array([[[2, 3]], [[5, 7]]]), array([3, 11])
        seed = np.arange(1, 11, dtype=np.float32).reshape(1, 2, 5)
        datasets = []
        for width in (2, 3, 0):
            item = x[:, :, :width]
            dx, dw = np.zeros_like(item), np.zeros_like(w)
            total = (width - 1) * 2 + 3 + 1 - 5
            crop = total - total // 2
            for group, position, tap in np.ndindex((2, width, 2)):
                site = position * 2 + tap * 2 - crop
                if 0 <= site < seed.shape[-1]:
                    dx[0, group, position] += w[group, 0, tap] * seed[0, group, site]
                    dw[group, 0, tap] += item[0, group, position] * seed[0, group, site]
            datasets.append(((item, w, b, seed), (dx, dw, seed.sum(axis=(0, 2)))))
        return (inputs, outputs), datasets
    if case == "native-global-pool-repeated-adjoints":
        source, pooled, repeated = tensor(f, 2, 1, 2, 2), tensor(f, 2, 3, 1, 1), tensor(f, 2, 3, 2, 2)
        inputs = (("source", source), ("weight", pooled))
        outputs = (("average", pooled), ("maximum", pooled), ("dx", source), ("da", repeated))
        data = array([-3, 1, 2, -4, 7, -1, 0, 3]).reshape(2, 1, 2, 2)
        weight = np.arange(1, 7, dtype=np.float32).reshape(2, 3, 1, 1)
        rectified = np.maximum(np.broadcast_to(data, (2, 3, 2, 2)), 0)
        axes = (2, 3)
        da = np.broadcast_to(weight / 4, rectified.shape)
        dx = np.where(data > 0, da.sum(axis=1, keepdims=True), 0)
        return (inputs, outputs), [((data, weight), (rectified.mean(axis=axes, keepdims=True),
                rectified.max(axis=axes, keepdims=True), dx, da))]
    if case == "native-descriptor-convolution-adjoint":
        data, weights, seed = (tensor(f, 1, 1, ("dynamic", n)) for n in range(3))
        bias = tensor(f, 1)
        inputs = (("x", data), ("w", weights), ("bias", bias), ("seed", seed))
        outputs = (("dx", data), ("dw", weights), ("db", bias))
        x, w, b, g = array([[[1, 2, 3, 4]]]), array([[[2, 3]]]), array([9]), array([[[2, 5]]])
        datasets = []
        for width in (3, 4):
            item = x[..., :width]
            dx, dw = np.zeros_like(item), np.zeros_like(w)
            total = max(0, (g.shape[-1] - 1) * 2 + w.shape[-1] - width)
            low = (total + 1) // 2  # SAME_LOWER puts the extra pad on the left.
            for row, tap in np.ndindex((2, 2)):
                site = row * 2 + tap - low
                if 0 <= site < width:
                    dx[..., site] += w[..., tap] * g[..., row]
                    dw[..., tap] += item[..., site] * g[..., row]
            datasets.append(((item, w, b, g), (dx, dw, g.sum(axis=(0, 2)))))
        return (inputs, outputs), datasets
    if case == "native-indexed-pool-adjoints":
        shape = (1, 2, 2, 3)
        desc = tensor(f, *shape)
        inputs = (("data", desc), ("seed", desc))
        outputs = (("values", desc), ("indices", tensor(i, *shape)), ("dx", desc), ("plain_dx", desc))
        data = array([4, -3, 4, 5, -0.0, 5, 8, 2, 8, 3, 1, 3]).reshape(shape)
        seed = np.arange(1, 13, dtype=np.float32).reshape(shape)
        values, positions, dx = np.empty_like(data), np.empty(shape, np.int64), np.zeros_like(data)
        for n, c, r, p in np.ndindex(shape):
            candidates = [w for w in (p - 1, p + 1) if 0 <= w < shape[3]]
            winner = max(candidates, key=lambda w: data[n, c, r, w])
            values[n, c, r, p] = data[n, c, r, winner]
            positions[n, c, r, p] = (n * shape[1] + c) * shape[2] * shape[3] + winner * shape[2] + r
            dx[n, c, r, winner] += seed[n, c, r, p]
        return (inputs, outputs), [((data, seed), (values, positions, dx, dx))]
    if case == "native-descriptor-pooling-adjoints":
        signal, pooled = tensor(f, 1, 1, 5), tensor(f, 1, 1, 3)
        inputs = (("x", signal), ("seed", pooled))
        outputs = tuple((name, signal) for name in ("included", "excluded", "l1"))
        x, seed = array([[[-1, 2, -3, 4, -5]]]), array([[[6, 9, 4]]])
        included, excluded, l1 = (np.zeros_like(x) for _ in range(3))
        for j, g in enumerate(seed.ravel()):
            positions = np.arange(2 * j - 1, 2 * j + 2)
            actual = positions[(0 <= positions) & (positions < x.size)]
            declared = np.count_nonzero((-1 <= positions) & (positions < x.size))
            included[..., actual] += g / declared
            excluded[..., actual] += g / actual.size
            l1[..., actual] += np.sign(x[..., actual]) * g
        return (inputs, outputs), [((x, seed), (included, excluded, l1))]
    if case == "native-max-unpool-adjoint":
        data_shape = (1, 2, 2)
        source, index_type = tensor(f, *data_shape), tensor(i, *data_shape)
        targets = tuple((name, tensor(f, 1, 2, width)) for name, width in (("crop", 3), ("extend", 5), ("infer", 4)))
        inputs = (("x", source), ("indices", index_type)) + targets
        outputs = tuple(("dx_" + name, source) for name, _ in targets)
        data = array([[[4, 5], [6, 7]]])
        indices = np.array([[[0, 0], [5, 7]]], dtype=np.int64)
        seeds = (array([[[2, 20, 21], [10, 3, 30]]]), array([[[4, 90, 91, 92, 93], [80, 5, 81, 6, 82]]]),
                 array([[[7, 40, 41, 42], [9, 8, 90, 10]]]))
        derivatives = []
        for seed in seeds:
            writers = {}
            for lane in np.ndindex(data_shape):
                destination = np.unravel_index(indices[lane], (1, 2, 4))
                if all(at < extent for at, extent in zip(destination, seed.shape)):
                    writers[destination] = lane
            dx = np.zeros_like(data)
            for destination, writer in writers.items():
                dx[writer] = seed[destination]
            derivatives.append(dx)
        return (inputs, outputs), [((data, indices) + seeds, tuple(derivatives))]
    if case == "native-legacy-ceil-pool":
        width, windows = ("dynamic", 0), ("dynamic", 1)
        data, result = tensor(f, 1, 1, 1, width), tensor(f, 1, 1, 1, windows)
        signature = ((("x", data),), (("average", result), ("maximum", result)))
        datasets = []
        values = [array([-3, -6, -9, -3, -6])[:n] for n in (3, 4, 5)]
        for x in (*values, np.full(4, -0.0, dtype=np.float32)):
            n = len(x)
            patches = [x[start:start + 3] for start in range(0, 2 * ((n - 2) // 2 + 1), 2)]
            average = array([-0.0 if len(p) == 3 and (p.view(np.uint32) == 0x80000000).all()
                             else p.sum() / 3 for p in patches]).reshape(1, 1, 1, -1)
            maximum = array([p.max() for p in patches]).reshape(1, 1, 1, -1)
            datasets.append(((x.reshape(1, 1, 1, n),), (average, maximum)))
        return signature, datasets
    if case == "native-symbolic-ceil-pool":
        source, pooled, indices = tensor(f, 1, 1, ("dynamic", 0)), tensor(f, 1, 1, ("dynamic", 1)), tensor(i, 1, 1, ("dynamic", 1))
        inputs = (("x", source),)
        outputs = (("maximum", pooled), ("indices", indices), ("average", pooled))
        values = array([-5, -2, -4, -6, -1, -7])
        datasets = []
        for width in (3, 5, 6):
            data = values[:width]
            maximum, locations, average = [], [], []
            for start in range(-1, width, 3):
                sampled = [start, start + 2]
                members = [p for p in sampled if 0 <= p < width]
                winner = max(members, key=lambda p: data[p])
                maximum.append(data[winner])
                locations.append(winner)
                average.append(sum(data[p] for p in members) / sum(-1 <= p < width + 1 for p in sampled))
            datasets.append(((data.reshape(1, 1, -1),),
                             (array([[maximum]]), array([[locations]], np.int64), array([[average]]))))
        return (inputs, outputs), datasets
    if case == "native-runtime-rank-multinomial":
        inputs = (("values", tensor(d, ("dynamic", 0))), ("layout", tensor(i, ("dynamic", 1))),
                  ("cursor", tensor(i, 2)))
        outputs = (("samples", tensor(onnx.TensorProto.INT32, ("dynamic", 2), 3)), ("next", tensor(i, 2)))
        cases = [
            ([-np.inf, -1000, -np.inf, 1000, -np.inf, -np.inf], [2, 3], [[1, 1, 1], [0, 0, 0]]),
            ([-np.inf, -np.inf, 0, -np.inf], [1, 4], [[2, 2, 2]]),
            ([], [0, 3], []),
        ]
        return (inputs, outputs), [
            ((array(values, np.float64), array(shape, np.int64), array([17, 11], np.int64)),
             (array(samples, np.int32).reshape(shape[0], 3), array([17, 11 + 3 * shape[0]], np.int64)))
            for values, shape, samples in cases
        ]
    if case == "native-runtime-matmul-quantization":
        u, s = onnx.TensorProto.UINT8, onnx.TensorProto.INT8
        inputs = (("a", tensor(u, 2, 2)), ("a_scale", tensor(f, 2, ("dynamic", 0))),
                  ("a_zero", tensor(u, ("dynamic", 1), ("dynamic", 2))), ("b", tensor(s, 2, 2)),
                  ("b_scale", tensor(f, 2)), ("b_zero", tensor(s, 2)),
                  ("scale", tensor(f, ("dynamic", 3))), ("zero", tensor(u, ("dynamic", 4))))
        outputs = (("product", tensor(u, 2, 2)),)
        a, za = array([[6, 2], [1, 9]], np.uint8), array([[4], [3]], np.uint8)
        b, zb = array([[1, 3], [2, -4]], np.int8), array([0, 1], np.int8)
        sa, sb, sy, zy = array([[.5], [.25]]), array([.5, 1]), array([.5]), array([20], np.uint8)
        accum = (a.astype(np.int64) - za) @ (b.astype(np.int64) - zb)
        expected = np.clip(np.rint(accum * (sa * sb / sy)) + zy, 0, 255).astype(np.uint8)
        return (inputs, outputs), [((a, sa, za, b, sb, zb, sy, zy), (expected,))]
    if case == "native-mixed-quantized-contraction":
        u8, fp8a, fp8b = onnx.TensorProto.UINT8, onnx.TensorProto.FLOAT8E4M3FN, onnx.TensorProto.FLOAT8E5M2
        inputs = (("a", tensor(u8, 1, 2)), ("a_scale", tensor(f)), ("a_zero", tensor(u8)),
                  ("b", tensor(fp8a, 2, 2)), ("b_scale", tensor(f, 2)), ("b_zero", tensor(fp8a, 2)),
                  ("scale", tensor(f)), ("zero", tensor(fp8b)))
        outputs = (("product", tensor(fp8b, 1, 2)), ("restored", tensor(f, 1, 2)), ("requantized", tensor(fp8b, 1, 2)))
        decode = onnx.helper.tensor_dtype_to_np_dtype
        a, a_scale, a_zero = array([[3, 5]], np.uint8), array(.5), array(1, np.uint8)
        b, b_scale, b_zero = array([[1, 2], [-1, .5]], decode(fp8a)), array([2, .5]), array([0, .5], decode(fp8a))
        scale, zero = array(.5), array(.5, decode(fp8b))
        left = (a.astype(np.float32) - a_zero) * a_scale
        right = (b.astype(np.float32) - b_zero.astype(np.float32)) * b_scale
        quantized = (left @ right / scale + zero.astype(np.float32)).astype(decode(fp8b))
        restored = (quantized.astype(np.float32) - zero.astype(np.float32)) * scale
        requantized = (restored / scale + zero.astype(np.float32)).astype(decode(fp8b))
        return (inputs, outputs), [((a, a_scale, a_zero, b, b_scale, b_zero, scale, zero), (quantized, restored, requantized))]
    if case == "native-fp6-reinterpretation":
        a, b6 = onnx.TensorProto.FLOAT6E2M3, onnx.TensorProto.FLOAT6E3M2
        dtype = onnx.helper.tensor_dtype_to_np_dtype
        n = ("dynamic", 0)
        inputs = (("x", tensor(a, n)), ("y", tensor(b6, n)))
        outputs = (("to_e3m2", tensor(b6, n)), ("to_e2m3", tensor(a, n)), ("unchanged", tensor(a, n)))
        x = np.arange(64, dtype=np.uint8).view(dtype(a))
        y = np.arange(63, -1, -1, dtype=np.int32).astype(np.uint8).view(dtype(b6))
        return (inputs, outputs), [((x[:size], y[:size]), (x[:size].view(dtype(b6)), y[:size].view(dtype(a)), x[:size]))
                                   for size in (64, 0)]
    if case == "native-fp6-mx-quantization":
        a, b6, e8m0 = onnx.TensorProto.FLOAT6E2M3, onnx.TensorProto.FLOAT6E3M2, onnx.TensorProto.FLOAT8E8M0
        dtype = onnx.helper.tensor_dtype_to_np_dtype
        inputs = (("data", tensor(f, 5)), ("scale", tensor(e8m0, 3)), ("e2m3_zero", tensor(a, 3)),
                  ("e3m2_zero", tensor(b6, 3)))
        outputs = (("e2m3_quantized", tensor(a, 5)), ("e2m3_restored", tensor(f, 5)),
                   ("e3m2_quantized", tensor(b6, 5)), ("e3m2_restored", tensor(f, 5)))
        source = array([.8125, -1.625, 2.25, -6.5, 19])
        scale = array([.5, 2, .5], dtype(e8m0))
        measures = np.repeat(scale.astype(np.float32), 2)[:source.size]
        offsets = tuple(array([.25, -.5, 1], dtype(tag)) for tag in (a, b6))
        expected = []
        for offset, maximum in zip(offsets, (7.5, 28), strict=True):
            zero = np.repeat(offset.astype(np.float32), 2)[:source.size]
            rounded = np.clip(source / measures + zero, -maximum, maximum).astype(offset.dtype)
            expected.extend((rounded, (rounded.astype(np.float32) - zero) * measures))
        return (inputs, outputs), [((source, scale, *offsets), tuple(expected))]
    if case == "native-batch-statistics-domain":
        stat = tensor(f, 2)
        inputs = (("data", tensor(f, ("dynamic", 0), 2)), ("scale", stat), ("bias", stat),
                  ("running_mean", stat), ("running_variance", stat))
        outputs = (("mean", stat),)
        data, v = array([[1, 3], [3, 5]]), array([1, 1])
        return (inputs, outputs), [((data, v, v, v, v), (data.mean(axis=0),))]
    if case == "native-symbolic-suffix-norm":
        data = tensor(d, ("dynamic", 0), ("dynamic", 1))
        inputs = (("x", data), ("scale", tensor(f, 2)), ("bias", tensor(d, 2)))
        outputs = (("layer", data), ("rms", data))
        gains, offsets = array([2, 1]), array([1, -1], np.float64)
        examples = []
        for x in (array([[1, 3]], np.float64), np.empty((0, 2), np.float64)):
            centered = x - x.mean(axis=-1, keepdims=True)
            layer = centered / np.sqrt(np.mean(centered ** 2, axis=-1, keepdims=True) + 3) * gains + offsets
            rms = x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 4) * gains
            examples.append(((x, gains, offsets), (layer, rms)))
        return (inputs, outputs), examples
    if case == "native-centered-reductions":
        groups, samples = ("dynamic", 0), ("dynamic", 1)
        dims = tensor(d, groups, samples)
        inputs = (("x", dims), ("half", tensor(onnx.TensorProto.FLOAT16, 2)))
        outputs = (("variance", tensor(d, groups, 1)), ("std", tensor(d, groups)), ("elementwise", dims),
                   ("narrow", tensor(onnx.TensorProto.FLOAT16, 1)))
        half = array([2048, 2050], np.float16)
        data = (array([[1, 3, 5], [10, 10, 10]], np.float64), np.empty((0, 3), np.float64))
        return (inputs, outputs), [
            ((x, half), (np.var(x, axis=-1, keepdims=True, ddof=1), np.std(x, axis=-1), np.zeros_like(x),
                         np.var(half.astype(np.float32), keepdims=True).astype(np.float16))) for x in data
        ]
    if case == "native-masked-reductions":
        rows, lanes = ("dynamic", 0), ("dynamic", 1)
        inputs = (("x", tensor(d, rows, lanes)), ("mask", tensor(b, lanes)))
        outputs = (("sum", tensor(d, rows)), ("mean", tensor(d, rows)))
        one = array([[1, np.nan, 5], [7, np.inf, 11]], np.float64)
        none = array([[np.nan, 2, np.nan], [3, np.inf, 5]], np.float64)
        result = []
        for x, mask in ((one, array([True, False, True], bool)), (none, np.zeros(3, dtype=bool)),
                        (np.empty((2, 0), np.float64), np.empty(0, dtype=bool)),
                        (array([[-0.0], [4]], np.float64), np.ones(1, dtype=bool))):
            selected = np.where(mask, x, 0)
            total = selected[:, 0] if x.shape[1] == 1 else selected.sum(axis=-1)
            count = np.count_nonzero(mask)
            mean = total / count if count else np.full(x.shape[0], np.nan, np.float64)
            result.append(((x, mask), (total, mean)))
        return (inputs, outputs), result
    if case == "native-unit-slice-window":
        x = array([[1, 2, 3, np.nan], [5, 6, 7, np.inf]], np.float64)
        inputs = (("x", tensor(d, 2, ("dynamic", 0))), ("starts", tensor(i, 1)), ("ends", tensor(i, 1)))
        outputs = (("logical_shape", tensor(i, 2)), ("size", tensor(i)), ("sum", tensor(d, 2)),
                   ("mean", tensor(d, 2)), ("log_sum_exp", tensor(d, 2)))
        lowest = np.iinfo(np.int64).min
        datasets = []
        for data, start, end in ((x, 2, lowest), (x, 3, 2), (x, 0, 0), (x[:, :0], 0, lowest)):
            selected = data[:, start:end:-1]
            total = selected.sum(axis=-1)
            mean = total / selected.shape[-1] if selected.shape[-1] else np.full(2, np.nan, np.float64)
            lse = np.logaddexp.reduce(selected, axis=-1, initial=-np.inf)
            datasets.append(((data, array([start], np.int64), array([end], np.int64)),
                             (array(selected.shape, np.int64), array(selected.size, np.int64), total, mean, lse)))
        return (inputs, outputs), datasets
    if case == "native-runtime-softmax-adjoints":
        lanes = tensor(f, 4)
        inputs = (("data", lanes), ("dims", tensor(i, ("dynamic", 0))), ("seed", lanes))
        outputs = (("soft", lanes), ("d_soft", lanes), ("d_log", lanes))
        data, seed = array([0, np.log(3), 0, np.log(3)]), array([2, 6, 4, 2])
        datasets = []
        for shape in ((4,), (2, 2)):
            logits, weights = data.reshape(shape), seed.reshape(shape)
            exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
            p = exp / exp.sum(axis=-1, keepdims=True)
            d_soft = p * (weights - (weights * p).sum(axis=-1, keepdims=True))
            d_log = weights - p * weights.sum(axis=-1, keepdims=True)
            datasets.append(((data, array(shape, np.int64), seed), (p.ravel(), d_soft.ravel(), d_log.ravel())))
        return (inputs, outputs), datasets
    if case == "native-runtime-suffix-softmax":
        lanes = tensor(f, 4)
        inputs = (("data", lanes), ("dims", tensor(i, ("dynamic", 0))), ("seed", lanes))
        outputs = (("soft", lanes), ("gradient", lanes), ("matrix_shape", tensor(i, 2)))
        data, seed = array([0, np.log(3), 0, np.log(3)]), array([2, 6, 4, 2])
        datasets = []
        for shape in ((1, 2, 2), (2, 2)):
            matrix = data.reshape(shape[0], -1)
            exp = np.exp(matrix - matrix.max(axis=1, keepdims=True))
            p = exp / exp.sum(axis=1, keepdims=True)
            weights = seed.reshape(matrix.shape)
            derivative = p * (weights - (p * weights).sum(axis=1, keepdims=True))
            datasets.append(((data, array(shape, np.int64), seed),
                             (p.ravel(), derivative.ravel(), array(matrix.shape, np.int64))))
        return (inputs, outputs), datasets
    if case == "native-runtime-weighted-classification":
        lanes, labels = tensor(f, 8), tensor(i, 2)
        inputs = (("scores", lanes), ("labels", labels), ("sizes", tensor(i, ("dynamic", 0))),
                  ("label_sizes", tensor(i, ("dynamic", 1))), ("weights", tensor(f, ("dynamic", 2))))
        outputs = (("loss", tensor(f)), ("logp", lanes), ("gradient", lanes))
        base, labels, weights = np.zeros(8, np.float32), array([1, 3], np.int64), array([2, 3, 5, 7])
        singular = array([np.nan, 0, np.nan, 0, np.nan, 0, np.nan, 0])
        datasets = []
        for scores, indices, axes in ((base, labels, (2, 4)), (base, labels, (1, 4, 2)),
                                      (singular, array([-100, 3], np.int64), (1, 4, 2))):
            sizes = (axes[0], *axes[2:])
            x, target = scores.reshape(axes), indices.reshape(sizes)
            terms = np.exp(x - x.max(axis=1, keepdims=True))
            p = terms / terms.sum(axis=1, keepdims=True)
            one_hot = np.arange(axes[1]).reshape((1, axes[1]) + (1,) * (x.ndim - 2)) == np.expand_dims(target, 1)
            keep = target != -100
            selected = np.where(keep, weights[np.where(keep, target, 0)], 0)
            scale = selected / selected.sum()
            logp = np.log(p)
            loss = -(np.where(one_hot, logp, 0).sum(axis=1) * scale).sum()
            gradient = np.where(np.expand_dims(keep, 1), (p - one_hot) * np.expand_dims(scale, 1), 0)
            datasets.append(((scores, indices, array(axes, np.int64), array(sizes, np.int64), weights),
                             (array(loss), logp.ravel(), gradient.ravel())))
        return (inputs, outputs), datasets
    if case == "native-accurate-unary":
        tiny = 2.0 ** -58
        x = array([tiny, -tiny, -0.0, 0.0, -1.0, np.nextafter(-1.0, 0.0), 0.5, -0.5, 10,
                   np.inf, -np.inf, np.nan, -2], np.float64)
        small = array([tiny, -tiny], np.float64)
        half = array([2.0 ** -12, -(2.0 ** -12), -0.0, 0.5], np.float16)
        brain = array([2.0 ** -9, -(2.0 ** -9), -0.0, -0.5], "bfloat16")
        h, bf = onnx.TensorProto.FLOAT16, onnx.TensorProto.BFLOAT16
        inputs = (("x", tensor(d, 13)), ("tiny", tensor(d, 2)), ("half", tensor(h, 4)), ("brain", tensor(bf, 4)))
        outputs = tuple((name, tensor(t, n)) for prefix, t, n in (("", d, 13), ("tiny_", d, 2), ("half_", h, 4), ("brain_", bf, 4))
                        for name in (prefix + "expm1", prefix + "log1p"))
        with np.errstate(invalid="ignore", divide="ignore"):
            expected = tuple((fn(values.astype(np.float64)) * scale).astype(values.dtype)
                             for values, scale in ((x, 1), (small, 2.0 ** 60), (half, 1), (brain, 1))
                             for fn in (np.expm1, np.log1p))
        return (inputs, outputs), [((x, small, half, brain), expected)]
    if case == "native-finite-predicate":
        shape = ("dynamic", 0)
        x = array([-0.0, 0.0, np.finfo(np.float64).max, np.nan, np.inf, -np.inf], np.float64)
        brain = array([-0.0, 0.0, float.fromhex("0x1.fep127"), np.nan, np.inf, -np.inf], "bfloat16")
        inputs = (("x", tensor(d, shape)), ("brain", tensor(onnx.TensorProto.BFLOAT16, 6)))
        outputs = (("finite", tensor(b, shape)), ("brain_finite", tensor(b, 6)))
        return (inputs, outputs), [((values, brain), (np.isfinite(values), np.isfinite(brain))) for values in (x, x[:0])]
    if case == "native-typed-clamp":
        n = ("dynamic", 0)
        h, bf = onnx.TensorProto.FLOAT16, onnx.TensorProto.BFLOAT16
        inputs = (("x", tensor(d, n)), ("half", tensor(h, 4)), ("brain", tensor(bf, 4)))
        outputs = (("bounded", tensor(d, n)), ("bounded_half", tensor(h, 4)), ("bounded_brain", tensor(bf, 4)))
        x = array([-np.inf, -1, -0.0, 0.0, .75, np.inf, np.nan], np.float64)
        half = array([-2, -0.0, .5, np.inf], np.float16)
        brain = half.astype("bfloat16")
        clip = lambda v: np.clip(v.astype(np.float64), -.75, 1.5).astype(v.dtype)
        return (inputs, outputs), [((values, half, brain), (clip(values), clip(half), clip(brain))) for values in (x, x[:0])]
    if case == "native-physical-float8-clamp":
        x = array([-np.inf, -0.0, .5, 1, np.inf, np.nan])
        return ((("x", tensor(f, 6)),), (("bounded", tensor(f, 6)),)), [((x,), (np.clip(x, -1, 2),))]
    if case == "native-mixed-promotion":
        signature = ((("x", tensor(f, 2, 1)), ("y", tensor(d, 1, 3)),
                      ("a", tensor(onnx.TensorProto.INT32, 2, 1)), ("b", tensor(i, 1, 3)),
                      ("half", tensor(onnx.TensorProto.FLOAT16, 2)), ("brain", tensor(onnx.TensorProto.BFLOAT16, 2))),
                     tuple((name, tensor(dtype, 2, 3)) for name, dtype in (
                         ("sum", d), ("less", b), ("not_equal", b), ("select", d),
                         ("maximum", i), ("equal", b))) + (("product", tensor(f, 2)),))
        x, y = array([[16777216], [-1]]), array([[16777216.5, -1, np.nan]], np.float64)
        small, large = array([[-2], [42]], np.int32), array([[(1 << 55) + 1, -2, -(1 << 63)]], np.int64)
        half, brain = array([1.5, 0.125], np.float16), array([2, -0.5], "bfloat16")
        less = x < y
        return signature, [((x, y, small, large, half, brain),
                            (x + y, less, x != y, np.where(less, x, y), np.maximum(small, large),
                             small == large, half.astype(np.float32) * brain.astype(np.float32)))]
    if case == "native-text-composition":
        text = onnx.TensorProto.STRING
        inputs = (("left", tensor(text, 2, 1)), ("right", tensor(text, 1, 2)))
        outputs = (("joined", tensor(text, 2, 2)), ("tokens", tensor(text, 2, 2, ("dynamic", 0))),
                   ("counts", tensor(i, 2, 2)), ("equal", tensor(b, 2, 2)), ("matches", tensor(b, 2, 2)),
                   ("filtered", tensor(text, 1, ("dynamic", 1))))
        left, right = array([["red|"], [""]], object), array([["blue", ""]], object)
        return (inputs, outputs), [
            ((left, right), (array([["red|blue", "red|"], ["blue", ""]], object),
                             array([[["red", "blue"], ["red", ""]], [["blue", ""], ["", ""]]], object),
                             array([[2, 2], [1, 1]], np.int64), array([[False, True], [False, True]], bool),
                             array([[True, True], [False, False]], bool), array([[""]], object))),
        ]
    if case == "native-rebound-zipmap":
        inputs = (("scores", tensor(f, ("dynamic", 0), 2)),)
        words, ids = ("雪\0", "β"), ((1 << 55) + 1, -17)
        outputs = tuple((name, ("sequence_type", ("map_type", kind, tensor(f)))) for name, kind in (
            ("text_maps", onnx.TensorProto.STRING), ("integer_maps", i)))
        scores = np.array([0x80000000, 0x7fca0123, 0x40e00000, 0xff800000], np.uint32).view(np.float32).reshape(2, 2)
        return (inputs, outputs), [
            ((x,), tuple([{key: np.asarray(row[col]) for col, key in enumerate(labels)} for row in x]
                         for labels in (words, ids))) for x in (scores, scores[:0])]
    if case == "native-unpack-packed-sequence":
        lengths = (("dynamic", n) for n in range(4))
        inputs = tuple((name, tensor(kind, length)) for (name, kind), length in zip(
            (("data", f), ("lane_offsets", i), ("dimensions", i), ("shape_offsets", i)), lengths, strict=True))
        outputs = (("sequence", ("sequence_type", ("tensor_type", f, None))),)
        lanes = array([-0.0, 7, 9, 11, 13])
        zero = array([0], np.int64)
        return (inputs, outputs), [
            ((lanes, array([0, 1, 1, 5], np.int64), array([2, 0, 2, 2], np.int64), array([0, 0, 2, 4], np.int64)),
             ([lanes[0].reshape(()), np.empty((2, 0), dtype=np.float32), lanes[1:].reshape(2, 2)],)),
            ((lanes[:0], zero, zero[:0], zero), ([],)),
        ]
    if case == "native-packed-sequence-map":
        def length(n):
            return ("dynamic", n)

        inputs = (("values", tensor(f, length(0))), ("tags", tensor(i, length(1))))
        outputs = (("products", tensor(f, length(2))), ("offsets", tensor(i, length(3))),
                   ("labels", tensor(i, length(4))))
        values, tags = array([2, 5]), array([0, 1], np.int64)
        return (inputs, outputs), [
            ((values, tags), (values * 3, np.arange(3, dtype=np.int64), tags + 10)),
            ((values[:0], tags[:0]), (values[:0], np.zeros(1, dtype=np.int64), tags[:0])),
        ]
    if case in ("native-masked-scan", "native-symbolic-masked-scan", "native-symbolic-masked-scan-carry"):
        symbolic = case != "native-masked-scan"
        carry_only = case.endswith("-carry")
        time = ("dynamic", 0) if symbolic else 3
        inputs = (("initial", tensor(d, 3, 2)), ("indices", tensor(i, time, 2, 3)),
                  ("factors", tensor(d, time)), ("table", tensor(d, 5)), ("lengths", tensor(i, 3)))
        outputs = (("last", tensor(d, 3, 2)),)
        if not carry_only:
            outputs += (("history", tensor(d, time, 3, 2)), ("saved_lookup", tensor(d, time, 2, 3)))
        initial = array([[10, 100], [1, 10], [2, 20]], np.float64)
        indices = array([[[99, 1, 2], [99, 2, 4]], [[99, 3, 1], [99, 4, 3]],
                         [[99, 99, 4], [99, 99, 2]]], np.int64)
        factors, table = array([2, 3, 5], np.float64), np.arange(5, dtype=np.float64)
        datasets = []
        for n in ((0, 1, 3) if symbolic else (3,)):
            lengths = np.minimum([0, 2, 3], n).astype(np.int64)
            last = initial.copy()
            history, saved = np.zeros((n, 3, 2)), np.zeros_like(indices[:n], dtype=np.float64)
            for row, length in enumerate(lengths):
                for step in reversed(range(length)):
                    lookup = table[indices[step, :, row]]
                    last[row] = last[row] * factors[step] + lookup
                    history[step, row] = last[row]
                    saved[step, :, row] = lookup
            datasets.append(((initial, indices[:n], factors[:n], table, lengths),
                             (last,) if carry_only else (last, history, saved)))
        return (inputs, outputs), datasets
    if case == "native-masked-scan-while":
        row, vector = tensor(d, 3), tensor(i, 3)
        inputs = (("initial", row), ("indices", tensor(i, 3, 3)), ("bounds", vector),
                  ("table", tensor(d, 4)), ("lengths", vector))
        outputs = (("last", row), ("history", tensor(d, 3, 3)))
        initial = array([10, 20, 30], np.float64)
        indices = array([[99, 99, 99], [99, 1, 2], [99, 99, 3]], np.int64)
        bounds, table = array([0, 2, 3], np.int64), array([5, 7, 11, 13], np.float64)
        datasets = []
        for lengths in (array([0, 2, 3], np.int64), array([0, 0, 0], np.int64)):
            last, history = initial.copy(), np.zeros((3, 3), np.float64)
            for column, length in enumerate(lengths):
                for step in range(length):
                    for turn in range(bounds[step]):
                        last[column] += table[indices[step, column]] * (1 if turn == 0 else 2)
                    history[step, column] = last[column]
            datasets.append(((initial, indices, bounds, table, lengths), (last, history)))
        return (inputs, outputs), datasets
    if case == "native-masked-scan-while-pullback":
        row, stream, lengths_type = tensor(d, 3), tensor(d, 3, 3), tensor(i, 3)
        inputs = (("initial", row), ("stream", stream), ("bounds", lengths_type), ("lengths", lengths_type))
        outputs = (("last", row), ("history", stream), ("d_initial", row), ("d_stream", stream))
        initial = array([10, 20, 30], np.float64)
        nan = np.nan
        data = array([[nan, nan, nan], [nan, 2, 3], [nan, nan, 5]], np.float64)
        bounds = array([0, 2, 1], np.int64)
        datasets = []
        for lengths in (array([0, 2, 3], np.int64), array([0, 0, 0], np.int64)):
            last, history = initial.copy(), np.zeros_like(data)
            d_initial, d_stream = np.ones_like(initial), np.zeros_like(data)
            for column, length in enumerate(lengths):
                for step in range(length):
                    trips = int(bounds[step])
                    if trips:
                        last[column] = (2 * last[column] + data[step, column]) * 2 ** (trips - 1)
                    history[step, column] = last[column]
                for step in reversed(range(length)):
                    trips = int(bounds[step])
                    d_initial[column] += 1
                    if trips:
                        d_stream[step, column] = d_initial[column] * 2 ** (trips - 1)
                        d_initial[column] *= 2 ** trips
            datasets.append(((initial, data, bounds, lengths), (last, history, d_initial, d_stream)))
        return (inputs, outputs), datasets
    if case == "native-masked-scan-while-shared-pullback":
        rows, stream, vector, parameters = tensor(d, 3, 2), tensor(d, 3, 3, 2), tensor(i, 3), tensor(d, 2)
        inputs = (("initial", rows), ("stream", stream), ("bounds", vector), ("weights", parameters), ("lengths", vector))
        outputs = (("last", rows), ("history", stream), ("d_initial", rows), ("d_weights", parameters))
        initial = array([[5, 7], [1, 2], [3, 4]], np.float64)
        data = np.full((3, 3, 2), np.nan)
        data[1, 1:] = [[1, 2], [3, 4]]
        data[2, 2] = [1, 2]
        bounds = array([0, 2, 1], np.int64)
        datasets = []
        for lengths in (array([0, 2, 3], np.int64), array([0, 0, 0], np.int64)):
            weights = array([2, 3] if lengths.any() else [np.nan, np.nan], np.float64)
            last, history = initial.copy(), np.zeros_like(data)
            d_initial, d_weights = np.zeros_like(initial), np.zeros_like(weights)
            # Propagate tangents forward, independently of the transpose used by Synaptik.
            for row, length in enumerate(lengths):
                initial_tangent, weight_tangent = np.ones_like(weights), np.zeros_like(weights)
                for step in range(length):
                    for _ in range(bounds[step]):
                        weight_tangent = weight_tangent * weights + last[row]
                        initial_tangent = initial_tangent * weights
                        last[row] = last[row] * weights + data[step, row]
                    history[step, row] = last[row]
                    d_initial[row] += initial_tangent
                    d_weights += weight_tangent
                d_initial[row] += initial_tangent
                d_weights += weight_tangent
            datasets.append(((initial, data, bounds, weights, lengths), (last, history, d_initial, d_weights)))
        return (inputs, outputs), datasets
    if case == "native-masked-scan-rng":
        indices, vector, stamp = tensor(i, 3, 3), tensor(i, 3), tensor(i, 2)
        inputs = (("stream", indices), ("lengths", vector), ("cursor", stamp))
        outputs = (("successor", stamp), ("samples", indices), ("draws", tensor(d, 3, 3)))
        stream = array([[11, 12, 13], [21, 22, 23], [31, 32, 33]], np.int64)
        key, start = -17, -1
        datasets = []
        for lengths in (array([2, 0, 3], np.int64), array([0, 0, 0], np.int64)):
            cursor = start
            samples, draws = np.zeros_like(stream), np.zeros(stream.shape, np.float64)
            for row, length in enumerate(lengths):
                for step, source in enumerate(reversed(range(length))):
                    samples[row, step] = stream[row, source]
                    draws[row, step] = (splitmix_word(key, cursor) >> 11) / (1 << 53)
                    cursor += 1
            datasets.append(((stream, lengths, array([key, start], np.int64)),
                             (array([key, cursor], np.int64), samples, draws)))
        return (inputs, outputs), datasets
    if case == "native-masked-scan-loop-rng":
        stamp = tensor(i, 2)
        inputs = (("stream", tensor(i, 2, 3)), ("lengths", tensor(i, 2)), ("cursor", stamp))
        outputs = (("successor", stamp), ("draws", tensor(d, 2, 3)))
        stream = array([[0, 2, 7], [1, 7, 7]], np.int64)
        key, start = -17, -1
        datasets = []
        for lengths in (array([2, 1], np.int64), array([0, 0], np.int64)):
            cursor, draws = start, np.zeros(stream.shape, np.float64)
            for row, length in enumerate(lengths):
                for step, source in enumerate(reversed(range(length))):
                    for _ in range(stream[row, source]):
                        draws[row, step] += (splitmix_word(key, cursor) >> 11) / (1 << 53)
                        cursor += 1
            datasets.append(((stream, lengths, array([key, start], np.int64)), (array([key, cursor], np.int64), draws)))
        return (inputs, outputs), datasets
    if case == "native-masked-scan-if":
        row, series = tensor(d, 3), tensor(d, 3, 3)
        indices, vector = tensor(i, 3, 3), tensor(i, 3)
        inputs = (("initial", row), ("yes", indices), ("no", indices), ("flags", vector),
                  ("table", tensor(d, 4)), ("lengths", vector))
        outputs = (("last", row), ("history", series))
        initial = array([10, 20, 30], np.float64)
        yes = array([[99, 1, 2], [99, 99, 99], [99, 99, 3]], np.int64)
        no = array([[99, 99, 99], [99, 99, 0], [99, 99, 99]], np.int64)
        flags, table = array([1, 0, 1], np.int64), array([5, 7, 11, 13], np.float64)
        lengths = array([0, 1, 3], np.int64)
        last, history = initial.copy(), np.zeros((3, 3), np.float64)
        for column, length in enumerate(lengths):
            for step in reversed(range(length)):
                last[column] += table[yes[step, column]] if flags[step] else -table[no[step, column]]
                history[step, column] = last[column]
        return (inputs, outputs), [((initial, yes, no, flags, table, lengths), (last, history))]
    if case == "native-masked-scan-if-pullback":
        row, series, vector = tensor(d, 3), tensor(d, 3, 3), tensor(i, 3)
        inputs = (("initial", row), ("stream", series), ("flags", vector), ("lengths", vector))
        outputs = (("last", row), ("history", series), ("d_initial", row), ("d_stream", series))
        initial = array([10, 20, 30], np.float64)
        stream = array([[np.nan, 2, 3], [np.nan, np.nan, 4], [np.nan, np.nan, 5]], np.float64)
        flags = array([1, 0, 1], np.int64)
        datasets = []
        for lengths in (array([0, 1, 3], np.int64), array([0, 0, 0], np.int64)):
            last, history = initial.copy(), np.zeros_like(stream)
            d_initial, d_stream = np.ones_like(initial), np.zeros_like(stream)
            for row, length in enumerate(lengths):
                d_initial[row] += length
                for step in range(length):
                    x = stream[step, row]
                    delta, slope = ((x + 1) ** 2, 2 * (x + 1)) if flags[step] else (-x, -1)
                    last[row] += delta
                    history[step, row] = last[row]
                    d_stream[step, row] = (1 + length - step) * slope
            datasets.append(((initial, stream, flags, lengths), (last, history, d_initial, d_stream)))
        return (inputs, outputs), datasets
    if case == "native-captured-masked-scan":
        row, series = tensor(d, 2), tensor(d, ("dynamic", 0), 2)
        inputs = (("initial", row), ("stream", series), ("lengths", tensor(i, 2)))
        outputs = (("last", row), ("history", series), ("previous", series), ("d_initial", row), ("d_stream", series))
        initial = np.array([1, 3], np.float64)
        stream = np.array([[2, 11], [5, np.nan], [7, np.nan]], np.float64)

        def evaluate(stream, lengths):
            last = initial.copy()
            d_initial = np.ones_like(initial)
            history, previous, d_stream = (np.zeros_like(stream) for _ in range(3))
            for row, length in enumerate(lengths):
                for time in reversed(range(length)):
                    previous[time, row] = 2 * last[row]
                    last[row] = previous[time, row] + stream[time, row]
                    history[time, row] = last[row]
                for time in range(length):
                    d_stream[time, row] = d_initial[row] + 1
                    d_initial[row] = 2 * d_stream[time, row]
            return ((initial, stream, np.array(lengths, np.int64)), (last, history, previous, d_initial, d_stream))

        return (inputs, outputs), [evaluate(stream, [3, 1]), evaluate(stream[:0], [0, 0]), evaluate(stream[:1], [0, 1])]
    if case == "native-batch-major-scan":
        row, series, lengths_type = tensor(d, 2, 2), tensor(d, 2, 3, 2), tensor(i, 2)
        inputs = (("initial", row), ("stream", series), ("lengths", lengths_type))
        outputs = (("last", row), ("history", series), ("d_stream", series))
        start = array([[7, 9], [1, 10]], np.float64)
        data = array([[[np.nan] * 2] * 3, [[2, 3], [4, 5], [np.nan] * 2]], np.float64)
        samples = []
        for length in (0, 2):
            lengths = array([0, length], np.int64)
            last = start.copy()
            history, derivative = np.zeros_like(data), np.zeros_like(data)
            for row_index, count in enumerate(lengths):
                for position, source in enumerate(reversed(range(count))):
                    values = data[row_index, source]
                    last[row_index] += values**2
                    history[row_index, position] = last[row_index]
                    derivative[row_index, source] = 2 * values * (1 + count - position)
            samples.append(((start, data, lengths), (last, history, derivative)))
        return (inputs, outputs), samples
    if case == "native-symbolic-blocked-quantization":
        axes = [("dynamic", axis) for axis in range(6)]
        i8 = onnx.TensorProto.INT8
        inputs = (("data", tensor(f, *axes[:2])), ("scale", tensor(f, *axes[2:4])), ("zero", tensor(i8, *axes[4:])))
        outputs = (("quantized", tensor(i8, *axes[:2])), ("restored", tensor(f, *axes[:2])))
        data = array([[1, 5, 6], [-3, 2, 3]])
        scale = array([[2, 3], [1, 4]])
        zero = array([[1, -2], [0, 3]], np.int8)
        samples = []
        for source, steps, offset in ((data, scale, zero), (data[:, :0], scale[:, :0], zero[:, :0])):
            actual_steps = np.repeat(steps, 2, axis=1)[:, :source.shape[1]]
            actual_offset = np.repeat(offset, 2, axis=1)[:, :source.shape[1]]
            quantized = np.clip(np.rint(source / actual_steps) + actual_offset, -128, 127).astype(np.int8)
            restored = (quantized.astype(np.int32) - actual_offset).astype(np.float32) * actual_steps
            samples.append(((source, steps, offset), (quantized, restored)))
        return (inputs, outputs), samples
    if case == "native-symbolic-axial-quantization":
        axes = [("dynamic", axis) for axis in range(4)]
        i8 = onnx.TensorProto.INT8
        inputs = (("data", tensor(f, *axes[:2])), ("scale", tensor(f, axes[2])), ("zero", tensor(i8, axes[3])))
        outputs = (("quantized", tensor(i8, *axes[:2])), ("restored", tensor(f, *axes[:2])))
        data = array([[1, 5, 6], [-3, 2, 3]])
        samples = []
        for scale, offset in ((array([2, 3, 1]), array([1, -2, 0], np.int8)),
                              (array([2]), array([1], np.int8))):
            quantized = np.clip(np.rint(data / scale) + offset, -128, 127).astype(np.int8)
            restored = (quantized.astype(np.int32) - offset).astype(np.float32) * scale
            samples.append(((data, scale, offset), (quantized, restored)))
        return (inputs, outputs), samples
    if case == "native-quantization-runtime-singletons":
        i8 = onnx.TensorProto.INT8
        inputs = (("data", tensor(f, 3)), ("scale", tensor(f)), ("steps", tensor(f, ("dynamic", 0))),
                  ("zero", tensor(i8, ("dynamic", 1))))
        outputs = (("scalar_q", tensor(i8, 3)), ("scalar_y", tensor(f, 3)),
                   ("vector_q", tensor(i8, 3)), ("vector_y", tensor(f, 3)))
        data, scale, steps, offset = array([2, 5, -9]), array(2), array([4]), array([3], np.int8)
        return (inputs, outputs), [((data, scale, steps, offset),
                                    (array([4, 5, -1], np.int8), array([2, 4, -8]),
                                     array([3, 4, 1], np.int8), array([0, 4, -8])))]
    if case == "native-runtime-rank-quantization":
        axes = [("dynamic", axis) for axis in range(4)]
        i8 = onnx.TensorProto.INT8
        inputs = (("source", tensor(f, axes[0])), ("layout", tensor(i, axes[1])),
                  ("scale", tensor(f, axes[2])), ("zero", tensor(i8, axes[3])))
        outputs = (("quantized", tensor(i8, axes[0])), ("restored", tensor(f, axes[0])))
        data = array([1, 5, 6, -3, 2, 3])
        samples = []
        for source, dimensions, scales, offsets in (
                (data, [2, 3], [2, 3, 1], [1, -2, 0]), (data, [3, 2], [2, 1], [1, 0]),
                (array([5]), [], [2], [1])):
            shape, scale, zero = array(dimensions, np.int64), array(scales), array(offsets, np.int8)
            values = source.reshape(dimensions)
            quantized = np.clip(np.rint(values / scale) + zero, -128, 127).astype(np.int8)
            restored = (quantized.astype(np.int32) - zero).astype(np.float32) * scale
            samples.append(((source, shape, scale, zero), (quantized.reshape(-1), restored.reshape(-1))))
        return (inputs, outputs), samples
    if case == "native-runtime-rank-blocked-quantization":
        axes = [("dynamic", axis) for axis in range(4)]
        i8 = onnx.TensorProto.INT8
        inputs = (("source", tensor(f, axes[0])), ("layout", tensor(i, axes[1])),
                  ("scale", tensor(f, *axes[2:])), ("zero", tensor(i8, *axes[2:])))
        outputs = (("quantized", tensor(i8, axes[0])), ("restored", tensor(f, axes[0])))
        data = array([1, 5, 6, -3, 2, 3])
        scale, zero = array([[2, 3], [1, 4]]), array([[1, -2], [0, 3]], np.int8)
        steps, offsets = np.repeat(scale, 2, axis=1)[:, :3], np.repeat(zero, 2, axis=1)[:, :3]
        quantized = np.clip(np.rint(data.reshape(2, 3) / steps) + offsets, -128, 127).astype(np.int8)
        restored = (quantized.astype(np.int32) - offsets).astype(np.float32) * steps
        return (inputs, outputs), [((data, array([2, 3], np.int64), scale, zero),
                                    (quantized.reshape(-1), restored.reshape(-1)))]
    if case == "native-symbolic-byte-convolution":
        axes = [("dynamic", axis) for axis in range(10)]
        u8, i8, i32 = onnx.TensorProto.UINT8, onnx.TensorProto.INT8, onnx.TensorProto.INT32
        inputs = (("data", tensor(u8, *axes[:3])), ("weights", tensor(i8, *axes[3:6])),
                  ("filter_scale", tensor(f, axes[6])), ("filter_zero", tensor(i8, axes[7])), ("bias", tensor(i32, axes[8])))
        result_axes = (axes[0], axes[3], axes[9])
        outputs = (("accumulated", tensor(i32, *result_axes)), ("quantized", tensor(u8, *result_axes)))
        samples = []
        for data, weights, scale, zero, bias in (
                (array([[[11, 14, 10, 8]]], np.uint8), array([[[1, 4]]], np.int8),
                 array([.5]), array([-1], np.int8), array([2], np.int32)),
                (array([[[13, 10, 9], [12, 15, 14]]], np.uint8),
                 array([[[0], [2]], [[-1], [0]]], np.int8),
                 array([.5, 1]), array([-1, -3], np.int8), array([4, -2], np.int32))):
            length = weights.shape[2]
            count = data.shape[2] - length + 1
            centered = data.astype(np.int64) - 10
            filter_values = weights.astype(np.int64) - zero[:, None, None]
            accumulated = np.empty((data.shape[0], weights.shape[0], count), dtype=np.int32)
            for pos in range(count):
                accumulated[:, :, pos] = np.einsum("bck,mck->bm", centered[:, :, pos:pos + length], filter_values)
            biased = (accumulated.astype(np.int64) + bias[None, :, None]).astype(np.int32)
            quantized = np.clip(np.rint(biased * (scale[None, :, None] * .5) + 10), 0, 255).astype(np.uint8)
            samples.append(((data, weights, scale, zero, bias), (accumulated, quantized)))
        return (inputs, outputs), samples
    if case == "native-symbolic-appended-attention":
        axes = [("dynamic", axis) for axis in range(21)]
        q, k, v, pk, pv = (tensor(f, *axes[start:start + 4]) for start in range(0, 20, 4))
        inputs = (("query", q), ("key", k), ("value", v), ("past_key", pk), ("past_value", pv))
        outputs = (("output", tensor(f, *axes[:3], axes[11])),
                   ("present_key", tensor(f, axes[0], axes[5], axes[20], axes[3])),
                   ("present_value", tensor(f, axes[0], axes[5], axes[20], axes[11])),
                   ("d_value", v), ("d_past_value", pv))

        def evaluate(query, key, value, past_key, past_value):
            joined_keys = np.concatenate((past_key, key), axis=2)
            joined_values = np.concatenate((past_value, value), axis=2)
            groups = query.shape[1] // key.shape[1]
            repeated = np.repeat(joined_values, groups, axis=1)
            # All supplied queries are zero, so their weights are uniform over the complete cache.
            output = np.broadcast_to(repeated.mean(axis=2, keepdims=True), (*query.shape[:3], value.shape[-1]))
            cotangent = np.float32(groups * query.shape[2] / joined_values.shape[2])
            return ((query, key, value, past_key, past_value),
                    (output, joined_keys, joined_values, np.full_like(value, cotangent), np.full_like(past_value, cotangent)))

        query = np.zeros((1, 2, 2, 2), np.float32)
        key, value = array([[[[5, 6]]]]), array([[[[5]]]])
        past_key, past_value = array([[[[1, 2], [3, 4]]]]), array([[[[1], [3]]]])
        return (inputs, outputs), [evaluate(query, key, value, past_key, past_value),
                                   evaluate(query[:, :, :0], key, value, past_key, past_value),
                                   evaluate(query, key, value, past_key[:, :, :0], past_value[:, :, :0])]
    if case == "native-symbolic-rotary":
        axes = [("dynamic", dimension) for dimension in range(9)]
        x_type, c_type, s_type = tensor(f, *axes[:3]), tensor(f, *axes[3:5]), tensor(f, *axes[5:7])
        inputs = (("x", x_type), ("cosine", c_type), ("sine", s_type), ("positions", tensor(i, *axes[7:])))
        outputs = (("output", x_type), ("d_x", x_type), ("d_cosine", c_type), ("d_sine", s_type))

        def evaluate(x, cosine, sine, positions):
            heads = x.reshape(*x.shape[:2], 2, x.shape[-1] // 2)
            rotated = heads.copy()
            d_x, d_c, d_s = np.ones_like(heads), np.zeros_like(cosine), np.zeros_like(sine)
            for batch, step in np.ndindex(positions.shape):
                source = positions[batch, step] % cosine.shape[0]
                for head in range(2):
                    for pair in range(2):
                        lane = 2 * pair
                        a, b = heads[batch, step, head, lane:lane + 2]
                        c, s = cosine[source, pair], sine[source, pair]
                        rotated[batch, step, head, lane:lane + 2] = (a * c - b * s, a * s + b * c)
                        d_x[batch, step, head, lane:lane + 2] = (c + s, c - s)
                        d_c[source, pair] += a + b
                        d_s[source, pair] += a - b
            return ((x, cosine, sine, positions), (rotated.reshape(x.shape), d_x.reshape(x.shape), d_c, d_s))

        x = np.arange(1, 25, dtype=np.float32).reshape(1, 2, 12)
        cosine, sine = array([[1, 1, 9], [0, 0, 8]]), array([[0, 0, 7], [1, 1, 6]])
        short = np.arange(1, 9, dtype=np.float32).reshape(1, 1, 8)
        return (inputs, outputs), [evaluate(x, cosine, sine, array([[-1, 0]], np.int64)),
                                   evaluate(short, array([[0, 0]]), array([[1, 1]]), array([[0]], np.int64)),
                                   evaluate(x[:, :0], cosine, sine, np.empty((1, 0), np.int64))]
    if case == "native-symbolic-swiglu":
        gate_shape = tensor(d, ("dynamic", 0), ("dynamic", 1))
        value_shape = tensor(d, ("dynamic", 2), ("dynamic", 3))
        inputs = (("gate", gate_shape), ("value", value_shape))
        outputs = (("output", gate_shape), ("d_gate", gate_shape), ("d_value", value_shape))
        cases = [(array([[-4, 0, 4]], np.float64), array([[2, -3, 5]], np.float64)),
                 (np.empty((0, 3), np.float64), np.empty((0, 3), np.float64))]
        data = []
        for gate, value in cases:
            sigmoid = 1 / (1 + np.exp(-.5 * gate))
            activated = gate * sigmoid
            data.append(((gate, value), (activated * value, (sigmoid + .5 * activated * (1 - sigmoid)) * value, activated)))
        return (inputs, outputs), data
    if case == "native-transformer-compositions":
        features, angles = tensor(f, 1, 2, 2), tensor(f, 1, 2, 1)
        inputs = (("query", features), ("cos", angles), ("sin", angles), ("key", features),
                  ("stream", tensor(f, 1, 1, 2)), ("filter", tensor(f, 1, 1, 2)))
        outputs = (("gated", tensor(f, 1, 2, 1)), ("matrix", tensor(f, 1, 1, 2, 1)),
                   ("history", tensor(f, 1, 1, 1)))
        query, cos, sin = array([[[1, 2], [3, 4]]]), array([[[0], [1]]]), array([[[1], [0]]])
        key, stream, filt = array([[[1, 0], [0, 1]]]), array([[[1, 2]]]), array([[[2, 3]]])
        padded = np.pad(stream.reshape(-1), (1, 0))
        matrix, gated = np.zeros(2, np.float32), np.empty(2, np.float32)
        for t in range(2):
            value = padded[t:t + 2] @ filt.reshape(-1)
            matrix += key[0, t] * value
            q = query[0, t]
            rotated = q * cos[0, t] + np.asarray([-q[1], q[0]]) * sin[0, t]
            score = rotated @ matrix
            gated[t] = value * score / (1 + np.exp(-score / 2))
        return (inputs, outputs), [((query, cos, sin, key, stream, filt),
                                   (gated.reshape(1, 2, 1), matrix.reshape(1, 1, 2, 1), stream[:, :, -1:]))]
    if case == "native-symbolic-linear-attention":
        b, t, q, kb, kt, k, vb, vt, v, pb, ph, pk, pv, db, dt, d, rb, rt, r, o, dk, dv = (
            ("dynamic", index) for index in range(22)
        )
        query, key, value, past = tensor(f, b, t, q), tensor(f, kb, kt, k), tensor(f, vb, vt, v), tensor(f, pb, ph, pk, pv)
        inputs = (("query", query), ("key", key), ("value", value), ("past", past),
                  ("decay", tensor(f, db, dt, d)), ("beta", tensor(f, rb, rt, r)))
        outputs = (("output", tensor(f, b, t, o)), ("next", tensor(f, b, 2, dk, dv)), ("d_query", query), ("d_past", past))

        def evaluate(query, key, value, past, decay, beta):
            batch, time = query.shape[:2]
            _, heads, depth, width = past.shape
            q = query.reshape(batch, time, heads, 2, depth)
            k = key.reshape(batch, time, heads, depth)
            v = value.reshape(batch, time, heads, width)
            gate = np.exp(decay.reshape(batch, time, heads, decay.shape[-1] // heads))[..., None]
            rate = beta.reshape(batch, time, beta.shape[-1], 1, 1)
            scale = np.float32(1 / np.sqrt(depth))
            last = past.copy()
            target = np.empty((batch, time, heads, 2, width), np.float32)
            d_query = np.empty_like(q)
            transitions = []
            for step in range(time):
                column = k[:, step, :, :, None]
                transition = np.eye(depth, dtype=np.float32) - rate[:, step] * (column @ column.swapaxes(-1, -2))
                transitions.append(transition)
                last = transition @ (last * gate[:, step]) + rate[:, step] * (column @ v[:, step, :, None])
                target[:, step] = (q[:, step] @ last) * scale
                d_query[:, step] = last.sum(axis=-1)[:, :, None, :] * scale
            d_past = np.ones_like(past)
            for step in reversed(range(time)):
                d_past += q[:, step].sum(axis=-2)[..., None] * scale
                d_past = (transitions[step].swapaxes(-1, -2) @ d_past) * gate[:, step]
            return ((query, key, value, past, decay, beta),
                    (target.reshape(batch, time, heads * 2 * width), last, d_query.reshape(query.shape), d_past))

        query = array([[[1, 0, 0, 1, 1, 0, 0, 1]] * 2])
        key, value = array([[[1, 0, 0, 1], [0, 1, 1, 0]]]), array([[[11, 13], [17, 19]]])
        past = array([[[[2], [3]], [[5], [7]]]])
        decay, beta = np.zeros((1, 2, 2), np.float32), np.ones((1, 2, 1), np.float32)
        feature_decay = np.log(array([[[.5, 1, 1, .5], [1, .5, .5, 1]]]))
        per_head_beta = array([[[.5, .25], [.75, .5]]])
        other = (array([[[1, 2, 3, 4]]]), array([[[1, 1]]]), array([[[2, 3, 5, 7]]]),
                 array([[[[11, 13]], [[17, 19]]]]), decay[:, :1], np.ones((1, 1, 2), np.float32))
        return (inputs, outputs), [evaluate(query, key, value, past, decay, beta), evaluate(*other),
                                   evaluate(query, key, value, past, feature_decay, per_head_beta),
                                   evaluate(query[:, :0], key[:, :0], value[:, :0], past, decay[:, :0], beta[:, :0])]
    if case == "native-causal-state-chunks":
        b, c, t, filters, per_group, width, channels, past_b, past_c, past_t, carry = (
            ("dynamic", index) for index in range(11)
        )
        stream_type = tensor(f, b, c, t)
        weights_type = tensor(f, filters, per_group, width)
        bias_type = tensor(f, channels)
        past_type = tensor(f, past_b, past_c, past_t)
        inputs = (("stream", stream_type), ("weights", weights_type), ("bias", bias_type), ("past", past_type))
        outputs = (("output", stream_type), ("next", tensor(f, b, c, carry)), ("d_stream", stream_type),
                   ("d_weights", weights_type), ("d_bias", bias_type), ("d_past", past_type))
        data = array([[[17, 19, 23], [29, 31, 37]]])
        kernel = array([[[2, -1, 3]], [[-2, 1, 2]]])
        bias = array([1, -3])
        initial = array([[[5, 7], [11, 13]]])

        def evaluate(stream, weights, past):
            combined = np.concatenate((past, stream), axis=-1)
            width = weights.shape[-1]
            depth = width - 1
            target = np.empty_like(stream)
            values_grad = np.zeros_like(combined)
            weight_grad = np.zeros_like(weights)
            bias_grad = np.zeros_like(bias)
            for batch, channel, time in np.ndindex(stream.shape):
                window = combined[batch, channel, time:time + width]
                target[batch, channel, time] = window @ weights[channel, 0] + bias[channel]
                values_grad[batch, channel, time:time + width] += weights[channel, 0]
                weight_grad[channel, 0] += window
                bias_grad[channel] += 1
            end = combined.shape[-1] - depth
            values_grad[..., end:] += 1
            return ((stream, weights, bias, past),
                    (target, combined[..., end:], values_grad[..., depth:], weight_grad, bias_grad, values_grad[..., :depth]))

        first = evaluate(data[..., :1], kernel, initial)
        return (inputs, outputs), [evaluate(data, kernel, initial), first,
                                   evaluate(data[..., 1:], kernel, first[1][1]),
                                   evaluate(data[..., :0], kernel, initial),
                                   evaluate(data, array([[[2]], [[-1]]]), initial[..., :0])]
    if case == "native-packed-attention-cache":
        query_type = tensor(f, 1, 2, 2)
        kv_type = tensor(f, 1, 3, 1)
        inputs = (("query", query_type), ("key", kv_type), ("value", kv_type),
                  ("mask", tensor(b, 2, ("dynamic", 0))), ("lengths", tensor(i, ("dynamic", 1))))
        outputs = (("output", query_type), ("probabilities", tensor(f, 1, 2, 2, 3)), ("d_value", kv_type))
        query = np.zeros((1, 2, 2), np.float32)
        key = np.zeros((1, 3, 1), np.float32)
        value = array([[[2], [8], [32]]])

        def evaluate(mask, valid):
            # All logits are equal. Each unmasked entry in a row has weight 1 / count.
            weights = np.zeros((2, 3), np.float32)
            for row in range(2):
                selected = np.flatnonzero(mask[row, :valid])
                if selected.size:
                    weights[row, selected] = 1 / selected.size
            lane = (weights @ value[0])[:, 0]
            expected = np.broadcast_to(lane[None, :, None], (1, 2, 2))
            probabilities = np.broadcast_to(weights, (1, 2, 2, 3))
            derivative = (2 * np.sum(weights, axis=0)).reshape(1, 3, 1)
            return ((query, key, value, mask, np.array([valid], np.int64)), (expected, probabilities, derivative))

        return (inputs, outputs), [evaluate(np.array([[True, False], [True, True]]), 2),
                                   evaluate(np.empty((2, 0), np.bool_), 0),
                                   evaluate(np.array([[True, False, True], [False, True, False]]), 3)]
    if case == "native-gru-cell":
        state = tensor(d, 2, 1)
        inputs = (("hidden", state), ("projection", tensor(d, 2, 3)), ("weights", tensor(d, 3, 1)), ("active", tensor(b, 2, 1)))
        outputs = (("next", state), ("emission", state))
        # sigmoid(64) and tanh(64) round to one. The tiny active carry cancels
        # in (h - candidate), unlike the standard weighted sum at z = 1.
        return (inputs, outputs), [
            ((array([[2.0 ** -60], [-0.0]], np.float64),
              array([[1, 64, 64], [np.nan] * 3], np.float64), np.zeros((3, 1), np.float64), array([[True], [False]], bool)),
             (array([[0], [-0.0]], np.float64), np.zeros((2, 1), np.float64))),
        ]
    if case == "native-configured-lstm":
        scalar, gates, peepholes = tensor(d, 1, 1, 1), tensor(d, 1, 4, 1), tensor(d, 1, 3)
        inputs = (("x", scalar), ("w", gates), ("r", gates), ("c", scalar), ("p", peepholes))
        outputs = (("h", scalar), ("cell", scalar))
        x, previous = array([[[1]]], np.float64), array([[[1]]], np.float64)
        w = array([[[.125], [.25], [2], [-.25]]], np.float64)
        r = np.zeros_like(w)
        p = array([[.25, -.25, .5]], np.float64)
        clip = lambda value: np.clip(value, -.5, .5)
        incoming, _, candidate, output = (w.reshape(4) * x.item())
        gate = clip(incoming + p[0, 0] * previous)
        cell = (1 - gate) * previous + gate * clip(candidate)
        hidden = clip(output + p[0, 2] * cell) * (2 * cell + 1)
        return (inputs, outputs), [((x, w, r, previous, p), (hidden, cell))]
    if case == "native-configured-gru":
        inputs = (("x", tensor(d, 1, 1, 1)), ("w", tensor(d, 1, 6, 1)), ("r", tensor(d, 1, 6, 2)),
                  ("bias", tensor(d, 1, 12)), ("h", tensor(d, 1, 1, 2)))
        outputs = (("before", tensor(d, 1, 1, 2)), ("after", tensor(d, 1, 1, 2)))
        x, h = array([[[1]]], np.float64), array([[[2, 4]]], np.float64)
        w = array([[[.25], [.5], [.5], [.75], [1], [2]]], np.float64)
        r = np.zeros((1, 6, 2), dtype=np.float64)
        r[0, -2:, :] = [[0, 1], [1, 0]]
        packed_bias = array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, -1]], np.float64)
        update, reset, candidate = (w[0, :, 0] * x.item()).reshape(3, 2)
        previous, matrix, bias = h.reshape(2), r[0, -2:], packed_bias[0, -2:]
        before = candidate + bias + matrix @ (reset * previous)
        after = candidate + reset * (bias + matrix @ previous)
        publish = lambda current: ((1 - update) * current + update * previous).reshape(1, 1, 2)
        return (inputs, outputs), [((x, w, r, packed_bias, h), (publish(before), publish(after)))]
    if case == "flex-modifier-metadata":
        query = tensor(f, 1, 1, 1, 1)
        kv = tensor(f, 1, 1, 2, 1)
        inputs = (("q", query), ("k", kv), ("v", kv))
        outputs = (("y", query),)
        # Zero Q and K yield [0, log(3)] after the score modifier; the
        # probability modifier maps [1/4, 3/4] to [1/2, 3/4].
        return (inputs, outputs), [
            ((array([[[[0]]]]), array([[[[0], [0]]]]), array([[[[2], [10]]]])), (array([[[[8.5]]]]),)),
        ]
    if case == "native-axis-windows":
        batch = ("dynamic", 0)
        inputs = (("image", tensor(d, 7, batch)), ("columns", tensor(d, 3, batch, 3)),
                  ("empty", tensor(i, batch, 0, 2)))
        outputs = (("windows", tensor(d, 3, batch, 3)), ("overlap", tensor(d, 5, batch)),
                   ("gaps", tensor(d, 11, batch)), ("no_windows", tensor(i, batch, 0)))
        datasets = []
        base = np.array([[-0., 2., 1.e16], [4., -1.e16, 6.], [1., 8., 9.]])
        for n in (0, 1, 2):
            image = np.arange(1., 8.)[:, None] + 10 * np.arange(n)
            patches = base[:, None, :] * np.arange(1, n + 1)[None, :, None]
            windows = np.lib.stride_tricks.sliding_window_view(image, 3, axis=0)[::2]
            overlap = np.zeros((5, n))
            for dst in range(5):
                contributors = iter(patches[src, :, dst - src] for src in range(3) if 0 <= dst - src < 3)
                overlap[dst] = next(contributors)
                for term in contributors:
                    overlap[dst] += term
            gaps = np.zeros((11, n))
            for src in range(3):
                gaps[4 * src : 4 * src + 3] = patches[src].T
            datasets.append(((image, patches, np.empty((n, 0, 2), np.int64)),
                             (windows, overlap, gaps, np.empty((n, 0), np.int64))))
        return (inputs, outputs), datasets
    if case == "native-window":
        shape, patches = (2, 2, 3, 4), (2, 2, 2, 2, 2, 3)
        image = np.arange(1, 49, dtype=np.float64).reshape(shape)
        unfold = np.zeros(patches, dtype=np.float64)
        padded = np.full(patches, -7.0)
        fold = np.zeros_like(image)
        for kh, kw, ph, pw in np.ndindex(patches[2:]):
            h, w = 2 * ph + 2 * kh - 1, 3 * pw + kw - 1
            if 0 <= h < shape[-2] and 0 <= w < shape[-1]:
                tile = image[:, :, h, w]
                unfold[:, :, kh, kw, ph, pw] = padded[:, :, kh, kw, ph, pw] = tile
                fold[:, :, h, w] += tile
        columns = (2, 8, 6)
        inputs = (("image", tensor(d, *shape)),)
        outputs = (("unfold", tensor(d, *columns)), ("padded", tensor(d, *columns)), ("fold", tensor(d, *shape)))
        return (inputs, outputs), [((image,), (unfold.reshape(columns), padded.reshape(columns), fold))]
    if case == "native-convolution-adjoints":
        n, h2, w2, p2, q2, d3, h3, w3, p3, q3, r3 = [("dynamic", idx) for idx in range(11)]
        half = onnx.TensorProto.FLOAT16
        image, image_weight = tensor(f, n, 4, h2, w2), tensor(f, 6, 2, 2, 2)
        volume, volume_weight = tensor(half, n, 4, d3, h3, w3), tensor(half, 6, 2, 2, 2, 2)
        inputs = (("image", image), ("image_weight", image_weight), ("image_dy", tensor(f, n, 6, p2, q2)),
                  ("volume", volume), ("volume_weight", volume_weight),
                  ("volume_dy", tensor(half, n, 6, p3, q3, r3)))
        outputs = (("image_dx", image), ("image_dw", image_weight),
                   ("volume_dx", volume), ("volume_dw", volume_weight))

        def samples(shape, factor, offset, modulus, denominator, dtype):
            lanes = np.arange(prod(shape))
            values = ((factor * lanes + offset) % modulus - modulus // 2) / denominator
            return np.asarray(values, dtype=dtype).reshape(shape)

        def convolution_adjoints(batch, spatial, strides, pads, dilations, dtype):
            kernel = (2,) * len(spatial)
            positions = tuple((dim + 2 * pad - dilation * (k - 1) - 1) // stride + 1
                              for dim, stride, pad, dilation, k in zip(spatial, strides, pads, dilations, kernel, strict=True))
            data = samples((batch, 4, *spatial), 3, 1, 17, 8, dtype)
            weight = samples((6, 2, *kernel), 5, 2, 13, 4, dtype)
            seed = samples((batch, 6, *positions), 7, 3, 11, 8, dtype)
            dx, dw = np.zeros_like(data, dtype=np.float32), np.zeros_like(weight, dtype=np.float32)
            for *output, in_group in np.ndindex(*seed.shape, 2):
                row, oc, *position = output
                ic = (oc // 3) * 2 + in_group
                g = np.float32(seed[tuple(output)])
                for tap in np.ndindex(kernel):
                    coordinate = tuple(p * stride - pad + k * dilation for p, stride, pad, k, dilation
                                       in zip(position, strides, pads, tap, dilations, strict=True))
                    if all(0 <= x < size for x, size in zip(coordinate, spatial, strict=True)):
                        dx[(row, ic, *coordinate)] += g * np.float32(weight[(oc, in_group, *tap)])
                        dw[(oc, in_group, *tap)] += g * np.float32(data[(row, ic, *coordinate)])
            return (data, weight, seed), (dx.astype(dtype), dw.astype(dtype))

        datasets = []
        for batch, small, large in ((1, (4, 5), (3, 4, 5)), (2, (5, 7), (4, 5, 7)), (0, (6, 4), (5, 4, 6))):
            args2, dx2 = convolution_adjoints(batch, small, (2, 3), (1, 0), (2, 1), np.float32)
            args3, dx3 = convolution_adjoints(batch, large, (2, 1, 3), (1, 0, 2), (1, 2, 2), np.float16)
            datasets.append((args2 + args3, dx2 + dx3))
        return (inputs, outputs), datasets
    if case == "native-spatial-max-pool-adjoints":
        n, w, p2, p3 = [("dynamic", idx) for idx in range(4)]
        half = onnx.TensorProto.FLOAT16
        image, volume = tensor(f, n, 1, 1, w), tensor(half, n, 1, 1, 1, w)
        windows2, windows3 = tensor(f, n, 1, 1, p2), tensor(half, n, 1, 1, 1, p3)
        inputs = (("image", image), ("volume", volume), ("image_tangent", image), ("volume_tangent", volume),
                  ("image_seed", windows2), ("volume_seed", windows3))
        outputs = (("image_gather", tensor(f, n, 1, 1, ("dynamic", 4))),
                   ("volume_gather", tensor(half, n, 1, 1, 1, ("dynamic", 5))),
                   ("image_gradient", image), ("volume_gradient", volume))
        a = array([11, -0.0, 22, 0]).reshape(1, 1, 1, 4)
        b6 = np.full((1, 1, 1, 1, 4), -np.inf, np.float16)
        da = array([11, -0.0, 33, 44]).reshape(a.shape)
        db = array([30, -0.0, 32, 33], np.float16).reshape(b6.shape)
        ga = array([90, 2, 3, 4, 99]).reshape(1, 1, 1, 5)
        gb = array([7, 1, 2, 3, 4, 5, 9], np.float16).reshape(1, 1, 1, 1, 7)

        def pool_adjoints(data, tangent, seed, padding, stride, dilation):
            gathered, scattered = np.zeros_like(seed), np.zeros_like(data)
            for position in range(seed.shape[-1]):
                start = position * stride - padding
                candidates = [lane for lane in (start, start + dilation) if 0 <= lane < data.shape[-1]]
                if candidates:
                    winner = max(candidates, key=lambda lane: data[..., lane].item())
                    gathered[..., position] = tangent[..., winner]
                    scattered[..., winner] += seed[..., position]
            return gathered, scattered

        datasets = []
        for feed in ((a, b6, da, db, ga, gb),
                     (a[..., :0], b6[..., :0], da[..., :0], db[..., :0], ga[..., :3], gb[..., :3])):
            a2, b3, ta, tb, sa, sb = feed
            a_gather, a_grad = pool_adjoints(a2, ta, sa, 3, 2, 2)
            b_gather, b_grad = pool_adjoints(b3, tb, sb, 2, 1, 1)
            datasets.append((feed, (a_gather, b_gather, a_grad, b_grad)))
        return (inputs, outputs), datasets
    if case == "native-spatial-window-sum-vjp":
        n, w, positions = [("dynamic", idx) for idx in range(3)]
        half = onnx.TensorProto.FLOAT16
        image = tensor(f, n, 1, 2, w)
        volume = tensor(half, n, 1, 2, 1, w)
        inputs = (("image", image), ("volume", volume), ("image_dy", tensor(f, n, 1, 1, positions)),
                  ("volume_dy", tensor(half, n, 1, 1, 1, positions)))
        outputs = (("image_dx", image), ("volume_dx", volume))
        a = np.zeros((1, 1, 2, 4), np.float32)
        b6 = np.zeros((1, 1, 2, 1, 4), np.float16)
        g = array([3, 5, 7]).reshape(1, 1, 1, 3)
        h = array([1, 2, 3], np.float16).reshape(1, 1, 1, 1, 3)
        dx, dz = np.zeros_like(a), np.zeros_like(b6)
        for window, (small, large) in enumerate(zip(g.flat, h.flat, strict=True)):
            start = 2 * window - 1
            for column in (start, start + 2):
                if 0 <= column < 4:
                    dx[..., column] += small
            dz[..., max(0, start):min(4, start + 3)] += large
        return (inputs, outputs), [
            ((a, b6, g, h), (dx, dz)),
            ((a[:0, ..., :2], b6[:0, ..., :2], g[:0, ..., :2], h[:0, ..., :2]),
             (dx[:0, ..., :2], dz[:0, ..., :2])),
        ]
    if case == "native-spatial-window-sums":
        n, w, w2, w3 = [("dynamic", idx) for idx in range(4)]
        half = onnx.TensorProto.FLOAT16
        inputs = (("image", tensor(f, n, 1, 2, w)), ("volume", tensor(half, n, 1, 2, 1, w)))
        outputs = (("image_sums", tensor(f, n, 1, 1, w2)), ("volume_sums", tensor(half, n, 1, 1, 1, w3)))
        image = np.array([[1, -0.0, 3, 4], [5, -0.0, 7, 8]], np.float32).reshape(1, 1, 2, 4)
        volume = np.array([[40000] * 4, [-40000] * 3 + [0]], np.float16).reshape(1, 1, 2, 1, 4)
        padded = np.pad(image, ((0, 0), (0, 0), (0, 0), (1, 2)))
        slabs = np.pad(volume.astype(np.float32), ((0, 0), (0, 0), (0, 0), (0, 0), (1, 1)))
        sums = np.stack([padded[..., start:start+3:2].sum(axis=(2, 3)) for start in (0, 2, 4)], axis=-1)
        sums3 = np.stack([slabs[..., start:start+2].sum(axis=(2, 3, 4)) for start in (0, 2, 4)], axis=-1)
        return (inputs, outputs), [
            ((image, volume), (sums.reshape(1, 1, 1, 3), sums3.astype(np.float16).reshape(1, 1, 1, 1, 3))),
            ((image[:0, ..., :2], volume[:0, ..., :2]), (sums[:0, ..., :2].reshape(0, 1, 1, 2),
                                                        sums3[:0, ..., :2].astype(np.float16).reshape(0, 1, 1, 1, 2))),
        ]
    if case == "native-symbolic-unfold":
        n, h, w, positions = (("dynamic", i) for i in range(4))
        image_type = tensor(f, n, 1, h, w)
        signature = ((("image", image_type),), (("patches", tensor(f, n, 4, positions)), ("fold", image_type)))
        datasets = []
        for batch, height, width in ((1, 3, 4), (2, 4, 2), (0, 5, 6)):
            image = np.arange(1, 1 + batch * height * width, dtype=np.float32).reshape(batch, 1, height, width)
            rows, cols = 1 + (height - 1 + 1) // 2, 1 + (width - 2 + 2) // 3
            patches = np.full((batch, 4, rows, cols), -7, np.float32)
            folded = np.zeros_like(image)
            for kh, kw, row, col in np.ndindex(2, 2, rows, cols):
                y, x = 2 * row + 2 * kh - 1, 3 * col + kw
                if 0 <= y < height and 0 <= x < width:
                    patches[:, 2 * kh + kw, row, col] = image[:, 0, y, x]
                    folded[:, 0, y, x] += image[:, 0, y, x]
            datasets.append(((image,), (patches.reshape(batch, 4, rows * cols), folded)))
        return signature, datasets
    if case == "native-symbolic-explicit-random":
        length = ("dynamic", 0)
        cursor = tensor(i, 2)
        inputs = (("template", tensor(f, length)), ("cursor", cursor))
        outputs = (("uniform", tensor(d, length)), ("normal", tensor(d, length)), ("successor", cursor))
        datasets = []
        key, start = -17, -2
        for n in (0, 1, 2, 5):
            uniform = [(splitmix_word(0x80000000, start + lane) >> 11) / (1 << 53) for lane in range(n)]
            normal = []
            for lane in range(0, n + n % 2, 2):
                pos = start + n + lane
                u = ((splitmix_word(key, pos) >> 11) + 1) / (1 << 53)
                v = (splitmix_word(key, pos + 1) >> 11) / (1 << 53)
                r, phi = np.sqrt(-2 * np.log(u)), 2 * np.pi * v
                normal.extend((r * np.cos(phi), r * np.sin(phi)))
            datasets.append(((np.full(n, np.nan, dtype=np.float32), array([key, start], np.int64)),
                             (array(uniform, np.float64), array(normal[:n], np.float64),
                              array([key, start + 2 * n + n % 2], np.int64))))
        return (inputs, outputs), datasets
    if case == "native-explicit-float8-dropout":
        e4, e5 = onnx.TensorProto.FLOAT8E4M3FN, onnx.TensorProto.FLOAT8E5M2
        inputs = (("x", tensor(e5, 6)), ("ratio", tensor(e4)), ("training", tensor(b)), ("cursor", tensor(i, 2)))
        outputs = (("y", tensor(e5, 6)), ("mask", tensor(b, 6)), ("next", tensor(f)), ("successor", tensor(i, 2)))
        e4_type, e5_type = (onnx.helper.tensor_dtype_to_np_dtype(t) for t in (e4, e5))
        datasets = []
        for training, ratio_code in ((False, 0x7f), (True, 0x80), (True, 0x30)):
            active = ratio_code == 0x30
            data = [0x7b if active else 0x7d, 0x80, 0x40 if active else 0x7e, 0x3c, 0x00, 0xfb]
            x = array(data, np.uint8).view(e5_type)
            ratio = array(ratio_code, np.uint8).view(e4_type)
            cursor = array([17, -2], np.int64)
            mask = array([not active or splitmix_word(9, -2 + lane) >> 11 >= 1 << 52 for lane in range(6)], bool)
            y = x
            if active:
                with np.errstate(over="ignore", invalid="ignore"):
                    y = np.where(mask, x.astype(np.float32) * np.float32(2), np.float32(0)).astype(e5_type)
            position = 4 if active else -2
            next_sample = array((splitmix_word(17, position) >> 40) / (1 << 24))
            datasets.append(((x, ratio, array(training, bool), cursor),
                             (y, mask, next_sample, array([17, position + 1], np.int64))))
        return (inputs, outputs), datasets

    if case == "native-explicit-float8-random":
        a, b8 = onnx.TensorProto.FLOAT8E4M3FN, onnx.TensorProto.FLOAT8E5M2
        inputs = (("cursor", tensor(i, 2)),)
        outputs = (("empty", tensor(b8, 0)), ("uniform_a", tensor(a, 5)), ("uniform_b", tensor(b8, 4)),
                   ("normal_a", tensor(a, 3)), ("normal_b", tensor(b8, 4)), ("next", tensor(f)),
                   ("successor", tensor(i, 2)))
        datasets = []
        for key, start in ((-(1 << 63), (1 << 63) - 2), (-17, -1)):
            def unit(offset, positive=False):
                return np.float32((splitmix_word(key, start + offset) >> 40) + positive) * np.float32(2.0 ** -24)

            def uniforms(offset, count, dtype):
                return np.array([unit(offset + lane) for lane in range(count)], dtype=onnx.helper.tensor_dtype_to_np_dtype(dtype))

            def normals(offset, count, dtype):
                result = []
                for lane in range(0, count + count % 2, 2):
                    radius = np.sqrt(np.float32(-2) * np.log(unit(offset + lane, True)))
                    angle = np.float32(2 * np.pi) * unit(offset + lane + 1)
                    result.extend((radius * np.cos(angle), radius * np.sin(angle)))
                return np.array(result[:count], dtype=onnx.helper.tensor_dtype_to_np_dtype(dtype))

            end = (start + 18 + (1 << 63)) % (1 << 64) - (1 << 63)
            datasets.append(((array([key, start], np.int64),),
                             (uniforms(0, 0, b8), uniforms(0, 5, a), uniforms(5, 4, b8),
                              normals(9, 3, a), normals(13, 4, b8), array(unit(17)), array([key, end], np.int64))))
        return (inputs, outputs), datasets
    if case == "native-explicit-normal":
        inputs = (("cursor", tensor(i, 2)),)
        outputs = (("empty", tensor(d, 0)), ("one", tensor(d)), ("odd", tensor(d, 5)),
                   ("even", tensor(d, 2, 2)), ("next", tensor(d)), ("successor", tensor(i, 2)))
        datasets = []
        for key, start in ((-(1 << 63), (1 << 63) - 2), (-17, -1)):
            position = start
            values = []
            for shape in ((0,), (), (5,), (2, 2)):
                samples = []
                for _ in range((prod(shape) + 1) // 2):
                    u = ((splitmix_word(key, position) >> 11) + 1) / (1 << 53)
                    v = (splitmix_word(key, position + 1) >> 11) / (1 << 53)
                    r, phi = np.sqrt(-2 * np.log(u)), 2 * np.pi * v
                    samples.extend((r * np.cos(phi), r * np.sin(phi)))
                    position += 2
                values.append(array(samples[:prod(shape)], np.float64).reshape(shape))
            values.append(array((splitmix_word(key, position) >> 11) / (1 << 53), np.float64))
            end = (position + 1 + (1 << 63)) % (1 << 64) - (1 << 63)
            values.append(array([key, end], np.int64))
            datasets.append(((array([key, start], np.int64),), tuple(values)))
        return (inputs, outputs), datasets
    if case == "native-explicit-parameterized-draw":
        inputs = (("cursor", tensor(i, 2)),)
        outputs = (("wide", tensor(f, 4)), ("narrow", tensor(onnx.TensorProto.FLOAT16, 4)),
                   ("constant", tensor(d, 3)), ("next", tensor(d)), ("successor", tensor(i, 2)))
        key, start = -17, (1 << 63) - 5
        maximum = np.float32(np.finfo(np.float32).max)
        unit = array([(splitmix_word(0x80000000, start + lane) >> 40) / (1 << 24) for lane in range(4)])
        wide = ((np.float32(1) - unit) * -maximum + unit * maximum).clip(-maximum, np.nextafter(maximum, np.float32(0)))
        narrow = np.full(4, np.nextafter(np.float16(1), np.float16(0)), dtype=np.float16)
        constant = np.full(3, -0.0, dtype=np.float64)
        following = array((splitmix_word(key, start + 12) >> 11) / (1 << 53), np.float64)
        end = (start + 13 + (1 << 63)) % (1 << 64) - (1 << 63)
        return (inputs, outputs), [((array([key, start], np.int64),),
                                    (wide, narrow, constant, following, array([key, end], np.int64)))]
    if case == "native-seeded-dropout-uniform":
        data = tensor(f, 8)
        x = np.arange(1, 9, dtype=np.float32)
        key, start = -19, (1 << 63) - 3
        samples = [(splitmix_word(key, position) >> 40) / (1 << 24)
                   for position in range(start + 8, start + 16)]
        return ((("x", data),), (("data", data), ("samples", data))), [((x,), (x, array(samples)))]
    if case in ("native-explicit-dropout-mode", "native-explicit-dropout-mode-rank"):
        runtime_rank = case.endswith("-rank")
        rows = ("dynamic", 0)
        data, mask, cursor = tensor(f, rows), tensor(b, rows), tensor(i, 2)
        inputs = (("x", data),)
        if runtime_rank:
            inputs += (("layout", tensor(i, ("dynamic", 1))),)
        inputs += (("ratio", tensor(d)), ("training", tensor(b)), ("cursor", cursor))
        signature = inputs, (("y", data), ("keep", mask), ("successor", cursor))
        datasets = []
        geometry = ((2, 2), (1, 2, 2), (), (0, 3)) if runtime_rank else ((4,), (0,))
        values = array([-0.0, 1, -2, 3])
        for dims in geometry:
            x = values[:prod(dims)]
            for ratio, training in ((np.nextafter(0., 1.), True), (.5, True), (-0.0, True), (np.nan, False)):
                active = training and ratio > 0
                threshold = ceil(ratio * (1 << 53)) if active else 0
                keep = np.array([(splitmix_word(0, lane - 1) >> 11) >= threshold for lane in range(len(x))],
                                dtype=np.bool_)
                y = np.where(keep, x.astype(np.float64) / (1 - ratio), 0).astype(np.float32) if active else x
                next_state = array([-17, -1 + (len(x) if active else 0)], np.int64)
                feed = (x, array(dims, np.int64)) if runtime_rank else (x,)
                datasets.append((feed + (array(ratio, np.float64), array(training, bool), array([-17, -1], np.int64)),
                                 (y, keep, next_state)))
        return signature, datasets
    if case == "native-explicit-dropout":
        rows = ("dynamic", 0)
        data, mask, cursor = tensor(d, rows, 2), tensor(b, rows, 2), tensor(i, 2)
        signature = ((("input", data), ("cursor", cursor)),
                     (("same", data), ("pass_mask", mask), ("first", data), ("first_mask", mask),
                      ("next", data), ("next_mask", mask), ("successor", cursor)))
        datasets = []
        for n, key, start in ((0, -(1 << 63), 0), (3, -17, (1 << 63) - 2), (5, 5, -2)):
            count = n * 2
            x = np.arange(count, dtype=np.float64).reshape(n, 2)
            if count:
                x[0, 0] = -0.0
            a = np.array([(splitmix_word(key, start + count + lane) >> 11) >= (1 << 52) for lane in range(count)],
                         dtype=np.bool_).reshape(x.shape)
            c = np.array([(splitmix_word(key, start + 2 * count + lane) >> 11) >= (3 << 51) for lane in range(count)],
                         dtype=np.bool_).reshape(x.shape)
            end = (start + 3 * count + (1 << 63)) % (1 << 64) - (1 << 63)
            datasets.append(((x, array([key, start], np.int64)), (x, np.ones_like(a), np.where(a, x * 2, 0), a,
                             np.where(c, x * 4, 0), c, array([key, end], np.int64))))
        return signature, datasets
    if case == "native-bfloat16-volume-window":
        tag = onnx.TensorProto.BFLOAT16
        dtype = onnx.helper.tensor_dtype_to_np_dtype(tag)
        n, dpth, width, positions = (("dynamic", slot) for slot in range(4))
        volume = tensor(tag, n, 1, dpth, 2, width)
        signature = ((("volume", volume),), (("patches", tensor(tag, n, 4, positions)), ("fold", volume)))
        datasets = []
        for batch, depth, w in ((1, 2, 3), (2, 3, 4), (1, 0, 2), (0, 2, 5)):
            bits = np.arange(batch * depth * 2 * w, dtype=np.uint16) % 32 + 0x3f80
            if bits.size:
                bits[0] = 0x8000
            source = bits.reshape(batch, 1, depth, 2, w)
            windows = (2, 2, depth // 2 + 1, 2, w // 2 + 1)
            patches = np.full((batch,) + windows, 0x8000, dtype=np.uint16)
            for kd, kw, pd, h, pw in np.ndindex(windows):
                vz, vx = 2 * pd + kd - 1, 2 * pw + kw - 1
                if 0 <= vz < depth and 0 <= vx < w:
                    patches[:, kd, kw, pd, h, pw] = source[:, 0, vz, h, vx]
            count = windows[2] * windows[3] * windows[4]
            image = source.view(dtype)
            datasets.append(((image,), (patches.reshape(batch, 4, count).view(dtype), image)))
        return signature, datasets
    if case == "native-volume-window":
        batch = ("dynamic", 0)
        volume, patches_type = tensor(10, batch, 2, 2, 3, 4), tensor(10, batch, 16, 6)
        signature = ((("volume", volume),), (("unfold", patches_type), ("padded", patches_type), ("fold", volume)))
        datasets = []
        for n in (0, 1, 2):
            shape = (n, 2, 2, 3, 4)
            image = (np.arange(n * 48, dtype=np.uint16) + 0x3c00).view(np.float16).reshape(shape)
            unpacked = (n, 2, 2, 2, 2, 2, 1, 3)
            patches = np.zeros(unpacked, dtype=np.float16)
            padded = np.full(unpacked, -0.0, dtype=np.float16)
            folded = np.zeros(shape, dtype=np.float16)
            for kd, kh, kw, pd, ph, pw in np.ndindex(unpacked[2:]):
                d, h, w = pd * 2 + kd - 1, ph * 2 + kh * 2, pw * 3 + kw - 1
                if 0 <= d < 2 and 0 <= h < 3 and 0 <= w < 4:
                    pixels = image[:, :, d, h, w]
                    patches[:, :, kd, kh, kw, pd, ph, pw] = padded[:, :, kd, kh, kw, pd, ph, pw] = pixels
                    folded[:, :, d, h, w] += pixels
            datasets.append(((image,), (patches.reshape(n, 16, 6), padded.reshape(n, 16, 6), folded)))
        return signature, datasets
    if case == "native-signal":
        samples = array([[[1], [2], [3], [4], [5], [6]]])
        inputs = (("wave", tensor(f, 1, 6, 1)),)
        outputs = (("spectrum", tensor(f, 1, 4, 2)), ("frames", tensor(f, 1, 2, 3, 2)),
                   ("window_mass", tensor(f)))
        spectrum = array([[[10, 0], [-2, 2], [-2, 0], [-2, -2]]])
        frames = array([[[[6, 0], [-3, 1], [0, 0]], [[10, 0], [-5, 1], [0, 0]]]])
        return (inputs, outputs), [((samples,), (spectrum, frames, array(2)))]
    if case == "native-mel-generator":
        rows, bands = ("dynamic", 0), ("dynamic", 1)
        inputs = tuple((name, tensor(t)) for name, t in (("count", i), ("dft", i), ("rate", i), ("low", f), ("high", f)))
        outputs = (("mel", tensor(d, rows, bands)),
                   ("unsigned", tensor(onnx.TensorProto.UINT64, ("dynamic", 2), ("dynamic", 3))))
        examples = ((16, 0, 4096, [0, 0, 0, 1, 1, 2, 3, 4, 5, 6]),
                    (63, 256, 4096, [1, 4, 8, 14, 21]), (0, 0, 0, [0, 0]))
        datasets = []
        for dft, low, high, edges in examples:
            size = len(edges) - 2
            weights = np.zeros((dft // 2 + 1, size), np.float64)
            bins = np.arange(weights.shape[0])
            for col, (left, center, right) in enumerate(zip(edges, edges[1:], edges[2:])):
                if left < center:
                    weights[left:center, col] = (bins[left:center] - left) / (center - left)
                weights[center, col] = 1
                if center < right:
                    weights[center + 1:right, col] = (right - bins[center + 1:right]) / (right - center)
            feed = (array(size, np.int64), array(dft, np.int64), array(8192, np.int64), array(low), array(high))
            datasets.append((feed, (weights, weights.astype(np.uint64))))
        return (inputs, outputs), datasets
    if case == "native-center-crop-pad":
        inputs = (("image", tensor(i, 1, 5, 2)), ("sizes", tensor(onnx.TensorProto.INT32, ("dynamic", 0))))
        outputs = (("resized", tensor(i, 1, ("dynamic", 1), ("dynamic", 2))), ("fixed", tensor(i, 1, 2, 3)))
        pixels = array([1, 2, 3, 4, 5, 6, 7, 8, 9, 2**63 - 1], np.int64).reshape(1, 5, 2)

        def center(height, width):
            off_h, off_w = max(5 - height, 0), max(2 - width, 0)
            cropped = pixels[:, off_h // 2:5 - (off_h + 1) // 2, off_w // 2:2 - (off_w + 1) // 2]
            pad_h, pad_w = max(height - 5, 0), max(width - 2, 0)
            return np.pad(cropped, ((0, 0), (pad_h // 2, (pad_h + 1) // 2), (pad_w // 2, (pad_w + 1) // 2)))

        return (inputs, outputs), [((pixels, array([w, h], np.int32)), (center(h, w), center(2, 3)))
                                   for w, h in ((3, 2), (0, 1), (2, 5))]
    if case == "native-symbolic-spatial-packing":
        batch, height, width = (("dynamic", j) for j in range(3))
        block_height, block_width = ("dynamic", 3), ("dynamic", 4)
        inputs = (("image", tensor(f, batch, 2, height, width)),)
        packed = tensor(f, batch, 8, block_height, block_width)
        outputs = (("blocks", packed), ("channels", packed),
                   ("restored", tensor(f, batch, 2, ("dynamic", 5), ("dynamic", 6))))
        datasets = []
        for n, h, w in ((1, 2, 4), (2, 4, 2), (0, 4, 2)):
            image = np.arange(n * 2 * h * w, dtype=np.float32).reshape(n, 2, h, w)
            phases = tuple(image[:, :, y::2, x::2] for y, x in ((0, 0), (0, 1), (1, 0), (1, 1)))
            block_first = np.concatenate(phases, axis=1)
            channel_first = np.concatenate(tuple(phase[:, ch:ch + 1] for ch in range(2) for phase in phases), axis=1)
            datasets.append(((image,), (block_first, channel_first, image)))
        return (inputs, outputs), datasets
    if case == "native-host-channel-packing":
        text = onnx.TensorProto.STRING
        batch, height, width = (("dynamic", j) for j in range(3))
        inputs = (("image", tensor(text, batch, 2, height, width)),)
        outputs = (("blocks", tensor(text, batch, 8, ("dynamic", 3), ("dynamic", 4))),
                   ("channels", tensor(text, batch, 8, ("dynamic", 5), ("dynamic", 6))),
                   ("restored", tensor(text, batch, 2, ("dynamic", 7), ("dynamic", 8))))
        datasets = []
        for n, h, w in ((1, 2, 4), (2, 4, 2), (0, 4, 2)):
            image = array(["猫\0" if lane == 0 else f"v{lane}" for lane in range(n * 2 * h * w)], object).reshape(n, 2, h, w)
            phases = tuple(image[:, :, y::2, x::2] for y, x in ((0, 0), (0, 1), (1, 0), (1, 1)))
            blocks = np.concatenate(phases, axis=1)
            channels = np.concatenate(tuple(phase[:, ch:ch + 1] for ch in range(2) for phase in phases), axis=1)
            datasets.append(((image,), (blocks, channels, image)))
        return (inputs, outputs), datasets
    if case == "native-host-column-fold":
        complex_ = onnx.TensorProto.COMPLEX128
        inputs = (("columns", tensor(complex_, 1, 2, 3)), ("size", tensor(i, 2)), ("block", tensor(i, 2)))
        outputs = (("image", tensor(complex_, 1, ("dynamic", 0), ("dynamic", 1), ("dynamic", 2))),)
        columns = array([np.nan, np.nan, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6], np.float64).view(np.complex128).reshape(1, 2, 3)
        return (inputs, outputs), [
            ((columns, array([h, w], np.int64), array([1, 2], np.int64)),
             (array(values, np.complex128).reshape(1, 1, h, w),))
            for h, w, values in ((1, 3, (6-6j, 8-8j, 6-6j)), (3, 1, (4-4j, 5-5j, 6-6j)))
        ]
    if case == "native-typed-conversions":
        text, unsigned, complex_, fp6 = (onnx.TensorProto.STRING, onnx.TensorProto.UINT64,
                                         onnx.TensorProto.COMPLEX64, onnx.TensorProto.FLOAT6E2M3)
        n = ("dynamic", 0)
        inputs = (("text", tensor(text, n)), ("template", tensor(text, 1)), ("small", tensor(text, 3)),
                  ("six_template", tensor(fp6, 2, 1)))
        outputs = (("words", tensor(text, n)), ("complex", tensor(complex_, n)), ("bits", tensor(unsigned, n)), ("six", tensor(fp6, 3)))
        dtype = onnx.helper.tensor_dtype_to_np_dtype(fp6)
        six = array([32, 9, 63], np.uint8).view(dtype)
        datasets = []
        for values in ([0, 0x800000007fc00042, (1 << 64) - 1], []):
            bits = array(values, np.uint64)
            words = array([str(v) for v in values], object)
            datasets.append(((words, array(["unused"], object), array(["-0", "1.125", "-7.5"], object),
                              array([[0], [0]], np.uint8).view(dtype)), (words, bits.view(np.complex64), bits, six)))
        return (inputs, outputs), datasets
    if case == "native-encoded-eye":
        dims = (("dynamic", 0), ("dynamic", 1))
        inputs = (("matrix", tensor(onnx.TensorProto.UINT32, *dims)),)
        outputs = (("main32", tensor(onnx.TensorProto.UINT32, *dims)), ("below64", tensor(onnx.TensorProto.UINT64, *dims)),
                   ("above8", tensor(onnx.TensorProto.UINT8, *dims)))
        return (inputs, outputs), [
            ((np.full((n, m), 2**32 - 1, np.uint32),),
             (np.eye(n, m, dtype=np.uint32), np.eye(n, m, k=-1, dtype=np.uint64), np.eye(n, m, k=1, dtype=np.uint8)))
            for n, m in ((2, 3), (3, 2), (0, 3))
        ]
    if case == "native-host-split-and-pad":
        text = onnx.TensorProto.STRING
        inputs = (("words", tensor(text, 2, 5)), ("sizes", tensor(i, 2)), ("widths", tensor(i, 2)),
                  ("axis", tensor(onnx.TensorProto.INT32, 1)))
        outputs = (("first", tensor(text, 2, ("dynamic", 0))),
                   ("padded", tensor(text, ("dynamic", 1), ("dynamic", 2))))
        words = array([["a", "", "c", "犬\0", "e"], ["e\u0301", "g", "h", "i", "j"]], object)
        return (inputs, outputs), [
            ((words, array([at, 5 - at], np.int64), array([0, 1], np.int64), array([-1], np.int32)),
             (words[:, :at], np.column_stack((words[:, at:], ["", ""]))))
            for at in (1, 3, 5)
        ]
    if case == "native-host-unique":
        text = onnx.TensorProto.STRING
        n = ("dynamic", 0)
        inputs = (("words", tensor(text, n)),)
        outputs = (("distinct", tensor(text, ("dynamic", 1))), ("inverse", tensor(i, n)),
                   ("counts", tensor(i, ("dynamic", 2))))
        datasets = []
        for labels in (["猫\0", "a", "猫", "a", "", "猫\0", "e\u0301", "é"], []):
            distinct = sorted(set(labels))
            datasets.append(((array(labels, object),), (array(distinct, object),
                array([distinct.index(x) for x in labels], np.int64),
                array([labels.count(x) for x in distinct], np.int64))))
        return (inputs, outputs), datasets
    if case == "native-host-grid-sample":
        text = onnx.TensorProto.STRING
        n = ("dynamic", 0)
        inputs = (("words", tensor(text, 1, 1, 1, 5)), ("grid", tensor(d, 1, 1, n, 2)))
        outputs = (("sampled", tensor(text, 1, 1, 1, n)),)
        words = array(["猫\0", "b", "", "d", "犬"], object).reshape(1, 1, 1, 5)
        datasets = []
        for x in ([-.75, -.25, .25, .75, -2, 2], [.5, -.5]):
            grid = np.stack((x, np.zeros(len(x))), axis=-1).reshape(1, 1, len(x), 2)
            indices = np.rint(np.clip((array(x, np.float64) + 1) * 2, 0, 4)).astype(np.intp)
            datasets.append(((words, grid), (words[..., indices],)))
        return (inputs, outputs), datasets
    if case == "native-host-resize-size-only":
        complex_ = onnx.TensorProto.COMPLEX128
        inputs = (("pixels", tensor(complex_, 3)), ("sizes", tensor(i, 1)))
        outputs = (("result", tensor(complex_, ("dynamic", 0))),)
        bits = array([0x4010000000000000, 0xc01c000000000000, 0x7ff8000000123456, 0x8000000000000000,
                      0x8000000000000000, 0x4026000000000000], np.uint64)
        pixels = bits.view(np.complex128)
        return (inputs, outputs), [
            ((pixels, array([n], np.int64)),
             (pixels[np.minimum(2, (3 * (2 * np.arange(n) + 1) + 2 * n - 1) // (2 * n))],))
            for n in (1, 4, 9)
        ]
    if case == "native-host-resize-either-control":
        text = onnx.TensorProto.STRING
        inputs = (("pixels", tensor(text, 3)), ("scales", tensor(f, ("dynamic", 0))),
                  ("sizes", tensor(i, ("dynamic", 1))))
        outputs = (("result", tensor(text, ("dynamic", 2))),)
        data = array(["a\0", "é", "猫"], object)
        return (inputs, outputs), [
            ((data, array([2]), array([], np.int64)), (data[[1, 1, 2, 2, 2, 2]],)),
            ((data, array([]), array([3], np.int64)), (data[[1, 2, 2]],)),
        ]
    if case == "native-host-runtime-rank-resize":
        t = onnx.TensorProto.STRING
        inputs = (("pixels", tensor(t, ("dynamic", 0))), ("layout", tensor(i, ("dynamic", 1))),
                  ("sizes", tensor(i, ("dynamic", 2))))
        outputs = (("words", tensor(t, ("dynamic", 3))), ("result_shape", tensor(i, ("dynamic", 4))))
        data = array(["a", "β", "c", "δ", "猫", "ζ"], object)
        samples = [
            (data, [6], [3], data[[1, 3, 5]]),
            (data, [2, 3], [3, 2], data[[4, 5, 4, 5, 4, 5]]),
            (data[:0], [0, 3], [0, 2], data[:0]),
            (array(["雪"], object), [], [], array(["雪"], object)),
        ]
        return (inputs, outputs), [
            ((pixels, array(layout, np.int64), array(sizes, np.int64)), (words, array(sizes, np.int64)))
            for pixels, layout, sizes, words in samples
        ]
    if case == "native-bitwise-complex-slice":
        complex_ = onnx.TensorProto.COMPLEX64
        control = tensor(onnx.TensorProto.INT32, 1)
        inputs = (("pixels", tensor(complex_, 3)), ("start", control), ("end", control), ("stride", control))
        outputs = (("selected", tensor(complex_, ("dynamic", 0))),)
        pixels = array([0x7FC000A7, 0x80000000, 0, 0x40000000, 0xFFC00031, 0x80000000], np.uint32).view(np.complex64)
        return (inputs, outputs), [
            ((pixels, array([start], np.int32), array([end], np.int32), array([step], np.int32)),
             (pixels[slice(start, end, step)],))
            for start, end, step in ((2**31 - 1, -(2**31), -2), (0, 3, 1), (0, 0, 1))
        ]
    if case == "native-host-value-layout":
        text = onnx.TensorProto.STRING
        inputs = (("words", tensor(text, 2, 3)), ("target", tensor(i, ("dynamic", 0))),
                  ("axes", tensor(i, ("dynamic", 1))))
        outputs = (("matrix", tensor(text, ("dynamic", 2), ("dynamic", 3))),)
        words = array([["猫\0", "β", "c"], ["d", "e\u0301", "f"]], object)
        datasets = []
        for shape, axes in (((3, 2), (0,)), ((1, 2, 3), (0, -1))):
            transposed = words.reshape(shape).T
            result = transposed.reshape(-1, transposed.shape[-1])
            datasets.append(((words, array(shape, np.int64), array(axes, np.int64)), (result,)))
        return (inputs, outputs), datasets
    if case == "native-host-selectors":
        text = onnx.TensorProto.STRING
        inputs = (("words", tensor(text, 2, 3)), ("indices", tensor(i, 2)),
                  ("condition", tensor(b, 2, 1)), ("fallback", tensor(text)))
        outputs = (("selected", tensor(text, 2, 4)), ("cols", tensor(i, 1)), ("size", tensor(i)),
                   ("locations", tensor(i, 2, ("dynamic", 0))))
        words = array([["猫\0", "", "b"], ["c", "d", ""]], object)
        indices, fallback = array([-1, 0], np.int64), array("", object)
        row = np.take(words, indices, axis=1)
        datasets = []
        for condition in (array([[True], [False]], bool), array([[False], [True]], bool)):
            selected = np.where(condition, np.tile(row, (1, 2)), fallback)
            result = (selected, array(selected.shape[-1:], np.int64), array(selected.size, np.int64),
                      array(np.nonzero(selected != ""), np.int64))
            datasets.append(((words, indices, condition, fallback), result))
        return (inputs, outputs), datasets
    if case == "native-host-center-crop":
        text, complex_ = onnx.TensorProto.STRING, onnx.TensorProto.COMPLEX128
        inputs = (("words", tensor(text, 2, 3)), ("complex", tensor(complex_, 2, 3)),
                  ("sizes", tensor(i, ("dynamic", 0))))
        outputs = (("text_result", tensor(text, 2, ("dynamic", 1))),
                   ("complex_result", tensor(complex_, 2, ("dynamic", 2))))
        words = array([["猫\0", "β", "third"], ["e\u0301", "fifth", "last"]], object)
        pixels = array([-0., 2., 3., -4., 5., 6., 7., 8., 9., 10., 11., -0.], np.float64).view(np.complex128).reshape(2, 3)
        return (inputs, outputs), [
            ((words, pixels, array([4], np.int64)),
             (np.column_stack((words, ["", ""])), np.column_stack((pixels, [0, 0])))),
            ((words, pixels, array([2], np.int64)), (words[:, :2], pixels[:, :2])),
            ((words, pixels, array([0], np.int64)), (words[:, :0], pixels[:, :0])),
        ]
    if case == "native-grid-reflection":
        inputs = (("image", tensor(f, 1, 1, 1, ("dynamic", 0))), ("grid", tensor(d, 1, 1, 4, 2)))
        outputs = (("samples", tensor(f, 1, 1, 1, 4)),)
        grid = array([-6, -20, -1.5, 1, .5, 0, 2, 6], np.float64).reshape(1, 1, 4, 2)
        datasets = []
        for colors in (array([2, 4, 8]), array([2, 6]), array([-3])):
            width = len(colors)
            phase = ((grid[0, 0, :, 0] + 1) * width / 2) % (2 * width)
            reflected = np.minimum(phase, 2 * width - phase) - .5
            # The singleton vertical axis clamps to its only pixel after reflection.
            samples = np.interp(reflected, np.arange(width), colors).astype(np.float32).reshape(1, 1, 1, 4)
            datasets.append(((colors.reshape(1, 1, 1, width), grid), (samples,)))
        return (inputs, outputs), datasets
    if case == "native-runtime-grid-sample":
        inputs = (("image", tensor(f, 8)), ("grid", tensor(f, ("dynamic", 0))),
                  ("image_shape", tensor(i, ("dynamic", 1))), ("grid_shape", tensor(i, ("dynamic", 2))))
        outputs = (("samples", tensor(f, 2)),)
        pixels = array([2, 4, 8, 12, 16, 20, 24, 28])
        return (inputs, outputs), [
            ((pixels, array([-1, -1, 1, 1]), array([1, 1, 2, 4], np.int64),
              array([1, 1, 2, 2], np.int64)), (pixels[[0, 7]],)),
            ((pixels, array([1, -1, -1, -1, 1, 1]), array([1, 1, 2, 2, 2], np.int64),
              array([1, 1, 1, 2, 3], np.int64)), (pixels[[1, 6]],)),
        ]
    if case == "native-runtime-grid-vjp":
        image, grid, seed, image_rank, grid_rank, seed_rank = (("dynamic", axis) for axis in range(6))
        inputs = (("image", tensor(f, image)), ("grid", tensor(f, grid)), ("seed", tensor(f, seed)),
                  ("image_shape", tensor(i, image_rank)), ("grid_shape", tensor(i, grid_rank)),
                  ("seed_shape", tensor(i, seed_rank)))
        outputs = (("d_image", tensor(f, image)), ("d_grid", tensor(f, grid)))

        def sizes(*extents):
            return array(extents, np.int64)

        signal = array([2, 6, 10, 18])
        empty = array([])
        return (inputs, outputs), [
            # Pixel positions 1/4 and 3/4; slopes are 2 and 4 after normalization,
            # summed across the two channels with their different incoming adjoints.
            ((signal, array([-.5, .5]), array([2, -4, -2, 3]), sizes(1, 2, 2), sizes(1, 2, 1), sizes(1, 2, 2)),
             (array([.5, -2.5, -.75, 1.75]), array([-4, 4]))),
            # The first point's weights in each batch are (3,1,9,3)/16 and (9,3,3,1)/16.
            # The second point's weights are (3,9,1,3)/16 and (1,0,0,0) at an exact pixel center.
            ((array([2, 6, 10, 18, 4, 8, 16, 24]), array([-.5, .5, .5, -.5, -.5, -.5, -1, -1]),
              array([2, -4, 3, -2]), sizes(2, 1, 2, 2), sizes(2, 2, 1, 2), sizes(2, 1, 2, 1)),
             (array([-.375, -2.125, .875, -.375, -.3125, .5625, .5625, .1875]),
              array([7, 9, -10, -22, 7.5, 19.5, -4, -12]))),
            ((signal, empty, empty, sizes(1, 2, 2), sizes(1, 0, 1), sizes(1, 2, 0)),
             (array([0, 0, 0, 0]), empty)),
            ((empty, array([-.5, .5]), array([2, -4, -2, 3]), sizes(1, 2, 0), sizes(1, 2, 1), sizes(1, 2, 2)),
             (empty, array([0, 0]))),
        ]
    if case == "native-grid-linear-vjp":
        inputs = (("image", tensor(f, 1, 1, 3)), ("grid", tensor(f, 1, 1, 1)))
        outputs = (("d_image", tensor(f, 1, 1, 3)), ("d_grid", tensor(f, 1, 1, 1)))
        data = array([1, 3, 7])
        datasets = []
        for grid in (-.75, .25):
            # In a three-lane aligned input the scale from normalized to pixel coordinates is one.
            position = grid + 1
            start = int(np.floor(position))
            frac = position - start
            weights = np.zeros(3, np.float32)
            weights[start:start + 2] = (1 - frac, frac)
            datasets.append(((data.reshape(1, 1, 3), array([[[grid]]])),
                             (weights.reshape(1, 1, 3), array([[[data[start + 1] - data[start]]]]))))
        return (inputs, outputs), datasets
    if case == "native-affine-runtime-grid":
        batch = ("dynamic", 0)
        inputs = (("theta", tensor(d, batch, 2, 3)), ("size", tensor(i, 4)))
        outputs = (("grid", tensor(d, batch, ("dynamic", 1), ("dynamic", 2), 2)),)
        theta = array([[[2, 3, .125], [-4, 5, -.5]]], np.float64)
        datasets = []
        for height, width, matrix in ((1, 3, theta), (2, 1, theta), (0, 3, theta), (3, 2, np.concatenate((theta, -theta)))):
            def coordinates(n):
                return np.linspace(-1., 1., n) if n > 1 else np.zeros(n)
            xx, yy = np.meshgrid(coordinates(width), coordinates(height))
            xy1 = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
            grid = np.einsum("hwk,nck->nhwc", xy1, matrix)
            datasets.append(((matrix, array([len(matrix), -41, height, width], np.int64)), (grid,)))
        return (inputs, outputs), datasets
    if case == "native-roi-geometry":
        regions = ("dynamic", 2)
        inputs = (("image", tensor(f, 2, 1, ("dynamic", 0), ("dynamic", 1))),
                  ("boxes", tensor(f, regions, 4)), ("batch", tensor(i, regions)), ("packed", tensor(f, regions, 5)))
        outputs = tuple((name, tensor(f, regions, 1, 1, 1)) for name in ("average", "weighted_max", "pooled"))
        pixels = array([1, 2, 3, 4, 8, 4, 12, 16]).reshape(2, 1, 2, 2)
        boxes = array([[0, 0, 2, 2], [.5, .5, 1.5, 1.5]])
        batch = array([1, 0], np.int64)
        packed = array([[1, 0, 0, 1, 1], [0, 1, 0, 1, 0]])
        # The alignment centers lie between all four pixels, so each corner has weight 1/4.
        by_region = pixels[batch]
        pair = (by_region.mean((2, 3), keepdims=True), by_region.max((2, 3), keepdims=True) / 4,
                array([pixels[1].max(), pixels[0, 0, 0, 1]]).reshape(2, 1, 1, 1))
        singleton = array([1, 5, 8, 16]).reshape(2, 1, 1, 2)
        # Height one clamps vertical sampling to its only pixel. The two effective weights are 1/2.
        row = singleton[:1]
        single = (row.mean(3, keepdims=True), row.max(3, keepdims=True) / 2, row.max(3, keepdims=True))
        return (inputs, outputs), [
            ((pixels, boxes, batch, packed), pair),
            ((singleton, boxes[:1], batch[1:], array([[0, 0, 0, 1, 1]])), single),
            ((pixels, boxes[:0], batch[:0], packed[:0]), (pair[0][:0], pair[1][:0], pair[2][:0])),
        ]
    if case == "native-detection-suppression":
        rows = ("dynamic", 0)
        inputs = (("boxes", tensor(f, 1, 4, 4)), ("scores", tensor(f, 1, 2, 4)),
                  ("limit", tensor(i)), ("iou", tensor(f)), ("cutoff", tensor(f)))
        outputs = (("rows", tensor(i, rows, 3)), ("retained_scores", tensor(f, rows)))
        boxes = array([[[1, 1, 0, 0], [0, 0, 1, 1], [0, 1, 1, 2], [0, 0, 0, 1]]])
        half_overlap = boxes.copy()
        half_overlap[0, 0] = [0, 0, 1, 2]
        scores = array([[[.75, .75, .5, .25], [0., -.5, 1., .75]]])
        changed = array([[[.5, .75, 1., 0.], [0., 0., .5, .75]]])
        datasets = []
        for regions, logits, count, threshold, cutoff in (
                (boxes, scores, 4, 0., .25), (boxes, changed, 4, 0., .25),
                (boxes, scores, 4, 0., 1.), (half_overlap, scores, 4, .5, .25),
                (half_overlap, scores, 1, .5, .25)):
            low = np.minimum(regions[0, :, :2], regions[0, :, 2:])
            high = np.maximum(regions[0, :, :2], regions[0, :, 2:])
            area = np.prod(high - low, axis=1)
            chosen = []
            for cls, values in enumerate(logits[0]):
                selected = []
                for box in sorted(range(len(values)), key=lambda p: (-values[p], p)):
                    if values[box] <= cutoff or len(selected) == count:
                        continue
                    blocked = False
                    for old in selected:
                        overlap = np.minimum(high[old], high[box]) - np.maximum(low[old], low[box])
                        intersection = np.prod(np.maximum(overlap, 0))
                        union = area[old] + area[box] - intersection
                        if union > 0 and intersection / union > threshold:
                            blocked = True
                            break
                    if not blocked:
                        selected.append(box)
                        chosen.append((0, cls, box))
            indices = array(chosen, np.int64).reshape(-1, 3)
            values = logits[tuple(indices.T)]
            datasets.append(((regions, logits, array(count, np.int64), array(threshold), array(cutoff)), (indices, values)))
        return (inputs, outputs), datasets
    if case == "native-crop-runtime-roi":
        inputs = (("image", tensor(d, 4)), ("roi", tensor(d, ("dynamic", 0))))
        outputs = (("cropped", tensor(d, 3)),)
        pixels = array([0, 4, 0, 4], np.float64)
        return (inputs, outputs), [
            ((pixels, array([], np.float64)), (array([0, 2, 4], np.float64),)),
            ((pixels, array([-0.5, 1.5], np.float64)), (array([99, 2, 99], np.float64),)),
        ]
    if case == "native-resize":
        a, b, c = 2**56 + 1, -2**63 + 1, 2**63 - 1
        inputs = (("integers", tensor(i, 3)), ("image", tensor(d, 4)))
        outputs = (("nearest", tensor(i, 6)), ("linear", tensor(d, 2)), ("cubic", tensor(d, 2)))
        return (inputs, outputs), [
            ((array([a, b, c], np.int64), array([0, 4, 0, 4], np.float64)),
             (array([a, b, b, c, c, c], np.int64), array([12 / 7, 16 / 7], np.float64),
              array([396 / 245, 584 / 245], np.float64))),
        ]
    raise ValueError(f"Unknown native export fixture: {case}")


class TrainingFixture:
    """Runs standard TrainingInfo graphs and applies their state bindings without Synaptik."""

    def __init__(self, model, directory):
        self.directory = str(directory)
        self.model = model
        self.root = evaluator(model)
        self.phases = []
        self.initial = dict(self.root.rt_inits_)
        for info in model.training_info:
            reset = self.scoped(info.initialization) if info.HasField("initialization") else None
            merged = onnx.GraphProto()
            merged.CopyFrom(model.graph)
            for field in ("input", "initializer", "output", "node", "value_info", "sparse_initializer"):
                getattr(merged, field).extend(getattr(info.algorithm, field))
            update = self.scoped(merged)
            self.initial.update(update.rt_inits_)
            self.phases.append((reset, update, info))
        self.state = self.initial.copy()

    def scoped(self, graph):
        scoped = onnx.ModelProto()
        scoped.CopyFrom(self.model)
        scoped.ClearField("training_info")
        scoped.graph.CopyFrom(graph)
        # onnx.load handles the root and local functions, not TrainingInfo graphs.
        load_external_data_for_model(scoped, self.directory)
        return evaluator(scoped)

    def evaluate(self, execute, feeds):
        args = {name: self.state[name] for name in execute.rt_inits_}
        args.update(feeds)
        return dict(zip(execute.output_names, execute.run(None, args), strict=True))

    def bindings(self, output, bindings):
        result = {}
        for binding in bindings:
            if binding.key in result or binding.key not in self.state:
                raise ValueError(f"Invalid TrainingInfo binding target: {binding.key}")
            result[binding.key] = output[binding.value]
        return result

    def reset(self):
        self.state = self.initial.copy()
        for reset, _, info in self.phases:
            if reset is not None:
                output = dict(zip(reset.output_names, reset.run(None, {}), strict=True))
                self.state.update(self.bindings(output, info.initialization_binding))

    def step(self, index, feeds):
        _, update, info = self.phases[index]
        output = self.evaluate(update, feeds)
        self.state.update(self.bindings(output, info.update_binding))
        return tuple(output[port.name] for port in info.algorithm.output)


def run_native_training(exported, case, directory):
    structured = case.endswith("-values")
    resumed = case.startswith("native-resumed-")
    scalar = ("tensor_type", onnx.TensorProto.FLOAT, ())
    names = ("seen_w", "seen_v", "seen_reset_only")
    public = tuple((n, scalar) for n in names)
    if structured:
        public += (("unused_optional", ("optional_type", scalar)),)
    if signature(exported) != ((("x", scalar),), public) or len(exported.training_info) != 2:
        raise ValueError("Native TrainingInfo root signature differs")
    first, second = exported.training_info
    dimension = lambda dim: dim.dim_value if dim.HasField("dim_value") else None
    for graph, inputs, outputs in ((first.algorithm, ("delta",), ("observed_w", "next_w", "bonus_seen")),
                                   (second.algorithm, (), ("next_v",))):
        for ports, expected in ((graph.input, inputs), (graph.output, outputs)):
            if tuple((port.name, type_signature(port.type, dimension)) for port in ports) != tuple(
                    (name, scalar) for name in expected):
                raise ValueError(f"Native TrainingInfo phase signature differs: {graph.name}")
    training = TrainingFixture(exported, directory)

    def feeds(x, **defaults):
        return {name: np.asarray(value, dtype=np.float32) for name, value in dict(x=x, **defaults).items()}

    def check(actual, expected):
        for want, got in zip(expected, actual, strict=True):
            compare(np.asarray(want, dtype=np.float32), got)

    def state(*expected):
        current = training.evaluate(training.root, feeds(0))
        check([current[name] for name in names], expected)

    state(*((6, 10, 3) if resumed else (9, 20, 40)))
    training.reset()
    state(3, 5, 3)
    check(training.step(0, feeds(4, delta=30)), (3, 4, 30))
    state(4, 5, 3)
    check(training.step(1, feeds(1)), (10,))
    state(4, 10, 3)
    try:
        training.step(1, {})
    except (RuntimeError, ValueError, KeyError):
        state(4, 10, 3)
    else:
        raise ValueError("Native TrainingInfo accepted missing x")
    check(training.step(0, feeds(6)), (4, 6, 8))
    state(6, 10, 3)
    training.reset()
    state(3, 5, 3)
    return 1


def run_native_training_transitions(exported, directory):
    scalar = ("tensor_type", onnx.TensorProto.FLOAT, ())
    names = ("prediction", "seen_v", "seen_u")
    if ({opset.domain for opset in exported.opset_import} != {""}
            or signature(exported) != ((("x", scalar),), tuple((name, scalar) for name in names))
            or len(exported.training_info) != 2):
        raise ValueError("Portable TrainingInfo model signature differs")
    dimension = lambda dim: dim.dim_value if dim.HasField("dim_value") else None
    for info, outputs in zip(exported.training_info, (("next_w", "next_v"), ()), strict=True):
        if info.algorithm.input or tuple((port.name, type_signature(port.type, dimension))
                                         for port in info.algorithm.output) != tuple((name, scalar) for name in outputs):
            raise ValueError(f"Portable TrainingInfo phase signature differs: {info.algorithm.name}")
    if tuple(binding.value for binding in exported.training_info[1].update_binding) != ("prediction",):
        raise ValueError("Portable TrainingInfo must bind the root prediction")

    training = TrainingFixture(exported, directory)

    def feeds(x):
        return {"x": np.asarray(x, dtype=np.float32)}

    def check(label, actual, expected):
        for got, want in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(got, np.asarray(want, dtype=np.float32), strict=True, err_msg=label)

    def state(label, expected):
        outputs = training.evaluate(training.root, feeds(0))
        check(label, (outputs[name] for name in names), expected)

    def step(label, index, x, outputs, expected):
        check(label, training.step(index, feeds(x)), outputs)
        state(label, expected)

    # The first algorithm commits (w+x, v+w) from the same pre-step state.
    # The second commits the root prediction w+x into u and has no phase outputs.
    state("open checkpoint", (9, 20, 30))
    step("update before initialize", 0, 2, (11, 29), (11, 29, 30))
    training.reset()
    state("initialize from baseline", (2, 5, 7))
    step("first simultaneous update", 0, 4, (6, 7), (6, 7, 7))
    step("second simultaneous update", 0, -1, (5, 13), (5, 13, 7))
    step("bind inference output", 1, 3, (), (5, 13, 8))
    training.reset()
    state("initialize again", (2, 5, 7))
    step("bind inference output after reset", 1, 9, (), (2, 5, 11))
    return 1


def run_native(export, case):
    onnx.checker.check_model(str(export), full_check=True)
    exported = onnx.load(export)
    if case == "native-training-transitions":
        return run_native_training_transitions(exported, export.parent)
    if case in ("native-training-tensor", "native-training-values", "native-resumed-tensor", "native-resumed-values"):
        return run_native_training(exported, case, export.parent)
    expected_signature, datasets = native_fixture(case)
    actual_signature = signature(exported)
    if expected_signature != actual_signature or exported.training_info:
        raise ValueError(f"Native export public signature differs: {expected_signature!r} != {actual_signature!r}")
    inputs, outputs = public_inputs(exported), exported.graph.output
    execute = evaluator(exported)
    for feed, expected in datasets:
        actual = execute.run([v.name for v in outputs], dict(zip((v.name for v in inputs), feed, strict=True)))
        for declaration, want, got in zip(outputs, expected, actual, strict=True):
            got = unwrap_optionals(got, declaration.type)
            validate_value(got, declaration.type)
            if (case in ("native-prefix-update", "native-strided-update", "native-unbatched-scatter-replacement")
                    or case.startswith("native-strict-scatter-elements")
                    or case.startswith("native-batched-scatter") or case == "native-stored-order" and want.dtype == np.float32):
                compare(want.view(np.uint32), got.view(np.uint32))
            elif case.startswith(("native-exact-scatter-extrema-", "native-scatter-extrema-vjp-")):
                bits = np.dtype(f"uint{8 * want.dtype.itemsize}")
                compare(want.view(bits), got.view(bits))
            elif case == "native-bitwise-complex-slice" or case == "native-typed-conversions" and want.dtype == np.complex64:
                compare(np.ascontiguousarray(want).view(np.uint32), np.ascontiguousarray(got).view(np.uint32))
            elif case in ("native-host-center-crop", "native-host-resize-size-only") and want.dtype == np.complex128:
                compare(want.view(np.uint64), got.view(np.uint64))
            elif case in ("native-mixed-promotion", "native-tree-member-routing", "native-runtime-grid-vjp"):
                np.testing.assert_array_equal(got, want, strict=True)
            elif case == "native-rebound-zipmap":
                compare(want, got)
                for want_row, got_row in zip(want, got, strict=True):
                    for key in want_row:
                        compare(want_row[key].view(np.uint32), np.asarray(got_row[key]).view(np.uint32))
            elif case == "native-accurate-unary":
                if want.dtype == np.float64:
                    np.testing.assert_allclose(got, want, rtol=1e-14, atol=0, equal_nan=True)
                    compare(np.signbit(want[want == 0]), np.signbit(got[want == 0]))
                else:
                    compare(want.view(np.uint16), got.view(np.uint16))
            elif case == "native-masked-reductions":
                compare(want, got)
                compare(np.signbit(want[want == 0]), np.signbit(got[want == 0]))
            elif case in ("native-typed-clamp", "native-physical-float8-clamp"):
                compare(want, got)
                compare(np.signbit(want[want == 0]), np.signbit(got[want == 0]))
            elif ((case in ("native-logical-movement", "native-encoded-cache-update", "native-typed-conversions") and want.dtype.name.startswith("float"))
                  or (case.startswith("native-encoded-order-float") and want.dtype.name.startswith("float"))
                  or (case == "native-fp6-mx-quantization" and want.dtype.name.startswith("float6_"))):
                compare(want.view(np.uint8), got.view(np.uint8))
            elif case == "native-legacy-ceil-pool" and declaration.name == "average":
                compare(want.view(np.uint32), got.view(np.uint32))
            elif case == "native-bfloat16-volume-window":
                compare(want.view(np.uint16), got.view(np.uint16))
            elif case == "native-seeded-dropout-uniform" or case.startswith("native-explicit-dropout-mode") and want.dtype == np.float32:
                compare(want.view(np.uint32), got.view(np.uint32))
            elif case == "native-symbolic-explicit-random" and declaration.name == "uniform":
                compare(want.view(np.uint64), got.view(np.uint64))
            elif case == "native-explicit-float8-random" and want.dtype.name.startswith("float8_"):
                compare(want.view(np.uint8), got.view(np.uint8))
            elif case == "native-explicit-float8-random" and declaration.name == "next":
                compare(want.view(np.uint32), got.view(np.uint32))
            elif case == "native-explicit-float8-dropout" and declaration.name == "y":
                compare(want.view(np.uint8), got.view(np.uint8))
            elif case == "native-explicit-float8-dropout" and declaration.name == "next":
                compare(want.view(np.uint32), got.view(np.uint32))
            elif case == "native-explicit-parameterized-draw" and declaration.name in ("narrow", "constant", "next"):
                bits = np.uint16 if want.dtype == np.float16 else np.uint64
                compare(want.view(bits), got.view(bits))
            elif case == "native-explicit-dropout" and want.dtype == np.float64:
                compare(want.view(np.uint64), got.view(np.uint64))
            elif case == "native-axis-windows" and want.dtype == np.float64:
                compare(want.view(np.uint64), got.view(np.uint64))
            elif case in ("native-spatial-window-sums", "native-spatial-window-sum-vjp",
                          "native-spatial-max-pool-adjoints"):
                bits = np.uint16 if want.dtype == np.float16 else np.uint32
                compare(want.view(bits), got.view(bits))
            elif case in ("native-checked-reverse", "native-encoded-padding", "native-fp6-reinterpretation"):
                compare(want.view(np.uint8), got.view(np.uint8))
            elif case == "native-logical-movement":
                compare(want.astype(np.int32), got.astype(np.int32))
            else:
                compare(want, got)
    if case == "native-runtime-grid-vjp":
        source = dict(zip((v.name for v in inputs), datasets[1][0], strict=True))
        source["seed_shape"] = np.array([2, 1, 1, 2], np.int64)
        try:
            execute.run([v.name for v in outputs], source)
        except IndexError:
            pass
        else:
            raise ValueError("Runtime GridSample VJP accepted a cotangent with swapped spatial axes")
    if case == "native-checked-iota":
        for invalid in (-1, -2**63):
            try:
                execute.run(["indices"], {"length": np.array(invalid, dtype=np.int64)})
            except IndexError:
                continue
            raise ValueError(f"Checked iota accepted the negative length {invalid}")
    if case == "native-checked-expand":
        for feed, _ in datasets:
            data = feed[0]
            try:
                execute.run(["result"], {"data": data, "requested": np.array([data.shape[0], 3], np.int64)})
            except IndexError:
                continue
            raise ValueError("Checked expand accepted an incorrect shape vector yielding the same broadcast result")
    if case == "native-checked-tuple-width":
        for n in (0, 2):
            try:
                execute.run(["checked"], {"tuples": np.zeros((n, 3), np.int64)})
            except IndexError:
                continue
            raise ValueError(f"Tuple width guard accepted (batch={n}, width=3) when width=2 was required")
    if case == "native-strict-one-hot":
        for bad in (-1, 3, -2**63, 2**63 - 1):
            try:
                execute.run(["mask"], {"indices": np.array([bad], np.int64)})
            except IndexError:
                continue
            raise ValueError(f"Strict one-hot accepted an index outside [0, 3): {bad}")
    if case == "native-checked-reverse":
        frames = datasets[0][0][0]
        for batch, lengths in ((frames, [-1, 2]), (frames[:0], [1, 0]), (frames[:0], [0])):
            try:
                execute.run(["result"], {"frames": batch, "lengths": np.array(lengths, np.int64)})
            except IndexError:
                continue
            raise ValueError(f"Reversal accepted invalid lengths {lengths} for {batch.shape}")
    if case == "native-strict-runtime-extent":
        flat = datasets[0][0][0]
        try:
            execute.run(["extent"], {"flat": flat, "dims": np.array([6], np.int64)})
        except IndexError:
            pass
        except ValueError as error:
            if "reshape" not in str(error).lower():
                raise
        else:
            raise ValueError("Extent accepted axis -2 on a runtime vector")
    if case == "native-strict-axis-gather":
        for feed, _ in datasets:
            for bad in (-1, 3):
                try:
                    execute.run(["picked"], {"data": feed[0], "positions": np.array([bad, 0], np.int32)})
                except IndexError:
                    continue
                except ValueError as error:
                    if "reshape" in str(error).lower():
                        continue
                    raise
                raise ValueError(f"Strict Gather accepted index {bad} on {feed[0].shape}")
    if case == "native-strict-vector-gather":
        (data, positions), _ = datasets[0]
        for invalid_data, invalid_indices in (
            (data, np.array([-1, 0], np.int32)), (data, np.array([3, 0], np.int32)), (data[:0], positions),
        ):
            try:
                execute.run(["picked"], {"data": invalid_data, "positions": invalid_indices})
            except IndexError:
                continue
            raise ValueError(f"Strict vector Gather accepted {invalid_indices} on {invalid_data.shape}")
    if case == "native-strict-gather-nd":
        for feed, _ in datasets:
            for bad in (-1, 3, -(1 << 31)):
                indices = feed[1].copy()
                indices[1, 0, 0] = bad
                try:
                    execute.run(["picked"], {"data": feed[0], "indices": indices})
                except IndexError:
                    continue
                raise ValueError(f"Strict GatherND accepted {bad} on {feed[0].shape}")
    if case == "native-dynamic-linear-classifier":
        for rows in (0, 2):
            try:
                execute.run(["scores"], {"features": np.zeros((rows, 3), np.float64)})
            except IndexError:
                pass
            else:
                raise ValueError("Native linear classifier accepted a width matching neither layout")
    if case.startswith("native-explicit-dropout-mode"):
        for feed in (datasets[0][0], datasets[-1][0]):
            invalid = dict(zip((v.name for v in inputs), feed, strict=True))
            invalid["ratio"], invalid["training"] = np.asarray(1., np.float64), np.asarray(True, dtype=bool)
            try:
                execute.run(["y"], invalid)
            except (IndexError, ValueError):
                pass
            else:
                raise ValueError("Native runtime dropout accepted an invalid training ratio")
    if case == "native-unpack-packed-sequence":
        empty = dict(zip((port.name for port in inputs), datasets[1][0], strict=True))
        empty["data"] = np.array([7], np.float32)
        try:
            execute.run(["sequence"], empty)
        except (IndexError, ValueError):
            pass
        else:
            raise ValueError("Native packed sequence accepted unused data for an empty sequence")
    if case == "native-batch-statistics-domain":
        source = dict(zip((v.name for v in inputs), datasets[0][0], strict=True))
        valid = source["data"]
        for count in (0, 1):
            source["data"] = valid[:count]
            try:
                execute.run(["mean"], source)
            except IndexError:
                continue
            raise ValueError(f"Native batch export accepted invalid sample count {count}")
    if case == "native-centered-reductions":
        source = dict(zip((v.name for v in inputs), datasets[0][0], strict=True))
        for shape in ((2, 1), (0, 1), (0, 0)):
            source["x"] = np.ones(shape, np.float64)
            try:
                execute.run(["variance"], source)
            except (IndexError, ValueError):
                continue
            raise ValueError(f"Native variance export accepted invalid contributor count at {shape}")
    if case == "native-masked-reductions":
        try:
            execute.run(["sum"], {"x": np.empty((0, 1), np.float64), "mask": np.ones(3, bool)})
        except (IndexError, ValueError):
            pass
        else:
            raise ValueError("Native masked reduction accepted a mask that widens the data shape")
    if case == "native-symbolic-suffix-norm":
        source = dict(zip((v.name for v in inputs), datasets[0][0], strict=True))
        for count in (0, 1):
            source["x"] = np.ones((count, 1), np.float64)
            try:
                execute.run(["layer", "rms"], source)
            except (IndexError, ValueError):
                continue
            raise ValueError(f"Native suffix normalization accepted broadcast-only width with {count} rows")
    if case == "native-axis-scatter-add-f16":
        source = dict(zip((v.name for v in inputs), datasets[0][0], strict=True))
        source["indices"] = np.array([-1, 0], dtype=np.int32)
        try:
            execute.run(["result"], source)
        except IndexError:
            pass
        else:
            raise ValueError("Native ScatterAdd export accepted a negative index")
    if case == "native-prefix-update":
        try:
            execute.run(["result"], {"base": datasets[0][0][0], "patch": np.empty((0, 3), np.float32)})
        except IndexError:
            pass
        else:
            raise ValueError("Native PrefixUpdate export accepted an out-of-bounds empty patch")
    if case == "native-strided-update":
        try:
            execute.run(["result"], {"base": np.empty((3, 0, 4), np.float32), "patch": np.empty((2, 0, 2), np.float32)})
        except IndexError:
            pass
        else:
            raise ValueError("Native SliceUpdate export accepted an out-of-bounds coordinate on an empty batch")
    if case == "native-symbolic-masked-scan-carry":
        empty = dict(zip((port.name for port in inputs), datasets[0][0], strict=True))
        empty["lengths"] = np.array([0, 0, 1], np.int64)
        try:
            execute.run(["last"], empty)
        except IndexError:
            pass
        else:
            raise ValueError("Native masked Scan accepted a positive length at zero time with only carried output")
    if case == "native-symbolic-unfold":
        try:
            execute.run(["patches"], {"image": np.empty((0, 1, 8, 1), np.float32)})
        except IndexError:
            pass
        else:
            raise ValueError("Native Unfold accepted a spatial extent below its kernel span on an empty batch")
    if case == "native-symbolic-spatial-packing":
        try:
            execute.run(["blocks"], {"image": np.empty((0, 2, 3, 2), np.float32)})
        except ValueError:
            pass
        else:
            raise ValueError("Native space-to-depth accepted a spatial extent not divisible by the block even for an empty batch")
    if case == "native-host-channel-packing":
        try:
            execute.run(["blocks"], {"image": np.empty((0, 2, 3, 2), object)})
        except (IndexError, ValueError):
            pass
        else:
            raise ValueError("Host channel packing accepted an invalid width/height in an empty batch")
    if case in ("native-batched-scatter", "native-batched-scatter-dynamic"):
        source = dict(zip((v.name for v in inputs), datasets[1][0], strict=True))
        for invalid in (source["add"], np.array([[[2], [0]], [[-1], [2]]], np.int32)):
            source["replace"] = invalid
            try:
                execute.run(["replaced"], source)
            except IndexError:
                continue
            raise ValueError("Native batched ScatterND accepted an invalid coordinate grid with empty payloads")
        source = dict(zip((v.name for v in inputs), datasets[0][0], strict=True))
        for name in ("replace", "add", "patch", "whole"):
            source[name] = source[name][:0]
        try:
            execute.run(["replaced"], source)
        except IndexError:
            pass
        else:
            raise ValueError("Native batched ScatterND accepted mismatched empty batch extents")
    if case.startswith("native-strict-scatter-elements"):
        source = dict(zip((v.name for v in inputs), datasets[0][0], strict=True))
        indices = source["positions"].copy()
        indices[0, -1] = indices[0, 0]
        try:
            execute.run(["replaced"], dict(source, positions=indices))
        except IndexError:
            pass
        else:
            raise ValueError("Replacement ScatterElements accepted a duplicate index in one slice")
    if case == "native-runtime-scatter-tuples":
        first = dict(zip((v.name for v in inputs), datasets[0][0], strict=True))
        whole = dict(zip((v.name for v in inputs), datasets[2][0], strict=True))
        for source in (
                dict(first, coordinates=np.array([1, 2, 1, 2], np.int64)),
                dict(whole, index_shape=np.array([2, 0], np.int64), values=np.zeros(12, np.float32),
                     update_shape=np.array([2, 2, 3], np.int64))):
            try:
                execute.run(["result"], source)
            except IndexError:
                continue
            raise ValueError("Runtime-rank ScatterND accepted duplicate tuples")
    if case == "native-unbatched-scatter-replacement":
        for values, _ in datasets[:2]:
            source = dict(zip((v.name for v in inputs), values, strict=True))
            positions = source["positions"].copy()
            positions[-1] = positions[0]
            try:
                execute.run(["result"], dict(source, positions=positions))
            except IndexError:
                pass
            else:
                raise ValueError("Replacement ScatterND accepted repeated tuples")
            try:
                execute.run(["whole_result"], dict(source, whole=np.repeat(source["whole"], 2, axis=0),
                                                    full=np.repeat(source["full"], 2, axis=0)))
            except IndexError:
                pass
            else:
                raise ValueError("Replacement ScatterND accepted repeated empty tuples")
    if case == "native-batched-scatter-tuples":
        source = dict(zip((v.name for v in inputs), datasets[0][0], strict=True))
        positions = source["positions"].copy()
        positions[0, 1, 1] = positions[0, 0, 0]
        source["positions"] = positions
        try:
            execute.run(["result"], source)
        except IndexError:
            pass
        else:
            raise ValueError("Native batched ScatterND accepted duplicate multi-axis tuples")
    if case == "native-unbroadcast":
        try:
            execute.run(["unbroadcast"], {"data": np.empty((2, 3, 0), np.float32), "target": np.empty((2, 0), np.float32)})
        except IndexError:
            pass
        else:
            raise ValueError("Native SumToShape accepted different nonunit extents on an empty tensor")
    return len(datasets)


def check_early_ir(export, source):
    historical = onnx.load(source)
    if historical.ir_version not in (1, 2) or historical.opset_import:
        raise ValueError("Expected IR 1 or 2 with the implicit default opset")
    graph = historical.graph
    activation = graph.node[0]
    attribute = activation.attribute[0]
    if (activation.op_type, attribute.name, attribute.HasField("type")) != (
            "LeakyRelu", "alpha", historical.ir_version == 2) or not attribute.HasField("f"):
        raise ValueError("IR witness did not exercise the historical attribute discriminator")
    if historical.ir_version == 2 and attribute.type != onnx.AttributeProto.FLOAT:
        raise ValueError("IR 2 alpha must have FLOAT type")
    if [v.name for v in graph.input] != ["x", "bias"] or [v.name for v in graph.initializer] != ["bias"]:
        raise ValueError("IR witness must list its constant initializer as an input")
    # The modern checker applies schema attribute typing to IR 1 too. Check the
    # original discriminator policy above, then supply its independently inferred
    # type only to the in-memory model passed to that checker.
    if historical.ir_version == 1:
        attribute.type = onnx.AttributeProto.FLOAT
    onnx.checker.check_model(historical)
    onnx.checker.check_model(str(export), full_check=True)
    modern = onnx.load(export)
    if [v.name for v in modern.graph.input] != ["x"] or [v.name for v in modern.graph.output] != ["y"]:
        raise ValueError("Modern round trip changed the public inputs or output")
    bias = onnx.numpy_helper.to_array(graph.initializer[0])
    evaluator = ReferenceEvaluator(modern)
    for x in (np.array([-8, 4], dtype=np.float32), np.array([0, -2], dtype=np.float32)):
        want = np.where(x < 0, x * attribute.f, x) + bias
        np.testing.assert_array_equal(evaluator.run(["y"], {"x": x})[0], want)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run", "native", "early-ir"))
    parser.add_argument("export", type=Path)
    parser.add_argument("source", help="Original fixture path, or a named case for native exports")
    args = parser.parse_args()
    try:
        if onnx.__version__ != "1.23.2":
            raise ValueError(f"Expected ONNX 1.23.2, found {onnx.__version__}")
        if args.command == "check":
            check(args.export, Path(args.source))
        elif args.command == "run":
            run(args.export, Path(args.source))
        elif args.command == "early-ir":
            check_early_ir(args.export, Path(args.source))
        else:
            run_native(args.export, args.source)
    except (UnsupportedFixture, NotImplementedError) as failure:
        print(f"{type(failure).__name__}: {failure}", file=sys.stderr)
        return 3
    except Exception as failure:
        print(f"{type(failure).__name__}: {failure}", file=sys.stderr)
        return 1
    print(f"{args.command}: passed ({TOLERANCE_VERSION})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
