"""Reference extensions for typed control flow and Resize on logical tensor types."""
import numpy as np
from onnx import AttributeProto, TensorProto, helper
from onnx.reference.op_run import OpRun
from onnx.reference.ops.aionnxml.op_feature_vectorizer import FeatureVectorizer as PinnedFeatureVectorizer
from onnx.reference.ops.aionnxml.op_label_encoder import LabelEncoder as PinnedLabelEncoder
from onnx.reference.ops.aionnxml.op_linear_regressor import LinearRegressor as PinnedLinearRegressor
from onnx.reference.ops.aionnxml.op_normalizer import Normalizer as PinnedNormalizer
from onnx.reference.ops.aionnxml.op_tree_ensemble_regressor import TreeEnsembleRegressor as PinnedTreeEnsembleRegressor
from onnx.reference.ops.op_resize import Resize as NumericResize


class Loop(OpRun):
    """The pinned evaluator uses vstack, which merges iteration with a matrix's first axis."""

    def need_context(self):
        return True

    def _run(self, M, cond, *initial, context=None, body=None, attributes=None, bindings=None):
        if M is None and cond is None:
            raise ValueError("Cannot independently evaluate an unbounded Loop without a condition")
        states = list(initial)
        count = len(states)
        histories = [[] for _ in body.output_names[1 + count:]]
        active = np.asarray(True) if cond is None else cond
        iteration = 0
        feeds = dict(context or {})
        while (M is None or iteration < int(M)) and (cond is None or bool(active)):
            feeds.update(zip(body.input_names, [np.asarray(iteration, dtype=np.int64), active, *states], strict=True))
            results = self._run_body(feeds, attributes=attributes, bindings=bindings)
            active = results[0]
            states = results[1:1 + count]
            for history, value in zip(histories, results[1 + count:], strict=True):
                history.append(value)
            iteration += 1
        if iteration:
            return (*states, *(np.stack(history, axis=0) for history in histories))
        symbols = {}
        for info, value in zip(body.proto_.input[2:], initial, strict=True):
            if isinstance(value, np.ndarray) and info.type.HasField("tensor_type"):
                _bind_extents(symbols, info, value.shape)
        return (*states, *(_empty_history(info, 0, symbols) for info in body.proto_.output[1 + count:]))


def _bind_extents(symbols, info, dims):
    for dimension, extent in zip(info.type.tensor_type.shape.dim, dims):
        if dimension.HasField("dim_param"):
            symbols[dimension.dim_param] = extent


def _empty_history(info, axis, symbols):
    ty = info.type.tensor_type
    if not ty.HasField("shape") or any(not d.HasField("dim_value") and d.dim_param not in symbols for d in ty.shape.dim):
        raise ValueError(f"Cannot resolve the shape of empty control-flow history {info.name!r}")
    dims = [d.dim_value if d.HasField("dim_value") else symbols[d.dim_param] for d in ty.shape.dim]
    dims.insert(axis % (len(dims) + 1), 0)
    return np.empty(dims, dtype=helper.tensor_dtype_to_np_dtype(ty.elem_type))


class Scan(OpRun):
    # The pinned oracle cannot reverse either stream direction, select nonzero axes,
    # or return an empty emission. Export always uses the modern signature.
    def need_context(self):
        return True

    def _run(self, *inputs, context=None, body=None, num_scan_inputs=None,
             scan_input_axes=None, scan_output_axes=None, scan_input_directions=None, scan_output_directions=None,
             attributes=None, bindings=None):
        states = list(inputs[:-num_scan_inputs])
        streams = inputs[-num_scan_inputs:]
        emitted = len(body.output_names) - len(states)
        in_axes = scan_input_axes if scan_input_axes is not None else [0] * num_scan_inputs
        out_axes = scan_output_axes if scan_output_axes is not None else [0] * emitted
        backward = scan_input_directions if scan_input_directions is not None else [0] * num_scan_inputs
        backward_out = scan_output_directions if scan_output_directions is not None else [0] * emitted
        size = streams[0].shape[in_axes[0]]
        if any(s.shape[a] != size for s, a in zip(streams, in_axes, strict=True)):
            raise ValueError("Scan time extents differ")
        columns = [[] for _ in range(emitted)]
        for step in range(size):
            slices = [np.asarray(s.take(size - step - 1 if r else step, axis=a), dtype=s.dtype)
                      for s, a, r in zip(streams, in_axes, backward, strict=True)]
            feeds = dict(context or {})
            feeds.update(zip(body.input_names, states + slices, strict=True))
            results = self._run_body(feeds, bindings=bindings)
            states[:] = results[:len(states)]
            for column, value in zip(columns, results[len(states):], strict=True):
                column.append(value)
        if size:
            return tuple(states + [np.stack(column[::-1] if reverse else column, axis=axis)
                                   for column, axis, reverse in zip(columns, out_axes, backward_out, strict=True)])
        symbols = {}
        abstract = [value.shape for value in states] + [s.shape[:a % s.ndim] + s.shape[a % s.ndim + 1:]
                                                        for s, a in zip(streams, in_axes, strict=True)]
        for info, dims in zip(body.proto_.input, abstract, strict=True):
            _bind_extents(symbols, info, dims)
        return (*states, *(_empty_history(info, axis, symbols)
                          for info, axis in zip(body.proto_.output[len(states):], out_axes, strict=True)))


class Resize(NumericResize):
    def _run(self, X, *args, extrapolation_value=None, **kwargs):
        # Upstream builds the complement of axes before transposing, so it needs
        # nonnegative axes in the original order used by ROI, scales and sizes.
        if (axes := kwargs.get("axes")) is not None:
            kwargs["axes"] = [axis + X.ndim if axis < 0 else axis for axis in axes]
        if X.dtype.kind in "OSU":
            if kwargs.get("mode") != "nearest":
                raise ValueError("String Resize only defines nearest selection")
            # Interpolate indices with the upstream numeric oracle, then select text without arithmetic.
            indices = np.arange(X.size, dtype=np.float64).reshape(X.shape)
            positions, = super()._run(indices, *args, extrapolation_value=-1.0, **kwargs)
            if np.any(positions == -1):
                raise ValueError("Numeric Resize extrapolation is undefined for strings")
            return (np.take(X, positions.astype(np.intp)),)
        if np.issubdtype(X.dtype, np.complexfloating):
            real, = super()._run(X.real, *args, extrapolation_value=extrapolation_value, **kwargs)
            imag, = super()._run(X.imag, *args, extrapolation_value=0.0, **kwargs)
            result = np.empty(real.shape, dtype=X.dtype)
            result.real, result.imag = real, imag
            return (result,)
        return super()._run(X, *args, extrapolation_value=extrapolation_value, **kwargs)


class CastMap(OpRun):
    """Reference for the ML map-packing schema absent from the pinned evaluator."""
    op_domain = "ai.onnx.ml"

    def _run(self, data, cast_to="TO_FLOAT", map_form="DENSE", max_map=1):
        convert, dtype, empty = {
            "TO_FLOAT": (float, np.float32, 0.0),
            "TO_INT64": (int, np.int64, 0),
            "TO_STRING": (str, object, ""),
        }[cast_to]
        if map_form == "DENSE":
            packed = [convert(data[key].item()) for key in sorted(data)]
        elif map_form == "SPARSE":
            if any(not 0 <= key < max_map for key in data):
                raise ValueError("CastMap key outside sparse output")
            packed = [convert(data[key].item()) if key in data else empty for key in range(max_map)]
        else:
            raise ValueError(f"Unknown CastMap packing: {map_form!r}")
        return (np.asarray(packed, dtype=dtype),)


class CategoryMapper(OpRun):
    """The pinned Python reference has no implementation for this ML schema."""
    op_domain = "ai.onnx.ml"

    def _run(self, data, cats_strings=None, cats_int64s=None, default_string="_Unused", default_int64=-1):
        if data.dtype.kind in "OSU":
            lookup = dict(zip(cats_strings, cats_int64s, strict=True))
            result = np.fromiter((lookup.get(value, default_int64) for value in data.flat), dtype=np.int64, count=data.size)
        else:
            lookup = dict(zip(cats_int64s, cats_strings, strict=True))
            result = np.fromiter((lookup.get(value, default_string) for value in data.flat), dtype=object, count=data.size)
        return (result.reshape(data.shape),)


class FeatureVectorizer(PinnedFeatureVectorizer):
    """Rank one is a single sample with multiple features, not a feature column."""

    def _preprocess(self, a, cut):
        return super()._preprocess(a[None, :] if a.ndim == 1 else a, cut)


class LinearRegressor(PinnedLinearRegressor):
    """The pinned evaluator does not implement the LOGISTIC post-transform."""

    def _run(self, x, coefficients=None, intercepts=None, targets=1, post_transform=None):
        if post_transform != "LOGISTIC":
            return super()._run(x, coefficients, intercepts, targets, post_transform)
        work = np.atleast_2d(x).astype(np.float64, copy=False)
        scores, = super()._run(work, coefficients, [0.] if intercepts is None else intercepts, targets, "NONE")
        exponent = np.exp(-np.abs(scores))
        return ((np.where(scores >= 0, 1, exponent) / (1 + exponent)).astype(np.float32),)


class Normalizer(PinnedNormalizer):
    """ONNX Runtime and the schema use signed MAX; the pinned evaluator uses max(abs(X))."""

    def _run(self, x, norm="MAX"):
        if norm != "MAX":
            return super()._run(x, norm=norm)
        result = x.astype(np.float32)
        if x.shape[-1]:
            divisor = x.max(axis=-1, keepdims=True)
            np.divide(x, divisor, out=result, where=divisor != 0)
        return (result,)


def utf8_tensor(tensor):
    return np.array([value.decode("utf-8") for value in tensor.string_data], dtype=object).reshape(tensor.dims)


class LabelEncoder(PinnedLabelEncoder):
    """Preserve historical float bits and terminal NUL characters in UTF-8 output."""

    def _extract_attribute_value(self, att, ref_att=None):
        if att.type == AttributeProto.TENSOR and att.t.data_type == TensorProto.STRING:
            return utf8_tensor(att.t)
        return super()._extract_attribute_value(att, ref_att)

    def _run(self, x, values_strings=None, values_tensor=None, default_string=None, default_tensor=None, **parameters):
        classes = parameters.get("classes_strings")
        if self.run_params["opsets"]["ai.onnx.ml"] == 1 and classes is not None:
            if x.dtype.kind in "OSU":
                mapping = {classes[i]: i for i in reversed(range(len(classes)))}
                fallback = parameters.get("default_int64")
                dtype, fallback = np.int64, -1 if fallback is None else fallback
            else:
                mapping = dict(enumerate(classes))
                dtype, fallback = object, "_Unused" if default_string is None else default_string
            return (np.fromiter((mapping.get(item, fallback) for item in x.flat),
                                dtype=dtype, count=x.size).reshape(x.shape),)
        # ML opsets 2 and 3 use the v2 schema. From v4 on, equality is no longer bitwise.
        if 2 <= self.run_params["opsets"]["ai.onnx.ml"] < 4 and parameters.get("keys_floats") is not None:
            x = x.view(np.uint32)
            parameters["keys_int64s"] = np.asarray(parameters.pop("keys_floats"), dtype=np.float32).view(np.uint32).tolist()
        if values_strings is None and (values_tensor is None or values_tensor.dtype.kind not in "OSU"):
            return super()._run(x, values_strings=values_strings, values_tensor=values_tensor,
                                default_string=default_string, default_tensor=default_tensor, **parameters)
        values = values_strings if values_strings is not None else values_tensor
        keys = next(parameters[name] for name in ("keys_floats", "keys_int64s", "keys_strings", "keys_tensor")
                    if parameters.get(name) is not None)
        fallback = default_tensor.item() if default_tensor is not None else default_string
        if fallback is None:
            fallback = "_Unused"
        lookup = dict(zip(keys, values, strict=True))
        result = np.fromiter((lookup.get(value, fallback) for value in x.flat), dtype=object, count=x.size)
        return (result.reshape(x.shape),)


class TreeEnsembleRegressor(PinnedTreeEnsembleRegressor):
    """Keep tensor-valued attributes in their wire precision and return FLOAT."""

    def _run(self, x, **attrs):
        for name in ("nodes_values", "target_weights", "base_values"):
            value = attrs.pop(f"{name}_as_tensor", None)
            if value is not None:
                attrs[name] = value.reshape(-1)
        result, = super()._run(x, **attrs)
        return (result.astype(np.float32, copy=False),)
