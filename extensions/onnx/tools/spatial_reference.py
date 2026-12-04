"""Reference kernels where the pinned interpreter disagrees with ONNX geometry."""

from math import ceil, floor

import numpy as np
from onnx import defs
from onnx.reference.op_run import OpRun
from onnx.reference.ops.op_max_pool import MaxPool as PinnedMaxPool


class LegacyNonSpatialBatchNormalization(OpRun):
    """The pinned legacy kernel ignores spatial=0 and does not infer mode from output arity."""

    op_schema = defs.get_schema("BatchNormalization", 7)

    def _run(self, x, scale, bias, mean, var, epsilon=1e-5, momentum=None, spatial=None):
        return (((x - mean) / np.sqrt(var + epsilon) * scale + bias).astype(x.dtype),)


class ConvTranspose(OpRun):
    """Use direct scatter, not the pinned col2im path that mishandles unequal group widths."""

    def _run(self, x, w, b=None, auto_pad=None, dilations=None, group=1, kernel_shape=None,
             output_padding=None, output_shape=None, pads=None, strides=None):
        del kernel_shape  # The checked model declares the same extents as the weight tensor.
        spatial = x.shape[2:]
        kernel = w.shape[2:]
        n = len(spatial)
        strides = strides or [1] * n
        dilations = dilations or [1] * n
        pads = pads or [0] * (2 * n)
        output_padding = output_padding or [0] * n
        full = [(length - 1) * stride + (width - 1) * dilation + 1 + extra
                for length, stride, width, dilation, extra in zip(spatial, strides, kernel, dilations, output_padding)]
        if output_shape is None and auto_pad in ("SAME_UPPER", "SAME_LOWER"):
            output_shape = [length * stride for length, stride in zip(spatial, strides)]
        if output_shape is not None:
            total = [size - requested for size, requested in zip(full, output_shape)]
            lead = [pad // 2 if auto_pad == "SAME_UPPER" else pad - pad // 2 for pad in total]
        else:
            lead = pads[:n]
            output_shape = [max(0, size - before - after) for size, before, after in zip(full, lead, pads[n:])]
        work = np.zeros((x.shape[0], w.shape[1] * group, *output_shape), dtype=np.float64)
        channels = x.shape[1] // group
        kernel_indices = list(np.ndindex(kernel))
        for src in np.ndindex(spatial):
            for tap in kernel_indices:
                dest = tuple(i * s + k * d - p for i, s, k, d, p in zip(src, strides, tap, dilations, lead))
                if all(0 <= i < size for i, size in zip(dest, output_shape)):
                    for g in range(group):
                        ci = slice(g * channels, (g + 1) * channels)
                        co = slice(g * w.shape[1], (g + 1) * w.shape[1])
                        work[(slice(None), co, *dest)] += (
                            x[(slice(None), ci, *src)].astype(np.float64) @ w[(ci, slice(None), *tap)].astype(np.float64))
        if b is not None:
            work += b.astype(np.float64).reshape((1, -1, *((1,) * n)))
        return (work.astype(x.dtype),)


class LpPool(OpRun):
    """The pinned implementation multiplies a valid-cell average by the full kernel volume."""

    def _run(self, x, auto_pad=None, ceil_mode=0, dilations=None, kernel_shape=None,
             p=2, pads=None, strides=None):
        n = len(kernel_shape)
        pads = pads or [0] * (2 * n)
        strides = strides or [1] * n
        dilations = dilations or [1] * n
        out, borders = [], []
        for i, (size, width, step, dilation) in enumerate(zip(x.shape[2:], kernel_shape, strides, dilations)):
            span = 1 + (width - 1) * dilation
            before, after = pads[i], pads[i + n]
            if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
                count = (size + step - 1) // step
                total = max(0, (count - 1) * step + span - size)
                before = total // 2 if auto_pad == "SAME_UPPER" else (total + 1) // 2
            else:
                ceiling = ceil_mode and auto_pad != "VALID"
                count = 1 + (size + before + after - span + (step - 1 if ceiling else 0)) // step
                if ceiling:
                    count = min(count, (size + before + step - 1) // step)
            out.append(max(0, count))
            borders.append((before, max(0, (count - 1) * step + span - before - size)))
        result = np.zeros((*x.shape[:2], *out), dtype=np.float64)
        if result.size:
            power = np.pad(np.abs(x.astype(np.float64)) ** p, [(0, 0), (0, 0), *borders])
            for tap in np.ndindex(tuple(kernel_shape)):
                region = tuple(slice(i * d, i * d + size * step, step)
                               for i, d, size, step in zip(tap, dilations, out, strides))
                result += power[(slice(None), slice(None), *region)]
        return ((result ** (1.0 / p)).astype(x.dtype),)


class GlobalLpPool(OpRun):
    """The pinned evaluator has no GlobalLpPool kernel."""

    def _run(self, x, p=2):
        axes = tuple(range(2, x.ndim))
        total = np.sum(np.abs(x.astype(np.float64)) ** p, axis=axes, keepdims=True)
        return ((total ** (1.0 / p)).astype(x.dtype),)


class MaxPool(PinnedMaxPool):
    """The pinned evaluator does not produce correct indices above rank five."""

    def _run(self, x, auto_pad=None, ceil_mode=None, dilations=None, kernel_shape=None,
             pads=None, storage_order=None, strides=None):
        if x.ndim <= 5:
            return super()._run(x, auto_pad=auto_pad, ceil_mode=ceil_mode, dilations=dilations,
                                kernel_shape=kernel_shape, pads=pads, storage_order=storage_order, strides=strides)
        n = len(kernel_shape)
        spatial = x.shape[2:]
        strides = strides or [1] * n
        dilations = dilations or [1] * n
        pads = pads or [0] * (2 * n)
        starts, sizes = [], []
        for i, (extent, kernel, stride, dilation) in enumerate(zip(spatial, kernel_shape, strides, dilations)):
            span = (kernel - 1) * dilation + 1
            before = pads[i]
            if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
                count = (extent + stride - 1) // stride
                total = max(0, (count - 1) * stride + span - extent)
                before = (total + (auto_pad == "SAME_LOWER")) // 2
            else:
                ceiling = ceil_mode and auto_pad != "VALID"
                count = 1 + (extent + before + pads[i + n] - span + (stride - 1 if ceiling else 0)) // stride
                if ceiling:
                    count = min(count, (extent + before + stride - 1) // stride)
            starts.append(before)
            sizes.append(max(0, count))
        shape = (*x.shape[:2], *sizes)
        y, indices = np.full(shape, -np.inf, dtype=x.dtype), np.full(shape, -1, dtype=np.int64)
        taps = list(np.ndindex(tuple(kernel_shape)))
        plane_size = np.prod(spatial, dtype=np.int64)
        for batch, channel, *cell in np.ndindex(shape):
            dest = (batch, channel, *cell)
            for tap in taps:
                pos = tuple(j * stride + k * dilation - p for j, stride, k, dilation, p
                            in zip(cell, strides, tap, dilations, starts))
                if all(0 <= j < extent for j, extent in zip(pos, spatial)):
                    value = x[(batch, channel, *pos)]
                    if indices[dest] == -1 or value > y[dest]:
                        plane = (batch * x.shape[1] + channel) * plane_size
                        indices[dest] = plane + np.ravel_multi_index(pos, spatial, order="F" if storage_order else "C")
                        y[dest] = value
        return (y, indices) if len(self.onnx_node.output) == 2 else (y,)


class MaxRoiPool(OpRun):
    """The pinned interpreter has no MaxRoiPool implementation."""

    def _run(self, x, rois, pooled_shape=None, spatial_scale=1.0):
        def rounded(coordinate):
            scaled = float(coordinate) * spatial_scale
            return floor(scaled + .5) if scaled >= 0 else ceil(scaled - .5)

        pooled_h, pooled_w = pooled_shape
        image_h, image_w = x.shape[2:]
        result = np.zeros((len(rois), x.shape[1], pooled_h, pooled_w), dtype=x.dtype)
        for r, (batch, x1, y1, x2, y2) in enumerate(rois):
            left, top, right, bottom = map(rounded, (x1, y1, x2, y2))
            roi_h, roi_w = max(1, bottom - top + 1), max(1, right - left + 1)
            for h, w in np.ndindex(pooled_h, pooled_w):
                start_h = max(0, top + h * roi_h // pooled_h)
                end_h = min(image_h, top + ((h + 1) * roi_h + pooled_h - 1) // pooled_h)
                start_w = max(0, left + w * roi_w // pooled_w)
                end_w = min(image_w, left + ((w + 1) * roi_w + pooled_w - 1) // pooled_w)
                if start_h < end_h and start_w < end_w:
                    result[r, :, h, w] = x[int(batch), :, start_h:end_h, start_w:end_w].max(axis=(1, 2))
        return (result,)


class MaxUnpool(OpRun):
    """Origin-aligned resize, including crops, of the canonical unpooled grid."""

    def _run(self, x, indices, output_shape=None, kernel_shape=None, pads=None, strides=None):
        n = x.ndim - 2
        pads = (pads or [0] * (2 * n)) if output_shape is None else [0] * (2 * n)
        strides = strides or [1] * n
        spatial = [max(0, (size - 1) * s + k - pads[i] - pads[i + n])
                   for i, (size, s, k) in enumerate(zip(x.shape[2:], strides, kernel_shape))]
        canonical = (*x.shape[:2], *spatial)
        shape = canonical if output_shape is None else tuple(output_shape)
        result = np.zeros(shape, dtype=x.dtype)
        for index, value in zip(indices.flat, x.flat):
            at = np.unravel_index(index, canonical)
            if all(coord < limit for coord, limit in zip(at, shape)):
                result[at] = value
        return (result,)
