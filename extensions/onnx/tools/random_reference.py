"""Spec-based laws for original random fixtures and ONNX 1.23.2 evaluator fixes."""
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper
from onnx.reference.op_run import OpRun


# Keep the classification and statistical contract in sync with OnnxRandomEvidence.java.
POLICY = "synaptik-onnx-random-v1"
MIN_SAMPLES = 256
BUCKETS = 8
NORMAL_CUTOFFS = np.arange(-3, 4)
NORMAL_CDF = np.array([0.001349898, 0.022750132, 0.158655254, 0.5,
                       0.841344746, 0.977249868, 0.998650102])
SHAPED = {"RandomUniform", "RandomNormal"}
RANDOM = SHAPED | {"RandomUniformLike", "RandomNormalLike", "Bernoulli", "Multinomial"}
EXPANDED_BERNOULLI = {"test_bernoulli_expanded", "test_bernoulli_double_expanded", "test_bernoulli_seed_expanded"}


def attributes(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def fixture(source: Path, model, inputs, outputs):
    """Only standalone random nodes and the three named, wired expansions permit nonliteral checks."""
    nodes = model.graph.node
    if (len(outputs) != 1 or any(not port.type.HasField("tensor_type") for port in [*inputs, *outputs])
            or any(n.domain not in ("", "ai.onnx") for n in nodes)):
        return None
    in_names, out_names = [v.name for v in inputs], [v.name for v in outputs]
    if len(nodes) == 1:
        node = nodes[0]
        if (node.op_type in RANDOM and len(inputs) == (0 if node.op_type in SHAPED else 1)
                and list(node.input) == in_names and list(node.output) == out_names):
            return node.op_type, attributes(node)
        return None
    if (len(nodes) != 3 or len(inputs) != 1 or source.parent.parent.name != "node"
            or source.parent.name not in EXPANDED_BERNOULLI):
        return None
    uniform, compare, cast = nodes
    u, c = attributes(uniform), attributes(cast)
    input_type = inputs[0].type.tensor_type.elem_type
    if (uniform.op_type != "RandomUniformLike" or list(uniform.input) != in_names
            or len(uniform.output) != 1 or not uniform.output[0]
            or u.keys() - {"low", "high", "dtype", "seed"} or u.get("low", 0) != 0 or u.get("high", 1) != 1
            or u.get("dtype", input_type) != input_type
            or list(compare.input) != [uniform.output[0], in_names[0]]
            or len(compare.output) != 1 or not compare.output[0] or compare.attribute
            or cast.op_type != "Cast" or list(cast.input) != list(compare.output)
            or list(cast.output) != out_names or len(cast.attribute) != 1
            or c.get("to") != outputs[0].type.tensor_type.elem_type):
        return None
    # The pinned expansions compare Greater(U, p), so validate the law of the written graph.
    if compare.op_type in ("Greater", "Less"):
        return ("ComplementBernoulli" if compare.op_type == "Greater" else "Bernoulli"), {"dtype": c["to"]}
    return None


def allowance(variance):
    return 6 * np.sqrt(variance) + 8


def check_count(size, count, mean, variance, label):
    if size >= MIN_SAMPLES and abs(count - mean) > allowance(variance):
        raise ValueError(f"{label} differs: {count}/{size}, expected {mean}")


def bernoulli(input, actual, complement):
    p = input.astype(np.float64).ravel()
    got = actual.astype(np.float64).ravel()
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid Bernoulli probability")
    if not np.all((got == 0) | (got == 1)):
        raise ValueError("Bernoulli sample outside {0,1}")
    success = got == (0 if complement else 1)
    if np.any(success[p == 0]) or np.any(~success[p == 1]):
        raise ValueError("Bernoulli probability endpoint differs")
    interior = (p > 0) & (p < 1)
    p, success = p[interior], success[interior]
    groups = np.minimum(BUCKETS - 1, (p * BUCKETS).astype(np.intp))
    for bucket in [None, *range(BUCKETS)]:
        probs, observed = (p, success) if bucket is None else (p[groups == bucket], success[groups == bucket])
        check_count(probs.size, np.count_nonzero(observed), probs.sum(), (probs * (1 - probs)).sum(),
                    "Bernoulli frequency")


def multinomial(input, actual):
    classes = input.shape[1]
    for row, (logits, samples) in enumerate(zip(input.astype(np.float64), actual)):
        if not samples.size:
            continue
        largest = logits.max()
        if not np.isfinite(largest):
            raise ValueError(f"Invalid Multinomial logits in row {row}")
        if np.any((samples < 0) | (samples >= classes)):
            raise ValueError(f"Multinomial sample outside class range in row {row}")
        if np.any(np.isneginf(logits[samples])):
            raise ValueError(f"Multinomial sample selected a zero-probability class in row {row}")
        counts = np.bincount(samples, minlength=classes)
        weights = np.exp(logits - largest)
        for category, (p, count) in enumerate(zip(weights / weights.sum(), counts)):
            check_count(samples.size, count, samples.size * p, samples.size * p * (1 - p),
                        f"Multinomial frequency at row {row}, class {category}")


def continuous(actual, uniform, center, end):
    label = "Uniform" if uniform else "Normal"
    width = end - center if uniform else end
    if not np.isfinite(center) or not np.isfinite(end) or width < 0:
        raise ValueError(f"Invalid {label} parameters")
    if not np.isfinite(actual).all():
        raise ValueError(f"{label} sample is not finite")
    def rounded(x):
        return np.asarray(x, dtype=actual.dtype).astype(np.float64)

    got = actual.astype(np.float64)
    if width == 0:
        if np.any(got != rounded(center)):
            raise ValueError(f"{label} point mass differs")
        return
    if uniform:
        lower, upper = rounded([center, end])
        # Narrow formats can round a valid draw up to the represented high endpoint.
        if actual.dtype == np.float64:
            upper = np.nextafter(upper, lower)
        if np.any((got < lower) | (got > upper)):
            raise ValueError("Uniform sample outside bounds")
        probabilities = np.array([0.25, 0.5, 0.75])
        quantiles = rounded(center + width * probabilities)
    else:
        # Normal support is unbounded; this tail observation is statistically implausible.
        lower, upper = rounded([center - 10 * width, center + 10 * width])
        if np.any((got < lower) | (got > upper)):
            raise ValueError("Normal sample is more than ten standard deviations from its mean")
        probabilities, quantiles = NORMAL_CDF, rounded(center + width * NORMAL_CUTOFFS)
    if got.size < MIN_SAMPLES:
        return
    for q, p in zip(quantiles, probabilities):
        mean = got.size * p
        tolerance = allowance(got.size * p * (1 - p))
        # A rounded quantile may have ties: its theoretical CDF lies between strict/inclusive counts.
        below, at_most = np.count_nonzero(got < q), np.count_nonzero(got <= q)
        if below > mean + tolerance or at_most < mean - tolerance:
            raise ValueError(f"{label} distribution differs at cutoff {q}: {below}..{at_most}/{got.size}, expected {mean}")


def compare(law, feed, expected, actual):
    kind, attrs = law
    if kind in SHAPED:
        default, shape = TensorProto.FLOAT, tuple(attrs["shape"])
    elif kind == "Multinomial":
        if feed[0].ndim != 2 or feed[0].shape[1] == 0:
            raise ValueError("Multinomial needs a rank-two input with at least one class")
        default, shape = TensorProto.INT32, (feed[0].shape[0], attrs.get("sample_size", 1))
    else:
        default, shape = helper.np_dtype_to_tensor_dtype(feed[0].dtype), feed[0].shape
    dtype = helper.tensor_dtype_to_np_dtype(attrs.get("dtype", default))
    if (not isinstance(actual, np.ndarray) or actual.dtype != dtype or actual.shape != shape
            or actual.dtype != expected.dtype or actual.shape != expected.shape):
        raise ValueError(f"{kind} output dtype/shape differs from operator or dataset ({dtype}/{shape})")
    if kind in ("Bernoulli", "ComplementBernoulli"):
        bernoulli(feed[0], actual, kind == "ComplementBernoulli")
    elif kind == "Multinomial":
        multinomial(feed[0], actual)
    elif kind.startswith("RandomUniform"):
        continuous(actual, True, attrs.get("low", 0), attrs.get("high", 1))
    else:
        continuous(actual, False, attrs.get("mean", 0), attrs.get("scale", 1))


def generator(seed):
    # ONNX uses FLOAT seed attributes, not NumPy RandomState's nonnegative integer range.
    bits = None if seed is None else np.float32(seed).view(np.uint32).item()
    return np.random.default_rng(bits)


def draw(input, dtype, seed, shape, loc, scale, uniform):
    format = input.dtype if dtype is None else helper.tensor_dtype_to_np_dtype(dtype)
    rng = generator(seed)
    if uniform:
        values = rng.uniform(loc, scale, size=tuple(shape))
        if loc < scale:
            values = np.minimum(values, np.nextafter(np.float64(scale), np.float64(loc)))
    else:
        values = rng.normal(loc, scale, size=tuple(shape))
    return (np.asarray(values, dtype=format),)


# ONNX 1.23.2 rejects shaped scalars, calls .astype() on Python floats for Like scalars,
# and rounds intermediate values in the output precision. Draw in full precision and round once.
class RandomUniform(OpRun):
    def _run(self, dtype=TensorProto.FLOAT, high=1.0, low=0.0, seed=None, shape=None):
        return draw(None, dtype, seed, shape, low, high, True)


class RandomUniformLike(OpRun):
    def _run(self, x, dtype=None, high=1.0, low=0.0, seed=None):
        return draw(x, dtype, seed, x.shape, low, high, True)


class RandomNormal(OpRun):
    def _run(self, dtype=TensorProto.FLOAT, mean=0.0, scale=1.0, seed=None, shape=None):
        return draw(None, dtype, seed, shape, mean, scale, False)


class RandomNormalLike(OpRun):
    def _run(self, x, dtype=None, mean=0.0, scale=1.0, seed=None):
        return draw(x, dtype, seed, x.shape, mean, scale, False)


class Bernoulli(OpRun):
    """A scalar binomial draw need not return an ndarray; convert before returning it."""
    def _run(self, x, dtype=None, seed=None):
        dtype = x.dtype if dtype is None else helper.tensor_dtype_to_np_dtype(dtype)
        return (np.asarray(generator(seed).binomial(1, x.astype(np.float64)), dtype=dtype),)


class Multinomial(OpRun):
    """Missing from ONNX 1.23.2's evaluator; sample ordered indices per logits row."""
    def _run(self, x, dtype=TensorProto.INT32, sample_size=1, seed=None):
        if x.ndim != 2 or x.shape[1] == 0:
            raise ValueError("Multinomial needs a rank-two input with at least one class")
        result = np.empty((x.shape[0], sample_size), dtype=helper.tensor_dtype_to_np_dtype(dtype))
        rng = generator(seed)
        for i, row in enumerate(x.astype(np.float64)):
            # NumPy normalizes the shifted log weights via logaddexp before categorical sampling.
            log_weights = row - row.max()
            p = np.exp(log_weights - np.logaddexp.reduce(log_weights))
            result[i] = rng.choice(row.size, size=sample_size, p=p)
        return (result,)


REFERENCE_OPS = [RandomUniform, RandomUniformLike, RandomNormal, RandomNormalLike, Bernoulli, Multinomial]
