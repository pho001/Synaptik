package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.shape.*;
import java.util.List;

/** Contributor-coordinate proofs for spatial operations inside length-aware scans. */
final class ScanSpatialSemantics {
    private ScanSpatialSemantics() {}
    private static IllegalArgumentException failure() { return new IllegalArgumentException("unproved scan spatial row coordinate"); }
    private static int row(Scan.ValueSemantics fact) { return fact.rowAxis().orElse(-1); }
    private static boolean one(Shape shape, int axis) { return shape.dimension(axis).equals(new StaticDimension(1)); }
    private static int merge(int a, int b) { if (a >= 0 && b >= 0 && a != b) throw failure(); return Math.max(a, b); }
    static int outputRow(SpatialOperation operation, List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, Shape out) {
        Shape in = inputs.getFirst().shape(); int row = row(facts.getFirst());
        if (operation instanceof SpatialOperation.IndexedMaxPool pool)
            return outputRow(pool.window(), inputs, facts, out);
        if (operation instanceof SpatialOperation.MaxUnpool) throw failure();
        if (operation instanceof SpatialOperation.Conv2d a) return convolution(inputs, facts, a.geometry().groups(), geometry(a.geometry(), inputs.get(1).shape()));
        if (operation instanceof SpatialOperation.Conv3d a) return convolution(inputs, facts, a.geometry().groups(), geometry(a.geometry(), inputs.get(1).shape()));
        if (operation instanceof SpatialOperation.Convolution || operation instanceof SpatialOperation.TransposedConvolution
                || operation instanceof SpatialOperation.SameConvolution) {
            if (row > 0 || facts.subList(1, facts.size()).stream().anyMatch(f -> row(f) >= 0)) throw failure();
            return row;
        }
        if (operation instanceof SpatialOperation.Conv2dInputGrad a) return convolutionInput(inputs, facts, out, a.geometry().groups(), geometry(a.geometry(), inputs.get(1).shape()));
        if (operation instanceof SpatialOperation.Conv3dInputGrad a) return convolutionInput(inputs, facts, out, a.geometry().groups(), geometry(a.geometry(), inputs.get(1).shape()));
        if (operation instanceof SpatialOperation.Conv2dWeightGrad a) return convolutionWeight(inputs, facts, out, a.geometry().groups(), geometry(a.geometry(), a.weightShape()));
        if (operation instanceof SpatialOperation.Conv3dWeightGrad a) return convolutionWeight(inputs, facts, out, a.geometry().groups(), geometry(a.geometry(), a.weightShape()));
        if (operation instanceof SpatialOperation.MaxPool2dGrad a) return windowAdjoint(inputs, facts, geometry(a.geometry()));
        if (operation instanceof SpatialOperation.MaxPool2dGather a) return windowAdjoint(inputs, facts, geometry(a.geometry()));
        if (operation instanceof SpatialOperation.MaxPool3dGrad a) return windowAdjoint(inputs, facts, geometry(a.geometry()));
        if (operation instanceof SpatialOperation.MaxPool3dGather a) return windowAdjoint(inputs, facts, geometry(a.geometry()));
        if (operation instanceof SpatialOperation.UnfoldAxis a) {
            if (row < 0 || row != a.axis() || a.size() == 1 && a.step() == 1) return row;
            if (one(out, a.axis()) && in.dimension(row).equals(new StaticDimension(a.size()))) return out.rank() - 1;
            throw failure();
        }
        if (operation instanceof SpatialOperation.FoldAxis a) {
            if (row < 0) return -1;
            if (row == in.rank() - 1) {
                if (!one(in, a.axis()) || !in.dimension(row).equals(out.dimension(a.axis()))) throw failure();
                return a.axis();
            }
            if (row == a.axis() && (!one(in, in.rank() - 1) || a.step() != 1)) throw failure();
            return row;
        }
        if (row < 0) return -1;
        if (operation instanceof SpatialOperation.DescriptorPool pool) {
            if (row < 2) return row;
            var axis = pool.axes().get(row - 2);
            if (axis.kernel() == 1 && axis.stride() == 1 && axis.before() == 0 && axis.after() == 0) return row;
            throw failure();
        }
        Geometry geometry = switch (operation) {
            case SpatialOperation.MaxPool2d a -> geometry(a.geometry());
            case SpatialOperation.AveragePool2d a -> geometry(a.geometry());
            case SpatialOperation.MaxPool3d a -> geometry(a.geometry());
            case SpatialOperation.AveragePool3d a -> geometry(a.geometry());
            case SpatialOperation.WindowSum2d a -> geometry(a.window());
            case SpatialOperation.WindowSum3d a -> geometry(a.window());
            case SpatialOperation.WindowSum2dTranspose a -> geometry(a.window());
            case SpatialOperation.WindowSum3dTranspose a -> geometry(a.window());
            case SpatialOperation.Unfold2d a -> geometry(a.window());
            case SpatialOperation.PaddedUnfold2d a -> geometry(a.window());
            case SpatialOperation.Fold2d a -> geometry(a.window());
            case SpatialOperation.Unfold3d a -> geometry(a.window());
            case SpatialOperation.PaddedUnfold3d a -> geometry(a.window());
            case SpatialOperation.Fold3d a -> geometry(a.window());
            default -> throw failure();
        };
        boolean window = operation instanceof SpatialOperation.Unfold2d || operation instanceof SpatialOperation.PaddedUnfold2d
                || operation instanceof SpatialOperation.Fold2d || operation instanceof SpatialOperation.Unfold3d
                || operation instanceof SpatialOperation.PaddedUnfold3d || operation instanceof SpatialOperation.Fold3d;
        if (!window) { if (row >= 2 && !geometry.identity(row - 2)) throw failure(); return row; }
        boolean fold = operation instanceof SpatialOperation.Fold2d || operation instanceof SpatialOperation.Fold3d;
        if (row == 0) return 0;
        long kernel = 1; for (long size : geometry.kernel) kernel = Math.multiplyExact(kernel, size);
        if (row == 1) {
            if (kernel == 1) return 1;
            if (!fold) throw failure();
            for (int axis = 2; axis < out.rank(); axis++)
                if (in.dimension(row).equals(out.dimension(axis)) && geometry.fullWindow(out, axis)) return axis;
            throw failure();
        }
        if (!fold) {
            if (geometry.fullWindow(in, row)) return 1;
            if (!geometry.identity(row - 2)) throw failure();
            for (int axis = 2; axis < in.rank(); axis++) if (axis != row && !geometry.grid(in, axis).equals(new StaticDimension(1))) throw failure();
            return 2;
        }
        for (int axis = 2; axis < out.rank(); axis++) {
            if (!in.dimension(row).equals(out.dimension(axis)) || !geometry.identity(axis - 2)) continue;
            boolean single = true;
            for (int other = 2; other < out.rank(); other++) if (other != axis && !geometry.grid(out, other).equals(new StaticDimension(1))) single = false;
            if (single) return axis;
        }
        throw failure();
    }
    private static int convolution(List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, long groups, Geometry geometry) {
        Shape data = inputs.get(0).shape(), weight = inputs.get(1).shape();
        int d = row(facts.get(0)), w = row(facts.get(1)), result = -1;
        if (d == 0) result = 0;
        else if (d == 1) {
            if (!one(weight, 1) || !weight.dimension(0).equals(data.dimension(1)) || !data.dimension(1).equals(new StaticDimension(groups))) throw failure();
            result = 1;
        } else if (d >= 2) { if (!geometry.identity(d - 2)) throw failure(); result = d; }
        if (w >= 0) { if (w != 0) throw failure(); result = merge(result, 1); }
        if (inputs.size() == 3) {
            int bias = row(facts.get(2));
            if (bias >= 0) result = merge(result, 1); else if (result == 1 && !one(inputs.get(2).shape(), 0)) throw failure();
        }
        if (result == 1 && w < 0 && !one(weight, 0)) throw failure();
        return result;
    }
    private static int windowAdjoint(List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, Geometry geometry) {
        int first = row(facts.get(0)), second = row(facts.get(1)), result = merge(first, second);
        if (result < 0) return -1;
        if (first < 0 && !one(inputs.get(0).shape(), result)
                || second < 0 && !one(inputs.get(1).shape(), result)) throw failure();
        if (result >= 2 && !geometry.identity(result - 2)) throw failure();
        return result;
    }

    private static int convolutionInput(List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts,
            Shape out, long groups, Geometry geometry) {
        Shape gradient = inputs.get(0).shape(), weight = inputs.get(1).shape();
        int g = row(facts.get(0)), w = row(facts.get(1));
        boolean depthwise = one(weight, 1) && gradient.dimension(1).equals(out.dimension(1))
                && out.dimension(1).equals(new StaticDimension(groups));
        if (g == 1 && w == 0 && groups == 1 && !depthwise) return -1;
        int result = -1;
        if (g == 0) result = 0;
        else if (g == 1) {
            if (!depthwise) throw failure();
            result = 1;
        } else if (g >= 2) {
            if (!geometry.identity(g - 2)) throw failure();
            result = g;
        }
        if (w == 0) {
            if (!depthwise || g != 1) throw failure();
            result = merge(result, 1);
        } else if (w == 1) {
            if (groups != 1) throw failure();
            result = merge(result, 1);
        } else if (w >= 2) throw failure();
        if (result == 1 && w < 0 && !one(weight, 0)) throw failure();
        return result;
    }

    private static int convolutionWeight(List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts,
            Shape out, long groups, Geometry geometry) {
        Shape input = inputs.get(0).shape(), gradient = inputs.get(1).shape();
        int x = row(facts.get(0)), g = row(facts.get(1));
        if (x == 0 || g == 0) {
            if (x >= 0 && x != 0 || g >= 0 && g != 0
                    || x < 0 && !one(input, 0) || g < 0 && !one(gradient, 0)) throw failure();
            return -1;
        }
        if (x >= 2 || g >= 2) {
            if (x != g || !geometry.identity(x - 2)) throw failure();
            return -1;
        }
        if (x == 1 && g == 1) {
            if (!one(out, 1) || !input.dimension(1).equals(gradient.dimension(1))
                    || !input.dimension(1).equals(new StaticDimension(groups))) throw failure();
            return 0;
        }
        if (groups != 1) throw failure();
        return g == 1 ? 0 : x == 1 ? 1 : -1;
    }
    private record Geometry(long[] kernel, long[] stride, long[] padding, long[] dilation, boolean ceil) {
        boolean identity(int axis) { return kernel[axis] == 1 && stride[axis] == 1 && padding[axis] == 0; }
        Dimension grid(Shape shape, int axis) {
            int i = axis - 2;
            return SpatialInference.windowOutputDimension(shape.dimension(axis), kernel[i], padding[i], stride[i], dilation[i], ceil, "scan window", "feature grid");
        }
        boolean fullWindow(Shape shape, int row) {
            int i = row - 2;
            if (!one(shape, 1) || !shape.dimension(row).equals(new StaticDimension(kernel[i])) || padding[i] != 0
                    || dilation[i] != 1 || !grid(shape, row).equals(new StaticDimension(1))) return false;
            for (int axis = 2; axis < shape.rank(); axis++) if (axis != row && kernel[axis - 2] != 1) return false;
            return true;
        }
    }
    private static long fixed(Shape shape, int axis) { return ((StaticDimension) shape.dimension(axis)).size(); }
    private static Geometry geometry(Conv2dAttrs a, Shape w) { return new Geometry(new long[] {fixed(w, 2), fixed(w, 3)}, new long[] {a.strideHeight(), a.strideWidth()}, new long[] {a.paddingHeight(), a.paddingWidth()}, new long[] {a.dilationHeight(), a.dilationWidth()}, false); }
    private static Geometry geometry(Conv3dAttrs a, Shape w) { return new Geometry(new long[] {fixed(w, 2), fixed(w, 3), fixed(w, 4)}, new long[] {a.strideDepth(), a.strideHeight(), a.strideWidth()}, new long[] {a.paddingDepth(), a.paddingHeight(), a.paddingWidth()}, new long[] {a.dilationDepth(), a.dilationHeight(), a.dilationWidth()}, false); }
    private static Geometry geometry(MaxPool2dAttrs a) { return new Geometry(new long[] {a.kernelHeight(), a.kernelWidth()}, new long[] {a.strideHeight(), a.strideWidth()}, new long[] {a.paddingHeight(), a.paddingWidth()}, new long[] {a.dilationHeight(), a.dilationWidth()}, a.ceilMode()); }
    private static Geometry geometry(AveragePool2dAttrs a) { return new Geometry(new long[] {a.kernelHeight(), a.kernelWidth()}, new long[] {a.strideHeight(), a.strideWidth()}, new long[] {a.paddingHeight(), a.paddingWidth()}, new long[] {a.dilationHeight(), a.dilationWidth()}, a.ceilMode()); }
    private static Geometry geometry(MaxPool3dAttrs a) { return new Geometry(new long[] {a.kernelDepth(), a.kernelHeight(), a.kernelWidth()}, new long[] {a.strideDepth(), a.strideHeight(), a.strideWidth()}, new long[] {a.paddingDepth(), a.paddingHeight(), a.paddingWidth()}, new long[] {a.dilationDepth(), a.dilationHeight(), a.dilationWidth()}, a.ceilMode()); }
    private static Geometry geometry(AveragePool3dAttrs a) { return new Geometry(new long[] {a.kernelDepth(), a.kernelHeight(), a.kernelWidth()}, new long[] {a.strideDepth(), a.strideHeight(), a.strideWidth()}, new long[] {a.paddingDepth(), a.paddingHeight(), a.paddingWidth()}, new long[] {a.dilationDepth(), a.dilationHeight(), a.dilationWidth()}, a.ceilMode()); }
    private static Geometry geometry(Window2dAttrs a) { return new Geometry(new long[] {a.kernelHeight(), a.kernelWidth()}, new long[] {a.strideHeight(), a.strideWidth()}, new long[] {a.paddingHeight(), a.paddingWidth()}, new long[] {a.dilationHeight(), a.dilationWidth()}, a.ceilMode()); }
    private static Geometry geometry(Window3dAttrs a) { return new Geometry(new long[] {a.kernelDepth(), a.kernelHeight(), a.kernelWidth()}, new long[] {a.strideDepth(), a.strideHeight(), a.strideWidth()}, new long[] {a.paddingDepth(), a.paddingHeight(), a.paddingWidth()}, new long[] {a.dilationDepth(), a.dilationHeight(), a.dilationWidth()}, a.ceilMode()); }
}
