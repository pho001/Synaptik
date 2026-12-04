package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.MaxPool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.operation.Window2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Window3dAttrs;
import io.github.pho001.synaptik.tensor.ops.PoolingOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.ops.WindowOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxNativeWindowExportTest {
    @TempDir Path directory;

    @Test void axisWindowsKeepOrderedOverlapsGapsAndEmptyOutput() throws Exception {
        var batch = new DynamicDimension("batch");
        var image = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(new StaticDimension(7), batch));
        var columns = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(new StaticDimension(3), batch, new StaticDimension(3)));
        var empty = Tensor.input(DataType.INT64, Shape.ofDimensions(batch, new StaticDimension(0), new StaticDimension(2)));
        var model = save(List.of(image, columns, empty), List.of(image.unfold(0, 3, 2),
                        WindowOps.foldAxis(columns, 0, 5, 1), WindowOps.foldAxis(columns, 0, 11, 4),
                        WindowOps.foldAxis(empty, -1, 0, 1)),
                List.of("image", "columns", "empty"), List.of("windows", "overlap", "gaps", "no_windows"));
        var wire = export(model);
        var samples = new Sample[3];
        for (int n = 0; n <= 2; n++) {
            var pixels = new double[7 * n];
            var patches = new double[9 * n];
            var windows = new double[9 * n];
            var overlap = new double[5 * n];
            var gaps = new double[11 * n];
            double[][] lanes = {{-0., 2., 1.e16}, {4., -1.e16, 6.}, {1., 8., 9.}};
            for (int h = 0; h < 7; h++) for (int b = 0; b < n; b++) pixels[h * n + b] = 1 + h + b * 10;
            for (int p = 0; p < 3; p++) for (int b = 0; b < n; b++) for (int k = 0; k < 3; k++) {
                int index = (p * n + b) * 3 + k;
                windows[index] = pixels[(2 * p + k) * n + b];
                var value = lanes[p][k] * (b + 1);
                patches[index] = gaps[(4 * p + k) * n + b] = value;
                int target = p + k;
                if (p == Math.max(0, target - 2)) overlap[target * n + b] = value;
                else overlap[target * n + b] += value;
            }
            samples[n] = new Sample(List.of(HostValue.doubles(Shape.of(7, n), pixels),
                    HostValue.doubles(Shape.of(3, n, 3), patches), HostValue.longs(Shape.of(n, 0, 2))),
                    List.of(HostValue.doubles(Shape.of(3, n, 3), windows), HostValue.doubles(Shape.of(5, n), overlap),
                            HostValue.doubles(Shape.of(11, n), gaps), HostValue.longs(Shape.of(n, 0))));
        }
        check(model, wire, samples);
        OnnxConformance.checkNativeExport(wire, "native-axis-windows");
    }

    @Test void native2dRoundTripKeepsCeilPaddingLayoutAndOverlaps() throws Exception {
        var shape = Shape.of(2, 2, 3, 4);
        var image = Tensor.input(DataType.FLOAT64, shape);
        var window = new Window2dAttrs(2, 2, 2, 3, 1, 1, 2, 1, true);
        var unfold = WindowOps.unfold2d(image, window);
        var padded = WindowOps.unfold2d(image, window, ScalarValue.float64(-7));
        var fold = WindowOps.fold2d(padded, shape, window);
        var model = save(List.of(image), List.of(unfold, padded, fold), List.of("image"),
                List.of("unfold", "padded", "fold"));
        var exported = export(model);

        double[] samples = new double[48], zeros = new double[96], filled = new double[96], sum = new double[48];
        for (int i = 0; i < samples.length; i++) samples[i] = i + 1;
        int at = 0;
        for (int plane = 0; plane < 4; plane++) {
            for (int ky = 0; ky < 2; ky++) for (int kx = 0; kx < 2; kx++) {
                for (int y = 0; y < 2; y++) for (int x = 0; x < 3; x++) {
                    int h = y * 2 + ky * 2 - 1, w = x * 3 + kx - 1;
                    if (h >= 0 && h < 3 && w >= 0 && w < 4) {
                        int pixel = (plane * 3 + h) * 4 + w;
                        zeros[at] = filled[at] = samples[pixel];
                        sum[pixel] += samples[pixel];
                    } else filled[at] = -7;
                    at++;
                }
            }
        }
        var columns = Shape.of(2, 8, 6);
        check(model, exported, new Sample(List.of(HostValue.doubles(shape, samples)), List.of(
                HostValue.doubles(columns, zeros), HostValue.doubles(columns, filled), HostValue.doubles(shape, sum))));
        OnnxConformance.checkNativeExport(exported, "native-window");
    }

    @Test void native3dRoundTripKeepsSymbolicBatchAndExactHalfPadBits() throws Exception {
        var shape = Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(2),
                new StaticDimension(2), new StaticDimension(3), new StaticDimension(4));
        var image = Tensor.input(DataType.FLOAT16, shape);
        var window = new Window3dAttrs(2, 2, 2, 2, 2, 3, 1, 0, 1, 1, 2, 1, true);
        var unfold = WindowOps.unfold3d(image, window);
        short pad = (short) 0x8000;
        var padded = WindowOps.unfold3d(image, window, ScalarValue.float16Bits(pad));
        var model = save(List.of(image), List.of(unfold, padded, WindowOps.fold3d(padded, shape, window)),
                List.of("volume"), List.of("unfold", "padded", "fold"));
        var wire = export(model);
        check(model, wire, volume(1, pad), volume(2, pad), volume(0, pad));
        OnnxConformance.checkNativeExport(wire, "native-volume-window");
    }

    @Test void bfloat16VolumeWindowsKeepRuntimeSpatialAxesAndEmptyDepth() throws Exception {
        var shape = Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(1),
                new DynamicDimension("depth"), new StaticDimension(2), new DynamicDimension("width"));
        var image = Tensor.input(DataType.BFLOAT16, shape);
        var window = new Window3dAttrs(2, 1, 2, 2, 1, 2, 1, 0, 1, 1, 1, 1, false);
        short pad = (short) 0x8000;
        var patches = WindowOps.unfold3d(image, window, ScalarValue.bfloat16Bits(pad));
        var model = save(List.of(image), List.of(patches, WindowOps.fold3d(patches, shape, window)),
                List.of("volume"), List.of("patches", "fold"));
        var wire = export(model);
        check(model, wire, bfloatVolume(1, 2, 3, pad), bfloatVolume(2, 3, 4, pad),
                bfloatVolume(1, 0, 2, pad), bfloatVolume(0, 2, 5, pad));
        OnnxConformance.checkNativeExport(wire, "native-bfloat16-volume-window");
    }

    @Test void foldKeepsOffsetOrderSkipsPaddedNanAndRoundsHalfOnce() throws Exception {
        var doubleShape = Shape.of(1, 1, 1, 5);
        var doubles = Tensor.input(DataType.FLOAT64, Shape.of(1, 3, 5));
        var withPadding = new Window2dAttrs(1, 3, 1, 1, 0, 1, 1, 1, false);
        var halfShape = Shape.of(1, 1, 1, 5);
        var halves = Tensor.input(DataType.FLOAT16, Shape.of(1, 3, 3));
        var withoutPadding = new Window2dAttrs(1, 3, 1, 1, 0, 0, 1, 1, false);
        var model = save(List.of(doubles, halves), List.of(WindowOps.fold2d(doubles, doubleShape, withPadding),
                WindowOps.fold2d(halves, halfShape, withoutPadding)), List.of("doubles", "halves"),
                List.of("double_image", "half_image"));
        double nan = Double.NaN;
        var inputs = List.of(HostValue.doubles(Shape.of(1, 3, 5), nan, -0.0, 0, 1e16, 0,
                        -0.0, 0, -1e16, 0, 0, 0, 1, 0, 0, nan),
                half(Shape.of(1, 3, 3), (short) 0, (short) 0, (short) 0x6800,
                        (short) 0, (short) 0x3c00, (short) 0, (short) 0xe800, (short) 0, (short) 0));
        check(model, export(model), new Sample(inputs, List.of(HostValue.doubles(doubleShape, -0.0, 0, 1, 0, 0),
                half(halfShape, (short) 0, (short) 0, (short) 0x3c00, (short) 0, (short) 0))));
    }

    @Test void emptySpatialInputCanStillYieldAllPadPatchesAndAnEmptyFold() throws Exception {
        var shape = Shape.of(1, 1, 0, 2);
        var image = Tensor.input(DataType.FLOAT32, shape);
        var window = new Window2dAttrs(2, 1, 1, 1, 1, 0, 1, 1, false);
        var padded = WindowOps.unfold2d(image, window, ScalarValue.float32(-4));
        var model = save(List.of(image), List.of(padded, WindowOps.fold2d(padded, shape, window)),
                List.of("image"), List.of("padded", "fold"));
        var empty = HostValue.floats(shape);
        check(model, export(model), new Sample(List.of(empty),
                List.of(HostValue.floats(Shape.of(1, 2, 2), -4, -4, -4, -4), empty)));
    }

    @Test void symbolicSpatialWindowsKeepTheCeilingLatticeAndRejectAShortEmptyInput() throws Exception {
        var shape = Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(1),
                new DynamicDimension("height"), new DynamicDimension("width"));
        var image = Tensor.input(DataType.FLOAT32, shape);
        var window = new Window2dAttrs(2, 2, 2, 3, 1, 0, 2, 1, true);
        var unfold = WindowOps.unfold2d(image, window, ScalarValue.float32(-7));
        var model = save(List.of(image), List.of(unfold, WindowOps.fold2d(unfold, shape, window)),
                List.of("image"), List.of("patches", "fold"));
        var wire = export(model);
        var shortEmpty = List.of(HostValue.floats(Shape.of(0, 1, 8, 1)));
        check(model, wire, shortEmpty, symbolicImage(1, 3, 4), symbolicImage(2, 4, 2), symbolicImage(0, 5, 6));
        OnnxConformance.checkNativeExport(wire, "native-symbolic-unfold");
    }

    @Test void windowSumsShareTheNativeLatticeAndAccumulateHalfInFloat() throws Exception {
        var batch = new DynamicDimension("batch");
        var width = new DynamicDimension("width");
        var one = new StaticDimension(1);
        var two = new StaticDimension(2);
        var image = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(batch, one, two, width));
        var volume = Tensor.input(DataType.FLOAT16, Shape.ofDimensions(batch, one, two, one, width));
        var windows = new SpatialOperation.WindowSum2d(new Window2dAttrs(2, 2, 1, 2, 0, 1, 1, 2, true));
        var cubes = new SpatialOperation.WindowSum3d(new Window3dAttrs(2, 1, 2, 1, 1, 2, 0, 0, 1, 1, 1, 1, true));
        var model = save(List.of(image, volume), List.of(
                        new TensorProducer(windows, List.of(image)).output(0), new TensorProducer(cubes, List.of(volume)).output(0)),
                List.of("image", "volume"), List.of("image_sums", "volume_sums"));
        var wire = export(model);
        short large = Float.floatToFloat16(40000), negative = Float.floatToFloat16(-40000);
        var input = List.of(HostValue.floats(Shape.of(1, 1, 2, 4), 1, -0f, 3, 4, 5, -0f, 7, 8),
                half(Shape.of(1, 1, 2, 1, 4), large, large, large, large, negative, negative, negative, (short) 0));
        var expected = List.of(HostValue.floats(Shape.of(1, 1, 1, 3), 0, 12, 12),
                half(Shape.of(1, 1, 1, 1, 3), (short) 0, (short) 0, large));
        var empty = new Sample(List.of(HostValue.floats(Shape.of(0, 1, 2, 2)), half(Shape.of(0, 1, 2, 1, 2))),
                List.of(HostValue.floats(Shape.of(0, 1, 1, 2)), half(Shape.of(0, 1, 1, 1, 2))));
        check(model, wire, List.of(HostValue.floats(Shape.of(0, 1, 2, 0)), half(Shape.of(0, 1, 2, 1, 0))),
                new Sample(input, expected), empty);
        OnnxConformance.checkNativeExport(wire, "native-spatial-window-sums");
    }

    @Test void windowSumVjpsUseSavedExtentsAndAccumulateOnlyRealContributors() throws Exception {
        var batch = new DynamicDimension("batch");
        var width = new DynamicDimension("width");
        var one = new StaticDimension(1);
        var two = new StaticDimension(2);
        var image = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(batch, one, two, width));
        var volume = Tensor.input(DataType.FLOAT16, Shape.ofDimensions(batch, one, two, one, width));
        var window = new SpatialOperation.WindowSum2d(new Window2dAttrs(2, 2, 1, 2, 0, 1, 1, 2, true));
        var cube = new SpatialOperation.WindowSum3d(new Window3dAttrs(2, 1, 3, 1, 1, 2, 0, 0, 1, 1, 1, 1, true));
        var y2 = new TensorProducer(window, List.of(image)).output(0);
        var y3 = new TensorProducer(cube, List.of(volume)).output(0);
        var positions = new DynamicDimension("positions");
        var dy2 = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(batch, one, one, positions));
        var dy3 = Tensor.input(DataType.FLOAT16, Shape.ofDimensions(batch, one, one, one, positions));
        var model = save(List.of(image, volume, dy2, dy3),
                List.of(Autograd.vjp(y2, spatialSeed(dy2, y2)).get(image),
                        Autograd.vjp(y3, spatialSeed(dy3, y3)).get(volume)),
                List.of("image", "volume", "image_dy", "volume_dy"), List.of("image_dx", "volume_dx"));
        var wire = export(model);
        var imageShape = Shape.of(1, 1, 2, 4);
        var volumeShape = Shape.of(1, 1, 2, 1, 4);
        var images = HostValue.floats(imageShape, new float[8]);
        var volumes = half(volumeShape, new short[8]);
        var input = List.of(images, volumes, HostValue.floats(Shape.of(1, 1, 1, 3), 3, 5, 7),
                half(Shape.of(1, 1, 1, 1, 3), Float.floatToFloat16(1), Float.floatToFloat16(2), Float.floatToFloat16(3)));
        var expected = List.of(HostValue.floats(imageShape, 0, 8, 0, 12, 0, 8, 0, 12),
                half(volumeShape, (short) 0x3c00, (short) 0x4200, (short) 0x4000, (short) 0x4500,
                        (short) 0x3c00, (short) 0x4200, (short) 0x4000, (short) 0x4500));
        var emptyImage = HostValue.floats(Shape.of(0, 1, 2, 2));
        var emptyVolume = half(Shape.of(0, 1, 2, 1, 2));
        var emptyDy2 = HostValue.floats(Shape.of(0, 1, 1, 2));
        var emptyDy3 = half(Shape.of(0, 1, 1, 1, 2));
        check(model, wire, List.of(emptyImage, emptyVolume, HostValue.floats(Shape.of(0, 1, 1, 1)), emptyDy3),
                new Sample(input, expected), new Sample(List.of(emptyImage, emptyVolume, emptyDy2, emptyDy3),
                        List.of(emptyImage, emptyVolume)));
        OnnxConformance.checkNativeExport(wire, "native-spatial-window-sum-vjp");
    }

    @Test void maxPoolAdjointsRouteTiesAndKeepPaddingOutOfBothDirections() throws Exception {
        var batch = new DynamicDimension("batch");
        var width = new DynamicDimension("width");
        var imagePositions = new DynamicDimension("image_positions");
        var volumePositions = new DynamicDimension("volume_positions");
        var one = new StaticDimension(1);
        var image = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(batch, one, one, width));
        var volume = Tensor.input(DataType.FLOAT16, Shape.ofDimensions(batch, one, one, one, width));
        var tangent2 = Tensor.input(image.descriptor());
        var tangent3 = Tensor.input(volume.descriptor());
        var seed2 = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(batch, one, one, imagePositions));
        var seed3 = Tensor.input(DataType.FLOAT16, Shape.ofDimensions(batch, one, one, one, volumePositions));
        var window = new MaxPool2dAttrs(1, 2, 1, 2, 0, 3, 1, 2, true);
        var cube = new MaxPool3dAttrs(1, 1, 2, 1, 1, 1, 0, 0, 2, 1, 1, 1, false);
        var pooled2 = PoolingOps.maxPool2d(image, window);
        var pooled3 = PoolingOps.maxPool3d(volume, cube);
        var gather2 = new TensorProducer(new SpatialOperation.MaxPool2dGather(window), List.of(image, tangent2)).output(0);
        var gather3 = new TensorProducer(new SpatialOperation.MaxPool3dGather(cube), List.of(volume, tangent3)).output(0);
        var model = save(List.of(image, volume, tangent2, tangent3, seed2, seed3),
                List.of(gather2, gather3, Autograd.vjp(pooled2, spatialSeed(seed2, gather2)).get(image),
                        Autograd.vjp(pooled3, spatialSeed(seed3, gather3)).get(volume)),
                List.of("image", "volume", "image_tangent", "volume_tangent", "image_seed", "volume_seed"),
                List.of("image_gather", "volume_gather", "image_gradient", "volume_gradient"));
        var wire = export(model);
        var s2 = Shape.of(1, 1, 1, 4);
        var s3 = Shape.of(1, 1, 1, 1, 4);
        var inf = Float.NEGATIVE_INFINITY;
        var sample = new Sample(
                List.of(HostValue.floats(s2, 11, -0.0f, 22, 0), halfFloats(s3, inf, inf, inf, inf),
                        HostValue.floats(s2, 11, -0.0f, 33, 44), halfFloats(s3, 30, -0.0f, 32, 33),
                        HostValue.floats(Shape.of(1, 1, 1, 5), 90, 2, 3, 4, 99),
                        halfFloats(Shape.of(1, 1, 1, 1, 7), 7, 1, 2, 3, 4, 5, 9)),
                List.of(HostValue.floats(Shape.of(1, 1, 1, 5), 0, -0.0f, -0.0f, 44, 0),
                        halfFloats(Shape.of(1, 1, 1, 1, 7), 0, 30, 30, -0.0f, 32, 33, 0),
                        HostValue.floats(s2, 0, 5, 0, 4), halfFloats(s3, 3, 3, 4, 5)));
        var empty2 = HostValue.floats(Shape.of(1, 1, 1, 0));
        var empty3 = half(Shape.of(1, 1, 1, 1, 0));
        var paddedSeed2 = HostValue.floats(Shape.of(1, 1, 1, 3), 11, 12, 13);
        var paddedSeed3 = halfFloats(Shape.of(1, 1, 1, 1, 3), 14, 15, 16);
        var paddingOnly = new Sample(List.of(empty2, empty3, empty2, empty3, paddedSeed2, paddedSeed3),
                List.of(HostValue.floats(paddedSeed2.descriptor().shape(), 0, 0, 0),
                        halfFloats(paddedSeed3.descriptor().shape(), 0, 0, 0), empty2, empty3));
        check(model, wire, sample, paddingOnly);
        OnnxConformance.checkNativeExport(wire, "native-spatial-max-pool-adjoints");
    }

    private static HostValue halfFloats(Shape shape, float... lanes) {
        var bits = new short[lanes.length];
        for (int i = 0; i < lanes.length; i++) bits[i] = Float.floatToFloat16(lanes[i]);
        return half(shape, bits);
    }

    private static Tensor spatialSeed(Tensor seed, Tensor output) {
        var sizes = RuntimeShapeOps.requireMatchingExtents(RuntimeShapeOps.shape(seed), RuntimeShapeOps.shape(output));
        return RuntimeShapeOps.reshape(seed, sizes, true, output.descriptor().shape());
    }

    private static Sample symbolicImage(int batch, int height, int width) {
        int rows = 1 + Math.ceilDiv(height - 1, 2), columns = 1 + Math.ceilDiv(width - 2, 3);
        var pixels = new float[batch * height * width];
        for (int i = 0; i < pixels.length; i++) pixels[i] = i + 1;
        var patches = new float[batch * 4 * rows * columns];
        var folded = new float[pixels.length];
        int at = 0;
        for (int n = 0; n < batch; n++) for (int ky = 0; ky < 2; ky++) for (int kx = 0; kx < 2; kx++) {
            for (int row = 0; row < rows; row++) for (int col = 0; col < columns; col++) {
                int y = 2 * row + 2 * ky - 1, x = 3 * col + kx;
                if (y >= 0 && y < height && x < width) {
                    int lane = (n * height + y) * width + x;
                    patches[at++] = pixels[lane];
                    folded[lane] += pixels[lane];
                } else patches[at++] = -7;
            }
        }
        return new Sample(List.of(HostValue.floats(Shape.of(batch, 1, height, width), pixels)),
                List.of(HostValue.floats(Shape.of(batch, 4, rows * columns), patches),
                        HostValue.floats(Shape.of(batch, 1, height, width), folded)));
    }

    private static Sample volume(int batch, short pad) {
        short[] input = new short[batch * 48], zeros = new short[batch * 96], padded = zeros.clone();
        var folded = new short[input.length];
        for (int i = 0; i < input.length; i++) input[i] = (short) (0x3c00 + i);
        int at = 0;
        for (int plane = 0; plane < batch * 2; plane++) {
            for (int kd = 0; kd < 2; kd++) for (int kh = 0; kh < 2; kh++) for (int kw = 0; kw < 2; kw++) {
                for (int pd = 0; pd < 2; pd++) for (int pw = 0; pw < 3; pw++) {
                    int d = pd * 2 + kd - 1, h = kh * 2, w = pw * 3 + kw - 1;
                    if (d >= 0 && d < 2 && w >= 0 && w < 4) {
                        int lane = ((plane * 2 + d) * 3 + h) * 4 + w;
                        folded[lane] = zeros[at] = padded[at] = input[lane];
                    } else padded[at] = pad;
                    at++;
                }
            }
        }
        var shape = Shape.of(batch, 16, 6);
        return new Sample(List.of(half(Shape.of(batch, 2, 2, 3, 4), input)),
                List.of(half(shape, zeros), half(shape, padded), half(Shape.of(batch, 2, 2, 3, 4), folded)));
    }

    private static Sample bfloatVolume(int n, int depth, int width, short pad) {
        var imageShape = Shape.of(n, 1, depth, 2, width);
        var pixels = new short[n * depth * 2 * width];
        for (int i = 0; i < pixels.length; i++) pixels[i] = i == 0 ? pad : (short) (0x3f80 + i % 32);
        int slices = 1 + depth / 2, columns = 1 + width / 2;
        int positions = slices * 2 * columns;
        var patches = new short[n * 4 * positions];
        int at = 0;
        for (int batch = 0; batch < n; batch++) for (int kd = 0; kd < 2; kd++) for (int kw = 0; kw < 2; kw++) {
            for (int pd = 0; pd < slices; pd++) for (int h = 0; h < 2; h++) for (int pw = 0; pw < columns; pw++) {
                int d = pd * 2 + kd - 1, w = pw * 2 + kw - 1;
                patches[at++] = d < 0 || d >= depth || w < 0 || w >= width ? pad
                        : pixels[((batch * depth + d) * 2 + h) * width + w];
            }
        }
        var image = HostValue.copyOf(new TensorDescriptor(DataType.BFLOAT16, imageShape), MemorySegment.ofArray(pixels));
        var packed = HostValue.copyOf(new TensorDescriptor(DataType.BFLOAT16, Shape.of(n, 4, positions)),
                MemorySegment.ofArray(patches));
        return new Sample(List.of(image), List.of(packed, image));
    }

    private static HostValue half(Shape shape, short... lanes) {
        return HostValue.copyOf(new TensorDescriptor(DataType.FLOAT16, shape), MemorySegment.ofArray(lanes));
    }

    private ModelArtifact save(List<Tensor> inputs, List<Tensor> outputs, List<String> inputNames,
                               List<String> outputNames) throws Exception {
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of()).withPortNames(inputNames, outputNames);
        var file = directory.resolve("window.synmodel");
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        return Artifacts.loadCurrent(file);
    }

    private Path export(ModelArtifact model) throws Exception {
        var file = directory.resolve("window.onnx");
        Onnx.write(file, model);
        var graph = ModelProto.parseFrom(Files.readAllBytes(file)).getGraph();
        assertTrue(graph.getNodeList().stream().allMatch(node -> node.getDomain().isEmpty()));
        assertTrue(graph.getNodeList().stream().anyMatch(node -> node.getOpType().equals("Gather")));
        return file;
    }

    private record Sample(List<HostValue> inputs, List<HostValue> outputs) {}

    private static void check(ModelArtifact nativeModel, Path exported, Sample... samples) throws Exception {
        check(nativeModel, exported, List.of(), samples);
    }

    private static void check(ModelArtifact nativeModel, Path exported, List<HostValue> invalid, Sample... samples) throws Exception {
        var roundTrip = Onnx.read(exported);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(nativeModel, roundTrip)) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        for (var sample : samples) {
                            var actual = session.run(sample.inputs());
                            assertEquals(sample.outputs().size(), actual.size());
                            for (int i = 0; i < actual.size(); i++) {
                                String location = provider + (model == nativeModel ? " native" : " ONNX") + " output " + i;
                                var expected = sample.outputs().get(i);
                                assertEquals(expected.descriptor(), actual.get(i).descriptor(), location);
                                assertArrayEquals(expected.data().toArray(ValueLayout.JAVA_BYTE),
                                        actual.get(i).data().toArray(ValueLayout.JAVA_BYTE), location);
                            }
                        }
                        if (!invalid.isEmpty()) assertThrows(IllegalArgumentException.class, () -> session.run(invalid), provider);
                    }
                }
            }
        }
    }
}
