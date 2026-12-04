package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.PriorityQueue;
import javax.imageio.ImageIO;

/** Maps a captured frame to the model input and formats its prediction. */
final class CameraPrediction {
    enum Layout { CHW, HWC }
    private record Score(int id, double value) {}

    private final TensorDescriptor input;
    private final Layout layout;
    private final int batch, channels, height, width;
    private final double scale, offset;

    CameraPrediction(List<TensorDescriptor> inputs, Layout layout, double scale, double offset) {
        if (inputs.size() != 1) throw new IllegalArgumentException("Camera prediction requires one image input.");
        input = inputs.getFirst();
        if (!input.shape().isFullyStatic() || input.shape().rank() != 4
                || input.dataType() != DataType.FLOAT32 && input.dataType() != DataType.FLOAT64)
            throw new IllegalArgumentException("Camera prediction requires a concrete FLOAT32 or FLOAT64 image batch (NCHW or NHWC). Model: " + input);
        var dims = input.shape().toLongArray();
        if (input.shape().elementCount() == 0 || input.shape().elementCount() > 16_777_216)
            throw new IllegalArgumentException("The model's image batch exceeds the interactive image size or has an empty axis.");
        if (!Double.isFinite(scale) || !Double.isFinite(offset))
            throw new IllegalArgumentException("Image scale and offset must be finite.");
        this.layout = layout;
        this.scale = scale;
        this.offset = offset;
        batch = Math.toIntExact(dims[0]);
        channels = Math.toIntExact(dims[layout == Layout.CHW ? 1 : 3]);
        height = Math.toIntExact(dims[layout == Layout.CHW ? 2 : 1]);
        width = Math.toIntExact(dims[layout == Layout.CHW ? 3 : 2]);
        if (channels != 1 && channels != 3) throw new IllegalArgumentException("Camera input needs 1 or 3 channels in the selected " + layout + " layout.");
    }

    int batch() { return batch; }

    HostValue input(CameraFrame image) {
        int sampleSize = channels * height * width;
        double[] imageValues = new double[sampleSize];
        for (int y = 0; y < height; y++) {
            int sy = (int) ((long) y * image.height() / height);
            for (int x = 0; x < width; x++) {
                int sx = (int) ((long) x * image.width() / width);
                int color = image.argb(sx, sy);
                int r = (color >>> 16) & 255, g = (color >>> 8) & 255, b = color & 255;
                if (channels == 1) imageValues[y * width + x] = (0.299 * r + 0.587 * g + 0.114 * b) * scale + offset;
                else {
                    for (int c = 0; c < 3; c++) {
                        int index = sampleIndex(y * width + x, c);
                        imageValues[index] = ((color >>> (16 - 8 * c)) & 255) * scale + offset;
                    }
                }
            }
        }
        Shape sampleShape = layout == Layout.CHW ? Shape.of(channels, height, width) : Shape.of(height, width, channels);
        HostValue sample;
        if (input.dataType() == DataType.FLOAT64) sample = HostValue.doubles(sampleShape, imageValues);
        else {
            var values = new float[sampleSize];
            for (int i = 0; i < sampleSize; i++) values[i] = (float) imageValues[i];
            sample = HostValue.floats(sampleShape, values);
        }
        return HostValue.stack(input, java.util.Collections.nCopies(batch, sample));
    }

    private int sampleIndex(int pixel, int channel) {
        return layout == Layout.CHW ? channel * height * width + pixel : pixel * channels + channel;
    }

    void saveImages(Path directory, CameraFrame capture, HostValue modelInput) throws IOException {
        if (Files.exists(directory, LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Choose a new directory for the captured images: " + directory);
        Files.createDirectories(directory.getParent());
        Path staging = Files.createTempDirectory(directory.getParent(), ".camera-images-");
        try {
            var raw = new BufferedImage(capture.width(), capture.height(), BufferedImage.TYPE_INT_RGB);
            raw.setRGB(0, 0, capture.width(), capture.height(), capture.pixels(), 0, capture.width());
            writePng(raw, staging.resolve("camera.png"));
            var processed = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
            var data = modelInput.data();
            var type = input.dataType();
            int bytes = type.bitWidth() / Byte.SIZE;
            for (int y = 0; y < height; y++) for (int x = 0; x < width; x++) {
                int rgb = 0;
                for (int c = 0; c < 3; c++) {
                    long offset = (long) sampleIndex(y * width + x, channels == 1 ? 0 : c) * bytes;
                    double value = TensorValues.floatingValue(data, type, offset);
                    rgb = (rgb << 8) | (int) Math.round(Math.clamp(value, 0, 1) * 255);
                }
                processed.setRGB(x, y, rgb);
            }
            writePng(processed, staging.resolve("model-input.png"));
            Files.move(staging, directory);
        } finally {
            Experiment.removeTree(staging);
        }
    }

    private static void writePng(BufferedImage image, Path file) throws IOException {
        if (!ImageIO.write(image, "png", file.toFile())) throw new IOException("PNG encoding is unavailable.");
    }

    InspectorContent result(List<HostValue> outputs, List<String> labels) {
        var content = new InspectorContent.Builder();
        content.section("Camera input", List.of(new InspectorContent.Field("Tensor", ModelDetails.tensor(input)),
                new InspectorContent.Field("Frames", "1"), new InspectorContent.Field("Batch", batch == 1 ? "1" : batch + " copies of the captured frame")));
        for (int i = 0; i < outputs.size(); i++) {
            var output = outputs.get(i);
            var descriptor = output.descriptor();
            if (descriptor.dataType().isFloating() && descriptor.shape().rank() == 2
                    && descriptor.shape().toLongArray()[0] == batch && descriptor.shape().toLongArray()[1] > 0) {
                var names = outputs.size() == 1 ? labels : List.<String>of();
                content.section("Output " + i + " / Highest scores", List.of(new InspectorContent.Table(
                        List.of("Class", "Label", "Score"), scores(output, names))));
            } else {
                content.section("Output " + i, List.of(new InspectorContent.Block(TensorValues.preview("Tensor", output, 16), false)));
            }
        }
        return content.build();
    }

    private static List<List<String>> scores(HostValue output, List<String> labels) {
        var descriptor = output.descriptor();
        int classes = Math.toIntExact(descriptor.shape().toLongArray()[1]);
        if (!labels.isEmpty() && labels.size() != classes)
            throw new IllegalArgumentException("The labels file has " + labels.size() + " entries, but the model has " + classes + " classes.");
        var type = descriptor.dataType();
        var data = output.data();
        int width = type.bitWidth() / Byte.SIZE;
        var order = Comparator.comparingDouble(Score::value).thenComparing(Comparator.comparingInt(Score::id).reversed());
        var best = new PriorityQueue<>(order);
        for (int id = 0; id < classes; id++) {
            double value = TensorValues.floatingValue(data, type, (long) id * width);
            if (Double.isNaN(value)) continue;
            var score = new Score(id, value);
            if (best.size() < 5) best.add(score);
            else if (order.compare(score, best.element()) > 0) {
                best.remove();
                best.add(score);
            }
        }
        return best.stream().sorted(order.reversed()).map(score -> List.of(Integer.toString(score.id()),
                labels.isEmpty() ? "" : labels.get(score.id()), String.format(Locale.ROOT, "%.7g", score.value()))).toList();
    }
}
