package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.data.image.ImageData;
import io.github.pho001.synaptik.data.image.ImageReaders;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.workbench.io.AtomicFiles;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.FileOutput;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.ImagePreview;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Context;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.TensorValue;
import io.github.pho001.synaptik.image.Image;
import io.github.pho001.synaptik.image.Resize;
import io.github.pho001.synaptik.image.ResizeOptions;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import javax.imageio.ImageIO;

import static io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowBasic.integer;
import static io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowBasic.number;

final class WorkflowImages {
    private WorkflowImages() {}

    static Node read(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) throws IOException {
        return preview(buffer(ImageReaders.read(context.source(block))), "Input image");
    }

    private static BufferedImage buffer(ImageData data) {
        var image = new BufferedImage(data.width(), data.height(), BufferedImage.TYPE_INT_ARGB);
        image.setRGB(0, 0, data.width(), data.height(), data.argbPixels(), 0, data.width());
        return image;
    }

    static Node write(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var image = image(inputs.get(0));
        var file = new FileOutput("Export PNG…", "image.png", path -> AtomicFiles.replace(path, temp -> {
            if (!ImageIO.write(image, "PNG", temp.toFile())) throw new IOException("No PNG writer is available.");
        }));
        return new Node(null, null, List.of(new ImagePreview("Output image", image), file), null);
    }

    static Node geometry(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var image = image(inputs.get(0));
        int w = integer(block, "width"), h = integer(block, "height");
        var data = pixels(image, "RGBA", false, 0, 255);
        var source = Tensor.input(data.descriptor());
        var mode = block.parameters().get("mode");
        Tensor result;
        if (mode.equals("Crop")) {
            int x = integer(block, "x"), y = integer(block, "y");
            if (x + (long) w > image.getWidth() || y + (long) h > image.getHeight())
                throw new IllegalArgumentException("The crop rectangle must fit inside the image.");
            result = source.sliceAxis(2, y, y + h).sliceAxis(3, x, x + w);
        } else if (mode.equals("Warp")) {
            var values = WorkflowData.floats(block.parameters().get("affine"), 6);
            var matrix = HostValue.floats(Shape.of(1, 2, 3), values);
            var theta = Tensor.input(matrix.descriptor());
            var grid = Image.affineGrid(theta, new StaticDimension(1), List.of(new StaticDimension(h), new StaticDimension(w)), false);
            var sampled = Image.gridSample(source, grid, GridSampleOps.Mode.LINEAR, GridSampleOps.Padding.ZEROS, false);
            return preview(buffer(context.execution().compute(sampled, Map.of(source, data, theta, matrix)), w, h), mode);
        } else {
            var defaults = ResizeOptions.defaults();
            var interpolation = ResizeOptions.Interpolation.valueOf(block.parameters().get("interpolation"));
            var options = new ResizeOptions(interpolation, defaults.coordinates(), defaults.nearest(), defaults.aspect(),
                    false, defaults.excludeOutside(), defaults.cubicCoefficient(), defaults.extrapolation());
            result = Resize.resize(source, Resize.sizes(h, w), Optional.empty(), options, 2, 3);
        }
        return preview(buffer(context.execution().compute(result, Map.of(source, data)), w, h), mode);
    }

    static Node normalize(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var image = image(inputs.get(0));
        double low = number(block, "low"), high = number(block, "high");
        if (!(high > low)) throw new IllegalArgumentException("Use an increasing normalization range.");
        boolean last = block.parameters().get("layout").equals("NHWC");
        return WorkflowData.tensor(pixels(image, block.parameters().get("colors"), last, low, high), "Normalized image");
    }

    static Node overlay(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = image(inputs.get(0));
        int w = source.getWidth(), h = source.getHeight();
        var output = new BufferedImage(w, h, BufferedImage.TYPE_INT_ARGB);
        var graphics = output.createGraphics();
        try {
            graphics.drawImage(source, 0, 0, null);
            if (inputs.get(1) != null) {
                var data = value(inputs.get(1));
                var shape = data.descriptor().shape();
                if (shape.rank() < 2 || !shape.dimension(-2).equals(new StaticDimension(h))
                        || !shape.dimension(-1).equals(new StaticDimension(w)) || shape.elementCount() != (long) w * h)
                    throw new IllegalArgumentException("Connect one mask plane with the same height and width as the image.");
                var mask = WorkflowData.asFloats(data);
                var layer = new BufferedImage(w, h, BufferedImage.TYPE_INT_ARGB);
                var pixels = new int[w * h];
                for (int i = 0; i < pixels.length; i++) {
                    int alpha = Math.round(160 * Math.clamp(mask[i], 0, 1));
                    pixels[i] = alpha << 24 | 0x00d6cc;
                }
                layer.setRGB(0, 0, w, h, pixels, 0, w);
                graphics.drawImage(layer, 0, 0, null);
            }
            if (inputs.get(2) != null) {
                var boxes = value(inputs.get(2));
                if (boxes.descriptor().shape().rank() != 2 || !boxes.descriptor().shape().dimension(1).equals(new StaticDimension(4)))
                    throw new IllegalArgumentException("Use N × 4 boxes in y1, x1, y2, x2 order.");
                var labels = block.parameters().get("labels").split(",", -1);
                var coords = WorkflowData.asFloats(boxes);
                boolean normalized = block.parameters().get("coordinates").equals("Normalized");
                float imageSize = Math.min(w, h);
                graphics.setStroke(new BasicStroke(Math.clamp(imageSize / 256, .75f, 3f)));
                graphics.setFont(new Font(Font.SANS_SERIF, Font.BOLD, Math.round(Math.clamp(imageSize / 28, 4f, 18f))));
                graphics.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
                for (int offset = 0; offset < coords.length; offset += 4) {
                    int y = Math.round(coords[offset] * (normalized ? h : 1));
                    int x = Math.round(coords[offset + 1] * (normalized ? w : 1));
                    int bottom = Math.round(coords[offset + 2] * (normalized ? h : 1));
                    int right = Math.round(coords[offset + 3] * (normalized ? w : 1));
                    graphics.setColor(Color.YELLOW);
                    graphics.drawRect(x, y, right - x, bottom - y);
                    int index = offset / 4;
                    if (index >= labels.length || labels[index].isBlank()) continue;
                    String label = labels[index].strip();
                    var metrics = graphics.getFontMetrics();
                    int inset = Math.max(1, graphics.getFont().getSize() / 4);
                    int labelWidth = metrics.stringWidth(label) + 2 * inset;
                    int labelHeight = metrics.getHeight();
                    int labelX = Math.clamp(x, 0, Math.max(0, w - labelWidth));
                    int labelY = Math.clamp(y - labelHeight, 0, Math.max(0, h - labelHeight));
                    graphics.fillRect(labelX, labelY, labelWidth, labelHeight);
                    graphics.setColor(Color.BLACK);
                    graphics.drawString(label, labelX + inset, labelY + metrics.getAscent());
                }
            }
        } finally {
            graphics.dispose();
        }
        return preview(output, "Annotated image");
    }

    static HostValue datasetTensor(ImageData data, int w, int h) {
        var resized = new BufferedImage(w, h, BufferedImage.TYPE_INT_ARGB);
        var graphics = resized.createGraphics();
        try {
            graphics.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            graphics.drawImage(buffer(data), 0, 0, w, h, null);
        } finally {
            graphics.dispose();
        }
        var rgb = pixels(resized, "RGB", false, 0, 1);
        return HostValue.copyOf(rgb.descriptor().withShape(Shape.of(3, h, w)), rgb.data());
    }

    private static HostValue pixels(BufferedImage image, String colors, boolean last, double low, double high) {
        int w = image.getWidth(), h = image.getHeight(), count = Math.multiplyExact(w, h);
        int channels = switch (colors) { case "Gray" -> 1; case "RGBA" -> 4; default -> 3; };
        var pixels = image.getRGB(0, 0, w, h, null, 0, w);
        var values = new float[Math.multiplyExact(count, channels)];
        for (int i = 0; i < count; i++) {
            int p = pixels[i], r = p >>> 16 & 255, g = p >>> 8 & 255, b = p & 255;
            for (int c = 0; c < channels; c++) {
                double lane = switch (c) {
                    case 0 -> colors.equals("Gray") ? .2126 * r + .7152 * g + .0722 * b : colors.equals("BGR") ? b : r;
                    case 1 -> g;
                    case 2 -> colors.equals("BGR") ? r : b;
                    default -> p >>> 24;
                };
                values[last ? i * channels + c : c * count + i] = (float) (low + lane / 255 * (high - low));
            }
        }
        return HostValue.floats(last ? Shape.of(1, h, w, channels) : Shape.of(1, channels, h, w), values);
    }

    private static BufferedImage buffer(HostValue data, int w, int h) {
        var image = new BufferedImage(w, h, BufferedImage.TYPE_INT_ARGB);
        var values = data.toFloatArray();
        int count = w * h;
        var pixels = new int[count];
        for (int i = 0; i < count; i++) {
            int r = lane(values[i]), g = lane(values[count + i]), b = lane(values[2 * count + i]), a = lane(values[3 * count + i]);
            pixels[i] = a << 24 | r << 16 | g << 8 | b;
        }
        image.setRGB(0, 0, w, h, pixels, 0, w);
        return image;
    }

    private static int lane(float value) { return Math.round(Math.clamp(value, 0, 255)); }

    private static Node preview(BufferedImage image, String title) {
        return new Node(new WorkflowValue.Image(image), null,
                List.of(new ImagePreview(title + " · " + image.getWidth() + " × " + image.getHeight(), image)), null);
    }

    private static BufferedImage image(WorkflowValue value) { return ((WorkflowValue.Image) value).image(); }
    private static HostValue value(WorkflowValue value) { return ((TensorValue) value).tensor(); }
}
