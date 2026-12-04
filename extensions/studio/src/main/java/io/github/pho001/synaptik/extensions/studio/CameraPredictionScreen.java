package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.List;
import java.util.Map;

/** Explicit camera setup, capture and classification result in Predict. */
final class CameraPredictionScreen {
    private enum Field { CAPTURE, CAMERA, LAYOUT, SCALE, OFFSET, LABELS }
    private record Capture(CameraFrame frame, HostValue modelInput, InspectorContent scores) {}

    private CameraPredictionScreen() {}

    static void show(TuiConsole console, ArtifactInspection.Opened opened, InteractiveInference.Device device,
                     Map<String, String> properties) throws IOException {
        var inputs = TuiScreens.load(console, "Inspect image input", () -> Workflow.inferenceInputs(opened.document().model()));
        if (inputs == null) return;
        int camera = 0;
        boolean trained = "image".equals(properties.getOrDefault("reader", "").strip());
        var layout = trained ? CameraPrediction.Layout.valueOf(properties.get("image.layout").strip()) : defaultLayout(inputs);
        double scale = trained ? Double.parseDouble(properties.get("image.scale")) : 1.0 / 255;
        double offset = trained ? Double.parseDouble(properties.get("image.offset")) : 0;
        var initialLayout = layout;
        double initialScale = scale, initialOffset = offset;
        Path labels = null;
        for (;;) {
            String preprocessing = layout != initialLayout || scale != initialScale || offset != initialOffset
                    ? "Custom preprocessing" : trained ? "Training pipeline preprocessing" : "Default preprocessing";
            var fields = List.of("Capture and predict", "Camera index · " + camera, "Image layout · " + layout,
                    "Pixel scale · " + scale, "Pixel offset · " + offset, "Class labels · " + (labels == null ? "None" : labels));
            var field = TuiScreens.choose(console, "PREDICT / Camera · " + preprocessing, List.of(Field.values()), value -> fields.get(value.ordinal()));
            if (field == null) return;
            switch (field) {
                case CAMERA -> {
                    Integer value = TuiScreens.prompt(console, "Video device index (0 or higher)", Integer.toString(camera), text -> {
                        int parsed = Integer.parseInt(text.strip());
                        if (parsed < 0) throw new IllegalArgumentException("Enter a nonnegative camera index.");
                        return parsed;
                    });
                    if (value != null) camera = value;
                }
                case LAYOUT -> {
                    var value = TuiScreens.choose(console, "Image layout", List.of(CameraPrediction.Layout.values()), Enum::name);
                    if (value != null) layout = value;
                }
                case SCALE -> scale = decimal(console, "Pixel scale (raw value × scale + offset)", scale);
                case OFFSET -> offset = decimal(console, "Pixel offset", offset);
                case LABELS -> {
                    if (labels != null) {
                        String action = TuiScreens.choose(console, "Class labels", List.of("Choose a labels file", "Clear labels"), value -> value);
                        if (action == null) continue;
                        if (action.equals("Clear labels")) { labels = null; continue; }
                    }
                    Path value = TuiFiles.choose(console, labels == null ? "" : labels.toString(), false);
                    if (value != null) labels = value;
                }
                case CAPTURE -> {
                    try { capture(console, opened, device, new CameraPrediction(inputs, layout, scale, offset), camera, labels); }
                    catch (IOException | IllegalArgumentException | IllegalStateException failure) {
                        TuiScreens.text(console, "CAMERA / Check setup", List.of(TuiView.diagnostic(failure)));
                    }
                }
            }
        }
    }

    private static CameraPrediction.Layout defaultLayout(List<TensorDescriptor> inputs) {
        if (inputs.size() == 1 && inputs.getFirst().shape().isFullyStatic() && inputs.getFirst().shape().rank() == 4) {
            long[] shape = inputs.getFirst().shape().toLongArray();
            if (shape[1] != 1 && shape[1] != 3 && (shape[3] == 1 || shape[3] == 3)) return CameraPrediction.Layout.HWC;
        }
        return CameraPrediction.Layout.CHW;
    }

    private static double decimal(TuiConsole console, String title, double current) throws IOException {
        Double value = TuiScreens.prompt(console, title, Double.toString(current), text -> {
            double parsed = Double.parseDouble(text.strip());
            if (!Double.isFinite(parsed)) throw new IllegalArgumentException("Enter a finite number.");
            return parsed;
        });
        return value == null ? current : value;
    }

    private static void capture(TuiConsole console, ArtifactInspection.Opened opened, InteractiveInference.Device device,
                                CameraPrediction camera, int index, Path labels) throws IOException {
        var result = InteractiveInference.run(console, "PREDICT / Capture camera and predict", (cancelled, progress) -> {
            List<String> classNames = List.of();
            if (labels != null) {
                if (Files.size(labels) > 1_048_576) throw new IOException("Use a UTF-8 labels file up to 1 MiB.");
                classNames = Files.readAllLines(labels, StandardCharsets.UTF_8);
            }
            var names = classNames;
            progress.accept("Capturing one frame from video device " + index);
            var frame = CameraFrame.capture(index, cancelled);
            var value = camera.input(frame);
            return InteractiveInference.infer(opened, device, value, camera.batch(), "studio.camera.v1",
                    cancelled, progress, session -> {
                        progress.accept("Classifying the captured frame");
                        return new Capture(frame, value, camera.result(session.run(List.of(value)), names));
                    });
        });
        if (result == null) return;
        var content = new InspectorContent.Builder().section("Actions",
                List.of(new InspectorContent.Action("save-images", "Save captured images...")));
        result.scores().sections().forEach(section -> content.section(section.title(), section.items()));
        TuiScreens.structured(console, "PREDICT / Camera result", content.build(), action -> {
            if (action.equals("save-images")) {
                try { saveImages(console, opened.options().modelOrRun(), camera, result); }
                catch (IOException | IllegalArgumentException failure) {
                    TuiScreens.text(console, "CAMERA / Could not save images", List.of(TuiView.diagnostic(failure)));
                }
            }
        });
    }

    private static void saveImages(TuiConsole console, Path artifact, CameraPrediction camera, Capture result) throws IOException {
        var project = Experiment.find(artifact);
        var folder = project == null ? artifact.toAbsolutePath().getParent() : project.root().resolve("predict");
        var suggested = folder.resolve("camera-" + Instant.now().toString().replace(':', '-'));
        var destination = TuiScreens.prompt(console, "New directory for captured images (F2 browses)", suggested.toString(), true);
        if (destination == null || destination.isBlank()) return;
        var directory = Path.of(destination).toAbsolutePath().normalize();
        TuiScreens.commit(console, "Save captured images", () -> {
            camera.saveImages(directory, result.frame(), result.modelInput());
            return directory;
        });
        TuiScreens.text(console, "CAMERA / Saved images",
                List.of(directory.resolve("camera.png").toString(), directory.resolve("model-input.png").toString()));
    }
}
