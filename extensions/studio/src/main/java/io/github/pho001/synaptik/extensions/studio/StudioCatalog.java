package io.github.pho001.synaptik.extensions.studio;

import java.util.List;

/** Labels and contextual guidance for existing workflows, shared by home and task panels. */
final class StudioCatalog {
    static final List<TuiNavigation.Section> SECTIONS = List.of(TuiNavigation.Section.HOME, TuiNavigation.Section.MODEL,
            TuiNavigation.Section.DATA, TuiNavigation.Section.TRAINING,
            TuiNavigation.Section.PREDICT);
    private StudioCatalog() {}

    static String label(TuiNavigation.Section section) {
        return switch (section) {
            case HOME -> "Overview"; case MODEL -> "Model"; case DATA -> "Data";
            case TRAINING -> "Training"; case PREDICT -> "Predict";
        };
    }
    static String title(TuiNavigation.Task task) {
        return switch (task) {
            case INSPECT -> "Open model or saved run";
            case PREVIEW -> "Preview data";
            case TRAIN -> "Configure training";
            case CHECK -> "Check training setup";
            case RESUME -> "Restore saved run";
            case PREDICT -> "Run prediction";
        };
    }
    static String summary(TuiNavigation.Task task) {
        return switch (task) {
            case INSPECT -> "Browse structure, state tensors and captured graphs.";
            case PREVIEW -> "Inspect training or validation batches before a run.";
            case TRAIN -> "Choose a model, data and settings for a new training run.";
            case CHECK -> "Validate model and data compatibility before compilation.";
            case RESUME -> "Continue from a complete training checkpoint.";
            case PREDICT -> "Evaluate a saved model on input batches and save outputs.";
        };
    }
    static List<TuiNavigation.Task> tasks(TuiNavigation.Section section) {
        return TuiNavigation.Task.menu().stream().filter(task -> task.section() == section).toList();
    }
    static List<String> details(TuiNavigation.Task task) {
        return switch (task) {
            case INSPECT -> List.of("OPEN MODEL", "", "Choose a model artifact or a complete saved run.", "",
                    "Tabs", "Structure / network hierarchy", "I/O / inference signature", "State / named tensors", "Summary", "Graphs / captured regions and diagrams", "",
                    "State values are read on request. Opening a saved artifact does not start training.", "",
                    "F2 opens the file browser. Tab or 1-5 changes Model tabs. F6 focuses selection details. F4 opens artifact actions.");
            case PREVIEW -> List.of("PREVIEW DATA", "", "Choose fixed batches or a pipeline configuration.", "",
                    "Available previews", "Training data", "Validation data", "Tensor shapes and types", "Bounded sample values", "",
                    "A preview uses an independent source. It does not move the active training cursor.", "",
                    "Use a model or saved run to check the expected input contract.");
            case TRAIN -> List.of("NEW TRAINING RUN", "", "Choose a training-capable model and training data.", "",
                    "Configure", "Epochs and sampling", "Validation source", "Checkpoint destinations", "Available run policies", "",
                    "The model contains its training graph and optimizer. These are preserved when opening it.", "",
                    "Review the setup first. Enter confirms compilation and start after preflight.", "",
                    "During training", "Pause or continue", "Stop at a safe boundary", "Save a model file or training snapshot");
            case CHECK -> List.of("CHECK SETUP", "", "Validate training inputs before starting a native runtime.", "",
                    "Checks", "Model or saved run", "Training source", "Validation source", "Input signatures", "Resume compatibility", "",
                    "This workflow reports setup problems without starting training.");
            case RESUME -> List.of("RESUME TRAINING SNAPSHOT", "", "Choose a training snapshot (.synmodel); its saved source configuration is restored automatically.", "",
                    "Restored state", "Model parameters", "Optimizer state", "Random state", "Sampler position", "Training progress", "Saved run policies", "Training/validation paths and pipeline properties", "Runtime and export destinations", "",
                    "Options → Target epochs can increase the saved total; optimizer and sampler are restored. This differs from continuing a paused session.", "",
                    "Review the restored setup before confirming start.");
            case PREDICT -> List.of("RUN PREDICTION", "", "Choose a saved model, input batches and an output destination.", "",
                    "Input batches must match the model's inference signature.", "",
                    "Prediction writes output batches without modifying the input model.");
        };
    }
    static List<org.jline.utils.AttributedString> navigation(TuiNavigation.Section selected, int width) {
        return SECTIONS.stream().map(section -> {
            var role = switch (section) {
                case MODEL -> TuiTheme.Role.MODEL_FILE;
                case DATA -> TuiTheme.Role.TRAINING_DATA;
                default -> TuiTheme.Role.TEXT;
            };
            var style = section != selected ? TuiTheme.style(role) : role == TuiTheme.Role.TEXT
                    ? TuiTheme.style(TuiTheme.Role.SELECTED) : TuiTheme.selected(role);
            return StudioView.styled((section == selected ? " > " : "   ") + label(section), width, style);
        }).toList();
    }
    static int navigationOffset(TuiNavigation.Section selected, int height) {
        return Math.max(0, SECTIONS.indexOf(selected) - Math.max(1, height) + 1);
    }
}
