package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.runtime.Runtimes;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ConfigurationEditorTest {
    @Test void compilerChoiceIsReachableInEveryExecutionFormAndListsPublicApiProviders() {
        for (String command : List.of("train", "resume", "predict")) {
            var form = new TuiForm(command);
            var editor = new ConfigurationEditor(form);
            focus(editor, ConfigurationEditor.Section.RUNTIME, "runtime");
            assertEquals("Device", ConfigurationEditor.Section.RUNTIME.label);
            String details = String.join("\n", editor.details().lines());
            assertTrue(details.contains("Available compilers"));
            for (var provider : Runtimes.catalog())
                assertTrue(details.contains(provider.id().toUpperCase(java.util.Locale.ROOT)));
            editor.handle(character(' '), 8);
            assertEquals("iree", form.fieldValue("runtime"));
            assertFalse(editor.fields().contains("allocator"));
            var frame = editor.frame(70, 24, "");
            assertTrue(frame.lines().stream().anyMatch(line -> line.toString().contains("IREE")));
            assertTrue(frame.lines().stream().anyMatch(line -> line.toString().contains("Device type")));
            assertTrue(frame.lines().stream().noneMatch(line -> line.toString().contains("Target epochs")));
        }
    }

    @Test void incompletePluginSettingsAreReportedOnTheCompilerFieldWithoutBlockingOtherSettings() {
        String libraryKey = "synaptik.xla.metaljax.library";
        String digestKey = "synaptik.xla.metaljax.sha256";
        String previousLibrary = System.setProperty(libraryKey, "missing-plugin.dylib");
        String previousDigest = System.clearProperty(digestKey);
        try {
            var form = new TuiForm("train");
            var editor = new ConfigurationEditor(form);
            focus(editor, ConfigurationEditor.Section.OPTIONS, "epochs");
            assertFalse(String.join("\n", editor.details().lines()).contains("Cannot read compiler catalog"));
            focus(editor, ConfigurationEditor.Section.RUNTIME, "runtime");
            var details = String.join("\n", editor.details().lines());
            assertTrue(details.contains("Cannot read compiler catalog"), details);
            assertTrue(details.contains(libraryKey) && details.contains(digestKey), details);
            editor.handle(character(' '), 8);
            assertEquals("auto", form.fieldValue("runtime"));
        } finally {
            if (previousLibrary == null) System.clearProperty(libraryKey);
            else System.setProperty(libraryKey, previousLibrary);
            if (previousDigest != null) System.setProperty(digestKey, previousDigest);
        }
    }

    @Test void primaryTrainingActionStaysVisibleOnEveryTabAndCommittingEpochsSelectsIt() {
        var buttons = new java.util.LinkedHashMap<String, String>();
        buttons.put("$actionData", "Edit shared data"); buttons.put("$actionCheck", "Check plan");
        buttons.put("$submit", "Resume training"); buttons.put("$actionProgress", "Open training progress");
        var editor = new ConfigurationEditor(new TuiForm("resume", CliOptions.parse("resume", "--run", "checkpoint", "--epochs", "6")),
                "TRAINING / Continue from checkpoint", List.of(ConfigurationEditor.Section.OPTIONS,
                ConfigurationEditor.Section.OUTPUTS, ConfigurationEditor.Section.RUNTIME), buttons).primaryAction("$submit");
        assertEquals("epochs", editor.selectedName());
        editor.selectedValue("9"); editor.nextField();
        assertEquals("$submit", editor.buttonAction()); assertTrue(editor.button());
        assertTrue(editor.frame(42, 12, "").lines().get(3).toString().contains("> [ Resume training ]"));
        assertEquals("9", editor.form().fieldValue("epochs"));
        for (var section : editor.sections()) {
            editor.select(section);
            for (int step = 0; step < 20; step++) {
                editor.handle(key(TuiConsole.Kind.DOWN), 4);
                if (editor.selectedName().equals("$section/Actions")) editor.nextField();
                for (int columns : new int[] {24, 42, 100}) {
                    var frame = editor.frame(columns, 12, "");
                    assertEquals(1, frame.lines().stream().filter(line -> line.toString().contains("[ Resume training ]")).count());
                    assertTrue(frame.lines().stream().allMatch(line -> line.columnLength() <= columns - 1));
                    var cursor = editor.cursor(columns, 12);
                    if (cursor != null) assertTrue(cursor.row() >= 4 && cursor.row() < 10);
                }
            }
        }
    }

    @Test void switchingSourceKindsRetainsPathDraftsAndDoesNotLeakSamplerOverrides() {
        var options = CliOptions.parse("train", "--model", "model", "--data", "batches", "--epochs", "3", "--seed", "42", "--shuffle");
        var editor = new ConfigurationEditor(new TuiForm("train", options));
        focus(editor, ConfigurationEditor.Section.DATA, "$source");
        editor.handle(character(' '), 8);
        focus(editor, ConfigurationEditor.Section.DATA, "pipeline");
        editor.selectedValue("pipeline.properties");
        var pipeline = editor.options();
        assertEquals(Path.of("pipeline.properties"), pipeline.pipeline());
        assertNull(pipeline.data()); assertEquals(0, pipeline.seed()); assertFalse(pipeline.shuffle());
        focus(editor, ConfigurationEditor.Section.DATA, "$source");
        editor.handle(character(' '), 8);
        var fixed = editor.options();
        assertEquals(Path.of("batches"), fixed.data());
        assertNull(fixed.pipeline()); assertEquals(42, fixed.seed()); assertTrue(fixed.shuffle());
        editor.handle(character(' '), 8);
        assertEquals(Path.of("pipeline.properties"), editor.options().pipeline());
    }

    @Test void selectedEmptyPipelineCannotSilentlyFallBackToAPreviousBatchFile() {
        var editor = train();
        focus(editor, ConfigurationEditor.Section.DATA, "$source"); editor.handle(character(' '), 8);
        editor.failure(assertThrows(IllegalArgumentException.class, editor::options));
        assertEquals("pipeline", editor.errorField());
        assertEquals("pipeline", editor.selectedName());
        assertTrue(editor.error().contains("Choose pipeline file"));
        editor.selectedValue("reader.properties");
        assertEquals("", editor.error());
        assertEquals(Path.of("reader.properties"), editor.options().pipeline());
    }

    @Test void dataAndTrainingPlanShareSourceKindsAndDrafts() {
        var options = CliOptions.parse("train", "--model", "model", "--data", "batches",
                "--validation-data", "validation", "--epochs", "1");
        var form = new TuiForm("train", options);
        var data = new ConfigurationEditor(form, "Data", List.of(ConfigurationEditor.Section.DATA), Map.of());
        var plan = new ConfigurationEditor(form, "Plan", List.of(ConfigurationEditor.Section.OPTIONS), Map.of());
        assertEquals(options.data(), plan.options().data());
        assertEquals(options.validationData(), plan.options().validationData());

        focus(data, ConfigurationEditor.Section.DATA, "$source");
        data.handle(character(' '), 8);
        assertThrows(IllegalArgumentException.class, plan::options);
        focus(data, ConfigurationEditor.Section.DATA, "pipeline");
        data.selectedValue("training.properties");
        focus(data, ConfigurationEditor.Section.DATA, "$validation");
        data.handle(key(TuiConsole.Kind.LEFT), 8);

        assertEquals(Path.of("training.properties"), plan.options().pipeline());
        assertNull(plan.options().data());
        assertNull(plan.options().validationData());
        data.handle(character(' '), 8);
        focus(data, ConfigurationEditor.Section.DATA, "$source");
        data.handle(character(' '), 8);
        assertEquals(options.data(), plan.options().data());
        assertEquals(options.validationData(), plan.options().validationData());
    }

    @Test void disablingValidationKeepsItsDraftAndResumeNeverEmitsEpochOrSamplerOverrides() {
        var form = new TuiForm("train", CliOptions.parse("train", "--model", "model", "--data", "data", "--epochs", "3", "--validation-data", "validation"));
        var editor = new ConfigurationEditor(form);
        focus(editor, ConfigurationEditor.Section.DATA, "$validation");
        editor.handle(key(TuiConsole.Kind.LEFT), 8);
        assertNull(editor.options().validationData());
        editor.handle(character(' '), 8);
        assertEquals(Path.of("validation"), editor.options().validationData());
        var check = new ConfigurationEditor(new TuiForm("check", CliOptions.parse("check", "--model", "model", "--data", "data", "--epochs", "7", "--seed", "3", "--shuffle")));
        focus(check, ConfigurationEditor.Section.MODEL, "$artifact"); check.handle(character(' '), 8);
        focus(check, ConfigurationEditor.Section.MODEL, "run"); check.selectedValue("saved.run");
        check.select(ConfigurationEditor.Section.OPTIONS);
        assertEquals("$restored", check.selectedName());
        var resumed = check.options();
        assertEquals(Path.of("saved.run"), resumed.run());
        assertNull(resumed.model()); assertEquals(1, resumed.epochs()); assertEquals(0, resumed.seed()); assertFalse(resumed.shuffle());
    }

    @Test void runtimeDependenciesAndPolicyValuesSurviveRoundTripsWithoutIgnoredFlags() {
        var options = CliOptions.parse("train", "--model", "model", "--data", "data", "--epochs", "2", "--validation-data", "valid",
                "--runtime", "xla", "--backend", "cpu",
                "--monitor", "accuracy", "--monitor-mode", "max", "--min-delta", ".01", "--patience", "3",
                "--plateau", "loss", "--plateau-factor", ".7", "--plateau-patience", "4", "--plateau-min-rate", ".0001");
        var editor = new ConfigurationEditor(new TuiForm("train", options));
        assertEquals(options.monitor(), editor.options().monitor());
        assertEquals(options.plateau(), editor.options().plateau());
        focus(editor, ConfigurationEditor.Section.RUNTIME, "backend"); editor.handle(character(' '), 8);
        focus(editor, ConfigurationEditor.Section.RUNTIME, "allocator"); editor.handle(character(' '), 8);
        focus(editor, ConfigurationEditor.Section.RUNTIME, "memory-fraction"); editor.selectedValue("0.5");
        focus(editor, ConfigurationEditor.Section.RUNTIME, "preallocate"); editor.handle(character(' '), 8);
        var metal = editor.options().runtimeOptions();
        assertEquals("gpu", metal.deviceType());
        assertEquals("bfc", metal.options().get("allocator"));
        assertEquals("0.5", metal.options().get("memory-fraction"));
        assertEquals("true", metal.options().get("preallocate"));
        focus(editor, ConfigurationEditor.Section.RUNTIME, "backend"); editor.handle(character(' '), 8);
        var cpu = editor.options().runtimeOptions();
        assertEquals("auto", cpu.deviceType());
        assertTrue(cpu.options().isEmpty());
        editor.handle(character(' '), 8); editor.handle(character(' '), 8);
        assertEquals("0.5", editor.options().runtimeOptions().options().get("memory-fraction"));
    }

    @Test void validationPreviewUsesItsOwnSourceAndNeverChangesTrainingSettings() {
        var editor = new ConfigurationEditor(new TuiForm("train", CliOptions.parse("train", "--model", "model", "--data", "train", "--epochs", "2",
                "--seed", "5", "--shuffle", "--validation-pipeline", "valid.properties")));
        focus(editor, ConfigurationEditor.Section.DATA, "validation-pipeline");
        var preview = editor.previewOptions();
        assertEquals(Path.of("valid.properties"), preview.pipeline());
        assertTrue(preview.validationPreview()); assertEquals(0, preview.seed()); assertFalse(preview.shuffle());
        assertEquals(Path.of("train"), editor.options().data());
        assertEquals(5, editor.options().seed()); assertTrue(editor.options().shuffle());
    }

    @Test void aCliValidationFailureFocusesItsSectionAndKeepsAllEditedValues() {
        var editor = train();
        focus(editor, ConfigurationEditor.Section.OPTIONS, "epochs"); editor.selectedValue("0");
        editor.select(ConfigurationEditor.Section.MODEL);
        editor.failure(assertThrows(IllegalArgumentException.class, editor::options));
        assertEquals(ConfigurationEditor.Section.OPTIONS, editor.section());
        assertEquals("epochs", editor.selectedName()); assertEquals("0", editor.selectedValue());
        assertEquals("model", editor.form().fieldValue("model"));
        editor.selectedValue("4"); assertEquals(4, editor.options().epochs());
    }

    @Test void everySectionFitsTinyAndWideViewportsAndKeepsTheFocusedFieldVisible() {
        for (String command : List.of("train", "resume", "predict", "inspect", "preview", "check")) {
            var editor = new ConfigurationEditor(new TuiForm(command));
            for (var section : editor.sections()) {
                editor.select(section);
                for (int i = 0; i < editor.fields().size() - 1; i++) editor.handle(key(TuiConsole.Kind.DOWN), 2);
                for (int columns : new int[]{0, 1, 2, 10, 35, 80, 160}) for (int rows : new int[]{0, 1, 2, 4, 6, 12, 30}) {
                    var frame = editor.frame(columns, rows, "Ready\033[2J");
                    assertEquals(rows, frame.lines().size());
                    for (var line : frame.lines()) {
                        assertTrue(line.columnLength() <= Math.max(0, columns - 1), command + " " + section + " " + columns + "x" + rows);
                        assertFalse(line.toString().contains("\033"));
                    }
                    var cursor = editor.cursor(columns, rows);
                    if (cursor != null) {
                        assertTrue(cursor.row() >= 3 && cursor.row() < rows - 2);
                        assertTrue(cursor.column() >= 0 && cursor.column() < columns - 1);
                    }
                }
            }
        }
    }
    private static ConfigurationEditor train() { return new ConfigurationEditor(new TuiForm("train", CliOptions.parse("train", "--model", "model", "--data", "data", "--epochs", "1"))); }
    private static void focus(ConfigurationEditor editor, ConfigurationEditor.Section section, String name) {
        editor.select(section);
        assertTrue(editor.fields().contains(name), () -> "Missing " + name + " in " + editor.fields());
        for (int i = 0; i < 40 && !editor.selectedName().equals(name); i++) editor.handle(key(TuiConsole.Kind.DOWN), 8);
        assertEquals(name, editor.selectedName());
    }
    private static TuiConsole.Key key(TuiConsole.Kind kind) { return new TuiConsole.Key(kind, 0); }
    private static TuiConsole.Key character(char value) { return new TuiConsole.Key(TuiConsole.Kind.CHARACTER, value); }
}
