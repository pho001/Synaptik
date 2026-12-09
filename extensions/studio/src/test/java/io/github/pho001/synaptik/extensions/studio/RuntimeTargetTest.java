package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class RuntimeTargetTest {
    @Test void providerSelectionIsOpenAndProviderOptionsAreExplicitlyScoped() {
        for (String provider : List.of("xla", "iree", "installed-provider")) {
            var target = parse("train", List.of("--runtime", provider, "--backend", "metal")).runtimeOptions();
            assertEquals(provider, target.provider());
            assertEquals("metal", target.deviceType());
            assertTrue(target.options().isEmpty());
        }
        for (String command : List.of("train", "predict", "resume")) {
            var implicit = parse(command, List.of());
            assertEquals(new RuntimeConfiguration("auto", "auto", 0, java.util.Map.of()), implicit.runtimeOptions());
            assertFalse(implicit.runtimeExplicit(), "omitting target flags must not override a saved target");
        }
        assertEquals(RuntimeConfiguration.cpu("auto"), parse("train", List.of("--backend", "cpu")).runtimeOptions());
        assertEquals("auto", parse("predict", List.of("--runtime", "iree")).runtimeOptions().deviceType());
        for (String provider : List.of("iree", "installed-provider")) {
            for (List<String> settings : List.of(List.of("--allocator", "platform"),
                    List.of("--allocator", "bfc", "--memory-fraction", "0.5"), List.of("--preallocate"))) {
                var flags = new ArrayList<>(List.of("--runtime", provider, "--backend", "metal"));
                flags.addAll(settings);
                assertThrows(IllegalArgumentException.class, () -> parse("train", flags));
            }
        }
    }

    @Test void switchingProviderKeepsXlaDraftsButDoesNotSendThemToIree() {
        var form = new TuiForm("train", parse("train", List.of("--backend", "metal",
                "--allocator", "bfc", "--memory-fraction", "0.5", "--preallocate")));
        form.value("runtime", "iree");
        assertFalse(form.visibleNames().contains("allocator"));
        assertEquals("iree", form.options().runtimeOptions().provider());
        assertTrue(form.options().runtimeOptions().options().isEmpty());
        form.value("runtime", "xla");
        assertEquals("bfc", form.options().runtimeOptions().options().get("allocator"));
        assertEquals("0.5", form.options().runtimeOptions().options().get("memory-fraction"));
        assertEquals("true", form.options().runtimeOptions().options().get("preallocate"));
    }

    @Test void formUsesInstalledProviderIdsWithoutOpeningADevice() {
        var choices = io.github.pho001.synaptik.runtime.Runtimes.providers();
        assertTrue(choices.containsAll(List.of("xla", "iree")));
        var form = new TuiForm("train", parse("train", List.of()));
        form.focus("runtime");
        space(form);
        assertEquals(TuiForm.choices("runtime").get(1), form.selectedValue());
    }

    @Test void formPreservesSavedCpuOrdinalsAndPluginSettingsThroughColdNavigation() {
        var cpu = io.github.pho001.synaptik.runtime.RuntimeConfiguration.cpu("xla")
                .option("cpu-device-count", "3").device(2);
        var form = new TuiForm("train", parse("train", List.of()).withRuntimeOptions(cpu));
        assertEquals(cpu, form.options().runtimeOptions());
        var plugin = new io.github.pho001.synaptik.runtime.RuntimeConfiguration("xla", "plugin", 2,
                java.util.Map.of("library", "/tmp/plugin.dylib", "sha256", "a".repeat(64)));
        var inspect = new TuiForm("inspect", form.options().withRuntimeOptions(plugin));
        var reopened = new TuiForm("train", inspect.options());
        reopened.value("data", "dataset");
        assertEquals(plugin, reopened.options().runtimeOptions());
    }

    @Test void metalPluginSelectionSurvivesNavigationWithoutInjectingGraftAllocatorOptions() {
        var target = RuntimeConfiguration.metal("xla")
                .option("library", "/tmp/metaljax.dylib").option("sha256", "a".repeat(64));
        assertThrows(IllegalArgumentException.class,
                () -> CliOptions.validateRuntime(target.option("allocator", "bfc")));
        var form = new TuiForm("train", parse("train", List.of()).withRuntimeOptions(target));
        assertFalse(form.visibleNames().contains("allocator"));
        assertEquals(target, form.options().runtimeOptions());
    }

    @Test void runtimeFlagsRejectIgnoredOrIncompatibleSettingsAtAdmission() {
        for (String command : List.of("train", "resume", "predict")) {
            for (List<String> flags : List.of(
                    List.of("--backend", "plugin"),
                    List.of("--allocator", "platform"),
                    List.of("--memory-fraction", "1"),
                    List.of("--preallocate"),
                    List.of("--backend", "metal", "--allocator", "unknown"),
                    List.of("--backend", "metal", "--memory-fraction", "1"),
                    List.of("--backend", "metal", "--preallocate"),
                    List.of("--device", "-1"),
                    List.of("--device", "2147483648"),
                    List.of("--device", "0.5"))) {
                assertThrows(IllegalArgumentException.class, () -> parse(command, flags), command + " " + flags);
            }
            for (String fraction : List.of("0", "-0.1", "1.01", "NaN", "Infinity", "1e-300", "bad")) {
                assertThrows(IllegalArgumentException.class, () -> parse(command,
                        List.of("--backend", "metal", "--allocator", "bfc", "--memory-fraction", fraction)),
                        command + " fraction=" + fraction);
            }
        }
        for (String command : List.of("inspect", "preview", "check")) {
            for (List<String> flags : List.of(List.of("--runtime", "iree"), List.of("--backend", "metal"), List.of("--device", "0"),
                    List.of("--allocator", "platform"), List.of("--memory-fraction", "1"), List.of("--preallocate"))) {
                assertThrows(IllegalArgumentException.class, () -> parse(command, flags), command + " " + flags);
            }
        }
    }

    @Test void conditionalFormControlsKeepBfcValuesAcrossTargetChangesAndColdArtifactNavigation() {
        var form = new TuiForm("train", parse("train", List.of("--runtime", "xla", "--backend", "cpu")));
        form.focus("backend");
        space(form);
        form.focus("allocator");
        assertEquals("allocator", form.selectedName());
        space(form);
        form.focus("memory-fraction");
        form.selectedValue("0.375");
        form.focus("preallocate");
        space(form);
        form.focus("allocator");
        space(form);
        form.focus("memory-fraction");
        assertEquals("allocator", form.selectedName(), "PLATFORM hides BFC-only controls");
        assertFalse(form.options().runtimeOptions().options().containsKey("allocator"),
                "The displayed default must not constrain Metal autotuning to Graft");
        space(form);
        form.focus("backend");
        space(form);
        form.focus("allocator");
        assertEquals("backend", form.selectedName(), "CPU hides Metal-only controls");
        assertEquals("auto", form.options().runtimeOptions().deviceType());
        space(form); space(form);
        var inspect = new TuiForm("inspect", form.options());
        inspect.value("model", "another-model");
        var rebuilt = new TuiForm("train", inspect.options());
        rebuilt.value("data", "another-dataset");
        var target = rebuilt.options().runtimeOptions();
        assertEquals("gpu", target.deviceType());
        assertEquals("bfc", target.options().get("allocator"));
        assertEquals("0.375", target.options().get("memory-fraction"));
        assertEquals("true", target.options().get("preallocate"));
        assertEquals(java.nio.file.Path.of("another-model"), rebuilt.options().model());
        assertEquals(java.nio.file.Path.of("another-dataset"), rebuilt.options().data());
        var resume = new TuiForm("resume", inspect.options());
        resume.value("run", "portable-checkpoint");
        resume.value("data", "resume-data");
        assertEquals("0.375", resume.options().runtimeOptions().options().get("memory-fraction"));
        var predict = new TuiForm("predict", inspect.options());
        predict.value("data", "inputs");
        predict.value("output", "predictions");
        assertEquals("true", predict.options().runtimeOptions().options().get("preallocate"));
    }

    private static void space(TuiForm form) {
        form.handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, ' '));
    }

    private static CliOptions parse(String command, List<String> flags) {
        var args = new ArrayList<String>();
        args.add(command);
        if (command.equals("resume")) args.addAll(List.of("--run", "checkpoint", "--data", "dataset"));
        else if (command.equals("preview")) args.addAll(List.of("--data", "dataset"));
        else {
            args.addAll(List.of("--model", "model"));
            if (!command.equals("inspect")) args.addAll(List.of("--data", "dataset"));
            if (command.equals("train")) args.addAll(List.of("--epochs", "2"));
            if (command.equals("predict")) args.addAll(List.of("--output", "predictions"));
        }
        args.addAll(flags);
        return CliOptions.parse(args.toArray(String[]::new));
    }
}
