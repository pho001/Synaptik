package io.github.pho001.synaptik.execution.profiling;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.RuntimeDescriptor;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.Set;
import java.util.TreeMap;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RuntimeProfileTest {
    @Test void restoresOptionalElapsedTimingsButRejectsCorruptCandidates() {
        var model = Model.builder().input(DataType.FLOAT32, 1, 1).relu().build();
        var workload = new RuntimeOptimization.Workload(ModelPreparation.inference(model, model.initialState()),
                List.of(new TrainingBatch(List.of(HostValue.floats(Shape.of(1, 1), -1)), 1)), false, 1, "rows");
        var target = RuntimeConfiguration.cpu("xla");
        var settings = RuntimeOptimization.Settings.defaults();
        var explicit = RuntimeOptimization.restore(target, settings, workload, settings.configuration());
        assertFalse(explicit.cached());
        assertTrue(explicit.profile().attempts().isEmpty());
        var saved = new TreeMap<>(explicit.configuration());
        saved.putAll(Map.of("optimization.candidate.count", "2",
                "optimization.candidate.0.target", "XLA / CPU / LLVM O3",
                "optimization.candidate.0.status", "Measured",
                "optimization.candidate.0.parameters", "{optimization-level=3}",
                "optimization.candidate.0.compile-ns", "25000",
                "optimization.candidate.0.median-ns", "3000",
                "optimization.candidate.1.target", "XLA / CPU / LLVM O2",
                "optimization.candidate.1.status", "Unavailable: UnsupportedOperationException: gradient operation is unsupported"));
        var restored = RuntimeOptimization.restore(target, settings, workload, saved);
        assertTrue(restored.cached());
        assertEquals(target, restored.selected());
        var attempts = restored.profile().attempts();
        assertEquals(List.of(RuntimeOptimization.Outcome.MEASURED, RuntimeOptimization.Outcome.UNAVAILABLE),
                attempts.stream().map(RuntimeOptimization.Attempt::outcome).toList());
        assertEquals(3000, attempts.getFirst().medianBatchNanos().orElseThrow());
        assertTrue(attempts.stream().allMatch(attempt -> attempt.elapsedNanos().isEmpty()));

        var missingOrdinal = new TreeMap<>(saved);
        missingOrdinal.put("optimization.candidate.9.target", missingOrdinal.remove("optimization.candidate.0.target"));
        var invalidTiming = new TreeMap<>(saved);
        invalidTiming.put("optimization.candidate.0.elapsed-ns", "unknown");
        var missingTarget = new TreeMap<>(saved);
        assertTrue(RuntimeOptimization.savedSelection(settings.configuration()).isEmpty());
        missingTarget.remove("optimization.selected.provider");
        assertThrows(IllegalArgumentException.class, () -> RuntimeOptimization.savedSelection(missingTarget));
        assertThrows(IllegalArgumentException.class, () -> RuntimeOptimization.restore(target, settings, workload, missingTarget));
        for (var bad : List.of(missingOrdinal, invalidTiming)) {
            assertTrue(RuntimeOptimization.savedProfile(bad).isEmpty());
            assertEquals(target, RuntimeOptimization.savedSelection(bad).orElseThrow());
            assertThrows(IllegalArgumentException.class, () -> RuntimeOptimization.restore(target, settings, workload, bad));
        }
    }

    @Test void numericalCheckAndPinnedBindingsFollowTheDeclaredDevicePolicy() {
        var reference = RuntimeConfiguration.cpu("demo");
        var lowering = Runtimes.catalog().getFirst().targets().getFirst().profiles().getFirst().target();
        var profiles = List.of(new RuntimeDescriptor.Profile("Base", Map.of(), lowering),
                new RuntimeDescriptor.Profile("Fast", Map.of("driver", "plugin", "digest", "a"), lowering));
        var device = new RuntimeDescriptor.Target("accelerator", "gpu", profiles,
                Set.of("driver", "digest"), Optional.of(reference));
        var catalog = List.of(new RuntimeDescriptor("demo", "1", List.of(device)));
        var request = new RuntimeConfiguration("demo", "accelerator", 0, Map.of());
        var settings = new RuntimeOptimization.Settings(RuntimeOptimization.Autotuning.ON, 30, false);
        var candidates = RuntimeOptimization.candidates(request, settings, catalog);
        assertEquals(2, candidates.size());
        assertTrue(candidates.stream().allMatch(item -> reference.equals(item.reference())));
        var pinned = request.option("driver", "private").option("digest", "b");
        var explicit = RuntimeOptimization.candidates(pinned, settings, catalog);
        assertEquals(1, explicit.size());
        assertEquals(pinned, explicit.getFirst().target());
        assertNull(explicit.getFirst().reference());

        var selected = candidates.getLast().target();
        var checked = measurement(settings, selected, "DEMO CPU parity");
        assertSame(checked, RuntimeOptimization.compatible(checked, request, candidates));
        assertNull(RuntimeOptimization.compatible(measurement(settings, selected, ""), request, candidates));
        assertNull(RuntimeOptimization.compatible(measurement(settings, request, "DEMO CPU parity"), request, candidates));
        assertNull(RuntimeOptimization.compatible(measurement(settings, selected.option("digest", "b"), "DEMO CPU parity"),
                request, candidates));
    }

    private static RuntimeOptimization.Result measurement(RuntimeOptimization.Settings settings,
                                                           RuntimeConfiguration selected, String verification) {
        var attempt = new RuntimeOptimization.Attempt("DEMO / ACCELERATOR / Fast", RuntimeOptimization.Outcome.MEASURED,
                OptionalLong.of(30), OptionalLong.of(5), OptionalLong.empty(), "{digest=a, driver=plugin}", verification);
        var profile = new RuntimeOptimization.Profile("demo", "accelerator", settings, selected, "Device", "Fast",
                30, OptionalLong.of(5), List.of(attempt));
        return new RuntimeOptimization.Result(profile, Map.of(), true);
    }

    @Test void automaticRequestCannotBeRestoredAsItsOwnDevice() throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 1, 1).relu().build();
        var workload = new RuntimeOptimization.Workload(ModelPreparation.inference(model, model.initialState()),
                List.of(new TrainingBatch(List.of(HostValue.floats(Shape.of(1, 1), -1)), 1)), false, 1, "rows");
        var automatic = RuntimeConfiguration.cpu("auto");
        var settings = RuntimeOptimization.Settings.defaults();
        var result = RuntimeOptimization.select(automatic, settings, workload, Map.of(), null, () -> false, message -> {});
        var damaged = new TreeMap<>(result.configuration());
        damaged.keySet().removeIf(key -> key.startsWith("optimization.selected.option."));
        damaged.put("optimization.selected.provider", "auto");
        damaged.put("optimization.selected.median-ns", "0");
        assertThrows(IllegalArgumentException.class, () -> RuntimeOptimization.restore(automatic, settings, workload, damaged));
    }

    @Test void onlyReusesTheCurrentProgramAndWorkload() throws Exception {
        var old = Model.builder().input(DataType.FLOAT32, 1, 1).relu().build();
        var current = Model.builder().input(DataType.FLOAT32, 1, 1).tanh().build();
        var batches = List.of(new TrainingBatch(List.of(HostValue.floats(Shape.of(1, 1), -1)), 1));
        var requested = RuntimeConfiguration.cpu("xla").option("optimization-level", "2");
        var settings = RuntimeOptimization.Settings.defaults();
        var oldWorkload = new RuntimeOptimization.Workload(ModelPreparation.inference(old, old.initialState()), batches, false, 1, "rows");
        var target = ModelPreparation.inference(current, current.initialState());
        var workload = new RuntimeOptimization.Workload(target, batches, false, 1, "rows");
        var saved = RuntimeOptimization.select(requested, settings, oldWorkload, Map.of(), null, () -> false,
                message -> { throw new AssertionError("An explicit target must not benchmark: " + message); });
        assertEquals(requested, saved.selected());
        assertThrows(IllegalArgumentException.class, () -> RuntimeOptimization.restore(requested, settings, workload, saved.configuration()));

        var wrongDevice = new TreeMap<>(saved.configuration());
        wrongDevice.put("optimization.selected.ordinal", "1");
        assertThrows(IllegalArgumentException.class, () -> RuntimeOptimization.restore(requested, settings, oldWorkload, wrongDevice));
        var fresh = RuntimeOptimization.select(requested, settings, oldWorkload, wrongDevice, null, () -> false,
                message -> { throw new AssertionError(message); });
        assertFalse(fresh.cached());
        assertEquals(requested, fresh.selected());

        var imported = new TreeMap<>(saved.configuration());
        imported.put("optimization.migration.legacy-program", Artifacts.programFingerprint(oldWorkload.model().program()));
        imported.put("optimization.migration.current-program", Artifacts.programFingerprint(target.program()));
        assertThrows(IllegalArgumentException.class, () -> RuntimeOptimization.restore(requested, settings, workload, imported));
        var selected = RuntimeOptimization.select(requested, settings, workload, imported, null, () -> false,
                message -> { throw new AssertionError(message); });
        assertFalse(selected.cached());
        var restored = RuntimeOptimization.restore(requested, settings, oldWorkload, saved.configuration());
        assertTrue(restored.cached());
        assertEquals(saved.profile(), restored.profile());
        var otherData = new RuntimeOptimization.Workload(oldWorkload.model(), batches, false, 1, "different rows");
        assertThrows(IllegalArgumentException.class, () -> RuntimeOptimization.restore(requested, settings, otherData, saved.configuration()));
        assertThrows(IllegalArgumentException.class, () -> RuntimeOptimization.restore(
                requested.option("optimization-level", "3"), settings, oldWorkload, saved.configuration()));
    }
}
