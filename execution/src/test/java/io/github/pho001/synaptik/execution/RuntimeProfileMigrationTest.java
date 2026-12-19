package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RuntimeProfileMigrationTest {
    @Test void restoresV2BeforeElapsedTimingsButRejectsCorruptCandidates() {
        var model = Model.builder().input(DataType.FLOAT32, 1, 1).relu().build();
        var workload = new RuntimeOptimization.Workload(ModelPreparation.inference(model, model.initialState()),
                List.of(new TrainingBatch(List.of(HostValue.floats(Shape.of(1, 1), -1)), 1)), false, 1, "rows");
        var target = RuntimeConfiguration.cpu("xla");
        var settings = RuntimeOptimization.Settings.defaults();
        var saved = new TreeMap<>(RuntimeOptimization.restore(target, settings, workload, Map.of()).configuration());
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
        for (var bad : List.of(missingOrdinal, invalidTiming)) {
            assertTrue(RuntimeOptimization.savedProfile(bad).isEmpty());
            assertEquals(target, RuntimeOptimization.savedSelection(bad).orElseThrow());
            assertThrows(IllegalArgumentException.class, () -> RuntimeOptimization.restore(target, settings, workload, bad));
        }
    }

    @Test void upgradesImportedV2IdentityOnlyIfTheProgramAndTheWholeOldWorkloadMatch() throws Exception {
        var old = Model.builder().input(DataType.FLOAT32, 1, 1).relu().build();
        var current = Model.builder().input(DataType.FLOAT32, 1, 1).tanh().build();
        // Two distinct computation identities stand in for the two encodings of one imported
        // program. The exact old V21 encoding has its own genuine-file regression.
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

        var imported = new TreeMap<>(saved.configuration());
        imported.put("optimization.migration.legacy-program", Artifacts.programFingerprint(oldWorkload.model().program()));
        imported.put("optimization.migration.current-program", Artifacts.programFingerprint(target.program()));
        var restored = RuntimeOptimization.restore(requested, settings, workload, imported);
        assertEquals(requested, restored.selected());
        assertEquals(saved.profile(), restored.profile());
        assertNotEquals(saved.configuration().get("optimization.fingerprint"), restored.configuration().get("optimization.fingerprint"));
        assertEquals(restored, RuntimeOptimization.restore(requested, settings, workload, restored.configuration()));
        assertFalse(restored.configuration().containsKey("optimization.migration.legacy-program"));
        assertFalse(restored.configuration().containsKey("optimization.migration.current-program"));

        var otherData = new RuntimeOptimization.Workload(target, batches, false, 1, "different rows");
        assertThrows(IllegalArgumentException.class, () -> RuntimeOptimization.restore(requested, settings, otherData, imported));
        imported.put("optimization.migration.current-program", imported.get("optimization.migration.legacy-program"));
        assertThrows(IllegalArgumentException.class, () -> RuntimeOptimization.restore(requested, settings, workload, imported));
    }
}
