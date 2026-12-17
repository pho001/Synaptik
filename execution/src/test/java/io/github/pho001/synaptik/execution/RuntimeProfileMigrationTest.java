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

class RuntimeProfileMigrationTest {
    @Test void upgradesImportedV2IdentityOnlyIfTheProgramAndTheWholeOldWorkloadMatch() {
        var old = Model.builder().input(DataType.FLOAT32, 1, 1).relu().build();
        var current = Model.builder().input(DataType.FLOAT32, 1, 1).tanh().build();
        // Two distinct computation identities stand in for the two encodings of one imported
        // program. The exact old V21 encoding has its own genuine-file regression.
        var batches = List.of(new TrainingBatch(List.of(HostValue.floats(Shape.of(1, 1), -1)), 1));
        var requested = RuntimeConfiguration.cpu("xla");
        var settings = RuntimeOptimization.Settings.defaults();
        var oldWorkload = new RuntimeOptimization.Workload(ModelPreparation.inference(old, old.initialState()), batches, false, 1, "rows");
        var target = ModelPreparation.inference(current, current.initialState());
        var workload = new RuntimeOptimization.Workload(target, batches, false, 1, "rows");
        var saved = RuntimeOptimization.restore(requested, settings, oldWorkload, Map.of());
        assertThrows(IllegalArgumentException.class, () -> RuntimeOptimization.restore(requested, settings, workload, saved.configuration()));

        var imported = new TreeMap<>(saved.configuration());
        imported.put("optimization.migration.legacy-program", Artifacts.programFingerprint(oldWorkload.model().program()));
        imported.put("optimization.migration.current-program", Artifacts.programFingerprint(target.program()));
        var restored = RuntimeOptimization.restore(requested, settings, workload, imported);
        assertEquals(saved.selected(), restored.selected());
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
