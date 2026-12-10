package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.extensions.workbench.help.HelpTopic;
import java.util.function.Function;
import java.util.stream.Collectors;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class WorkflowHelpTest {
    @Test void everyBlockHasOneReferenceWithItsDeclaredPortsAndParameters() {
        var topics = WorkflowHelp.topics().stream().collect(Collectors.toMap(HelpTopic::id, Function.identity()));
        assertEquals(WorkflowCatalog.values().length, topics.size());
        for (var kind : WorkflowCatalog.values()) {
            var topic = topics.get(kind.id);
            assertEquals(kind.label, topic.title());
            var sections = topic.sections().stream().collect(Collectors.toMap(HelpTopic.Section::heading, HelpTopic.Section::body));
            for (var input : kind.inputs) assertTrue(sections.get("Inputs").contains(input.name() + " (" + input.id() + ")"));
            for (var output : kind.outputs) assertTrue(sections.get("Outputs").contains(output.name() + " (" + output.id() + ")"));
            for (var parameter : kind.parameters) {
                var settings = sections.get("Parameters");
                assertTrue(settings.contains(parameter.label() + " (" + parameter.id() + ")"));
                for (var choice : parameter.choices()) assertTrue(settings.contains(choice.label()));
            }
        }
        var batch = topics.get(WorkflowCatalog.DATASET_BATCH.id).sections();
        assertTrue(batch.stream().anyMatch(s -> s.body().contains("Targets (targets) — Tensor · optional")));
        assertTrue(batch.stream().anyMatch(s -> s.body().contains("Default: 16   ·   Integer ≥ 1, up to 1024")));
        var fir = topics.get(WorkflowCatalog.FIR.id).sections();
        assertTrue(fir.stream().anyMatch(s -> s.body().contains("Default: Low-pass")));
    }
}
