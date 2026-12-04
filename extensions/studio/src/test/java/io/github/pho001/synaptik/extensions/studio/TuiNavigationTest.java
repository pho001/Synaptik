package io.github.pho001.synaptik.extensions.studio;

import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class TuiNavigationTest {
    @Test void existingMenuOrderAndNumberKeysReachEveryStudioDestination() {
        var home = new StudioHome();
        assertEquals(List.of("train", "resume", "predict", "inspect", "preview", "check"),
                TuiNavigation.Task.menu().stream().map(TuiNavigation.Task::command).toList());
        var sections = List.of(TuiNavigation.Section.TRAINING, TuiNavigation.Section.TRAINING,
                TuiNavigation.Section.PREDICT, TuiNavigation.Section.MODEL,
                TuiNavigation.Section.DATA, TuiNavigation.Section.TRAINING);
        for (int i = 0; i < sections.size(); i++) {
            var selection = home.handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, '1' + i), 100, 24);
            assertEquals(TuiNavigation.Task.menu().get(i), selection.task());
            assertFalse(selection.report());
            assertEquals(sections.get(i), home.section());
        }
    }

    @Test void nestedConfigurationFailureRestoresTheCallingInspectorAndThenTheMenu() {
        var navigation = new TuiNavigation();
        var root = navigation.current();
        try (var inspector = navigation.enter(TuiNavigation.Task.INSPECT, TuiNavigation.Stage.CONTENT)) {
            assertSame(inspector.location(), navigation.current());
            assertThrows(IllegalArgumentException.class, () -> {
                try (var form = navigation.enter(TuiNavigation.Task.TRAIN, TuiNavigation.Stage.CONFIGURATION)) {
                    assertSame(form.location(), navigation.current());
                    assertEquals(TuiNavigation.Section.TRAINING, navigation.current().section());
                    throw new IllegalArgumentException("invalid form");
                }
            });
            assertSame(inspector.location(), navigation.current());
            assertEquals(TuiNavigation.Section.MODEL, navigation.current().section());
        }
        assertSame(root, navigation.current());
    }

    @Test void leavingLiveDataPreviewRestoresTheActiveTrainingLocation() {
        var navigation = new TuiNavigation();
        try (var training = navigation.enter(TuiNavigation.Task.TRAIN, TuiNavigation.Stage.CONTENT)) {
            try (var data = navigation.enter(TuiNavigation.Task.PREVIEW, TuiNavigation.Stage.CONTENT)) {
                assertEquals(TuiNavigation.Section.DATA, data.location().section());
                assertThrows(IllegalStateException.class, training::close);
            }
            assertSame(training.location(), navigation.current());
        }
        assertEquals(TuiNavigation.Stage.MENU, navigation.current().stage());
    }
}
