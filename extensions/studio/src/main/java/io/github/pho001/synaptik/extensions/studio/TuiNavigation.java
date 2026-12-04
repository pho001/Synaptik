package io.github.pho001.synaptik.extensions.studio;

import java.util.ArrayDeque;
import java.util.List;
import java.util.Objects;

/** UI-only command destinations and scoped locations; owns no file or numerical resources. */
final class TuiNavigation {
    enum Section { HOME, MODEL, DATA, TRAINING, PREDICT }
    enum Stage { MENU, CONFIGURATION, CONTENT }

    /** Existing commands and their destination in Studio; menu order remains unchanged. */
    enum Task {
        TRAIN("train", Section.TRAINING), RESUME("resume", Section.TRAINING),
        PREDICT("predict", Section.PREDICT), INSPECT("inspect", Section.MODEL),
        PREVIEW("preview", Section.DATA), CHECK("check", Section.TRAINING);

        private static final List<Task> MENU = List.of(values());
        private final String command;
        private final Section section;

        Task(String command, Section section) { this.command = command; this.section = section; }
        String command() { return command; }
        Section section() { return section; }
        static List<Task> menu() { return MENU; }
        static Task fromCommand(String command) {
            return MENU.stream().filter(task -> task.command.equals(command)).findFirst()
                    .orElseThrow(() -> new IllegalArgumentException("Unknown workflow: " + command));
        }
    }

    record Location(Stage stage, Task task) {
        Location {
            Objects.requireNonNull(stage, "stage");
            if ((stage == Stage.MENU) != (task == null))
                throw new IllegalArgumentException("Only the menu has no workflow");
        }
        Section section() { return task == null ? Section.HOME : task.section(); }
    }

    enum View { DEFAULT, PLAN, PROGRESS, RESULT }

    /** Nonlocal UI transition; never interpreted as a failed model/data operation. */
    static final class Jump extends Error {
        private static final long serialVersionUID = 1L;
        final Section section;
        final View view;
        final TuiConsole.Actions action;
        Jump(Section section) { this(section, View.DEFAULT); }
        Jump(Section section, View view) { this(section, view, null); }
        Jump(TuiConsole.Actions action) { this(null, View.DEFAULT, Objects.requireNonNull(action)); }
        Jump(Section section, TuiConsole.Actions action) { this(section, View.DEFAULT, Objects.requireNonNull(action)); }
        private Jump(Section section, View view, TuiConsole.Actions action) {
            super(null, null, false, false);
            this.section = section;
            this.view = view;
            this.action = action;
        }
    }

    private final ArrayDeque<Location> locations = new ArrayDeque<>();

    TuiNavigation() { locations.addLast(new Location(Stage.MENU, null)); }
    Location current() { return locations.getLast(); }

    Scope enter(Task task, Stage stage) {
        var location = new Location(stage, Objects.requireNonNull(task, "task"));
        locations.addLast(location);
        return new Scope(location);
    }

    /** Returning from a nested form/inspector restores its caller, including on failure. */
    final class Scope implements AutoCloseable {
        private final Location location;
        private boolean closed;
        private Scope(Location location) { this.location = location; }
        Location location() { return location; }
        @Override public void close() {
            if (closed) return;
            if (current() != location) throw new IllegalStateException("Close nested navigation first");
            locations.removeLast();
            closed = true;
        }
    }
}
