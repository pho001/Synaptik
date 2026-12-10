package io.github.pho001.synaptik.extensions.workbench;

import java.io.IOException;
import java.nio.file.Path;
import javax.swing.Action;
import javax.swing.JPanel;

public interface WorkbenchDocument {
    JPanel view();
    Path path();
    boolean needsSave();
    default void installSaveAction(Action action) {}
    void save(Path target) throws IOException;
    void close();
}
