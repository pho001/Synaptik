package io.github.pho001.synaptik.extensions.workbench;

import com.formdev.flatlaf.util.SystemInfo;
import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import java.awt.Desktop;
import java.awt.desktop.QuitStrategy;
import javax.swing.SwingUtilities;

final class Workbench {
    private Workbench() {}

    public static void main(String[] args) {
        if (SystemInfo.isMacOS) {
            System.setProperty("apple.laf.useScreenMenuBar", "true");
            System.setProperty("apple.awt.application.name", "Synaptik Workbench");
        }
        SwingUtilities.invokeLater(() -> {
            if (Desktop.isDesktopSupported()) {
                var desktop = Desktop.getDesktop();
                if (desktop.isSupported(Desktop.Action.APP_QUIT_STRATEGY))
                    desktop.setQuitStrategy(QuitStrategy.CLOSE_ALL_WINDOWS);
            }
            WorkbenchTheme.CLEAN.install();
            new WorkbenchWindow().show();
        });
    }
}
