import java.awt.Component;
import java.awt.Container;
import java.awt.Window;
import java.io.File;
import java.util.Arrays;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.function.Supplier;
import java.util.stream.Stream;
import javax.swing.JFileChooser;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JMenuItem;
import javax.swing.JTabbedPane;
import javax.swing.SwingUtilities;

/** Test-only agent that drives the actual menus of the Workbench launched from its ZIP. */
public final class WorkbenchSmoke {
    private static final long UI_TIMEOUT = TimeUnit.SECONDS.toNanos(45);

    public static void premain(String notebook) {
        Thread.ofPlatform().name("workbench-distribution-smoke").daemon().start(() -> {
            try {
                var frame = await("Workbench window", () -> Arrays.stream(Window.getWindows())
                        .filter(JFrame.class::isInstance).map(JFrame.class::cast)
                        .filter(w -> w.isShowing() && w.getTitle().equals("Synaptik Workbench"))
                        .findFirst().orElse(null));
                // The Open action enters a modal event loop, so schedule it rather than wait for it.
                SwingUtilities.invokeLater(() -> menu(frame, 0, "Open…").doClick());
                var chooser = await("Open Notebook dialog", () -> Arrays.stream(Window.getWindows())
                        .filter(Window::isShowing).flatMap(WorkbenchSmoke::components)
                        .filter(JFileChooser.class::isInstance).map(JFileChooser.class::cast)
                        .findFirst().orElse(null));
                onEdt(() -> {
                    chooser.setSelectedFile(new File(notebook).getAbsoluteFile());
                    chooser.approveSelection();
                    return null;
                });
                var tabs = (JTabbedPane) onEdt(frame::getContentPane);
                await("notebook tab", () -> tabs.getTitleAt(tabs.getSelectedIndex()).equals(notebook) ? tabs : null);
                await("run notebook action", () -> {
                    var run = menu(frame, 1, "Restart & Run All");
                    if (!run.isEnabled()) return null;
                    run.doClick();
                    return run;
                });
                await("completed cell", () -> components(tabs.getSelectedComponent())
                        .filter(JLabel.class::isInstance).map(JLabel.class::cast)
                        .filter(label -> "[1]".equals(label.getText())).findFirst().orElse(null));
                await("rendered JFreeChart panels", () -> components(tabs.getSelectedComponent())
                        .filter(component -> component.getClass().getName().equals("org.jfree.chart.ChartPanel"))
                        .filter(component -> component.getWidth() > 0 && component.getHeight() > 0)
                        .count() == 2 ? Boolean.TRUE : null);
                onEdt(() -> {
                    menu(frame, 0, "Save").doClick();
                    return null;
                });
                System.exit(0);
            } catch (Exception | AssertionError failure) {
                failure.printStackTrace();
                if (failure instanceof TimeoutException || failure.getCause() instanceof TimeoutException) {
                    Thread.getAllStackTraces().forEach((thread, stack) -> {
                        if (!thread.getName().startsWith("AWT-EventQueue")) return;
                        System.err.println(thread.getName() + ": " + thread.getState());
                        for (var frame : stack) System.err.println("    at " + frame);
                    });
                }
                System.exit(1);
            }
        });
    }

    private static JMenuItem menu(JFrame frame, int index, String label) {
        var menu = frame.getJMenuBar().getMenu(index);
        return Arrays.stream(menu.getMenuComponents()).filter(JMenuItem.class::isInstance)
                .map(JMenuItem.class::cast).filter(item -> label.equals(item.getText())).findFirst().orElseThrow();
    }

    private static Stream<Component> components(Component parent) {
        return parent instanceof Container container
                ? Stream.concat(Stream.of(parent), Arrays.stream(container.getComponents()).flatMap(WorkbenchSmoke::components))
                : Stream.of(parent);
    }

    private static <T> T onEdt(Supplier<T> read) throws Exception {
        return onEdt(read, UI_TIMEOUT);
    }

    private static <T> T onEdt(Supplier<T> read, long remaining) throws Exception {
        var task = new FutureTask<>(read::get);
        SwingUtilities.invokeLater(task);
        return task.get(remaining, TimeUnit.NANOSECONDS);
    }

    private static <T> T await(String description, Supplier<T> read) throws Exception {
        long deadline = System.nanoTime() + UI_TIMEOUT;
        try {
            long remaining;
            while ((remaining = deadline - System.nanoTime()) > 0) {
                T value = onEdt(read, remaining);
                if (value != null) return value;
                Thread.sleep(100);
            }
        } catch (TimeoutException failure) {
            throw new AssertionError("Workbench event queue timed out waiting for " + description, failure);
        }
        throw new AssertionError("Workbench never showed " + description);
    }
}
