package io.github.pho001.synaptik.extensions.workbench.ui;

import java.util.function.Consumer;

/** Routes figures emitted by the notebook API to the current cell. */
public final class FigureOutput {
    private static final ThreadLocal<Consumer<Figure>> OUTPUT = new ThreadLocal<>();
    private FigureOutput() {}

    public static void begin(Consumer<Figure> receiver) { OUTPUT.set(receiver); }
    public static void end() { OUTPUT.remove(); }

    public static void publish(Figure figure) {
        var receiver = OUTPUT.get();
        if (receiver == null) throw new IllegalStateException("Run the display command in a Workbench cell or console.");
        receiver.accept(figure);
    }
}
