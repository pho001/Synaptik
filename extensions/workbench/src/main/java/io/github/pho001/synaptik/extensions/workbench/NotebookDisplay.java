package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.util.Objects;
import java.util.function.Consumer;
import java.util.stream.IntStream;

/** Display commands available in notebook cells and the console. */
public final class NotebookDisplay {
    static final ThreadLocal<Consumer<Figure>> OUTPUT = new ThreadLocal<>();

    private NotebookDisplay() {}

    /** Draws a line plot of the supplied values against their zero-based indices. */
    public static void plot(String title, double... values) {
        plot(title, IntStream.range(0, values.length).asDoubleStream().toArray(), values);
    }

    /** Draws a line plot from matching arrays of horizontal and vertical coordinates. */
    public static void plot(String title, double[] x, double[] y) {
        if (x.length != y.length || x.length < 2)
            throw new IllegalArgumentException("A plot needs at least two matching x and y values.");
        if (x.length > 4096)
            throw new IllegalArgumentException("A prototype plot supports up to 4096 points.");
        var pointsX = x.clone();
        var pointsY = y.clone();
        for (int i = 0; i < pointsX.length; i++) {
            if (!Double.isFinite(pointsX[i]) || !Double.isFinite(pointsY[i]))
                throw new IllegalArgumentException("Plot coordinates must be finite.");
        }
        publish(new Plot(Objects.requireNonNull(title), pointsX, pointsY));
    }

    /** Displays an interactive diagram of the model's layers and connections. */
    public static void show(Model model) {
        publish(new Network(model.structure()));
    }

    private static void publish(Figure figure) {
        var receiver = OUTPUT.get();
        if (receiver == null) throw new IllegalStateException("Run the display command in a Workbench cell or console.");
        receiver.accept(figure);
    }

    sealed interface Figure permits Plot, Network {}
    record Plot(String title, double[] x, double[] y) implements Figure {}
    record Network(ModelStructure structure) implements Figure {}
}
