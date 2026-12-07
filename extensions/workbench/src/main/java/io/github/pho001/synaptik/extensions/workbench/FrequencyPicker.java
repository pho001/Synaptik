package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.FrequencyInput;
import java.awt.BasicStroke;
import java.awt.BorderLayout;
import java.awt.FlowLayout;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.text.ParseException;
import java.util.function.BooleanSupplier;
import javax.swing.JButton;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JSpinner;
import javax.swing.SpinnerNumberModel;
import javax.swing.SwingUtilities;
import org.jfree.chart.ChartPanel;
import org.jfree.chart.plot.ValueMarker;

@SuppressWarnings("serial")
final class FrequencyPicker extends JPanel {
    private final JComponent figure;

    FrequencyPicker(FrequencyInput input, ChartPanel chart, JComponent figure, BooleanSupplier ready, Runnable apply) {
        super(new BorderLayout());
        this.figure = figure;
        add(figure, BorderLayout.CENTER);

        var plot = chart.getChart().getXYPlot();
        var marker = new ValueMarker(input.selected().get());
        marker.setStroke(new BasicStroke(2f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_MITER, 10, new float[]{6, 4}, 0));
        WorkbenchTheme.style(chart, theme -> marker.setPaint(theme.accent));
        plot.addDomainMarker(marker);

        var controls = new JPanel(new FlowLayout(FlowLayout.LEADING, 8, 2));
        var hz = new JSpinner(new SpinnerNumberModel(input.selected().get().doubleValue(), 0, input.nyquistHz(), 0.1));
        hz.getAccessibleContext().setAccessibleName("Notch frequency in Hz");
        hz.addChangeListener(event -> marker.setValue(((Number) hz.getValue()).doubleValue()));
        chart.addMouseListener(new MouseAdapter() {
            @Override public void mouseClicked(MouseEvent event) {
                if (!ready.getAsBoolean() || !SwingUtilities.isLeftMouseButton(event)) return;
                var area = chart.getScreenDataArea();
                if (!area.contains(event.getPoint())) return;
                double frequency = plot.getDomainAxis().java2DToValue(event.getX(), area, plot.getDomainAxisEdge());
                if (frequency > 0 && frequency < input.nyquistHz()) {
                    double rounded = Math.rint(frequency * 10) / 10;
                    hz.setValue(rounded > 0 && rounded < input.nyquistHz() ? rounded : frequency);
                }
            }
        });
        var applyFilter = new JButton("Apply filter");
        var feedback = new JLabel();
        applyFilter.addActionListener(event -> {
            if (!ready.getAsBoolean()) return;
            try {
                hz.commitEdit();
            } catch (ParseException error) {
                feedback.setText("Enter a valid frequency in Hz.");
                return;
            }
            double frequency = ((Number) hz.getValue()).doubleValue();
            if (!(frequency > 0 && frequency < input.nyquistHz())) {
                feedback.setText("Choose a frequency between DC and Nyquist.");
                return;
            }
            feedback.setText("");
            input.selected().set(frequency);
            apply.run();
        });
        controls.setOpaque(false);
        controls.add(new JLabel("Click a spectral peak"));
        controls.add(hz);
        controls.add(new JLabel("Hz"));
        controls.add(applyFilter);
        controls.add(feedback);
        add(controls, BorderLayout.SOUTH);
    }

    JComponent snapshotView() { return figure; }
}
