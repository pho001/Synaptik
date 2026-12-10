package io.github.pho001.synaptik.extensions.workbench.ui;

import io.github.pho001.synaptik.extensions.workbench.ui.Figure.FrequencyInput;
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
public final class FrequencyPicker extends JPanel {
    private final JComponent figure;

    FrequencyPicker(FrequencyInput input, ChartPanel chart, JComponent figure, SpinnerNumberModel frequency,
                    BooleanSupplier ready, Runnable apply) {
        super(new BorderLayout());
        this.figure = figure;
        add(figure, BorderLayout.CENTER);

        var plot = chart.getChart().getXYPlot();
        var marker = new ValueMarker(input.selected().get());
        marker.setStroke(new BasicStroke(2f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_MITER, 10, new float[]{6, 4}, 0));
        WorkbenchTheme.style(this, theme -> marker.setPaint(theme.accent));
        plot.addDomainMarker(marker);

        var controls = new JPanel(new FlowLayout(FlowLayout.LEADING, 8, 2));
        var hz = new JSpinner(frequency);
        ((JSpinner.DefaultEditor) hz.getEditor()).getTextField().setColumns(8);
        hz.getAccessibleContext().setAccessibleName("Selected frequency in Hz");
        hz.addChangeListener(event -> marker.setValue(((Number) hz.getValue()).doubleValue()));
        chart.addMouseListener(new MouseAdapter() {
            @Override public void mouseClicked(MouseEvent event) {
                if (!ready.getAsBoolean() || !SwingUtilities.isLeftMouseButton(event)) return;
                var area = chart.getScreenDataArea();
                if (!area.contains(event.getPoint())) return;
                double clicked = plot.getDomainAxis().java2DToValue(event.getX(), area, plot.getDomainAxisEdge());
                if (clicked > 0 && clicked < input.nyquistHz()) {
                    double rounded = Math.rint(clicked * 10) / 10;
                    hz.setValue(rounded > 0 && rounded < input.nyquistHz() ? rounded : clicked);
                }
            }
        });
        var applyFrequency = new JButton("Apply frequency");
        var feedback = new JLabel();
        applyFrequency.addActionListener(event -> {
            if (!ready.getAsBoolean()) return;
            try {
                hz.commitEdit();
            } catch (ParseException error) {
                feedback.setText("Enter a valid frequency in Hz.");
                return;
            }
            double chosen = ((Number) hz.getValue()).doubleValue();
            if (!(chosen > 0 && chosen < input.nyquistHz())) {
                feedback.setText("Choose a frequency between DC and Nyquist.");
                return;
            }
            feedback.setText("");
            input.selected().set(chosen);
            apply.run();
        });
        controls.setOpaque(false);
        controls.add(hz);
        controls.add(new JLabel("Hz"));
        controls.add(applyFrequency);
        var picker = new JPanel(new BorderLayout());
        picker.setOpaque(false);
        picker.add(new JLabel("Click the spectrum to select a frequency"), BorderLayout.NORTH);
        picker.add(controls, BorderLayout.CENTER);
        picker.add(feedback, BorderLayout.SOUTH);
        add(picker, BorderLayout.SOUTH);
    }

    public JComponent snapshotView() { return figure; }
}
