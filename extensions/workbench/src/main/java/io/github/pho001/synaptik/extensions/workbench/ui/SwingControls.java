package io.github.pho001.synaptik.extensions.workbench.ui;

import java.awt.Dimension;
import java.awt.FlowLayout;
import javax.swing.JButton;
import javax.swing.JComponent;
import javax.swing.JPanel;
import javax.swing.JSplitPane;

public final class SwingControls {
    private SwingControls() {}

    public static JPanel row(JComponent... controls) {
        var row = new JPanel(new FlowLayout(FlowLayout.LEADING, 5, 3));
        row.setAlignmentX(JComponent.LEFT_ALIGNMENT);
        for (var control : controls) row.add(control);
        row.setMaximumSize(new Dimension(Integer.MAX_VALUE, row.getPreferredSize().height));
        return row;
    }

    public static JSplitPane split(JComponent left, JComponent right, double weight, int divider) {
        var split = new JSplitPane(JSplitPane.HORIZONTAL_SPLIT, left, right);
        split.setResizeWeight(weight);
        split.setDividerLocation(divider);
        split.setOneTouchExpandable(true);
        split.setContinuousLayout(true);
        return split;
    }

    public static JButton button(String title, Runnable action) {
        var button = new JButton(title);
        button.addActionListener(event -> action.run());
        return button;
    }

}
