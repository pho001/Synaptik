package io.github.pho001.synaptik.extensions.workbench.notebook;

import javax.swing.BorderFactory;
import javax.swing.JComponent;
import javax.swing.JSplitPane;

@SuppressWarnings("serial")
final class NotebookSplitPane extends JSplitPane {
    private int lastAvailableWidth;
    private boolean layingOut;

    NotebookSplitPane(JComponent notebook, JComponent console) {
        super(HORIZONTAL_SPLIT, true, notebook, console);
        setBorder(BorderFactory.createEmptyBorder());
        setResizeWeight(0.68);
    }

    @Override public void setDividerLocation(int location) {
        int width = availableWidth();
        if (!layingOut && width > 0 && width == lastAvailableWidth && location >= 0)
            setResizeWeight(Math.clamp((double) (location - getInsets().left) / width, 0.0, 1.0));
        super.setDividerLocation(location);
    }

    @Override public void doLayout() {
        layingOut = true;
        try {
            super.doLayout();
            int width = availableWidth();
            if (width == lastAvailableWidth) return;
            lastAvailableWidth = width;
            if (width == 0) return;
            int min = getLeftComponent().getMinimumSize().width;
            int max = width - getRightComponent().getMinimumSize().width;
            int preferred = (int) Math.round(width * getResizeWeight());
            int left = min <= max ? Math.clamp(preferred, min, max) : preferred;
            if (left != getLeftComponent().getWidth()) {
                super.setDividerLocation(getInsets().left + left);
                // Swing has consumed the resize delta and can now apply the absolute location.
                super.doLayout();
            }
        } finally {
            layingOut = false;
        }
    }

    private int availableWidth() {
        var insets = getInsets();
        return Math.max(0, getWidth() - insets.left - insets.right - getDividerSize());
    }
}
