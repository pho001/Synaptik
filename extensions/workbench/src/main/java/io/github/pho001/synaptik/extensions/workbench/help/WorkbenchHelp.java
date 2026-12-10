package io.github.pho001.synaptik.extensions.workbench.help;

import io.github.pho001.synaptik.extensions.workbench.help.HelpTopic.Section;
import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import java.awt.BorderLayout;
import java.awt.FlowLayout;
import java.awt.Insets;
import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.Stream;
import javax.swing.BorderFactory;
import javax.swing.JButton;
import javax.swing.JEditorPane;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTextField;
import javax.swing.UIManager;
import javax.swing.event.HyperlinkEvent;

/** A local reader. All links identify topics shipped with this version of Workbench. */
@SuppressWarnings("serial")
public final class WorkbenchHelp extends JPanel {
    public static final String CONTENTS = "";
    public static final String NOTEBOOK = "guide.notebook";
    public static final String WORKFLOW = "guide.workflow";
    public static final String MODEL = "guide.model";

    private static final List<HelpTopic> GUIDES = List.of(
            new HelpTopic(NOTEBOOK, "Getting started", "Run your first notebook cell", List.of(
                    new Section("Create a notebook",
                            "Choose File → New Notebook and click inside the empty code cell."),
                    new Section("Run the cell",
                            "Enter System.out.println(2 + 3); and press Shift+Enter. The output under the cell should show 5."),
                    new Section("Run it again",
                            "Change 3 to 8. Choose Notebook → Restart & Run All to start a fresh Java session. "
                                    + "The output should now show 10. Use File → Save As… to keep the notebook and its output."))),
            new HelpTopic(WORKFLOW, "Getting started", "Filter a signal in a workflow", List.of(
                    new Section("Build the workflow",
                            "Choose File → New Workflow. Add Signal Generator, a low-pass FIR Filter and a Waveform. "
                                    + "Connect the generator to the filter and the filter to Waveform."),
                    new Section("Run and inspect",
                            "Choose Workflow → Run Workflow. Select Waveform and open Output to see the filtered signal."),
                    new Section("Change the cutoff",
                            "Select FIR Filter. In Parameters, lower the cutoff below the generator frequency and apply the change. "
                                    + "Run again and compare the amplitude. Press F1 on the block to read about its settings."))),
            new HelpTopic(MODEL, "Getting started", "Inspect a model’s inputs", List.of(
                    new Section("Open a model",
                            "Choose File → Open… and select a Synaptik model (.synmodel)."),
                    new Section("Read the input shape",
                            "Select Input in the diagram and open Parameters. Read each input’s data type and dimensions. "
                                    + "A dimension can be a fixed size or a symbol."),
                    new Section("Trace a connection",
                            "Follow the wire from Input to the first layer. Select the layer and open Connections to see which input feeds it."))));

    private record Page(HelpTopic topic, String query) {}
    private record Visit(Page page, int scroll) {}

    private final Map<String, HelpTopic> topics = new LinkedHashMap<>();
    private final Map<String, String> searchText = new LinkedHashMap<>();
    private final ArrayDeque<Visit> history = new ArrayDeque<>();
    private final JButton back = new JButton("Back");
    private final JTextField search = new JTextField(22);
    private final JEditorPane reader = new JEditorPane("text/html", "");
    private final JScrollPane scroll = new JScrollPane(reader);
    private Page page = new Page(null, "");

    public WorkbenchHelp(List<HelpTopic> blocks) {
        super(new BorderLayout());
        Stream.concat(GUIDES.stream(), blocks.stream()).forEach(topic -> {
            topics.put(topic.id(), topic);
            var text = new StringBuilder(topic.title()).append(' ').append(topic.group()).append(' ').append(topic.id());
            topic.sections().forEach(section -> text.append(' ').append(section.heading()).append(' ').append(section.body()));
            searchText.put(topic.id(), text.toString().toLowerCase(Locale.ROOT));
        });
        var toolbar = new JPanel(new FlowLayout(FlowLayout.LEADING));
        var contents = new JButton("Contents");
        var label = new JLabel("Search help");
        label.setLabelFor(search);
        var submit = new JButton("Search");
        back.addActionListener(event -> {
            var previous = history.pop();
            page = previous.page();
            render(previous.scroll());
        });
        contents.addActionListener(event -> open(CONTENTS));
        submit.addActionListener(event -> search());
        search.addActionListener(event -> search());
        for (var control : List.of(back, contents, label, search, submit)) toolbar.add(control);
        add(toolbar, BorderLayout.NORTH);
        reader.setEditable(false);
        reader.putClientProperty(JEditorPane.HONOR_DISPLAY_PROPERTIES, true);
        reader.setMargin(new Insets(8, 18, 12, 18));
        reader.getAccessibleContext().setAccessibleName("Help article");
        reader.addHyperlinkListener(event -> {
            if (event.getEventType() == HyperlinkEvent.EventType.ACTIVATED) {
                var topic = topics.get(event.getDescription());
                if (topic != null) navigate(new Page(topic, page.query()));
            }
        });
        scroll.setBorder(BorderFactory.createEmptyBorder());
        add(scroll, BorderLayout.CENTER);
        refreshAppearance();
    }

    public void refreshAppearance() {
        reader.setFont(UIManager.getFont("Label.font"));
        reader.setForeground(WorkbenchTheme.current().text);
        reader.setBackground(WorkbenchTheme.current().surface);
        render(scroll.getVerticalScrollBar().getValue());
    }

    public void open(String id) {
        navigate(new Page(topics.get(id), ""));
    }

    private void search() {
        navigate(new Page(null, search.getText().strip()));
    }

    private void navigate(Page next) {
        if (!page.equals(next)) history.push(new Visit(page, scroll.getVerticalScrollBar().getValue()));
        page = next;
        render(0);
    }

    private void render(int position) {
        back.setEnabled(!history.isEmpty());
        search.setText(page.query());
        var html = new StringBuilder("<html><head><style>a { color: ")
                .append("#%06x".formatted(WorkbenchTheme.current().accent.getRGB() & 0xffffff))
                .append("; }</style></head><body>");
        var topic = page.topic();
        if (topic == null) {
            var terms = page.query().toLowerCase(Locale.ROOT).split("\\s+");
            html.append(page.query().isEmpty() ? "<h1>Contents</h1>" : "<h1>Search results</h1>");
            String group = "";
            for (var entry : topics.values()) {
                if (!Arrays.stream(terms).allMatch(searchText.get(entry.id())::contains)) continue;
                if (!group.equals(entry.group())) {
                    if (!group.isEmpty()) html.append("</ul>");
                    group = entry.group();
                    html.append("<h2>").append(escape(group.replace("/", " › "))).append("</h2><ul>");
                }
                html.append("<li><a href=\"").append(escape(entry.id())).append("\">").append(escape(entry.title())).append("</a></li>");
            }
            if (group.isEmpty()) html.append("<p>No matching topics. Try a block name, a port or a parameter.</p>");
            else html.append("</ul>");
        } else {
            html.append("<p>").append(escape(topic.group().replace("/", " › "))).append("</p><h1>")
                    .append(escape(topic.title())).append("</h1>");
            for (var section : topic.sections()) html.append("<h2>").append(escape(section.heading())).append("</h2><p>")
                    .append(escape(section.body()).replace("\n", "<br>")).append("</p>");
        }
        reader.setText(html.append("</body></html>").toString());
        reader.setCaretPosition(0);
        if (position > 0) {
            var displayed = page;
            javax.swing.SwingUtilities.invokeLater(() -> {
                if (page == displayed) scroll.getVerticalScrollBar().setValue(position);
            });
        }
    }

    private static String escape(String text) {
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;");
    }
}
