package io.github.pho001.synaptik.extensions.workbench.help;

import java.util.List;

public record HelpTopic(String id, String group, String title, List<Section> sections) {
    public HelpTopic { sections = List.copyOf(sections); }

    public record Section(String heading, String body) {}
}
