package io.github.pho001.synaptik.extensions.studio;

import java.util.ArrayList;
import java.util.List;
import static io.github.pho001.synaptik.extensions.studio.InspectorContent.*;

/** Adapts existing textual diagnostics at the presentation boundary; headless reports stay intact. */
final class ReportContent {
    private ReportContent() {}
    private static final java.util.regex.Pattern DESCRIPTOR = java.util.regex.Pattern.compile("TensorDescriptor\\[dataType=(\\w+), shape=Shape(\\[[^\\]]*\\])\\]");

    private static String descriptor(String line) {
        var matcher = DESCRIPTOR.matcher(line);
        return matcher.replaceAll(match -> match.group(1).toLowerCase(java.util.Locale.ROOT) + match.group(2).replace(", ", ","));
    }

    static InspectorContent of(String title, List<String> lines) {
        var builder = new Builder();
        var items = new ArrayList<Item>();
        String section = title;
        var coordinates = new ArrayList<List<String>>();
        for (String raw : lines) {
            String line = descriptor(raw.strip());
            if (line.isEmpty()) continue;
            if (line.startsWith("[") && line.contains(" = ")) {
                int split = line.indexOf(" = ");
                coordinates.add(List.of(line.substring(0, split), line.substring(split + 3)));
                continue;
            }
            if (!coordinates.isEmpty()) { items.add(new Table(List.of("Index", "Value"), coordinates)); coordinates = new ArrayList<>(); }
            if (line.startsWith("Error:") || line.startsWith("Failure:") || line.startsWith("[FAILED]")) items.add(new Note(line, TuiTheme.Role.ERROR));
            else if (line.startsWith("[SAVED]")) items.add(new Note(line, TuiTheme.Role.SUCCESS));
            else if (line.endsWith(":")) {
                builder.section(section, items); items = new ArrayList<>();
                section = line.substring(0, line.length() - 1);
            } else {
                int colon = line.indexOf(": ");
                int equals = line.indexOf(" = ");
                if (colon > 0 && colon < 60) items.add(new Field(line.substring(0, colon), line.substring(colon + 2)));
                else if (equals > 0 && equals < 60) items.add(new Field(line.substring(0, equals), line.substring(equals + 3)));
                else items.add(new Note(line));
            }
        }
        if (!coordinates.isEmpty()) items.add(new Table(List.of("Index", "Value"), coordinates));
        builder.section(section, items);
        return builder.build();
    }
}
