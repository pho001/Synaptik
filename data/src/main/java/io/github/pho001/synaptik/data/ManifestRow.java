package io.github.pho001.synaptik.data;

import io.github.pho001.synaptik.data.text.TextReadLimits;
import io.github.pho001.synaptik.data.text.TextReaders;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * An external sample and the original target field from a tab-separated manifest.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
 * @param path sample location
 * @param targetValues raw target text, including any surrounding spaces
 */
public record ManifestRow(Path path, String targetValues) {
    private static final int MAX_BYTES = 16 * 1024 * 1024;

    /**
     * Reads at most one million rows from a strict UTF-8 manifest of at most 16 MiB.
     * Each row has a nonempty path, one tab and the target field. Sample files stay unopened.
     * @param manifest file containing the rows
     * @param base directory for relative sample paths, independent of the manifest location
     * @return immutable rows in file order with absolute normalized paths
     * @throws IOException if the file cannot be read or decoded within the byte limit
     * @throws IllegalArgumentException if the manifest is empty, too long or contains a malformed row
     */
    public static List<ManifestRow> read(Path manifest, Path base) throws IOException {
        var text = TextReaders.read(manifest, StandardCharsets.UTF_8, new TextReadLimits(MAX_BYTES, MAX_BYTES));
        var rows = new ArrayList<ManifestRow>();
        var lines = text.lines().iterator();
        while (lines.hasNext()) {
            if (rows.size() == 1_000_000) throw new IllegalArgumentException("Manifest exceeds one million samples");
            String line = lines.next();
            int tab = line.indexOf('\t');
            if (tab <= 0 || tab != line.lastIndexOf('\t'))
                throw new IllegalArgumentException("Manifest rows require sample-path TAB target-values");
            var path = base.resolve(line.substring(0, tab)).toAbsolutePath().normalize();
            rows.add(new ManifestRow(path, line.substring(tab + 1)));
        }
        if (rows.isEmpty()) throw new IllegalArgumentException("Manifest must contain samples");
        return List.copyOf(rows);
    }
}
