package io.github.pho001.synaptik.documentation;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.TreeSet;

/** Compares a reviewed contract to the generated inventory; never updates the baseline implicitly. */
public final class PublicApiCheck {
    private PublicApiCheck() {}
    public static void main(String[] args) throws IOException {
        check(Path.of(args[0]), Path.of(args[1]));
    }
    public static void check(Path baseline, Path generated) throws IOException {
        var expected = signatures(baseline);
        var actual = signatures(generated);
        var removed = new TreeSet<>(expected); removed.removeAll(actual);
        var added = new TreeSet<>(actual); added.removeAll(expected);
        if (!removed.isEmpty() || !added.isEmpty()) {
            var message = new StringBuilder("Public API changed: ").append(removed.size()).append(" removed/changed, ")
                    .append(added.size()).append(" added/changed.\n");
            removed.stream().limit(30).forEach(line -> message.append("- ").append(line).append('\n'));
            added.stream().limit(30).forEach(line -> message.append("+ ").append(line).append('\n'));
            throw new IllegalStateException(message + "Review the full diff against " + generated
                    + " and intentionally update " + baseline + " when the contract change is accepted.");
        }
        System.out.println("Public API matches baseline: " + actual.size() + " signatures.");
    }
    private static TreeSet<String> signatures(Path path) throws IOException {
        var result = new TreeSet<String>();
        for (var line : Files.readAllLines(path)) if (!line.isBlank() && !line.startsWith("#")) result.add(line);
        if (result.isEmpty()) throw new IllegalArgumentException("Empty public API inventory: " + path);
        return result;
    }
}
