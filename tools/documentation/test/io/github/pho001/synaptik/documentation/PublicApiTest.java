package io.github.pho001.synaptik.documentation;

import javax.tools.ToolProvider;
import java.io.StringWriter;
import java.nio.file.*;
import java.util.*;

/** Exercises the guard against actual Java source fixtures, including negative contract changes. */
public final class PublicApiTest {
    private static final String PACKAGE = "io.github.pho001.synaptik.fixture";
    private PublicApiTest() {}

    public static void main(String[] args) throws Exception {
        Path root = Path.of(args[0]); Files.createDirectories(root);
        Path policy = root.resolve("surface.properties"), generated = root.resolve("generated.txt"), baseline = root.resolve("baseline.txt");
        Files.writeString(policy, PACKAGE + "=APPLICATION\n" + PACKAGE + ".Box#<init>=SPI\n");
        Path box = source(root, "Box", """
                public class Box<T extends Number> {
                    public static final String LABEL = "a\\nb";
                    public Box(T value) {}
                    protected Box() {}
                    protected T value() { return null; }
                    public <U extends CharSequence> U first(U... values) throws java.io.IOException { return values[0]; }
                    public int visible;
                    private void hidden() {}
                    public static class Nested { public int value; }
                }
                class Hidden { public int inaccessible; }
                """);
        Path pair = source(root, "Pair", "public record Pair(int first, int second) {}"),
                mode = source(root, "Mode", "public enum Mode { AUTO, ON }");
        var sources = new ArrayList<>(List.of(box, pair, mode,
                source(root, "Shape", "public sealed interface Shape permits Point {}"),
                source(root, "Point", "public record Point(int count) implements Shape {}")));
        generate(sources, policy, generated, true);
        String inventory = Files.readString(generated);
        require(inventory.contains("APPLICATION METHOD " + PACKAGE + ".Point#count():int"), "record accessor");
        require(inventory.contains("APPLICATION CTOR " + PACKAGE + ".Point#<init>(int):void"), "record constructor");
        require(!inventory.contains("FIELD " + PACKAGE + ".Point#count:"), "record components are not public fields");
        require(inventory.contains(".Mode#values():" + PACKAGE + ".Mode[]"), "enum values");
        require(inventory.contains(".Mode#valueOf(java.lang.String):"), "enum valueOf");
        require(inventory.contains("SPI CTOR " + PACKAGE + ".Box#<init>"), "member role override");
        require(inventory.contains(".Box#value():T protected"), "protected method");
        require(inventory.contains("varargs throws java.io.IOException"), "varargs/checked exception");
        require(inventory.contains("U extends java.lang.CharSequence"), "generic bounds");
        require(inventory.contains("permits " + PACKAGE + ".Point"), "sealed hierarchy");
        require(inventory.contains(".Box.Nested#value:int"), "nested public member");
        require(!inventory.contains("hidden()") && !inventory.contains("inaccessible"), "non-public implementation excluded");
        Files.copy(generated, baseline, StandardCopyOption.REPLACE_EXISTING);
        PublicApiCheck.check(baseline, generated);
        String originalPair = Files.readString(pair), originalMode = Files.readString(mode);
        Files.writeString(pair, originalPair.replace("int first, int second", "int second, int first"));
        generate(sources, policy, generated, true);
        expectChange(baseline, generated, "position=");
        Files.writeString(pair, originalPair);
        Files.writeString(mode, originalMode.replace("AUTO, ON", "ON, AUTO"));
        generate(sources, policy, generated, true);
        expectChange(baseline, generated, "ordinal=");
        Files.writeString(mode, originalMode);
        Files.writeString(box, Files.readString(box).replace("public int visible", "public long visible"));
        generate(sources, policy, generated, true);
        expectChange(baseline, generated, "#visible");

        Path secret = root.resolve("Secret.java");
        Files.writeString(secret, "package " + PACKAGE + ".internal; public class Secret {}");
        sources.add(secret);
        Files.writeString(box, Files.readString(box).replace("public long visible;",
                "public java.util.List<? extends " + PACKAGE + ".internal.Secret[]> visible;"));
        generate(sources, policy, generated, false);
        Files.writeString(box, Files.readString(box).replace("public java.util.List<? extends " + PACKAGE + ".internal.Secret[]> visible;", "public long visible;"));
        Path unknown = root.resolve("Unknown.java");
        Files.writeString(unknown, "package io.github.pho001.synaptik.unlisted; public class Unknown {}");
        sources.add(unknown);
        generate(sources, policy, generated, false);
        System.out.println("Public API guard checks passed: generated members, component/enum ordering, visibility, roles, changed signature, internal type leak, unlisted package.");
    }

    private static void expectChange(Path baseline, Path generated, String diagnostic) throws Exception {
        try { PublicApiCheck.check(baseline, generated); throw new AssertionError("Signature change was accepted"); }
        catch (IllegalStateException expected) { require(expected.getMessage().contains(diagnostic), "changed member diagnostic: " + diagnostic); }
    }

    private static Path source(Path root, String name, String declaration) throws Exception {
        Path source = root.resolve(name + ".java"); Files.writeString(source, "package " + PACKAGE + ";\n" + declaration); return source;
    }

    private static void generate(List<Path> sources, Path policy, Path output, boolean success) throws Exception {
        var tool = ToolProvider.getSystemDocumentationTool();
        var messages = new StringWriter();
        try (var files = tool.getStandardFileManager(null, Locale.ROOT, java.nio.charset.StandardCharsets.UTF_8)) {
            boolean actual = tool.getTask(messages, files, null, PublicApiDoclet.class,
                    List.of("-quiet", "-protected", "--api-policy", policy.toString(), "--api-output", output.toString()),
                    files.getJavaFileObjectsFromPaths(sources)).call();
            require(actual == success, "doclet success=" + actual + ", expected=" + success + "\n" + messages);
            if (!success) require(messages.toString().contains("Unsupported type in public signature")
                    || messages.toString().contains("Public type has no API policy"), "boundary diagnostic\n" + messages);
        }
    }

    private static void require(boolean condition, String message) { if (!condition) throw new AssertionError(message); }
}
