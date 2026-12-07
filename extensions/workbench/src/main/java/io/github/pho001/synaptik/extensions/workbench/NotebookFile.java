package io.github.pho001.synaptik.extensions.workbench;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonNull;
import com.google.gson.JsonObject;
import com.google.gson.JsonParseException;
import com.google.gson.Strictness;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Audio;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Base64;
import java.util.HashSet;
import java.util.List;
import java.util.UUID;
import javax.imageio.ImageIO;

/** Java notebooks in the Jupyter nbformat 4 document format. */
final class NotebookFile {
    private static final Gson JSON = new GsonBuilder().setStrictness(Strictness.STRICT)
            .serializeNulls().disableHtmlEscaping().setPrettyPrinting().create();
    private static final int MAX_BYTES = 32 * 1024 * 1024;
    private final JsonObject root;
    private final JsonArray cells;

    private NotebookFile(JsonObject root) {
        this.root = root;
        cells = root.getAsJsonArray("cells");
    }

    static NotebookFile create(String... sources) {
        var root = JSON.fromJson("""
                {"nbformat":4,"nbformat_minor":5,"cells":[],"metadata":{
                  "kernelspec":{"display_name":"Java","language":"java","name":"java"},
                  "language_info":{"name":"java","file_extension":".java"}
                }}
                """, JsonObject.class);
        var notebook = new NotebookFile(root);
        for (String source : sources) notebook.addCode(source);
        return notebook;
    }

    static NotebookFile read(Path path) throws IOException {
        String text;
        try (var stream = Files.newInputStream(path)) {
            byte[] bytes = stream.readNBytes(MAX_BYTES + 1);
            if (bytes.length > MAX_BYTES) throw new IOException("Notebook exceeds 32 MiB.");
            text = StandardCharsets.UTF_8.newDecoder().decode(ByteBuffer.wrap(bytes)).toString();
        }
        try {
            var root = JSON.fromJson(text, JsonObject.class);
            if (root == null || root.get("nbformat").getAsInt() != 4)
                throw new IOException("Workbench opens Jupyter notebook format 4.");
            var notebook = new NotebookFile(root);
            var metadata = root.getAsJsonObject("metadata");
            var language = value(metadata.getAsJsonObject("language_info"), "name");
            if (language.isEmpty()) language = value(metadata.getAsJsonObject("kernelspec"), "language");
            if (!language.isEmpty() && !language.equalsIgnoreCase("java"))
                throw new IOException("This notebook uses " + language + ". Workbench runs Java notebooks.");
            var ids = new HashSet<String>();
            for (var cell : notebook.cells()) {
                if (!cell.has("id")) cell.addProperty("id", UUID.randomUUID().toString());
                if (!ids.add(value(cell, "id")) || !value(cell, "id").matches("[A-Za-z0-9_-]{1,64}"))
                    throw new IOException("Notebook has an invalid or duplicate cell ID.");
                if (value(cell, "cell_type").isBlank() || !cell.has("source") || !cell.has("metadata"))
                    throw new IOException("Notebook has an incomplete cell.");
                source(cell);
                if (isCode(cell)) cell.getAsJsonArray("outputs").size();
            }
            root.addProperty("nbformat_minor", Math.max(5, root.get("nbformat_minor").getAsInt()));
            return notebook;
        } catch (JsonParseException | IllegalStateException | IllegalArgumentException | NullPointerException error) {
            throw new IOException("Invalid Jupyter notebook.", error);
        }
    }

    void write(Path path) throws IOException {
        byte[] bytes = (JSON.toJson(root) + "\n").getBytes(StandardCharsets.UTF_8);
        if (bytes.length > MAX_BYTES) throw new IOException("Notebook exceeds 32 MiB.");
        var staging = Files.createTempFile(path.toAbsolutePath().getParent(), ".workbench-", ".ipynb");
        try {
            Files.write(staging, bytes);
            Files.move(staging, path, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(staging);
        }
    }

    List<JsonObject> cells() {
        var result = new ArrayList<JsonObject>(cells.size());
        for (var cell : cells) result.add(cell.getAsJsonObject());
        return result;
    }

    JsonObject addCode(String source) {
        var cell = new JsonObject();
        cell.addProperty("id", UUID.randomUUID().toString());
        cell.addProperty("cell_type", "code");
        cell.add("metadata", new JsonObject());
        cell.addProperty("source", source);
        clear(cell);
        cells.add(cell);
        return cell;
    }

    void removeCell(int index) {
        cells.remove(index);
    }

    static boolean isCode(JsonObject cell) { return value(cell, "cell_type").equals("code"); }

    static String source(JsonObject cell) { return multiline(cell.get("source")); }

    static void clear(JsonObject cell) {
        cell.add("execution_count", JsonNull.INSTANCE);
        cell.add("outputs", new JsonArray());
    }

    static JsonArray outputs(JsonObject cell) { return cell.getAsJsonArray("outputs"); }

    static void addText(JsonArray outputs, String text, boolean ok) {
        if (text.isBlank()) return;
        var output = new JsonObject();
        output.addProperty("output_type", "stream");
        output.addProperty("name", ok ? "stdout" : "stderr");
        output.addProperty("text", text + "\n");
        outputs.add(output);
    }

    static void addImage(JsonArray outputs, BufferedImage image) throws IOException {
        var bytes = new ByteArrayOutputStream();
        if (!ImageIO.write(image, "png", bytes)) throw new IOException("No PNG writer is available.");
        var data = new JsonObject();
        data.addProperty("image/png", Base64.getEncoder().encodeToString(bytes.toByteArray()));
        addDisplay(outputs, data);
    }

    static void addAudio(JsonArray outputs, Audio audio) {
        var data = new JsonObject();
        data.addProperty("text/plain", audio.title());
        data.addProperty("audio/wav", Base64.getEncoder().encodeToString(audio.wav()));
        addDisplay(outputs, data);
    }

    private static void addDisplay(JsonArray outputs, JsonObject data) {
        var output = new JsonObject();
        output.addProperty("output_type", "display_data");
        output.add("data", data);
        output.add("metadata", new JsonObject());
        outputs.add(output);
    }

    static Audio audioPreview(JsonObject output) {
        var data = output.getAsJsonObject("data");
        if (data == null || !data.has("audio/wav")) return null;
        var encoded = multiline(data.get("audio/wav"));
        if (encoded.length() > 4 * ((Audio.MAX_BYTES + 2) / 3))
            throw new IllegalArgumentException("Inline audio exceeds 4 MiB.");
        var title = value(data, "text/plain");
        return new Audio(title.isBlank() ? "Audio" : title, Base64.getMimeDecoder().decode(encoded));
    }

    static BufferedImage preview(JsonObject output, long availablePixels) throws IOException {
        var data = output.getAsJsonObject("data");
        if (data == null || !data.has("image/png")) return null;
        byte[] bytes = Base64.getMimeDecoder().decode(multiline(data.get("image/png")));
        try (var stream = ImageIO.createImageInputStream(new ByteArrayInputStream(bytes))) {
            var readers = ImageIO.getImageReadersByFormatName("png");
            if (!readers.hasNext()) throw new IOException("No PNG reader is available.");
            var reader = readers.next();
            try {
                reader.setInput(stream);
                if ((long) reader.getWidth(0) * reader.getHeight(0) > Math.min(availablePixels, 4_000_000L))
                    throw new IOException("The saved image is too large to preview.");
                return reader.read(0);
            } finally {
                reader.dispose();
            }
        }
    }

    static String outputText(JsonObject output) {
        return switch (value(output, "output_type")) {
            case "stream" -> multiline(output.get("text"));
            case "error" -> output.has("traceback") && output.getAsJsonArray("traceback").size() > 0
                    ? String.join("\n", output.getAsJsonArray("traceback").asList().stream()
                            .map(JsonElement::getAsString).toList())
                    : value(output, "ename") + ": " + value(output, "evalue");
            default -> value(output.getAsJsonObject("data"), "text/plain");
        };
    }

    static String value(JsonObject object, String key) {
        return object == null ? "" : multiline(object.get(key));
    }

    private static String multiline(JsonElement value) {
        if (value == null || value.isJsonNull()) return "";
        if (!value.isJsonArray()) return value.getAsString();
        var text = new StringBuilder();
        for (var part : value.getAsJsonArray()) text.append(part.getAsString());
        return text.toString();
    }
}
