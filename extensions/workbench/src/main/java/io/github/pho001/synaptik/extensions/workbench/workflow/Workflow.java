package io.github.pho001.synaptik.extensions.workbench.workflow;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonParseException;
import com.google.gson.Strictness;
import io.github.pho001.synaptik.extensions.workbench.io.AtomicFiles;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.WireRoutes;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.UUID;

/** An editable signal workflow and its versioned file format. */
public final class Workflow {
    public static final String EXTENSION = ".workflow.json";
    private static final int MAX_FILE_BYTES = 1024 * 1024;
    private static final int MAX_BLOCKS = 256;
    private static final int FILE_VERSION = 2;
    private static final Gson JSON = new GsonBuilder().setPrettyPrinting().setStrictness(Strictness.STRICT).create();

    enum Type {
        SIGNAL("Sampled signal"), STEREO("Stereo"), MONO("Mono"), HZ("Hz"), LAG("Lag (samples)"),
        COMPLEX_SPECTRUM("Complex spectrum"), TIME_FREQUENCY("Time–frequency data"), FREQUENCY_DATA("Spectrum or STFT"), LTI_MODEL("LTI model"),
        FILTER("Filter coefficients"), EVENTS("Peak events"), REAL_TRANSFORM("Real transform coefficients"),
        TENSOR("Tensor"), SIGNAL_OR_TENSOR("Signal or tensor"), IMAGE("Image"), DATASET("Dataset"), AUDIO_DATASET("Labeled WAV files"), MODEL("Model"), TABLE("Table"),
        CHARACTER_BATCHES("Character batches"), VOCABULARY("Character vocabulary"), TRAINING_DATA("Dataset or character batches"),
        CHECKPOINT("Training checkpoint"), TRAINING_SOURCE("Model or checkpoint"), VALUE("Workflow value");

        final String label;
        Type(String label) { this.label = label; }

        boolean scalar() { return this == HZ || this == LAG; }
        boolean signal() { return this == SIGNAL || this == STEREO || this == MONO; }

        boolean accepts(Type actual) {
            if (actual == null) return false;
            if (this == VALUE || actual == VALUE) return true;
            if (this == actual) return true;
            if (this == SIGNAL_OR_TENSOR) return actual.signal() || actual == TENSOR;
            if (actual == SIGNAL_OR_TENSOR) return signal() || this == TENSOR;
            if (this == TRAINING_SOURCE) return actual == MODEL || actual == CHECKPOINT;
            if (this == TRAINING_DATA) return actual == DATASET || actual == CHARACTER_BATCHES;
            if (signal() && actual.signal()) return this == SIGNAL || actual == SIGNAL;
            return this == FREQUENCY_DATA && (actual == COMPLEX_SPECTRUM || actual == TIME_FREQUENCY)
                    || actual == FREQUENCY_DATA && (this == COMPLEX_SPECTRUM || this == TIME_FREQUENCY);
        }
    }

    record Port(String id, String name, Type type, boolean required) {
        Port(String id, String name, Type type) { this(id, name, type, true); }
    }

    public record Block(String id, WorkflowCatalog kind, int x, int y, String file, Map<String, String> parameters) {
        public Block {
            Objects.requireNonNull(kind, "block kind");
            Objects.requireNonNull(file, "file");
            if (!file.isBlank()) Path.of(file);
            if (id == null || !id.matches("[A-Za-z0-9_-]{1,64}"))
                throw new IllegalArgumentException("Invalid block identifier.");
            if (x < 0 || y < 0 || x > 100_000 || y > 100_000)
                throw new IllegalArgumentException("Block position is outside the canvas.");
            parameters = kind.options(parameters);
        }

        String inputName(int input) {
            String key = switch (kind) {
                case SUBWORKFLOW -> bindingKey("inputName", input);
                case INFERENCE -> input == 0 ? "" : "input" + input;
                default -> "";
            };
            return portName(key, kind.inputs.get(input).name());
        }

        String outputName(Port output) {
            int position = kind.outputs.indexOf(output) + 1;
            String key = switch (kind) {
                case SUBWORKFLOW -> bindingKey("outputName", position - 1);
                case INFERENCE -> "output" + position;
                default -> "";
            };
            return portName(key, output.name());
        }

        private String portName(String key, String fallback) {
            var name = parameters.getOrDefault(key, "").strip();
            return name.isEmpty() ? fallback : name;
        }

        private static String bindingKey(String key, int index) { return index == 0 ? key : key + (index + 1); }
        String inputBinding(int index) { return parameters.get(bindingKey("inputName", index)).strip(); }
        String outputBinding(int index) { return parameters.get(bindingKey("outputName", index)).strip(); }

        String outputLabel(String output) {
            return kind.outputs.size() > 1 ? kind.label + " · " + outputName(kind.outputPort(output)) : kind.label;
        }

        Block moveTo(int left, int top) { return new Block(id, kind, left, top, file, parameters); }
        Block withFile(String path) { return new Block(id, kind, x, y, path, parameters); }
        Block withParameters(Map<String, String> options) { return new Block(id, kind, x, y, file, options); }
        public boolean loadsModel() { return kind == WorkflowCatalog.LOAD_MODEL; }
        public boolean repairsOnnxBatch() { return WorkflowModels.repairsOnnxBatch(this); }
        double frequency() { return Double.parseDouble(parameters.get("frequency")); }
        double quality() { return Double.parseDouble(parameters.get("quality")); }
        Block withNotch(double hz, double q) { return withParameters(notchParameters(hz, q)); }
    }

    record Wire(String from, String output, String to, int input) {
        Wire(String from, String to, int input) { this(from, "signal", to, input); }
    }

    record ManualRoute(Wire wire, List<WireRoutes.Bend> bends) {
        ManualRoute {
            Objects.requireNonNull(wire, "route connection");
            bends = List.copyOf(bends);
            if (bends.isEmpty()) throw new IllegalArgumentException("A manual route needs a bend.");
        }
    }

    record Snapshot(List<Block> blocks, List<Wire> wires, boolean vertical, List<ManualRoute> routes) {
        Snapshot {
            blocks = List.copyOf(blocks);
            wires = List.copyOf(wires);
            routes = List.copyOf(routes);
        }

        Snapshot absoluteFiles(Path base) {
            var resolved = blocks.stream().map(block -> block.file().isBlank() ? block
                    : block.withFile(base.resolve(block.file()).normalize().toString())).toList();
            return new Snapshot(resolved, wires, vertical, routes);
        }
    }

    private record SavedBlock(String id, String kind, int x, int y, String file, Double frequency, Double quality,
                              Map<String, String> parameters) {}
    private record SavedWire(String from, String to, Integer input, String inputPort, String outputPort) {}
    private record SavedRoute(SavedWire wire, List<WireRoutes.Bend> bends) {}
    private record SavedGraph(int version, List<SavedBlock> blocks, List<SavedWire> wires, boolean vertical,
                              List<SavedRoute> routes) {}

    private final Map<String, Block> blocks = new LinkedHashMap<>();
    private final List<Wire> wires = new ArrayList<>();
    private final Map<Wire, ManualRoute> routes = new LinkedHashMap<>();
    private boolean vertical;

    public static Workflow read(Path file) throws IOException {
        try (var input = Files.newInputStream(file)) {
            var bytes = input.readNBytes(MAX_FILE_BYTES + 1);
            if (bytes.length > MAX_FILE_BYTES) throw new IOException("Workflow exceeds 1 MiB.");
            var saved = JSON.fromJson(StandardCharsets.UTF_8.newDecoder().decode(java.nio.ByteBuffer.wrap(bytes)).toString(), SavedGraph.class);
            if (saved == null) throw new IOException("Empty workflow.");
            boolean legacy = saved.version() == 1;
            if (!legacy && saved.version() != FILE_VERSION) throw new IOException("Unsupported workflow version.");
            var document = new Workflow();
            document.vertical = saved.vertical();
            var legacyFrequencies = new LinkedHashMap<String, Double>();
            for (var block : saved.blocks()) {
                var kind = legacy ? WorkflowCatalog.valueOf(block.kind()) : WorkflowCatalog.byId(block.kind());
                var options = block.parameters() == null ? Map.<String, String>of() : block.parameters();
                if (legacy) {
                    if (!positive(block.frequency()) || !positive(block.quality()))
                        throw new IllegalArgumentException("Frequency and Q must be positive finite numbers.");
                    legacyFrequencies.put(block.id(), block.frequency());
                    options = kind == WorkflowCatalog.NOTCH ? notchParameters(block.frequency(), block.quality()) : Map.of();
                } else if (block.kind().equals("ml.resumeTraining")) {
                    options = new LinkedHashMap<>(options);
                    options.put(WorkflowLearning.RUN_MODE, WorkflowLearning.RESUME_RUN);
                }
                document.add(new Block(block.id(), kind, block.x(), block.y(), block.file(), options));
            }
            for (var stored : saved.wires()) {
                var wire = document.loadWire(stored, legacy);
                if (document.incoming(wire.to(), wire.input()) != null)
                    throw new IllegalArgumentException("An input has more than one connection.");
                document.connect(wire, legacy, true);
            }
            if (saved.routes() != null) {
                for (var route : saved.routes()) {
                    var wire = document.loadWire(route.wire(), legacy);
                    if (!wire.equals(document.incoming(wire.to(), wire.input()))
                            || document.routes.putIfAbsent(wire, new ManualRoute(wire, route.bends())) != null)
                        throw new IllegalArgumentException("Manual route must identify a unique connection.");
                }
            }
            if (legacy) {
                for (var wire : List.copyOf(document.wires)) {
                    var source = document.block(wire.from());
                    var target = document.block(wire.to());
                    if (!legacyFrequency(source, target, wire.input())) continue;
                    document.update(target.withNotch(legacyFrequencies.get(source.id()), target.quality()));
                    document.disconnect(wire.to(), wire.input());
                }
            }
            document.moveLegacyCheckpointFilesToModel();
            return document;
        } catch (IllegalArgumentException | JsonParseException | NullPointerException error) {
            throw new IOException("Invalid workflow. " + error.getMessage(), error);
        }
    }

    static void write(Path file, Snapshot saved) throws IOException {
        var kinds = new LinkedHashMap<String, WorkflowCatalog>();
        var blocks = new ArrayList<SavedBlock>();
        for (var block : saved.blocks()) {
            kinds.put(block.id(), block.kind());
            blocks.add(new SavedBlock(block.id(), block.kind().id, block.x(), block.y(), block.file(), null, null,
                    block.parameters()));
        }
        var wires = saved.wires().stream().map(wire -> saveWire(wire, kinds)).toList();
        var routes = saved.routes().stream().map(route -> new SavedRoute(saveWire(route.wire(), kinds), route.bends())).toList();
        var bytes = (JSON.toJson(new SavedGraph(FILE_VERSION, blocks, wires, saved.vertical(), routes)) + "\n")
                .getBytes(StandardCharsets.UTF_8);
        if (bytes.length > MAX_FILE_BYTES) throw new IOException("Workflow exceeds 1 MiB.");
        AtomicFiles.replace(file, temp -> Files.write(temp, bytes));
    }

    private Wire loadWire(SavedWire wire, boolean legacy) {
        if (legacy) return new Wire(wire.from(), wire.to(), wire.input());
        var from = block(wire.from());
        var to = block(wire.to());
        var output = from != null && from.kind() == WorkflowCatalog.LOAD_MODEL && "checkpoint".equals(wire.outputPort())
                ? "model" : wire.outputPort();
        if (from == null || to == null || from.kind().outputPort(output) == null)
            throw new IllegalArgumentException("Unknown workflow port.");
        return new Wire(wire.from(), output, wire.to(), to.kind().inputIndex(wire.inputPort()));
    }

    private void moveLegacyCheckpointFilesToModel() {
        for (var block : List.copyOf(blocks.values())) {
            if (block.kind() != WorkflowCatalog.TRAIN || block.file().isBlank() || blocks.size() >= MAX_BLOCKS) continue;
            var id = UUID.nameUUIDFromBytes(("checkpoint for " + block.id()).getBytes(StandardCharsets.UTF_8)).toString();
            if (blocks.containsKey(id)) id = UUID.randomUUID().toString();
            int left = vertical ? block.x() : Math.max(0, block.x() - 180);
            int top = vertical ? Math.max(0, block.y() - 95) : block.y();
            var model = add(new Block(id, WorkflowCatalog.LOAD_MODEL, left, top, block.file(), Map.of()));
            var options = new LinkedHashMap<>(block.parameters());
            options.put(WorkflowLearning.RUN_MODE, WorkflowLearning.RESUME_RUN);
            update(block.withFile("").withParameters(options));
            connect(model.id(), "model", block.id(), 0);
        }
    }

    private static SavedWire saveWire(Wire wire, Map<String, WorkflowCatalog> kinds) {
        return new SavedWire(wire.from(), wire.to(), null, kinds.get(wire.to()).inputs.get(wire.input()).id(),
                wire.output());
    }

    private static boolean positive(Double value) { return value != null && Double.isFinite(value) && value > 0; }

    private static Map<String, String> notchParameters(double hz, double q) {
        return Map.of("frequency", Double.toString(hz), "quality", Double.toString(q));
    }

    Snapshot snapshot() {
        return new Snapshot(List.copyOf(blocks.values()), List.copyOf(wires), vertical, List.copyOf(routes.values()));
    }

    void restore(Snapshot snapshot) {
        blocks.clear();
        snapshot.blocks().forEach(block -> blocks.put(block.id(), block));
        wires.clear();
        wires.addAll(snapshot.wires());
        routes.clear();
        snapshot.routes().forEach(route -> routes.put(route.wire(), route));
        vertical = snapshot.vertical();
    }

    boolean vertical() { return vertical; }

    void setVertical(boolean vertical) { this.vertical = vertical; }

    ManualRoute route(Wire wire) { return routes.get(wire); }

    void setRoute(ManualRoute route) { routes.put(route.wire(), route); }

    void clearRoutes() { routes.clear(); }

    Block block(String id) { return blocks.get(id); }

    Block add(WorkflowCatalog kind, int x, int y) {
        return add(kind, x, y, Map.of());
    }

    Block add(WorkflowCatalog kind, int x, int y, Map<String, String> parameters) {
        return add(new Block(UUID.randomUUID().toString(), kind, x, y, "", parameters));
    }

    private Block add(Block block) {
        if (blocks.size() >= MAX_BLOCKS) throw new IllegalArgumentException("A workflow can contain up to 256 blocks.");
        if (blocks.putIfAbsent(block.id(), block) != null) throw new IllegalArgumentException("Duplicate block identifier.");
        return block;
    }

    void update(Block block) {
        if (blocks.replace(block.id(), block) == null) throw new IllegalArgumentException("Unknown block.");
    }

    void remove(String id) {
        blocks.remove(id);
        wires.removeIf(wire -> wire.from().equals(id) || wire.to().equals(id));
        routes.keySet().removeIf(wire -> wire.from().equals(id) || wire.to().equals(id));
    }

    Wire incoming(String to, int port) {
        return wires.stream().filter(wire -> wire.to().equals(to) && wire.input() == port).findFirst().orElse(null);
    }

    void disconnect(String to, int port) {
        var wire = incoming(to, port);
        if (wire != null) {
            wires.remove(wire);
            routes.remove(wire);
        }
    }

    void connect(String from, String to, int port) {
        connect(new Wire(from, to, port), false, false);
    }

    void connect(String from, String output, String to, int input) {
        connect(new Wire(from, output, to, input), false, false);
    }

    private void connect(Wire wire, boolean legacy, boolean loading) {
        var source = block(wire.from());
        var target = block(wire.to());
        int port = wire.input();
        if (source == null || target == null || port < 0 || port >= target.kind().inputs.size())
            throw new IllegalArgumentException("Unknown workflow port.");
        var expected = target.kind().inputs.get(port);
        var output = source.kind().outputPort(wire.output());
        if ((output == null || !expected.type().accepts(loading ? output.type() : outputType(wire.from(), wire.output())))
                && !(legacy && legacyFrequency(source, target, port)))
            throw new IllegalArgumentException("Connect a " + expected.type().label + " output to " + expected.name() + ".");
        if (upstream(wire.from()).contains(wire.to()))
            throw new IllegalArgumentException("This connection would create a cycle.");
        if (wire.equals(incoming(wire.to(), port))) return;
        disconnect(wire.to(), port);
        wires.add(wire);
    }

    Type outputType(String block, String port) {
        var definition = this.block(block);
        var kind = definition.kind();
        if (kind == WorkflowCatalog.CHANNEL_MAP)
            return switch (definition.parameters().get("mode")) {
                case "Swap", "Duplicate mono" -> Type.STEREO;
                default -> Type.MONO;
            };
        if (kind == WorkflowCatalog.WAV)
            return switch (definition.parameters().getOrDefault("channels", "Stereo")) {
                case "Mono" -> Type.MONO;
                case "Auto" -> Type.SIGNAL;
                default -> Type.STEREO;
            };
        var type = kind.outputPort(port).type();
        var input = incoming(block, 0);
        if (kind == WorkflowCatalog.CAST && input != null) {
            var source = outputType(input.from(), input.output());
            return source.signal() || source == Type.TENSOR ? source : Type.SIGNAL_OR_TENSOR;
        }
        if (kind == WorkflowCatalog.SUBWORKFLOW && port.equals("value") && input != null
                && outputType(input.from(), input.output()) == Type.AUDIO_DATASET) return Type.DATASET;
        if (type == Type.FREQUENCY_DATA && input != null) return outputType(input.from(), input.output());
        if (type == Type.SIGNAL && input != null && kind.inputs.getFirst().type().signal()) {
            var source = outputType(input.from(), input.output());
            if (source.signal()) return source;
        }
        return type;
    }

    private static boolean legacyFrequency(Block source, Block target, int port) {
        return source.kind() == WorkflowCatalog.SPECTRUM && target.kind() == WorkflowCatalog.NOTCH && port == 1;
    }

    Set<String> affected(String id) { return reachable(id, true); }

    Set<String> upstream(String id) { return reachable(id, false); }

    private Set<String> reachable(String id, boolean downstream) {
        var found = new HashSet<String>();
        var next = new ArrayDeque<String>();
        next.add(id);
        while (!next.isEmpty()) {
            var current = next.removeFirst();
            if (!found.add(current)) continue;
            for (var wire : wires) {
                var start = downstream ? wire.from() : wire.to();
                if (start.equals(current)) next.addLast(downstream ? wire.to() : wire.from());
            }
        }
        return found;
    }
}
