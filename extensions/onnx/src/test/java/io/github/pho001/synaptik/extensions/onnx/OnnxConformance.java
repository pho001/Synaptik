package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.ComplexTensorValue;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.MapValue;
import io.github.pho001.synaptik.execution.OptionalValue;
import io.github.pho001.synaptik.execution.SequenceValue;
import io.github.pho001.synaptik.execution.SparseTensorValue;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.execution.Value;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SparseTensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxStructuredData.MapProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxStructuredData.OptionalProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxStructuredData.SequenceProto;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.List;
import java.util.HashSet;
import java.util.Map;
import java.util.regex.Pattern;

/** Measures native ONNX fixture execution and independent exported-model conformance. */
public final class OnnxConformance {
    private static final String[] STAGES = {
        "fixture_load", "import", "artifact", "native", "export", "checker", "reference", "reimport", "roundtrip"
    };
    // Shared with tools/reference.py: synaptik-onnx-v1 (atol=1e-7, NaNs equal, signed infinities exact).
    private static final String TOLERANCE = "synaptik-onnx-v1";
    // Same exact fixture allowlist as tools/reference.py; zero ratio and false mode still compare literally.
    private static final Pattern TRAINING_DROPOUT = Pattern.compile(
            "test_training_dropout(?:_default(?:_mask)?|_mask|_zero_ratio(?:_mask)?)?");
    private record Dataset(String name, List<Value> inputs, List<Value> outputs) {}
    private record DefaultPort(String name, int position) {}
    private record Fixture(ModelProto model, List<Dataset> datasets, boolean trainingDropout, OnnxRandomEvidence random) {}
    static final class UnsupportedFixture extends IllegalArgumentException {
        private static final long serialVersionUID = 1L;
        UnsupportedFixture(String message) { super(message); }
    }
    private static final class Result {
        final String[] states = new String[STAGES.length];
        final List<String> failures = new ArrayList<>();
        String stage = "passed";
        String policy = TOLERANCE;
        String datasets = "";
        String source = "not-run";
        String limitation = "";
        Result() { Arrays.fill(states, "not-run"); }
        void fail(int index, Exception failure) {
            states[index] = failure instanceof UnsupportedFixture ? "unsupported" : "failed";
            if (stage.equals("passed")) stage = STAGES[index];
            failures.add(STAGES[index] + ": " + failure);
        }
    }

    private OnnxConformance() {}

    public static void main(String[] args) throws IOException {
        if (args.length < 5 || args.length > 7 || Arrays.stream(args).limit(5).anyMatch(String::isBlank)
                || args.length == 7 && !args[6].equals("--require-pass"))
            throw new IllegalArgumentException("Usage: OnnxConformance CORPUS BACKEND REPORT PYTHON REFERENCE_SCRIPT [FIXTURE_REGEX [--require-pass]]");
        var root = Path.of(args[0]).toAbsolutePath().normalize();
        if (!Files.isDirectory(root)) throw new IllegalArgumentException("Corpus directory does not exist: " + root);
        var report = Path.of(args[2]).toAbsolutePath();
        var filter = Pattern.compile(args.length >= 6 ? args[5] : "");
        List<Path> models;
        try (var entries = Files.walk(root)) {
            models = entries.filter(path -> path.getFileName().toString().equals("model.onnx") && Files.isRegularFile(path))
                    .filter(path -> filter.matcher(root.relativize(path.getParent()).toString()).find()).sorted().toList();
        }
        if (models.isEmpty()) throw new IllegalArgumentException("No matching model.onnx fixtures in " + root);
        Files.createDirectories(report.getParent());
        String corpusHash = Files.isRegularFile(root.resolve("manifest.json")) ? sha256(root.resolve("manifest.json")) : "";
        String oracleIdentity = oracleEvidence(Path.of(args[4])).identity();
        String revision = experimentRevision();
        var scratch = Files.createTempDirectory("synaptik-onnx-conformance-");
        var nativeFile = scratch.resolve("native.synmodel");
        var export = scratch.resolve("export.onnx");
        int passed = 0;
        DeviceRuntime opened = null;
        RuntimeException runtimeFailure = null;
        try { opened = Runtimes.open(RuntimeConfiguration.cpu(args[1])); }
        catch (RuntimeException | LinkageError failure) { runtimeFailure = new IllegalStateException("Native runtime unavailable", failure); }
        var editorReport = report.resolveSibling("onnx-editor-" + args[1] + ".tsv");
        try (var runtime = opened; var rows = Files.newBufferedWriter(report);
             var edits = Files.newBufferedWriter(editorReport)) {
            edits.write("fixture\timport\tsource\tlimitation\ttwo_opens_ports_state\tnative\texport\treimport\troundtrip\tcorpus_sha256\n");
            rows.write("fixture\tstage\tdetail\t" + String.join("\t", STAGES)
                    + "\tmodel_sha256\tcorpus_sha256\tdataset\toracle\tsynaptik_revision\texport_profile\n");
            var execution = runtime == null ? null : Execution.on(runtime);
            for (var source : models) {
                var result = check(source, nativeFile, export, execution, runtimeFailure, args[3], args[4]);
                // Exports above the inline weight limit publish a fresh sidecar on each fixture.
                removeSidecars(scratch);
                if (result.stage.equals("passed")) passed++;
                String detail = (result.failures.isEmpty() ? result.policy : String.join("; ", result.failures))
                        .replaceAll("[\\r\\n\\t]+", " ");
                String hash;
                try { hash = sha256(source); }
                catch (IOException failure) { hash = ""; }
                var fixtureId = root.relativize(source.getParent()).toString().replaceAll("[\\r\\n\\t]+", " ");
                rows.write(fixtureId + "\t" + result.stage + "\t" + detail + "\t" + String.join("\t", result.states)
                        + "\t" + hash + "\t" + corpusHash + "\t" + result.datasets
                        + "\t" + ("passed".equals(result.states[5]) && "passed".equals(result.states[6]) ? oracleIdentity : "")
                        + "\t" + revision + "\t" + ("passed".equals(result.states[4]) ? "standard" : "") + "\n");
                rows.flush();
                edits.write(String.join("\t", fixtureId, result.states[1],
                        result.source, result.limitation, result.states[2], result.states[3], result.states[4],
                        result.states[7], result.states[8], corpusHash) + "\n");
                edits.flush();
            }
        } finally {
            try (var files = Files.newDirectoryStream(scratch)) {
                for (Path file : files) Files.delete(file);
            }
            Files.delete(scratch);
        }
        System.out.printf("%s: %d/%d fixtures passed. Report: %s%n", args[1], passed, models.size(), report);
        if (args.length == 7 && passed != models.size())
            throw new IllegalStateException("Conformance fixtures did not all pass; see " + report);
    }

    private static void removeSidecars(Path scratch) throws IOException {
        try (var sidecars = Files.newDirectoryStream(scratch, "onnx-weights-*.bin")) {
            for (var sidecar : sidecars) Files.delete(sidecar);
        }
    }

    private static String sha256(Path path) throws IOException {
        try {
            var digest = MessageDigest.getInstance("SHA-256");
            try (var input = Files.newInputStream(path)) {
                byte[] buffer = new byte[8192];
                for (int n; (n = input.read(buffer)) >= 0;) digest.update(buffer, 0, n);
            }
            return HexFormat.of().formatHex(digest.digest());
        } catch (NoSuchAlgorithmException impossible) { throw new AssertionError(impossible); }
    }

    record OracleEvidence(String scriptHash, String bundleHash) {
        String identity() { return "onnx-python-1.23.2:reference.py@sha256:" + scriptHash + "+bundle@sha256:" + bundleHash; }
        String marker() { return scriptHash + "\t" + experimentRevision() + "\t" + bundleHash; }
    }

    static OracleEvidence oracleEvidence(Path script) throws IOException {
        var path = script.toAbsolutePath();
        var scriptHash = sha256(path);
        try {
            var digest = MessageDigest.getInstance("SHA-256");
            updateOracleDigest(digest, "entrypoint", scriptHash);
            for (var helper : List.of("random_reference.py", "spatial_reference.py", "typed_reference.py")) {
                var source = path.resolveSibling(helper);
                if (Files.isRegularFile(source)) updateOracleDigest(digest, helper, sha256(source));
            }
            return new OracleEvidence(scriptHash, HexFormat.of().formatHex(digest.digest()));
        } catch (NoSuchAlgorithmException impossible) { throw new AssertionError(impossible); }
    }

    private static void updateOracleDigest(MessageDigest digest, String name, String hash) {
        digest.update(name.getBytes(StandardCharsets.US_ASCII));
        digest.update((byte) 0);
        digest.update(hash.getBytes(StandardCharsets.US_ASCII));
    }

    private static Result check(Path source, Path nativeFile, Path export, Execution execution,
                                RuntimeException runtimeFailure, String python, String script) {
        var result = new Result();
        int stage = 0;
        try {
            var fixture = fixture(source);
            result.datasets = String.join(",", fixture.datasets.stream().map(Dataset::name).toList());
            if (fixture.random != null) result.policy = OnnxRandomEvidence.POLICY;
            result.states[stage++] = "passed";
            var model = Onnx.read(source);
            checkPorts(model, fixture.model);
            result.states[stage++] = "passed";
            var original = model;
            var program = model.program();
            // Anonymous dimensions get fresh identities on decode. Compare their encoded relationships.
            var fingerprint = Artifacts.programFingerprint(program);
            if (program.source().isPresent()) result.source = "authored";
            else {
                result.source = program.structuredInference().isPresent() ? "structured" : "captured";
                if (program.statefulTraining().isPresent()) result.limitation = "stateful training algorithms";
                else if (program.structuredInference().isPresent()) result.limitation = "structured inference";
                else if (program.inputNames().isEmpty()) result.limitation = "no public data input";
                else if (fixture.model.getFunctionsCount() != 0) result.limitation = "local functions";
                else if (!OnnxAuthoring.supports(fixture.model.getGraph())) result.limitation = "unsupported operator family";
                else result.limitation = "unverified native block boundary";
            }
            for (int pass = 0; pass < 2; pass++) {
                Artifacts.save(nativeFile, model);
                var restored = Artifacts.load(nativeFile);
                var loaded = restored.program();
                if (!program.portNames().equals(loaded.portNames()) || !program.inputDefaults().equals(loaded.inputDefaults())
                        || !program.schema().equals(loaded.schema()) || program.source().isPresent() != loaded.source().isPresent()
                        || !fingerprint.equals(Artifacts.programFingerprint(loaded)))
                    throw new IllegalStateException("Public ports, defaults, schema, source presence or computation changed on open " + (pass + 1));
                checkPorts(restored, fixture.model);
                if (!original.storedValues().equals(restored.storedValues()))
                    throw new IllegalStateException("Text or sparse state changed on open " + (pass + 1));
                for (var entry : program.schema().entries()) {
                    if (original.state().data(entry.name()).mismatch(restored.state().data(entry.name())) != -1)
                        throw new IllegalStateException("State bytes changed on open " + (pass + 1) + ": " + entry.name());
                }
                model = pass == 0 && loaded.source().isPresent()
                        ? ModelRevision.open(restored).build(true).artifact() : restored;
            }
            result.states[stage++] = "passed";
            if (runtimeFailure != null) throw runtimeFailure;
            compare(execution, model, fixture);
            result.states[stage++] = "passed";
            Onnx.write(export, model);
            result.states[stage++] = "passed";
            for (; stage <= 6; stage++) {
                try {
                    oracle(python, script, stage == 5 ? "check" : "run", export, source);
                    result.states[stage] = "passed";
                } catch (IOException | RuntimeException failure) { result.fail(stage, failure); }
            }
            var imported = Onnx.read(export);
            checkPorts(imported, fixture.model);
            if (!model.program().portNames().equals(imported.program().portNames()))
                throw new IllegalStateException("Public port names/order changed");
            result.states[stage++] = "passed";
            compare(execution, imported, fixture);
            result.states[stage] = "passed";
        } catch (IOException | RuntimeException failure) { result.fail(stage, failure); }
        catch (LinkageError failure) { result.fail(stage, new IllegalStateException("Native linkage failure: " + failure, failure)); }
        return result;
    }

    private static String experimentRevision() {
        String revision = System.getProperty("synaptik.onnx.revision", "");
        if (!revision.isEmpty() && !revision.matches("[0-9a-fA-F]{40}"))
            throw new IllegalArgumentException("Expected a full Synaptik Git revision");
        return revision;
    }

    static void checkNativeExport(Path export, String contract) throws IOException {
        String python = System.getProperty("synaptik.onnx.oracle.python");
        if (python == null) return;
        String script = System.getProperty("synaptik.onnx.oracle.script");
        oracle(python, script, "native", export, Path.of(contract));
        System.out.println("onnx-native-evidence\t" + contract + "\t" + sha256(export)
                + "\t" + oracleEvidence(Path.of(script)).marker());
    }

    static void checkEarlyIrRoundTrip(int version, Path original, Path export) throws IOException {
        String python = System.getProperty("synaptik.onnx.oracle.python");
        if (python == null) return;
        String script = System.getProperty("synaptik.onnx.oracle.script");
        oracle(python, script, "early-ir", export, original);
        System.out.println("onnx-early-ir-evidence\t" + version + "\t" + sha256(original) + "\t" + sha256(export)
                + "\t" + oracleEvidence(Path.of(script)).marker());
    }

    static void checkPortableRoundTrip(Path original, Path export) throws IOException {
        String python = System.getProperty("synaptik.onnx.oracle.python");
        if (python != null)
            oracle(python, System.getProperty("synaptik.onnx.oracle.script"), "check", export, original);
    }

    static void checkReferenceContract(Path export, String contract) throws IOException {
        String python = System.getProperty("synaptik.onnx.oracle.python");
        if (python != null)
            oracle(python, System.getProperty("synaptik.onnx.oracle.script"), "native", export, Path.of(contract));
    }

    static void rejectNativeExport(Path export, String contract, String diagnostic) throws IOException {
        String python = System.getProperty("synaptik.onnx.oracle.python");
        if (python == null) return;
        try {
            oracle(python, System.getProperty("synaptik.onnx.oracle.script"), "native", export, Path.of(contract));
        } catch (IOException failure) {
            if (failure.getMessage().contains(diagnostic)) return;
            throw failure;
        }
        throw new AssertionError("Independent oracle accepted altered " + contract);
    }

    private static void oracle(String python, String script, String command, Path export, Path source) throws IOException {
        var process = new ProcessBuilder(python, script, command, export.toString(), source.toString())
                .redirectErrorStream(true).start();
        try {
            // Drain while running, retaining a bounded diagnostic, so verbose tool failures cannot exhaust memory.
            var diagnostic = new StringBuilder();
            try (var reader = process.inputReader()) {
                char[] buffer = new char[2048];
                for (int n; (n = reader.read(buffer)) >= 0;)
                    if (diagnostic.length() < 16384) diagnostic.append(buffer, 0, Math.min(n, 16384 - diagnostic.length()));
            }
            int exit = process.waitFor();
            if (exit == 3) throw new UnsupportedFixture(command + ": " + diagnostic);
            if (exit != 0) throw new IOException(command + " exited " + exit + ": " + diagnostic);
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted independent " + command, interrupted);
        } finally { process.destroyForcibly(); }
    }

    private static List<ValueInfoProto> inputs(ModelProto model) {
        var initializers = initializerNames(model);
        return model.getGraph().getInputList().stream()
                .filter(v -> model.getIrVersion() >= 4 || !initializers.contains(v.getName())).toList();
    }

    private static HashSet<String> initializerNames(ModelProto model) {
        var names = new HashSet<String>();
        model.getGraph().getInitializerList().forEach(t -> names.add(t.getName()));
        model.getGraph().getSparseInitializerList().forEach(t -> names.add(t.getValues().getName()));
        return names;
    }

    private static void checkPorts(ModelArtifact model, ModelProto source) {
        var ports = model.program().portNames().orElseThrow(() -> new IllegalStateException("Missing public port names"));
        var defaults = defaultPorts(model);
        var names = initializerNames(source);
        var declarations = inputs(source);
        var required = new ArrayList<String>(declarations.size() - defaults.size());
        int defaultIndex = 0;
        for (int position = 0; position < declarations.size(); position++) {
            var name = declarations.get(position).getName();
            if (source.getIrVersion() >= 4 && names.contains(name)) {
                if (defaultIndex >= defaults.size() || defaults.get(defaultIndex).position() != position
                        || !defaults.get(defaultIndex).name().equals(name))
                    throw new IllegalStateException("Public default input names/order differ from source");
                defaultIndex++;
            } else required.add(name);
        }
        if (defaultIndex != defaults.size() || !ports.inputs().equals(required)
                || !ports.outputs().equals(source.getGraph().getOutputList().stream().map(ValueInfoProto::getName).toList()))
            throw new IllegalStateException("Public input/output names/order differ from source");
    }

    private static List<DefaultPort> defaultPorts(ModelArtifact model) {
        var structured = model.program().structuredInference().orElse(null);
        if (structured == null)
            return model.program().inputDefaults().stream().map(input -> new DefaultPort(input.name(), input.position())).toList();
        var defaults = new ArrayList<DefaultPort>();
        for (var step : structured.root().steps()) {
            if (step instanceof StructuredGraph.Builtin input && input.kind() == StructuredGraph.Kind.DEFAULT_INPUT) {
                defaults.add(new DefaultPort(input.outputs().getFirst().name(), input.axis()));
            } else if (step instanceof StructuredGraph.StoredInput input && input.position() >= 0) {
                defaults.add(new DefaultPort(input.output().name(), input.position()));
            }
        }
        defaults.sort(java.util.Comparator.comparingInt(DefaultPort::position));
        return defaults;
    }

    private static Fixture fixture(Path source) throws IOException {
        ModelProto model;
        try (var input = Files.newInputStream(source)) { model = ModelProto.parseFrom(input); }
        if (!model.hasGraph()) throw new IOException("Missing graph");
        // These datasets exercise saved-state inference. Training transitions have their own fixtures.
        var datasets = new ArrayList<Dataset>();
        var publicInputs = inputs(model);
        var initializerNames = initializerNames(model);
        var required = publicInputs.stream().filter(port -> !initializerNames.contains(port.getName())).toList();
        try (var entries = Files.list(source.getParent())) {
            for (var directory : entries.filter(Files::isDirectory)
                    .filter(p -> p.getFileName().toString().startsWith("test_data_set_")).sorted().toList()) {
                if (directory.getFileName().toString().chars().anyMatch(c -> c == ',' || c == '\t' || c == '\r' || c == '\n'))
                    throw new IOException("Fixture has an unreportable dataset name");
                var supplied = required.size() != publicInputs.size()
                        && fixtureFiles(directory, "input_").equals(numbered("input_", required.size())) ? required : publicInputs;
                datasets.add(new Dataset(directory.getFileName().toString(), fixtureValues(directory, "input_", supplied),
                        fixtureValues(directory, "output_", model.getGraph().getOutputList())));
            }
        }
        if (datasets.isEmpty()) throw new IOException("Missing local datasets");
        return new Fixture(model, datasets, trainingDropoutFixture(source, model),
                OnnxRandomEvidence.classify(source, model, inputs(model)));
    }

    private static boolean trainingDropoutFixture(Path source, ModelProto model) {
        var directory = source.getParent();
        if (directory.getParent() == null || !directory.getParent().endsWith("node")
                || !TRAINING_DROPOUT.matcher(directory.getFileName().toString()).matches()) return false;
        var graph = model.getGraph();
        var ports = inputs(model);
        if (ports.size() != 3 || graph.getNodeCount() != 1
                || graph.getOutputCount() < 1 || graph.getOutputCount() > 2) return false;
        var node = graph.getNode(0);
        return node.getDomain().isEmpty() && node.getOpType().equals("Dropout")
                && node.getInputList().equals(ports.stream().map(ValueInfoProto::getName).toList())
                && node.getOutputList().equals(graph.getOutputList().stream().map(ValueInfoProto::getName).toList())
                && ports.get(0).getType().getTensorType().getElemType() == OnnxTensor.FLOAT32.number
                && ports.get(1).getType().getTensorType().getElemType() == OnnxTensor.FLOAT32.number
                && ports.get(2).getType().getTensorType().getElemType() == OnnxTensor.BOOL.number;
    }

    private static HashSet<String> numbered(String prefix, int size) {
        var names = new HashSet<String>();
        for (int i = 0; i < size; i++) names.add(prefix + i + ".pb");
        return names;
    }

    private static java.util.Set<String> fixtureFiles(Path directory, String prefix) throws IOException {
        try (var files = Files.list(directory)) {
            return files.filter(p -> p.getFileName().toString().startsWith(prefix) && p.getFileName().toString().endsWith(".pb"))
                    .map(p -> p.getFileName().toString()).collect(java.util.stream.Collectors.toSet());
        }
    }

    static List<Value> fixtureValues(Path directory, String prefix, List<ValueInfoProto> declarations) throws IOException {
        var expected = numbered(prefix, declarations.size());
        var actual = fixtureFiles(directory, prefix);
        if (!actual.equals(expected)) throw new IOException(directory + ": " + prefix + " arity/numbering differs; expected " + expected + ", got " + actual);
        var values = new ArrayList<Value>(declarations.size());
        for (int i = 0; i < declarations.size(); i++) {
            var info = declarations.get(i);
            if (!info.hasType() || info.getType().getValueCase().getNumber() == 0)
                throw new IOException("Missing value type declaration for " + info.getName());
            if (info.getType().hasOpaqueType())
                throw new UnsupportedFixture("Native fixture value type for " + info.getName() + ": " + info.getType().getValueCase());
            var file = directory.resolve(prefix + i + ".pb");
            try (var input = Files.newInputStream(file)) {
                var type = OnnxValueTypes.read(info.getType());
                var data = switch (valueCode(type)) {
                    case 1 -> tensor(file, type, TensorProto.parseFrom(input), info.getName());
                    case 2 -> sparse(file, (ValueType.SparseTensor) type, SparseTensorProto.parseFrom(input), info.getName());
                    case 3 -> {
                        var proto = SequenceProto.parseFrom(input);
                        checkName(file, proto.getName(), info.getName());
                        yield sequence(file, (ValueType.Sequence) type, proto);
                    }
                    case 4 -> {
                        var proto = MapProto.parseFrom(input);
                        checkName(file, proto.getName(), info.getName());
                        yield map(file, (ValueType.Associative) type, proto);
                    }
                    case 5 -> {
                        var proto = OptionalProto.parseFrom(input);
                        checkName(file, proto.getName(), info.getName());
                        yield optional(file, (ValueType.OptionalValue) type, proto);
                    }
                    default -> throw new AssertionError(type);
                };
                values.add(data);
            }
        }
        return values;
    }

    private static void checkName(Path file, String actual, String expected) throws IOException {
        if (!actual.isEmpty() && !actual.equals(expected)) throw new IOException(file + ": port name differs from " + expected);
    }

    private static Value tensor(Path file, ValueType type, TensorProto tensor, String name) throws IOException {
        if (name != null) checkName(file, tensor.getName(), name);
        if (tensor.getDataLocation() != TensorProto.DataLocation.DEFAULT || tensor.getExternalDataCount() != 0)
            throw new UnsupportedFixture(file + ": external tensor data are not loaded by the native fixture decoder: " + tensor.getExternalDataList());
        if (tensor.getDataType() != OnnxValueTypes.dtype(type)) throw new IOException(file + ": declared dtype differs");
        var shape = OnnxValueLiterals.shape(tensor);
        if (!type.accepts(OnnxValueTypes.withShape(type, shape))) throw new IOException(file + ": declared shape differs");
        return switch (type) {
            case ValueType.Text ignored -> StringTensorValue.of(shape, OnnxValueLiterals.strings(tensor));
            case ValueType.Complex complex -> {
                var storage = OnnxValueLiterals.complexStorage(new ValueType.Complex(complex.precision(), shape));
                byte[] data = OnnxValueLiterals.complexBytes(tensor, storage, null);
                yield ComplexTensorValue.of(complex.precision(), shape, HostValue.readFrom(storage,
                        new ByteArrayInputStream(data), ByteOrder.nativeOrder()));
            }
            case ValueType.Tensor dense -> {
                var descriptor = dense.descriptor().withShape(shape);
                byte[] data = OnnxTensor.of(descriptor).initializer(tensor, Onnx.tensorBytes(descriptor));
                yield HostValue.readFrom(descriptor, new ByteArrayInputStream(data), ByteOrder.nativeOrder());
            }
            default -> throw new AssertionError(type);
        };
    }

    private static SparseTensorValue sparse(Path file, ValueType.SparseTensor type, SparseTensorProto proto, String name) throws IOException {
        if (name != null) checkName(file, proto.getValues().getName(), name);
        var layout = OnnxSparse.read(proto);
        if (!type.accepts(layout.type())) throw new IOException(file + ": declared sparse type differs");
        var packed = Shape.of(layout.count());
        var index = OnnxTensor.INT64.descriptor(packed);
        var stored = OnnxValueTypes.readTensor(proto.getValues().getDataType(), packed);
        return SparseTensorValue.of(layout.type(), HostValue.readFrom(index,
                        new ByteArrayInputStream(OnnxValueLiterals.flatIndices(layout, proto.getIndices(), null)), ByteOrder.nativeOrder()),
                tensor(file, stored, proto.getValues(), null));
    }

    private static MapValue map(Path file, ValueType.Associative type, MapProto proto) throws IOException {
        if (proto.getKeyType() != OnnxValueTypes.key(type.key()) || !proto.hasValues() || !proto.getUnknownFields().asMap().isEmpty())
            throw new IOException(file + ": invalid map type");
        List<?> keys;
        if (type.key() == ValueType.KeyType.STRING && proto.getKeysCount() == 0)
            keys = proto.getStringKeysList().stream().map(OnnxValueLiterals::text).toList();
        else if (type.key() != ValueType.KeyType.STRING && proto.getStringKeysCount() == 0) keys = proto.getKeysList();
        else throw new IOException(file + ": invalid map key payload");
        var data = sequence(file, new ValueType.Sequence(type.element()), proto.getValues()).elements();
        if (keys.size() != data.size()) throw new IOException(file + ": map key/value arity differs");
        var entries = new java.util.LinkedHashMap<Object, Value>();
        for (int i = 0; i < data.size(); i++) if (entries.putIfAbsent(keys.get(i), data.get(i)) != null)
            throw new IOException(file + ": duplicate map key");
        return MapValue.of(type, entries);
    }

    private static SequenceValue sequence(Path file, ValueType.Sequence type, SequenceProto proto) throws IOException {
        if (proto.getElemType() != valueCode(type.element()) || !proto.getUnknownFields().asMap().isEmpty())
            throw new IOException(file + ": sequence protobuf element type differs");
        var values = new ArrayList<Value>();
        int count = proto.getTensorValuesCount() + proto.getSparseTensorValuesCount() + proto.getSequenceValuesCount()
                + proto.getMapValuesCount() + proto.getOptionalValuesCount();
        switch (proto.getElemType()) {
            case 1 -> { for (var item : proto.getTensorValuesList()) values.add(tensor(file, type.element(), item, null)); }
            case 2 -> { for (var item : proto.getSparseTensorValuesList()) values.add(sparse(file, (ValueType.SparseTensor) type.element(), item, null)); }
            case 3 -> { for (var item : proto.getSequenceValuesList()) values.add(sequence(file, (ValueType.Sequence) type.element(), item)); }
            case 4 -> { for (var item : proto.getMapValuesList()) values.add(map(file, (ValueType.Associative) type.element(), item)); }
            case 5 -> { for (var item : proto.getOptionalValuesList()) values.add(optional(file, (ValueType.OptionalValue) type.element(), item)); }
            default -> throw new AssertionError(type);
        }
        if (count != values.size()) throw new IOException(file + ": unexpected sequence values");
        return SequenceValue.of(type.element(), values);
    }

    private static OptionalValue optional(Path file, ValueType.OptionalValue type, OptionalProto proto) throws IOException {
        int present = (proto.hasTensorValue() ? 1 : 0) + (proto.hasSequenceValue() ? 1 : 0)
                + (proto.hasOptionalValue() ? 1 : 0) + (proto.hasMapValue() ? 1 : 0) + (proto.hasSparseTensorValue() ? 1 : 0);
        if (!proto.getUnknownFields().asMap().isEmpty()) throw new IOException(file + ": unexpected optional protobuf fields");
        if (proto.getElemType() == 0 && present == 0) return OptionalValue.empty(type.element());
        var element = type.element();
        if (proto.getElemType() != valueCode(element) || present != 1)
            throw new IOException(file + ": optional protobuf element type differs");
        Value value = switch (proto.getElemType()) {
            case 1 -> proto.hasTensorValue() ? tensor(file, element, proto.getTensorValue(), null) : null;
            case 2 -> proto.hasSparseTensorValue() ? sparse(file, (ValueType.SparseTensor) element, proto.getSparseTensorValue(), null) : null;
            case 3 -> proto.hasSequenceValue() ? sequence(file, (ValueType.Sequence) element, proto.getSequenceValue()) : null;
            case 4 -> proto.hasMapValue() ? map(file, (ValueType.Associative) element, proto.getMapValue()) : null;
            case 5 -> proto.hasOptionalValue() ? optional(file, (ValueType.OptionalValue) element, proto.getOptionalValue()) : null;
            default -> throw new AssertionError(type);
        };
        if (value == null) throw new IOException(file + ": optional protobuf payload differs");
        return OptionalValue.of(element, value);
    }

    private static int valueCode(ValueType type) {
        return switch (type) {
            case ValueType.Tensor ignored -> 1;
            case ValueType.Text ignored -> 1;
            case ValueType.Complex ignored -> 1;
            case ValueType.SparseTensor ignored -> 2;
            case ValueType.Sequence ignored -> 3;
            case ValueType.Associative ignored -> 4;
            case ValueType.OptionalValue ignored -> 5;
        };
    }

    private static void compare(Execution execution, ModelArtifact model, Fixture fixture) {
        var defaults = defaultPorts(model);
        try (var session = execution.load(model).compileInference()) {
            int requiredCount = model.program().portNames().orElseThrow().inputs().size();
            for (var dataset : fixture.datasets) {
                List<Value> required = dataset.inputs;
                Map<String, Value> overrides = Map.of();
                if (dataset.inputs.size() > requiredCount) {
                    required = new ArrayList<>(requiredCount);
                    overrides = new HashMap<>();
                    int nextDefault = 0;
                    for (int position = 0; position < dataset.inputs.size(); position++) {
                        if (nextDefault < defaults.size() && defaults.get(nextDefault).position() == position)
                            overrides.put(defaults.get(nextDefault++).name(), dataset.inputs.get(position));
                        else required.add(dataset.inputs.get(position));
                    }
                }
                if (model.program().structuredInference().isPresent()) {
                    var actual = session.runValues(required, overrides);
                    if (actual.size() != dataset.outputs.size()) throw new IllegalStateException("Output arity differs");
                    for (int i = 0; i < actual.size(); i++) compareValue(i, dataset.outputs.get(i), actual.get(i));
                    continue;
                }
                var tensorOverrides = new HashMap<String, HostValue>();
                overrides.forEach((name, value) -> tensorOverrides.put(name, (HostValue) value));
                var actual = session.run(required.stream().map(HostValue.class::cast).toList(), tensorOverrides);
                var inputs = dataset.inputs;
                if (actual.size() != dataset.outputs.size()) throw new IllegalStateException("Output arity differs");
                if (fixture.random != null) {
                    checkDescriptor(0, (HostValue) dataset.outputs.getFirst(), actual.getFirst());
                    fixture.random.compare(inputs.stream().map(HostValue.class::cast).toList(), actual.getFirst());
                    continue;
                }
                if (fixture.trainingDropout && ((HostValue) inputs.get(2)).toByteArray()[0] != 0) {
                    float ratio = ((HostValue) inputs.get(1)).toFloatArray()[0];
                    if (ratio > 0 && ratio < 1) {
                        for (int i = 0; i < actual.size(); i++) checkDescriptor(i, (HostValue) dataset.outputs.get(i), actual.get(i));
                        compareTrainingDropout((HostValue) inputs.getFirst(), ratio, actual);
                        continue;
                    }
                }
                for (int i = 0; i < actual.size(); i++) compareOutput(i, (HostValue) dataset.outputs.get(i), actual.get(i));
            }
        }
    }

    private static void compareValue(int output, Value expected, Value actual) {
        switch (expected) {
            case HostValue tensor when actual instanceof HostValue result -> compareOutput(output, tensor, result);
            case StringTensorValue text when actual instanceof StringTensorValue result -> {
                if (!text.type().equals(result.type()) || !text.strings().equals(result.strings()))
                    throw new IllegalStateException("Output " + output + " string tensor differs");
            }
            case ComplexTensorValue complex when actual instanceof ComplexTensorValue result -> {
                if (!complex.type().equals(result.type())) throw new IllegalStateException("Output " + output + " complex type differs");
                compareOutput(output, complex.interleaved(), result.interleaved());
            }
            case SparseTensorValue sparse when actual instanceof SparseTensorValue result -> {
                if (!sparse.type().equals(result.type())) throw new IllegalStateException("Output " + output + " sparse type differs");
                compareOutput(output, sparse.indices(), result.indices());
                compareValue(output, sparse.storedValues(), result.storedValues());
            }
            case MapValue map when actual instanceof MapValue result -> {
                if (map.type().key() != result.type().key() || !map.entries().keySet().equals(result.entries().keySet()))
                    throw new IllegalStateException("Output " + output + " map keys differ");
                map.entries().forEach((key, value) -> compareValue(output, value, result.entries().get(key)));
            }
            case SequenceValue sequence when actual instanceof SequenceValue result -> {
                if (sequence.elements().size() != result.elements().size())
                    throw new IllegalStateException("Output " + output + " sequence length differs");
                for (int i = 0; i < sequence.elements().size(); i++)
                    compareValue(output, sequence.elements().get(i), result.elements().get(i));
            }
            case OptionalValue optional when actual instanceof OptionalValue result -> {
                if (optional.value().isPresent() != result.value().isPresent())
                    throw new IllegalStateException("Output " + output + " optional presence differs");
                if (optional.value().isPresent()) compareValue(output, optional.value().orElseThrow(), result.value().orElseThrow());
            }
            default -> throw new IllegalStateException("Output " + output + " value kind differs");
        }
    }

    /** Compares the transfer function and rate, not the fixture producer's RNG sequence. */
    static void compareTrainingDropout(HostValue input, float ratio, List<HostValue> actual) {
        float[] x = input.toFloatArray(), y = actual.getFirst().toFloatArray();
        byte[] mask = actual.size() == 2 ? actual.get(1).toByteArray() : null;
        if (!input.descriptor().equals(actual.getFirst().descriptor())
                || mask != null && (!input.descriptor().shape().equals(actual.get(1).descriptor().shape())
                    || actual.get(1).descriptor().dataType() != OnnxTensor.BOOL.type))
            throw new IllegalStateException("Dropout output dtype/shape differs");
        int sampled = 0, dropped = 0;
        for (int i = 0; i < x.length; i++) {
            if (!Float.isFinite(x[i])) throw new IllegalStateException("Expected finite Dropout fixture input");
            if (mask != null && mask[i] != 0 && mask[i] != 1) throw new IllegalStateException("Nonboolean Dropout mask");
            boolean keep = mask == null ? y[i] != 0 : mask[i] != 0;
            float scaled = (float) (x[i] / (1.0 - ratio));
            if (!keep || x[i] == 0) {
                if (y[i] != 0) throw new IllegalStateException("Expected zero Dropout output at element " + i);
            } else if (!Float.isFinite(y[i]) || Math.abs((double) scaled - y[i]) > 1e-7 + 1e-3 * Math.abs(scaled)) {
                throw new IllegalStateException("Incorrect Dropout scaling at element " + i);
            }
            if (mask != null || x[i] != 0) {
                sampled++;
                if (!keep) dropped++;
            }
        }
        // Allow independent RNGs: four binomial standard deviations around the expected number dropped.
        double mean = sampled * (double) ratio;
        if (Math.abs(dropped - mean) > 4 * Math.sqrt(mean * (1 - (double) ratio)))
            throw new IllegalStateException("Dropout rate differs: dropped " + dropped + "/" + sampled + ", ratio " + ratio);
    }

    private static void checkDescriptor(int output, HostValue expected, HostValue actual) {
        if (!expected.descriptor().equals(actual.descriptor()))
            throw new IllegalStateException("Output " + output + " expected " + expected.descriptor()
                    + ", got " + actual.descriptor());
    }

    static void compareOutput(int output, HostValue expected, HostValue actual) {
        checkDescriptor(output, expected, actual);
        var format = OnnxTensor.of(expected.descriptor());
        var want = ByteBuffer.wrap(expected.toByteArray()).order(ByteOrder.nativeOrder());
        var got = ByteBuffer.wrap(actual.toByteArray()).order(ByteOrder.nativeOrder());
        double relative = switch (format) {
            case BFLOAT16 -> 0x1.0p-6;
            case FLOAT16 -> 0x1.0p-9;
            case FLOAT32, FLOAT64, FLOAT8E4M3FN, FLOAT8E4M3FNUZ, FLOAT8E5M2, FLOAT8E5M2FNUZ,
                 FLOAT4E2M1, FLOAT8E8M0, FLOAT6E2M3, FLOAT6E3M2 -> 1e-3;
            default -> 0;
        };
        if (relative == 0) {
            int mismatch = want.mismatch(got);
            if (mismatch >= 0) {
                int index = mismatch / format.width;
                int offset = index * format.width;
                throw new IllegalStateException("Output " + output + " (" + format + ") at element " + index + " expected "
                        + integralDisplay(format, want, offset) + ", got " + integralDisplay(format, got, offset));
            }
            return;
        }
        while (want.hasRemaining()) {
            double a = floating(format, want);
            double b = floating(format, got);
            if (!(a == b || Double.isNaN(a) && Double.isNaN(b)
                    || Double.isFinite(a) && Double.isFinite(b) && Math.abs(a - b) <= 1e-7 + relative * Math.abs(a)))
                throw new IllegalStateException("Output " + output + " at element " + (want.position() / format.width - 1)
                        + " expected " + a + ", got " + b + " (" + TOLERANCE + ")");
        }
    }

    private static String integralDisplay(OnnxTensor format, ByteBuffer bytes, int offset) {
        long value = integral(format, bytes, offset);
        return format == OnnxTensor.UINT64 ? Long.toUnsignedString(value) : Long.toString(value);
    }

    static long integral(OnnxTensor format, ByteBuffer bytes, int offset) {
        return switch (format) {
            case BOOL -> bytes.get(offset);
            case INT32, INT2, UINT2, INT4, UINT4, INT8, UINT8, INT16, UINT16 -> bytes.getInt(offset);
            case INT64, UINT32, UINT64 -> bytes.getLong(offset);
            default -> throw new IllegalArgumentException("Expected integer data, got " + format);
        };
    }

    static double floating(OnnxTensor format, ByteBuffer bytes) {
        return switch (format) {
            case FLOAT16 -> Float.float16ToFloat(bytes.getShort());
            case BFLOAT16 -> Float.intBitsToFloat(Short.toUnsignedInt(bytes.getShort()) << 16);
            case FLOAT32 -> bytes.getFloat();
            case FLOAT64 -> bytes.getDouble();
            case FLOAT8E4M3FN -> {
                int code = bytes.getInt();
                yield (code & 0x7f) == 0x7f ? Double.NaN : miniFloat(code, 4, 3, 7);
            }
            case FLOAT8E4M3FNUZ -> {
                int code = bytes.getInt();
                yield code == 0x80 ? Double.NaN : miniFloat(code, 4, 3, 8);
            }
            case FLOAT8E5M2 -> {
                int code = bytes.getInt();
                int mag = code & 0x7f;
                yield mag > 0x7c ? Double.NaN
                        : mag == 0x7c ? (code == mag ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY)
                        : miniFloat(code, 5, 2, 15);
            }
            case FLOAT8E5M2FNUZ -> {
                int code = bytes.getInt();
                yield code == 0x80 ? Double.NaN : miniFloat(code, 5, 2, 16);
            }
            case FLOAT4E2M1 -> miniFloat(bytes.getInt(), 2, 1, 1);
            case FLOAT8E8M0 -> {
                int code = bytes.getInt();
                yield code == 0xff ? Double.NaN : Math.scalb(1.0, code - 127);
            }
            case FLOAT6E2M3 -> miniFloat(bytes.getInt(), 2, 3, 1);
            case FLOAT6E3M2 -> miniFloat(bytes.getInt(), 3, 2, 3);
            default -> throw new IllegalArgumentException("Expected floating-point data, got " + format);
        };
    }

    private static double miniFloat(int code, int exponentBits, int mantissaBits, int bias) {
        int exponent = (code >>> mantissaBits) & ((1 << exponentBits) - 1);
        int implicit = 1 << mantissaBits;
        int mantissa = code & (implicit - 1);
        double magnitude = exponent == 0 ? Math.scalb((double) mantissa, 1 - bias - mantissaBits)
                : Math.scalb((double) (mantissa + implicit), exponent - bias - mantissaBits);
        return (code >>> (exponentBits + mantissaBits)) == 0 ? magnitude : -magnitude;
    }
}
