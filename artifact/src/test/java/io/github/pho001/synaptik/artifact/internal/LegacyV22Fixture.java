package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Map;
import java.util.Optional;

/** Test-only source-free V22 framing, for constructing historical hierarchies not in an archive. */
public final class LegacyV22Fixture {
    private LegacyV22Fixture() {}

    public static void save(Path path, Model model) throws IOException {
        var captured = ModelPreparation.inference(model, model.initialState());
        var program = captured.program();
        if (program.source().isPresent()) throw new IllegalArgumentException("Expected a historical Java-only model");
        var historical = new ModelProgram(program.inference(), program.training(), program.dimensions(),
                program.evaluation(), Optional.of(model.structure()));
        save(path, new ModelArtifact(historical, captured.state()));
    }

    public static void save(Path path, ModelArtifact artifact) throws IOException {
        Files.write(path, encode(artifact, ArtifactLimits.defaults()));
    }

    public static byte[] encode(ModelArtifact artifact, ArtifactLimits limits) throws IOException {
        if (artifact.runSection().isPresent()) throw new IllegalArgumentException("Expected no run section");
        return encode(artifact.program(), artifact.state(), artifact.storedValues(), limits);
    }

    /** Also accepts invalid program/state pairs so that cold admission, not construction, can reject them. */
    public static byte[] encode(ModelProgram program, StateSnapshot state, Map<String, StoredValue> values,
                                ArtifactLimits limits) throws IOException {
        if (program.source().isPresent()) throw new IllegalArgumentException("Expected a source-free program");
        var bytes = new ByteArrayOutputStream();
        var digest = sha256();
        var digested = new DigestOutputStream(bytes, digest);
        var out = new DataOutputStream(digested);
        out.writeLong(0x53594e4d4f44454cL);
        out.writeInt(22);
        out.writeByte(2 | (program.training().isPresent() ? 4 : 0) | (program.evaluation().isPresent() ? 8 : 0)
                | (program.statefulTraining().isPresent() ? 16 : 0));
        var budget = new ProgramCodec.Budget(limits);
        var extents = new ProgramCodec.Extents();
        part(out, null, budget, extents); // No authored source or receipts.
        var dimensions = program.dimensions();
        part(out, new ProgramSections.Inference(program.tensorInference(), program.structuredInference(),
                dimensions, program.inputDefaults()), budget, extents);
        part(out, program.training().map(step -> new ProgramSections.Training(step, dimensions)).orElse(null), budget, extents);
        part(out, program.evaluation().map(step -> new ProgramSections.Evaluation(step, dimensions)).orElse(null), budget, extents);
        part(out, program.statefulTraining().orElse(null), budget, extents);
        part(out, new ProgramSections.Descriptions(Optional.empty(), program.structure(), program.metadata(),
                program.annotations(), program.portNames(), dimensions), budget, extents);
        part(out, new ProgramSections.Values(values), budget, extents);
        out.writeLong(-1); // No continuation.
        Checkpoint.writeTo(out, state, limits.stateLimits());
        digested.on(false);
        out.write(digest.digest());
        if (bytes.size() > limits.maxFileBytes()) throw new IOException("Artifact exceeds file byte limit");
        return bytes.toByteArray();
    }

    private static void part(DataOutputStream out, Object value, ProgramCodec.Budget budget,
                             ProgramCodec.Extents extents) throws IOException {
        if (value == null) {
            out.writeLong(0);
            return;
        }
        var body = new ByteArrayOutputStream();
        var local = budget.part();
        ProgramCodec.writePart(body, value, value.getClass(), local, extents, false, false, false);
        budget.add(local);
        out.writeLong(body.size());
        body.writeTo(out);
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException impossible) {
            throw new AssertionError(impossible);
        }
    }
}
