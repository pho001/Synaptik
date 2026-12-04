package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;

final class OnnxWrite {
    private static final int CHUNK_BYTES = 64 * 1024;

    private OnnxWrite() {}

    static Onnx.ExportResult write(Path path, ModelArtifact artifact, Onnx.WeightStorage storage,
                                   Onnx.ExportOptions options, boolean replace) throws IOException {
        try {
            var export = OnnxExport.prepare(artifact, options);
            var result = new Onnx.ExportResult(options.inferenceOnly() ? omittedPhases(artifact) : List.of());
            publish(path, export, storage, replace);
            return result;
        } catch (IllegalArgumentException | IllegalStateException | ArithmeticException | IndexOutOfBoundsException failure) {
            throw new IOException("Cannot export ONNX: " + failure.getMessage(), failure);
        }
    }

    private static List<String> omittedPhases(ModelArtifact artifact) {
        var program = artifact.program();
        var omitted = new ArrayList<String>();
        if (program.training().isPresent()) omitted.add("frozen optimizer training");
        if (program.evaluation().isPresent()) omitted.add("evaluation");
        program.statefulTraining().ifPresent(training -> {
            for (var algorithm : training.algorithms()) {
                String phase = "TrainingInfo '" + algorithm.name() + "'";
                if (algorithm.initialization().isPresent()) omitted.add(phase + " initialization");
                if (algorithm.update().isPresent()) omitted.add(phase + " update");
                if (algorithm.initialization().isEmpty() && algorithm.update().isEmpty()) omitted.add(phase);
            }
        });
        return omitted;
    }

    private static void publish(Path path, OnnxExport.Prepared export, Onnx.WeightStorage storage, boolean replace)
            throws IOException {
        boolean external = export.weightBytes() != 0 && switch (storage) {
            case EMBEDDED -> false;
            case EXTERNAL -> true;
            case AUTO -> !export.fitsEmbedded();
        };
        var absolute = path.toAbsolutePath().normalize();
        if (absolute.getParent() == null) throw new IOException("ONNX output must have a parent directory: " + path);
        var target = absolute.getParent().toRealPath().resolve(absolute.getFileName());
        Path sidecar = null;
        Path stagedGraph = null;
        try {
            ModelProto model;
            if (external) {
                sidecar = temporary(target, "onnx-weights-", ".bin");
                String checksum = writeWeights(sidecar, export);
                model = export.external(sidecar.getFileName().toString(), checksum);
            } else {
                model = export.embedded();
            }
            Onnx.require(model.getSerializedSize() <= Onnx.MAX_BYTES, "ONNX file exceeds the 16 MiB limit");
            stagedGraph = temporary(target, ".onnx-", ".tmp");
            try (var channel = FileChannel.open(stagedGraph, StandardOpenOption.WRITE, LinkOption.NOFOLLOW_LINKS)) {
                model.writeTo(Channels.newOutputStream(channel));
                channel.force(true);
            }
            // The graph is the commit point. Keep all earlier sidecars for readers holding earlier graphs.
            if (replace) {
                if (Files.isSymbolicLink(target)) throw new IOException("Refusing to replace an ONNX symlink: " + path);
                Files.move(stagedGraph, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            } else {
                try {
                    Files.createLink(target, stagedGraph);
                } catch (UnsupportedOperationException failure) {
                    throw new IOException("Atomic ONNX creation requires hard links: " + path, failure);
                }
            }
        } catch (IOException | RuntimeException | Error failure) {
            discard(stagedGraph, failure);
            discard(sidecar, failure);
            throw failure;
        }
        if (!replace) {
            try {
                Files.delete(stagedGraph);
            } catch (IOException | SecurityException failure) {
                throw new IOException("ONNX file was created but its staging link could not be removed: " + stagedGraph, failure);
            }
        }
    }

    private static Path temporary(Path target, String prefix, String suffix) throws IOException {
        // Keep the staging namespace disjoint from the graph target, even on case-insensitive filesystems.
        if (target.getFileName().toString().regionMatches(true, 0, prefix, 0, prefix.length())) {
            prefix = "synaptik-" + prefix;
        }
        return Files.createTempFile(target.getParent(), prefix, suffix);
    }

    private static String writeWeights(Path path, OnnxExport.Prepared export) throws IOException {
        MessageDigest digest;
        try {
            digest = MessageDigest.getInstance("SHA-1");
        } catch (NoSuchAlgorithmException failure) {
            throw new IOException("SHA-1 is unavailable for ONNX external data checksums", failure);
        }
        var chunk = ByteBuffer.allocateDirect(CHUNK_BYTES);
        var scratch = MemorySegment.ofBuffer(chunk);
        try (var channel = FileChannel.open(path, StandardOpenOption.WRITE, StandardOpenOption.READ, LinkOption.NOFOLLOW_LINKS)) {
            for (var initializer : export.initializers()) {
                var data = initializer.data();
                var format = initializer.format();
                int bytes = format.wireBytes(data.byteSize());
                int capacity = format.alignedWireBytes(CHUNK_BYTES);
                for (int offset = 0; offset < bytes;) {
                    int length = Math.min(capacity, bytes - offset);
                    format.encodeChunk(data, offset, scratch, length);
                    chunk.clear().limit(length);
                    digest.update(chunk);
                    chunk.rewind();
                    while (chunk.hasRemaining()) channel.write(chunk);
                    offset += length;
                }
            }
            channel.force(true);
            if (channel.size() != export.weightBytes()) throw new IOException("ONNX sidecar length verification failed");
            byte[] expected = digest.digest();
            channel.position(0);
            while (channel.read(chunk.clear()) != -1) digest.update(chunk.flip());
            if (!MessageDigest.isEqual(expected, digest.digest())) throw new IOException("ONNX sidecar checksum verification failed");
            return HexFormat.of().formatHex(expected);
        }
    }

    private static void discard(Path file, Throwable failure) {
        if (file == null) return;
        try {
            Files.deleteIfExists(file);
        } catch (IOException | RuntimeException cleanup) {
            failure.addSuppressed(cleanup);
        }
    }
}
