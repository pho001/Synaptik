package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.SeekableByteChannel;
import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.OpenOption;
import java.nio.file.Path;
import java.nio.file.SecureDirectoryStream;
import java.nio.file.attribute.BasicFileAttributeView;
import java.nio.file.attribute.BasicFileAttributes;
import java.nio.file.attribute.FileTime;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

import static java.nio.file.LinkOption.NOFOLLOW_LINKS;
import static java.nio.file.StandardOpenOption.READ;

/** Resolves raw ONNX payloads relative to the real model directory, without following symlinks. */
final class OnnxExternalData implements AutoCloseable {
    private static final int CHUNK_BYTES = 64 * 1024;
    private static final Set<OpenOption> READ_NOFOLLOW = Set.of(READ, NOFOLLOW_LINKS);
    private final Path base;
    private final Map<Path, Verified> checksums = new HashMap<>();
    private SecureDirectoryStream<Path> directory;
    private boolean directoryUnavailable;
    private byte[] scratch;
    private byte[] decoded;
    private long checksumBytes;

    OnnxExternalData(Path base) { this.base = base; }

    SeekableByteChannel openModel(Path fileName) throws IOException {
        Path model = base.resolve(fileName);
        try {
            var parent = directory();
            if (parent == null) {
                // Filesystems without secure streams may still supply embedded models.
                regular(Files.readAttributes(model, BasicFileAttributes.class, NOFOLLOW_LINKS));
                return Files.newByteChannel(model, READ);
            }
            regular(view(parent, fileName).readAttributes());
            return parent.newByteChannel(fileName, READ_NOFOLLOW);
        } catch (IOException | UnsupportedOperationException | SecurityException failure) {
            throw new IOException("Cannot open ONNX file " + model + ": " + failure.getMessage(), failure);
        }
    }

    Slice slice(TensorProto tensor, int bytes) {
        var entries = new HashMap<String, String>();
        String label = label(tensor);
        for (var entry : tensor.getExternalDataList()) {
            String key = entry.getKey();
            if (!entry.hasValue() || !entry.getUnknownFields().asMap().isEmpty())
                throw new IllegalArgumentException(label + ": invalid external_data entry " + key);
            switch (key) {
                case "location", "offset", "length", "checksum" -> { }
                default -> throw new IllegalArgumentException(label + ": unsupported external_data key " + key);
            }
            if (entries.putIfAbsent(key, entry.getValue()) != null)
                throw new IllegalArgumentException(label + ": duplicate external_data key " + key);
        }
        String location = entries.get("location");
        if (location == null || location.isEmpty()) throw new IllegalArgumentException(label + ": missing location");
        Path path = relativePath(location, label);
        String offset = entries.get("offset"), length = entries.get("length"), checksum = entries.get("checksum");
        if (length != null && decimal(length, label, "length") != bytes)
            throw new IllegalArgumentException(label + ": length does not match the tensor descriptor (" + bytes + " bytes)");
        if (checksum != null && (checksum.length() != 40 || !checksum.chars().allMatch(HexFormat::isHexDigit)))
            throw new IllegalArgumentException(label + ": invalid SHA-1 checksum");
        return new Slice(path, label, offset == null ? 0 : decimal(offset, label, "offset"), bytes,
                length == null, checksum == null ? null : checksum.toLowerCase(Locale.ROOT));
    }

    static String label(TensorProto tensor) {
        String name = tensor.getName().isEmpty() ? "<unnamed>" : tensor.getName();
        for (var entry : tensor.getExternalDataList())
            if (entry.getKey().equals("location") && !entry.getValue().isEmpty())
                return "external data for tensor " + name + " (" + entry.getValue() + ")";
        return "external data for tensor " + name;
    }

    private Path relativePath(String location, String label) {
        try {
            Path path = base.getFileSystem().getPath(location);
            if (path.getRoot() == null && !location.startsWith("/") && !location.endsWith("/") && !location.contains("//")
                    && location.indexOf('\\') < 0 && !(location.length() >= 2 && location.charAt(1) == ':'
                    && Character.isLetter(location.charAt(0)))) {
                for (var component : path) {
                    String name = component.toString();
                    if (name.equals(".") || name.equals(".."))
                        throw new IllegalArgumentException(label + ": location must not contain . or .. components");
                }
                return path;
            }
        } catch (InvalidPathException failure) {
            throw new IllegalArgumentException(label + ": invalid location", failure);
        }
        throw new IllegalArgumentException(label + ": location must be a relative POSIX path");
    }

    private static long decimal(String text, String label, String key) {
        try {
            if (!text.isEmpty() && text.chars().allMatch(c -> c >= '0' && c <= '9')) return Long.parseLong(text);
        } catch (NumberFormatException failure) {
            throw new IllegalArgumentException(label + ": invalid nonnegative decimal " + key, failure);
        }
        throw new IllegalArgumentException(label + ": invalid nonnegative decimal " + key);
    }

    private SecureDirectoryStream<Path> directory() throws IOException {
        if (directory == null && !directoryUnavailable) {
            // Start from the filesystem root so replacement of the model directory or one of its parents
            // with a symlink cannot redirect the secure walk.
            var root = Files.newDirectoryStream(base.getRoot());
            if (!(root instanceof SecureDirectoryStream<Path> secure)) {
                root.close();
                directoryUnavailable = true;
                return null;
            }
            if (base.equals(base.getRoot())) directory = secure;
            else try (secure) { directory = descend(secure, base); }
        }
        return directory;
    }

    private static SecureDirectoryStream<Path> descend(SecureDirectoryStream<Path> root, Path path) throws IOException {
        var current = root;
        try {
            for (var component : path) {
                var previous = current;
                try (var owned = previous == root ? null : previous) {
                    current = previous.newDirectoryStream(component, NOFOLLOW_LINKS);
                }
            }
            return current;
        } catch (IOException | RuntimeException failure) {
            if (current != root) {
                try { current.close(); }
                catch (IOException closing) { failure.addSuppressed(closing); }
            }
            throw failure;
        }
    }

    @Override public void close() throws IOException {
        if (directory != null) directory.close();
    }

    private byte[] scratch() {
        if (scratch == null) scratch = new byte[CHUNK_BYTES];
        return scratch;
    }

    private record Stamp(Object identity, long size, FileTime modified) {}
    private record Verified(Stamp stamp, String digest) {}

    private static BasicFileAttributeView view(SecureDirectoryStream<Path> directory, Path file) throws IOException {
        var view = directory.getFileAttributeView(file, BasicFileAttributeView.class, NOFOLLOW_LINKS);
        if (view == null) throw new IOException("secure file attributes are unavailable");
        return view;
    }

    private static void regular(BasicFileAttributes attrs) throws IOException {
        if (!attrs.isRegularFile()) throw new IOException("location is not a regular file (symlinks are not allowed)");
    }

    private static Stamp stamp(BasicFileAttributeView view) throws IOException {
        var attrs = view.readAttributes();
        regular(attrs);
        return new Stamp(attrs.fileKey(), attrs.size(), attrs.lastModifiedTime());
    }

    private String digest(SeekableByteChannel channel, long bytes) throws IOException {
        MessageDigest digest;
        try { digest = MessageDigest.getInstance("SHA-1"); }
        catch (NoSuchAlgorithmException failure) { throw new AssertionError(failure); }
        var buffer = ByteBuffer.wrap(scratch());
        for (long remaining = bytes; remaining != 0;) {
            int count = (int) Math.min(remaining, buffer.capacity());
            readFully(channel, buffer, count);
            digest.update(buffer.array(), 0, count);
            remaining -= count;
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    private static void readFully(SeekableByteChannel channel, ByteBuffer buffer, int count) throws IOException {
        buffer.clear().limit(count);
        while (buffer.hasRemaining()) {
            if (channel.read(buffer) < 0) throw new IOException("sidecar ended early");
        }
    }

    @FunctionalInterface private interface Reader {
        void read(SeekableByteChannel channel) throws IOException;
    }

    final class Slice {
        private final Path path;
        private final String label;
        private final long offset;
        private final int length;
        private final boolean toEnd;
        private final String checksum;
        private boolean validated;

        private Slice(Path path, String label, long offset, int length, boolean toEnd, String checksum) {
            this.path = path;
            this.label = label;
            this.offset = offset;
            this.length = length;
            this.toEnd = toEnd;
            this.checksum = checksum;
        }

        byte[][] sample(int[] positions, int groupSize) throws IOException {
            var samples = new byte[positions.length][];
            if (positions.length == 0) return samples;
            access(channel -> {
                for (int i = 0; i < positions.length; i++) {
                    int position = positions[i];
                    if (position < 0 || position >= length) throw new IOException("preview index exceeds tensor data");
                    int size = Math.min(groupSize, length - position);
                    samples[i] = new byte[size];
                    channel.position(offset + position);
                    readFully(channel, ByteBuffer.wrap(samples[i]), size);
                }
            });
            return samples;
        }

        byte[] rawData() throws IOException {
            var data = new byte[length];
            access(channel -> readFully(channel, ByteBuffer.wrap(data), length));
            return data;
        }

        byte[] read(OnnxTensor format, int hostBytes) throws IOException {
            if (format.needsTranscoding()) {
                var host = ByteBuffer.allocate(hostBytes).order(ByteOrder.nativeOrder());
                access(channel -> decode(channel, format, hostBytes, host, null));
                return host.array();
            }
            var data = new byte[length];
            access(channel -> {
                readFully(channel, ByteBuffer.wrap(data), length);
                if (format == OnnxTensor.BOOL) validateBoolean(data, length);
            });
            return format.swapOrder(data);
        }

        void write(OnnxTensor format, int hostBytes, OutputStream destination) throws IOException {
            if (format.needsTranscoding()) {
                if (decoded == null) decoded = new byte[CHUNK_BYTES];
                var host = ByteBuffer.wrap(decoded).order(ByteOrder.nativeOrder());
                access(channel -> decode(channel, format, hostBytes, host, destination));
                return;
            }
            access(channel -> {
                if (length == 0) return;
                var data = scratch();
                var buffer = ByteBuffer.wrap(data);
                // The chunk size is a multiple of every supported element width.
                for (int remaining = length; remaining != 0;) {
                    int count = Math.min(remaining, data.length);
                    readFully(channel, buffer, count);
                    if (format == OnnxTensor.BOOL) validateBoolean(data, count);
                    format.swapOrder(data, count);
                    destination.write(data, 0, count);
                    remaining -= count;
                }
            });
        }

        private void decode(SeekableByteChannel channel, OnnxTensor format, int hostBytes, ByteBuffer host,
                            OutputStream destination) throws IOException {
            if (length == 0) return;
            var buffer = ByteBuffer.wrap(scratch());
            // End each full chunk at a packed group boundary, expanding into at most one host chunk.
            int wireCapacity = format.wireChunkBytes(CHUNK_BYTES);
            for (int remaining = length; remaining != 0;) {
                int count = Math.min(remaining, wireCapacity);
                int expanded = format.hostChunkBytes(count, hostBytes);
                readFully(channel, buffer, count);
                format.decodeChunk(buffer, host, expanded);
                if (destination != null) {
                    destination.write(host.array(), 0, expanded);
                    host.clear();
                }
                remaining -= count;
                hostBytes -= expanded;
            }
        }

        void validate() throws IOException {
            if (!validated) access(null);
        }

        private static void validateBoolean(byte[] data, int count) throws IOException {
            for (int i = 0; i < count; i++)
                if (data[i] != 0 && data[i] != 1) throw new IOException("noncanonical BOOL payload");
        }

        private void access(Reader reader) throws IOException {
            try {
                var root = directory();
                if (root == null) throw new IOException("secure directory streams are unavailable");
                var parent = path.getParent() == null ? root : descend(root, path.getParent());
                try (var owned = parent == root ? null : parent) {
                    var file = path.getFileName();
                    var view = view(parent, file);
                    var before = stamp(view);
                    try (var channel = parent.newByteChannel(file, READ_NOFOLLOW)) {
                        long size = channel.size();
                        if (size != before.size() || !before.equals(stamp(view))) throw changed();
                        if (offset > size || length > size - offset)
                            throw new IOException("offset/length range exceeds the sidecar size");
                        if (toEnd && length != size - offset)
                            throw new IOException("bytes from offset to end of sidecar do not match the tensor descriptor");
                        var verified = checksum == null ? null : verify(channel, before);
                        if (reader != null) {
                            channel.position(offset);
                            reader.read(channel);
                        }
                        if (channel.size() != size || !before.equals(stamp(view))) throw changed();
                        if (verified != null && before.identity() != null) checksums.put(path, verified);
                    }
                }
                validated = true;
            } catch (IOException | UnsupportedOperationException | SecurityException failure) {
                throw new IOException(label + ": " + failure.getMessage(), failure);
            }
        }

        private Verified verify(SeekableByteChannel channel, Stamp before) throws IOException {
            if (before.size() > Onnx.MAX_TOTAL_WEIGHT_BYTES)
                throw new IOException("SHA-1 checksum scan exceeds the 1 GiB sidecar limit");
            var verified = checksums.get(path);
            // Shared and overlapping slices reuse a digest only for the same observed file version.
            if (verified == null || !before.equals(verified.stamp())) {
                if (before.size() > Onnx.MAX_TOTAL_WEIGHT_BYTES - checksumBytes)
                    throw new IOException("SHA-1 checksum scans exceed the 1 GiB aggregate limit");
                checksumBytes += before.size();
                verified = new Verified(before, digest(channel, before.size()));
            }
            if (!checksum.equals(verified.digest())) throw new IOException("SHA-1 checksum mismatch");
            return verified;
        }

        private IOException changed() { return new IOException("sidecar changed while reading " + base.resolve(path)); }
    }
}
