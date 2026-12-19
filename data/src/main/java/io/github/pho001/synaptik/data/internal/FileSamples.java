package io.github.pho001.synaptik.data.internal;

import io.github.pho001.synaptik.data.Dataset;
import io.github.pho001.synaptik.data.FileDecoder;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/** An ordered file manifest shared by lazy decoder views. */
public final class FileSamples {
    private final List<Path> paths;
    private final ManifestEntry[] manifest;

    private FileSamples(List<Path> paths) throws IOException {
        this.paths = List.copyOf(paths);
        manifest = new ManifestEntry[this.paths.size()];
        byte[] buffer = new byte[8192];
        for (int index = 0; index < manifest.length; index++) {
            var digest = DatasetIdentities.sha256();
            long length = 0;
            try (var input = Files.newInputStream(this.paths.get(index))) {
                int count;
                while ((count = input.read(buffer)) != -1) {
                    digest.update(buffer, 0, count);
                    length += count;
                }
            }
            manifest[index] = new ManifestEntry(length, digest.digest());
        }
    }

    public static FileSamples capture(List<Path> paths) throws IOException {
        return new FileSamples(paths);
    }

    public <T> Dataset<T> dataset(String decoderId, FileDecoder<T> decoder) {
        DatasetIdentities.requireId(decoderId, "decoderId");
        Objects.requireNonNull(decoder, "decoder");
        return new View<>(this, decoder, identity(decoderId));
    }

    public int size() { return manifest.length; }

    /** Derives the file dataset identity for a previously validated decoder ID. */
    public Optional<String> identity(String decoderId) {
        return Optional.of(DatasetIdentities.hash("synaptik.files.sha256.v1", output -> {
            DatasetIdentities.text(output, decoderId);
            output.writeInt(manifest.length);
            for (var entry : manifest) {
                output.writeLong(entry.length());
                output.write(entry.digest());
            }
        }));
    }

    public <T> T decode(int index, FileDecoder<T> decoder) throws IOException {
        Objects.checkIndex(index, size());
        var entry = manifest[index];
        try (var source = Files.newInputStream(paths.get(index))) {
            var input = new VerifiedInput(source, entry.length());
            T sample = decoder.decode(input);
            input.verify(entry.digest());
            return sample;
        }
    }

    private record View<T>(FileSamples samples, FileDecoder<T> decoder, Optional<String> identity)
            implements Dataset<T> {
        @Override public int size() { return samples.size(); }

        @Override public T get(int index) throws IOException { return samples.decode(index, decoder); }
    }

    private record ManifestEntry(long length, byte[] digest) {}

    /** One forward-only stream for decoding, skip hashing, trailer draining, and growth checks. */
    private static final class VerifiedInput extends InputStream {
        private final InputStream source;
        private final long expected;
        private final MessageDigest digest = DatasetIdentities.sha256();
        private final byte[] buffer = new byte[8192];
        private long count;
        private boolean oversized;

        VerifiedInput(InputStream source, long expected) {
            this.source = source;
            this.expected = expected;
        }

        @Override public int read() throws IOException {
            checkOversized();
            int value = source.read();
            if (value >= 0) {
                if (count == expected) failOversized();
                digest.update((byte) value);
                count++;
            }
            return value;
        }

        @Override public int read(byte[] bytes, int offset, int length) throws IOException {
            Objects.checkFromIndexSize(offset, length, bytes.length);
            if (length == 0) return 0;
            checkOversized();
            if (count == expected) return read();
            int read = source.read(bytes, offset, (int) Math.min(length, expected - count));
            if (read > 0) {
                digest.update(bytes, offset, read);
                count += read;
            }
            return read;
        }

        @Override public long skip(long length) throws IOException {
            long skipped = 0;
            while (skipped < length) {
                int read = read(buffer, 0, (int) Math.min(buffer.length, length - skipped));
                if (read == -1) break;
                skipped += read;
            }
            return skipped;
        }

        @Override public int available() throws IOException {
            checkOversized();
            return (int) Math.min(source.available(), expected - count);
        }

        // Borrowed decoder closure cannot bypass draining and content verification.
        @Override public void close() {}

        void verify(byte[] expectedDigest) throws IOException {
            while (read(buffer) != -1) {
                // A decoder may stop early; its unread trailer is still part of this sample.
            }
            if (count != expected || !MessageDigest.isEqual(digest.digest(), expectedDigest)) {
                throw new IOException("File content differs from dataset manifest");
            }
        }

        private void checkOversized() throws IOException {
            if (oversized) throw new IOException("File exceeds dataset manifest length");
        }

        private void failOversized() throws IOException {
            oversized = true;
            throw new IOException("File exceeds dataset manifest length");
        }
    }
}
