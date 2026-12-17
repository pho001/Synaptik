package io.github.pho001.synaptik.artifact;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Objects;
import java.util.Optional;

/** Opaque immutable continuation bytes. Only the runner interprets their contents. */
public final class RunSection {
    private final byte[] bytes;
    private final Path directory;
    private final boolean needsDirectory;

    /**
     * Copies a newly encoded continuation for publication. The caller owns its path references and
     * must associate a directory if the bytes already depend on a particular document directory.
     * @param bytes newly encoded payload
     */
    public RunSection(byte[] bytes) {
        this(bytes.clone(), null, false);
    }

    private RunSection(byte[] bytes, Path directory, boolean needsDirectory) {
        this.bytes = bytes;
        this.directory = directory;
        this.needsDirectory = needsDirectory;
    }

    /** Returns an independent copy of the exact payload. */
    public byte[] bytes() { return bytes.clone(); }

    /** Returns the document directory for path-based I/O, absent for detached payloads. */
    public Optional<Path> directory() { return Optional.ofNullable(directory); }

    /** Associates the payload with a directory; callers must rebase its contents before changing their base. */
    public RunSection atDirectory(Path directory) {
        Path base = directory.toAbsolutePath().normalize();
        return base.equals(this.directory) ? this : new RunSection(bytes, base, false);
    }

    /** Whether stream admission left the original document directory unknown. */
    public boolean needsDirectory() { return needsDirectory; }

    int size() { return bytes.length; }

    void writeTo(OutputStream out) throws IOException { out.write(bytes); }

    static RunSection readFrom(InputStream in, int length) throws IOException {
        byte[] bytes = in.readNBytes(length);
        if (bytes.length != length) throw new IOException("Truncated run section");
        return new RunSection(bytes, null, true);
    }

    @Override public boolean equals(Object other) {
        return this == other || other instanceof RunSection section
                && needsDirectory == section.needsDirectory && Objects.equals(directory, section.directory)
                && Arrays.equals(bytes, section.bytes);
    }

    @Override public int hashCode() {
        return 31 * (31 * Arrays.hashCode(bytes) + Objects.hashCode(directory)) + Boolean.hashCode(needsDirectory);
    }
}
