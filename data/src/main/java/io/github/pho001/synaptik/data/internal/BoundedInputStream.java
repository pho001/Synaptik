package io.github.pho001.synaptik.data.internal;

import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.Objects;

/** Actual byte ceiling, including files growing during a read; closing owns the wrapped stream. */
public final class BoundedInputStream extends FilterInputStream {
    private long remaining;

    public BoundedInputStream(InputStream input, long maximum) {
        super(Objects.requireNonNull(input, "input"));
        if (maximum < 0) throw new IllegalArgumentException("negative input byte limit");
        remaining = maximum;
    }

    @Override public int read() throws IOException {
        int value = in.read();
        if (value >= 0) {
            if (remaining == 0) throw new IOException("Input exceeds byte limit");
            remaining--;
        }
        return value;
    }

    @Override public int read(byte[] bytes, int offset, int length) throws IOException {
        Objects.checkFromIndexSize(offset, length, bytes.length);
        if (length == 0) return 0;
        if (remaining == 0) return read();
        int count = in.read(bytes, offset, (int) Math.min(length, remaining));
        if (count > 0) remaining -= count;
        return count;
    }

    @Override public long skip(long count) throws IOException {
        if (count <= 0 || remaining == 0) return 0;
        long skipped = in.skip(Math.min(count, remaining));
        remaining -= skipped;
        return skipped;
    }

    @Override public int available() throws IOException {
        return (int) Math.min(in.available(), remaining);
    }

    @Override public boolean markSupported() { return false; }
    @Override public void reset() throws IOException { throw new IOException("Bounded input does not support reset"); }
}
