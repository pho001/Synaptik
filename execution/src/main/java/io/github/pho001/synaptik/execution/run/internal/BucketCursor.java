package io.github.pho001.synaptik.execution.run.internal;

import io.github.pho001.synaptik.execution.run.BatchSourceState;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.List;

/** Version-1 payload of a bucket batch source state. */
public record BucketCursor(long seed, boolean shuffle, List<BatchSourceState> children) {
    public static final String KIND = "synaptik.buckets.v1.splitmix64.v1";
    private static final int VERSION = 1;
    private static final int MIN_CHILD_BYTES = 2 * (Short.BYTES + 1) + 2 * Long.BYTES + Integer.BYTES;

    public BucketCursor {
        children = List.copyOf(children);
        if (children.isEmpty()) throw new IllegalArgumentException("Buckets must not be empty");
    }

    public byte[] encode() {
        try {
            var bytes = new ByteArrayOutputStream();
            var output = new DataOutputStream(bytes);
            output.writeInt(VERSION);
            output.writeLong(seed);
            output.writeBoolean(shuffle);
            output.writeInt(children.size());
            for (var child : children) {
                output.writeUTF(child.kind());
                output.writeUTF(child.identity());
                output.writeLong(child.epoch());
                output.writeLong(child.position());
                byte[] payload = child.payload();
                output.writeInt(payload.length);
                output.write(payload);
            }
            return bytes.toByteArray();
        } catch (IOException failure) { throw new UncheckedIOException(failure); }
    }

    public static BucketCursor decode(byte[] payload, int count) throws IOException {
        var input = new DataInputStream(new ByteArrayInputStream(payload));
        if (input.readInt() != VERSION) throw new IOException("Unsupported bucket state version");
        long seed = input.readLong();
        int flag = input.readUnsignedByte();
        int encodedCount = input.readInt();
        if (flag > 1 || encodedCount != count || count <= 0 || count > input.available() / MIN_CHILD_BYTES) {
            throw new IOException("Invalid bucket state header");
        }
        var children = new ArrayList<BatchSourceState>(count);
        for (int i = 0; i < count; i++) {
            String kind = input.readUTF(), identity = input.readUTF();
            long epoch = input.readLong(), position = input.readLong();
            int size = input.readInt();
            if (size < 0 || size > input.available() - (count - 1 - i) * MIN_CHILD_BYTES) {
                throw new IOException("Invalid child payload size");
            }
            try {
                children.add(new BatchSourceState(kind, identity, epoch, position, input.readNBytes(size)));
            } catch (IllegalArgumentException failure) { throw new IOException("Invalid child cursor", failure); }
        }
        if (input.available() != 0) throw new IOException("Trailing bucket state bytes");
        return new BucketCursor(seed, flag == 1, children);
    }
}
