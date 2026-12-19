package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.data.sampling.BatchSampler;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import java.nio.ByteBuffer;

/** Fixed big-endian sampler payload; source identity and cursor coordinates live in the enclosing state. */
final class SamplerStateCodec {
    private static final int VERSION = 1;
    private static final int SIZE = Integer.BYTES + Long.BYTES + Byte.BYTES;

    private SamplerStateCodec() {}

    static byte[] encode(long seed, boolean shuffled) {
        return ByteBuffer.allocate(SIZE).putInt(VERSION).putLong(seed).put((byte) (shuffled ? 1 : 0)).array();
    }

    static BatchSampler.State decode(BatchSourceState state) {
        byte[] payload = state.payload();
        if (payload.length != SIZE) throw new IllegalArgumentException("Invalid sampler state size");
        var input = ByteBuffer.wrap(payload);
        if (input.getInt() != VERSION) throw new IllegalArgumentException("Unsupported sampler version");
        long seed = input.getLong();
        int flag = Byte.toUnsignedInt(input.get());
        if (flag > 1) throw new IllegalArgumentException("Noncanonical sampler shuffle flag");
        return new BatchSampler.State(seed, flag == 1, state.epoch(), state.position());
    }
}
