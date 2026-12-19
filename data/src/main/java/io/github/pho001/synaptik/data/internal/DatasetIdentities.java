package io.github.pho001.synaptik.data.internal;

import java.io.DataOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.Objects;

/** Versioned, unambiguous identity encoding; never retains dataset payloads. */
public final class DatasetIdentities {
    private DatasetIdentities() {}

    public static String requireId(String id, String name) {
        Objects.requireNonNull(id, name);
        if (id.isBlank()) throw new IllegalArgumentException(name + " must not be blank");
        if (!StandardCharsets.UTF_8.newEncoder().canEncode(id))
            throw new IllegalArgumentException(name + " contains an unpaired surrogate");
        return id;
    }

    static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException impossible) {
            throw new AssertionError(impossible);
        }
    }

    public static void text(DataOutputStream output, String text) throws IOException {
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        output.writeInt(bytes.length);
        output.write(bytes);
    }

    public static String hash(String version, Encoding encoding) {
        var digest = sha256();
        try (var output = new DataOutputStream(new DigestOutputStream(OutputStream.nullOutputStream(), digest))) {
            text(output, version);
            encoding.write(output);
        } catch (IOException impossible) {
            throw new AssertionError(impossible);
        }
        return version + ":" + HexFormat.of().formatHex(digest.digest());
    }

    @FunctionalInterface
    public interface Encoding {
        void write(DataOutputStream output) throws IOException;
    }
}
