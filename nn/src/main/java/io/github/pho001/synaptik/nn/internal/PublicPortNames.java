package io.github.pho001.synaptik.nn.internal;

import java.util.Objects;

/** Validation of positional ABI names, independently of canonical state paths. */
public final class PublicPortNames {
    private PublicPortNames() {}

    public static void validate(String name) {
        Objects.requireNonNull(name, "name");
        if (name.isBlank() || name.codePoints().anyMatch(Character::isISOControl)) {
            throw new IllegalArgumentException("Port names must be nonblank and contain no control characters");
        }
    }
}
