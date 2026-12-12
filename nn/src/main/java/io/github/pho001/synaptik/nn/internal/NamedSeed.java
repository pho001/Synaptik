package io.github.pho001.synaptik.nn.internal;

/** Derives a seed from the exact UTF-16 code units of a layer or state name. */
public final class NamedSeed {
    private NamedSeed() {}

    public static long derive(String name, long baseSeed) {
        long hash = 0xcbf29ce484222325L;
        for (int index = 0; index < name.length(); index++) {
            hash = (hash ^ name.charAt(index)) * 0x100000001b3L;
        }
        return baseSeed + hash;
    }
}
