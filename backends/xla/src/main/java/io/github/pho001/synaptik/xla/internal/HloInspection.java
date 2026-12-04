package io.github.pho001.synaptik.xla.internal;

import io.github.pho001.synaptik.runtime.ExecutableInspection;
import io.github.pho001.synaptik.runtime.ExecutableInspection.Computation;
import io.github.pho001.synaptik.runtime.ExecutableInspection.Instruction;

import java.lang.foreign.MemorySegment;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;

/**
 * Read-only projection of xla.proto, service/hlo.proto and xla_data.proto at the packaged
 * XLA d867969800d4a8fd045505eabc65e1e66f30794f pin. Unknown fields are skipped, never interpreted
 * as HLO text. Nesting is fixed to wrapper/module/computation/instruction/shape, not recursive IR.
 */
final class HloInspection {
    static final String FORMAT = "hlo_with_config";

    private HloInspection() {}

    static ExecutableInspection parse(String format, MemorySegment bytes, ExecutableInspection.MemoryStats memory) {
        if (!FORMAT.equals(format)) throw new IllegalStateException("Unsupported optimized PJRT program format: " + format);
        var wrapper = new Reader(bytes);
        List<Computation> computations = null;
        while (wrapper.next()) {
            if (wrapper.field() == 1) computations = module(wrapper.message());
            else wrapper.skip();
        }
        if (computations == null || computations.isEmpty()) throw malformed("Missing HLO module computations");
        return new ExecutableInspection(format, computations, memory);
    }

    private static List<Computation> module(Reader module) {
        var computations = new ArrayList<Computation>();
        while (module.next()) {
            if (module.field() == 3) computations.add(computation(module.message()));
            else module.skip();
        }
        return computations;
    }

    private static Computation computation(Reader computation) {
        String name = "";
        boolean fusion = false;
        var instructions = new ArrayList<Instruction>();
        while (computation.next()) {
            switch (computation.field()) {
                case 1 -> name = computation.string();
                case 2 -> instructions.add(instruction(computation.message()));
                case 7 -> fusion = computation.number() != 0;
                default -> computation.skip();
            }
        }
        if (name.isEmpty() || instructions.isEmpty()) throw malformed("Missing computation name or instructions");
        return new Computation(name, fusion, instructions);
    }

    private static Instruction instruction(Reader instruction) {
        long id = 0;
        String name = "", opcode = "";
        Shape shape = null;
        var operands = new ArrayList<Long>();
        while (instruction.next()) {
            switch (instruction.field()) {
                case 1 -> name = instruction.string();
                case 2 -> opcode = instruction.string();
                case 3 -> shape = shape(instruction.message());
                case 35 -> id = instruction.number();
                case 36 -> instruction.numbers(operands);
                default -> instruction.skip();
            }
        }
        if (id < 0 || name.isEmpty() || opcode.isEmpty() || shape == null) {
            throw malformed("Missing or invalid instruction identity, opcode or shape");
        }
        for (long operand : operands) if (operand < 0) throw malformed("Negative operand id");
        return new Instruction(id, name, opcode, shape.elementType(), shape.dimensions(), operands);
    }

    private record Shape(String elementType, List<Long> dimensions) {}

    private static Shape shape(Reader shape) {
        long type = 0;
        var dimensions = new ArrayList<Long>();
        while (shape.next()) {
            switch (shape.field()) {
                case 2 -> type = shape.number();
                case 3 -> shape.numbers(dimensions);
                default -> shape.skip();
            }
        }
        for (long dimension : dimensions) if (dimension < 0) throw malformed("Negative shape dimension");
        return new Shape(primitive(type), dimensions);
    }

    private static String primitive(long value) {
        if (value < 1 || value > 36) throw malformed("Unknown XLA PrimitiveType: " + value);
        return switch ((int) value) {
            case 1 -> "pred";
            case 2 -> "s8";
            case 3 -> "s16";
            case 4 -> "s32";
            case 5 -> "s64";
            case 6 -> "u8";
            case 7 -> "u16";
            case 8 -> "u32";
            case 9 -> "u64";
            case 10 -> "f16";
            case 11 -> "f32";
            case 12 -> "f64";
            case 13 -> "tuple";
            case 14 -> "opaque_type";
            case 15 -> "c64";
            case 16 -> "bf16";
            case 17 -> "token";
            case 18 -> "c128";
            case 19 -> "f8e5m2";
            case 20 -> "f8e4m3fn";
            case 21 -> "s4";
            case 22 -> "u4";
            case 23 -> "f8e4m3b11fnuz";
            case 24 -> "f8e5m2fnuz";
            case 25 -> "f8e4m3fnuz";
            case 26 -> "s2";
            case 27 -> "u2";
            case 28 -> "f8e4m3";
            case 29 -> "f8e3m4";
            case 30 -> "s1";
            case 31 -> "u1";
            case 32 -> "f4e2m1fn";
            case 33 -> "f8e8m0fnu";
            case 34 -> "buffer";
            case 35 -> "f6e3m2fn";
            case 36 -> "f6e2m3fn";
            default -> throw new AssertionError(value);
        };
    }

    private static IllegalStateException malformed(String message) {
        return new IllegalStateException("Malformed optimized HLO protobuf: " + message);
    }

    /** A bounded protobuf wire cursor. No native slice escapes parse(). */
    private static final class Reader {
        private final MemorySegment bytes;
        private long position;
        private int wire;
        private int field;

        Reader(MemorySegment bytes) { this.bytes = bytes; }
        int field() { return field; }

        boolean next() {
            if (position == bytes.byteSize()) return false;
            long tag = varint();
            if (tag <= 0 || tag > 0xffff_ffffL || (tag >>> 3) == 0) throw malformed("Invalid field tag");
            field = (int) (tag >>> 3);
            wire = (int) (tag & 7);
            return true;
        }

        long number() {
            requireWire(0);
            return varint();
        }

        Reader message() {
            requireWire(2);
            long size = varint();
            requireBytes(size);
            var child = new Reader(bytes.asSlice(position, size));
            position += size;
            return child;
        }

        String string() {
            var value = message();
            try {
                return StandardCharsets.UTF_8.newDecoder().decode(value.bytes.asByteBuffer()).toString();
            } catch (CharacterCodingException failure) {
                throw malformed("Invalid UTF-8 string");
            }
        }

        void numbers(List<Long> values) {
            if (wire == 0) values.add(number());
            else {
                var packed = message();
                while (packed.position < packed.bytes.byteSize()) values.add(packed.varint());
            }
        }

        void skip() {
            switch (wire) {
                case 0 -> varint();
                case 1 -> advance(8);
                case 2 -> advance(varint());
                case 5 -> advance(4);
                default -> throw malformed("Unsupported wire type: " + wire);
            }
        }

        private long varint() {
            long result = 0;
            for (int shift = 0; shift < 64; shift += 7) {
                requireBytes(1);
                int value = bytes.get(JAVA_BYTE, position++) & 0xff;
                if (shift == 63 && (value & 0xfe) != 0) throw malformed("Varint overflow");
                result |= (long) (value & 0x7f) << shift;
                if ((value & 0x80) == 0) return result;
            }
            throw malformed("Unterminated varint");
        }

        private void requireWire(int expected) {
            if (wire != expected) throw malformed("Unexpected wire type for field " + field);
        }

        private void requireBytes(long size) {
            if (size < 0 || size > bytes.byteSize() - position) throw malformed("Truncated field");
        }

        private void advance(long size) {
            requireBytes(size);
            position += size;
        }
    }
}
