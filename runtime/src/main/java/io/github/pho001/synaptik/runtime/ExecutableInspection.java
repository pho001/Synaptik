package io.github.pho001.synaptik.runtime;

import java.util.List;
import java.util.Objects;

/**
 * Detached structural summary of the actual optimized native program, not reconstructed HLO text.
 * Element types use the pinned XLA PrimitiveType names in lower case (for example {@code f32}).
 * Tuple instructions report {@code tuple} and no array dimensions; nested tuple shapes are omitted.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="physicalMetadata"}
 * @param format native structural format identifier; not serialized executable bytes
 * @param computations detached computations, including fusion bodies reported by the compiler
 * @param memory native compiler estimates, not measured process memory
 */
public record ExecutableInspection(String format, List<Computation> computations, MemoryStats memory) {
    /**
     * Copies a detached native-program summary without retaining native resources.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="physicalMetadata"}
     * @param format native structural format name, not source-language reconstruction
     * @param computations copied compiler-reported computations including fusion bodies
     * @param memory detached native compiler estimates, retaining unknown sentinel values
     */
    public ExecutableInspection {
        Objects.requireNonNull(format, "format");
        computations = List.copyOf(computations);
        Objects.requireNonNull(memory, "memory");
    }

    /**
     * Copies one compiler computation and its ordered instructions.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="physicalMetadata"}
     * @param name compiler computation name
     * @param fusion whether this is a fusion computation rather than an ordinary computation
     * @param instructions detached instruction records in compiler-reported order
     */
    public record Computation(String name, boolean fusion, List<Instruction> instructions) {
        /**
         * Copies one compiler computation and its ordered instructions.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="physicalMetadata"}
         * @param name native computation label
         * @param fusion whether this computation is a fusion body
         * @param instructions copied compiler instruction records; native ids connect their operands
         */
        public Computation {
            Objects.requireNonNull(name, "name");
            instructions = List.copyOf(instructions);
        }
    }

    /**
     * Copies one optimized instruction and its operand references.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="physicalMetadata"}
     * @param id native instruction id used by operand references
     * @param name native diagnostic instruction name
     * @param opcode optimized operation, not necessarily a frontend operation
     * @param elementType lower-case native primitive type; tuple for tuple instructions
     * @param dimensions array extents; empty for scalars and non-array tuples
     * @param operandIds native ids of input instructions
     */
    public record Instruction(long id, String name, String opcode, String elementType,
                              List<Long> dimensions, List<Long> operandIds) {
        /**
         * Copies one optimized instruction and its operand references.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="physicalMetadata"}
         * @param id native id used to connect instruction operands
         * @param name native diagnostic label
         * @param opcode optimized native operation name
         * @param elementType lower-case native primitive name or tuple
         * @param dimensions copied array extents; empty for scalar or tuple
         * @param operandIds copied ordered ids of input instructions
         */
        public Instruction {
            Objects.requireNonNull(name, "name");
            Objects.requireNonNull(opcode, "opcode");
            Objects.requireNonNull(elementType, "elementType");
            dimensions = List.copyOf(dimensions);
            operandIds = List.copyOf(operandIds);
        }
    }

    /**
     * Native compiler estimates for default/device memory, not measured RSS or allocator peaks.
     * Native unknown values (including {@code -1}) are retained verbatim; host-only fields are not
     * included, and codeBytes is the native generated-code estimate rather than the HLO size.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="physicalMetadata"}
     * @param argumentBytes estimated argument storage bytes
     * @param outputBytes estimated result storage bytes
     * @param aliasBytes estimated aliased argument/result bytes
     * @param temporaryBytes estimated temporary storage bytes
     * @param codeBytes estimated generated native code bytes
     * @param peakBytes native peak-memory estimate
     * @param totalAllocationBytes total native allocation estimate
     */
    public record MemoryStats(long argumentBytes, long outputBytes, long aliasBytes,
                              long temporaryBytes, long codeBytes, long peakBytes,
                              long totalAllocationBytes) {}
}
