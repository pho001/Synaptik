package io.github.pho001.synaptik.tensor.precision;

import io.github.pho001.synaptik.tensor.dtype.DataType;

import java.util.Objects;
import java.util.Optional;
import java.util.function.Supplier;

/**
 * Immutable lexical configuration for constructing new expressions in mixed precision.
 * A scope inserts ordinary casts through operation factories; it never changes existing tensors,
 * parameter storage, capture, or native compilation policy. The context is a {@link ScopedValue},
 * not a process-wide toggle, and is restored on normal and exceptional return. Concurrent threads
 * do not share mutable scope state; binding inheritance follows ScopedValue's structured rules.
 * Autograd and training-step assembly suspend autocast while constructing derivatives and updates.
 * <p>A lexical scope affects only expressions constructed by its callback:</p>
 * <pre>{@code
 * var left = io.github.pho001.synaptik.tensor.Tensor.full(
 *     io.github.pho001.synaptik.tensor.shape.Shape.of(2, 2),
 *     io.github.pho001.synaptik.tensor.dtype.ScalarValue.float32(1));
 * var right = left; // Both operands: FLOAT32[2,2], all elements one.
 * var product = Autocast.to(DataType.BFLOAT16).call(() -> left.matmul(right));
 * // product: lazy BFLOAT16[2,2], mathematical elements two.
 * }</pre>
 * <p>A sensitive reduction in that scope can instead widen eligible operands to FLOAT32.
 * Reading a result still requires ordinary graph execution. Nested
 * {@code Autocast.disabled().call(...)} restores ordinary dtype inference locally.</p>
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportAutocast"}
 *
 * @see AutocastRules
 */
public final class Autocast {
    private static final ScopedValue<Autocast> CONTEXT = ScopedValue.newInstance();
    private static final Autocast DISABLED = new Autocast(Optional.empty());
    private static final Autocast FLOAT16 = new Autocast(Optional.of(DataType.FLOAT16));
    private static final Autocast BFLOAT16 = new Autocast(Optional.of(DataType.BFLOAT16));

    private final Optional<DataType> target;

    private Autocast(Optional<DataType> target) {
        this.target = target;
    }

    /**
     * Selects the preferred type of autocast-eligible low-precision operations.
     * Sensitive operations use FLOAT32; FLOAT64 operands are never implicitly narrowed.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportAutocast"}
     *
     * @param type FLOAT16 or BFLOAT16, never null
     * @return reusable immutable scope configuration; no scope is activated yet
     * @throws NullPointerException if type is null
     * @throws IllegalArgumentException if type is not FLOAT16 or BFLOAT16
     */
    public static Autocast to(DataType type) {
        return switch (Objects.requireNonNull(type, "type")) {
            case FLOAT16 -> FLOAT16;
            case BFLOAT16 -> BFLOAT16;
            default -> throw new IllegalArgumentException("Autocast requires FLOAT16 or BFLOAT16, but was " + type);
        };
    }

    /**
     * Selects ordinary operation construction, including inside an enabled scope.
     * Disabling does not convert existing low-precision tensors back to FLOAT32.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportAutocast"}
     *
     * @return reusable immutable disabled configuration; no scope is activated yet
     */
    public static Autocast disabled() {
        return DISABLED;
    }

    /**
     * Constructs a caller result under this configuration, restoring the previous binding on exit.
     * The result may retain the constructed expressions, but not a live scope.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportAutocast"}
     *
     * @param body callback invoked once, never null; unchecked failures propagate unchanged
     * @param <T> caller result type
     * @return the exact callback result, including null if the callback returns null
     * @throws NullPointerException if body is null
     */
    public <T> T call(Supplier<T> body) {
        Objects.requireNonNull(body, "body");
        if (current() == this) return body.get();
        return ScopedValue.where(CONTEXT, this).call(body::get);
    }

    /**
     * Runs construction under this configuration, restoring the previous binding on exit.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportAutocast"}
     *
     * @param body callback invoked once, never null; unchecked failures propagate unchanged
     * @throws NullPointerException if body is null
     */
    public void run(Runnable body) {
        Objects.requireNonNull(body, "body");
        if (current() == this) body.run();
        else ScopedValue.where(CONTEXT, this).run(body);
    }

    /**
     * {@return whether the current lexical context enables operation-level autocasting}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportAutocast"}
     */
    public static boolean isEnabled() {
        return current() != DISABLED;
    }

    /**
     * Returns the current preferred low type, not the type of every operation or stored parameter.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportAutocast"}
     *
     * @return cached immutable selection, or empty outside autocast and in disabled subscopes
     */
    public static Optional<DataType> currentType() {
        return current().target;
    }

    private static Autocast current() {
        return CONTEXT.isBound() ? CONTEXT.get() : DISABLED;
    }
}
