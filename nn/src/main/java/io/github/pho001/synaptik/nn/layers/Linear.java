package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.precision.AutocastRules;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Immutable symbolic affine declaration with weight shaped {@code [outFeatures, inFeatures]}.
 * Parameter leaves have no storage or initial values. Supply their values separately through
 * the state API; constructing or applying a layer never initializes or changes those leaves.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="linearInspection"}
 */
public final class Linear {
    private final PrecisionPolicy policy;
    private final Tensor weight;
    private final Optional<Tensor> bias;
    private final StateSchema schema;
    private final Map<String, Tensor> stateInputs;
    private final List<String> parameters;

    /**
     * Declares named parameter inputs using the policy's canonical parameter type.
     *
     * @param name stable state path prefix, validated by {@link StateEntry}
     * @param inFeatures positive input feature count
     * @param outFeatures positive output feature count
     * @param bias whether to declare an {@code [outFeatures]} bias
     * @param policy explicit precision policy, never a global default
     * @throws IllegalArgumentException if feature counts are not positive or the resulting state paths are invalid
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="linearDeclaration"}
     */
    public Linear(String name, long inFeatures, long outFeatures, boolean bias, PrecisionPolicy policy) {
        Objects.requireNonNull(name, "name");
        this.policy = Objects.requireNonNull(policy, "policy");
        if (inFeatures <= 0 || outFeatures <= 0) {
            throw new IllegalArgumentException("Linear feature counts must be positive");
        }
        String weightName = name + "/weight";
        String biasName = name + "/bias";
        StateEntry weightEntry = new StateEntry(weightName, StateRole.PARAMETER,
                new TensorDescriptor(policy.parameterType(), Shape.of(outFeatures, inFeatures)));
        this.schema = new StateSchema(bias
                ? List.of(weightEntry, new StateEntry(biasName, StateRole.PARAMETER,
                        new TensorDescriptor(policy.parameterType(), Shape.of(outFeatures))))
                : List.of(weightEntry));
        var inputs = new LinkedHashMap<String, Tensor>();
        for (StateEntry entry : schema.entries()) {
            inputs.put(entry.name(), Tensor.input(entry.descriptor()));
        }
        this.stateInputs = Collections.unmodifiableMap(inputs);
        this.parameters = schema.entries().stream().map(StateEntry::name).toList();
        this.weight = inputs.get(weightName);
        this.bias = Optional.ofNullable(inputs.get(biasName));
    }

    /**
     * Returns the explicit precision policy without opening an autocast scope.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="linearInspection"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public PrecisionPolicy policy() {
        return policy;
    }

    /**
     * Returns the original symbolic [outFeatures,inFeatures] parameter input, never initialized values.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="linearInspection"}
     * @return lazy tensor expression with the documented dtype and shape, not evaluated element storage
     */
    public Tensor weight() {
        return weight;
    }

    /**
     * Returns the optional original symbolic [outFeatures] bias leaf; absence means no bias was declared.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="linearInspection"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public Optional<Tensor> bias() {
        return bias;
    }

    /**
     * Returns immutable canonical state declarations, including parameters, buffers and RNG.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="linearInspection"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public StateSchema schema() {
        return schema;
    }

    /**
     * Immutable canonical-name bindings to the original parameter input identities.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="linearInspection"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public Map<String, Tensor> stateInputs() {
        return stateInputs;
    }

    /**
     * Parameter names in the schema's canonical order.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="linearInspection"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public List<String> parameters() {
        return parameters;
    }

    /**
     * Assembles {@code input @ weight.transpose() + bias} in the effective compute type.
     * Outside autocast, accepts only the policy's parameter or compute type. Inside a raw scope,
     * F32/F16/BF16 layers accept any of those three input types and use the scoped low target,
     * including bias. FLOAT64 remains explicit and is never implicitly narrowed.
     * The input must have rank at least one and a final axis compatible with {@code inFeatures};
     * compatible leading batch dimensions may be symbolic.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="linearDeclaration"}
     * @param input floating activation [...,inFeatures], rank at least one, in an admitted parameter/compute or scoped dtype
     * @throws IllegalArgumentException if dtype, rank or final feature geometry is incompatible with the declaration
     * @return lazy tensor expression with the documented dtype and shape, not evaluated element storage
     */
    public Tensor forward(Tensor input) {
        Objects.requireNonNull(input, "input");
        DataType inputType = input.descriptor().dataType();
        boolean scopedInput = Autocast.isEnabled() && policy.parameterType() != DataType.FLOAT64
                && (inputType == DataType.FLOAT32 || inputType == DataType.FLOAT16
                || inputType == DataType.BFLOAT16);
        if (!scopedInput && inputType != policy.parameterType() && inputType != policy.computeType()) {
            throw new IllegalArgumentException("Linear input type " + inputType
                    + " is incompatible with " + policy);
        }
        if (input.descriptor().shape().rank() < 1) {
            throw new IllegalArgumentException("Linear input must have rank at least one");
        }
        var data = computeValue(input);
        var weights = computeValue(weight);
        return bias.isPresent() ? data.linear(weights, computeValue(bias.orElseThrow())) : data.linear(weights);
    }

    private Tensor computeValue(Tensor value) {
        DataType type = AutocastRules.computeType(policy.computeType());
        return value.descriptor().dataType() == type
                ? value : value.cast(type);
    }
}
