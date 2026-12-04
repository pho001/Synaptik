/**
 * Immutable typed descriptions of tensor mathematics and their pure descriptor rules.
 *
 * <h2>Descriptions, occurrences and execution</h2>
 * <p>An {@link io.github.pho001.synaptik.tensor.operation.Operation} record stores the
 * mathematical operation and its semantic attributes. It does not own an input tensor,
 * allocate a result buffer or identify a graph occurrence. A
 * {@link io.github.pho001.synaptik.tensor.TensorProducer} supplies occurrence identity,
 * ordered operands and output slots. Equal operation records can therefore occur at
 * different places in a graph without becoming the same computation.</p>
 *
 * <p>{@link io.github.pho001.synaptik.tensor.operation.OperationInference#infer}
 * validates ordered dtype/shape descriptors and returns the canonical output descriptors.
 * Family-specific inference classes expose the same rules when the family is already
 * known. Successful inference establishes symbolic compatibility, not backend support,
 * compilation success or numerical evaluation. Runtime index bounds, duplicate scatter
 * targets and constraints on unresolved dimensions cannot all be decided from metadata.</p>
 *
 * <h2>Choosing an operation family</h2>
 * <p>{@link io.github.pho001.synaptik.tensor.operation.ElementwiseOperation} describes
 * pointwise arithmetic, predicates and activations;
 * {@link io.github.pho001.synaptik.tensor.operation.ReductionOperation} describes
 * contributor domains, statistics and ordering. Logical indexed reads and functional
 * updates belong to {@link io.github.pho001.synaptik.tensor.operation.IndexOperation};
 * contractions belong to {@link io.github.pho001.synaptik.tensor.operation.LinearOperation}.
 * Spatial windows and their adjoints are
 * {@link io.github.pho001.synaptik.tensor.operation.SpatialOperation} values. Named
 * normalization, loss and attention semantics belong to
 * {@link io.github.pho001.synaptik.tensor.operation.NeuralOperation}. Explicit stochastic
 * state and nested graph bodies use
 * {@link io.github.pho001.synaptik.tensor.operation.StructuredOperation}.</p>
 *
 * <h2>Descriptor-only example</h2>
 * <p>The following fragment initializes an actual symbolic input but asks only for
 * metadata. It does not evaluate or read back the mathematical sums.</p>
 * <pre>{@code
 * import io.github.pho001.synaptik.tensor.Tensor;
 * import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
 * import io.github.pho001.synaptik.tensor.shape.Shape;
 * import io.github.pho001.synaptik.tensor.operation.Operation;
 * import io.github.pho001.synaptik.tensor.operation.OperationInference;
 * import java.util.List;
 *
 * var input = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
 * // Symbolic FLOAT32 [2,3]: [[2,2,2],[2,2,2]].
 * var sum = new Operation.Sum(List.of(1), true);
 * var outputs = OperationInference.infer(sum, List.of(input.descriptor()));
 * // One FLOAT32 [2,1] descriptor; mathematical values would be [[6],[6]].
 * }</pre>
 *
 * <h2>Attribute and axis conventions</h2>
 * <p>Records copy list-valued metadata where declared by their constructors. Canonical
 * operation axes are generally non-negative; convenience normalization helpers explicitly
 * state when negative axes or indices are accepted. A
 * {@link io.github.pho001.synaptik.tensor.operation.SliceSpec} uses starts and lengths,
 * not exclusive ends, and preserves signed steps and caller axis order. Spatial attribute
 * records separate kernel size, window stride, symmetric padding and kernel dilation.
 * They validate geometry independently of the tensor-aware inference checks.</p>
 *
 * <p>Floating algorithms and internal accumulation order are backend-selected unless an
 * individual operation states a stronger rule. A declared low-precision result is not a
 * promise of FLOAT32 accumulation. Refer to individual operations for NaN, infinity,
 * signed-zero, empty-domain and dtype-promotion semantics rather than inferring them from
 * an arithmetic decomposition. Scan presence and row-provenance helpers describe lexical
 * control and isolation, not numerical zero masking.</p>
 */
package io.github.pho001.synaptik.tensor.operation;
