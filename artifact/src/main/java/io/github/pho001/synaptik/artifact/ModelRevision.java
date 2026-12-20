package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.internal.CapturedPrecision;
import io.github.pho001.synaptik.artifact.internal.ProgramCodec;
import io.github.pho001.synaptik.artifact.internal.RevisionAnnotations;
import io.github.pho001.synaptik.artifact.internal.RevisionCapture;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationRecipe;
import io.github.pho001.synaptik.nn.initialization.InitializationRole;
import io.github.pho001.synaptik.nn.initialization.InitializationSettings;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.internal.ActivationStep;
import io.github.pho001.synaptik.nn.internal.SnapshotInitializer;
import io.github.pho001.synaptik.nn.model.AuthoredLinear;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import java.lang.foreign.MemorySegment;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.function.BiFunction;
import java.util.stream.IntStream;

/**
 * Cold editing of a model definition and preparation of a separate model artifact.
 * A revision can reuse state with matching owners and slot declarations. Preparing training captures
 * a fresh objective and fresh optimizer state. Opening an artifact for execution continues to
 * use its stored programs directly.
 *
 * <p>Authored models open directly from their source. A source-free tensor graph can
 * project its stored outputs ({@code captured:N}) or other saved logical values
 * ({@code value:N}), but does not have an editable NN definition or support preparing
 * new training. To author an independent replacement, use {@link #createNative(List, PrecisionPolicy)}.
 * To convert a historical inspection hierarchy, use {@link ArtifactMigration} first.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="modelRevision"}
 */
public final class ModelRevision {
    private final ModelArtifact source;
    private final ModelStructure definition;
    private final ModelStructure authoredDefinition;
    private final Model.Source authored;
    private final Map<Map.Entry<UUID, String>, DraftInitializer> draftInitializers;

    private final Set<Map.Entry<UUID, String>> promoted;

    private record DraftInitializer(StateEntry entry, Model.Initialization recipe) {}

    private ModelRevision(ModelArtifact source, ModelStructure definition, ModelStructure authoredDefinition,
                          Model.Source authored, Map<Map.Entry<UUID, String>, DraftInitializer> draftInitializers, Set<Map.Entry<UUID, String>> promoted) {
        this.source = source;
        this.definition = Objects.requireNonNull(definition, "definition");
        this.authoredDefinition = authoredDefinition;
        this.authored = authored;
        this.draftInitializers = draftInitializers;
        this.promoted = promoted;
    }

    /**
     * Opens a new revision from an admitted tensor artifact. A native definition is used
     * directly; a source-free program opens for captured output projection.
     * @param source stored model to use as the base of the new version
     * @return revision with an authored definition or a captured inference scope
     * @throws IllegalArgumentException if the program uses structured inference
     */
    public static ModelRevision open(ModelArtifact source) {
        Objects.requireNonNull(source, "source");
        var program = source.program();
        if (program.structuredInference().isPresent())
            throw new IllegalArgumentException("NN revisions require a tensor inference graph, not structured inference");
        if (program.source().isPresent()) return authoredRevision(source, program.source().orElseThrow(), Map.of(), Set.of());
        return new ModelRevision(source, CapturedProjection.definition(program.inference(), CapturedPrecision.read(program)),
                null, null, Map.of(), Set.of());
    }

    private static ModelRevision authoredRevision(ModelArtifact artifact, Model.Source authored,
                                                  Map<Map.Entry<UUID, String>, DraftInitializer> initializers,
                                                  Set<Map.Entry<UUID, String>> promoted) {
        var definition = authoredDefinition(authored.structure(), authored.graph(), new IdentityHashMap<>());
        return new ModelRevision(artifact, definition, definition, authored, initializers, promoted);
    }

    private ModelRevision reviseAuthored(Model.Source next) {
        next = AuthoredInitialization.pruneDeclaredSeeds(next);
        if (draftInitializers.isEmpty()) return authoredRevision(source, next, draftInitializers, promoted);
        var retained = new HashMap<Map.Entry<UUID, String>, DraftInitializer>();
        var resizedSeeds = new HashMap<String, Long>();
        for (var entry : next.computation().schema().entries()) {
            var key = identity(next.stateSlots().get(entry.name()));
            var initializer = draftInitializers.get(key);
            if (initializer == null) continue;
            if (initializer.entry().equals(entry)) retained.put(key, initializer);
            else if (entry.role() == StateRole.PARAMETER && initializer.entry().role() == entry.role()
                    && !(initializer.recipe().initializer() instanceof SnapshotInitializer)) {
                // A descriptor-bound callback cannot be reused, but the surviving owner keeps its declared seed.
                resizedSeeds.put(entry.name(), initializer.recipe().seed());
            }
        }
        return authoredRevision(source, AuthoredInitialization.withDeclaredSeeds(next, resizedSeeds), Map.copyOf(retained), promoted);
    }

    /**
     * Starts a native Wired draft with exact data inputs and independent passthrough publications.
     * @param inputs ordered public data descriptors
     * @param precision model precision policy
     * @return a fresh authored draft with no saved phases or state
     */
    public static ModelRevision createNative(List<TensorDescriptor> inputs, PrecisionPolicy precision) {
        return createNative(inputs, IntStream.range(0, inputs.size()).mapToObj(i -> "input_" + i).toList(), precision);
    }

    /**
     * Starts a fresh native Wired draft with explicit input names, for example when replacing a saved computation.
     * Outputs initially pass through the inputs; state and phases from any replaced model are not inherited.
     * @param inputs ordered public data descriptors
     * @param inputNames distinct names in the same order as the descriptors
     * @param precision model precision policy
     * @return a fresh authored draft
     */
    public static ModelRevision createNative(List<TensorDescriptor> inputs, List<String> inputNames, PrecisionPolicy precision) {
        return authoredRevision(null, AuthoredDraft.empty(inputs, inputNames, precision), Map.of(), Set.of());
    }

    /** {@return the current immutable definition including declared layer and port metadata} */
    public ModelStructure definition() { return definition; }

    /**
     * Drafts presentation edits to authored uses or selects outputs of a captured graph.
     * Captured inputs, state and precision cannot be edited; missing non-output attributes
     * are retained. Output descriptors are derived from the selected references when building.
     * Use typed operations to change authored computations, or create a separate draft to
     * replace a captured graph.
     * @param next edited authored view or captured output selection
     * @return revision with the same model and edited view
     * @throws IllegalArgumentException if a captured computation is replaced instead of selecting its outputs
     */
    public ModelRevision withDefinition(ModelStructure next) {
        Objects.requireNonNull(next, "next");
        if (authored == null) {
            if (!isCapturedProjection(definition, next))
                throw new IllegalArgumentException("A captured revision can only select outputs; use createNative for a replacement.");
            CapturedProjection.requireDestinations(next);
            var attributes = next.attributes();
            for (var entry : definition.attributes().entrySet()) {
                if (entry.getKey().startsWith("output/") || attributes.containsKey(entry.getKey())) continue;
                if (attributes == next.attributes()) attributes = new HashMap<>(attributes);
                attributes.put(entry.getKey(), entry.getValue());
            }
            if (attributes != next.attributes()) next = new ModelStructure(next.layer(), List.of(), attributes);
        }
        return new ModelRevision(source, next, authoredDefinition, authored, draftInitializers, promoted);
    }

    private static boolean isCapturedProjection(ModelStructure original, ModelStructure next) {
        var before = original.layer();
        var after = next.layer();
        if (!after.kind().equals(before.kind()) || !after.name().equals(before.name())
                || !after.inputs().equals(before.inputs()) || !after.stateNames().equals(before.stateNames())
                || !next.children().isEmpty() || next.useId().isPresent() || !next.stateUses().isEmpty()) return false;
        for (var entry : next.attributes().entrySet()) {
            if (!entry.getKey().startsWith("output/") && !entry.getValue().equals(original.attributes().get(entry.getKey())))
                return false;
        }
        return true;
    }

    /**
     * Exposes the current authored revision with region-local operands and public input bindings.
     * Graph IDs are relative to this exact revision; after an edit, resolve uses again by their UUIDs.
     * @return source after pending changes, or empty for captured inference
     */
    public Optional<Model.Source> authoredSource() {
        return authored == null ? Optional.empty() : Optional.of(authoredDraft());
    }

    /**
     * Identifies buffers that can become parameters without changing how the model uses them.
     * @return canonical names of stored buffers verified as read-only affine weights or biases in every use
     */
    public Set<String> convertibleBuffers() {
        return authored == null || source == null ? Set.of() : AffineBuffers.eligible(authoredDraft(), source.program());
    }

    /**
     * Converts verified buffers to parameters while retaining their stored bytes on {@link #build(boolean) build(true)}.
     * Each shared slot has one training choice. Other slots keep their role and selection.
     * @param selection canonical buffer names mapped to true for trainable or false for frozen
     * @return the revised model without the previous optimizer or run cursor
     * @throws IllegalArgumentException if any selected buffer is ineligible
     */
    public ModelRevision withParameters(Map<String, Boolean> selection) {
        var choices = Map.copyOf(selection);
        if (choices.isEmpty()) return this;
        var eligible = convertibleBuffers();
        for (var name : choices.keySet()) if (!eligible.contains(name))
            throw new IllegalArgumentException("Expected a private read-only affine buffer: " + name);
        var draft = authoredDraft();
        var entries = new ArrayList<>(draft.computation().schema().entries());
        var slots = new HashMap<>(draft.stateSlots());
        var converted = new HashSet<>(promoted);
        choices.forEach((name, trainable) -> {
            int index = draft.computation().schema().indexOf(name);
            entries.set(index, new StateEntry(name, StateRole.PARAMETER, entries.get(index).descriptor()));
            var slot = slots.get(name);
            converted.add(identity(slot));
            slots.put(name, new Model.StateSlot(slot.ownerId(), slot.localName(), trainable, Optional.empty()));
        });
        var next = AuthoredHead.revised(draft, draft.graph(), draft.structure(), entries, slots);
        return authoredRevision(source, next, draftInitializers, Set.copyOf(converted));
    }

    /**
     * Retypes the public inputs of an authored revision without changing their order, names or element types.
     * Output shapes are inferred from the authored graph. When building with state reuse, compatible slots
     * retain their values and any incompatible Linear weight requires a saved initialization recipe.
     * @param shapes one shape per public input, in authored input order
     * @return edited revision over the same base state
     * @throws IllegalArgumentException if the revision is not authored, the input count differs,
     *         or the affected computation cannot be safely retyped
     */
    public ModelRevision withInputShapes(List<Shape> shapes) {
        var draft = requireAuthored();
        var next = AuthoredAffineGeometry.retypePublicInputs(draft, List.copyOf(shapes));
        return next == draft ? this : reviseAuthored(next);
    }

    /**
     * Changes the label of an authored use without changing its identity or canonical state paths.
     * @param useId stable UUID of the selected use
     * @param name new display label
     * @return edited revision eligible to retain the exact saved phases and run
     */
    public ModelRevision withUseName(UUID useId, String name) {
        StateEntry.validateName(name);
        var draft = requireAuthored();
        var use = AuthoredModelEdit.declaration(draft, useId);
        var layer = use.layer();
        if (layer.name().equals(name)) return this;
        var renamed = new LayerInfo(name, layer.kind(), layer.inputs(), layer.outputs(), layer.stateNames());
        var tree = AuthoredModelEdit.editUse(draft.structure(), useId, current -> new ModelStructure(renamed,
                current.children(), current.attributes(), current.useId(), current.stateUses(), current.anchor()));
        return reviseAuthored(AuthoredModelEdit.withStructure(draft, tree));
    }

    /**
     * Checks whether a root-region Linear reaches a public result through at most enclosing
     * publication aliases, without any other consumer or state publication.
     * @param useId stable UUID of the selected authored use
     * @return whether the use has a terminal publication; false for captured inference
     * @throws IllegalArgumentException if the use is absent from an authored revision
     */
    public boolean isTerminalLinear(UUID useId) {
        if (authored == null) return false;
        var draft = authoredDraft();
        return AuthoredHead.isTerminalLinear(draft, AuthoredModelEdit.declaration(draft, useId));
    }

    /**
     * Replaces a terminal, published Linear in the root region with a newly owned affine map on the same input.
     * The new use keeps the label, bias presence and unshared canonical paths, but has fresh
     * identities and default Glorot-uniform weights and zero bias, even at the original width.
     * @param useId stable UUID of the old head
     * @param outFeatures positive output width
     * @param seed root seed for the replacement's named initialization
     * @return edited revision; building it never retains the old head or its run
     * @throws IllegalArgumentException if the use is not a supported Linear head, its state is shared,
     *         or the renewed computation is invalid
     */
    public ModelRevision withLinearHead(UUID useId, long outFeatures, long seed) {
        return withLinearHead(useId, outFeatures, seed, Set.of());
    }

    /**
     * Replaces a published terminal Linear, deliberately keeping named state roles of the old head.
     * Each kept role must have exactly the required descriptor. All other roles receive fresh owners
     * and cannot replace a parameter shared with another use.
     * @param useId stable UUID of the old head
     * @param outFeatures positive output width
     * @param seed root seed for the replacement's fresh state
     * @param retainedRoles local roles ({@code weight} or {@code bias}) whose bindings and values stay shared
     * @return edited revision with a new head identity
     * @throws IllegalArgumentException if the head, requested binding or resulting computation is invalid
     */
    public ModelRevision withLinearHead(UUID useId, long outFeatures, long seed, Set<String> retainedRoles) {
        var draft = requireAuthored();
        var use = AuthoredModelEdit.declaration(draft, useId);
        try {
            var next = AuthoredHead.replace(draft, use, outFeatures, seed, Set.copyOf(retainedRoles));
            return reviseAuthored(AuthoredLinear.withRetainedSlotRecipes(draft, next));
        } catch (IllegalArgumentException error) {
            throw new IllegalArgumentException(use.layer().name() + ": " + error.getMessage(), error);
        }
    }

    /**
     * Changes the width of an anchored Linear while retaining its use and state owner identities.
     * Supported downstream uses are retyped from the actual graph. Slots whose descriptors change
     * require a saved initialization recipe; unchanged compatible slots keep their exact bytes.
     * @param useId stable UUID of the Linear use
     * @param outFeatures positive output width
     * @return edited revision over the same base state
     * @throws IllegalArgumentException if the use or resulting geometry cannot be safely retyped
     */
    public ModelRevision withLinearWidth(UUID useId, long outFeatures) {
        var draft = requireAuthored();
        var use = AuthoredModelEdit.declaration(draft, useId);
        try {
            var next = AuthoredHead.resize(draft, use, outFeatures);
            return next == draft ? this : reviseAuthored(next);
        } catch (IllegalArgumentException error) {
            throw new IllegalArgumentException(use.layer().name() + ": " + error.getMessage(), error);
        }
    }

    /**
     * Removes a root-region authored leaf, using an explicit graph value in its place.
     * The revision retains other uses, including detached ones, and state still required by them
     * or by published computation.
     * @param useId stable UUID of the use to remove
     * @param replacement source value taking the removed use's place in consumers and publications
     * @return edited revision over the same base state
     * @throws IllegalArgumentException if the use cannot be safely bypassed by the replacement
     */
    public ModelRevision withoutUse(UUID useId, ModelStructure.Anchor replacement) {
        var draft = requireAuthored();
        var use = AuthoredModelEdit.declaration(draft, useId);
        try {
            return reviseAuthored(AuthoredRemoval.remove(draft, use, Objects.requireNonNull(replacement, "replacement")));
        } catch (IllegalArgumentException error) {
            throw new IllegalArgumentException(use.layer().name() + ": " + error.getMessage(), error);
        }
    }

    /**
     * Changes the coefficient of an anchored LeakyReLU or ELU without replacing its use.
     * @param useId stable UUID of the activation
     * @param coefficient finite negative slope or ELU alpha, interpreted in the activation's floating format
     * @return edited revision with the same input and use identity
     * @throws IllegalArgumentException if the use or coefficient cannot be edited
     */
    public ModelRevision withActivationParameter(UUID useId, double coefficient) {
        return editActivation(useId, ActivationEdit.COEFFICIENT, Double.toString(coefficient));
    }

    /**
     * Changes the axis of an anchored Softmax or LogSoftmax.
     * @param useId stable UUID of the activation
     * @param axis signed axis in the activation's input rank
     * @return edited revision with the same input and use identity
     * @throws IllegalArgumentException if the use or axis cannot be edited
     */
    public ModelRevision withActivationAxis(UUID useId, int axis) {
        return editActivation(useId, ActivationEdit.AXIS, Integer.toString(axis));
    }

    /**
     * Selects the exact or tanh implementation of an anchored GELU.
     * @param useId stable UUID of the activation
     * @param tanhApproximation true for the tanh approximation, false for the exact activation
     * @return edited revision with the same input and use identity
     * @throws IllegalArgumentException if the use is not an editable GELU
     */
    public ModelRevision withGeluApproximation(UUID useId, boolean tanhApproximation) {
        return editActivation(useId, ActivationEdit.GELU, Boolean.toString(tanhApproximation));
    }

    /**
     * Changes the explicit ordered axes and dimension-retention policy of an anchored reduction.
     * @param useId stable UUID of the reduction
     * @param axes signed axes in caller order, copied immediately; empty selects no dimensions
     * @param keepDimensions whether reduced dimensions remain as ones
     * @return edited revision with the same input and use identity
     * @throws IllegalArgumentException if the use or changed reduction cannot be edited
     */
    public ModelRevision withReductionAxes(UUID useId, int[] axes, boolean keepDimensions) {
        var draft = requireAuthored();
        var use = AuthoredModelEdit.find(draft, useId);
        try {
            var next = AuthoredReduction.revise(draft, use, axes, keepDimensions);
            return next == draft ? this : reviseAuthored(next);
        } catch (IllegalArgumentException | IndexOutOfBoundsException error) {
            throw new IllegalArgumentException(use.declaration().layer().name() + ": " + error.getMessage(), error);
        }
    }

    /**
     * Changes the typed target shape of an anchored reshape, expand, full, or iota.
     * @param useId stable UUID of the transform
     * @param shape new logical target shape, including any symbolic dimensions
     * @return the edited revision
     */
    public ModelRevision withTransformShape(UUID useId, Shape shape) {
        Objects.requireNonNull(shape, "shape");
        return editTransform(useId, (draft, use) -> AuthoredTransform.shape(draft, use, shape));
    }

    /**
     * Changes the declared axes of an anchored permute, squeeze, expandDims, or flatten.
     * @param useId stable UUID of the transform
     * @param axes signed axes in declaration order; for flatten, the inclusive first and last axes
     * @return the edited revision
     */
    public ModelRevision withTransformAxes(UUID useId, int... axes) {
        return editTransform(useId, (draft, use) -> AuthoredTransform.axes(draft, use, axes));
    }

    /**
     * Replaces an anchored literal reshape with a singleton insertion at the given axis.
     * The current logical result must be unchanged. After the edit, the result follows the
     * input dimensions instead of retaining the literal target when the input is retyped.
     * An existing singleton insertion is accepted only at its actual axis.
     * @param useId stable UUID of the transform
     * @param axis signed insertion axis, normalized against the current input rank
     * @return the edited revision, or this revision if the insertion already matches
     * @throws IllegalArgumentException if the use is not a matching native reshape or singleton insertion
     */
    public ModelRevision withSingletonInsertion(UUID useId, int axis) {
        return editTransform(useId, (draft, use) -> AuthoredTransform.singletonInsertion(draft, use, axis));
    }

    /**
     * Changes the signed axis and bounds of an anchored slice.
     * @param useId stable UUID of the slice
     * @param axis signed axis
     * @param start starting coordinate
     * @param end exclusive end coordinate
     * @param step nonzero signed stride
     * @return the edited revision
     */
    public ModelRevision withSliceRange(UUID useId, int axis, long start, long end, long step) {
        return editTransform(useId, (draft, use) -> AuthoredTransform.slice(draft, use, axis, start, end, step));
    }

    /**
     * Changes the repeats of an anchored tile.
     * @param useId stable UUID of the tile
     * @param repeats one repeat count for each input axis
     * @return the edited revision
     */
    public ModelRevision withTileRepeats(UUID useId, long... repeats) {
        return editTransform(useId, (draft, use) -> AuthoredTransform.tile(draft, use, repeats));
    }

    /**
     * Changes the extents and exact scalar padding of an anchored pad.
     * @param useId stable UUID of the pad
     * @param before padding before each input axis
     * @param after padding after each input axis
     * @param value exact typed scalar for padding
     * @return the edited revision
     */
    public ModelRevision withPadding(UUID useId, long[] before, long[] after, ScalarValue value) {
        return editTransform(useId, (draft, use) -> AuthoredTransform.pad(draft, use, before, after, value));
    }

    /**
     * Changes the logical result dtype of an explicit anchored cast.
     * @param useId stable UUID of the cast
     * @param type new logical dtype
     * @return the edited revision
     */
    public ModelRevision withCastType(UUID useId, DataType type) {
        return editTransform(useId, (draft, use) -> AuthoredTransform.cast(draft, use, type));
    }

    /**
     * Changes the exact typed scalar of an anchored full without changing its target shape.
     * @param useId stable UUID of the constant
     * @param value new exact typed scalar
     * @return the edited revision
     */
    public ModelRevision withFillValue(UUID useId, ScalarValue value) {
        return editTransform(useId, (draft, use) -> AuthoredTransform.fill(draft, use, value));
    }

    /**
     * Rebinds the shape and dtype reference of a zerosLike or onesLike without introducing a data edge.
     * @param useId stable UUID of the descriptor-only fill
     * @param reference a value in the fill's lexical region
     * @return the edited revision
     */
    public ModelRevision withDescriptorReference(UUID useId, ModelStructure.Anchor reference) {
        return editTransform(useId, (draft, use) -> DescriptorConstants.reconnect(draft, use.declaration(), reference));
    }

    private ModelRevision editTransform(UUID id, BiFunction<Model.Source, AuthoredModelEdit.Use, Model.Source> command) {
        var draft = requireAuthored();
        var use = AuthoredModelEdit.find(draft, id);
        try {
            var next = command.apply(draft, use);
            return next == draft ? this : reviseAuthored(next);
        } catch (IllegalArgumentException | IndexOutOfBoundsException error) {
            throw new IllegalArgumentException(use.declaration().layer().name() + ": " + error.getMessage(), error);
        }
    }

    /**
     * Changes the signed axis and selected coordinate of an anchored Select.
     * @param useId stable UUID of the selection
     * @param axis signed data axis
     * @param index signed coordinate on the axis
     * @return the edited revision
     */
    public ModelRevision withIndexSelection(UUID useId, int axis, long index) {
        return editTransform(useId, (draft, use) -> AuthoredTransform.coordinate(draft, use, axis, index));
    }

    /**
     * Changes the number of classes of an anchored OneHot.
     * @param useId stable UUID of the selection
     * @param depth class count
     * @return the edited revision
     */
    public ModelRevision withOneHotDepth(UUID useId, long depth) {
        return editTransform(useId, (draft, use) -> AuthoredTransform.oneHot(draft, use, depth));
    }

    /**
     * Changes the signed axis and rank policy of an anchored ArgMin or ArgMax.
     * @param useId stable UUID of the extremum
     * @param axis signed data axis
     * @param keepDimensions whether the selected axis remains as a singleton
     * @return the edited revision
     */
    public ModelRevision withExtremumAxis(UUID useId, int axis, boolean keepDimensions) {
        return editTransform(useId, (draft, use) -> AuthoredTransform.extremum(draft, use, axis, keepDimensions));
    }

    /**
     * Changes both native TopK result ports together, retaining their roles.
     * @param useId UUID of the TopK tuple or one fluent projection
     * @param k selected count
     * @param axis signed data axis
     * @return the edited revision
     */
    public ModelRevision withTopK(UUID useId, long k, int axis) {
        var draft = requireAuthored();
        var use = AuthoredModelEdit.declaration(draft, useId);
        try {
            var next = AuthoredTopK.revise(draft, use, k, axis);
            return next == draft ? this : reviseAuthored(next);
        } catch (IllegalArgumentException | IndexOutOfBoundsException error) {
            throw new IllegalArgumentException(use.layer().name() + ": " + error.getMessage(), error);
        }
    }

    /**
     * Changes the stride of an anchored max or average pooling window.
     * @param useId stable UUID of the window pooling use
     * @param strides positive strides in spatial axis order: width; height, width; or depth, height, width
     * @return the edited revision
     */
    public ModelRevision withPoolingStride(UUID useId, long... strides) {
        return editTransform(useId, (draft, use) -> AuthoredPooling.stride(draft, use, strides));
    }

    /**
     * Changes the stride of an anchored channel-first convolution or transposed convolution
     * without replacing its weight or bias slots.
     * @param useId stable UUID of the convolution use
     * @param strides positive strides in declared spatial axis order
     * @return the edited revision
     */
    public ModelRevision withConvolutionStride(UUID useId, long... strides) {
        return editTransform(useId, (draft, use) -> AuthoredConvolution.stride(draft, use, strides));
    }

    /**
     * Changes the variance or mean-square stabilizer without replacing normalization state.
     * @param useId stable UUID of the anchored normalization
     * @param epsilon finite positive stabilizer in the operation's precision
     * @return the edited revision
     */
    public ModelRevision withNormalizationEpsilon(UUID useId, double epsilon) {
        return editTransform(useId, (draft, use) -> AuthoredNormalization.revise(draft, use, epsilon, false));
    }

    /**
     * Changes the new-batch weight of the running statistics update, without replacing the buffers.
     * @param useId stable UUID of the anchored BatchNorm
     * @param momentum finite new-batch weight in [0,1]
     * @return the edited revision
     */
    public ModelRevision withBatchNormMomentum(UUID useId, double momentum) {
        return editTransform(useId, (draft, use) -> AuthoredNormalization.revise(draft, use, momentum, true));
    }

    /**
     * Checks whether a pass-through Dropout can be replaced by a training operation with its own stream.
     * @param useId stable UUID of a root layer
     * @return whether the layer is a disabled, one-input Dropout with no live controls or mask
     */
    public boolean canReplaceWithTrainingDropout(UUID useId) {
        if (authored == null) return false;
        try {
            return inactiveDropout(authoredDraft(), useId) != null;
        } catch (IllegalArgumentException unsupported) {
            return false;
        }
    }

    /**
     * Explicitly replaces a disabled Dropout with a new mode-dependent layer and its own RNG.
     * The old use is retired and all its consumers follow the replacement.
     * @param useId stable UUID of the inactive root use
     * @param probability finite training drop probability in [0,1)
     * @param seed seed for the new named stream unless the model's initialization settings specify a root seed
     * @return a revision with a new training computation
     */
    public ModelRevision withTrainingDropout(UUID useId, double probability, long seed) {
        var draft = AuthoredDraft.wireForEdit(requireAuthored());
        var use = inactiveDropout(draft, useId);
        if (use == null) throw new IllegalArgumentException("Expected a disabled single-output Dropout");
        var layer = Model.builder().precision(draft.precision()).inputExact(use.layer().inputs().getFirst())
                .seed(seed).named(dropoutPath(draft, use.layer().name())).dropout(probability).build();
        return withBlockState(AuthoredDraft.replacePassThrough(draft, use, requireNativeBlock(layer)), layer);
    }

    private static String dropoutPath(Model.Source draft, String label) {
        try {
            StateEntry.validateName(label);
        } catch (IllegalArgumentException invalidPath) {
            label = "dropout";
        }
        String path = label;
        for (int i = 1; draft.stateSlots().containsKey(path + "/rng"); i++) path = label + "/" + i;
        return path;
    }

    private static ModelStructure inactiveDropout(Model.Source draft, UUID id) {
        var target = AuthoredModelEdit.find(draft, id);
        var use = target.declaration();
        var layer = use.layer();
        if (!layer.kind().equals("Dropout") || !use.children().isEmpty() || !use.stateUses().isEmpty()
                || !layer.stateNames().isEmpty()
                || layer.inputs().size() != 1 || !layer.inputs().equals(layer.outputs())
                || !layer.inputs().getFirst().dataType().isFloating()
                || !(target.node().operation() instanceof GraphOperation.Primitive primitive)
                || !(primitive.operation() instanceof IndexOperation.Contiguous)) return null;
        AuthoredDraft.inlet(draft, id, 0);
        return use;
    }

    /**
     * Checks the mode, data, and RNG connections of a training Dropout.
     * @param useId stable UUID of the candidate use
     * @return whether the probability can be edited without replacing its stream
     */
    public boolean canChangeDropoutProbability(UUID useId) {
        if (authored == null) return false;
        try {
            return editableDropout(authored, AuthoredModelEdit.find(authored, useId)) != null;
        } catch (IllegalArgumentException unsupported) {
            return false;
        }
    }

    /**
     * Changes the training probability without replacing the dropout stream or its saved cursor.
     * @param useId stable UUID of the anchored Dropout
     * @param probability finite drop probability in [0,1)
     * @return the edited revision
     */
    public ModelRevision withDropoutProbability(UUID useId, double probability) {
        return editTransform(useId, (draft, use) -> {
            var drop = editableDropout(draft, use);
            if (drop == null) throw new IllegalArgumentException("Expected an authored Dropout use");
            return Double.compare(probability, drop.probability()) == 0 ? draft
                    : AuthoredModelEdit.replace(draft, use, drop.withProbability(probability).operation(), use.node().inputs());
        });
    }

    /**
     * Changes the finite positive frequency base of one anchored rotary position layer.
     * @param useId stable UUID of the rotary use
     * @param base new rotary frequency base
     * @return the edited revision
     */
    public ModelRevision withRotaryBase(UUID useId, double base) {
        return editTransform(useId, (draft, use) -> AuthoredPosition.base(draft, use, base));
    }

    /**
     * Changes the capacity of an independently owned anchored learned position table.
     * The old table is incompatible with the new shape; the new table needs a portable initializer.
     * @param useId stable UUID of the learned position use
     * @param capacity positive row capacity
     * @return the edited revision
     */
    public ModelRevision withPositionCapacity(UUID useId, long capacity) {
        return editTransform(useId, (draft, use) -> AuthoredPosition.capacity(draft, use, capacity));
    }

    private enum ActivationEdit { COEFFICIENT, AXIS, GELU }

    private ModelRevision editActivation(UUID useId, ActivationEdit edit, String value) {
        var draft = requireAuthored();
        var use = AuthoredModelEdit.find(draft, useId);
        var layer = use.declaration().layer();
        var activation = ActivationStep.forKind(layer.kind());
        boolean valid = switch (edit) {
            case COEFFICIENT -> activation == ActivationStep.LEAKY_RELU || activation == ActivationStep.ELU;
            case AXIS -> activation == ActivationStep.SOFTMAX || activation == ActivationStep.LOG_SOFTMAX;
            case GELU -> activation == ActivationStep.GELU || activation == ActivationStep.GELU_TANH;
        };
        if (!valid) throw new IllegalArgumentException(layer.name() + ": unsupported activation edit");
        var target = edit != ActivationEdit.GELU ? activation
                : Boolean.parseBoolean(value) ? ActivationStep.GELU_TANH : ActivationStep.GELU;
        try {
            var next = AuthoredActivation.revise(draft, use, activation, target, edit == ActivationEdit.GELU ? null : value);
            return next == draft ? this : reviseAuthored(next);
        } catch (IllegalArgumentException | IndexOutOfBoundsException error) {
            throw new IllegalArgumentException(layer.name() + ": " + error.getMessage(), error);
        }
    }

    /**
     * Checks a named operand of a root arithmetic or clipping layer against its actual state binding.
     * @param useId stable layer identity
     * @param role local operand role from the declaration
     * @return whether the stored scalar can be changed independently for this use
     */
    public boolean canChangeScalarOperand(UUID useId, String role) {
        if (authored == null) return false;
        try {
            scalarOperand(useId, role);
            return true;
        } catch (IllegalArgumentException unsupported) {
            return false;
        }
    }

    private AuthoredDraft.ScalarOperand scalarOperand(UUID id, String role) {
        var operand = AuthoredDraft.scalarOperand(requireAuthored(), id, role);
        if (source != null && source.program().inputDefaults().stream()
                .anyMatch(input -> input.stateName().equals(operand.role().slot())))
            throw new IllegalArgumentException("Public input defaults are not private constants");
        return operand;
    }

    /**
     * Replaces a stored floating scalar for one use, splitting a shared buffer only if necessary.
     * @param useId stable root layer identity
     * @param role left or right for arithmetic, lower or upper for clipping
     * @param value finite replacement, rounded to the declared floating dtype
     * @return a new revision with all other consumers unchanged
     * @throws IllegalArgumentException for unsupported operands, public input defaults or nonfinite values
     */
    public ModelRevision withScalarOperand(UUID useId, String role, double value) {
        var operand = scalarOperand(useId, role);
        var initializer = Initializers.constant(value);
        var next = AuthoredDraft.detachScalar(requireAuthored(), operand);
        var slot = AuthoredDraft.scalarOperand(next, useId, role).role().slot();
        var entry = next.computation().schema().entry(slot);
        var initializers = new HashMap<>(reviseAuthored(next).draftInitializers);
        initializers.put(identity(next.stateSlots().get(slot)), new DraftInitializer(entry, new Model.Initialization(initializer, 0)));
        return authoredRevision(source, next, Map.copyOf(initializers), promoted);
    }

    /**
     * Replaces the signed axis of an anchored Gather or GatherElements, retaining both data sources.
     * @param useId stable UUID of the Gather use
     * @param axis signed axis in the Gather data rank
     * @return edited revision; the base file and revision remain unchanged
     * @throws IllegalArgumentException if the use or resulting computation is invalid
     */
    public ModelRevision withGatherAxis(UUID useId, int axis) {
        var draft = requireAuthored();
        var use = AuthoredModelEdit.find(draft, useId);
        var operation = use.node().operation();
        var kind = use.declaration().layer().kind();
        if (!(operation instanceof GraphOperation.Primitive primitive))
            throw new IllegalArgumentException(use.declaration().layer().name() + " is not an anchored Gather or GatherElements");
        var revised = switch (primitive.operation()) {
            case IndexOperation.Gather gather when kind.equalsIgnoreCase("gather") || kind.equals("IndexedGather") ->
                    new IndexOperation.Gather(axis);
            case IndexOperation.GatherElements gather when kind.equalsIgnoreCase("gatherElements") -> new IndexOperation.GatherElements(axis);
            default -> throw new IllegalArgumentException(use.declaration().layer().name() + " is not an anchored Gather or GatherElements");
        };
        return reviseGather(draft, use, revised, "axis", axis);
    }

    /**
     * Changes the number of common leading dimensions of GatherNd, keeping both data sources.
     * @param useId stable UUID of the GatherNd
     * @param batchDimensions common leading dimensions of data and indices
     * @return the edited revision
     */
    public ModelRevision withGatherBatchDimensions(UUID useId, int batchDimensions) {
        var draft = requireAuthored();
        var use = AuthoredModelEdit.find(draft, useId);
        if (!use.declaration().layer().kind().equalsIgnoreCase("gatherNd")
                || !(use.node().operation() instanceof GraphOperation.Primitive p)
                || !(p.operation() instanceof IndexOperation.GatherNd))
            throw new IllegalArgumentException(use.declaration().layer().name() + " is not an anchored GatherNd");
        return reviseGather(draft, use, new IndexOperation.GatherNd(batchDimensions), "batchDimensions", batchDimensions);
    }

    private ModelRevision reviseGather(Model.Source draft, AuthoredModelEdit.Use use, IndexOperation operation, String key, int value) {
        var next = new GraphOperation.Primitive(operation);
        var declared = use.declaration();
        var text = Integer.toString(value);
        if (next.equals(use.node().operation()) && text.equals(declared.attributes().get(key))) return this;
        var attributes = new HashMap<>(declared.attributes());
        attributes.put(key, text);
        var tree = AuthoredModelEdit.editUse(draft.structure(), declared.useId().orElseThrow(), current ->
                new ModelStructure(current.layer(), current.children(), attributes,
                        current.useId(), current.stateUses(), current.anchor()));
        try {
            if (declared.layer().kind().equals("IndexedGather")
                    && use.node().operation() instanceof GraphOperation.Primitive primitive
                    && primitive.operation() instanceof IndexOperation.Gather previous)
                return reviseAuthored(AuthoredGather.axis(draft, tree, use, previous, value));
            return reviseAuthored(AuthoredModelEdit.replace(draft, tree, use, next, use.node().inputs()));
        } catch (IllegalArgumentException | IndexOutOfBoundsException error) {
            throw new IllegalArgumentException(declared.layer().name() + "." + key + ": " + error.getMessage(), error);
        }
    }

    /** @return the native model's cold initialization settings, independent of stored values */
    public InitializationSettings initializationSettings() {
        return AuthoredInitialization.settings(requireAuthored());
    }

    /**
     * Changes the cold initialization policy. Compatible saved state is retained by {@link #build(boolean)}
     * when requested. An absent policy uses the declarations of the original layers.
     * @param settings root initializer and seed policy
     * @return edited revision using the same computation and slot identities
     */
    public ModelRevision withInitializationSettings(InitializationSettings settings) {
        var draft = requireAuthored();
        var next = AuthoredInitialization.withSettings(draft, settings);
        return next == draft ? this : reviseAuthored(next);
    }

    /**
     * Reports which parameter initialization roles this authored use supports.
     * @param useId stable UUID of the use
     * @return editable roles, excluding buffers, RNG and fixed normalization scales
     */
    public Set<InitializationRole> initializationRoles(UUID useId) {
        return AuthoredInitialization.roles(requireAuthored(), useId);
    }

    /**
     * Reads the explicit per-use override without resolving inherited settings.
     * @param useId stable UUID of the use
     * @param role parameter role being inspected
     * @return override, or empty when the use inherits the model policy
     */
    public Optional<InitializationRecipe> initializationOverride(UUID useId, InitializationRole role) {
        return AuthoredInitialization.override(requireAuthored(), useId, role);
    }

    /**
     * Overrides cold initialization for a role in this native use, without changing its computation.
     * @param useId stable UUID of the use
     * @param role parameter role being configured
     * @param recipe explicit recipe, or empty to inherit the model policy
     * @return edited revision with the same slot identities and saved values
     */
    public ModelRevision withInitializationOverride(UUID useId, InitializationRole role,
                                                    Optional<InitializationRecipe> recipe) {
        var draft = requireAuthored();
        var next = AuthoredInitialization.withOverride(draft, useId, role, recipe);
        return next == draft ? this : reviseAuthored(next);
    }

    /**
     * Settings of a native Repeat. Zero is the shared identity; independent repetitions require a body and at least one iteration.
     * @param count number of iterations
     * @param shared whether each iteration uses the same state
     */
    public record RepeatSettings(int count, boolean shared) {
        /** Requires a nonnegative shared count or a positive independent count. */
        public RepeatSettings {
            if (count < 0 || count == 0 && !shared)
                throw new IllegalArgumentException(shared ? "Repeat count must be nonnegative"
                        : "Independent repeat count must be positive");
        }
    }

    /**
     * Returns the editable settings of a Repeat authored from a native chain.
     * @param useId stable UUID of the Repeat
     * @return settings if the repeat was authored from a native chain, including the zero-count identity
     */
    public Optional<RepeatSettings> repeatSettings(UUID useId) {
        return authored == null ? Optional.empty() : AuthoredRepeat.settings(authoredDraft(), useId);
    }

    /**
     * Wraps a connected chain of root uses with one inlet and one exit in a native Repeat.
     * The final result stays connected to its current consumers and publications.
     * @param uses stable UUIDs of the selected root uses; graph edges determine their order
     * @param name unused root name for the Repeat
     * @param settings count and state sharing of the repeated body
     * @return edited revision
     */
    public ModelRevision withRepeatedUses(List<UUID> uses, String name, RepeatSettings settings) {
        var next = AuthoredRepeat.group(requireAuthored(), name, uses, settings);
        if (settings.shared()) AuthoredInitialization.requireConsistentOverrides(next);
        return reviseAuthored(next);
    }

    /**
     * Changes the count or sharing of a native Repeat without rebuilding unrelated uses.
     * Setting a shared count of zero replaces the body with an identity and removes its exclusive state.
     * @param useId stable UUID of the Repeat
     * @param settings revised count and state sharing
     * @return edited revision
     */
    public ModelRevision withRepeatSettings(UUID useId, RepeatSettings settings) {
        var draft = requireAuthored();
        var next = AuthoredRepeat.configure(draft, useId, settings);
        if (next == draft) return this;
        if (settings.shared()) AuthoredInitialization.requireConsistentOverrides(next);
        return reviseAuthored(next);
    }

    /**
     * Selects another port of an authored zero-iteration shared Repeat projection.
     * The projection and all Repeat ports retain their identities. The result takes the
     * descriptor of the selected port and dependent computations are retyped.
     * @param useId stable UUID of the Projection use
     * @param outputIndex zero-based position in the Repeat's output tuple
     * @return edited revision over the same base state
     * @throws IllegalArgumentException if the use, index or resulting connection is invalid
     */
    public ModelRevision withOutputSelection(UUID useId, int outputIndex) {
        var draft = requireAuthored();
        var use = AuthoredModelEdit.declaration(draft, useId);
        try {
            var next = AuthoredModelEdit.selectRepeatOutput(draft, use, outputIndex);
            return next == draft ? this : reviseAuthored(next);
        } catch (IllegalArgumentException error) {
            throw new IllegalArgumentException(use.layer().name() + ".outputIndex: " + error.getMessage(), error);
        }
    }

    /**
     * Reports whether this authored use can be dropped unused or bypassed with its exact data inlet.
     * @param useId stable UUID of the selected use
     * @return whether the use has a verified removal in the root scope
     */
    public boolean canRemoveUse(UUID useId) {
        if (authored == null) return false;
        try {
            AuthoredRemoval.automatic(authoredDraft(), Objects.requireNonNull(useId, "useId"));
            return true;
        } catch (IllegalArgumentException | java.util.NoSuchElementException unsupported) {
            return false;
        }
    }

    /**
     * Removes an unused single-result block from an authored Wired root, or bypasses a
     * one-input, one-output block directly in a Wired or Sequential root. When bypassing,
     * consumers read the verified data inlet, which must have the exact output descriptor.
     * State still used by the remaining graph is retained when the revision is built with state reuse.
     * @param useId stable UUID of the selected use
     * @return the edited revision
     * @throws IllegalArgumentException if the use or its connections cannot be safely removed
     */
    public ModelRevision withoutUse(UUID useId) {
        var next = AuthoredRemoval.automatic(requireAuthored(), Objects.requireNonNull(useId, "useId")).apply();
        return reviseAuthored(next);
    }

    /**
     * Adds an exact data input at the end of the root signature without changing existing connections.
     * A single-output authored Sequential root becomes Wired for the edit.
     * @param name distinct public input name
     * @param descriptor exact accepted descriptor
     * @return edited native revision
     */
    public ModelRevision withDataInput(String name, TensorDescriptor descriptor) {
        var draft = requireAuthored();
        var program = source == null ? null : source.program();
        if (program != null) {
            for (var input : program.inputDefaults()) {
                if (input.name().equals(name)) throw new IllegalArgumentException("Duplicate input name: " + name);
            }
        }
        return reviseAuthored(AuthoredDraft.addDataInput(draft, program == null ? List.of() : program.inputNames(), name, descriptor));
    }

    /**
     * Publishes a named result or a data input in an additional independent Wired output slot.
     * A single-output authored Sequential root becomes Wired for the edit.
     * @param name distinct public output name
     * @param from source value in the authored root
     * @return edited native revision
     */
    public ModelRevision withOutput(String name, ModelStructure.Anchor from) {
        var draft = requireAuthored();
        return reviseAuthored(AuthoredDraft.addOutput(draft, source == null ? List.of() : source.program().outputNames(), name, from));
    }

    /**
     * Adds a native block to a Wired or single-output authored Sequential root without changing its public output signature.
     * Block state has fresh identities and uses the supplied model's initialization; canonical slot names must be distinct.
     * @param name label of the new root use
     * @param layer native authored model with exact data inputs and matching precision
     * @param inputs root data inputs or named results supplying all block data inputs in order
     * @return edited native revision
     */
    public ModelRevision withBlock(String name, Model layer, List<ModelStructure.Anchor> inputs) {
        var draft = AuthoredDraft.wireForEdit(requireAuthored());
        var block = AuthoredDraft.append(draft, name, requireNativeBlock(layer), AuthoredDraft.origins(draft, inputs), null);
        return withBlockState(block.source(), layer);
    }

    /**
     * Inserts a native block ahead of a publication. Other publications keep their slots and origins.
     * A single-output authored Sequential root becomes Wired for the edit.
     * @param outputIndex zero-based existing model output position
     * @param name label of the new root use
     * @param layer native authored model with exact data inputs and matching precision
     * @param layerOutput zero-based result of the block to publish
     * @param auxiliaryInputs origins for its remaining data inputs after the existing publication operand
     * @return edited native revision
     */
    public ModelRevision withBlockAtPublication(int outputIndex, String name, Model layer, int layerOutput,
                                                List<ModelStructure.Anchor> auxiliaryInputs) {
        var draft = AuthoredDraft.wireForEdit(requireAuthored());
        var publication = AuthoredModelEdit.publicationInlet(draft, outputIndex);
        var inputs = new ArrayList<>(AuthoredDraft.origins(draft, auxiliaryInputs));
        inputs.addFirst(publication.node().inputs().getFirst());
        var block = AuthoredDraft.append(draft, name, requireNativeBlock(layer), inputs, null);
        return withBlockState(AuthoredModelEdit.replacePublication(block.source(), publication, block.output(layerOutput)), layer);
    }

    /**
     * Reports whether an authored root inlet can accept a block that preserves its descriptor.
     * @param consumer UUID of the consuming use
     * @param operand zero-based position of that use's data inlet
     * @return whether the connection is in scope and can be verified independently
     */
    public boolean canInsertBeforeUse(UUID consumer, int operand) {
        if (authored == null) return false;
        try {
            AuthoredDraft.inlet(authoredDraft(), consumer, operand);
            return true;
        } catch (IllegalArgumentException | java.util.NoSuchElementException unsupported) {
            return false;
        }
    }

    /**
     * Inserts a native block on a verified data connection entering a direct root use.
     * The chosen block result must preserve the exact descriptor accepted by the consumer.
     * A single-output authored Sequential root becomes Wired for the edit.
     * @param consumer UUID of the consuming root use
     * @param operand zero-based position of that use's data inlet
     * @param name label of the new root use
     * @param layer native authored model with exact data inputs and matching precision
     * @param layerOutput zero-based result of the block to connect to the consumer
     * @param auxiliaryInputs origins for its remaining data inputs after the consumer's current inlet
     * @return edited native revision
     */
    public ModelRevision withBlockBeforeUse(UUID consumer, int operand, String name, Model layer, int layerOutput,
                                            List<ModelStructure.Anchor> auxiliaryInputs) {
        var draft = AuthoredDraft.wireForEdit(requireAuthored());
        var inlet = AuthoredDraft.inlet(draft, consumer, operand);
        var inputs = new ArrayList<>(AuthoredDraft.origins(draft, auxiliaryInputs));
        inputs.addFirst(inlet.value());
        var block = AuthoredDraft.append(draft, name, requireNativeBlock(layer), inputs, consumer);
        return withBlockState(inlet.reconnect(block.source(), block.output(layerOutput)), layer);
    }

    private static Model.Source requireNativeBlock(Model layer) {
        return layer.source().orElseThrow(() -> new IllegalArgumentException("Expected a native authored block"));
    }

    private ModelRevision withBlockState(Model.Source next, Model layer) {
        if (layer.initializations().isEmpty()) return reviseAuthored(next);
        var initializers = new HashMap<>(draftInitializers);
        for (var entry : layer.schema().entries()) {
            var recipe = layer.initializations().get(entry.name());
            if (recipe != null) initializers.put(identity(next.stateSlots().get(entry.name())), new DraftInitializer(entry, recipe));
        }
        return authoredRevision(source, next, Map.copyOf(initializers), promoted);
    }

    /**
     * Reports editable publications at an authored Wired or single-output Sequential root.
     * @return editable public output positions in signature order, or an empty list for other revisions
     */
    public List<Integer> editablePublications() {
        if (authored == null) return List.of();
        var draft = authoredDraft();
        if (!AuthoredDraft.canWireSequential(draft)) return AuthoredModelEdit.editablePublications(draft);
        try {
            DescriptorConstants.index(draft);
            // The edit will add an independent alias without changing the prior output's consumers.
            return List.of(0);
        } catch (IllegalArgumentException | java.util.NoSuchElementException invalidBoundary) {
            return List.of();
        }
    }

    /**
     * Inserts a stateless authored one-input, one-output layer ahead of a root publication.
     * The layer takes the publication's current operand, and its result is published in the same slot.
     * A single-output authored Sequential root becomes Wired for the edit.
     * @param outputIndex zero-based public output position
     * @param layer native model consisting of one named layer, with an exact data inlet and this revision's precision
     * @return edited revision with the inserted use and existing state
     * @throws IllegalArgumentException if the slot, layer, or its input descriptor is incompatible
     */
    public ModelRevision withLayerAtPublication(int outputIndex, Model layer) {
        var draft = AuthoredDraft.wireForEdit(requireAuthored());
        var next = AuthoredModelEdit.insertPublicationLayer(draft, outputIndex, Objects.requireNonNull(layer, "layer"));
        return reviseAuthored(next);
    }

    /**
     * Reconnects a public output of an authored Wired or single-output Sequential root to a data input or a named use's result.
     * The publication slot and its name stay the same; its descriptor follows the new connection.
     * @param outputIndex zero-based public output position
     * @param from root-scope value in this revision
     * @return edited revision over the same base state
     * @throws IllegalArgumentException if the slot or source is not an editable root port
     */
    public ModelRevision withPublication(int outputIndex, ModelStructure.Anchor from) {
        var draft = AuthoredDraft.wireForEdit(requireAuthored());
        var next = AuthoredModelEdit.reconnectPublication(draft, outputIndex, Objects.requireNonNull(from, "source value"));
        return next == draft ? this : reviseAuthored(next);
    }

    /**
     * Reconnects a supported authored operand, including a verified direct inlet at a Wired or single-output Sequential root.
     * The new value may be another use's result or a graph input; it must belong to the same region.
     * @param useId stable UUID of the consuming use
     * @param operand zero-based position in its operands
     * @param from source value and region in this revision, for example another use's anchor
     * @return edited revision with all old uses, including disconnected ones
     * @throws IllegalArgumentException if the connection is out of scope, cyclic or ill-typed
     */
    public ModelRevision withOperand(UUID useId, int operand, ModelStructure.Anchor from) {
        Objects.requireNonNull(from, "source value");
        var draft = requireAuthored();
        var declaration = AuthoredModelEdit.declaration(draft, useId);
        String role = AuthoredPorts.inputRole(declaration, operand);
        String port = declaration.layer().name() + "." + role;
        if (AuthoredPorts.hasReconnectableMarkerPorts(declaration)
                || declaration.children().stream().anyMatch(child -> child.layer().kind().equals("ScopeInput"))) {
            try {
                var next = AuthoredPosition.supports(declaration)
                        ? AuthoredPosition.rewire(draft, AuthoredModelEdit.find(draft, useId), operand, from)
                        : AuthoredModelEdit.reconnectMarkerPort(draft, declaration, operand, from);
                return next == draft ? this : reviseAuthored(next);
            } catch (IllegalArgumentException | IndexOutOfBoundsException error) {
                throw new IllegalArgumentException(port + ": " + error.getMessage(), error);
            }
        }
        var use = AuthoredModelEdit.find(draft, useId);
        var operation = use.node().operation();
        String kind = declaration.layer().kind();
        boolean supported = switch (operation) {
            case GraphOperation.Alias ignored -> kind.equalsIgnoreCase("identity") || kind.equals("RepeatPort");
            case GraphOperation.Primitive primitive -> switch (primitive.operation()) {
                case IndexOperation.Gather ignored -> kind.equalsIgnoreCase("gather");
                case IndexOperation.GatherElements ignored -> kind.equalsIgnoreCase("gatherElements");
                case IndexOperation.GatherNd ignored -> kind.equalsIgnoreCase("gatherNd");
                case IndexOperation.Concat ignored -> kind.equalsIgnoreCase("concat");
                default -> false;
            };
            default -> false;
        };
        if (!supported) {
            if (!draft.structure().layer().kind().equals("Wired") && !AuthoredDraft.canWireSequential(draft))
                throw new IllegalArgumentException(port + ": this use does not support reconnecting operands");
            try {
                var wired = AuthoredDraft.wireForEdit(draft);
                var inlet = AuthoredDraft.inlet(wired, useId, operand);
                var value = AuthoredDraft.publicOrigin(wired, from);
                return value.equals(inlet.value()) ? this : reviseAuthored(inlet.reconnect(wired, value));
            } catch (IllegalArgumentException | IndexOutOfBoundsException error) {
                throw new IllegalArgumentException(port + ": " + error.getMessage(), error);
            }
        }
        if (operand < 0 || operand >= use.node().inputs().size())
            throw new IllegalArgumentException(port + ": operand is outside the port range");
        if (!from.region().equals(use.region())) throw new IllegalArgumentException(port + ": source belongs to a different region");
        if (use.node().inputs().get(operand).equals(from.result())) return this;
        var inputs = new ArrayList<>(use.node().inputs());
        inputs.set(operand, from.result());
        var tree = draft.structure();
        var attributes = use.declaration().attributes();
        if (role.equals("data") || role.equals("indices")) {
            // Some historical declarations still carry a legacy copy of their connections.
            if (attributes.containsKey("input/0") || attributes.containsKey("input/1")) {
                var revised = new HashMap<>(attributes);
                revised.remove("input/0");
                revised.remove("input/1");
                tree = AuthoredModelEdit.editUse(tree, useId, current -> new ModelStructure(current.layer(),
                        current.children(), revised, current.useId(), current.stateUses(), current.anchor()));
            }
        }
        try {
            return reviseAuthored(AuthoredModelEdit.replace(draft, tree, use, operation, inputs));
        } catch (IllegalArgumentException | IndexOutOfBoundsException error) {
            throw new IllegalArgumentException(port + ": " + error.getMessage(), error);
        }
    }

    private Model.Source requireAuthored() {
        if (authored == null) throw new IllegalArgumentException("Graph editing requires an authored model");
        return authoredDraft();
    }

    /**
     * Builds without a runtime. An unchanged authored definition retains the saved phases and
     * state when requested. Computation edits capture a new inference phase; fresh initializers
     * are used only for new slots or when not retaining values.
     * @param reuseState whether to carry compatible model values into the new version
     * @return cold result suitable for inspection, saving, or preparing training
     * @throws IllegalArgumentException if the definition or its connections cannot be built
     */
    public Built build(boolean reuseState) {
        if (authored != null) return buildAuthored(reuseState);
        if (!reuseState && !source.program().inference().schema().entries().isEmpty())
            throw new IllegalArgumentException("A captured block needs its saved state. Define NN layers to initialize fresh values.");
        var projected = CapturedProjection.project(source, definition, CapturedPrecision.read(source.program()));
        var artifact = projected.program().inference() == source.program().inference() ? projected
                : retainInferenceDetails(projected, projected.program(), true);
        return new Built(null, artifact, artifact.state().schema().entries(), List.of());
    }

    private Model.Source authoredDraft() {
        if (definition.equals(authoredDefinition)) return authored;
        var nextTree = presentAuthoredUse(authored.structure(), definition, authoredDefinition);
        return nextTree == authored.structure() ? authored : AuthoredModelEdit.withStructure(authored, nextTree);
    }

    private Built buildAuthored(boolean reuseState) {
        var original = source == null ? null : source.program();
        var saved = original == null ? null : original.source().orElseThrow();
        var next = authoredDraft();
        boolean presentationOnly = saved != null && next.computation().equals(saved.computation())
                && next.stateSlots().equals(saved.stateSlots()) && sameUses(saved.structure(), next.structure());
        var transfer = transferAuthoredState(saved, next, reuseState);
        next = AuthoredInitialization.withDeclaredSeeds(next, transfer.declaredSeeds());
        var model = Model.fromSource(next, transfer.values());
        ModelArtifact artifact;
        if (reuseState && presentationOnly) {
            if (next.equals(saved)) {
                artifact = source;
            } else {
                // A presentation edit does not choose new phases or a new training trajectory.
                var program = new ModelProgram(original.tensorInference(), original.training(), original.dimensions(),
                        original.evaluation(), original.portNames(), original.metadata(),
                        original.inputDefaults(), RevisionAnnotations.transfer(original, next, original.inference()),
                        original.structuredInference(),
                        original.statefulTraining(), Optional.of(next), original.phaseOrigins());
                ProgramCodec.requirePhaseOrigins(program);
                artifact = new ModelArtifact(program, source.state(), source.storedValues(), source.runSection());
            }
        } else {
            artifact = RevisionCapture.inference(model, transfer.values(), original == null ? Map.of() : original.dimensions(),
                    original == null ? Optional.empty() : original.metadata());
            if (original != null) {
                var program = artifact.program();
                var names = program.withPortNames(
                        retainPortPrefix(program.inputNames(), original.inputNames()),
                        retainPortPrefix(program.outputNames(), original.outputNames()));
                artifact = retainInferenceDetails(artifact, names, false);
            }
        }
        return new Built(model, artifact, transfer.retained(), transfer.initialized());
    }

    private static List<String> retainPortPrefix(List<String> next, List<String> existing) {
        if (next.size() == existing.size()) return existing;
        ArrayList<String> names = null;
        for (int i = 0; i < existing.size(); i++) {
            if (existing.get(i).equals(next.get(i))) continue;
            if (names == null) names = new ArrayList<>(next);
            names.set(i, existing.get(i));
        }
        return names == null ? next : names;
    }

    private static boolean sameUses(ModelStructure before, ModelStructure after) {
        if (before == after) return true;
        var prior = before.children();
        var revised = after.children();
        if (!before.useId().equals(after.useId()) || prior.size() != revised.size()) return false;
        for (int i = 0; i < prior.size(); i++) if (!sameUses(prior.get(i), revised.get(i))) return false;
        return true;
    }

    private record Transfer(StateSnapshot values, List<StateEntry> retained, List<StateEntry> initialized,
                            Map<String, Long> declaredSeeds) {}

    private Transfer transferAuthoredState(Model.Source saved, Model.Source next, boolean reuse) {
        var schema = next.computation().schema();
        var prior = new HashMap<Map.Entry<UUID, String>, StateEntry>();
        if (reuse && saved != null) {
            var before = saved.computation().schema();
            if (before.equals(schema) && saved.stateSlots().equals(next.stateSlots()))
                return new Transfer(source.state().project(schema), schema.entries(), List.of(), Map.of());
            for (var entry : before.entries()) prior.put(identity(saved.stateSlots().get(entry.name())), entry);
        }
        var retained = new ArrayList<StateEntry>();
        var initialized = new ArrayList<StateEntry>();
        var values = new HashMap<String, MemorySegment>();
        var needed = new HashSet<String>();
        for (var entry : schema.entries()) {
            var key = identity(next.stateSlots().get(entry.name()));
            var old = prior.get(key);
            if (old != null && old.descriptor().equals(entry.descriptor())
                    && (old.role() == entry.role() || promoted.contains(key)
                    && old.role() == StateRole.BUFFER && entry.role() == StateRole.PARAMETER)) {
                retained.add(entry);
                values.put(entry.name(), source.state().data(old.name()));
                continue;
            }
            var supplied = reuse ? draftSnapshot(next, entry) : null;
            if (supplied != null) {
                retained.add(entry);
                values.put(entry.name(), supplied);
                continue;
            }
            initialized.add(entry);
            needed.add(entry.name());
        }
        var declaredSeeds = new HashMap<String, Long>();
        if (!needed.isEmpty()) {
            var configured = AuthoredInitialization.configured(next, needed, name -> draftRecipe(next, schema.entry(name)),
                    declaredSeeds::put);
            for (var entry : initialized) {
                String name = entry.name();
                var initializer = configured.get(name);
                if (initializer == null) initializer = draftRecipe(next, entry);
                if (initializer != null) {
                    values.put(name, MemorySegment.ofArray(initializer.initializer().initialize(entry, initializer.seed())));
                    needed.remove(name);
                }
            }
        }
        if (!needed.isEmpty()) {
            var portable = AuthoredLinear.initializers(next, needed);
            for (var entry : initialized) {
                String name = entry.name();
                if (!needed.contains(name)) continue;
                var recipe = next.stateSlots().get(name).initialization();
                byte[] bytes;
                if (recipe.isPresent()) {
                    bytes = switch (recipe.orElseThrow()) {
                        case Model.InitializationRecipe.Rng rng -> Initializers.rng().initialize(entry, rng.seed());
                    };
                } else {
                    var initializer = portable.get(name);
                    if (initializer == null) {
                        var supplied = draftSnapshot(next, entry);
                        if (supplied == null) throw new IllegalArgumentException("No authored initializer for state: " + name);
                        values.put(name, supplied);
                        continue;
                    }
                    bytes = initializer.initializer().initialize(entry, initializer.seed());
                }
                values.put(name, MemorySegment.ofArray(bytes));
            }
        }
        return new Transfer(StateSnapshot.copyOf(schema, values), retained, initialized, declaredSeeds);
    }

    private Model.Initialization draftInitializer(Model.Source source, StateEntry entry) {
        if (draftInitializers.isEmpty()) return null;
        var draft = draftInitializers.get(identity(source.stateSlots().get(entry.name())));
        return draft != null && draft.entry().equals(entry) ? draft.recipe() : null;
    }

    private Model.Initialization draftRecipe(Model.Source source, StateEntry entry) {
        var draft = draftInitializer(source, entry);
        return draft != null && !(draft.initializer() instanceof SnapshotInitializer) ? draft : null;
    }

    private MemorySegment draftSnapshot(Model.Source source, StateEntry entry) {
        var draft = draftInitializer(source, entry);
        return draft != null && draft.initializer() instanceof SnapshotInitializer snapshot ? snapshot.data(entry) : null;
    }

    private static Map.Entry<UUID, String> identity(Model.StateSlot slot) {
        return Map.entry(slot.ownerId(), slot.localName());
    }

    private static ModelStructure authoredDefinition(ModelStructure use, Graph graph, Map<Graph, AuthoredPorts> scopes) {
        var attributes = use.attributes();
        if (use.anchor().isPresent()) {
            var anchor = use.anchor().orElseThrow();
            var region = AuthoredModelEdit.region(graph, anchor.region());
            var index = scopes.computeIfAbsent(region, AuthoredPorts::new);
            var node = index.producer(anchor.result());
            if (use.layer().kind().equalsIgnoreCase("gather") && node != null
                    && node.operation() instanceof GraphOperation.Primitive primitive
                    && primitive.operation() instanceof IndexOperation.Gather gather) {
                attributes = new HashMap<>(attributes);
                attributes.put("axis", Integer.toString(gather.axis()));
            }
            var dropout = dropout(use, index);
            if (dropout != null) {
                attributes = new HashMap<>(attributes);
                attributes.put("probability", Double.toString(dropout.probability()));
            }
        }
        return new ModelStructure(use.layer(), use.children().stream().map(child -> authoredDefinition(child, graph, scopes)).toList(),
                attributes, use.useId(), use.stateUses(), use.anchor());
    }

    private static ModelStructure presentAuthoredUse(ModelStructure use, ModelStructure draft, ModelStructure view) {
        var layer = use.layer();
        var desired = draft.layer();
        if (!layer.kind().equals(desired.kind()) || !layer.inputs().equals(desired.inputs())
                || !layer.outputs().equals(desired.outputs()) || !layer.stateNames().equals(desired.stateNames())
                || use.children().size() != draft.children().size()
                || draft.useId().isPresent() && !use.useId().equals(draft.useId())
                || draft.anchor().isPresent() && !use.anchor().equals(draft.anchor())
                || !draft.stateUses().isEmpty() && !use.stateUses().equals(draft.stateUses()))
            throw new IllegalArgumentException("Cannot replace authored computation through the hierarchy at " + layer.name());

        var attributes = draft.attributes();
        if (!use.attributes().equals(attributes) && !view.attributes().equals(attributes))
            throw new IllegalArgumentException("Use a typed edit to change authored attributes at " + layer.name());

        var children = new ArrayList<ModelStructure>(use.children().size());
        boolean changed = !desired.equals(layer);
        for (int i = 0; i < use.children().size(); i++) {
            var child = use.children().get(i);
            var revised = presentAuthoredUse(child, draft.children().get(i), view.children().get(i));
            children.add(revised);
            changed |= child != revised;
        }
        return changed ? new ModelStructure(desired, children, use.attributes(), use.useId(), use.stateUses(), use.anchor()) : use;
    }

    private static Dropout editableDropout(Model.Source source, AuthoredModelEdit.Use use) {
        var roles = use.declaration().stateUses();
        if (source.modeInputIndex().isEmpty() || roles.size() != 1 || !roles.getFirst().role().equals("rng")) return null;
        var state = source.computation();
        var slot = roles.getFirst().slot();
        if (state.schema().entry(slot).role() != StateRole.RNG) return null;
        var binding = state.bindings().get(state.schema().indexOf(slot));
        if (binding.updateIndex().isEmpty()) return null;

        var graph = source.graph();
        var mode = graph.inputs().get(source.modeInputIndex().getAsInt());
        var rng = graph.inputs().get(binding.inputIndex());
        var update = state.graph().forwardOutputs().get(binding.updateIndex().getAsInt());
        for (var step : use.region()) {
            var owner = graph.node(step.enclosingNode());
            var region = owner.operation().region(step.regionName());
            int offset = owner.operation() instanceof GraphOperation.If ? 1 : 0;
            int modePort = owner.inputs().indexOf(mode) - offset;
            var hop = streamHop(graph, mode, rng, update, owner);
            graph = region.graph();
            if (hop == null || modePort < 0 || modePort >= graph.inputs().size()
                    || hop.input() < offset || hop.input() - offset >= graph.inputs().size()
                    || hop.output() >= region.results().size()) return null;
            mode = graph.inputs().get(modePort);
            rng = graph.inputs().get(hop.input() - offset);
            update = region.results().get(hop.output());
        }
        var drop = dropout(use.declaration(), new AuthoredPorts(graph));
        return drop != null && streamHop(graph, mode, rng, update, drop.call()) != null ? drop : null;
    }

    private record StreamHop(int input, int output) {}

    // Follow this slot back through every shared use. A mode guard selects the updated state
    // in training, so its training path must lead back to the exact state passed through in inference.
    private static StreamHop streamHop(Graph graph, ValueId mode, ValueId rng, ValueId update, GraphNode target) {
        var ports = new AuthoredPorts(graph);
        var previous = new ArrayDeque<ValueId>();
        StreamHop selected = null;
        while (!update.equals(rng)) {
            var call = ports.producer(update);
            if (call == null) return null;
            int output = call.outputs().indexOf(update);
            int input;
            if (trainingUpdate(call, mode)) {
                previous.push(call.inputs().getLast());
                input = 1;
            } else if (dropoutCall(call) != null) {
                if (!call.inputs().getFirst().equals(mode) || output != 1) return null;
                input = 2;
            } else if (call.operation() instanceof GraphOperation.Scan scan && output < scan.carryCount()
                    || call.operation() instanceof GraphOperation.While loop && output < loop.carryCount()) {
                input = output;
            } else if (call.operation() instanceof GraphOperation.If) {
                input = call.inputs().indexOf(previous.isEmpty() ? rng : previous.peek());
                if (input < 1) return null;
            } else return null;
            if (call == target) selected = new StreamHop(input, output);
            update = call.inputs().get(input);
            while (update.equals(previous.peek())) previous.pop();
        }
        return previous.isEmpty() ? selected : null;
    }

    private static boolean trainingUpdate(GraphNode call, ValueId mode) {
        if (call == null || call.inputs().size() != 3 || call.outputs().size() != 1
                || !call.inputs().getFirst().equals(mode) || !(call.operation() instanceof GraphOperation.If branch))
            return false;
        var yes = branch.whenTrue();
        var no = branch.whenFalse();
        return yes.results().getFirst().equals(yes.graph().inputs().getFirst())
                && no.results().getFirst().equals(no.graph().inputs().getLast());
    }

    private static Dropout dropout(ModelStructure use, AuthoredPorts producers) {
        if (!use.layer().kind().equals("Dropout") || use.anchor().isEmpty()) return null;
        var anchor = use.anchor().orElseThrow();
        var call = producers.producer(anchor.result());
        return call != null && call.outputs().getFirst().equals(anchor.result()) ? dropoutCall(call) : null;
    }

    private static Dropout dropoutCall(GraphNode call) {
        if (call == null || call.inputs().size() != 3 || call.outputs().size() != 2
                || !(call.operation() instanceof GraphOperation.If branch)) return null;
        var yes = branch.whenTrue();
        var no = branch.whenFalse();
        if (!no.results().equals(no.graph().inputs())) return null;
        for (var node : yes.graph().nodes()) {
            if (node.operation() instanceof GraphOperation.Primitive primitive
                    && primitive.operation() instanceof StructuredOperation.Dropout operation
                    && node.inputs().equals(yes.graph().inputs())
                    && yes.results().equals(List.of(node.outputs().getFirst(), node.outputs().getLast())))
                return new Dropout(call, branch, node, operation.probability());
        }
        return null;
    }

    private record Dropout(GraphNode call, GraphOperation.If branch, GraphNode draw, double probability) {
        GraphNode withProbability(double next) {
            var yes = branch.whenTrue();
            var graph = yes.graph();
            var nodes = new ArrayList<>(graph.nodes());
            nodes.set(draw.id().value(), new GraphNode(draw.id(),
                    new GraphOperation.Primitive(new StructuredOperation.Dropout(next)), draw.inputs(), draw.outputs()));
            var edited = new Graph(graph.values(), nodes, graph.inputs(), graph.outputs());
            var region = new GraphRegion(edited, yes.results(), yes.residuals());
            return new GraphNode(call.id(), new GraphOperation.If(region, branch.whenFalse()), call.inputs(), call.outputs());
        }
    }

    private ModelArtifact retainInferenceDetails(ModelArtifact artifact, ModelProgram program, boolean captured) {
        var original = source.program();
        // Both authored edits and captured output projection retain the original input bindings.
        if (!original.inputDefaults().isEmpty()) program = program.withInputDefaults(original.inputDefaults());
        if (original.annotations().isPresent()) {
            var annotations = captured ? original.annotations().orElseThrow()
                    : RevisionAnnotations.transfer(original, program.source().orElseThrow(), program.inference()).orElseThrow();
            if (captured && annotations.exportGraph().isPresent()) {
                var physical = program.inference().graph().graph().outputs();
                var retained = annotations.exportGraph().orElseThrow();
                if (!retained.outputs().equals(physical)) {
                    var projection = new Graph(retained.values(), retained.nodes(), retained.inputs(), physical);
                    annotations = new GraphAnnotations(annotations.nodes(), annotations.configurations(), Optional.of(projection));
                }
            }
            program = program.withAnnotations(annotations);
        }
        return program == artifact.program() ? artifact : new ModelArtifact(program, artifact.state(), artifact.storedValues());
    }

    /**
     * Admitted inference artifact, optional symbolic NN model and model-state transfer report.
     */
    public static final class Built {
        private final Model model;
        private final ModelArtifact artifact;
        private final List<StateEntry> retained, initialized;

        private Built(Model model, ModelArtifact artifact, List<StateEntry> retained, List<StateEntry> initialized) {
            this.model = model;
            this.artifact = artifact;
            this.retained = List.copyOf(retained);
            this.initialized = List.copyOf(initialized);
        }

        /** {@return symbolic NN model with initialization bound to the revision's host state, if defined} */
        public Optional<Model> model() { return Optional.ofNullable(model); }
        /** {@return the artifact for this revision, with only phases valid for its definition} */
        public ModelArtifact artifact() { return artifact; }
        /** {@return exact compatible model state retained from the base artifact or a supplied block snapshot} */
        public List<StateEntry> retained() { return retained; }
        /** {@return newly initialized model state} */
        public List<StateEntry> initialized() { return initialized; }

        /**
         * Captures a fresh optimizer program plus loss metrics for training and validation.
         * The training ABI is the model inputs followed by one target. All arguments and the
         * returned loss tensor are symbolic. The mean of the loss tensor is the objective.
         * @param output index of the model output used by the loss
         * @param target descriptor of the supervised target input
         * @param losses symbolic unreduced losses of the selected prediction and target
         * @param optimizer optimizer for the new training program
         * @return trainable artifact with initial optimizer state and the revision's model values
         * @throws IllegalStateException if the revision has only captured inference
         */
        public ModelArtifact prepareTraining(int output, TensorDescriptor target,
                                             BiFunction<Tensor, Tensor, Tensor> losses, Optimizer optimizer) {
            if (model == null) throw new IllegalStateException("Replace the captured block with an authored NN definition to configure training.");
            return RevisionCapture.training(model, artifact, output, target, losses, optimizer);
        }
    }
}
