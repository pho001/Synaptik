package io.github.pho001.synaptik.execution.run.data.pipeline;

import io.github.pho001.synaptik.data.Dataset;
import io.github.pho001.synaptik.data.internal.FileSamples;
import io.github.pho001.synaptik.data.image.ImageData;
import io.github.pho001.synaptik.data.image.ImageReadLimits;
import io.github.pho001.synaptik.data.image.ImageReaders;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.data.sequence.LengthBucket;
import io.github.pho001.synaptik.data.sequence.LengthBuckets;
import io.github.pho001.synaptik.data.sequence.PaddingSide;
import io.github.pho001.synaptik.data.sequence.TruncationSide;
import io.github.pho001.synaptik.data.sequence.internal.SequenceRow;
import io.github.pho001.synaptik.data.text.TextReadLimits;
import io.github.pho001.synaptik.data.text.TextReaders;
import io.github.pho001.synaptik.data.text.WhitespaceTokenizer;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.data.BatchSources;
import io.github.pho001.synaptik.execution.run.internal.BucketCursor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.StringReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.DigestException;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Objects;
import java.util.Properties;
import java.util.Set;
import java.util.TreeSet;
import java.util.concurrent.CancellationException;
import java.util.function.BooleanSupplier;

/**
 * Immutable, closed-schema configuration. Opening hashes files but retains no decoded corpus.
 *
 * <p>Properties and manifests are bounded strict UTF-8 inputs; duplicates and unknown keys reject. Slots are numeric/image values or token IDs, optional mask/lengths, then targets. Saved properties preserve path-resolution context but external corpus/vocabulary remain required. Previews describe manifest order, not the next shuffled batch.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public final class PipelineConfig {
    private static final int MIB = 1024 * 1024;
    private static final int MAX_SAMPLE_BYTES = 64 * MIB;
    private static final int SHA256_BYTES = 32;
    private static final Set<String> COMMON = Set.of("reader", "manifest", "batch.size", "batch.last",
            "shuffle", "seed", "prefetch", "target.dtype", "target.shape");
    private static final Set<String> NUMERIC = Set.of("numeric.dtype", "numeric.shape");
    private static final Set<String> IMAGE = Set.of("image.layout", "image.scale", "image.offset",
            "image.width", "image.height", "image.shape", "image.flip.horizontal");
    private static final Set<String> TEXT = Set.of("text.vocabulary", "text.length", "text.buckets",
            "text.padding", "text.truncate", "text.mask", "text.lengths", "text.tokenizer");
    private static final TextReadLimits TEXT_LIMITS = new TextReadLimits(MAX_SAMPLE_BYTES, 16 * MIB);

    private final Properties properties;
    private final Path configurationPath;
    private final String reader;
    /**
     * One manifest-order external sample path and its original target-field text.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param targetValues manifest target-field text retained when copying an unbatched sample
     */
    public record Sample(Path path, String targetValues) {}
    private final List<Sample> sampleRows;
    /**
     * Returns immutable manifest-order sample paths and raw target fields, not shuffled current-batch membership.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @return the immutable external sample paths and raw target fields in manifest order
     */
    public List<Sample> sampleRows() { return sampleRows; }
    /**
     * Configures or exposes the positive number of individual samples collated into each full batch.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @return the configured positive full-batch sample count
     */
    public int batchSize() { return batchSize; }

    /** {@return the configured full-batch tail policy} */
    public LastBatch lastBatch() { return lastBatch; }

    /**
     * Detached manifest-order source fingerprints and batch geometry, with no decoded samples
     * or open source retained. Manifest paths and target fields are available from {@link PipelineConfig#sampleRows()}.
     */
    public static final class SplitInspection {
        private final long sourceBytes;
        private final int[] sampleSizes;
        private final byte[] sampleHashes;
        private final int[] bucketWidths;
        private final int representativeWidth;
        private final String vocabularyIdentity;
        private final int vocabularySize;
        private final List<TensorDescriptor> descriptors;
        private final String contentIdentity;

        private SplitInspection(long sourceBytes, int[] sampleSizes, byte[] sampleHashes, int[] bucketWidths, int representativeWidth,
                                String vocabularyIdentity, int vocabularySize, List<TensorDescriptor> descriptors,
                                String contentIdentity) {
            this.sourceBytes = sourceBytes;
            this.sampleSizes = sampleSizes;
            this.sampleHashes = sampleHashes;
            this.bucketWidths = bucketWidths;
            this.representativeWidth = representativeWidth;
            this.vocabularyIdentity = vocabularyIdentity;
            this.vocabularySize = vocabularySize;
            this.descriptors = descriptors;
            this.contentIdentity = contentIdentity;
        }

        /** {@return total raw sample bytes, counting each manifest row once and excluding configuration and vocabulary} */
        public long sourceBytes() { return sourceBytes; }

        /**
         * @param index zero-based manifest row index
         * @return the number of reviewed raw bytes of this sample
         */
        public int sampleBytes(int index) { return sampleSizes[index]; }

        /** {@return reviewed raw vocabulary byte count, or zero when no vocabulary is configured} */
        public int vocabularyBytes() { return vocabularySize; }

        /**
         * @param index zero-based manifest row index
         * @return the assigned text width, or zero for readers without a text width
         */
        public int width(int index) {
            Objects.checkIndex(index, sampleHashes.length / SHA256_BYTES);
            return bucketWidths == null ? representativeWidth : bucketWidths[index];
        }

        /** {@return the raw vocabulary SHA-256 in hexadecimal, or an empty string when no vocabulary is configured} */
        public String vocabularyIdentity() { return vocabularyIdentity; }

        /** {@return the concrete batched descriptors of the fixed source or narrowest nonempty bucket} */
        public List<TensorDescriptor> descriptors() { return descriptors; }

        /**
         * Compares sample bytes and the assigned width; paths and target values are not compared.
         * @param index zero-based manifest row index in this inspection
         * @param other inspection to compare against
         * @param otherIndex zero-based manifest row index in the other inspection
         * @return whether the raw SHA-256 and assigned width match
         */
        public boolean sameSample(int index, SplitInspection other, int otherIndex) {
            if (sampleBytes(index) != other.sampleBytes(otherIndex) || width(index) != other.width(otherIndex)) return false;
            int start = index * SHA256_BYTES;
            int otherStart = otherIndex * SHA256_BYTES;
            return Arrays.equals(sampleHashes, start, start + SHA256_BYTES,
                    other.sampleHashes, otherStart, otherStart + SHA256_BYTES);
        }

        /** {@return the versioned identity of the evaluated pipeline and ordered sample contents} */
        public String contentIdentity() { return contentIdentity; }
    }

    private final List<Path> samples;
    private final List<HostValue> targets;
    private final Set<Path> sourcePaths;
    private final TensorDescriptor target;
    private final TensorDescriptor input;
    private final int batchSize;
    private final LastBatch lastBatch;
    private final boolean shuffle;
    private final long seed;
    private final int prefetch;
    private final int[] widths;
    private final WhitespaceTokenizer tokenizer;
    private final String vocabularyIdentity;
    private final int vocabularySize;
    private final String semanticIdentity;
    private final boolean bucketed;
    private final boolean textMask;
    private final boolean textLengths;
    private final PaddingSide padding;
    private final TruncationSide truncation;
    private final boolean resize;
    private final int imageWidth;
    private final int imageHeight;
    private final boolean chw;
    private final double scale;
    private final double offset;
    private final double flip;

    private PipelineConfig(Path file, Properties p) throws IOException {
        configurationPath = file;
        Properties normalized = new Properties();
        for (String key : p.stringPropertyNames()) normalized.setProperty(key, p.getProperty(key).trim());
        p = normalized;
        properties = p;
        reader = required(p, "reader");
        Set<String> specific = switch (reader) {
            case "numeric" -> NUMERIC;
            case "image" -> IMAGE;
            case "text" -> TEXT;
            default -> throw invalid("reader must be numeric, image or text");
        };
        for (String key : p.stringPropertyNames()) {
            if (!COMMON.contains(key) && !specific.contains(key)) throw invalid("Unknown property: " + key);
        }
        batchSize = integer(p, "batch.size", 1, 1_000_000);
        lastBatch = enumeration(p, "batch.last", LastBatch.class);
        shuffle = bool(p, "shuffle", false);
        seed = Long.parseLong(p.getProperty("seed", "0").trim());
        prefetch = optionalInteger(p, "prefetch", 0, 0, 64);
        target = descriptor(p, "target");
        Path base = file.getParent();
        Path manifest = resolve(base, required(p, "manifest"));
        var protectedPaths = new LinkedHashSet<Path>();
        protectedPaths.add(file);
        protectedPaths.add(manifest);
        var rows = new ArrayList<Sample>();
        var paths = new ArrayList<Path>();
        var labels = new ArrayList<HostValue>();
        String manifestText = utf8(readBounded(manifest, 16 * MIB));
        for (String line : manifestText.lines().toList()) {
            if (paths.size() == 1_000_000) throw invalid("Manifest exceeds one million samples");
            int tab = line.indexOf('\t');
            if (tab <= 0 || tab != line.lastIndexOf('\t')) throw invalid("Manifest rows require sample-path TAB target-values");
            Path sample = resolve(base, line.substring(0, tab));
            paths.add(sample);
            protectedPaths.add(sample);
            labels.add(numbers(line.substring(tab + 1), target, true));
            rows.add(new Sample(sample, line.substring(tab + 1)));
        }
        if (paths.isEmpty()) throw invalid("Manifest must contain samples");
        sampleRows = List.copyOf(rows);
        samples = List.copyOf(paths);
        targets = List.copyOf(labels);
        WhitespaceTokenizer tokens = null;
        PaddingSide pad = null;
        TruncationSide truncate = null;
        int[] lengths = null;
        TensorDescriptor numeric = null;
        boolean doResize = false;
        int width = 0, height = 0;
        boolean channelsFirst = false;
        double multiplier = 1, addition = 0, probability = 0;
        byte[] vocabulary = new byte[0];
        if (reader.equals("numeric")) {
            numeric = descriptor(p, "numeric");
        } else if (reader.equals("image")) {
            channelsFirst = switch (required(p, "image.layout")) {
                case "CHW" -> true;
                case "HWC" -> false;
                default -> throw invalid("image.layout must be HWC or CHW");
            };
            multiplier = decimal(p, "image.scale", null);
            addition = decimal(p, "image.offset", null);
            probability = decimal(p, "image.flip.horizontal", "0");
            if (probability < 0 || probability > 1) throw invalid("image.flip.horizontal must be in [0,1]");
            doResize = p.containsKey("image.width") || p.containsKey("image.height");
            if (doResize) {
                width = integer(p, "image.width", 1, 1_000_000);
                height = integer(p, "image.height", 1, 1_000_000);
            } else {
                Shape declared = shape(required(p, "image.shape"));
                long[] dims = declared.toLongArray();
                if (dims.length != 3 || dims[channelsFirst ? 0 : 2] != 3) throw invalid("image.shape must declare three RGB channels");
                height = Math.toIntExact(dims[channelsFirst ? 1 : 0]);
                width = Math.toIntExact(dims[channelsFirst ? 2 : 1]);
                if (width == 0 || height == 0) throw invalid("Image dimensions must be positive");
            }
            numeric = new TensorDescriptor(DataType.FLOAT32, channelsFirst ? Shape.of(3, height, width) : Shape.of(height, width, 3));
            if (p.containsKey("image.shape") && !shape(required(p, "image.shape")).equals(numeric.shape())) {
                throw invalid("image.shape differs from declared output geometry");
            }
        } else {
            if (!p.getProperty("text.tokenizer", "whitespace").equals("whitespace")) throw invalid("Only text.tokenizer=whitespace is supported");
            if (p.containsKey("text.length") == p.containsKey("text.buckets")) throw invalid("Specify exactly one of text.length and text.buckets");
            lengths = p.containsKey("text.length") ? new int[] {integer(p, "text.length", 1, 1_000_000)} : widths(required(p, "text.buckets"));
            pad = PaddingSide.valueOf(choice(p, "text.padding", "LEFT", "RIGHT"));
            String mode = choice(p, "text.truncate", "REJECT", "LEFT", "RIGHT");
            truncate = mode.equals("REJECT") ? null : TruncationSide.valueOf(mode);
            Path vocab = resolve(base, required(p, "text.vocabulary"));
            protectedPaths.add(vocab);
            vocabulary = readBounded(vocab, 16 * MIB);
            tokens = WhitespaceTokenizer.of(utf8(vocabulary).lines().toList());
        }
        input = numeric;
        widths = lengths;
        tokenizer = tokens;
        bucketed = p.containsKey("text.buckets");
        textMask = bool(p, "text.mask", false);
        textLengths = bool(p, "text.lengths", false);
        padding = pad;
        truncation = truncate;
        resize = doResize;
        imageWidth = width;
        imageHeight = height;
        chw = channelsFirst;
        scale = multiplier;
        offset = addition;
        flip = probability;
        for (var d : descriptors(reader.equals("text") ? widths[widths.length - 1] : 0)) {
            long bytes = Math.multiplyExact(d.shape().elementCount(), d.dataType().bitWidth() / 8);
            if (bytes > MAX_SAMPLE_BYTES || Math.multiplyExact(bytes, batchSize) > 256L * MIB) throw invalid("Declared sample or batch exceeds pipeline byte limit");
        }
        sourcePaths = Set.copyOf(protectedPaths);
        MessageDigest digest = sha256();
        vocabularyIdentity = tokenizer == null ? "" : HexFormat.of().formatHex(digest.digest(vocabulary));
        vocabularySize = vocabulary.length;
        semanticIdentity = canonicalIdentity(digest);
    }

    private String canonicalIdentity(MessageDigest digest) throws IOException {
        try (var output = new DataOutputStream(new DigestOutputStream(OutputStream.nullOutputStream(), digest))) {
            output.writeUTF("synaptik.properties-pipeline.v2");
            output.writeUTF(reader);
            output.writeInt(batchSize);
            output.writeUTF(lastBatch.name());
            writeDescriptor(output, target);
            if (tokenizer != null) {
                output.writeBoolean(bucketed);
                output.writeInt(widths.length);
                for (int width : widths) output.writeInt(width);
                output.writeBoolean(padding == PaddingSide.LEFT);
                output.writeUTF(truncation == null ? "REJECT" : truncation.name());
                output.writeBoolean(textMask);
                output.writeBoolean(textLengths);
                output.writeInt(tokenizer.ordinaryTokens().size());
                for (String token : tokenizer.ordinaryTokens()) update(digest, token);
            } else {
                writeDescriptor(output, input);
                if (reader.equals("image")) {
                    output.writeBoolean(resize);
                    output.writeBoolean(chw);
                    output.writeDouble(scale);
                    output.writeDouble(offset);
                    output.writeDouble(flip == 0 ? 0 : flip);
                }
            }
            output.writeInt(targets.size());
            int laneBytes = target.dataType().bitWidth() / Byte.SIZE;
            boolean canonicalOrder = ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN || laneBytes == 1;
            for (HostValue label : targets) {
                var bytes = label.data().asByteBuffer();
                if (canonicalOrder) digest.update(bytes);
                else for (int i = 0; i < bytes.limit(); i += laneBytes) {
                    for (int j = laneBytes - 1; j >= 0; j--) digest.update(bytes.get(i + j));
                }
            }
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    private static void writeDescriptor(DataOutputStream output, TensorDescriptor descriptor) throws IOException {
        output.writeUTF(descriptor.dataType().name());
        long[] shape = descriptor.shape().toLongArray();
        output.writeInt(shape.length);
        for (long size : shape) output.writeLong(size);
    }

    // Only the explicit offline converter computes the pre-v2 recipe identity.
    private String historicalIdentity() throws IOException {
        var digest = sha256();
        update(digest, "synaptik.properties-pipeline.v1");
        var omitted = Set.of("manifest", "text.vocabulary", "seed", "shuffle", "prefetch");
        for (String key : new TreeSet<>(properties.stringPropertyNames())) {
            if (omitted.contains(key)) continue;
            update(digest, key);
            update(digest, properties.getProperty(key));
        }
        digest.update(ByteBuffer.allocate(Integer.BYTES).putInt(vocabularySize).array());
        if (tokenizer != null) {
            var vocabulary = readBounded(resolve(configurationPath.getParent(), properties.getProperty("text.vocabulary")), 16 * MIB);
            if (!vocabularyIdentity.equals(HexFormat.of().formatHex(sha256().digest(vocabulary)))) {
                throw new IOException("Vocabulary changed after parsing the saved pipeline");
            }
            digest.update(vocabulary);
        }
        for (HostValue label : targets) digest.update(label.data().asByteBuffer());
        return HexFormat.of().formatHex(digest.digest());
    }

    /**
     * Strict UTF-8 Java Properties; duplicate and unknown keys reject, config is limited to 1 MiB.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @return an immutable closed-schema pipeline configuration
     * @throws java.io.IOException if strict bounded properties, manifest, vocabulary or target parsing fails
     */
    public static PipelineConfig load(Path path) throws IOException {
        Path file = path.toAbsolutePath().normalize();
        try { return new PipelineConfig(file, readProperties(file)); }
        catch (IllegalArgumentException | ArithmeticException failure) {
            throw new IOException("Invalid pipeline " + file + ": " + failure.getMessage(), failure);
        }
    }

    private static Properties readProperties(Path file) throws IOException {
        Properties properties = new Properties() {
            @Override public synchronized Object put(Object key, Object value) {
                if (containsKey(key)) throw invalid("Duplicate property: " + key);
                return super.put(key, value);
            }
        };
        properties.load(new StringReader(utf8(readBounded(file, MIB))));
        return properties;
    }

    /**
     * Frozen properties retain their original base directory; corpus/vocabulary remain external inputs.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @param originalFile original configuration location whose parent resolves relative saved manifest/vocabulary/sample paths
     * @param snapshot saved normalized pipeline properties; external sample/manifest/vocabulary files remain required
     * @return the reconstructed pipeline using the original configuration base directory
     * @throws java.io.IOException if saved properties or required external manifest/vocabulary inputs cannot be reconstructed
     */
    public static PipelineConfig restore(Path originalFile, java.util.Map<String, String> snapshot) throws IOException {
        var properties = new Properties();
        properties.putAll(snapshot);
        try { return new PipelineConfig(originalFile.toAbsolutePath().normalize(), properties); }
        catch (IllegalArgumentException | ArithmeticException failure) {
            throw new IOException("Invalid saved pipeline configuration", failure);
        }
    }

    /**
     * Returns the original normalized properties location used to resolve relative external inputs.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @return the normalized original properties location used for relative-path resolution
     */
    public Path configurationPath() { return configurationPath; }

    /**
     * Attaches or returns a detached string reopen/provenance recipe; runner attachment must precede run entry.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @return immutable normalized pipeline properties with external paths interpreted against configurationPath
     */
    public java.util.Map<String, String> configuration() {
        var result = new java.util.TreeMap<String, String>();
        for (String key : properties.stringPropertyNames()) result.put(key, properties.getProperty(key));
        return java.util.Map.copyOf(result);
    }

    /**
     * Every config, manifest, vocabulary and sample input; callers must protect these from exports.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @return immutable input paths that clients must protect against output overwrite
     */
    public Set<Path> sourcePaths() { return sourcePaths; }

    /**
     * Returns a concise reader, geometry, batching, prefetch and text vocabulary description without executing a training graph.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @return a summary suitable for cold display, including reserved token IDs for a text vocabulary
     */
    public String summary() {
        return reader + (widths == null ? "" : properties.containsKey("text.buckets")
                ? " buckets=" + Arrays.toString(widths) : " length=" + widths[0])
                + "; batch=" + batchSize + "; prefetch=" + prefetch
                + (tokenizer == null ? "" : "; Vocabulary size=" + tokenizer.vocabularySize());
    }

    /**
     * Input names in the same order as every concrete source signature.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @return human-readable labels in exact source transient-slot order
     */
    public List<String> inputNames() {
        var names = new ArrayList<String>();
        names.add(reader.equals("text") ? "token IDs" : reader.equals("image") ? "image pixels" : "numeric values");
        if (reader.equals("text")) {
            if (bool(properties, "text.mask", false)) names.add("token mask");
            if (bool(properties, "text.lengths", false)) names.add("token lengths");
        }
        names.add("labels/targets");
        return List.copyOf(names);
    }

    /** One detached source sample from a manifest row, before batching. */
    public sealed interface PreviewSample permits TextPreview, ImagePreview, NumericPreview {
        /** {@return the resolved source path of this manifest row} */
        Path path();
    }

    /**
     * Decoded UTF-8 before whitespace tokenization, without display escaping or normalization.
     *
     * @param path resolved source path
     * @param prefix source text prefix ending at a complete Unicode code point
     * @param truncated whether the prefix omits any decoded text
     */
    public record TextPreview(Path path, String prefix, boolean truncated) implements PreviewSample {}

    /** Axis order of the pipeline's three-channel RGB output. */
    public enum ImageLayout {
        /** Height, width, channels. */
        HWC,
        /** Channels, height, width. */
        CHW
    }

    /**
     * First-frame dimensions from a bounded ARGB8 sRGB decode, and the declared RGB output
     * settings. Retains no pixels and does not apply the output transforms.
     *
     * @param path resolved source path
     * @param sourceWidth decoded width in pixels
     * @param sourceHeight decoded height in pixels
     * @param outputWidth configured output width in pixels
     * @param outputHeight configured output height in pixels
     * @param layout configured RGB output axis order
     * @param resize whether nearest source-coordinate resizing is configured
     * @param scale multiplier applied to RGB channels in the range [0,255]
     * @param offset value added after scaling each channel
     * @param horizontalFlipProbability configured sample-context flip probability in [0,1]
     */
    public record ImagePreview(Path path, int sourceWidth, int sourceHeight, int outputWidth, int outputHeight,
                               ImageLayout layout, boolean resize, double scale, double offset,
                               double horizontalFlipProbability) implements PreviewSample {}

    /**
     * Decoded numeric values before batching, with the pipeline's declared dtype and sample shape.
     *
     * @param path resolved source path
     * @param value immutable exact decoded numeric value
     */
    public record NumericPreview(Path path, HostValue value) implements PreviewSample {}

    /**
     * Uses the configured reader's bounded decoders without opening a batch source.
     * A zero sample limit returns an empty list without reading any sample files.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @param maxSamples maximum manifest examples to preview, restricted to 0 through 4
     * @param maxTextChars maximum UTF-16 code units in a text prefix, restricted to 0 through 512
     * @return immutable detached samples in manifest order, not membership in the current shuffled batch
     * @throws IllegalArgumentException if either limit is outside its allowed range
     * @throws IOException if a selected source example cannot be read or decoded
     */
    public List<PreviewSample> previewSamples(int maxSamples, int maxTextChars) throws IOException {
        if (maxSamples < 0 || maxSamples > 4 || maxTextChars < 0 || maxTextChars > 512) {
            throw invalid("Sample preview limits require samples in [0,4] and text characters in [0,512]");
        }
        if (maxSamples == 0) return List.of();

        int count = Math.min(maxSamples, samples.size());
        var previews = new ArrayList<PreviewSample>(count);
        for (int i = 0; i < count; i++) {
            Path path = samples.get(i);
            previews.add(switch (reader) {
                case "text" -> {
                    String text = TextReaders.read(path, StandardCharsets.UTF_8, TEXT_LIMITS);
                    int end = Math.min(maxTextChars, text.length());
                    if (end > 0 && end < text.length() && Character.isHighSurrogate(text.charAt(end - 1))) end--;
                    yield new TextPreview(path, text.substring(0, end), end < text.length());
                }
                case "image" -> {
                    ImageData image = ImageReaders.read(path);
                    yield new ImagePreview(path, image.width(), image.height(), imageWidth, imageHeight,
                            chw ? ImageLayout.CHW : ImageLayout.HWC, resize, scale, offset, flip);
                }
                case "numeric" -> {
                    try (var stream = Files.newInputStream(path)) {
                        yield new NumericPreview(path, readNumeric(stream));
                    } catch (IllegalArgumentException failure) {
                        throw new IOException("Cannot decode numeric sample: " + path, failure);
                    }
                }
                default -> throw new AssertionError(reader);
            });
        }
        return List.copyOf(previews);
    }

    /**
     * Fingerprints the raw sample bytes in manifest order without opening a batch source.
     * Text widths are derived from the same bytes used for each fingerprint; numeric and image
     * samples are not decoded. The vocabulary fingerprint describes the bytes parsed at load time.
     *
     * @param cancelled cooperative cancellation predicate checked during the scan
     * @return detached sample fingerprints and their assigned geometry
     * @throws IOException if a sample cannot be read, exceeds its limits or has invalid text
     * @throws CancellationException if inspection is cancelled
     */
    public SplitInspection inspectForSplit(BooleanSupplier cancelled) throws IOException {
        checkSplitCancelled(cancelled);
        boolean text = tokenizer != null;
        int[] bucketWidths = bucketed ? new int[samples.size()] : null;
        int representativeWidth = text ? widths[0] : 0;
        var sampleSizes = new int[samples.size()];
        var sampleHashes = new byte[samples.size() * SHA256_BYTES];
        byte[] buffer = text ? null : new byte[8192];
        long rawLimit = reader.equals("image") ? ImageReadLimits.defaults().maxBytes() : TEXT_LIMITS.maxBytes();
        var digest = sha256();
        long sourceBytes = 0;
        for (int i = 0; i < samples.size(); i++) {
            checkSplitCancelled(cancelled);
            Path path = samples.get(i);
            try (var stream = Files.newInputStream(path)) {
                if (text) {
                    var input = new SplitSampleInput(stream, digest, cancelled);
                    int length = WhitespaceTokenizer.tokenCount(readText(input));
                    if (bucketed) bucketWidths[i] = bucketLength(length, i);
                    else validateFixedTextLength(length, representativeWidth, i);
                    sampleSizes[i] = Math.toIntExact(input.bytes);
                } else {
                    long remaining = rawLimit;
                    int count;
                    while ((count = stream.read(buffer)) != -1) {
                        checkSplitCancelled(cancelled);
                        if (count > remaining) throw new IOException("Input exceeds " + rawLimit + " bytes");
                        digest.update(buffer, 0, count);
                        remaining -= count;
                    }
                    sampleSizes[i] = Math.toIntExact(rawLimit - remaining);
                }
                sourceBytes += sampleSizes[i];
                digest.digest(sampleHashes, i * SHA256_BYTES, SHA256_BYTES);
            } catch (IOException | IllegalArgumentException failure) {
                throw new IOException("Cannot inspect sample[" + i + "] " + path + ": " + failure.getMessage(), failure);
            } catch (DigestException impossible) {
                throw new AssertionError(impossible);
            }
        }
        if (bucketed) {
            List<LengthBucket> plans = LengthBuckets.partition(bucketWidths, widths);
            representativeWidth = plans.getFirst().length();
            for (var plan : plans) {
                for (int index : plan.indices()) bucketWidths[index] = plan.length();
            }
        }
        checkSplitCancelled(cancelled);
        update(digest, "synaptik.split-pipeline.v2");
        update(digest, semanticIdentity);
        update(digest, vocabularyIdentity);
        return new SplitInspection(sourceBytes, sampleSizes, sampleHashes, bucketWidths, representativeWidth,
                vocabularyIdentity, vocabularySize,
                BatchSources.batchDescriptors(descriptors(representativeWidth), batchSize),
                HexFormat.of().formatHex(digest.digest(sampleHashes)));
    }

    private static final class SplitSampleInput extends InputStream {
        private final InputStream stream;
        private final MessageDigest digest;
        private final BooleanSupplier cancelled;
        private long bytes;

        private SplitSampleInput(InputStream stream, MessageDigest digest, BooleanSupplier cancelled) {
            this.stream = stream;
            this.digest = digest;
            this.cancelled = cancelled;
        }

        @Override public int read() throws IOException {
            checkSplitCancelled(cancelled);
            int value = stream.read();
            if (value != -1) {
                digest.update((byte) value);
                bytes++;
            }
            return value;
        }

        @Override public int read(byte[] buffer, int offset, int length) throws IOException {
            checkSplitCancelled(cancelled);
            int count = stream.read(buffer, offset, length);
            if (count > 0) {
                digest.update(buffer, offset, count);
                bytes += count;
            }
            return count;
        }
    }

    private static void checkSplitCancelled(BooleanSupplier cancelled) {
        if (cancelled.getAsBoolean()) throw new CancellationException("Data split cancelled; no output data sets published");
    }

    /**
     * Cold source construction, except bounded length metadata scans for text buckets.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @return an owned deterministic source matching the pipeline declarations
     * @throws java.io.IOException if source hashing, metadata scanning or source construction fails
     */
    public BatchSource open() throws IOException {
        var samples = FileSamples.capture(this.samples);
        if (!bucketed) return openFixed(samples, semanticIdentity);
        var files = samples.dataset(semanticIdentity, PipelineConfig::readText);
        return openBuckets(files, semanticIdentity, buckets(files));
    }

    /**
     * Explicitly opens a current source at a verified saved cursor, including cursors saved
     * before the canonical identity. Both identities refer to the same parsed recipe and file snapshot.
     * @param cursor saved cursor, including its original seed, shuffle order and acknowledged position
     * @return an owned source restored to the acknowledged position using the current identity
     * @throws IOException if the properties, source identity or exact continuation cannot be proved
     */
    public BatchSource openMigrated(BatchSourceState cursor) throws IOException {
        try {
            return restoreMigrated(cursor);
        } catch (IllegalArgumentException | ArithmeticException failure) {
            throw new IOException("Cannot prove exact continuation of pipeline " + configurationPath + ": " + failure.getMessage(), failure);
        }
    }

    private BatchSource restoreMigrated(BatchSourceState cursor) throws IOException {
        var files = FileSamples.capture(samples);
        List<LengthBucket> plans = List.of();
        BatchSource current;
        if (bucketed) {
            var text = files.dataset(semanticIdentity, PipelineConfig::readText);
            plans = buckets(text);
            current = openBuckets(text, semanticIdentity, plans);
        } else {
            current = openFixed(files, semanticIdentity);
        }
        try {
            var pristine = current.snapshot();
            if (!matches(cursor, pristine)) {
                String historicalIdentity = historicalIdentity();
                try (var historical = bucketed
                        ? openBuckets(files.dataset(historicalIdentity, PipelineConfig::readText), historicalIdentity, plans)
                        : openFixed(files, historicalIdentity)) {
                    historical.validateRestore(cursor);
                }
                cursor = bucketed ? reidentifyBuckets(cursor, pristine, plans.size()) : reidentify(cursor, pristine);
            }
            current.restore(cursor);
            return current;
        } catch (IOException | RuntimeException | Error failure) {
            try { current.close(); } catch (Throwable cleanup) { failure.addSuppressed(cleanup); }
            throw failure;
        }
    }

    private static BatchSourceState reidentifyBuckets(BatchSourceState cursor, BatchSourceState pristine, int count) throws IOException {
        var saved = BucketCursor.decode(cursor.payload(), count);
        var target = BucketCursor.decode(pristine.payload(), count);
        var children = new ArrayList<BatchSourceState>(count);
        for (int i = 0; i < count; i++) {
            children.add(reidentify(saved.children().get(i), target.children().get(i)));
        }
        return new BatchSourceState(pristine.kind(), pristine.identity(), cursor.epoch(), cursor.position(),
                new BucketCursor(saved.seed(), saved.shuffle(), children).encode());
    }

    private static boolean matches(BatchSourceState state, BatchSourceState reference) {
        return state.kind().equals(reference.kind()) && state.identity().equals(reference.identity());
    }

    private static BatchSourceState reidentify(BatchSourceState old, BatchSourceState current) {
        return new BatchSourceState(current.kind(), current.identity(), old.epoch(), old.position(), old.payload());
    }

    private BatchSource openFixed(FileSamples manifest, String identity) throws IOException {
        return switch (reader) {
            case "numeric" -> lazy(manifest.dataset(identity, this::readNumeric)
                    .map(identity, (value, ctx) -> List.of(value, targets.get(ctx.index()))), 0, seed);
            case "image" -> lazy(manifest.dataset(identity, ImageReaders::read)
                    .map(identity, (value, ctx) -> List.of(image(value, ctx.random(0).nextDouble() < flip), targets.get(ctx.index()))), 0, seed);
            case "text" -> lazy(text(manifest.dataset(identity, PipelineConfig::readText), identity, widths[0]), widths[0], seed);
            default -> throw new AssertionError(reader);
        };
    }

    private List<LengthBucket> buckets(Dataset<String> files) throws IOException {
        int[] lengths = new int[files.size()];
        for (int i = 0; i < lengths.length; i++) lengths[i] = bucketLength(WhitespaceTokenizer.tokenCount(files.get(i)), i);
        return LengthBuckets.partition(lengths, widths);
    }

    private BatchSource openBuckets(Dataset<String> files, String identity, List<LengthBucket> plans) throws IOException {
        var children = new ArrayList<BatchSource>();
        try {
            for (var plan : plans) {
                // Map before selecting: labels and augmentation coordinates retain original indices.
                children.add(lazy(text(files, identity, plan.length()).select(plan.indices()), plan.length(), seed ^ (0x9e3779b97f4a7c15L * plan.length())));
            }
            var builder = BatchSources.bucketed(children).seed(seed);
            return (shuffle ? builder.shuffle(seed) : builder.ordered()).build();
        } catch (IOException | RuntimeException | Error failure) {
            for (BatchSource child : children) {
                try { child.close(); } catch (Throwable cleanup) { failure.addSuppressed(cleanup); }
            }
            throw failure;
        }
    }

    private int bucketLength(int length, int index) {
        int max = widths[widths.length - 1];
        if (length > max && truncation == null) throw invalid("Text sample exceeds largest bucket: " + index);
        return SequenceRow.retainedLength(length, max);
    }

    private BatchSource lazy(Dataset<? extends List<HostValue>> dataset, int width, long childSeed) throws IOException {
        var builder = BatchSources.lazy(dataset).sampleDescriptors(descriptors(width)).batchSize(batchSize)
                .lastBatch(lastBatch).prefetch(prefetch).seed(childSeed);
        return (shuffle ? builder.shuffle(childSeed) : builder.ordered()).build();
    }

    private List<TensorDescriptor> descriptors(int width) {
        var result = new ArrayList<TensorDescriptor>();
        if (reader.equals("text")) {
            result.add(new TensorDescriptor(DataType.INT64, Shape.of(width)));
            if (textMask) result.add(new TensorDescriptor(DataType.BOOL, Shape.of(width)));
            if (textLengths) result.add(new TensorDescriptor(DataType.INT64, Shape.scalar()));
        } else result.add(input);
        result.add(target);
        return List.copyOf(result);
    }

    private void validateFixedTextLength(int length, int width, int index) throws IOException {
        if (length > width && truncation == null) {
            throw new IOException("Text sample exceeds text.length: " + index);
        }
    }

    private Dataset<List<HostValue>> text(Dataset<String> files, String identity, int width) {
        Shape shape = Shape.of(width);
        TensorDescriptor maskDescriptor = textMask ? new TensorDescriptor(DataType.BOOL, shape) : null;
        return files.map(identity + ":width=" + width, (sample, ctx) -> {
            long[] ids = tokenizer.encode(sample);
            validateFixedTextLength(ids.length, width, ctx.index());
            var layout = SequenceRow.layout(ids.length, width, padding, truncation);
            int count = layout.retainedLength(), start = layout.validStart();
            long[] padded = new long[width];
            System.arraycopy(ids, layout.sourceStart(), padded, start, count);
            var values = new ArrayList<HostValue>();
            values.add(HostValue.longs(shape, padded));
            if (maskDescriptor != null) {
                byte[] mask = new byte[width];
                Arrays.fill(mask, start, start + count, (byte) 1);
                values.add(HostValue.copyOf(maskDescriptor, mask));
            }
            if (textLengths) values.add(HostValue.longs(Shape.scalar(), count));
            values.add(targets.get(ctx.index()));
            return List.copyOf(values);
        });
    }

    private HostValue image(ImageData image, boolean horizontalFlip) throws IOException {
        if (!resize && (image.width() != imageWidth || image.height() != imageHeight)) throw new IOException("Image differs from declared image.shape");
        float[] data = new float[Math.multiplyExact(Math.multiplyExact(imageWidth, imageHeight), 3)];
        for (int y = 0; y < imageHeight; y++) {
            int sy = (int) ((long) y * image.height() / imageHeight);
            for (int x = 0; x < imageWidth; x++) {
                int outputX = horizontalFlip ? imageWidth - 1 - x : x;
                int sx = (int) ((long) outputX * image.width() / imageWidth);
                int rgb = image.argb(sx, sy);
                for (int c = 0; c < 3; c++) {
                    int index = chw ? (c * imageHeight + y) * imageWidth + x : (y * imageWidth + x) * 3 + c;
                    data[index] = (float) (((rgb >>> (16 - c * 8)) & 255) * scale + offset);
                }
            }
        }
        return HostValue.floats(input.shape(), data);
    }

    private HostValue readNumeric(InputStream stream) throws IOException {
        return numbers(readText(stream), input, false);
    }

    private static HostValue numbers(String text, TensorDescriptor descriptor, boolean commas) {
        String stripped = text.strip();
        int maximumTokens = Math.toIntExact(descriptor.shape().elementCount() + 1);
        String[] values = stripped.isEmpty() ? new String[0] : stripped.split(commas ? "[\\s,]+" : "\\s+", maximumTokens);
        if (values.length != descriptor.shape().elementCount()) throw invalid("Numeric value count differs from declared shape");
        ByteBuffer bytes = ByteBuffer.allocate(Math.multiplyExact(values.length, descriptor.dataType().bitWidth() / 8)).order(ByteOrder.nativeOrder());
        for (String value : values) {
            DataType type = descriptor.dataType();
            switch (type) {
                case INT64 -> bytes.putLong(Long.parseLong(value));
                case INT32 -> bytes.putInt(Integer.parseInt(value));
                case BOOL -> bytes.put(switch (value) {
                    case "true", "1" -> (byte) 1;
                    case "false", "0" -> (byte) 0;
                    default -> throw invalid("BOOL requires true, false, 0 or 1");
                });
                case FLOAT64 -> bytes.putDouble(Double.parseDouble(value));
                case FLOAT32 -> bytes.putFloat(Float.parseFloat(value));
                default -> {
                    ScalarValue scalar = CastValueConversions.convert(ScalarValue.float64(Double.parseDouble(value)), type);
                    switch (type) {
                        case FLOAT16 -> bytes.putShort(scalar.float16Bits());
                        case BFLOAT16 -> bytes.putShort(scalar.bfloat16Bits());
                        case FLOAT8_E4M3 -> bytes.put(scalar.float8E4m3Bits());
                        case FLOAT8_E5M2 -> bytes.put(scalar.float8E5m2Bits());
                        default -> throw new AssertionError(type);
                    }
                }
            }
        }
        return HostValue.copyOf(descriptor, bytes.array());
    }

    private static TensorDescriptor descriptor(Properties p, String prefix) {
        DataType dtype = enumeration(p, prefix + ".dtype", DataType.class);
        if (!p.containsKey(prefix + ".shape")) throw invalid("Missing property: " + prefix + ".shape");
        Shape shape = shape(p.getProperty(prefix + ".shape"));
        if (Math.multiplyExact(shape.elementCount(), dtype.bitWidth() / 8) > MAX_SAMPLE_BYTES) throw invalid("Sample exceeds byte limit");
        return new TensorDescriptor(dtype, shape);
    }
    private static Shape shape(String value) {
        if (value.isBlank()) return Shape.scalar();
        String[] parts = value.split(",", -1);
        if (parts.length > 32) throw invalid("Shape rank exceeds 32");
        long[] dims = new long[parts.length];
        for (int i = 0; i < dims.length; i++) {
            dims[i] = Long.parseLong(parts[i].trim());
            if (dims[i] < 0 || dims[i] > MAX_SAMPLE_BYTES) throw invalid("Shape extents must be in [0,64Mi]");
        }
        return Shape.of(dims);
    }
    private static int[] widths(String value) {
        String[] parts = value.split(",", -1);
        if (parts.length > 256) throw invalid("At most 256 text buckets are supported");
        int[] result = new int[parts.length];
        for (int i = 0; i < result.length; i++) {
            result[i] = Integer.parseInt(parts[i].trim());
            if (result[i] <= 0 || result[i] > 1_000_000 || (i > 0 && result[i] <= result[i - 1])) throw invalid("Text bucket widths must be positive and strictly increasing");
        }
        return result;
    }
    private static Path resolve(Path base, String value) { return base.resolve(value).toAbsolutePath().normalize(); }
    private static String required(Properties p, String key) {
        String value = p.getProperty(key);
        if (value == null || value.isBlank()) throw invalid("Missing property: " + key);
        return value.trim();
    }
    private static int integer(Properties p, String key, int min, int max) {
        int result = Integer.parseInt(required(p, key));
        if (result < min || result > max) throw invalid(key + " must be in [" + min + "," + max + "]");
        return result;
    }
    private static int optionalInteger(Properties p, String key, int fallback, int min, int max) {
        return p.containsKey(key) ? integer(p, key, min, max) : fallback;
    }
    private static boolean bool(Properties p, String key, boolean fallback) {
        return switch (p.getProperty(key, Boolean.toString(fallback)).trim()) {
            case "true" -> true;
            case "false" -> false;
            default -> throw invalid(key + " must be true or false");
        };
    }
    private static double decimal(Properties p, String key, String fallback) {
        double value = Double.parseDouble(fallback == null ? required(p, key) : p.getProperty(key, fallback));
        if (!Double.isFinite(value)) throw invalid(key + " must be finite");
        return value;
    }
    private static String choice(Properties p, String key, String... choices) {
        String value = required(p, key);
        if (!List.of(choices).contains(value)) throw invalid("Invalid " + key);
        return value;
    }
    private static <T extends Enum<T>> T enumeration(Properties p, String key, Class<T> type) { return Enum.valueOf(type, required(p, key)); }
    private static String readText(InputStream stream) throws IOException { return TextReaders.read(stream, StandardCharsets.UTF_8, TEXT_LIMITS); }
    private static byte[] readBounded(Path file, int limit) throws IOException {
        try (var input = Files.newInputStream(file)) {
            byte[] bytes = input.readNBytes(limit + 1);
            if (bytes.length > limit) throw new IOException("Input exceeds " + limit + " bytes: " + file);
            return bytes;
        }
    }
    private static String utf8(byte[] bytes) throws IOException {
        return StandardCharsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT).decode(ByteBuffer.wrap(bytes)).toString();
    }
    private static MessageDigest sha256() {
        try { return MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException impossible) { throw new AssertionError(impossible); }
    }
    private static void update(MessageDigest digest, String value) {
        byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
        digest.update(ByteBuffer.allocate(4).putInt(bytes.length).array());
        digest.update(bytes);
    }
    private static IllegalArgumentException invalid(String message) { return new IllegalArgumentException(message); }
}
