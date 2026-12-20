package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.execution.run.data.BatchFileLimits;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.UncheckedIOException;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.OptionalInt;
import java.util.function.BooleanSupplier;
import java.util.function.LongConsumer;

/** Prepares fixed batches of per-word next-character examples from a UTF-8 text column. */
final class TextSequences {
    static final int FIRST_CHARACTER_ID = 2;
    static final int END_OF_WORD = -1;
    private static final int PREVIEW_ROWS = 8;
    private static final String VOCABULARY_HEADER = "id\tsymbol\tcode_point";

    record Request(Path source, int column, boolean header, int context, int batchSize, Path destination, Path vocabulary,
                   int validationPercent, boolean validation, boolean endOfWord) {
        Request(Path source, int column, boolean header, int context, int batchSize, Path destination) {
            this(source, column, header, context, batchSize, destination, null);
        }
        Request(Path source, int column, boolean header, int context, int batchSize, Path destination, Path vocabulary) {
            this(source, column, header, context, batchSize, destination, vocabulary, 0, false);
        }
        Request(Path source, int column, boolean header, int context, int batchSize, Path destination, Path vocabulary,
                int validationPercent, boolean validation) {
            this(source, column, header, context, batchSize, destination, vocabulary, validationPercent, validation, false);
        }
        Request {
            if (column < 1 || context < 1 || batchSize < 1)
                throw new IllegalArgumentException("Column, context length and batch size must be positive.");
            if ((long) context * batchSize > BatchFileLimits.defaults().maxValueBytes() / Integer.BYTES)
                throw new IllegalArgumentException("The input batch exceeds the batch file tensor limit. Reduce context length or batch size.");
            if (validationPercent < 0 || validationPercent > 99) throw new IllegalArgumentException("Validation must be 0–99%.");
            source = source.toAbsolutePath().normalize();
            destination = destination.toAbsolutePath().normalize();
        }
    }

    record Plan(Request request, long words, long examples, List<Integer> alphabet, String sourceHash, List<String> preview) {
        long batches() { return examples / request.batchSize(); }
        long dropped() { return examples % request.batchSize(); }
        boolean endOfWord() { return alphabet.getLast() == END_OF_WORD; }
        int vocabularySize() { return alphabet.size() + FIRST_CHARACTER_ID; }
        long tensorBytes() { return batches() * request.batchSize() * (request.context() + 1L) * Integer.BYTES; }
    }

    record Result(Path batches, Path vocabulary, int vocabularySize, Path validation) {}
    record Split(Plan training, Plan validation) {}

    private TextSequences() {}

    static Path vocabularyFor(Path batches) {
        String name = batches.getFileName().toString().replaceFirst("\\.synbatches?$", "");
        return batches.resolveSibling(name + ".vocabulary.tsv");
    }

    static OptionalInt vocabularySize(Path batches) throws IOException {
        Path file = vocabularyFor(batches);
        try (var reader = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            if (!VOCABULARY_HEADER.equals(reader.readLine())) throw new IOException("Invalid character vocabulary header");
            int size = 0;
            for (String line; (line = reader.readLine()) != null; size++) {
                String[] fields = line.split("\t", -1);
                if (fields.length != 3 || fields[1].isEmpty() || !Integer.toString(size).equals(fields[0]))
                    throw new IOException("Invalid character vocabulary row for ID " + size);
            }
            if (size <= FIRST_CHARACTER_ID) throw new IOException("The character vocabulary has no characters");
            return OptionalInt.of(size);
        } catch (NoSuchFileException missing) {
            return OptionalInt.empty();
        }
    }

    static Plan plan(Request request, BooleanSupplier cancelled, LongConsumer read) throws IOException {
        return plan(request, cancelled, read, null);
    }

    private static Plan plan(Request request, BooleanSupplier cancelled, LongConsumer read, List<Integer> shared) throws IOException {
        checkDestination(request.destination());
        var alphabet = new BitSet();
        var preview = new ArrayList<String>();
        var fixedCharacters = shared != null ? shared : request.vocabulary() == null ? null : readVocabulary(request.vocabulary());
        boolean endOfWord = fixedCharacters == null ? request.endOfWord() : fixedCharacters.getLast() == END_OF_WORD;
        long words = 0, examples = 0;
        try (var input = new Words(request, cancelled)) {
            for (int[] word; (word = input.next()) != null;) {
                if ((words++ & 4095) == 0) read.accept(input.bytesRead());
                examples += word.length + (endOfWord ? 1 : 0);
                if (examples / request.batchSize() > BatchFileLimits.defaults().maxBatches())
                    throw new IOException("The source exceeds the maximum batch count. Use a smaller word list or increase batch size.");
                for (int i = 0; i < word.length; i++) {
                    alphabet.set(word[i]);
                    if (preview.size() < PREVIEW_ROWS) preview.add(preview(word, i, request.context()));
                }
                if (endOfWord && preview.size() < PREVIEW_ROWS) preview.add(preview(word, word.length, request.context()));
            }
            read.accept(input.bytesRead());
            if (examples < request.batchSize())
                throw new IOException("Found " + examples + " examples. Choose a batch size no greater than that count.");
            var characters = fixedCharacters == null ? new ArrayList<>(alphabet.stream().boxed().toList()) : fixedCharacters;
            if (fixedCharacters == null && endOfWord) characters.add(END_OF_WORD);
            var plan = new Plan(request, words, examples, List.copyOf(characters), input.finishHash(), List.copyOf(preview));
            if (plan.tensorBytes() > BatchFileLimits.defaults().maxFileBytes())
                throw new IOException("The prepared data exceeds the batch file size limit.");
            return plan;
        }
    }

    static Split planSplit(Request request, BooleanSupplier cancelled, LongConsumer read) throws IOException {
        var training = plan(request, cancelled, read);
        if (request.validationPercent() == 0) return new Split(training, null);
        var validation = new Request(request.source(), request.column(), request.header(), request.context(), request.batchSize(),
                request.destination(), request.vocabulary(), request.validationPercent(), true, request.endOfWord());
        var heldOut = plan(validation, cancelled, read, training.alphabet());
        if (!training.sourceHash().equals(heldOut.sourceHash())) throw new IOException("Source words changed while reviewing the split.");
        return new Split(training, heldOut);
    }

    static List<Integer> readVocabulary(Path path) throws IOException {
        try (var reader = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
            if (!VOCABULARY_HEADER.equals(reader.readLine()) || !"0\t<PAD>\t".equals(reader.readLine())
                    || !"1\t<UNK>\t".equals(reader.readLine())) throw new IOException("Invalid character vocabulary: " + path);
            var alphabet = new ArrayList<Integer>();
            var seen = new BitSet();
            for (String line; (line = reader.readLine()) != null;) {
                var fields = line.split("\t", -1);
                try {
                    if (fields.length != 3 || !Integer.toString(alphabet.size() + FIRST_CHARACTER_ID).equals(fields[0])
                            || !alphabet.isEmpty() && alphabet.getLast() == END_OF_WORD) throw new IllegalArgumentException();
                    if ("<EOS>".equals(fields[1]) && fields[2].isEmpty() && !alphabet.isEmpty()) {
                        alphabet.add(END_OF_WORD);
                        continue;
                    }
                    if (fields[1].isEmpty() || !fields[2].startsWith("U+")) throw new IllegalArgumentException();
                    int codePoint = Integer.parseInt(fields[2].substring(2), 16);
                    if (!Character.isValidCodePoint(codePoint) || seen.get(codePoint)) throw new IllegalArgumentException();
                    seen.set(codePoint);
                    alphabet.add(codePoint);
                } catch (IllegalArgumentException invalid) {
                    throw new IOException("Invalid character vocabulary row " + (alphabet.size() + FIRST_CHARACTER_ID) + ": " + path, invalid);
                }
            }
            if (alphabet.isEmpty()) throw new IOException("Character vocabulary contains no characters: " + path);
            return List.copyOf(alphabet);
        }
    }

    private static String preview(int[] word, int index, int context) {
        int width = Math.min(context, 40);
        int start = Math.max(0, index - width);
        var row = new StringBuilder(context > width ? "…" : "");
        row.append(".".repeat(width - (index - start)));
        for (int i = start; i < index; i++) row.append(symbol(word[i]));
        return row.append(" → ").append(index == word.length ? "<EOS>" : symbol(word[index])).toString();
    }

    static String symbol(int codePoint) {
        if (Character.isISOControl(codePoint) || Character.getType(codePoint) == Character.FORMAT)
            return "U+" + Integer.toHexString(codePoint).toUpperCase(java.util.Locale.ROOT);
        if (Character.isWhitespace(codePoint)) return "␠";
        return Character.toString(codePoint);
    }

    static Result create(Plan plan, BooleanSupplier cancelled, LongConsumer written) throws IOException {
        return create(plan, cancelled, written, false);
    }

    static Result create(Plan plan, BooleanSupplier cancelled, LongConsumer written, boolean validation) throws IOException {
        var request = plan.request();
        Path destination = request.destination();
        checkDestination(destination);
        ExperimentData.check(cancelled);
        if (request.vocabulary() != null && !readVocabulary(request.vocabulary()).equals(plan.alphabet()))
            throw new IOException("Training vocabulary changed since review.");
        Path staging = Files.createTempDirectory(destination.getParent(), ".text-sequences-");
        Path batches = staging.resolve(validation ? "validation.synbatches" : "training.synbatches");
        Path vocabulary = vocabularyFor(batches);
        try {
            var ids = new HashMap<Integer, Integer>();
            try (var output = Files.newBufferedWriter(vocabulary, StandardCharsets.UTF_8)) {
                output.write(VOCABULARY_HEADER + "\n0\t<PAD>\t\n1\t<UNK>\t\n");
                for (int character : plan.alphabet()) {
                    ExperimentData.check(cancelled);
                    int id = ids.size() + FIRST_CHARACTER_ID;
                    ids.put(character, id);
                    if (character == END_OF_WORD) output.write(id + "\t<EOS>\t\n");
                    else output.write(id + "\t" + symbol(character) + "\tU+" + String.format("%04X", character) + "\n");
                }
            }
            var inputs = Shape.of(request.batchSize(), request.context());
            var targets = Shape.of(request.batchSize());
            var signature = List.of(new TensorDescriptor(DataType.INT32, inputs), new TensorDescriptor(DataType.INT32, targets));
            try (var words = new Words(request, cancelled)) {
                var iterator = new Batches(plan, words, ids, inputs, targets, written);
                BatchFiles.write(batches, signature, plan.batches(), () -> iterator);
                iterator.verifySource();
            } catch (UncheckedIOException failure) {
                throw failure.getCause();
            }
            ExperimentData.check(cancelled);
            Files.move(staging, destination);
            return new Result(destination.resolve(batches.getFileName()), destination.resolve(vocabulary.getFileName()), plan.vocabularySize(), null);
        } finally {
            Experiment.removeTree(staging);
        }
    }

    static Result create(Split split, BooleanSupplier cancelled, LongConsumer written, boolean validationOnly) throws IOException {
        if (split.validation() == null) return create(split.training(), cancelled, written, validationOnly);
        var destination = split.training().request().destination();
        checkDestination(destination);
        Path staging = Files.createTempDirectory(destination.getParent(), ".text-split-");
        try {
            var train = create(at(split.training(), staging.resolve("train")), cancelled, written, false);
            var valid = create(at(split.validation(), staging.resolve("validation")), cancelled,
                    bytes -> written.accept(split.training().tensorBytes() + bytes), true);
            ExperimentData.check(cancelled);
            Files.move(staging, destination);
            return new Result(destination.resolve(staging.relativize(train.batches())),
                    destination.resolve(staging.relativize(train.vocabulary())), train.vocabularySize(),
                    destination.resolve(staging.relativize(valid.batches())));
        } finally { Experiment.removeTree(staging); }
    }

    private static Plan at(Plan plan, Path destination) {
        var source = plan.request();
        var request = new Request(source.source(), source.column(), source.header(), source.context(), source.batchSize(),
                destination, source.vocabulary(), source.validationPercent(), source.validation(), source.endOfWord());
        return new Plan(request, plan.words(), plan.examples(), plan.alphabet(), plan.sourceHash(), plan.preview());
    }

    static void verifySharedVocabulary(Path training, Path other) throws IOException {
        if (training == null || other == null) return;
        Path expected = vocabularyFor(training);
        Path actual = vocabularyFor(other);
        if (!Files.isRegularFile(expected) && !Files.isRegularFile(actual)) return;
        if (!Files.isRegularFile(expected) || !Files.isRegularFile(actual)
                || !readVocabulary(expected).equals(readVocabulary(actual)))
            throw new IllegalArgumentException("Character IDs differ or the vocabulary is missing. Prepare the new set using the training vocabulary.");
    }

    private static void checkDestination(Path destination) throws IOException {
        if (Files.exists(destination, java.nio.file.LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Choose a new output directory. This path already exists: " + destination);
        if (destination.getParent() == null || !Files.isDirectory(destination.getParent()))
            throw new IOException("Choose an output directory inside an existing folder.");
    }

    private static MessageDigest sha256() {
        try { return MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException failure) { throw new IllegalStateException(failure); }
    }

    private static final class Words implements AutoCloseable {
        private final Request request;
        private final BooleanSupplier cancelled;
        private final MessageDigest hash = sha256();
        private final FileChannel channel;
        private final BufferedReader reader;
        private long line;

        Words(Request request, BooleanSupplier cancelled) throws IOException {
            this.request = request;
            this.cancelled = cancelled;
            channel = FileChannel.open(request.source());
            reader = new BufferedReader(new InputStreamReader(
                    new DigestInputStream(Channels.newInputStream(channel), hash), StandardCharsets.UTF_8.newDecoder()));
        }

        int[] next() throws IOException {
            for (;;) {
                ExperimentData.check(cancelled);
                String value = reader.readLine();
                if (value == null) return null;
                if (++line == 1) {
                    if (request.header()) continue;
                    if (value.startsWith("\uFEFF")) value = value.substring(1);
                }
                if (value.isBlank()) continue;
                String[] columns = value.split("\t", -1);
                if (columns.length < request.column())
                    throw new IOException("Line " + line + " has only " + columns.length + " column(s). Choose the word column.");
                String word = columns[request.column() - 1].strip();
                if (!word.isEmpty()) {
                    var normalized = Normalizer.normalize(word, Normalizer.Form.NFC);
                    long bucket = Integer.toUnsignedLong(normalized.hashCode() * 0x9e3779b9) % 100;
                    if (request.validationPercent() == 0 || (bucket < request.validationPercent()) == request.validation())
                        return normalized.codePoints().toArray();
                }
            }
        }

        long bytesRead() throws IOException { return channel.position(); }
        String finishHash() { return HexFormat.of().formatHex(hash.digest()); }
        @Override public void close() throws IOException { reader.close(); }
    }

    private static final class Batches implements Iterator<TrainingBatch> {
        private final Plan plan;
        private final Words words;
        private final Map<Integer, Integer> ids;
        private final Shape inputShape, targetShape;
        private final LongConsumer written;
        private int[] word;
        private int position;
        private long completed;

        Batches(Plan plan, Words words, Map<Integer, Integer> ids, Shape inputShape, Shape targetShape, LongConsumer written) {
            this.plan = plan;
            this.words = words;
            this.ids = ids;
            this.inputShape = inputShape;
            this.targetShape = targetShape;
            this.written = written;
        }

        @Override public boolean hasNext() { return completed < plan.batches(); }

        @Override public TrainingBatch next() {
            if (!hasNext()) throw new NoSuchElementException();
            int width = plan.request().context(), size = plan.request().batchSize();
            int[] inputs = new int[width * size], targets = new int[size];
            try {
                for (int row = 0; row < size; row++) {
                    if (word == null || position == word.length + (plan.endOfWord() ? 1 : 0)) {
                        word = words.next();
                        if (word == null) throw changedSource();
                        position = 0;
                    }
                    int count = Math.min(position, width);
                    int offset = row * width + width - count;
                    for (int j = 0; j < count; j++) inputs[offset + j] = id(word[position - count + j]);
                    targets[row] = id(position == word.length ? END_OF_WORD : word[position]);
                    position++;
                }
            } catch (IOException failure) {
                throw new UncheckedIOException(failure);
            }
            completed++;
            written.accept(completed * size * (width + 1L) * Integer.BYTES);
            return new TrainingBatch(List.of(HostValue.ints(inputShape, inputs), HostValue.ints(targetShape, targets)), size);
        }

        private int id(int character) throws IOException {
            Integer id = ids.get(character);
            if (id == null && (plan.request().vocabulary() != null || plan.request().validation())) return 1;
            if (id == null) throw changedSource();
            return id;
        }

        void verifySource() throws IOException {
            while (words.next() != null) { /* Hash the discarded tail as well. */ }
            if (!plan.sourceHash().equals(words.finishHash())) throw changedSource();
        }

        private static IOException changedSource() {
            return new IOException("The source changed after review. Review the text sequences again.");
        }
    }
}
