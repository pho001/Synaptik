package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.text.TextReadLimits;
import io.github.pho001.synaptik.data.text.TextReaders;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Network;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.ValuesTable;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Context;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.CharacterBatches;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.Table;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.Vocabulary;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerNormalization;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.stream.IntStream;

final class WorkflowTextData {
    private WorkflowTextData() {}

    static Node corpus(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) throws IOException {
        var text = TextReaders.read(context.source(block), StandardCharsets.UTF_8,
                new TextReadLimits(4_194_304, 4_194_304));
        if (text.startsWith("\uFEFF")) text = text.substring(1);
        var rows = text.lines().map(WorkflowText::normalize).filter(word -> !word.isEmpty())
                .distinct().sorted().map(List::of).toList();
        var table = new Table(List.of("Word"), rows);
        return new Node(table, null, List.of(new ValuesTable("Corpus · " + rows.size() + " distinct words", table.columns(),
                rows.stream().limit(100).toList())), null);
    }

    static Node dataset(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = (Table) inputs.get(0);
        if (source.columns().size() != 1) throw new IllegalArgumentException("Connect a one-column table of words.");
        var words = new ArrayList<>(source.rows().stream().map(List::getFirst).map(WorkflowText::normalize)
                .filter(word -> !word.isEmpty()).distinct().sorted().toList());
        int batch = WorkflowBasic.integer(block, "batch"), width = WorkflowBasic.integer(block, "context");
        if (words.size() < 2) throw new IllegalArgumentException("At least two different words are needed for training and validation.");
        if ((long) words.size() * width > 4_194_304)
            throw new IllegalArgumentException("The corpus and context length exceed the limit for interactive batching.");
        Collections.shuffle(words, new Random(WorkflowBasic.integer(block, "seed")));
        int validations = Math.max(1, words.size() * WorkflowBasic.integer(block, "validation") / 100);
        int split = words.size() - validations;
        var train = words.subList(0, split);
        var valid = words.subList(split, words.size());
        var tokens = new ArrayList<>(WorkflowText.RESERVED);
        var ids = new HashMap<Integer, Integer>();
        for (int code : train.stream().flatMapToInt(String::codePoints).distinct().sorted().toArray()) {
            ids.put(code, tokens.size());
            tokens.add(Character.toString(code));
        }
        if ((long) batch * width * tokens.size() > WorkflowText.MAX_LOGITS)
            throw new IllegalArgumentException("Batch size, context and vocabulary exceed the character model logit limit.");
        var vocabulary = new Vocabulary(tokens);
        var training = encode(train, ids, vocabulary, batch, width);
        var validation = encode(valid, ids, vocabulary, batch, width);
        var summary = new ValuesTable("Character batches", List.of("Split", "Words", "Batches", "Masked rows"),
                List.of(summary("Training", train.size(), training), summary("Validation", valid.size(), validation)));
        var tokenRows = IntStream.range(0, tokens.size()).mapToObj(i -> List.of(Integer.toString(i), tokens.get(i))).toList();
        var tokenTable = new ValuesTable("Vocabulary", List.of("ID", "Character"), tokenRows);
        return Node.withPreviews("train", Map.of("train", training, "validation", validation, "vocabulary", vocabulary),
                List.of(summary, tokenTable), Map.of("vocabulary", List.of(tokenTable)));
    }

    private static List<String> summary(String split, int words, CharacterBatches batches) {
        int rows = batches.rows().size();
        return List.of(split, Integer.toString(words), Integer.toString(rows / batches.batchSize()), Integer.toString(rows - words));
    }

    private static CharacterBatches encode(List<String> words, Map<Integer, Integer> ids, Vocabulary vocabulary, int batch, int width) {
        var shape = Shape.of(width);
        var rows = new ArrayList<List<HostValue>>();
        for (var word : words) {
            var letters = word.codePoints().toArray();
            if (letters.length >= width)
                throw new IllegalArgumentException("Increase Context length for the word “" + word + "”.");
            var input = new long[width];
            var targets = new long[width];
            var mask = new boolean[width];
            input[0] = WorkflowText.BOS;
            for (int i = 0; i < letters.length; i++) {
                int id = ids.getOrDefault(letters[i], WorkflowText.UNK);
                input[i + 1] = id;
                targets[i] = id;
            }
            targets[letters.length] = WorkflowText.EOS;
            Arrays.fill(mask, 0, letters.length + 1, true);
            rows.add(List.of(HostValue.longs(shape, input), HostValue.fromNestedArray(mask), HostValue.longs(shape, targets)));
        }
        int padded = Math.ceilDiv(rows.size(), batch) * batch - rows.size();
        if (padded > 0) {
            var zeros = HostValue.longs(shape, new long[width]);
            var row = List.of(zeros, HostValue.fromNestedArray(new boolean[width]), zeros);
            rows.addAll(Collections.nCopies(padded, row));
        }
        return new CharacterBatches(Datasets.memory(rows), batch, width, vocabulary);
    }

    static Node transformer(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var batches = (CharacterBatches) inputs.get(0);
        var shape = Shape.of(batches.batchSize(), batches.context());
        int classes = batches.vocabulary().tokens().size();
        int width = WorkflowBasic.integer(block, "width"), heads = WorkflowBasic.integer(block, "heads");
        int layers = WorkflowBasic.integer(block, "layers"), hidden = WorkflowBasic.integer(block, "feedForward");
        if (width % (2 * heads) != 0) throw new IllegalArgumentException("Rotary attention needs an even embedding width per head.");
        var builder = Model.builder().input(new TensorDescriptor(DataType.INT64, shape))
                .input("valid", new TensorDescriptor(DataType.BOOL, shape))
                .precision(PrecisionPolicy.FLOAT32).seed(WorkflowBasic.integer(block, "seed"))
                .named("tokens").embedding(classes, width);
        for (int i = 1; i <= layers; i++) {
            builder = builder.named("decoder" + i).transformerDecoder(heads, hidden, options -> options.paddingMask(true).rotary(true)
                    .normalization(TransformerNormalization.RMS_NORM), "valid");
        }
        var definition = builder.named("finalNorm").rmsNorm(width).named("nextCharacter").linear(classes).build();
        var artifact = ModelPreparation.inference(definition, definition.initialState());
        var model = new WorkflowValue.Model(WorkflowText.bindVocabulary(artifact, batches.vocabulary().tokens()),
                definition, definition.structure());
        return new Node(model, null, List.of(new Network(definition.structure())), null);
    }
}
