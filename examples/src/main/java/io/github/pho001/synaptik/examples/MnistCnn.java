package io.github.pho001.synaptik.examples;

import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.Adam;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;

/** Prepares real MNIST batches and an initial trainable CNN for Studio. */
public final class MnistCnn {
    private MnistCnn() {}

    public static void main(String[] args) throws Exception {
        if (args.length == 0 || (args.length == 1 && args[0].equals("--help"))) {
            System.out.println("Usage: MnistCnn <prepare|prepare-data|prepare-model> <dataset-root>");
            System.out.println("Canonical MNIST gzip files belong in <dataset-root>/raw.");
            System.out.println("Training and validation run through Studio, not this preparation command.");
            return;
        }
        if (args.length != 2) throw new IllegalArgumentException("Expected a command and dataset root; use --help");
        Path root = Path.of(args[1]).toAbsolutePath().normalize();
        switch (args[0]) {
            case "prepare" -> {
                requireNewModel(root);
                prepareData(root);
                prepareModel(root);
            }
            case "prepare-data" -> prepareData(root);
            case "prepare-model" -> prepareModel(root);
            default -> throw new IllegalArgumentException("Unknown command: " + args[0] + "; use --help");
        }
    }

    private static void prepareData(Path root) throws Exception {
        var data = MnistData.prepare(root);
        System.out.println("Training: 55000 images, 550 batches: " + data.training());
        System.out.println("Validation: 5000 images, 50 batches: " + data.validation());
        System.out.println("Held-out test: 10000 images preserved in raw/; not used for training or validation.");
    }

    private static Path requireNewModel(Path root) {
        Path path = root.resolve("synaptik/mnist-cnn.synmodel");
        if (Files.exists(path, LinkOption.NOFOLLOW_LINKS)) {
            throw new IllegalArgumentException("Initial model already exists; refusing to overwrite " + path
                    + ". Load it in Studio, or choose a new dataset root. prepare-data remains independent.");
        }
        return path;
    }

    private static void prepareModel(Path root) throws Exception {
        Path path = requireNewModel(root);
        Model model = Model.builder()
                .input(DataType.FLOAT32, MnistData.BATCH_SIZE, 1, 28, 28)
                .weights(Initializers.kaimingReluNormal()).seed(42)
                .named("conv1").conv2d(16, 3, 3)
                .named("relu1").relu().named("pool1").maxPool2d(2, 2)
                .named("conv2").conv2d(32, 3, 3)
                .named("relu2").relu().named("pool2").maxPool2d(2, 2)
                .named("flatten").flatten()
                .named("hidden").linear(128).named("hidden-relu").relu()
                .named("classifier").linear(10)
                .weights("classifier", Initializers.glorotUniform())
                .build();
        var labels = new TensorDescriptor(DataType.INT64, Shape.of(MnistData.BATCH_SIZE));
        Files.createDirectories(path.getParent());
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var session = Execution.on(runtime).training(model)
                     .objective(labels, (logits, target) -> losses(logits, target).mean())
                     .metric("loss", (logits, target) -> MetricValue.mean(losses(logits, target)))
                     .metric("accuracy", (logits, target) -> MetricValue.mean(
                             logits.argMax(-1).equalTo(target).cast(DataType.FLOAT32)))
                     .optimizer(new Adam(1e-3, .9, .999, 1e-8, 0))
                     .initialState(model.initialState())
                     .compile()) {
            // Model-based compilation freezes training and separate INFERENCE-mode evaluation graphs.
            session.save(path);
        }
        System.out.println("Initial FLOAT32 CNN: seed=42, parameters=" + model.summary().parameterCount());
        System.out.println("Saved trainable model with loss/accuracy evaluation: " + path);
        System.out.println("Studio training data: " + root.resolve("synaptik/train.synbatches"));
        System.out.println("Studio validation data: " + root.resolve("synaptik/validation.synbatches"));
        System.out.println("Use distinct Studio output paths, preserving the initial model:");
        System.out.println("  checkpoint: " + root.resolve("synaptik/mnist-cnn-training.synrun"));
        System.out.println("  trained model: " + root.resolve("synaptik/mnist-cnn-trained.synmodel"));
        System.out.println("  inference export: " + root.resolve("synaptik/mnist-cnn-inference.synmodel"));
    }

    private static Tensor losses(Tensor logits, Tensor target) {
        // No ignoreIndex: digit zero is a real class, just like digits one through nine.
        return logits.categoricalCrossEntropyWithLogits(target, -1, LossReduction.NONE);
    }
}
