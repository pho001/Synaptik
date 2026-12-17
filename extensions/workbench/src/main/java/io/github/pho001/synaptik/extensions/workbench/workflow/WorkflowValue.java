package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.data.Dataset;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.extensions.workbench.model.ModelFile;
import io.github.pho001.synaptik.extensions.workbench.workflow.Workflow.Type;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.signal.Fourier;
import io.github.pho001.synaptik.signal.Lti;
import io.github.pho001.synaptik.signal.TrigonometricTransforms;
import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.List;
import java.util.Set;

/** Values carried by named Workflow ports between block evaluations. */
interface WorkflowValue {
    Type type();

    record Frequency(double hertz) implements WorkflowValue {
        @Override public Type type() { return Type.HZ; }
    }

    record Lag(int samples, float sampleRate) implements WorkflowValue {
        @Override public Type type() { return Type.LAG; }
        double milliseconds() { return 1000.0 * samples / sampleRate; }
    }

    /** Packed real/imaginary coefficients with the frequency grid defined by the transform. */
    record ComplexSpectrum(HostValue coefficients, Set<Path> sources, float sampleRate, int channels, int samples, int fftSize,
                           boolean oneSided, boolean centered, Fourier.Normalization normalization) implements WorkflowValue {
        public ComplexSpectrum { sources = Set.copyOf(sources); }
        @Override public Type type() { return Type.COMPLEX_SPECTRUM; }

        ComplexSpectrum withCoefficients(HostValue values) {
            return new ComplexSpectrum(values, sources, sampleRate, channels, samples, fftSize, oneSided, centered, normalization);
        }
    }

    /** Raw, one-sided Hann STFT coefficients in [channels, frames, bins, 2] order. */
    record TimeFrequency(HostValue coefficients, Set<Path> sources, float sampleRate, int channels, int samples,
                         int windowSize, int hop, long firstFrame) implements WorkflowValue {
        public TimeFrequency { sources = Set.copyOf(sources); }

        @Override public Type type() { return Type.TIME_FREQUENCY; }

        TimeFrequency withCoefficients(HostValue values) {
            return new TimeFrequency(values, sources, sampleRate, channels, samples, windowSize, hop, firstFrame);
        }
    }

    record ContinuousSystem(Lti.Continuous model) implements WorkflowValue {
        @Override public Type type() { return Type.LTI_MODEL; }
    }

    record DiscreteSystem(Lti.Discrete model) implements WorkflowValue {
        @Override public Type type() { return Type.LTI_MODEL; }
    }

    record TensorValue(HostValue tensor, List<String> words, List<String> labels) implements WorkflowValue {
        TensorValue(HostValue tensor) { this(tensor, List.of()); }
        TensorValue(HostValue tensor, List<String> words) { this(tensor, words, List.of()); }
        public TensorValue { words = List.copyOf(words); labels = List.copyOf(labels); }
        @Override public Type type() { return Type.TENSOR; }
    }

    record Filter(HostValue coefficients, float sampleRate, boolean sections) implements WorkflowValue {
        @Override public Type type() { return Type.FILTER; }
    }

    record PeakEvents(float sampleRate, HostValue indices, HostValue heights, HostValue prominences, HostValue widths)
            implements WorkflowValue {
        @Override public Type type() { return Type.EVENTS; }
    }

    record RealCoefficients(HostValue coefficients, Set<Path> sources, float sampleRate, int channels, String family,
                            TrigonometricTransforms.Type transformType, Fourier.Normalization normalization,
                            double spacing, double order, double offset, double bias) implements WorkflowValue {
        public RealCoefficients { sources = Set.copyOf(sources); }
        @Override public Type type() { return Type.REAL_TRANSFORM; }
    }

    record Image(BufferedImage image) implements WorkflowValue {
        @Override public Type type() { return Type.IMAGE; }
    }

    record Table(List<String> columns, List<List<String>> rows) implements WorkflowValue {
        public Table { columns = List.copyOf(columns); rows = rows.stream().map(List::copyOf).toList(); }
        @Override public Type type() { return Type.TABLE; }
    }

    record Sample(List<HostValue> inputs, HostValue target) {
        Sample(HostValue features, HostValue target) { this(List.of(features), target); }
        public Sample {
            inputs = List.copyOf(inputs);
            if (inputs.isEmpty()) throw new IllegalArgumentException("A sample needs at least one input tensor.");
        }
        HostValue features() { return inputs.getFirst(); }
    }

    record AudioDataset(List<Path> clips, List<String> labels) implements WorkflowValue {
        static String label(Path clip) { return clip.getParent().getFileName().toString(); }
        @Override public Type type() { return Type.AUDIO_DATASET; }
    }

    record DatasetValue(Dataset<Sample> dataset, int batchSize, int padding, List<String> labels, List<String> words) implements WorkflowValue {
        DatasetValue(Dataset<Sample> dataset, int batchSize, int padding, List<String> labels) {
            this(dataset, batchSize, padding, labels, List.of());
        }
        DatasetValue(Dataset<Sample> dataset, List<String> labels) { this(dataset, 16, 0, labels); }
        public DatasetValue { labels = List.copyOf(labels); words = List.copyOf(words); }
        @Override public Type type() { return Type.DATASET; }
    }

    record Vocabulary(List<String> tokens) implements WorkflowValue {
        public Vocabulary { tokens = List.copyOf(tokens); }
        @Override public Type type() { return Type.VOCABULARY; }
    }

    record CharacterBatches(Dataset<List<HostValue>> rows, int batchSize, int context, Vocabulary vocabulary) implements WorkflowValue {
        @Override public Type type() { return Type.CHARACTER_BATCHES; }
    }

    record Checkpoint(RunCheckpoint run) implements WorkflowValue {
        @Override public Type type() { return Type.CHECKPOINT; }
    }

    record Model(ModelArtifact model, io.github.pho001.synaptik.nn.model.Model definition, ModelStructure structure,
                 RunCheckpoint checkpoint, ModelFile.Origin origin) implements WorkflowValue {
        Model(ModelArtifact model) { this(model, null, null); }
        Model(ModelArtifact model, io.github.pho001.synaptik.nn.model.Model definition, ModelStructure structure) {
            this(model, definition, structure, null, null);
        }
        @Override public Type type() { return Type.MODEL; }
    }
}
