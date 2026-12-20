package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.run.data.BatchSource;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/** Owner-thread source admission shared by training preflight and independent previews. */
final class DataSources {
    private DataSources() {}

    record Opened(BatchSource source, Set<Path> paths, List<String> description, java.util.Map<String, String> configuration) implements AutoCloseable {
        Opened {
            Objects.requireNonNull(source, "source");
            paths = Set.copyOf(paths);
            description = List.copyOf(description);
            configuration = java.util.Map.copyOf(configuration);
        }
        @Override public void close() throws IOException { source.close(); }
    }

    static Opened open(Path data, Path pipeline, boolean resume, long seed, boolean shuffle) throws IOException {
        if ((data == null) == (pipeline == null)) {
            throw new IllegalArgumentException("Specify exactly one batch data file or pipeline configuration");
        }
        if (pipeline != null) return open(PipelineConfig.load(pipeline));
        Path path = data.toAbsolutePath().normalize();
        BatchSource source = resume ? BatchFiles.open(path) : BatchFiles.open(path, seed, shuffle);
        return new Opened(source, Set.of(path), List.of("Batch file: " + path,
                "Serialized input slots have no stored text/image or label names"), java.util.Map.of("data", path.toString()));
    }

    /** The caller has already loaded this immutable config to obtain source sample metadata. */
    static Opened open(PipelineConfig config) throws IOException {
        var values = new java.util.TreeMap<String, String>();
        values.put("pipeline", config.configurationPath().toString());
        config.configuration().forEach((key, value) -> values.put("property." + key, value));
        return new Opened(config.open(), config.sourcePaths(), List.of("Pipeline: " + config.summary()), values);
    }
}
