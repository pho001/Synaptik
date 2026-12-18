package io.github.pho001.synaptik.artifact;

import java.util.Map;
import java.util.Objects;

/**
 * Detached source description of a model and its inference graph. This information does not
 * define the graph, the positional ABI, or the compiler-profile identity. Unspecified text is
 * represented by empty strings, an unspecified source version by zero, and absent properties
 * by empty maps.
 * @param graphName name of the source inference graph
 * @param producerName name of the original model producer
 * @param producerVersion version of the original model producer
 * @param sourceDomain domain or namespace of the source model
 * @param sourceVersion version of the source model, distinct from any artifact or operator-set version
 * @param document source model documentation text
 * @param properties source model properties, defensively copied
 * @param graphDocument source inference graph documentation text
 * @param graphProperties source inference graph properties, defensively copied
 */
public record ModelMetadata(String graphName, String producerName, String producerVersion,
                            String sourceDomain, long sourceVersion, String document,
                            Map<String, String> properties, String graphDocument, Map<String, String> graphProperties) {
    /** Reserved property prefix for the packaged ONNX document describing the exact saved model. */
    public static final String EMBEDDED_ONNX_SOURCE_PREFIX = "io.github.pho001.synaptik.workbench.onnx.v1.";

    public ModelMetadata {
        Objects.requireNonNull(graphName, "graphName");
        Objects.requireNonNull(producerName, "producerName");
        Objects.requireNonNull(producerVersion, "producerVersion");
        Objects.requireNonNull(sourceDomain, "sourceDomain");
        Objects.requireNonNull(document, "document");
        Objects.requireNonNull(graphDocument, "graphDocument");
        properties = Map.copyOf(properties);
        graphProperties = Map.copyOf(graphProperties);
    }
}
