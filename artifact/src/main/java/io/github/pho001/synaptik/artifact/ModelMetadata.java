package io.github.pho001.synaptik.artifact;

import java.util.Map;
import java.util.Objects;

/**
 * Portable model and graph descriptions plus application properties stored only in the native artifact.
 * Descriptions do not affect the graph, positional ABI or compiler-profile identity. Unspecified text is
 * represented by empty strings, an unspecified source version by zero, and absent properties
 * by empty maps. Application keys are independent of source properties, even when their names match.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="modelProperties"}
 * @param graphName name of the source inference graph
 * @param producerName name of the original model producer
 * @param producerVersion version of the original model producer
 * @param sourceDomain domain or namespace of the source model
 * @param sourceVersion version of the source model, distinct from any artifact or operator-set version
 * @param document source model documentation text
 * @param properties source model properties, defensively copied
 * @param graphDocument source inference graph documentation text
 * @param graphProperties source inference graph properties, defensively copied
 * @param applicationProperties application-owned settings excluded from interchange export, defensively copied
 */
public record ModelMetadata(String graphName, String producerName, String producerVersion,
                            String sourceDomain, long sourceVersion, String document,
                            Map<String, String> properties, String graphDocument, Map<String, String> graphProperties,
                            Map<String, String> applicationProperties) {
    /** An empty description for applications adding settings to a model without metadata. */
    public static final ModelMetadata EMPTY = new ModelMetadata("", "", "", "", 0, "", Map.of(), "", Map.of());

    /**
     * Creates a portable description without application settings.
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
    public ModelMetadata(String graphName, String producerName, String producerVersion, String sourceDomain,
                         long sourceVersion, String document, Map<String, String> properties,
                         String graphDocument, Map<String, String> graphProperties) {
        this(graphName, producerName, producerVersion, sourceDomain, sourceVersion, document, properties,
                graphDocument, graphProperties, Map.of());
    }

    public ModelMetadata {
        Objects.requireNonNull(graphName, "graphName");
        Objects.requireNonNull(producerName, "producerName");
        Objects.requireNonNull(producerVersion, "producerVersion");
        Objects.requireNonNull(sourceDomain, "sourceDomain");
        Objects.requireNonNull(document, "document");
        Objects.requireNonNull(graphDocument, "graphDocument");
        properties = Map.copyOf(properties);
        graphProperties = Map.copyOf(graphProperties);
        applicationProperties = Map.copyOf(applicationProperties);
    }

    /**
     * Replaces the complete application map while preserving both portable descriptions.
     * @param settings application settings to store in the native artifact
     * @return the updated immutable description
     */
    public ModelMetadata withApplicationProperties(Map<String, String> settings) {
        return new ModelMetadata(graphName, producerName, producerVersion, sourceDomain, sourceVersion,
                document, properties, graphDocument, graphProperties, settings);
    }
}
