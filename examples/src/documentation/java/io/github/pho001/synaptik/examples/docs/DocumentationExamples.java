package io.github.pho001.synaptik.examples.docs;

/** Runs the shared topic examples; individual API fragments are regions, not separate programs. */
public final class DocumentationExamples {
    private DocumentationExamples() {}

    /**
     * Executes all topics, or only the named topics while editing their shared fragments.
     * @param args optional topic ids: start, frontend, nn, graph, backends, training, data, extensions;
     *             focused NN ids: nn-activations, nn-reductions, nn-branches, nn-fluent
     * @throws Exception if a selected example fails or an unknown topic is requested
     */
    public static void main(String[] args) throws Exception {
        String[] topics = args.length == 0
                ? new String[]{"start", "frontend", "nn", "graph", "backends", "training", "data", "extensions"} : args;
        for (String topic : topics) {
            switch (topic) {
                case "start" -> GettingStartedExamples.verify();
                case "frontend" -> FrontendExamples.verify();
                case "nn" -> {
                    NeuralExamples.verify();
                    ActivationShapeExamples.verify();
                    ReductionSelectionExamples.verify();
                    BranchCompositionExamples.verify();
                    FluentLayerExamples.verify();
                }
                case "nn-activations" -> ActivationShapeExamples.verify();
                case "nn-reductions" -> ReductionSelectionExamples.verify();
                case "nn-branches" -> BranchCompositionExamples.verify();
                case "nn-fluent" -> FluentLayerExamples.verify();
                case "graph" -> GraphExamples.verify();
                case "backends" -> BackendExamples.verify();
                case "training" -> TrainingExamples.verify();
                case "data" -> DataPersistenceExamples.verify();
                case "extensions" -> ExtensionExamples.verify();
                default -> throw new IllegalArgumentException("Unknown documentation topic: " + topic);
            }
            System.out.println("Verified documentation topic: " + topic);
        }
    }
}
