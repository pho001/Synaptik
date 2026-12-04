package io.github.pho001.synaptik.extensions.studio;

/** Detached evaluated counts. Publication confirms the complete output file, not individual batches. */
record PredictionProgress(long completedBatches, long batches, long completedExamples, long examples, boolean published) {
    PredictionProgress {
        if (batches <= 0 || completedBatches < 0 || completedBatches > batches
                || examples < 0 || completedExamples < 0 || completedExamples > examples
                || published && (completedBatches != batches || completedExamples != examples))
            throw new IllegalArgumentException("Invalid prediction progress");
    }
}
