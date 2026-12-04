package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.data.Dataset;
import io.github.pho001.synaptik.data.SampleContext;
import io.github.pho001.synaptik.data.sampling.BatchSampler;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CancellationException;

/**
 * Owner-thread-only, addressed sample source with optional bounded CPU prefetch. The dataset is
 * borrowed, not closed. Only immutable sample plans cross to the worker; callbacks must not use a
 * Native runtime or retain borrowed resources. Closing joins callbacks, so callbacks that ignore
 * interruption can delay close, restore and epoch changes.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public final class LazyBatchSource implements BatchSource {
    private static final String KIND = "synaptik.lazy-samples.v1.splitmix64.v1.samplecontext.v1";
    private static final int PAYLOAD_VERSION = 1;
    private final List<TensorDescriptor> descriptors;
    private final String identity;
    private final Pending[] pending;
    private final Materializer materializer;
    private final boolean asynchronous;
    private BatchSampler sampler;
    private Worker worker;
    private TrainingBatch current;
    private boolean closed;

    LazyBatchSource(Dataset<? extends List<HostValue>> dataset, List<TensorDescriptor> samples,
                    List<TensorDescriptor> descriptors, String identity, BatchSampler sampler, int ahead) {
        this.descriptors = descriptors;
        this.identity = identity;
        this.sampler = sampler;
        asynchronous = ahead > 0;
        pending = new Pending[(int) Math.min((long) ahead + 1, sampler.batchesPerEpoch())];
        materializer = new Materializer(dataset, samples, descriptors, sampler.batchSize());
    }

    /**
     * Returns ordered logical transient input declarations; a source representative does not vary with its cursor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the immutable ordered transient ABI declarations
     */
    @Override public List<TensorDescriptor> inputDescriptors() { ensureOpen(); return descriptors; }
    /**
     * Returns the fixed declared batch count for one epoch, independent of the current cursor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the declared fixed batch count for one epoch
     */
    @Override public long batchesPerEpoch() { ensureOpen(); return sampler.batchesPerEpoch(); }
    /**
     * Returns the fixed declared consumed-example count per epoch after the configured tail policy.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the declared example count after the tail policy is applied
     */
    @Override public long examplesPerEpoch() { ensureOpen(); return sampler.examplesPerEpoch(); }

    /**
     * Returns the same unacknowledged batch on repeated calls, or null at the declared epoch end; it never commits source progress.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the unacknowledged current batch, or null at exact epoch exhaustion
     * @throws java.io.IOException if the current batch cannot be read, decoded or validated
     */
    @Override public TrainingBatch peek() throws IOException {
        ensureOpen();
        if (sampler.position() == sampler.batchesPerEpoch()) return null;
        if (current != null) return current;
        // One snapshot per planning pass. Neither the loader nor its worker sees the mutable sampler.
        var state = sampler.snapshot();
        if (asynchronous && worker == null) worker = new Worker(materializer, pending.length);
        long end = Math.min(sampler.batchesPerEpoch(), state.position() + pending.length);
        for (long position = state.position(); position < end; position++) {
            int slot = slot(position);
            if (pending[slot] != null) continue;
            int[] indices = new int[sampler.batchSize()];
            for (int offset = 0; offset < indices.length; offset++) {
                indices[offset] = sampler.sampleIndex(position, offset);
            }
            var task = new Pending(new LoadPlan(state.seed(), state.epoch(), indices));
            pending[slot] = task;
            if (asynchronous) worker.submit(task);
            else task.load(materializer, null);
        }
        current = pending[slot(state.position())].await();
        return current;
    }

    /**
     * No loader, allocation, lock, wait or scheduler operation occurs on a valid acknowledgement.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     */
    @Override public void advance() {
        ensureOpen();
        if (current == null) throw new IllegalStateException("advance requires a successful current peek");
        // The idle worker may still hold its last task locally; release the acknowledged payload.
        int slot = slot(sampler.position());
        pending[slot].value = null;
        pending[slot] = null;
        sampler.advance();
        current = null;
    }

    /**
     * Starts the next epoch only after exhaustion, resetting epoch-local position with deterministic sampler progression.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     */
    @Override public void nextEpoch() {
        ensureOpen();
        if (sampler.position() != sampler.batchesPerEpoch()) {
            throw new IllegalStateException("Current epoch is not exhausted");
        }
        var state = sampler.snapshot();
        var candidate = candidate(new BatchSampler.State(state.seed(), state.shuffled(),
                Math.incrementExact(state.epoch()), 0));
        discardGeneration();
        sampler = candidate;
    }

    /**
     * Returns detached coherent progress/statistics or explicitly downloaded state as declared; device-state snapshots are cold transfers.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the provider/version, identity, consumed epoch/position and defensive-copy opaque cursor payload
     */
    @Override public BatchSourceState snapshot() {
        ensureOpen();
        var state = sampler.snapshot();
        byte[] payload = ByteBuffer.allocate(13).putInt(PAYLOAD_VERSION).putLong(state.seed())
                .put((byte) (state.shuffled() ? 1 : 0)).array();
        return new BatchSourceState(KIND, identity, state.epoch(), state.position(), payload);
    }

    /**
     * Preflights the complete opaque provider state without mutation; custom resumable composite children must implement this meaningfully.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @param state complete provider/version, content identity, consumed epoch/position and opaque payload to validate or restore
     */
    @Override public void validateRestore(BatchSourceState state) { candidate(state); }

    /**
     * Validates and restores a complete exact-schema replacement or matching source/profile recipe; no implicit retuning occurs.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @param state complete provider/version, content identity, consumed epoch/position and opaque payload to validate or restore
     */
    @Override public void restore(BatchSourceState state) {
        var candidate = candidate(state);
        discardGeneration();
        sampler = candidate;
    }

    private BatchSampler candidate(BatchSourceState state) {
        ensureOpen();
        Objects.requireNonNull(state, "state");
        if (!KIND.equals(state.kind()) || !identity.equals(state.identity())) {
            throw new IllegalArgumentException("Source provider, dataset or batching plan differs");
        }
        byte[] payload = state.payload();
        if (payload.length != 13) throw new IllegalArgumentException("Invalid lazy source state size");
        var input = ByteBuffer.wrap(payload);
        if (input.getInt() != PAYLOAD_VERSION) throw new IllegalArgumentException("Unsupported lazy source version");
        long seed = input.getLong();
        int shuffled = input.get() & 0xff;
        if (shuffled > 1) throw new IllegalArgumentException("Noncanonical shuffle flag");
        // Validate and allocate the complete replacement before touching the live queue or cache.
        return candidate(new BatchSampler.State(seed, shuffled == 1, state.epoch(), state.position()));
    }

    private BatchSampler candidate(BatchSampler.State state) {
        // Ordered construction avoids building an unused epoch-zero permutation on restoration.
        var result = new BatchSampler(sampler.sampleCount(), sampler.batchSize(), sampler.lastBatch(), 0, false);
        result.restore(state);
        return result;
    }

    /**
     * Cancels and joins CPU preparation and releases cached batches idempotently; callbacks can delay the join and the dataset remains borrowed.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     */
    @Override public void close() {
        if (closed) return;
        closed = true;
        discardGeneration();
        materializer.release();
        sampler = null;
    }

    private void discardGeneration() {
        // A Worker is a generation token: none of its tasks can survive this join into a new queue.
        if (worker != null) {
            worker.stopAndJoin();
            worker = null;
        }
        Arrays.fill(pending, null);
        current = null;
        materializer.clear();
    }

    private int slot(long position) { return (int) (position % pending.length); }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("Batch source is closed");
    }

    /** The privately owned index array is never exposed or mutated after construction. */
    private record LoadPlan(long seed, long epoch, int[] indices) {}

    private static final class Pending {
        private final LoadPlan plan;
        private TrainingBatch value;
        private Throwable failure;
        private boolean done;

        private Pending(LoadPlan plan) { this.plan = plan; }

        private void load(Materializer materializer, Worker worker) {
            TrainingBatch loaded = null;
            Throwable failed = null;
            try {
                loaded = materializer.load(plan, worker);
            } catch (Throwable error) {
                failed = error;
            }
            synchronized (this) {
                value = loaded;
                failure = failed;
                done = true;
                notifyAll();
            }
        }

        private synchronized TrainingBatch await() throws IOException {
            while (!done) {
                try {
                    wait();
                } catch (InterruptedException interrupted) {
                    Thread.currentThread().interrupt();
                    var error = new InterruptedIOException("Interrupted while awaiting a lazy batch");
                    error.initCause(interrupted);
                    throw error;
                }
            }
            if (failure instanceof IOException error) throw error;
            if (failure instanceof RuntimeException error) throw error;
            if (failure instanceof Error error) throw error;
            if (failure != null) throw new IOException("Lazy sample callback failed", failure);
            return value;
        }
    }

    /** One bounded queue and one non-daemon CPU worker, created only by the first asynchronous peek. */
    private static final class Worker implements Runnable {
        private final Materializer materializer;
        private final ArrayBlockingQueue<Pending> queue;
        private final Thread thread;
        private volatile boolean stopped;

        private Worker(Materializer materializer, int capacity) {
            this.materializer = materializer;
            queue = new ArrayBlockingQueue<>(capacity);
            thread = new Thread(this, "synaptik-data-prefetch");
            thread.setDaemon(false);
            thread.start();
        }

        private void submit(Pending task) { queue.add(task); }

        /**
         * Executes synchronously using detached host values, or enters the once-only runner owner loop, according to the overload.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         */
        @Override public void run() {
            try {
                while (!stopped) {
                    Pending task;
                    try {
                        task = queue.take();
                    } catch (InterruptedException interrupted) {
                        continue;
                    }
                    if (!stopped) task.load(materializer, this);
                }
            } finally {
                materializer.clear();
            }
        }

        private void stopAndJoin() {
            stopped = true;
            thread.interrupt();
            boolean interrupted = false;
            for (;;) {
                try {
                    thread.join();
                    break;
                } catch (InterruptedException retry) {
                    interrupted = true;
                }
            }
            queue.clear();
            if (interrupted) Thread.currentThread().interrupt();
        }
    }

    /** Serial collation scratch is reused only after the previous worker generation has joined. */
    private static final class Materializer {
        private Dataset<? extends List<HostValue>> dataset;
        private final List<TensorDescriptor> samples;
        private final List<TensorDescriptor> descriptors;
        private final HostValue[] scratch;
        private final List<HostValue> column;

        private Materializer(Dataset<? extends List<HostValue>> dataset, List<TensorDescriptor> samples,
                             List<TensorDescriptor> descriptors, int batchSize) {
            this.dataset = dataset;
            this.samples = samples;
            this.descriptors = descriptors;
            scratch = new HostValue[batchSize];
            column = Arrays.asList(scratch);
        }

        private TrainingBatch load(LoadPlan plan, Worker worker) throws IOException {
            var rows = new ArrayList<List<HostValue>>(scratch.length);
            try {
                for (int index : plan.indices()) {
                    checkActive(worker);
                    var row = List.copyOf(dataset.get(index, new SampleContext(plan.seed(), plan.epoch(), index)));
                    if (row.size() != samples.size()) {
                        throw new IllegalArgumentException("Sample input count differs at " + index);
                    }
                    for (int slot = 0; slot < samples.size(); slot++) {
                        if (!samples.get(slot).equals(row.get(slot).descriptor())) {
                            throw new IllegalArgumentException("Sample descriptor differs at row " + index + ", input " + slot);
                        }
                    }
                    rows.add(row);
                }
                checkActive(worker);
                var values = new ArrayList<HostValue>(descriptors.size());
                for (int slot = 0; slot < descriptors.size(); slot++) {
                    for (int offset = 0; offset < scratch.length; offset++) scratch[offset] = rows.get(offset).get(slot);
                    values.add(HostValue.stack(descriptors.get(slot), column));
                }
                return new TrainingBatch(values, scratch.length);
            } finally {
                clear();
            }
        }

        private static void checkActive(Worker worker) {
            if (worker != null && worker.stopped) throw new CancellationException("Discarded lazy batch generation");
        }

        private void clear() { Arrays.fill(scratch, null); }
        private void release() { clear(); dataset = null; }
    }
}
