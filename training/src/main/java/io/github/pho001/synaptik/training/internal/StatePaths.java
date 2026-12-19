package io.github.pho001.synaptik.training.internal;

import io.github.pho001.synaptik.training.optimizer.Adam;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import io.github.pho001.synaptik.training.optimizer.Sgd;

import java.util.List;
import java.util.Objects;

/** Canonical paths of generated optimizer, schedule, scaler and accumulation state. */
public final class StatePaths {
    private static final String OPTIMIZER_PREFIX = "optimizer/";
    private static final String GROUPS_ROOT = OPTIMIZER_PREFIX + "groups";
    private static final String TRAINING_PREFIX = "training/";
    private static final String ACCUMULATION_ROOT = TRAINING_PREFIX + "accumulation";
    private static final String LOSS_SCALE_ROOT = TRAINING_PREFIX + "loss_scale";
    private static final String LEARNING_RATE_ROOT = TRAINING_PREFIX + "learning_rate";

    public static final String PENDING = ACCUMULATION_ROOT + "/pending";
    public static final String SCALE = LOSS_SCALE_ROOT + "/scale";
    public static final String FINITE_STEPS = LOSS_SCALE_ROOT + "/finite_steps";
    public static final String RATE_BASE = LEARNING_RATE_ROOT + "/base";
    public static final String RATE_FACTOR = LEARNING_RATE_ROOT + "/factor";
    public static final String MASTER = "master";
    public static final String MOMENTUM = "momentum";
    public static final String FIRST = "first";
    public static final String SECOND = "second";

    private static final List<String> GENERATED_ROOTS = List.of(Algorithm.SGD.root, Algorithm.ADAM.root,
            Algorithm.ADAMW.root, GROUPS_ROOT, ACCUMULATION_ROOT, LOSS_SCALE_ROOT, LEARNING_RATE_ROOT);

    private StatePaths() {}

    public static boolean isGenerated(String name) {
        for (String root : GENERATED_ROOTS) {
            if (name.startsWith(root) && (name.length() == root.length() || name.charAt(root.length()) == '/')) return true;
        }
        return false;
    }

    public static boolean isOptimizerSlot(String name) { return name.startsWith(OPTIMIZER_PREFIX); }

    public static boolean isAccumulationSlot(String name) { return name.startsWith(ACCUMULATION_ROOT + "/"); }

    public static String accumulatedGradient(String parameter) { return ACCUMULATION_ROOT + "/gradients/" + parameter; }

    public static String optimizerRoot(Optimizer optimizer) { return algorithm(optimizer).root; }

    public static String optimizerStep(Optimizer optimizer) { return algorithm(optimizer).step; }

    public static String groupRoot(int index, Optimizer optimizer) {
        return GROUPS_ROOT + "/" + index + "/" + algorithm(optimizer).slug;
    }

    public static String optimizerSlot(String root, String slot, String parameter) {
        return root + "/" + slot + "/" + parameter;
    }

    private static Algorithm algorithm(Optimizer optimizer) {
        return switch (Objects.requireNonNull(optimizer, "optimizer")) {
            case Sgd ignored -> Algorithm.SGD;
            case Adam ignored -> Algorithm.ADAM;
            case AdamW ignored -> Algorithm.ADAMW;
        };
    }

    private enum Algorithm {
        SGD("sgd"), ADAM("adam"), ADAMW("adamw");

        private final String slug;
        private final String root;
        private final String step;

        Algorithm(String slug) {
            this.slug = slug;
            root = OPTIMIZER_PREFIX + slug;
            step = root + "/step";
        }
    }
}
