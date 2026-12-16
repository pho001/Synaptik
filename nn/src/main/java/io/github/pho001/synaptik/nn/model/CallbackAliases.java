package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.function.Consumer;

/** Enumerates the caller aliases the ordinary Java forward can expose to opaque callbacks. */
final class CallbackAliases {
    private static final int MAX_PARTITIONS = 64;

    private CallbackAliases() {}

    private record Group(List<Integer> dataPorts, List<Tensor> fixedValues) {
        Group() { this(new ArrayList<>(), new ArrayList<>()); }
    }

    static void verify(List<Tensor> distinct, Collection<Tensor> fixed, Consumer<List<Tensor>> check) {
        if (distinct.size() == 1 && fixed.isEmpty()) return;
        var byDescriptor = new LinkedHashMap<TensorDescriptor, Group>();
        for (int i = 0; i < distinct.size(); i++)
            byDescriptor.computeIfAbsent(distinct.get(i).descriptor(), ignored -> new Group()).dataPorts().add(i);
        for (Tensor value : fixed) {
            var group = byDescriptor.get(value.descriptor());
            if (group != null) group.fixedValues().add(value);
        }
        var groups = new ArrayList<Group>();
        int count = 1;
        for (var group : byDescriptor.values()) {
            int data = group.dataPorts().size(), pinned = group.fixedValues().size();
            if (data == 1 && pinned == 0) continue;
            count *= partitions(data, pinned);
            if (count > MAX_PARTITIONS)
                throw new UnsupportedOperationException("Too many caller alias partitions to capture an opaque callback");
            groups.add(group);
        }
        if (!groups.isEmpty()) enumerateGroup(distinct, new ArrayList<>(distinct), groups, 0, false, check);
    }

    private static int partitions(int free, int pinned) {
        // Every subset of the remaining ports can share the first one, before considering
        // any of the other partitions. Use that bound to keep the count table small.
        int lower = 1;
        for (int i = 1; i < free && lower <= MAX_PARTITIONS; i++) lower *= 2;
        if (lower > MAX_PARTITIONS || pinned >= MAX_PARTITIONS) return MAX_PARTITIONS + 1;
        var counts = new int[free + 1];
        Arrays.fill(counts, 1);
        for (int remaining = 1; remaining <= free; remaining++) {
            for (int opened = 0; opened <= free - remaining; opened++) {
                // The next port can join any fixed or already opened group, or start a new one.
                counts[opened] = Math.min(MAX_PARTITIONS + 1,
                        (pinned + opened) * counts[opened] + counts[opened + 1]);
            }
        }
        return counts[0];
    }

    private static void enumerateGroup(List<Tensor> distinct, List<Tensor> arguments, List<Group> groups,
                                       int index, boolean aliased, Consumer<List<Tensor>> check) {
        if (index == groups.size()) {
            if (aliased) check.accept(arguments); // The caller already checked the distinct case.
            return;
        }
        var group = groups.get(index);
        enumeratePort(distinct, arguments, groups, index, 0, new ArrayList<>(group.fixedValues()), aliased, check);
    }

    private static void enumeratePort(List<Tensor> distinct, List<Tensor> arguments, List<Group> groups,
                                      int groupIndex, int offset, ArrayList<Tensor> representatives,
                                      boolean aliased, Consumer<List<Tensor>> check) {
        var group = groups.get(groupIndex);
        if (offset == group.dataPorts().size()) {
            enumerateGroup(distinct, arguments, groups, groupIndex + 1, aliased, check);
            return;
        }
        int port = group.dataPorts().get(offset);
        var fresh = distinct.get(port);
        arguments.set(port, fresh);
        representatives.add(fresh);
        enumeratePort(distinct, arguments, groups, groupIndex, offset + 1, representatives, aliased, check);
        representatives.removeLast();
        for (int i = 0, size = representatives.size(); i < size; i++) {
            arguments.set(port, representatives.get(i));
            enumeratePort(distinct, arguments, groups, groupIndex, offset + 1, representatives, true, check);
        }
    }
}
