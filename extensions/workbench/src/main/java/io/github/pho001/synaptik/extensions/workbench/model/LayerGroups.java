package io.github.pho001.synaptik.extensions.workbench.model;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** Presentation groups over stable layer IDs. Contracting a group must leave the diagram acyclic. */
final class LayerGroups {
    private LayerGroups() {}

    static boolean validName(String name) {
        return !name.isBlank() && name.length() <= 100 && name.codePoints().noneMatch(Character::isISOControl);
    }

    /** Reconcile saved presentation data with the current view. An insertion on an internal wire joins the group. */
    static Map<String, Set<String>> reconcile(Map<String, Set<String>> groups, Map<String, Set<String>> edges,
                                               Set<String> previous) {
        if (groups.isEmpty()) return groups;
        var updated = new LinkedHashMap<String, Set<String>>();
        groups.forEach((name, ids) -> {
            var members = new HashSet<>(ids);
            members.retainAll(edges.keySet());
            if (members.size() < 2) return;
            if (!previous.isEmpty()) {
                for (var from : ids) for (var to : edges.getOrDefault(from, Set.of()))
                    if (!previous.contains(to) && edges.get(to).stream().anyMatch(ids::contains)) members.add(to);
            }
            updated.put(name, Set.copyOf(members));
        });
        return check(updated, edges, null);
    }

    /** Contract nested groups first so a cycle through another group also blocks the command. */
    static Map<String, Set<String>> check(Map<String, Set<String>> groups, Map<String, Set<String>> edges, String edited) {
        var diagram = new HashMap<>(edges);
        var owner = new HashMap<String, String>();
        var levels = new HashMap<String, Integer>();
        var groupNames = new HashMap<String, String>();
        var accepted = new LinkedHashMap<>(groups);
        var order = new ArrayList<>(groups.keySet()).reversed();
        for (var name : order.stream().sorted(Comparator.comparingInt(key -> groups.get(key).size())).toList()) {
            var members = groups.get(name);
            var blocks = new HashSet<String>();
            int depth = 1;
            for (var id : members) {
                var block = owner.getOrDefault(id, id);
                blocks.add(block);
                depth = Math.max(depth, 1 + levels.getOrDefault(block, 0));
            }
            try {
                if (!validName(name) || members.size() < 2 || !edges.keySet().containsAll(members))
                    throw new IllegalArgumentException("Select at least two layers in this view and enter a group name.");
                if (depth > 24) throw new IllegalArgumentException("Groups can be nested up to 24 levels.");
                for (var id : owner.keySet()) if (blocks.contains(owner.get(id)) && !members.contains(id))
                    throw new IllegalArgumentException("Select the entire nested group before moving it.");
                var path = blockingPath(blocks, diagram);
                if (!path.isEmpty()) throw new Cycle(path, edges, owner, groupNames);
                if (name.equals(edited)) requireConnected(blocks, diagram);
            } catch (IllegalArgumentException invalid) {
                if (edited != null) throw invalid;
                accepted.remove(name);
                continue; // An invalid layout must never prevent opening the model.
            }
            var key = blocks.iterator().next();
            var out = new HashSet<String>();
            for (var block : blocks) out.addAll(diagram.remove(block));
            out.removeAll(blocks);
            diagram.replaceAll((from, targets) -> {
                if (java.util.Collections.disjoint(targets, blocks)) return targets;
                var next = new HashSet<>(targets);
                next.removeAll(blocks);
                next.add(key);
                return next;
            });
            diagram.put(key, out);
            levels.put(key, depth);
            for (var id : members) owner.put(id, key);
            groupNames.put(key, name);
        }
        return accepted;
    }

    private static void requireConnected(Set<String> members, Map<String, Set<String>> edges) {
        var neighbors = new HashMap<String, Set<String>>();
        for (var id : members) neighbors.put(id, new HashSet<>());
        for (var id : members) for (var to : edges.get(id)) if (members.contains(to)) {
            neighbors.get(id).add(to);
            neighbors.get(to).add(id);
        }
        var queue = new ArrayDeque<String>();
        queue.add(members.iterator().next());
        while (!queue.isEmpty()) {
            var adjacent = neighbors.remove(queue.pop());
            if (adjacent != null) queue.addAll(adjacent);
        }
        if (!neighbors.isEmpty()) throw new IllegalArgumentException("No connection between the selected layers.");
    }

    static final class Cycle extends IllegalArgumentException {
        private static final long serialVersionUID = 1L;
        final transient Set<String> layers = new LinkedHashSet<>();
        final transient List<String> path;
        final transient Map<String, String> groups;

        Cycle(List<String> path, Map<String, Set<String>> edges, Map<String, String> owner, Map<String, String> groups) {
            super("A wire leaves the group and enters it again.");
            this.path = path;
            this.groups = groups;
            // Expand each contracted edge back to its real endpoints for highlighting.
            for (var from : edges.keySet()) {
                var block = owner.getOrDefault(from, from);
                int i = path.indexOf(block);
                if (i < 0 || i + 1 == path.size()) continue;
                for (var to : edges.get(from)) if (owner.getOrDefault(to, to).equals(path.get(i + 1))) {
                    layers.add(from);
                    layers.add(to);
                }
            }
        }

        String describe(java.util.function.Function<String, String> layer) {
            return getMessage() + " " + path.stream().map(id -> groups.containsKey(id)
                    ? "Group " + groups.get(id) : layer.apply(id)).collect(java.util.stream.Collectors.joining(" → "));
        }
    }

    private static List<String> blockingPath(Set<String> members, Map<String, Set<String>> edges) {
        var before = new HashMap<String, String>();
        var pending = new ArrayDeque<>(members);
        while (!pending.isEmpty()) {
            var from = pending.remove();
            for (var to : edges.get(from)) {
                if (members.contains(to)) {
                    if (members.contains(from)) continue;
                    var path = new ArrayList<String>();
                    path.add(to);
                    for (String id = from; id != null; id = before.get(id)) path.add(id);
                    return path.reversed();
                }
                if (before.putIfAbsent(to, from) == null) pending.add(to);
            }
        }
        return List.of();
    }
}
