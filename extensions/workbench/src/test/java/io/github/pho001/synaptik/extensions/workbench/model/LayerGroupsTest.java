package io.github.pho001.synaptik.extensions.workbench.model;

import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class LayerGroupsTest {
    @Test void rejectsCyclesIncludingPathsThroughAnotherGroupAndDisconnectedSelections() {
        var path = Map.of("a", Set.of("b", "c"), "b", Set.of("c"), "c", Set.<String>of(), "d", Set.<String>of());
        var cycle = assertThrows(LayerGroups.Cycle.class, () -> LayerGroups.check(Map.of("outer", Set.of("a", "c")), path, "outer"));
        assertEquals(List.of("a", "b", "c"), cycle.path);
        assertThrows(IllegalArgumentException.class, () -> LayerGroups.check(Map.of("g", Set.of("a", "d")), path, "g"));
        var crossed = Map.of("a", Set.of("c", "d"), "b", Set.of("c", "d"), "c", Set.<String>of(), "d", Set.<String>of());
        var groups = new java.util.LinkedHashMap<String, Set<String>>();
        groups.put("left", Set.of("a", "c"));
        groups.put("right", Set.of("b", "d"));
        var crossedCycle = assertThrows(LayerGroups.Cycle.class, () -> LayerGroups.check(groups, crossed, "right"));
        assertTrue(crossedCycle.describe(id -> id).endsWith("a → Group right → c"));
        assertEquals(Set.of("a", "b", "c", "d"), crossedCycle.layers);
    }

    @Test void removingOuterMembersKeepsBothGroupNamesInOrderAfterTwoReopens() {
        var groups = new java.util.LinkedHashMap<String, Set<String>>();
        groups.put("Head", Set.of("use/a", "use/b", "use/c", "use/d"));
        groups.put("Tail", Set.of("use/c", "use/d"));
        var edges = Map.of("use/c", Set.of("use/d"), "use/d", Set.<String>of());
        var retained = LayerGroups.reconcile(groups, edges, groups.get("Head"));
        for (int i = 0; i < 2; i++) {
            var metadata = new HashMap<String, String>();
            new ModelLayout(org.eclipse.elk.core.options.Direction.DOWN, Map.of(), retained).write(metadata);
            retained = ModelLayout.read(metadata).groups();
            assertEquals(List.of("Head", "Tail"), List.copyOf(retained.keySet()));
            assertEquals(groups.get("Tail"), retained.get("Head"));
            assertEquals(groups.get("Tail"), retained.get("Tail"));
        }
    }

    @Test void boundsNestedGroupsAndIgnoresInvalidLayoutWithoutLosingValidGroups() {
        var groups = new HashMap<String, Set<String>>();
        var edges = new HashMap<String, Set<String>>();
        var members = new HashSet<String>();
        edges.put("0", Set.of());
        members.add("0");
        for (int i = 1; i <= 25; i++) {
            edges.put("" + i, Set.of("" + (i - 1)));
            members.add("" + i);
            groups.put("group " + i, Set.copyOf(members));
        }
        assertThrows(IllegalArgumentException.class, () -> LayerGroups.check(groups, edges, "group 25"));
        groups.remove("group 25");
        assertEquals(groups, LayerGroups.check(groups, edges, "group 24"));
        var layout = ModelLayout.read(Map.of("workbench.group/000001/known", "use/a use/b", "workbench.group/000001/bad", "use/a use/z",
                "workbench.group/000001/malformed", "  ", "workbench.position/use/a", "-1 nonsense"));
        assertTrue(layout.positions().isEmpty());
        assertEquals(Map.of("known", Set.of("use/a", "use/b")), LayerGroups.reconcile(layout.groups(),
                Map.of("use/a", Set.of("use/b"), "use/b", Set.of()), Set.of()));
    }
}
