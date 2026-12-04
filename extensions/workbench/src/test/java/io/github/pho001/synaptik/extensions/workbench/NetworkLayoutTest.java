package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.List;
import org.eclipse.elk.core.options.CoreOptions;
import org.eclipse.elk.core.options.Direction;
import org.eclipse.elk.core.options.PortSide;
import org.eclipse.elk.graph.util.ElkGraphUtil;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NetworkLayoutTest {
    @Test void routesTheResidualJoinThroughDifferentPortsInBothDirections() {
        var hidden = Model.builder().input(DataType.FLOAT32, 1, 6).linear(6).relu().build();
        var model = Model.builder().input(DataType.FLOAT32, 1, 6).residual("hidden", hidden).build();
        var scope = model.structure().children().getFirst();
        for (var direction : List.of(Direction.RIGHT, Direction.DOWN)) {
            var result = NetworkLayout.compute(scope, direction);
            var edges = result.graph().getContainedEdges();
            assertEquals(4, result.nodes().size());
            assertEquals(4, edges.size());
            var skip = edges.stream().filter(edge -> edge.getLabels().getFirst().getText().startsWith("skip")).findFirst().orElseThrow();
            var add = ElkGraphUtil.getTargetNode(skip);
            var main = edges.stream().filter(edge -> edge != skip && ElkGraphUtil.getTargetNode(edge) == add)
                    .findFirst().orElseThrow();
            assertNotSame(ElkGraphUtil.getTargetPort(skip), ElkGraphUtil.getTargetPort(main));
            assertEquals(direction == Direction.RIGHT ? PortSide.WEST : PortSide.NORTH,
                    ElkGraphUtil.getTargetPort(skip).getProperty(CoreOptions.PORT_SIDE));
            assertTrue(skip.getSections().getFirst().getBendPoints().size() >= 2);
            var input = ElkGraphUtil.getSourceNode(skip);
            var output = result.nodes().get(1).geometry();
            assertTrue(direction == Direction.RIGHT ? input.getX() < output.getX() : input.getY() < output.getY());
        }
    }

    @Test void fansOutOneInputAndJoinsTheBranchesAtAnExplicitMerge() {
        var model = Model.builder().input(DataType.FLOAT32, 1, 6)
                .fork("features").branch("left", branch -> branch.linear(3))
                .branch("right", branch -> branch.linear(3)).concat(1).build();
        var result = NetworkLayout.compute(model.structure().children().getFirst(), Direction.RIGHT);
        var edges = result.graph().getContainedEdges();
        var input = result.nodes().getFirst().geometry();
        var merge = result.nodes().stream().filter(node -> node.kind().equals("Concat")).findFirst().orElseThrow();
        var branches = edges.stream().filter(edge -> ElkGraphUtil.getSourceNode(edge) == input).toList();
        assertEquals(2, branches.size());
        assertSame(ElkGraphUtil.getSourcePort(branches.getFirst()), ElkGraphUtil.getSourcePort(branches.getLast()));
        assertEquals(2, edges.stream().filter(edge -> ElkGraphUtil.getTargetNode(edge) == merge.geometry()).count());
    }
}
