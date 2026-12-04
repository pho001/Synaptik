package io.github.pho001.synaptik.extensions.studio;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.LinkedHashMap;
import java.util.PriorityQueue;
import java.util.Set;
import org.jline.utils.AttributedString;
import org.jline.utils.AttributedStringBuilder;

/** Cell-native NN/IR layout. Boxes own their cells; routing can never overwrite metadata. */
final class MermaidCanvas {
    record Box(int x, int y, int width, int height) {
        int right() { return x + width - 1; }
        int bottom() { return y + height - 1; }
        int centerX() { return x + width / 2; }
        int centerY() { return y + height / 2; }
    }
    private record Visit(int cell, int cost, int estimate) {}
    private record SourcePort(int node, int output, boolean feedback) {}
    private static final class Unroutable extends IllegalArgumentException {
        private static final long serialVersionUID = 1L;
        Unroutable(String message) { super(message); }
    }
    static final char CROSSING = '⌒', JUNCTION = '●';
    static final String LEGEND = "⌒ no join   ● branch   tint = selected links";
    private static final int N = 1, E = 2, S = 4, W = 8;
    private static final int[] DX = {0, 1, 0, -1}, DY = {-1, 0, 1, 0};
    private static final int[] BIT = {N, E, S, W};
    private final MermaidDiagram diagram;
    private final List<Box> boxes;
    private final List<MermaidCard> cards;
    private final List<String> lines;
    private final int[][] owners;
    private final List<int[]> edgeCells;
    private final boolean[][] highlighted;
    private int highlightedNode = Integer.MIN_VALUE;
    private Set<Integer> highlightedGroup = Set.of();

    private MermaidCanvas(MermaidDiagram diagram, List<Box> boxes, List<String> lines, int[][] owners, List<int[]> edgeCells) {
        this.diagram = diagram;
        this.boxes = List.copyOf(boxes);
        this.cards = java.util.stream.IntStream.range(0, diagram.nodes().size())
                .mapToObj(i -> MermaidCard.of(i, diagram.nodes().get(i))).toList();
        this.lines = List.copyOf(lines);
        this.owners = owners;
        this.edgeCells = List.copyOf(edgeCells);
        this.highlighted = new boolean[owners.length][owners.length == 0 ? 0 : owners[0].length];
    }

    static MermaidCanvas layout(MermaidDiagram diagram, boolean horizontal) {
        Unroutable last = null;
        // Leave room for independent arrow approaches and a shared branch lane before compaction.
        for (int clearance : new int[]{7, 13}) {
            try { return new Builder(diagram, horizontal, clearance).build(); }
            catch (Unroutable failure) { last = failure; }
        }
        throw last;
    }
    List<String> lines() { return lines; }
    int height() { return lines.size(); }
    int width() { return owners.length == 0 ? 0 : owners[0].length; }
    Box box(int node) { return boxes.get(node); }

    int neighbor(int selected, TuiConsole.Kind direction) {
        if (boxes.isEmpty()) return selected;
        var origin = box(selected);
        long best = Long.MAX_VALUE;
        int next = selected;
        for (int i = 0; i < boxes.size(); i++) {
            var candidate = box(i);
            long dx = candidate.centerX() - origin.centerX(), dy = candidate.centerY() - origin.centerY();
            long forward = switch (direction) { case LEFT -> -dx; case RIGHT -> dx; case UP -> -dy; default -> dy; };
            long sideways = direction == TuiConsole.Kind.UP || direction == TuiConsole.Kind.DOWN ? dx : dy;
            long score = forward * forward + 4 * sideways * sideways;
            if (forward > 0 && score < best) { best = score; next = i; }
        }
        return next;
    }

    /** Theme is resolved at paint time, so F7 never requires another layout. */
    AttributedString line(int row, int selected) {
        return line(row, selected, Set.of());
    }

    AttributedString line(int row, int selected, Set<Integer> group) {
        highlight(selected, group);
        var result = new AttributedStringBuilder();
        String text = lines.get(row);
        for (int x = 0; x < text.length(); x++) {
            int node = owners[row][x];
            char glyph = text.charAt(x);
            TuiTheme.Role role = TuiTheme.Role.MUTED;
            if (node >= 0) {
                Box box = boxes.get(node);
                boolean border = x == box.x() || x == box.right() || row == box.y() || row == box.bottom()
                        || !cards.get(node).body().isEmpty() && row == box.y() + 2;
                if (row == box.y() + 1 && !border) {
                    result.style(TuiTheme.graphHeader(cards.get(node).kind())).append(glyph);
                    continue;
                }
                boolean marked = node == selected || group.contains(node);
                role = border ? marked ? TuiTheme.Role.ACCENT : TuiTheme.Role.BORDER : TuiTheme.Role.TEXT;
                if (border && marked) glyph = heavy(glyph);
            } else if (highlighted[row][x]) role = TuiTheme.Role.ACCENT;
            result.style(TuiTheme.style(role)).append(glyph);
        }
        return result.toAttributedString();
    }

    private void highlight(int selected, Set<Integer> group) {
        if (selected == highlightedNode && group.equals(highlightedGroup)) return;
        highlightedNode = selected;
        highlightedGroup = group;
        for (var row : highlighted) Arrays.fill(row, false);
        int columns = highlighted.length == 0 ? 0 : highlighted[0].length;
        for (int index = 0; index < diagram.edges().size(); index++) {
            var edge = diagram.edges().get(index);
            boolean marked = group.isEmpty() ? edge.from() == selected || edge.to() == selected
                    : group.contains(edge.from()) && group.contains(edge.to());
            if (marked)
                for (int cell : edgeCells.get(index)) highlighted[cell / columns][cell % columns] = true;
        }
    }

    private static char heavy(char c) {
        return switch (c) {
            case '╭', '┌' -> '┏'; case '╮', '┐' -> '┓'; case '╰', '└' -> '┗'; case '╯', '┘' -> '┛';
            case '─' -> '━'; case '│' -> '┃'; case '├' -> '┣'; case '┤' -> '┫';
            case '┬' -> '┳'; case '┴' -> '┻'; case '┼' -> '╋'; case '◇' -> '◆'; default -> c;
        };
    }

    private static char stroke(int mask) {
        return switch (mask) {
            case N, S, N | S -> '│'; case E, W, E | W -> '─';
            case E | S -> '╭'; case S | W -> '╮'; case N | E -> '╰'; case N | W -> '╯';
            case N | E | S -> '├'; case N | S | W -> '┤'; case E | S | W -> '┬';
            case N | E | W -> '┴'; default -> '┼';
        };
    }

    private static final class Builder {
        final MermaidDiagram diagram;
        final boolean horizontal;
        final int clearance;
        final List<Box> boxes = new ArrayList<>();
        final List<MermaidCard> cards;
        final List<String> edgeLabels;
        final List<List<Integer>> routes;
        final int[] sourceSlots, targetSlots, sourceCounts, targetCounts, sourceGroups;
        int width, height;
        int[] owner, edgeOwner, horizontalGroups, verticalGroups, masks, costs, previous, seen, sourcePorts, targetPorts;
        char[] arrows;
        boolean[] crossing;
        int generation;
        long work;

        Builder(MermaidDiagram diagram, boolean horizontal, int clearance) {
            this.diagram = diagram; this.horizontal = horizontal; this.clearance = clearance;
            cards = java.util.stream.IntStream.range(0, diagram.nodes().size())
                    .mapToObj(i -> MermaidCard.of(i, diagram.nodes().get(i))).toList();
            edgeLabels = diagram.edges().stream().map(edge -> MermaidCard.edgeLabel(diagram, edge)).toList();
            routes = new ArrayList<>(java.util.Collections.nCopies(diagram.edges().size(), List.of()));
            sourceSlots = new int[diagram.edges().size()]; targetSlots = new int[sourceSlots.length];
            sourceGroups = new int[sourceSlots.length];
            sourceCounts = new int[2 * diagram.nodes().size()]; targetCounts = new int[sourceCounts.length];
            var ports = new LinkedHashMap<SourcePort, Integer>();
            for (int index = 0; index < diagram.edges().size(); index++) {
                var edge = diagram.edges().get(index);
                var port = new SourcePort(edge.from(), edge.outputPort(), edge.feedback());
                Integer first = ports.putIfAbsent(port, index);
                sourceGroups[index] = first == null ? index : first;
                sourceSlots[index] = first == null ? sourceCounts[2 * edge.from() + (edge.feedback() ? 1 : 0)]++ : sourceSlots[first];
                targetSlots[index] = targetCounts[2 * edge.to() + (edge.feedback() ? 1 : 0)]++;
            }
        }

        MermaidCanvas build() {
            if (diagram.nodes().isEmpty()) return new MermaidCanvas(diagram, List.of(), List.of(), new int[0][], List.of());
            place();
            int cells = Math.multiplyExact(width, height);
            if (width > 8192 || cells > 2_000_000)
                throw new IllegalArgumentException("Unicode canvas exceeds its display budget; choose a smaller scope or TD direction. No dependencies were omitted.");
            owner = new int[cells]; edgeOwner = new int[cells];
            Arrays.fill(owner, -1); Arrays.fill(edgeOwner, -1);
            horizontalGroups = new int[cells]; verticalGroups = new int[cells];
            Arrays.fill(horizontalGroups, -1); Arrays.fill(verticalGroups, -1);
            masks = new int[cells]; arrows = new char[cells]; crossing = new boolean[cells];
            costs = new int[cells * 4]; previous = new int[cells * 4]; seen = new int[cells * 4];
            for (int i = 0; i < boxes.size(); i++) {
                Box b = boxes.get(i);
                for (int y = b.y(); y <= b.bottom(); y++)
                    Arrays.fill(owner, y * width + b.x(), y * width + b.right() + 1, i);
                for (int x = b.x() + 1; x < b.right(); x++) {
                    masks[b.y() * width + x] = E | W;
                    masks[b.bottom() * width + x] = E | W;
                }
                for (int y = b.y() + 1; y < b.bottom(); y++) {
                    masks[y * width + b.x()] = N | S;
                    masks[y * width + b.right()] = N | S;
                }
                masks[b.y() * width + b.x()] = E | S;
                masks[b.y() * width + b.right()] = S | W;
                masks[b.bottom() * width + b.x()] = N | E;
                masks[b.bottom() * width + b.right()] = N | W;
                if (!cards.get(i).body().isEmpty()) {
                    for (int x = b.x() + 1; x < b.right(); x++) masks[(b.y() + 2) * width + x] = E | W;
                    masks[(b.y() + 2) * width + b.x()] |= E;
                    masks[(b.y() + 2) * width + b.right()] |= W;
                }
            }
            sourcePorts = new int[cells]; targetPorts = new int[cells];
            Arrays.fill(sourcePorts, -1); Arrays.fill(targetPorts, -1);
            for (int e = 0; e < diagram.edges().size(); e++) {
                var edge = diagram.edges().get(e);
                sourcePorts[source(e) + delta(sourceDirection(e))] = sourceGroups[e];
                targetPorts[target(e) - delta(targetDirection(e))] = e;
                int approach = target(e) - 2 * delta(targetDirection(e));
                if (approach >= 0 && owner[approach] < 0) targetPorts[approach] = e;
            }
            // Short forward dependencies get the direct lanes before feedback and skip edges.
            var order = new ArrayList<Integer>();
            for (int e = 0; e < diagram.edges().size(); e++) order.add(e);
            order.sort(Comparator.comparingInt(this::distance).thenComparingInt(Integer::intValue));
            for (int e : order) route(e);
            return finish();
        }

        private void place() {
            int n = diagram.nodes().size();
            int[] incoming = new int[n], rank = new int[n];
            boolean[] done = new boolean[n];
            for (var e : diagram.edges()) if (e.from() != e.to() && !e.feedback()) incoming[e.to()]++;
            for (int step = 0; step < n; step++) {
                int next = -1;
                for (int i = 0; i < n; i++)
                    if (!done[i] && (next < 0 || incoming[i] < incoming[next])) next = i;
                done[next] = true;
                for (var e : diagram.edges()) if (e.from() == next && !done[e.to()] && !e.feedback()) {
                    incoming[e.to()]--;
                    rank[e.to()] = Math.max(rank[e.to()], rank[next] + 1);
                }
            }
            int ranks = Arrays.stream(rank).max().orElse(0) + 1;
            int[] extent = new int[ranks], count = new int[ranks], members = new int[ranks], crossSizes = new int[ranks];
            for (int i = 0; i < n; i++) members[rank[i]]++;
            int[] fanout = new int[n], fanin = new int[n];
            for (var edge : diagram.edges()) { fanout[edge.from()]++; fanin[edge.to()]++; }
            boolean chain = Arrays.stream(members).allMatch(size -> size == 1)
                    && Arrays.stream(fanout).allMatch(size -> size <= 1)
                    && Arrays.stream(fanin).allMatch(size -> size <= 1)
                    && diagram.edges().size() == n - 1;
            int margin = Math.max(3, Math.min(32, diagram.edges().size() + 2));
            for (int i = 0; i < n; i++) {
                extent[rank[i]] = Math.max(extent[rank[i]], horizontal ? boxWidth(i) : boxHeight(i));
                crossSizes[rank[i]] += (horizontal ? boxHeight(i) : boxWidth(i)) + 2;
            }
            int crossExtent = Arrays.stream(crossSizes).max().orElse(2) - 2;
            for (int r = 0; r < ranks; r++) count[r] = (crossExtent - (crossSizes[r] - 2)) / 2;
            int[] gaps = new int[ranks];
            Arrays.fill(gaps, chain ? 1 : clearance);
            if (horizontal) for (int e = 0; e < edgeLabels.size(); e++)
                if (!edgeLabels.get(e).isEmpty()) {
                    int r = rank[diagram.edges().get(e).from()];
                    gaps[r] = Math.max(gaps[r], edgeLabels.get(e).length() + 3);
                }
            int[] starts = new int[ranks];
            starts[0] = margin;
            for (int r = 1; r < ranks; r++) starts[r] = starts[r - 1] + extent[r - 1] + gaps[r - 1];
            for (int i = 0; i < n; i++) {
                int r = rank[i], w = boxWidth(i), h = boxHeight(i);
                int cross = margin + (chain ? crossExtent / 2 - (horizontal ? h : w) / 2 : count[r]);
                Box box = horizontal ? new Box(starts[r], cross, w, h) : new Box(cross, starts[r], w, h);
                boxes.add(box);
                count[r] += (horizontal ? h : w) + 2;
            }
            int alongExtent = starts[ranks - 1] + extent[ranks - 1] + margin;
            int annotationWidth = edgeLabels.stream().mapToInt(String::length).max().orElse(0);
            width = horizontal ? alongExtent : crossExtent + 2 * margin + annotationWidth + 2;
            height = horizontal ? crossExtent + 2 * margin : alongExtent;
        }
        private int source(int e) {
            int node = diagram.edges().get(e).from();
            Box b = boxes.get(node);
            if (diagram.edges().get(e).feedback()) return horizontal ? b.bottom() * width + b.centerX()
                    + offset(sourceSlots[e], sidePorts(node)) : sideY(e, true) * width + b.right();
            return horizontal ? (b.centerY() + offset(sourceSlots[e], sourceCounts[2 * node])) * width + b.right()
                    : b.bottom() * width + b.centerX() + offset(sourceSlots[e], sourceCounts[2 * node]);
        }
        private int target(int e) {
            int node = diagram.edges().get(e).to();
            Box b = boxes.get(node);
            if (diagram.edges().get(e).feedback()) return horizontal ? b.bottom() * width + b.centerX()
                    + offset(sourceCounts[2 * node + 1] + targetSlots[e], sidePorts(node)) : sideY(e, false) * width + b.right();
            return horizontal ? (b.centerY() + offset(targetSlots[e], targetCounts[2 * node])) * width + b.x()
                    : b.y() * width + b.centerX() + offset(targetSlots[e], targetCounts[2 * node]);
        }
        private int sidePorts(int node) { return sourceCounts[2 * node + 1] + targetCounts[2 * node + 1]; }
        private int boxWidth(int node) {
            int ports = horizontal ? sidePorts(node) : Math.max(sourceCounts[2 * node], targetCounts[2 * node]);
            return Math.max(cards.get(node).width(), 2 * ports + 1);
        }
        private int boxHeight(int node) {
            int ports = horizontal ? Math.max(sourceCounts[2 * node], targetCounts[2 * node]) : sidePorts(node);
            return Math.max(cards.get(node).height(), 2 * ports + 1);
        }
        private static int offset(int slot, int count) { return 2 * slot - (count - 1); }
        private int sourceDirection(int e) { return diagram.edges().get(e).feedback() ? horizontal ? 2 : 1 : horizontal ? 1 : 2; }
        private int targetDirection(int e) { return diagram.edges().get(e).feedback() ? horizontal ? 0 : 3 : horizontal ? 1 : 2; }
        private int delta(int direction) { return DY[direction] * width + DX[direction]; }
        private int sideY(int e, boolean source) {
            int node = source ? diagram.edges().get(e).from() : diagram.edges().get(e).to();
            if (sidePorts(node) > 1) return boxes.get(node).centerY()
                    + offset(source ? sourceSlots[e] : sourceCounts[2 * node + 1] + targetSlots[e], sidePorts(node));
            return cards.get(node).body().isEmpty() ? boxes.get(node).centerY()
                    : boxes.get(node).y() + 3 + cards.get(node).body().size() / 2;
        }
        private int distance(int e) { return manhattan(source(e), target(e)); }
        private int manhattan(int a, int b) { return Math.abs(a % width - b % width) + Math.abs(a / width - b / width); }
        private boolean related(int cell, int edge) {
            return edgeOwner[cell] < 0 || horizontalGroups[cell] == sourceGroups[edge] || verticalGroups[cell] == sourceGroups[edge];
        }
        private boolean foreign(int cell, int edge) {
            int group = sourceGroups[edge];
            return horizontalGroups[cell] >= 0 && horizontalGroups[cell] != group
                    || verticalGroups[cell] >= 0 && verticalGroups[cell] != group;
        }
        private boolean traversable(int cell, int direction, int edge) {
            int along = direction % 2 == 0 ? verticalGroups[cell] : horizontalGroups[cell];
            int across = direction % 2 == 0 ? horizontalGroups[cell] : verticalGroups[cell];
            int group = sourceGroups[edge];
            if (along >= 0 && along != group) return false;
            if (across >= 0 && across != group)
                return perpendicular(masks[cell], direction) || crossing[cell] && along == group;
            return true;
        }

        private void route(int edge) {
            int direction = sourceDirection(edge), targetDirection = targetDirection(edge);
            int source = source(edge), target = target(edge), start = source + delta(direction), end = target - delta(targetDirection);
            generation++;
            var queue = new PriorityQueue<Visit>(Comparator.comparingInt(Visit::estimate).thenComparingInt(Visit::cell));
            int startState = start * 4 + direction;
            costs[startState] = 0; previous[startState] = -1; seen[startState] = generation;
            queue.add(new Visit(startState, 0, manhattan(start, end)));
            int found = -1;
            while (!queue.isEmpty()) {
                Visit visit = queue.remove();
                int state = visit.cell(), cell = state / 4, arrival = state % 4;
                if (visit.cost() != costs[state]) continue;
                if ((work & 1023) == 0 && Thread.currentThread().isInterrupted())
                    throw new java.util.concurrent.CancellationException("Unicode layout cancelled");
                if (++work > 12_000_000)
                    throw new IllegalArgumentException("Unicode routing exceeded its computation budget; choose a smaller scope. No dependencies were omitted.");
                if (cell == end) { found = state; break; }
                for (int d = 0; d < 4; d++) {
                    int x = cell % width + DX[d], y = cell / width + DY[d];
                    if (x < 0 || x >= width || y < 0 || y >= height) continue;
                    int next = y * width + x;
                    if (owner[next] >= 0 || (next == end && d != targetDirection)) continue;
                    if (sourcePorts[next] >= 0 && sourcePorts[next] != sourceGroups[edge]) continue;
                    if (targetPorts[next] >= 0 && targetPorts[next] != edge) continue;
                    if (arrows[next] != 0 && next != end) continue;
                    // Unrelated routes may cross straight through, but never join or turn together.
                    if (foreign(cell, edge) && (d != arrival || !traversable(cell, d, edge))) continue;
                    if (!traversable(next, d, edge)) continue;
                    int cost = visit.cost() + (masks[next] == 0 ? 2 : related(next, edge) ? 1 : 10);
                    if (d != arrival) cost += 4;
                    int nextState = next * 4 + d;
                    if (seen[nextState] == generation && cost >= costs[nextState]) continue;
                    seen[nextState] = generation; costs[nextState] = cost; previous[nextState] = state;
                    queue.add(new Visit(nextState, cost, cost + manhattan(next, end)));
                }
            }
            if (found < 0) throw new Unroutable("Cannot route Unicode dependency N" + diagram.edges().get(edge).from() + " → N" + diagram.edges().get(edge).to() + " (" + (horizontal ? "LR" : "TD") + "); choose a smaller scope. No dependencies were omitted.");
            var path = new ArrayList<Integer>();
            for (int at = found; at >= 0; at = previous[at]) path.add(at / 4);
            path.add(source);
            routes.set(edge, path);
            // The reversed path is end ... start, source. Add the target separately.
            int before = target;
            for (int cell : path) {
                connect(before, cell, edge);
                before = cell;
            }
            arrows[end] = switch (targetDirection) { case 0 -> '▲'; case 1 -> '▶'; case 2 -> '▼'; default -> '◀'; };
        }

        private static boolean perpendicular(int mask, int d) {
            return (d % 2 == 0 && mask == (E | W)) || (d % 2 == 1 && mask == (N | S));
        }
        private void connect(int a, int b, int edge) {
            int dir = b == a + 1 ? 1 : b == a - 1 ? 3 : b > a ? 2 : 0;
            mark(a, BIT[dir], edge); mark(b, BIT[(dir + 2) % 4], edge);
        }
        private void mark(int cell, int bit, int edge) {
            masks[cell] |= bit;
            if (owner[cell] < 0) {
                if ((bit & (E | W)) != 0) horizontalGroups[cell] = sourceGroups[edge];
                else verticalGroups[cell] = sourceGroups[edge];
                crossing[cell] = horizontalGroups[cell] >= 0 && verticalGroups[cell] >= 0
                        && horizontalGroups[cell] != verticalGroups[cell];
                if (edgeOwner[cell] < 0) edgeOwner[cell] = edge;
            }
        }

        private MermaidCanvas finish() {
            char[] chars = new char[width * height];
            Arrays.fill(chars, ' ');
            for (int i = 0; i < chars.length; i++)
                if (masks[i] != 0) chars[i] = arrows[i] != 0 ? arrows[i] : crossing[i] ? CROSSING
                        : owner[i] < 0 && Integer.bitCount(masks[i]) > 2 ? JUNCTION : stroke(masks[i]);
            for (int n = 0; n < boxes.size(); n++) {
                Box b = boxes.get(n);
                var card = cards.get(n);
                card.header().getChars(0, card.header().length(), chars, (b.y() + 1) * width + b.x() + 2);
                for (int row = 0; row < card.body().size(); row++) {
                    String text = card.body().get(row);
                    text.getChars(0, text.length(), chars, (b.y() + 3 + row) * width + b.x() + 2);
                }
                if (diagram.nodes().get(n).shape() == MermaidDiagram.Shape.DECISION) {
                    chars[b.y() * width + b.x()] = '◇'; chars[b.y() * width + b.right()] = '◇';
                    chars[b.bottom() * width + b.x()] = '◇'; chars[b.bottom() * width + b.right()] = '◇';
                }
            }
            annotate(chars);
            int minX = width, minY = height, maxX = 0, maxY = 0;
            for (int i = 0; i < chars.length; i++) if (chars[i] != ' ') {
                minX = Math.min(minX, i % width); maxX = Math.max(maxX, i % width);
                minY = Math.min(minY, i / width); maxY = Math.max(maxY, i / width);
            }
            boolean[] keepX = new boolean[width], keepY = new boolean[height];
            boolean blankBefore = false;
            for (int x = minX; x <= maxX; x++) {
                boolean removable = true, blank = true;
                for (int y = minY; y <= maxY; y++) {
                    int cell = y * width + x;
                    char c = chars[cell];
                    blank &= c == ' ';
                    if (owner[cell] >= 0 || c != ' ' && c != '─') removable = false;
                }
                keepX[x] = !removable || blank && !blankBefore;
                blankBefore = blank;
            }
            blankBefore = false;
            for (int y = minY; y <= maxY; y++) {
                boolean removable = true, blank = true;
                for (int x = minX; x <= maxX; x++) {
                    int cell = y * width + x;
                    char c = chars[cell];
                    blank &= c == ' ';
                    if (owner[cell] >= 0 || c != ' ' && c != '│') removable = false;
                }
                keepY[y] = !removable || blank && !blankBefore;
                blankBefore = blank;
            }
            int[] xs = new int[width], ys = new int[height];
            int columns = 0, rows = 0;
            for (int x = minX; x <= maxX; x++) { xs[x] = columns; if (keepX[x]) columns++; }
            for (int y = minY; y <= maxY; y++) { ys[y] = rows; if (keepY[y]) rows++; }
            var lines = new ArrayList<String>();
            int[][] nodes = new int[rows][columns];
            var edgeCells = new ArrayList<int[]>();
            int canvasColumns = columns;
            for (var route : routes) edgeCells.add(route.stream().filter(cell -> keepX[cell % width] && keepY[cell / width])
                    .mapToInt(cell -> ys[cell / width] * canvasColumns + xs[cell % width]).toArray());
            for (int y = minY; y <= maxY; y++) if (keepY[y]) {
                var line = new StringBuilder(columns);
                for (int x = minX; x <= maxX; x++) if (keepX[x]) {
                    int cell = y * width + x;
                    line.append(chars[cell]);
                    nodes[ys[y]][xs[x]] = owner[cell];
                }
                lines.add(line.toString().stripTrailing());
            }
            var shifted = new ArrayList<Box>();
            for (Box b : boxes) shifted.add(new Box(xs[b.x()], ys[b.y()], b.width(), b.height()));
            return new MermaidCanvas(diagram, shifted, lines, nodes, edgeCells);
        }

        private void annotate(char[] chars) {
            for (int e = 0; e < edgeLabels.size(); e++) {
                String label = edgeLabels.get(e);
                if (label.isEmpty()) continue;
                int labelStart = -1;
                // Prefer the final segment. Never cover another dependency, box or shape label.
                for (int cell : routes.get(e)) {
                    if (edgeOwner[cell] != e || owner[cell] >= 0 || crossing[cell]) continue;
                    int x = cell % width + (horizontal ? -label.length() : 2);
                    int y = cell / width - (horizontal ? 1 : 0);
                    if (x < 1 || y < 0 || x + label.length() >= width) continue;
                    boolean clear = true;
                    for (int i = -1; i <= label.length(); i++) {
                        int at = y * width + x + i;
                        if (chars[at] != ' ' || owner[at] >= 0) { clear = false; break; }
                    }
                    if (!clear) continue;
                    label.getChars(0, label.length(), chars, y * width + x);
                    Arrays.fill(edgeOwner, y * width + x, y * width + x + label.length(), e);
                    labelStart = y * width + x;
                    break;
                }
                // Include labels in the same incidence map as the route, including shared trunks.
                if (labelStart >= 0) for (int i = 0; i < label.length(); i++) routes.get(e).add(labelStart + i);
            }
        }
    }
}
