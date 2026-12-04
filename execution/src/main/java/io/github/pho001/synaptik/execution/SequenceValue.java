package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ValueType;

import java.util.AbstractList;
import java.util.ArrayDeque;
import java.util.Collections;
import java.util.Iterator;
import java.util.List;
import java.util.NoSuchElementException;
import java.util.Objects;

/** An ordered immutable sequence with a declared element type, including when empty. */
public final class SequenceValue implements Value {
    private final ValueType.Sequence type;
    private final Node root;

    private SequenceValue(ValueType.Sequence type, Node root) {
        this.type = type;
        this.root = root;
    }

    /** Copies the element references in order; each value must match the given element type. */
    public static SequenceValue of(ValueType element, List<? extends Value> values) {
        var type = new ValueType.Sequence(element);
        return new SequenceValue(type, build(element, values.iterator(), values.size()));
    }

    @Override public ValueType.Sequence type() { return type; }

    /** {@return an immutable ordered view of the sequence elements} */
    public List<Value> elements() {
        return root == null ? List.of() : Collections.unmodifiableList(new Elements(root));
    }

    int size() { return size(root); }

    Value get(int position) {
        Objects.checkIndex(position, size());
        return get(root, position);
    }

    SequenceValue insert(ValueType.Sequence resultType, int position, Value value) {
        ValueShapes.require(resultType.element(), value, "SequenceInsert element");
        if (ValueShapes.covers(resultType, type)) {
            var declared = ValueShapes.covers(type.element(), value.type()) ? type : resultType;
            return new SequenceValue(declared, insert(root, position, value));
        }
        requireExistingElements(resultType);
        return new SequenceValue(resultType, insert(root, position, value));
    }

    SequenceValue erase(ValueType.Sequence resultType, int position) {
        var retained = erase(root, position);
        return ValueShapes.covers(resultType, type) ? new SequenceValue(type, retained)
                : new SequenceValue(type, retained).withType(resultType);
    }

    SequenceValue withType(ValueType.Sequence resultType) {
        if (type.equals(resultType)) return this;
        requireExistingElements(resultType);
        return new SequenceValue(resultType, root);
    }

    private void requireExistingElements(ValueType.Sequence resultType) {
        ValueShapes.require(resultType, this, "Sequence");
    }

    // Indexed persistent AVL tree. Edits copy only the search path and share the other subtrees.
    private record Node(Node left, Value value, Node right, int size, int height) {
        Node(Node left, Value value, Node right) {
            this(left, value, right, Math.addExact(1, Math.addExact(SequenceValue.size(left), SequenceValue.size(right))),
                    1 + Math.max(SequenceValue.height(left), SequenceValue.height(right)));
        }
    }

    private static int size(Node node) { return node == null ? 0 : node.size; }
    private static int height(Node node) { return node == null ? 0 : node.height; }

    private static Node build(ValueType element, Iterator<? extends Value> values, int count) {
        if (count == 0) return null;
        int leftCount = count / 2;
        var left = build(element, values, leftCount);
        var value = ValueShapes.require(element, values.next(), "Sequence element");
        return new Node(left, value, build(element, values, count - leftCount - 1));
    }

    private static Value get(Node node, int position) {
        while (true) {
            int leftSize = size(node.left);
            if (position == leftSize) return node.value;
            if (position < leftSize) node = node.left;
            else {
                position -= leftSize + 1;
                node = node.right;
            }
        }
    }

    private static Node insert(Node node, int position, Value value) {
        if (node == null) return new Node(null, value, null);
        int leftSize = size(node.left);
        return position <= leftSize
                ? balance(insert(node.left, position, value), node.value, node.right)
                : balance(node.left, node.value, insert(node.right, position - leftSize - 1, value));
    }

    private static Node erase(Node node, int position) {
        int leftSize = size(node.left);
        if (position < leftSize) return balance(erase(node.left, position), node.value, node.right);
        if (position > leftSize) return balance(node.left, node.value, erase(node.right, position - leftSize - 1));
        if (node.left == null) return node.right;
        if (node.right == null) return node.left;
        return balance(node.left, get(node.right, 0), erase(node.right, 0));
    }

    private static Node balance(Node left, Value value, Node right) {
        if (height(left) > 1 + height(right)) {
            if (height(left.left) >= height(left.right)) {
                return new Node(left.left, left.value, new Node(left.right, value, right));
            }
            var middle = left.right;
            return new Node(new Node(left.left, left.value, middle.left), middle.value,
                    new Node(middle.right, value, right));
        }
        if (height(right) > 1 + height(left)) {
            if (height(right.right) >= height(right.left)) {
                return new Node(new Node(left, value, right.left), right.value, right.right);
            }
            var middle = right.left;
            return new Node(new Node(left, value, middle.left), middle.value,
                    new Node(middle.right, right.value, right.right));
        }
        return new Node(left, value, right);
    }

    private static final class Elements extends AbstractList<Value> {
        private final Node root;

        Elements(Node root) { this.root = root; }

        @Override public int size() { return root.size; }
        @Override public Value get(int index) {
            Objects.checkIndex(index, size());
            return SequenceValue.get(root, index);
        }
        @Override public Iterator<Value> iterator() {
            return new Iterator<>() {
                private final ArrayDeque<Node> pending = new ArrayDeque<>(root.height);
                { push(root); }

                private void push(Node node) {
                    for (; node != null; node = node.left) pending.push(node);
                }

                @Override public boolean hasNext() { return !pending.isEmpty(); }
                @Override public Value next() {
                    if (pending.isEmpty()) throw new NoSuchElementException();
                    var node = pending.pop();
                    push(node.right);
                    return node.value;
                }
            };
        }
    }
}
