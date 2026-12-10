package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.extensions.workbench.help.HelpTopic;
import io.github.pho001.synaptik.extensions.workbench.help.HelpTopic.Section;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

/** Offline reference for the same definitions used by the block palette and inspector. */
public final class WorkflowHelp {
    private WorkflowHelp() {}

    public static List<HelpTopic> topics() {
        return Arrays.stream(WorkflowCatalog.values()).map(WorkflowHelp::topic)
                .sorted(Comparator.comparing(HelpTopic::group).thenComparing(HelpTopic::title)).toList();
    }

    private static HelpTopic topic(WorkflowCatalog kind) {
        var sections = new ArrayList<Section>();
        if (kind == WorkflowCatalog.DATASET_BATCH)
            sections.add(new Section("Using this block", "Connect a dataset to preview one batch. "
                    + "If the dataset has targets, connect Targets to the Target input on Tensor Dataset. "
                    + "For labeled datasets, this preserves the order of the class labels."));
        sections.add(new Section("Inputs", ports(kind.inputs, " · required")));
        sections.add(new Section("Outputs", ports(kind.outputs, "")));
        var settings = new ArrayList<String>();
        var defaults = kind.options(Map.of());
        for (var parameter : kind.parameters) {
            var choices = parameter.choices();
            String value = parameter.defaultValue();
            String allowed;
            if (!choices.isEmpty()) {
                value = choices.stream().filter(choice -> choice.id().equals(parameter.defaultValue())).findFirst().orElseThrow().label();
                allowed = "Choices: " + choices.stream().map(WorkflowCatalog.Choice::label).collect(Collectors.joining(", "));
            } else if (parameter.text()) {
                allowed = "Text";
                if (value.isEmpty()) value = "(empty)";
            } else {
                allowed = parameter.integer() ? "Integer" : "Number";
                if (parameter.min() == Math.nextUp(0.0)) allowed += " > 0";
                else if (parameter.min() > -Double.MAX_VALUE) allowed += " ≥ " + number(parameter.min());
                if (parameter.max() < Double.MAX_VALUE) allowed += ", up to " + number(parameter.max());
            }
            settings.add(parameter.label() + " (" + parameter.id() + ")\nDefault: " + value + "   ·   " + allowed
                    + (parameter.enabled().test(defaults) ? "" : "\nInactive with the default settings."));
        }
        sections.add(new Section("Parameters", settings.isEmpty() ? "None" : String.join("\n\n", settings)));
        sections.add(new Section("Block ID", kind.id));
        String category = kind.category == null ? "Saved workflow blocks" : kind.category;
        return new HelpTopic(kind.id, "Block reference/" + category, kind.label, sections);
    }

    private static String number(double value) {
        return Math.abs(value) < Long.MAX_VALUE && value == (long) value ? Long.toString((long) value) : Double.toString(value);
    }

    private static String ports(List<Workflow.Port> ports, String requiredLabel) {
        if (ports.isEmpty()) return "None";
        return ports.stream().map(port -> port.name() + " (" + port.id() + ") — " + port.type().label
                + (port.required() ? requiredLabel : " · optional"))
                .collect(Collectors.joining("\n"));
    }
}
