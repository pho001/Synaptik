package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.RuntimeDescriptor;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.runtime.spi.RuntimeProvider;
import io.github.pho001.synaptik.trace.TraceContext;
import java.util.List;
import java.util.stream.Stream;

final class WorkflowRuntimeFixtures {
    static Stream<String> cpuProviders() {
        return Runtimes.catalog().stream()
                .filter(provider -> provider.targets().stream().anyMatch(target -> target.deviceType().equals("cpu")))
                .map(RuntimeDescriptor::id);
    }

    static RuntimeDescriptor.Profile xlaCpuProfile() {
        return Runtimes.catalog().stream().filter(provider -> provider.id().equals("xla"))
                .flatMap(provider -> provider.targets().stream()).filter(target -> target.deviceType().equals("cpu"))
                .findFirst().orElseThrow().profiles().getFirst();
    }

    static Runtimes.Scope registerXlaAlias(String id, RuntimeDescriptor.Profile... profiles) {
        var target = new RuntimeDescriptor.Target("cpu", "cpu",
                profiles.length == 0 ? List.of(xlaCpuProfile()) : List.of(profiles));
        var descriptor = new RuntimeDescriptor(id, "workbench-test", List.of(target));
        return Runtimes.registerBackend(new RuntimeProvider() {
            @Override public String id() { return id; }

            @Override public RuntimeDescriptor descriptor() { return descriptor; }

            @Override public DeviceRuntime open(RuntimeConfiguration configuration, TraceContext trace) {
                return Runtimes.open(new RuntimeConfiguration("xla", configuration.deviceType(),
                        configuration.deviceOrdinal(), configuration.options()), trace);
            }
        });
    }
}
