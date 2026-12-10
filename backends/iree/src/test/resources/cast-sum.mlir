// Standalone regression for the reduction of a converted constant on IREE CPU.
// iree-compile cast-sum.mlir --iree-input-type=stablehlo --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=host --iree-input-demote-f64-to-f32=false --iree-opt-level=O2 -o cast-sum.vmfb
// iree-run-module --module=cast-sum.vmfb --device=local-task --function=main --expected_output=f32=2
module {
  func.func @main() -> tensor<f32> {
    %ones = stablehlo.constant dense<1.0> : tensor<2xf64>
    %converted = stablehlo.convert %ones : (tensor<2xf64>) -> tensor<2xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %sum = stablehlo.reduce(%converted init: %zero) applies stablehlo.add across dimensions = [0]
        : (tensor<2xf32>, tensor<f32>) -> tensor<f32>
    return %sum : tensor<f32>
  }
}
