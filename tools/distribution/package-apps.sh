#!/usr/bin/env bash
set -euo pipefail

version=${1:?pass the version without the v prefix}
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z]+([.-][0-9A-Za-z]+)*)?$ ]] || {
  echo "Invalid application release version: $version" >&2
  exit 2
}
mode=${3:-all}
case "$mode" in
  all|studio) ;;
  *) printf 'Expected all or studio, got %s\n' "$mode" >&2; exit 2 ;;
esac
case "$(uname -s)/$(uname -m)" in
  Darwin/arm64) platform=macos-arm64 ;;
  Linux/x86_64) platform=linux-x86_64 ;;
  *) printf 'Unsupported application packaging host: %s %s\n' "$(uname -s)" "$(uname -m)" >&2; exit 2 ;;
esac
if [[ "$platform" != "${2:-$platform}" ]]; then
  echo "Expected runner for $2, got $platform" >&2
  exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
root=$PWD
repository="$root/build/app-dependencies/$platform"
./gradlew --console=plain -PreleaseVersion="$version" -PsdkRepository="$repository" stageSdkLibraries stageSdkBackends
./gradlew --console=plain -p extensions/model-catalog -PsynaptikVersion="$version" -PsdkRepository="$repository" check publish
(
  cd extensions/studio
  ./gradlew --console=plain -PreleaseVersion="$version" -PsynaptikVersion="$version" \
    -PsdkRepository="$repository" check distZip
)
studio="$root/extensions/studio/build/distributions/synaptik-$version.zip"
output="$root/build/app-distributions/$platform"
bash "$root/extensions/studio/tools/bundle-studio.sh" "$version" "$platform" "$studio" "$output"
if [[ "$mode" == studio ]]; then exit; fi
workbench="$root/extensions/workbench/build/distributions/synaptik-workbench-$version.zip"

(
  cd extensions/workbench
  ./gradlew --console=plain -PreleaseVersion="$version" -PsynaptikVersion="$version" \
    -PsdkRepository="$repository" check distZip
  bash tools/verify-distribution.sh "$version"
)
cp "$workbench" "$output/synaptik-workbench-$version-$platform.zip"
printf 'Application ZIPs: %s\n' "$output"
