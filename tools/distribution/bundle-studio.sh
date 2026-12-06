#!/usr/bin/env bash
set -euo pipefail

# Ship the official Temurin JRE unchanged, including its legal/ directory.
base=https://github.com/adoptium/temurin27-binaries/releases/download/jdk-27.0.1.1%2B4
download() {
  local asset=$1 hash=$2 directory=$3
  curl -fLSs --retry 2 -o "$directory/$asset" "$base/$asset"
  printf '%s  %s\n' "$hash" "$directory/$asset" | shasum -a 256 -c -
}

if [[ ${1:-} == --sources ]]; then
  mkdir -p "${2:?pass a source archive output directory}"
  download OpenJDK27U-jdk-sources_27.0.1.1_4.tar.gz \
    ac7c5686b2c3fd64ccf9a5e102371be2e950237600dbf176659ae7a66e032f12 "$2"
  exit
fi

version=${1:?pass the Studio version}
platform=${2:?pass the platform}
studio=${3:?pass the Gradle Studio ZIP}
output=${4:?pass the output directory}
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
java="${JAVA_HOME:+$JAVA_HOME/bin/}java"
case "$platform" in
  linux-x86_64)
    runtime=OpenJDK27U-jre_x64_linux_hotspot_27.0.1.1_4.tar.gz
    checksum=9e15835ca3451a0089aac2c3667c009bc2743b9cb15030a14c6f5ec05f8d5aaf ;;
  macos-arm64)
    runtime=OpenJDK27U-jre_aarch64_mac_hotspot_27.0.1.1_4.tar.gz
    checksum=809398a4dc95ab15bfdad77b6c40921ea49d6d0333af530334e854a52e0456f4 ;;
  *) printf 'Unsupported Studio platform: %s\n' "$platform" >&2; exit 2 ;;
esac

scratch=$(mktemp -d "${TMPDIR:-/tmp}/synaptik-studio.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
app="$scratch/synaptik-$version"
unzip -q "$studio" -d "$scratch"
mkdir -p "$app/jre" "$app/examples" "$scratch/probe" "$output"
download "$runtime" "$checksum" "$scratch"
tar -xzf "$scratch/$runtime" --strip-components=1 -C "$app/jre"

mv "$app/bin/synaptik" "$app/bin/synaptik-java"
rm "$app/bin/synaptik.bat"
cat > "$app/bin/synaptik" <<'SH'
#!/bin/sh
set -eu
bin=$(CDPATH= cd -- "$(dirname "$0")" && pwd -P)
JAVA_HOME="$bin/../jre"
if [ -d "$JAVA_HOME/Contents/Home" ]; then
    JAVA_HOME="$JAVA_HOME/Contents/Home"
fi
export JAVA_HOME
exec "$bin/synaptik-java" "$@"
SH
chmod +x "$app/bin/synaptik"
printf 'Eclipse Temurin JRE 27.0.1.1+4 (GPLv2 with Classpath Exception)\n\nNotices: jre/legal or jre/Contents/Home/legal.\nCorresponding source: %s/OpenJDK27U-jdk-sources_27.0.1.1_4.tar.gz\n' "$base" > "$app/JAVA-SOURCES.txt"

smoke="$root/tools/distribution/StudioZipSmoke.java"
"$java" --class-path "$app/lib/*" "$smoke" prepare "$app/examples"
name="synaptik-studio-$version-$platform.zip"
(cd "$scratch" && zip -qry "$name" "synaptik-$version")

# Exercise the extracted, published layout, not the Gradle install directory.
unzip -q "$scratch/$name" -d "$scratch/probe"
packaged="$scratch/probe/synaptik-$version"
launcher=(env JAVA_HOME="$scratch/nonexistent-jdk" PATH=/usr/bin:/bin "$packaged/bin/synaptik")
"${launcher[@]}" --help > "$scratch/help.txt"
grep -F 'predict --model FILE' "$scratch/help.txt"
for provider in xla iree; do
  "${launcher[@]}" predict --model "$packaged/examples/square.synmodel" \
    --data "$packaged/examples/inputs.synbatches" --output "$scratch/$provider.synbatches" \
    --runtime "$provider" --backend cpu
done
"$java" --class-path "$packaged/lib/*" "$smoke" verify "$scratch/xla.synbatches" "$scratch/iree.synbatches"
cp "$scratch/$name" "$output/$name"
printf 'Studio ZIP: %s/%s\n' "$output" "$name"
