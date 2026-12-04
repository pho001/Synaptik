# Supported public surface

`public-surface.properties` classifies exact packages and type/member overrides as application API, provider SPI or backend-specific API. Java visibility determines which declarations are exported within them. `.internal` packages remain unsupported.

`public-api.txt` is the reviewed generated signature baseline. Run `./gradlew checkPublicApi testPublicApi checkExtensionBoundaries` to verify it. Changes fail until their complete diff is reviewed and the baseline is explicitly updated; no build task accepts changes automatically.

See [public surface and compatibility](../docs/development/public-api.md) for ownership, coverage, limitations and the update procedure, and [the extension migration guide](../docs/extensions/public-api-migration.md) for canonical replacements.
