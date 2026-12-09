# Supported public surface

| To find… | Read |
| --- | --- |
| Which public packages, types or members are supported for applications, provider SPI or backend use | [`public-surface.properties`](public-surface.properties), together with Java visibility. `.internal` packages are unsupported. |
| Which exported signatures were last accepted | [`public-api.txt`](public-api.txt), the reviewed generated baseline. |

**Check a change from the repository root:**

```sh
./gradlew checkPublicApi testPublicApi checkExtensionBoundaries
```

An unaccepted signature change fails the check; the task never overwrites the baseline. For an intentional change, inspect the complete diff and follow the [update procedure](../docs/development/public-api.md#build-checks-and-intentional-updates). For a replacement API, see the [extension migration guide](../docs/extensions/public-api-migration.md).
