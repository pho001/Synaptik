# Neurotik — splashscreeny studia

Vyber si textovou variantu, nebo spusť náhled v terminálu. Studio při interaktivním startu náhodně zvolí `brain-unicode` nebo `g1-unicode-sharp`. Nápověda, predikce ani headless režim úvodní animaci nespouštějí.

## Spusť náhled

V adresáři Studia použij [připravené závislosti](../../README.md#stage-dependencies-from-source) a vyber variantu podle názvu.

```sh
./gradlew -PsdkRepository="$repo" installDist
build/install/synaptik/bin/synaptik splash brain
build/install/synaptik/bin/synaptik splash g1-unicode-sharp
```

| Kde | Ovládání |
| --- | --- |
| Úvodní animace Studia | Libovolná klávesa animaci přeskočí; `Ctrl+C` ukončí aplikaci. |
| Ruční náhled | Space pozastaví animaci, Tab přepne variantu, Esc / Enter / `q` náhled zavře. |

## Vyber textovou variantu

**ASCII:** `brain`, `g1`, `g1-dense`.

| Unicode varianta | Textový snímek |
| --- | --- |
| `brain-unicode` | [Rytina](brain-engraving/unicode-frame.txt) |
| `brain-unicode-chip` | [Rytina s čipem](brain-engraving/unicode-chip-frame.txt) |
| `brain-unicode-hardware` | [Rytina s mechanikou](brain-engraving/unicode-hardware-v4-frame.txt) |
| `brain-unicode-detail` | [Detailní rytina](brain-engraving/unicode-detail-v1-frame.txt) |
| `g1-unicode` | [Steampunk v půlblocích](steampunk/unicode-frame.txt) |
| `g1-unicode-sharp` | [Steampunk ve čtvrtblocích](steampunk/unicode-sharp-v3-frame.txt) |
| `g1-unicode-detail` | [Detailní steampunk](steampunk/unicode-detail-v4-seams-frame.txt) |
| `induction-engraving-unicode` | [Indukční rytina](induction-brain/unicode-engraving-v1-frame.txt) |
| `induction-copper-unicode` | [Měděný indukční mozek](induction-brain/unicode-copper-v1-frame.txt) |

`synapse-rotor-unicode`, `synapse-memory-unicode` a `synapse-bank-unicode` jsou
další ruční varianty, které lze zobrazit příkazem `synaptik splash`.

## Co patří do repozitáře

Studio načítá mapy, trasy a glyfy ze svých běhových zdrojů. Tady jsou textové snímky; GIF, MP4, kontrolní obrázky a srovnávací rendery nejsou vstupem aplikace a nástroje je ukládají do lokálního `output/`. Samostatnou grafiku značky najdeš v [galerii grafických log](../../../../logotypes/README.md).
