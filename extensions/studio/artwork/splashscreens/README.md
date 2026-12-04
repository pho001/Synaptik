# Neurotik — splashscreeny studia

Tato galerie obsahuje textové snímky terminálových variant Neurotik Studia.
GIF, MP4, kontrolní obrázky a srovnávací rendery nejsou vstupem Studia; nástroje
je ukládají do lokálního adresáře `output/`.

Při interaktivním startu Studio náhodně vybere `brain-unicode` nebo
`g1-unicode-sharp`. Animaci přeskočí libovolná klávesa, `Ctrl+C` ukončí
aplikaci. Nápověda, predikce a headless režim splash nespouštějí.

```sh
./gradlew :extensions:studio:installDist
extensions/studio/build/install/synaptik/bin/synaptik splash brain
extensions/studio/build/install/synaptik/bin/synaptik splash g1-unicode-sharp
```

ASCII varianty: `brain`, `g1`, `g1-dense`. V ručním náhledu Space pozastaví
animaci, Tab přepíná varianty, Esc/Enter/q náhled zavírá.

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

Studio načítá mapy, trasy a glyfy ze svých běhových zdrojů. Samostatnou
grafiku značky najdeš v adresáři [grafických log](../../../../logotypes/README.md).
