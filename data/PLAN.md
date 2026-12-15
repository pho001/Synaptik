# Plán úprav modulu data

`:data` vlastní příklad, jeho identitu a pravidla, podle kterých z příkladů vznikne dávka. `:execution` vlastní předání dávky modelu a rozhodnutí, kdy ji běh úspěšně spotřeboval. Směr závislosti je `:execution → :data`. Modulu `:data` pro tuto práci stačí JDK. [Konfigurace modulu](build.gradle.kts)

## Hranice mezi daty a během

| Oblast | `:data` | `:execution` |
|---|---|---|
| Vzorek | `Dataset<T>`, čtení podle indexu, identita poskytovatele nebo obsahu, `map`, `select` a deterministické transformace přes `SampleContext`. | Převod vzorku a odpovídající cílové hodnoty na hodnoty typu `HostValue` v pořadí vstupních portů modelu. |
| Dávka | `BatchSampler` určí pořadí indexů, počet využitelných příkladů a zacházení s koncem epochy. `LengthBuckets` přiřadí příklady ke společné šířce. `LongSequenceBatcher` vrátí tokeny, délky a masku v požadovaném rozložení. | `BatchSource` dodá `TrainingBatch` s uspořádanými vstupy a počtem příkladů. Řídí přednačítání, otevřené soubory a střídání dávek různých šířek. Soubor `.synbatch` obsahuje takto připravené dávky. |
| Obnova | Ze seedu, příznaku promíchání, epochy a pozice reprodukuje sampler další indexy v ověřeném plánu. | Zdroj ověří identitu dat a geometrii dávek. Runner potvrdí spotřebu přes `advance()` po zpracování kroku. `RunCheckpoints` v `.synrun` propojí potvrzené kurzory tréninku a validace se stavem modelu, optimalizátoru a akumulace. |
| Předtrénované embeddingy | `GloveReader` vrací vyžádané vektory a informaci, která slova v souboru našel. | `GloveSource` sestaví tabulku v pořadí ID slovníku včetně PAD, UNK a zvolené výplně chybějících slov. V `:nn` pak `EmbeddingWeights` inicializuje parametr vrstvy. |

Při přednačtení dávky 8 může model ještě zpracovávat dávku 7. Opakované `peek()` proto zachová stejný kurzor. Po uložení a otevření se pokračuje první nepotvrzenou dávkou. Pokud se stav modelu změnil a potvrzení dávky selže, runner odmítne export checkpointu. Integrační test už porovnává přerušený a nepřerušený běh při přechodu mezi šířkami uprostřed akumulace. [BatchSampler](src/main/java/io/github/pho001/synaptik/data/sampling/BatchSampler.java) · [TrainingRunner](../execution/src/main/java/io/github/pho001/synaptik/execution/run/TrainingRunner.java) · [GlobalBucketRunnerTest](../execution/src/test/java/io/github/pho001/synaptik/execution/run/GlobalBucketRunnerTest.java)

Pro cílové uspořádání postačují současné balíčky. V kořeni jsou datasety a jejich pohledy, v `sampling` pořadí příkladů, v `sequence` geometrie sekvencí a v `text`, `image` a `embedding` příslušné čtečky a transformace. `WhitespaceTokenizer` dál převádí text na ID. Samostatnou úlohu mají také oba vstupy `BatchSources.from` a `BatchSources.lazy`. První převezme hodnoty předem, druhý čte vzorky podle kontextu až při běhu a vyžaduje stabilní identitu. [BatchSources](../execution/src/main/java/io/github/pho001/synaptik/execution/run/data/BatchSources.java)

## Pořadí samostatných commitů

Body 1–3 opravují chování reprodukované při auditu. Bod 4 dá oběma cestám společný výpočet před odstraněním veřejného builderu v bodu 5. Bod 6 je už naplánovaný v `execution`. Bod 7 samostatně zúží veřejné API souborových datasetů.

### 1. Odmítnout kolidující identity datasetů (hotovo)

Před opravou se ID `v?` a ID složené z `v` a nespárovaného znaku `\uD800` převedly na stejné bajty. Druhý líný zdroj přijal kurzor prvního a vrátil `101` místo `1`. Nyní `Datasets.indexed`, `map` a `Datasets.files` odmítnou nespárovaný znak v ID poskytovatele, transformace či dekodéru. Vlastní `Dataset` podléhá stejné kontrole při sestavení pohledu `map` či `select` a při otevření líného dávkového zdroje. [DatasetIdentities](src/main/java/io/github/pho001/synaptik/data/DatasetIdentities.java) · [Datasets](src/main/java/io/github/pho001/synaptik/data/Datasets.java) · [BatchSources](../execution/src/main/java/io/github/pho001/synaptik/execution/run/data/BatchSources.java)

**Regrese.** Pro `Datasets.indexed` i vlastní `Dataset` test ověřuje původní otisk zdroje s ID `v?🐾`. Potvrdí dávku s hodnotou `0`, zavře zdroj a obnoví kurzor v nové instanci. Další dávka má hodnotu `1`. Zdroj s platným ID `v?` tento kurzor odmítne. Další testy pokrývají neplatná ID poskytovatelů, pohledů a souborových dekodérů včetně transformace nad datasetem bez identity. [LazyBatchSourceTest](../execution/src/test/java/io/github/pho001/synaptik/execution/run/data/LazyBatchSourceTest.java) · [LazyDatasetTest](src/test/java/io/github/pho001/synaptik/data/LazyDatasetTest.java) · [FileDatasetTest](src/test/java/io/github/pho001/synaptik/data/FileDatasetTest.java)

### 2. Ověřit skutečné rozdělení dat už při náhledu

`DataSplitScreen` volá `DataSplits.plan()` před potvrzením a `create()` po něm. Pro surovou pipeline dnes náhled kontroluje pouze celkové počty. Určit už v plánu příslušnost jednotlivých indexů k tréninku a validaci podle pořadí a seedu. U skupin podle délky použít stejné přiřazení šířek jako při otevření pipeline. Pro každý neprázdný oddíl a šířku odvodit počet využitelných vzorků ze stejného pravidla v `data.sampling`, které používá `BatchSampler`. Odstranit druhý výpočet z celkových počtů v `DataSplits`. Fyzické rozdělení má zachovat každý vybraný vzorek, zatímco běžný sampler může podle `DROP` zahodit konec epochy. V `create()` použít zkontrolované rozdělení, před publikací znovu ověřit zdroj a oba oddíly zveřejnit společně. [Volající ve Studiu](../extensions/studio/src/main/java/io/github/pho001/synaptik/extensions/studio/DataSplitScreen.java) · [DataSplits](../execution/src/main/java/io/github/pho001/synaptik/execution/run/data/DataSplits.java)

**Testy.** V `DataSplitsTest` přesunout očekávanou chybu z publikace do náhledu. Při dávce 2 odmítnout šest vzorků rozdělených na `3 + 3` s `DROP`. Pro délky `[1, 2, 1, 2]`, šířky `[1, 2]` a `REQUIRE_FULL` odmítnout uspořádané poloviny po dvou, protože v každé je jen jeden příklad každé šířky. U platného rozdělení se stejným seedem ověřit po otevření obou oddílů konkrétní dvojice vzorek–cíl a úplné pokrytí všech indexů. Změna původního zdroje mezi náhledem a publikací musí být nadále odhalena. [DataSplitsTest](../execution/src/test/java/io/github/pho001/synaptik/execution/run/data/DataSplitsTest.java)

### 3. Odvodit identitu pipeline z vyhodnocené konfigurace

`PipelineConfig` počítá otisk ze zapsaných klíčů. Sonda s vynechaným `text.mask` a explicitním `text.mask=false` vrátila shodné deskriptory i bajty vstupů, ale druhý zdroj odmítl kurzor. Nahradit hash textového zápisu kanonickým zápisem hodnot po parsování a doplnění výchozích nastavení. Otisk zdroje musí dál pokrývat obsah a pořadí vzorků, cílové hodnoty, slovník, transformace a geometrii dávek. Seed a promíchání se při obnově převezmou z kurzoru. Hloubku přednačtení si volí otevírající běh. [PipelineConfig](../execution/src/main/java/io/github/pho001/synaptik/execution/run/data/pipeline/PipelineConfig.java)

**Testy.** V `PipelineConfigTest` potvrdit první dávku, znovu otevřít ekvivalentní konfiguraci a porovnat deskriptory a bajty následující dávky s nepřerušeným čtením. Provést pro pevnou šířku i skupiny délek. Změna na `text.mask=true` přidá vstupní port a musí obnovu odmítnout. Zachovat pokrytí pro změněný slovník, cíle a transformace.

### 4. Sdílet výpočet paddingu, ořezu a platných pozic

`LongSequenceBatcher.batch()` a `PipelineConfig.text()` nezávisle určují počátek čtení, počátek zápisu a zachovanou délku. Sjednotit výpočet jednoho řádku v `data.sequence` a z jeho výsledku odvodit tokeny, délku i masku. Převést na něj dávkovou cestu i línou textovou pipeline. Pipeline připraví pouze požadované vstupy typu `HostValue`, přidá cíl podle původního indexu vzorku a při odmítnutí dlouhé sekvence uvede tento index. [LongSequenceBatcher](src/main/java/io/github/pho001/synaptik/data/sequence/LongSequenceBatcher.java) · [PaddedSequenceBatch](src/main/java/io/github/pho001/synaptik/data/sequence/PaddedSequenceBatch.java) · [PipelineConfig](../execution/src/main/java/io/github/pho001/synaptik/execution/run/data/pipeline/PipelineConfig.java)

**Testy.** V `LongSequenceBatcherTest` a `PipelineConfigTest` porovnat očekávané hodnoty pro levý i pravý padding, ořez z obou stran, prázdnou sekvenci a odmítnutí nadlimitní délky. Pro ID `[0, 7]`, levý padding nulou a šířku 3 jsou výsledkem tokeny `[0, 0, 7]`, délka `2` a maska `[false, true, true]`. Tento případ ověřit přímo v `data`, kde lze zadat libovolná ID. U víceřádkové dávky ověřit obě pořadí os. V pipeline ověřit uspořádání portů, cíle a délky při zapnuté masce i bez ní.

### 5. Odstranit TextSequenceBatcher a jeho Builder

`TextClassifier`, ukázku `DataPersistenceExamples` a `LazyPipelineRunnerTest` převést z `TextSequenceBatcher.builder(tokenizer)` na `LongSequenceBatcher.builder().paddingValue(tokenizer.paddingId())`. Volby šířky, paddingu, ořezu a os přejdou přímo na tento builder. Volání `batcher.batch(texts)` se změní na `batcher.batch(texts.stream().map(tokenizer::encode).toList())`. Odstranit delegující třídu včetně vnořeného builderu a aktualizovat příručku, referenci i kompilované ukázky. [TextClassifier](../examples/src/main/java/io/github/pho001/synaptik/examples/TextClassifier.java) · [DataPersistenceExamples](../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/DataPersistenceExamples.java) · [Reference sekvencí](../docs/reference/data/sequences.md)

**Testy.** Před odstraněním `TextSequenceBatcherTest` převést jeho případy pro složení tokenizeru a paddingu k přímému volání. Pro známé i neznámé slovo a prázdný text ověřit tokeny, pořadí řádků, délky a masku. Přes `LazyPipelineRunnerTest` ověřit i odběr po skupinách délek. Spustit kompilované příklady a zkontrolovat změnu veřejného API.

### 6. Sjednotit zápis stavu sampleru v execution

Tento jediný commit vlastní `:execution`. Jeho rozsah, migrace `FileBatchSource`, `MemoryBatchSource` a `LazyBatchSource` i testy přesné další dávky a poškozeného zápisu jsou v položce **Stav sampleru**. V `:data` zůstává význam souřadnic v `BatchSampler.State`. [Plán execution, samostatné commity z auditu](../execution/PLAN.md#další-samostatné-commity-z-auditu)

### 7. Skrýt FileDataset za rozhraní Dataset

`Datasets.files`, `texts` a `images` budou vracet `Dataset<T>`, `Dataset<String>` a `Dataset<ImageData>`. Třída `FileDataset` bude viditelná jen uvnitř balíčku. Její ověření skutečně čteného proudu zůstane součástí implementace. Převést explicitní deklaraci ve `FileDatasetTest` na `Dataset<String>`. `PipelineConfig`, workbenchový `WorkflowData` a dokumentační příklady už používají operace rozhraní. Aktualizovat veřejný přehled a referenci továren. `MemoryDataset.get()` má užitečnou signaturu bez kontrolované výjimky `IOException`, proto ponechat jeho veřejný návratový typ. [FileDataset](src/main/java/io/github/pho001/synaptik/data/FileDataset.java) · [WorkflowData](../extensions/workbench/src/main/java/io/github/pho001/synaptik/extensions/workbench/workflow/WorkflowData.java) · [Reference datasetů](../docs/reference/data/datasets.md)

**Testy.** Přes veřejné továrny ověřit líné dekódování, pořadí souborů a zachování identity při relokaci stejného obsahu. Změna obsahu včetně části, kterou dekodér nepřečetl, musí být odhalena. Překompilovat uvedené klienty a ověřit změnu signatur. [FileDatasetTest](src/test/java/io/github/pho001/synaptik/data/FileDatasetTest.java)

## Ověření při implementaci

V každém commitu spustit příslušné regresní testy. Pro související změny na hranici modulů porovnat přerušení a obnovu z `.synrun` s nepřerušeným během v `LazyPipelineRunnerTest` a `GlobalBucketRunnerTest`, včetně pořadí vzorků, vah a stavu optimalizátoru. Při změně veřejných signatur v témže commitu zkontrolovat jejich rozdíl a aktualizovat inventář podle [postupu pro veřejné API](../docs/development/public-api.md).

```sh
./gradlew :data:test :execution:test --tests '*LazyPipelineRunnerTest' --tests '*GlobalBucketRunnerTest'
./gradlew :examples:verifyDocumentationExamples :extensions:workbench:compileJava
./gradlew checkPublicApi testPublicApi
```
