# Plán úprav modulu execution

**Stav k 15. 12. 2026.** Zadání vychází z revize `7cd193f8`. Body 1 a 2 jsou dokončené. Následuje automatická volba kompilace běhu v bodě 3. Čtvrtý krok odstraní dvojí sestavení tréninkové session. Pátý sjednotí výběr optimalizátoru při přípravě kroku.

`execution` váže program na zařízení a spravuje živé hodnoty mezi voláními. `runtime` kompiluje grafy a spravuje prostředky zařízení, `training` sestavuje matematiku tréninkového kroku a `data` dodává data. `execution.run` koordinuje dávky, jejich potvrzení a obnovení běhu. Vlastní také `.synrun` a pro vložený model používá streamové API `Artifacts`. Přesun kodeku `.synstate` a export budoucího editovatelného `Model.Source` mají vlastní akceptaci v [plánu nn](../nn/MODEL-DEFINITION-PLAN.md).

## Hranice mezi training a execution

`training` odpovídá za to, jak se ze ztráty, zvolených parametrů a dosavadního stavu odvodí graf jedné aktualizace. Vstupem je `TrainingRequest` a konfigurace `Optimizer`, výsledkem je `TrainingStep` se stavovým schématem. Stejný krok může připravit běžící aplikace i `ModelRevision.Built.prepareTraining()` při přípravě modelu k uložení bez otevření zařízení. Produkční modul `:training` proto zůstává samostatný a používají ho `:execution` i `:artifact`. [TrainingStep](../training/src/main/java/io/github/pho001/synaptik/training/TrainingStep.java) · [ModelRevision](../artifact/src/main/java/io/github/pho001/synaptik/artifact/ModelRevision.java)

`execution` váže připravený krok na runtime. `TrainingBuilder` předá požadavek s cílem a volbami uživatele, zkompiluje program a pořídí nebo obnoví stav na zařízení. `TrainingSession.step()` provádí aktualizaci nad dávkou a uchovává výsledný stav pro další volání. Například u SGD s momentem určuje `training` výpočet nové hodnoty momenta. Za předání této hodnoty další dávce a za její zahrnutí do snapshotu odpovídá session. [TrainingBuilder](src/main/java/io/github/pho001/synaptik/execution/TrainingBuilder.java) · [TrainingSession](src/main/java/io/github/pho001/synaptik/execution/TrainingSession.java)

## 1. Sjednotit inferenční projekci při načtení artefaktu (hotovo)

`ArtifactBuilder.compileInference()` nejprve získá program a jeho stav z `ModelArtifact.inferenceOnly()`. Obě větve kompilace používají stejnou projekci. Builder pak u tensorového grafu uplatní nastavené vazby rozměrů a u strukturovaného grafu předá session také uložené hodnoty potřebné pro inferenci. [ArtifactBuilder](src/main/java/io/github/pho001/synaptik/execution/ArtifactBuilder.java) · [ModelArtifact.inferenceOnly](../artifact/src/main/java/io/github/pho001/synaptik/artifact/ModelArtifact.java)

Regresní test na XLA CPU a IREE CPU otevírá ze souboru oba druhy programu. Inference počítá `x * weight`, trénink zapisuje do `phase/b`. Pro vstup `4` test ověřuje přesný výsledek před uložením session i po otevření exportu. Z disku kontroluje shodu programu s explicitní projekcí, vyřazení tréninku a bufferu, zachování bajtů `weight` a u tensorového grafu také odebrání odkazu na `phase/b` z popisu vrstvy. Před opravou ukládání tensorové varianty hlásilo `Unknown state name: phase/b` a strukturovaná varianta ponechala v souboru trénink. [ModelArtifactSessionTest](src/test/java/io/github/pho001/synaptik/execution/ModelArtifactSessionTest.java)

Tento commit řeší spustitelný inferenční program dnešních artefaktů. Při zavedení editovatelného zdroje bude jeho uložený snapshot pokrývat také sloty potřebné k pozdějšímu odvození tréninku, například RNG Dropoutu.

## 2. Kontrolovat vstup před spuštěním podle dostupných údajů (hotovo)

`ArtifactInputValidation.validate` při přípravě ve Studiu vždy ověří počet vstupů, dtype, rank, známé rozměry a odvoditelné vazby. U grafů specializovatelných z deskriptorů dál ověřuje i mezitvary a invariantní stav. U grafů vyžadujících runtime se specializace dokončí nad skutečnými vstupy. Rozhodnutí, zda graf potřebuje runtime, sdílí kontrola artefaktu s kompilací inference. [ArtifactInputValidation](src/main/java/io/github/pho001/synaptik/execution/ArtifactInputValidation.java) · [StatefulSpecializations](src/main/java/io/github/pho001/synaptik/execution/StatefulSpecializations.java)

Regresní test otevírá ve Studiu uložený model s validační metrikou `sum(reshape(values, sizes))`. Příprava přijme `FLOAT32[4]` a `INT64[2]` a oba kurzory zůstanou na první dávce. Pro `sizes` typu `INT32[2]` označí chybu druhého vstupu už při přípravě. Explicitně polymorfní session nad hodnotami `[1,2,3,4]` vrátí pro `sizes=[2,2]` součet `10`. Další dávku se stejnými deskriptory a `sizes=[3,2]` odmítne při vyhodnocení kvůli počtu prvků. [WorkflowTest](../extensions/studio/src/test/java/io/github/pho001/synaptik/extensions/studio/WorkflowTest.java)

## 3. Zvolit správný režim kompilace běhu

Při jediné vstupní signatuře s pevnými rozměry volí `TrainingRunner.create()` pevnou kompilaci i pro validační graf z předchozího kroku. Běh pak selže už při vytvoření. Rozhodnutí musí zahrnout potřebu hodnot tvarových operandů uvnitř tréninkového, inferenčního i validačního grafu. Stejné pravidlo použít při sestavení z modelu i při načtení artefaktu. U volajících z profilování a přechodu mezi runtime předávat skutečný počet různých signatur. [TrainingSpecialization](src/main/java/io/github/pho001/synaptik/execution/internal/TrainingSpecialization.java) · [TrainingRunner](src/main/java/io/github/pho001/synaptik/execution/run/TrainingRunner.java) · [RuntimeOptimization](src/main/java/io/github/pho001/synaptik/execution/RuntimeOptimization.java) · [RuntimeTransition](src/main/java/io/github/pho001/synaptik/execution/RuntimeTransition.java)

Test spustí runner bez ručního `.polymorphic()`. Dvě validační dávky mají stejné deskriptory a různé hodnoty `sizes`, například `[2,2]` a `[1,4]`. Použít metriku rozlišující obě přetvarování, například součet prvního řádku, a výsledek porovnat s explicitně polymorfní session. Pro dvě stejné signatury u zcela statického grafu ověřit zachování pevné kompilace.

## 4. Sestavit tréninkovou session jednou

`TrainingBuilder` a `ArtifactBuilder` oba kompilují trénink, volitelnou inferenci a evaluaci, pořizují `DeviceState` a uvolňují prostředky při selhání. Vyjmout tuto část do společné balíčkové metody. Builder čerstvého modelu dál vybírá inicializaci na hostiteli či zařízení, builder artefaktu dodává přesný uložený snapshot. Zachovat i vytvoření session ze samostatného `TrainingStep` a kompilaci na vyžádání. [TrainingBuilder](src/main/java/io/github/pho001/synaptik/execution/TrainingBuilder.java) · [ArtifactBuilder](src/main/java/io/github/pho001/synaptik/execution/ArtifactBuilder.java)

Ověřit první aktualizaci čerstvého modelu, pokračování od uloženého kroku včetně stavu optimalizátoru a evaluaci bez změny vah. Při chybě během sestavení uzavřít již získané prostředky session a ponechat vypůjčený runtime použitelný. [Testy tréninkové session](src/test/java/io/github/pho001/synaptik/execution/TrainingSessionTest.java)

## 5. Sjednotit výběr optimalizátoru v training

Zpřístupnit existující `TrainingStep.capture(TrainingRequest request, Optimizer optimizer, TraceContext trace)`. Typované továrny `sgd`, `adam` a `adamW` už přes tuto metodu procházejí. V jednom samostatném commitu převést oba produkční volající a odstranit jejich přepínače nad typem optimalizátoru. `TrainingBuilder` předá `execution.trace()`, `RevisionCapture` předá `TraceContext.disabled()` jako při současném volání typovaných továren. Každý volající dál sestavuje vlastní požadavek včetně ztráty a metrik. [TrainingStep](../training/src/main/java/io/github/pho001/synaptik/training/TrainingStep.java) · [TrainingBuilder](src/main/java/io/github/pho001/synaptik/execution/TrainingBuilder.java) · [RevisionCapture](../artifact/src/main/java/io/github/pho001/synaptik/artifact/internal/RevisionCapture.java)

**Akceptace.** Pro `Sgd` s momentem, `Adam` a `AdamW` porovnat první aktualizaci přes `TrainingBuilder` a přes artefakt z `ModelRevision.Built.prepareTraining()` načtený do session. Použít stejné počáteční váhy, skalární ztrátu, koeficienty a dávku. Porovnat ztrátu, schéma a hodnoty aktualizovaných vah i stavu optimalizátoru s referencí z příslušné typované továrny. Ověřit, že společný vstup při zapnutém trasování zaznamená jeden úsek `CAPTURE` pro sestavení kroku. Součástí commitu je aktualizace a kontrola výpisu veřejného API.

## Další nálezy z revize

- **Historie ztráty.** `TrainingRunner` ji rozšíří po epoše, ale `RunMetrics` ji po každé dávce zkopíruje a znovu ověří pořadí až 4 096 bodů. Změřit náklady publikování a při úpravě mezi dávkami sdílet jednou ověřenou neměnnou historii. Test musí zachovat obsah staršího snapshotu i limit po přidání další epochy. [RunMetrics](src/main/java/io/github/pho001/synaptik/execution/run/RunMetrics.java)
- **Vstupní bod GloVe.** Jediným tělem `EmbeddingSources.glove(path)` je konstrukce `GloveSource`. V samostatném úklidu zpřístupnit konstruktor, převést volající a příklady, odstranit fasádu a ověřit `checkPublicApi`. Načtení souboru dál proběhne až při `load()`. [EmbeddingSources](src/main/java/io/github/pho001/synaptik/execution/embedding/EmbeddingSources.java)

## Ověření

Při revizi na `7cd193f8` byly chyby v bodech 1–3 reprodukovány na XLA CPU i IREE CPU. Po opravě bodu 2 prošlo 597 testů v `:execution:test` a všech 397 v `:extensions:studio:test`, včetně nové regrese na obou CPU backendech. Jeden test pro Metal v modulu execution byl přeskočen. Prošla také kontrola `checkPublicApi`. Pro další kroky vybrat sady podle dotčených veřejných cest a při předání spustit celý modul.

```sh
./gradlew :execution:test --tests '*ModelArtifactSessionTest' --tests '*PolymorphicSessionTest' --tests '*TrainingRunnerTest' --tests '*TrainingSessionTest'
./gradlew :extensions:studio:test --tests '*RunPreparationTest' --tests '*WorkflowTest.preparesRuntimeReshapeFromDescriptorsAndChecksSizesDuringEvaluation'
./gradlew :execution:test
```

Pro pátý commit spustit také testy přípravy kroku, revize artefaktu a kontrolu veřejných signatur.

```sh
./gradlew :training:test :artifact:test --tests '*ModelRevisionTest' :execution:test --tests '*TrainingSessionTest'
./gradlew checkPublicApi testPublicApi
```
