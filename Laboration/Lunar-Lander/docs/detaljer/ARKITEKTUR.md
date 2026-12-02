# Arkitektur: hur Lunar Lander-koden är byggd

Dokumentet är uppdelat i små, fristående avsnitt. Läs översikten (1–3) först och slå
sedan upp enskilda delar (4) vid behov. Avsnitt 10 förklarar det neurala nätverket och
träningen från grunden, för den som aldrig sett ett neuralt nätverk.

## 1. Syfte

Träna en agent att landa i `LunarLander-v3` med DQN (Deep Q-Network) i PyTorch. Koden ska
gå att träna, avbryta, återuppta, utvärdera och filma, och vara liten nog att läsa i sin helhet.

## 2. Mappstruktur

```
Lunar-Lander/
├── lunar_lander/        koden (21 moduler, se avsnitt 4)
├── tests/               99 tester (avsnitt 8)
├── docs/                dokumentationen: PROCESSEN.md (hela förloppet) och detaljer/ (den här filen m.fl.)
├── models/              den slutliga modellen med konfiguration och sammanfattning
├── resultat/            sammanställda diagram och tabeller (kopior ur runs/)
├── scripts/             skriptet som valde slutmodell
├── runs/                resultat per körning (skapas av träningen, ligger inte i repot)
├── README.md            snabbstart
├── requirements.txt     pinnade versioner
└── pyproject.toml       inställningar för ruff och pytest
```

## 3. Hur delarna hänger ihop

### 3.1 Vem importerar vem

En pil `A → B` betyder "A använder B". Den streckade pilen till `ppo` betyder att `cli` bara
importerar den när du kör `ppo`, så DQN fungerar utan Stable-Baselines3. Det finns inga cirkulära beroenden: pilarna går
alltid från ytterkant mot kärna.

```mermaid
flowchart TD
    cli --> training
    cli --> checkpoint
    cli --> evaluation
    cli --> plotting
    cli --> run_directory
    cli --> environment
    training --> agent
    training --> checkpoint
    training --> evaluation
    training --> run_directory
    training --> video
    training --> environment
    evaluation --> agent
    evaluation --> environment
    checkpoint --> agent
    plotting --> run_directory
    agent --> network
    agent --> replay_buffer
    agent --> config
    checkpoint --> config
    run_directory --> config
    training --> config
    training --> exploration
    exploration --> config
    evaluation --> replay_buffer
    cli --> config
    cli -.-> ppo
    cli --> comparison_plots
    cli --> experiment_catalog
    comparison_plots --> comparison
    experiment_catalog --> comparison
    comparison --> run_data
    run_data --> evaluation
    ppo --> evaluation
    ppo --> run_directory
    ppo --> config
    agent --> optimizers
    optimizers --> config
    cli --> optimizer_demo
    cli --> optimizer_study
    optimizer_demo --> optimizers
    optimizer_demo --> config
    experiment_catalog --> optimizers
    experiment_catalog --> config
    optimizer_study --> comparison
    optimizer_study --> experiment_catalog
    optimizer_study --> comparison_plots
    optimizer_study --> optimizers
    optimizer_study --> evaluation
    optimizer_study --> config
```

Tre lager:

| Lager | Moduler | Känner till |
|---|---|---|
| Kärna | `config`, `network`, `replay_buffer`, `environment` | ingenting annat i paketet |
| Logik | `agent`, `evaluation`, `checkpoint`, `video`, `run_directory`, `exploration`, `optimizers` | kärnan |
| Orkestrering | `training`, `ppo`, `plotting`, `run_data`, `comparison`, `experiment_catalog`, `comparison_plots`, `optimizer_demo`, `optimizer_study`, `cli` | logiken |

### 3.2 Vad som händer när du kör `train`

```mermaid
sequenceDiagram
    participant CLI as cli._train
    participant RD as RunDirectory
    participant T as Trainer
    participant A as DQNAgent
    participant E as Miljö (Gymnasium)
    participant EV as Evaluator
    participant CP as Checkpoint
    CLI->>RD: create(config) – mapp + config.json
    CLI->>T: Trainer(agent, config, run).run()
    loop varje episod
        T->>E: reset
        loop varje steg
            T->>A: act(state, epsilon)
            T->>E: step(action)
            T->>A: observe(övergång) → ev. lärsteg
        end
        T->>RD: log_episode(...)
        opt var 50:e episod
            T->>EV: evaluate(agent)
            T->>CP: save best.pt / last.pt
        end
    end
    T->>CP: save last.pt
    T->>EV: slututvärdering av best.pt (100 landningar)
    T->>RD: write_summary
    CLI->>CLI: plot_run → learning_curve.png
```

### 3.3 Vad som händer i ett enda steg

1. `Trainer._play_episode` ber `DQNAgent.act` om en handling (slumpmässig med sannolikhet epsilon).
   Efter steget sänker `EpsilonSchedule.after_step` epsilon (bara om schemat är per steg).
2. Miljön svarar med `(nästa tillstånd, belöning, terminated, truncated)`.
3. `DQNAgent.observe` lägger övergången i `ReplayBuffer`.
4. Om bufferten har minst `warmup_steps` övergångar och steget är en jämn multipel av
   `learn_every`, tar agenten ett lärsteg: `_learn` slumpar en `Batch`, `compute_targets`
   räknar Bellmanmålet, förlusten minimeras, och `_soft_update_target` drar målnätverket
   mot det aktiva.
5. Returvärdet är förlusten (eller `None`), som Trainer samlar för episodens medelförlust.

## 4. Modul för modul

### 4.1 `config.py` – inställningar

- **`AgentConfig`**: nätverksform (`hidden_size`, `hidden_layers`), `optimizer`
  (`OptimizerKind`, standard `adam`), `learning_rate`, `gamma`, `batch_size`,
  `buffer_capacity`, `warmup_steps`, `learn_every`, `tau`, `double_dqn`, `gradient_clip`.
  **`OptimizerKind`** är en `StrEnum` (`adam`, `sgd`, `momentum`, `nesterov`, `adagrad`,
  `rmsprop`) som även tar emot strängen. En `config.json` från före optimerarstudien saknar
  fältet och betyder Adam.
- **`TrainingConfig`**: miljö, `seed`, antal `episodes`, epsilon-schema (`epsilon_start`,
  `epsilon_end`, `epsilon_decay`, `epsilon_decay_per` = `DecayUnit.EPISODE` eller `DecayUnit.STEP`, en `StrEnum` som även
  tar emot strängarna `episode` och `step`), utvärderingsfrekvens,
  `max_env_steps` (0 = av, annars stoppar träningen efter den episod som når budgeten),
  `video_every`, `output_dir`, `run_name`, `torch_threads`.
- Båda är `frozen` (oföränderliga) och kontrollerar sig själva i `__post_init__`, så ett fel
  värde ger ett tydligt fel vid start och inte efter 15 minuters träning.
- `to_dict`/`from_dict` gör att inställningarna kan sparas i `config.json` och i checkpoints.
- `field_names(klass)` används av `cli` för att skapa en kommandoradsflagga per fält.
- **Används av:** `agent`, `checkpoint`, `run_directory`, `training`, `cli`.

### 4.2 `network.py` – Q-nätverket

- `build_q_network(state_size, action_size, hidden_size, hidden_layers)` bygger
  Linear→ReLU upprepat, och ett sista Linear-lager med ett Q-värde per handling.
- Standard är 8 → 64 → 64 → 4 (4 996 parametrar), referensen 8 → 256 → 256 → 4 (69 124).
  Lagerdiagram, matematik och hur nätverket tränas finns i avsnitt 10.
- **Används av:** `agent` (två instanser: aktivt nätverk och målnätverk).

### 4.3 `replay_buffer.py` – erfarenhetsminnet

- **`ReplayBuffer`**: förallokerade numpy-arrayer, cirkulär skrivposition. När bufferten är
  full skrivs de äldsta övergångarna över.
- `add(state, action, reward, next_state, terminated)` lagrar en övergång.
- `sample(batch_size)` slumpar utan återläggning och returnerar en **`Batch`**
  (en `NamedTuple` med fem tensorer).
- `evenly_spaced(count)` tar `count` övergångar jämnt fördelade över minnet, utan slumpgenerator,
  så ett anrop påverkar inte träningens slumpföljd. Används för minnesförlusten (4.10).
- `everything()` ger hela innehållet som en `Batch` (används av valideringen, 4.6).
- `state_dict`/`load_state_dict` gör om innehållet till tensorer och tillbaka, så att
  bufferten kan sparas i en checkpoint.
- Slumpgeneratorn skickas in utifrån, så att agent och buffert får oberoende strömmar.
- **Används av:** `agent`.

### 4.4 `agent.py` – DQN-agenten

`DQNAgent` äger två nätverk, en optimerare (den som `config.optimizer` väljer, byggd av
`build_optimizer`, se 4.15), en buffert och en stegräknare.

| Metod | Uppgift |
|---|---|
| `act(state, epsilon)` | epsilon-greedy: slump med sannolikhet epsilon, annars `greedy_action` |
| `greedy_action(state)` | handlingen med högst Q-värde, utan gradienter |
| `observe(...)` | sparar övergången och lär vid behov; returnerar förlust eller `None` |
| `compute_targets(batch)` | Bellmanmål, med eller utan Double DQN |
| `td_loss(batch)` | Huberförlusten mellan Q-värden och Bellmanmål. Samma formel för att lära och för att mäta |
| `measure_loss(batch)` | `td_loss` utan gradienter och utan att röra slumpgeneratorerna (valideringsförlust, minnesförlust) |
| `_should_learn()` | uppvärmning klar och rätt steg (`learn_every`) |
| `_learn(batch)` | `td_loss`, bakåtpass, gradientklippning, optimerarsteg, målnätverksuppdatering |
| `_soft_update_target()` | `mål ← mål + tau·(aktiv − mål)` per parameter |
| `state_dict`/`load_state_dict` | nätverk, optimerare och stegräknare (buffert hanteras separat) |

Viktiga detaljer:

- **Terminerad är inte avklippt.** Bara `terminated` stoppar bootstrap i målet. Tidsgränsen
  (`truncated`) gör det inte, eftersom landaren då inte nått ett riktigt slut.
- **Double DQN:** det aktiva nätverket väljer bästa handling, målnätverket värderar den.
- `__init__` sätter `torch.manual_seed(seed)` så att nätverkens startvikter blir reproducerbara.
  Agentens egen slumpgenerator och bufferten får oberoende strömmar.
- `state_dict(include_replay_buffer)` äger hela agentens tillstånd, även bufferten när den
  efterfrågas, så `Checkpoint` behöver inte känna till agentens inre delar.
- Agenten äger inte epsilon, episoder eller filer. `act(state, epsilon)` tar emot epsilon som
  argument, och det är `Trainer` som äger och sänker det.
- **Används av:** `evaluation`, `checkpoint`, `training`, `cli`.

### 4.5 `environment.py` – miljöhjälp

- `make_env(env_id, render_mode)`: skapar miljön.
- `env_dimensions(env)`: antal tillståndsvärden (8) och handlingar (4); vägrar kontinuerliga handlingar.
- **Används av:** `evaluation`, `training`, `cli`.

### 4.6 `evaluation.py` – utvärdering

- **`EvaluationResult`**: poängen för alla landningar, med `mean`, `std`, `lowest`, `highest`,
  `success_rate` (andel ≥ 200), `is_solved` (medel ≥ 200), `summary()` som text och
  `to_dict()` för `summary.json`. Gränsen 200 är konstanten `SUCCESS_SCORE`, Gymnasiums
  definition, och finns därför på ett enda ställe.
- `Evaluator.evaluate_with_transitions(agent)`: som `evaluate`, men lagrar även alla övergångar
  från landningarna och returnerar dem som en `Batch`. Det är data agenten aldrig lärt sig av
  (utvärderingens landningar är inte träningens), så förlusten på dem kallas **valideringsförlust**.
- **`GreedyPolicy`** (ett `Protocol`): allt en utvärdering kräver av en agent, nämligen
  `greedy_action(state)`. `DQNAgent` och `PpoPolicy` uppfyller det, så båda mäts med samma kod.
- **`Evaluator(env_id, episodes, seed, render_mode)`**: `evaluate(agent)` spelar landningarna
  med ren greedy-policy. Landning *i* får fröet `seed + i`, så samma agent ger samma resultat.
- **`EvaluationProtocol.for_run(env_id, seed, löpande, slutliga)`**: ett värdeobjekt med två
  Evaluators, `running` (10 landningar, frö + 10 000, väljer bästa modellen) och `final`
  (100 landningar, frö + 20 000, rapporterar resultatet). Frö-förskjutningarna
  (`EVAL_SEED_OFFSET`, `FINAL_EVAL_SEED_OFFSET`) finns bara här. `Trainer` och `PpoTrainer`
  använder samma protokoll, så DQN och PPO mäts på samma landningar.
- **Används av:** `training`, `ppo`, `cli`.

### 4.7 `checkpoint.py` – spara och läsa

- **`TrainingProgress`**: `episodes_done` och `epsilon`, det som loopen behöver minnas.
- **`Checkpoint`**: agentens inställningar, dimensioner, hela agenttillståndet (nätverk,
  optimerare, stegräknare och valfritt erfarenhetsminne) och progress.
  - `from_agent(agent, progress, include_replay_buffer)` tar en ögonblicksbild.
  - `save(path)` skriver via en temporär fil, så en avbruten sparning aldrig förstör en
    fungerande fil. Allt är tensorer och enkla värden, så `torch.load(weights_only=True)` räcker.
  - `load(path)` läser in. Checkpoints från tidigare kodversioner har ett annat format och
    går inte att läsa.
  - `restore_agent(seed)` bygger en färdig `DQNAgent`.
- `best.pt` sparas utan buffert (liten), `last.pt` med buffert (för att kunna fortsätta träna).
- **Används av:** `training`, `cli`.

### 4.8 `run_directory.py` – körningens mapp

- **`CsvLog`**: lägger till en rad i taget och stänger filen direkt. Filen och rubrikraden
  skapas först vid första raden, så att bara öppna en mapp aldrig ändrar den.
- **`RunDirectory`**: äger sökvägarna (`best.pt`, `last.pt`, `training.mp4`,
  `learning_curve.png`) och de två loggarna (`episodes.csv`, `evaluations.csv`).
  - `create(agent_config, training_config)` skapar mappen (aldrig över en befintlig) och
    skriver `config.json`. Den anropar `create_at(output_dir, run_name, configuration)`, som
    även PPO använder med egna inställningar.
  - `open_existing(path)` öppnar en befintlig körning och vägrar mappar utan `config.json`.
  - `log_episode(...)` och `log_evaluation(...)` skriver till loggarna, så att andra klasser
    inte behöver känna till `CsvLog`.
  - `write_summary(dict)` skriver `summary.json`.
- Konstanterna `EPISODE_COLUMNS`, `EVALUATION_COLUMNS` och `ROLLING_WINDOW` definierar
  loggarnas format på ett enda ställe.
- **Används av:** `training`, `ppo`, `plotting`, `cli`.

### 4.9 `video.py` – filmning av träningen

- **`TrainingVideo(env_id, path, every, fps, first_episode, last_episode)`**, en kontexthanterare.
- `wants(episode)`: filmar körningens första episod, därefter var `every`:e, och den sista.
  `every = 0` stänger av.
- `env`: filmmiljön (med `render_mode="rgb_array"`), skapad först när den behövs. Filmade
  episoder spelas i den, ofilmade i Trainers vanliga miljö, eftersom en miljö med
  `render_mode` stegar ungefär 2,5 gånger långsammare.
- `capture(caption)`: hämtar filmmiljöns bild, ritar bildtext (episod, steg, belöning,
  epsilon) med en font som klarar å/ä/ö och skriver bildrutan direkt till mp4-filen. Bildrutor hålls aldrig samlade i
  minnet. Filen skapas först vid första bildrutan.
- `seconds_spent` mäter tiden som filmningen tog, så att den kan redovisas.
- **Används av:** `training`.

### 4.10 `training.py` – träningsloopen

- **`Trainer(agent, config, run, progress)`** med `run()` som enda publika metod:
  1. sätter antal trådar, noterar starttid, bestämmer första och sista episod
  2. öppnar miljön och videon, kör `_train_episodes`, fångar Ctrl+C
  3. sparar `last.pt`, kör `_summarize`
- `_train_episodes`: väljer miljö per episod (filmmiljön om `video.wants(episode)`, annars
  den vanliga) och frö (filmade episoder får alltid `seed + episod`).
- `_play_episode`: ett helt försök, samlar belöning, steg och förluster, filmar om den får en video.
- `_finish_episode`: loggar, uppdaterar rullande medel, anropar `EpsilonSchedule.after_episode`
  (sänker epsilon bara om schemat är per episod). Loggad epsilon är värdet när episoden började,
  oavsett schema.
- Efter varje episod kontrollerar `_train_episodes` miljöstegsbudgeten (`max_env_steps`). När den
  är nådd utvärderas agenten en sista gång och träningen stoppar. Det gör att DQN kan tränas
  lika många steg som PPO.
- `_evaluate_and_checkpoint`: utvärderar med `evaluate_with_transitions`, mäter
  **valideringsförlusten** (på utvärderingens övergångar) och **minnesförlusten** (på
  `REPLAY_SAMPLE` = 2 048 jämnt fördelade övergångar ur erfarenhetsminnet), loggar båda i
  `evaluations.csv`, sparar `best.pt` om bäst *i den här körningen*, sparar `last.pt` och
  svarar om uppgiften är löst. Träningsförlusten är `mean_loss` i `episodes.csv`.
- `_summarize`: slututvärderar `best.pt` (eller aktuell agent om `best.pt` saknas), skriver
  `summary.json` med antal episoder, steg, tid och resultat.
- **`EpisodeResult`** (belöning, steg, medelförlust, epsilon vid start) och **`TrainingSummary`**
  är enkla värdeobjekt.
- **Används av:** `cli`.

### 4.11 `exploration.py` – epsilon-schemat

- **`EpsilonSchedule(end, decay, per)`**, oföränderlig. `after_step(epsilon)` och
  `after_episode(epsilon)` returnerar nästa epsilon: `max(end, epsilon * decay)` i den
  händelse som motsvarar `per` (`"step"` eller `"episode"`), annars oförändrat.
- **Inget eget tillstånd.** Nuvarande epsilon ligger kvar i `TrainingProgress.epsilon`, som
  redan sparas i checkpointen. Schemat tar emot det och ger tillbaka nästa värde, så det finns
  ingen andra kopia att hålla i synk, och checkpoint-formatet är oförändrat.
- `from_config(config)` bygger schemat ur `TrainingConfig`. Konstanterna `EPSILON_PER_EPISODE`
  och `EPSILON_PER_STEP` bor i `config.py` eftersom valideringen också använder dem.
- **Används av:** `training`.

### 4.12 `ppo.py` – PPO som jämförelse

- **Syfte:** mäta DQN mot PPO med samma miljö, samma utvärderingslandningar och samma
  urvalsregel. Själva algoritmen kommer från Stable-Baselines3 (valfritt beroende).
- **`PpoConfig`** (i `config.py`): standardvärdena är RL Baselines3 Zoos för `LunarLander-v3`
  (16 miljöer, 1024 steg per insamling, batch 64, 4 epoker, gamma 0,999, lambda 0,98,
  entropikoefficient 0,01, 1 000 000 steg).
- **`PpoPolicy(model)`**: gör en SB3-modell till en `GreedyPolicy` (deterministisk handling).
- **`BestModelKeeper`**: en SB3-callback som efter varje insamling utvärderar på 10 landningar
  (samma frö som DQN:s löpande utvärdering), loggar till `evaluations.csv` och sparar bästa
  modellen som `best.zip`.
- **`PpoTrainer.run()`**: tränar, sparar `last.zip`, slututvärderar `best.zip` på 100 nya
  landningar (samma frö som DQN:s slututvärdering) och skriver `summary.json` med samma nycklar
  som DQN-körningarna (`final_evaluation`, `env_steps`, `training_seconds`) plus
  `last_model_evaluation` för den sista modellen.
- `evaluations.csv` har kolumnen `env_steps` i stället för `episode`, eftersom PPO utvärderar
  per insamling och inte per episod.
- **Används av:** `cli` (importeras först vid kommandot `ppo`).

### 4.13 `plotting.py` – inlärningskurvan

- `plot_run(run)` läser CSV-loggarna och ritar belöning per episod, rullande
  medel, utvärderingar med felstaplar och epsilon. Använder backend `Agg` (ritar till fil).
- **Används av:** `cli`.

### 4.14 Jämförelsen: `run_data.py`, `comparison.py`, `experiment_catalog.py`, `comparison_plots.py`

- **Syfte:** ge alla körningar samma mått och samma diagram, så att en inställning från fas 2
  och en från fas 7 kan läsas på samma sätt. Förklaringen av varje diagram finns i
  [JAMFORELSE.md](JAMFORELSE.md).
- **`run_data.py`**: `RunLoader` läser en körningsmapp och ger en `RunData`: frö, slutpoäng, lyckade
  landningar, miljösteg, tid och den löpande utvärderingen som kurva i miljösteg. DQN-körningar
  (utvärdering per episod) och PPO-körningar (utvärdering per steg) kommer ut på samma form.
  Fortsatta körningar (`--resume`) får sin förälders steg, tid och kurva framför sina egna.
- **`comparison.py`** (generell motor): `Group` = körningar med samma inställning och olika frö,
  `Category` = en fråga, de grupper som besvarar den och den referens de jämförs mot
  (`reference_key`). `Overview.from_runs(runs_dir, groups, categories)` läser alla färdiga körningar
  (de utan `summary.json` hoppas över), och ger skillnad mot kategorins referens, ett exakt
  permutationstest (`exact_permutation_p`) och en tabell (`table()`). Kategorier vars referens
  saknas hoppas över (`comparable_categories`).
- **`experiment_catalog.py`** (kunskap om just den här laborationen): `default_groups()` och
  `default_categories()` är kartan över alla körningar. Där läggs nya körningar till. Motorn känner
  inte till några körningsnamn.
- **`comparison_plots.py`**: `plot_final_scores` (en prick per frö, ett block per kategori) och
  `plot_curves` (median över frö mot miljösteg, en ruta per kategori).
- Optimerarstudiens körningar (fas 11 och 12) är vanliga grupper i katalogen, med namn
  `exp11-<optimerare>-lr<takt>-s<frö>` (urval, frö 1–3) och `exp12-…-s9..16` (bekräftelse).
  `RunLoader` läser optimerare och inlärningstakt ur `config.json` (`RunData.optimizer`,
  `learning_rate`, tomt och NaN för PPO) och förlusterna som `RunData.losses`, en `LossCurves`
  med `train_loss`, `val_loss`, `replay_loss` och `train_reward`. `losses` är `None` för körningar
  som inte loggade förluster. Gruppens resultat (`GroupResult`) ger dem vidare som `optimizer`,
  `learning_rate` och `loss_median`. Bekräftelsen jämförs mot en egen referens
  (`FRESH_REFERENCE_KEY`, Adam på frö 9–16).
- **`OptimizerStage`** (i `experiment_catalog.py`): ett oföränderligt värdeobjekt med fas, frö och
  namnregler för ett steg i studien. `SELECTION` (fas 11, frö 1–3) och `CONFIRMATION` (fas 12, frö
  9–16) är de två instanserna. `run_prefix`, `group_key` och `group` bygger körningsnamn, gruppnyckel
  och `Group` på ett enda ställe, så urval och bekräftelse inte har varsin kopia av namnreglerna.
- `Overview.markdown_table()` ger samma rader som `table()` som markdowntabell med svenska
  decimaltecken (klistras in i `JAMFORELSE.md` avsnitt 5).
- **Används av:** `cli` (kommandot `compare`).

### 4.15 Optimerarna och studien: `optimizers.py`, `optimizer_demo.py`, `optimizer_study.py`

- **Syfte:** jämföra Adam med SGD, Momentum, Nesterov, AdaGrad och RMSProp, så att *bara*
  uppdateringsregeln skiljer. Planen, siffrorna och slutsatsen finns i
  [OPTIMERARE.md](OPTIMERARE.md) och [OPTIMERARE-SAMMANFATTNING.md](OPTIMERARE-SAMMANFATTNING.md).
- **`optimizers.py`**: `build_optimizer(kind, parameters, learning_rate)` slår upp en liten
  fabriksfunktion per `OptimizerKind`. Alla kommer från `torch.optim` med torchs standardvärden. Det
  enda som varierar mellan körningar är inlärningstakten. Momentum och Nesterov har fast 0,9
  (`MOMENTUM`), Adam har `fused=True` (se avsnitt 7). `LABELS` ger namnen som visas i diagram.
  `agent.py` använder `build_optimizer`, och en sparad checkpoint har optimerarens tillstånd, så
  `--resume` fortsätter med samma optimerare.
- **`optimizer_demo.py`**: kommandot `optimizer-demo` ritar optimerarna på tre små testlandskap i två
  dimensioner. Varje optimerare får sin bästa inlärningstakt *för landskapet*. Det är en demonstration
  av mekanismen, inte ett test av vad som är bäst i DQN.
- **`optimizer_study.py`**: analysen av studiens körningar, byggd på `GroupResult` från
  jämförelsemotorn. Kommandot `optimizer-study` skapar med den alla diagram och tabeller på en gång.
  Två klasser och några funktioner:

  | Del | Vad den gör |
  |---|---|
  | `OptimizerStudy(overview)` | äger studiens grupper (Adam, urvalet, bekräftelsen, Adam på nya frö), förhandsregeln för bekräftad (`confirmation_table`: positiv skillnad och p under `confirmation_limit`) och `write_all`, som skriver nio filer. Saknas en grupp får man `ValueError` som namnger den |
  | `GroupEvaluations` | en grupps loggade utvärderingar: `summary` (medianer över träningens senare hälft och `gap`) och `loss_score_correlation`. Både `loss_table` och `train_val_table` bygger på den, så raderna inte finns i två kopior |
  | `best_rate_per_optimizer`, `stage_two_candidates`, `confirmation_threshold` | förhandsregeln för vilka som bekräftas (högst 3, högst 10 poäng under Adam, gräns 0,05 delat på antalet) |
  | `plot_learning_rate_sweep` | slutpoäng mot inlärningstakt, en ruta per optimerare |
  | `plot_summary_scores` | bästa värde per optimerare i urval och bekräftelse, mot Adam |
  | `plot_loss_curves`, `plot_loss_against_score` | förlusterna och måtten mot miljösteg, och valideringsförlust mot poäng |
  | `loss_table`, `train_val_table` | förlust, poäng och sambandet (Spearman) i siffror |
  | `plot_train_val_comparison` | tränings-, minnes- och valideringsförlust sida vid sida per grupp |

- **Rättvisa i jämförelsen.** Grundinställningen (nätverk, `tau`, batch, epsilon, buffert) är
  justerad med Adam och ärvdes av de andra. Koden ger dem samma värden (en enda `AgentConfig` med
  byte av `optimizer` och `learning_rate`), så det är en egenskap hos *experimentet*, inte hos koden.
  Resultat: ingen optimerare bekräftades som bättre än Adam, och vi fortsätter med Adam 6,3e-4.
- Diagrammen delar sina hjälpare: `_figure_file` (en kontexthanterare som sparar figuren och
  alltid stänger den), `_draw_reference`, `_draw_finals` och `_draw_grouped_bars`. Etiketter som
  referensens namn och medel hämtas ur gruppen, inte skrivna i diagramtexten.
- **Används av:** `agent` (`build_optimizer`), `cli` (`optimizer-demo`, `optimizer-study`),
  `experiment_catalog` (`LABELS`, `OptimizerKind`).

### 4.16 `cli.py` – kommandoraden

| Kommando | Anropar |
|---|---|
| `train` | `RunDirectory.create` → `Trainer.run` → `plot_run` |
| `ppo` | `RunDirectory.create_at` → `PpoTrainer.run` (se 4.12) |
| `evaluate` | `Checkpoint.load(...).restore_agent` → `Evaluator.evaluate` |
| `plot` | `RunDirectory.open_existing` → `plot_run` |
| `compare` | `Overview.from_runs(…, default_groups(), default_categories())` → `table`, `markdown_table`, `plot_final_scores`, `plot_curves` (se 4.14) |
| `optimizer-demo` | `plot_demo` (se 4.15) |
| `optimizer-study` | `OptimizerStudy(overview).write_all` (se 4.15) |

`train` och `ppo` har inga egna flaggor för optimerarstudien: `--optimizer` och `--learning-rate`
skapas ur `AgentConfig` som alla andra.

- `_add_config_arguments` skapar en flagga per config-fält automatiskt. Nytt fält i
  `config.py` ger alltså en ny flagga utan extra kod.
- Vid `--resume` hämtas agentens inställningar från checkpointen. Ändrade agentflaggor
  ignoreras, och `_warn_about_ignored_agent_flags` säger till om det.

## 5. Data på disk

### 5.1 Filerna i `runs/<namn>/`

| Fil | Skrivs av | Innehåll |
|---|---|---|
| `config.json` | `RunDirectory.create` | agent- och träningsinställningar |
| `episodes.csv` | `Trainer._finish_episode` | belöning, steg, epsilon, medelförlust, rullande medel |
| `evaluations.csv` | `Trainer._evaluate_and_checkpoint` | utvärderingar utan utforskning, plus `val_loss` och `replay_loss` (körningar från före optimerarstudien, bland dem `exp9-ref`, och PPO-körningarna saknar de två kolumnerna) |
| `best.pt` | `Trainer` | bästa agenten i körningen (utan buffert) |
| `last.pt` | `Trainer` | senaste läget inklusive buffert |
| `training.mp4` | `TrainingVideo` | filmade träningsepisoder |
| `learning_curve.png` | `plot_run` | inlärningskurvan |
| `summary.json` | `Trainer._summarize` | episoder, steg, tid, slutresultat |

Kommandot `compare` skriver dessutom fyra filer direkt i `runs/` (inte i en körningsmapp):
`oversikt.csv` (en rad per grupp), `oversikt.md` (samma rader som markdowntabell),
`oversikt-slutpoang.png` och `oversikt-kurvor.png`. Kommandot `optimizer-study` skriver nio filer
`resultat/optimerare-*.png` och `.csv` (se 4.15). Hur de läses beskrivs i `JAMFORELSE.md`.

### 5.2 Vad som tas över vid `--resume`

Vikter, målnätverk, optimerare, stegräknare, erfarenhetsminne, epsilon och episodräknare.
Det som *inte* tas över är bästa utvärderingsvärde, loggar, rullande medel och
slumpgeneratorernas lägen: de gäller per körning. En återupptagen körning är därför
likvärdig men inte bit-för-bit identisk med en som aldrig avbröts.

## 6. Designprinciper

- **En uppgift per klass.** Agenten lär, Trainer styr, Evaluator mäter, RunDirectory vet
  var filerna ligger, TrainingVideo filmar.
- **Oföränderliga inställningar** som valideras vid skapandet.
- **Beroenden pekar inåt.** Kärnan känner inte till orkestreringen, vilket gör att agenten
  kan testas utan miljö.
- **Slumpen injiceras.** Agent, buffert och utvärdering får egna generatorer eller frö.
- **Inget onödigt.** Inget GPU-stöd (nätverket är för litet för att tjäna på det), ingen
  plugin-struktur, ingen konfigurationsfil utöver kommandoraden.

## 7. Prestandaval

Mätt på den här datorn (8 kärnor, CPU) med ett lärsteg på batch 64 och nätverk 8-64-64-4:

| Val | Mätning | Beslut |
|---|---|---|
| 1 PyTorch-tråd i stället för 4 | lärsteg ca 3,8 ms mot ca 6,5 ms | `torch_threads = 1` |
| `Adam(fused=True)` | bästa lärsteg ca 2,5 ms mot ca 4,1 ms | på. Mätt bara för Adam, de andra optimerarna (4.15) har torchs vanliga implementation |
| `lerp_` för målnätverket | ersätter två operationer per parameter med en | på |
| Inga GPU-anrop | nätverket är för litet | endast CPU |
| Ingen `render_mode` på träningsmiljön | 2 200–2 900 mot 5 500–7 300 steg/s för miljön ensam | filmmiljö skapas bara vid behov |

Mätningarna av lärsteget var brusiga eftersom datorn användes samtidigt, så siffrorna visar
riktning, inte exakta vinster. Hela träningen mättes också: 798–981 steg/s med en tråd mot
559–564 med fyra, och fyra samtidiga körningar gav ca 2 010 steg/s tillsammans (se
`TRANINGSLOGG.md`, avsnitt 5). En tråd har dessutom fördelen att flera träningar kan köras parallellt
utan att störa varandra.

## 8. Tester

| Fil | Verifierar |
|---|---|
| `test_replay_buffer.py` | överskrivning av äldsta, felhantering, spara/läsa bufferten |
| `test_agent.py` | Bellmanmål (terminerad/inte), Double DQN, mjuk uppdatering, att `terminated` lagras, uppvärmning, handlingsval, checkpoint inklusive att optimerare och inlärning överlever en återupptagning |
| `test_video.py` | vilka episoder som filmas, även för återupptagna körningar |
| `test_ppo.py` | att PPO-inställningar valideras, att `PpoPolicy` ger en vanlig handling och fungerar i `Evaluator`, och en hel liten PPO-körning som skriver `summary.json`, `best.zip`, `last.zip` och `evaluations.csv` |
| `test_comparison.py` | att DQN- och PPO-körningar läses till samma form (testkörningarna skapas med `RunDirectory`, så testet följer filformatet), att fortsatta körningar räknas från början, att pågående körningar hoppas över, att varje kategori jämförs mot sin egen referens, permutationstestet mot en handräkning och att `compare` skriver tabellen (även som markdown) och båda diagrammen |
| `test_evaluation.py` | statistiken i `EvaluationResult` och gränsen 200, `EvaluationProtocol`s två frö, att samma agent och frö ger samma poäng och att varje landning har eget frö |
| `test_run_directory.py` | att en körningsmapp aldrig återanvänds, att `CsvLog` skapar filen vid första raden och skriver rubriken en gång, och att `open_existing` vägrar en mapp som inte är en körning |
| `test_optimizers.py` | att varje `OptimizerKind` bygger och sänker en enkel förlust, att varje namn är den torch-optimerare det påstår, att SGD och Momentum följer sin uppdateringsregel räknad för hand, att agenten använder den inställda optimeraren och att checkpointen behåller den, att en gammal config utan fältet betyder Adam och att ett okänt namn avvisas |
| `test_optimizer_study.py` | att gruppresultat visar optimerare och inlärningstakt, förlusttabellerna och `GroupEvaluations`, att alla diagram skrivs och att en misslyckad ritning ändå stänger figuren, mekanismdemons spår, förhandsregeln för vilka som går vidare och `OptimizerStudy` på en hel studie i miniatyr (bekräftelseregeln, diagramposterna, att `write_all` skriver nio filer och felet när en grupp saknas) |
| `test_experiment_catalog.py` | att varje optimerare har tre skilda inlärningstakter med Adam som referens, och att studiens körningar får namn efter optimerare, takt och frö, och att bekräftelsekategorin har de tre kandidaterna (frö 9–16, namn `exp12-…`) mot sin referens, och att `OptimizerStage` namnger grupper efter prefix och frö |
| `test_exploration.py` | att epsilon sänks vid rätt händelse (steg eller episod), golvet, bygget ur inställningarna, ogiltig enhet, och att en hel körning per steg ger `decay` upphöjt till antalet steg i första episoden |
| `test_training_smoke.py` | en delad liten körning med video (filerna den skriver, `--resume` som fortsätter numrering och epsilon, `plot` och `evaluate`); att miljöstegsbudgeten stoppar träningen vid den episod som passerar den; att `plot` vägrar en mapp som inte är en körning; ogiltiga inställningar (en parametriserad test) |

Kör: `python -m pytest -q` (ca 25–60 s) och `python -m ruff check .`.

## 9. Kända begränsningar

- Samma frö ger jämförbara utvärderingar men inte bit-för-bit identisk träning.
- Utvärderingen på 10 landningar är bullrig (standardavvikelse mellan landningar i snitt 53–85 poäng per körning) och används både för
  att välja `best.pt` och för att avbryta träningen när uppgiften verkar löst. Det kan välja
  en tur snarare än en bättre agent. Slututvärderingen på 100 landningar är det pålitliga måttet.
- Epsilon sänks per episod som standard. Långa episoder (svävande lander) påverkar
  utforskningen då annorlunda än korta. `--epsilon-decay-per step` sänker i stället per steg
  (se 4.11).
- En återupptagen körning (`--resume`) seedar agentens slumpgeneratorer med samma frö som den
  ursprungliga körningen (`restore_agent(seed)`), så slumpströmmen för handlingsval och
  bufferturval börjar om från början. Det påverkar inte lagrade vikter eller buffert, men det är
  en liten oren detalj i fas 6 (längre träning). Inte åtgärdad, eftersom en ändring skulle göra
  fas 6 svårare att återskapa.
- Efter Ctrl+C körs slututvärderingen (100 landningar, ca en halv minut) ändå.
- Handlingsvalet går genom PyTorch för en enda vektor (ca 0,2–0,5 ms). En handskriven
  numpy-version vore snabbare men kräver kod som synkar vikterna, så den är inte gjord.
- Bara diskreta handlingar (DQN).
- Optimerarstudien är inte en helt rättvis jämförelse: grundinställningen (nätverk, `tau`, batch,
  epsilon, buffert) är justerad med Adam och ärvdes av de andra, och tre av de bästa
  inlärningstakterna låg i kanten av rutnätet. Dessutom bekräftades bara tre optimerare på nya
  frö (RMSProp och SGD föll bort enligt förhandsregeln). Beslutet (Adam 6,3e-4) bygger på att ingen
  skilde sig, inte på att Adam vann. Underlaget finns i
  [OPTIMERARE-SAMMANFATTNING.md](OPTIMERARE-SAMMANFATTNING.md), avsnitt 2.
- Körningarna före optimerarstudien (t.ex. `exp9-ref`) har inga förlustkolumner, så de saknar
  valideringsförlust och minnesförlust (`RunData.losses` är `None`).
- Körningar från tidigare kodversioner ligger i `runs/_arkiv/` och går inte att läsa med
  den här koden.

## 10. Det neurala nätverket och träningen, steg för steg

Det här avsnittet förklarar nätverket och träningen från grunden. Du behöver inte kunna något
om neurala nätverk i förväg. Varje begrepp förklaras först med ord, sedan med matematik, sedan
med var det finns i koden. Källor och hur säkra de är står i 10.12.

**Läsordning:** 10.1–10.2 förklarar idén, 10.3–10.4 visar nätverkets form och matematik,
10.5–10.9 förklarar träningen, 10.10 visar hur du följer den i filerna, 10.11 kopplar
matematiken till koden och 10.12 listar källorna.

### 10.1 Vad är ett neuralt nätverk?

Ett neuralt nätverk är en funktion med många inställbara tal. Du ger den tal (indata) och den
ger tillbaka tal (utdata). Hur den räknar styrs av de inställbara talen, som kallas
**parametrar** (vikter och bias). Innan träningen är de slumptal och nätverket gissar. Träning
betyder att justera parametrarna lite i taget så att svaren blir bättre.

Byggstenarna är bara tre:

| Byggsten | Vad den gör | Exempel |
|---|---|---|
| **Neuron** | Multiplicerar varje indata med en vikt, summerar, lägger till ett bias | `0,5·x₁ + 2·x₂ − 1` |
| **Lager** | Många neuroner bredvid varandra som alla ser samma indata | 64 neuroner |
| **Aktivering (ReLU)** | Sätter negativa tal till 0 och släpper igenom positiva | `ReLU(−3) = 0`, `ReLU(2) = 2` |

Varför behövs ReLU? Utan den blir flera lager i rad matematiskt samma sak som ett enda lager
(summor av summor är fortfarande summor). ReLU gör att nätverket kan beskriva böjda, mer
komplicerade samband. Det är en förklaring på allmän nivå. Beviset och de exakta villkoren
finns i läroböcker (se 10.12).

### 10.2 Vad ska nätverket göra här?

Landaren ser världen som **8 tal** (tillståndet `s`). Den kan göra **4 saker** (handlingar).
Nätverket får de 8 talen och ger tillbaka **4 tal**, ett per handling. Talet kallas **Q-värde**
och betyder: *hur mycket belöning kan jag räkna med att få från nu och framåt om jag gör just
den här handlingen och sedan fortsätter spela så gott jag kan.* Agenten väljer handlingen med
högst Q-värde.

| Plats | Betydelse | Intervall enligt Gymnasium |
|---|---|---|
| `s[0]` | läge i sidled (x) | −2,5 till 2,5 |
| `s[1]` | höjd (y) | −2,5 till 2,5 |
| `s[2]` | hastighet i sidled | −10 till 10 |
| `s[3]` | hastighet uppåt/nedåt | −10 till 10 |
| `s[4]` | vinkel | −2π till 2π |
| `s[5]` | vinkelhastighet | −10 till 10 |
| `s[6]` | vänster ben i kontakt (0 eller 1) | 0 till 1 |
| `s[7]` | höger ben i kontakt (0 eller 1) | 0 till 1 |

| Utdata | Handling |
|---|---|
| `Q[0]` | gör ingenting |
| `Q[1]` | tänd vänster sidomotor |
| `Q[2]` | tänd huvudmotorn |
| `Q[3]` | tänd höger sidomotor |

Belöningen kommer från miljön: närmare landningsplatsen, lägre fart och rakare ställning ger
plus, motorer kostar lite, +100 för säker landning och −100 för krasch. Minst 200 poäng på en
landning räknas som löst (Gymnasium: "at least 200 points"; koden använder ≥ 200). Alla uppgifter i tabellerna är från Gymnasiums dokumentation (se 10.12).

### 10.3 Nätverkets uppbyggnad

`build_q_network` ([network.py](../../lunar_lander/network.py)) bygger ett **fullt kopplat**
nätverk: varje neuron i ett lager är kopplad till varje neuron i lagret före. Standard har två
dolda lager (`hidden_layers = 2`) med `hidden_size` neuroner vardera.

**Lagerblock (storlekar för standard 64 och referens 256):**

```mermaid
flowchart LR
    S["Indata s<br/>8 tal"] --> L1["Lager 1: Linear<br/>8 → N"]
    L1 --> R1["ReLU"]
    R1 --> L2["Lager 2: Linear<br/>N → N"]
    L2 --> R2["ReLU"]
    R2 --> L3["Lager 3: Linear<br/>N → 4"]
    L3 --> Q["Utdata Q<br/>4 tal"]
```

N är `hidden_size`: 64 som standard och 256 i referensinställningen. Det sista lagret har ingen
ReLU, eftersom Q-värden ska kunna vara negativa och stora.

**Samma nätverk, men med varje koppling synlig (här med N = 4 för att ritningen ska rymmas):**

```mermaid
flowchart LR
    subgraph IN["Indata (8)"]
        direction TB
        s0["x"]
        s1["y"]
        s2["vx"]
        s3["vy"]
        s4["vinkel"]
        s5["vinkelhast."]
        s6["vänster ben"]
        s7["höger ben"]
    end
    subgraph H1["Dolt lager 1 (N neuroner, ReLU)"]
        direction TB
        a1(("a1")) ~~~ a2(("a2")) ~~~ a3(("..")) ~~~ a4(("aN"))
    end
    subgraph H2["Dolt lager 2 (N neuroner, ReLU)"]
        direction TB
        b1(("b1")) ~~~ b2(("b2")) ~~~ b3(("..")) ~~~ b4(("bN"))
    end
    subgraph OUT["Utdata Q (4)"]
        direction TB
        q0["Q: gör ingenting"]
        q1["Q: vänster motor"]
        q2["Q: huvudmotor"]
        q3["Q: höger motor"]
    end
    IN -- "8 × N vikter + N bias" --> H1
    H1 -- "N × N vikter + N bias" --> H2
    H2 -- "N × 4 vikter + 4 bias" --> OUT
```

Pilarna mellan rutorna står för *alla* kopplingar mellan två lager. Varje koppling är en vikt.

**Antal parametrar** (verifierat genom att räkna `p.numel()` i PyTorch):

| Lager | Vikter | Bias | Summa N = 64 | Summa N = 256 |
|---|---|---|---|---|
| 1: 8 → N | 8·N | N | 576 | 2 304 |
| 2: N → N | N·N | N | 4 160 | 65 792 |
| 3: N → 4 | N·4 | 4 | 260 | 1 028 |
| **Totalt** | | | **4 996** | **69 124** |

Formeln för två dolda lager är `8N + N + N² + N + 4N + 4 = N² + 14N + 4`. Kontroll: N = 64
ger 4 096 + 896 + 4 = 4 996. N = 256 ger 65 536 + 3 584 + 4 = 69 124. Båda stämmer med
PyTorch. Den som vill veta hur form och antal parametrar påverkar resultatet hittar mätningarna
i [KALLKRITIK-OPTIMERING.md](KALLKRITIK-OPTIMERING.md), avsnitt 4.2.

**Två exemplar.** Agenten har två nätverk med exakt samma form: det **aktiva** nätverket
(`online_network`, parametrar θ) som tränas och väljer handlingar, och **målnätverket**
(`target_network`, parametrar θ⁻) som bara används för att räkna ut facit. Varför, förklaras i 10.7.

### 10.4 Matematiken för ett nätverksanrop (framåtpass)

Skrivet med tillståndet `s` som en kolumnvektor med 8 tal:

$$
\begin{aligned}
z_1 &= W_1 s + b_1, & h_1 &= \operatorname{ReLU}(z_1) = \max(0, z_1) \\
z_2 &= W_2 h_1 + b_2, & h_2 &= \operatorname{ReLU}(z_2) \\
Q(s;\theta) &= W_3 h_2 + b_3
\end{aligned}
$$

| Symbol | Betydelse | Storlek |
|---|---|---|
| $s$ | tillståndet (indata) | 8 |
| $W_1, W_2, W_3$ | viktmatriser | $N \times 8$, $N \times N$, $4 \times N$ |
| $b_1, b_2, b_3$ | bias | $N$, $N$, $4$ |
| $h_1, h_2$ | dolda lagrens utdata | $N$ |
| $Q(s;\theta)$ | fyra Q-värden | 4 |
| $\theta$ | alla $W$ och $b$ tillsammans | 4 996 eller 69 124 tal |

(PyTorch lagrar vikterna som matriser med form `(ut, in)` och räknar `x·Wᵀ + b`, vilket är
samma sak som formlerna ovan för en rad tillstånd i taget.)

**Räkneexempel med små tal** (ett mini-nätverk 2 → 2 → 1 så att du kan räkna med):

- Indata $s = (1,\,-2)$
- Lager 1: $W_1 = \begin{pmatrix} 1 & 0{,}5 \\ -1 & -1 \end{pmatrix}$, $b_1 = (0,\,1)$
- $z_1 = (1\cdot1 + 0{,}5\cdot(-2) + 0,\; -1\cdot1 + (-1)\cdot(-2) + 1) = (0,\,2)$
- $h_1 = \operatorname{ReLU}(0,\,2) = (0,\,2)$
- Utlager: $W_2 = (1,\ 0{,}5)$, $b_2 = 0{,}1$, så $Q = 1\cdot0 + 0{,}5\cdot2 + 0{,}1 = 1{,}1$

Det är hela beräkningen. Landarens nätverk gör exakt detta, bara med större matriser.

**Startvärden.** Innan träning slumpas varje vikt och bias likformigt i $[-k,\,k]$ med
$k = 1/\sqrt{\text{antal indata till lagret}}$. Det är PyTorchs standard för `nn.Linear`
(kontrollerat i dokumentationen och genom att mäta största vikten i ett nytt nätverk:
0,3524 mot gränsen $1/\sqrt8 = 0{,}3536$). Seed sätts med `torch.manual_seed`, så samma frö ger
samma startvikter.

### 10.5 Hur en handling väljs

1. Tillståndet $s$ går in i det aktiva nätverket och ger fyra Q-värden.
2. **Epsilon-greedy:** med sannolikheten $\varepsilon$ väljs en slumpmässig handling, annars
   $a = \arg\max_a Q(s,a;\theta)$, alltså handlingen med högst Q-värde.

Varför slump? I början vet nätverket ingenting och kan inte gissa vilka handlingar som lönar
sig. Utan slump skulle agenten upprepa samma dåliga rörelser och aldrig upptäcka något bättre.
$\varepsilon$ börjar på 1 (ren slump) och sänks till ett golv, antingen efter varje episod
eller efter varje steg (`epsilon_decay_per`, se 4.11). I koden: `DQNAgent.act` och
`EpsilonSchedule`.

### 10.6 Vad nätverket ska lära sig: Bellmans ekvation

Att Q-värdet är "all framtida belöning" kan sägas rekursivt: *belöningen jag får nu, plus
Q-värdet för bästa handling i nästa tillstånd, lite nedtonat*. Det kallas **Bellmans
ekvation**. Det nedtonade framtidsvärdet styrs av $\gamma$ (`gamma = 0,99`): en belöning ett
steg bort räknas till 99 %, två steg bort till 98 % och så vidare.

För varje sparad övergång $(s, a, r, s', d)$ bygger vi ett **mål** $y$, ett facit för vad
$Q(s,a)$ borde ha varit:

$$
y \;=\; r \;+\; \gamma\,(1-d)\; Q\big(s',\; a^{*};\, \theta^{-}\big),
\qquad a^{*} = \arg\max_{a'} Q(s', a';\, \theta)
$$

| Symbol | Betydelse |
|---|---|
| $r$ | belöningen i steget |
| $d$ | 1 om landaren nått ett riktigt slut (`terminated`: landat och blivit stillastående eller kraschat, men också om den lämnar bilden i sidled), annars 0. Tidsgränsen (`truncated`) räknas inte hit |
| $\theta$ | aktivt nätverk, **väljer** bästa handling $a^{*}$ i nästa tillstånd |
| $\theta^{-}$ | målnätverket, **värderar** den handlingen |
| $1-d$ | efter ett riktigt slut finns ingen framtid, så målet blir bara $r$ |

Att det aktiva nätverket väljer och målnätverket värderar kallas **Double DQN**. Det minskar en
känd tendens hos vanlig DQN att överskatta Q-värden. Med `--no-double-dqn` blir det i stället
$\max_{a'} Q(s',a';\theta^{-})$. Tidsgränsen (`truncated`) sätter *inte* $d = 1$, eftersom
landaren då inte nått ett riktigt slut och framtiden finns kvar. I koden:
`DQNAgent.compute_targets`.

**Räkneexempel.** $r = 1{,}5$, $\gamma = 0{,}99$, målnätverket värderar nästa tillstånd till 10:

- Vanligt steg ($d=0$): $y = 1{,}5 + 0{,}99 \cdot 10 = 11{,}4$
- Landningen är slut ($d=1$): $y = 1{,}5$

### 10.7 Själva inlärningen: förlust, gradient, optimerare

Ett lärsteg tar $B$ slumpade övergångar (`batch_size`: 64 standard, 128 i referensen) och gör:

**1. Förutsägelse.** Nätverket räknar $Q(s_i, \cdot\,;\theta)$ och vi plockar ut Q-värdet för just
den handling $a_i$ som faktiskt gjordes (`gather`). De tre andra utdata får ingen rättning av
den här övergången.

**2. Fel och förlust.** Felet är $\delta_i = Q(s_i,a_i;\theta) - y_i$. Förlusten är **Huber**,
som är en kvadrat för små fel och en rät linje för stora, så att enstaka extrema mål inte
slår sönder inlärningen:

$$
\mathcal{L}(\theta) = \frac1B \sum_{i=1}^{B} \ell(\delta_i),
\qquad
\ell(\delta)=\begin{cases}\tfrac12\delta^2 & |\delta|<1\\ |\delta|-\tfrac12 & \text{annars}\end{cases}
$$

Exempel: förutsagt 9,0 och mål 11,4 ger $\delta = -2{,}4$, och $\ell = 2{,}4 - 0{,}5 = 1{,}9$. Koden
använder `smooth_l1_loss` med standardvärdet $\beta = 1$, som enligt PyTorchs dokumentation är
samma sak som Huber med $\delta = 1$.

**3. Gradient (baklängespasset).** Frågan är: *om jag ändrar den här vikten en aning, hur mycket
ändras förlusten?* Svaret för alla parametrar samtidigt kallas **gradienten**
$\nabla_\theta \mathcal{L}$ och räknas ut med **backpropagation**, som är kedjeregeln från
envariabelsanalysen tillämpad lager för lager bakifrån. Tänk dig att du står i dimma i en
backe och känner efter åt vilket håll marken lutar. Gradienten är lutningen, och du vill gå
nedåt (mot lägre förlust). I koden: `loss.backward()`.

**4. Klippning.** Om gradientens längd $\lVert g\rVert$ är större än $c$ (`gradient_clip = 10`)
skalas den ned: $g \leftarrow g \cdot \min\!\big(1,\, c/\lVert g\rVert\big)$. Det hindrar ett enda
konstigt exempel från att kasta iväg parametrarna.

**5. Optimerarsteget (Adam).** Enklaste regeln är $\theta \leftarrow \theta - \eta g$ med
inlärningstakten $\eta$ (`learning_rate`, 5·10⁻⁴ standard och 6,3·10⁻⁴ i referensen). Adam gör
en förfinad version: den håller löpande medelvärden av gradienten $m$ och av gradientens kvadrat
$v$ och tar steget

$$
\theta \leftarrow \theta - \eta\,\frac{\hat m}{\sqrt{\hat v}+\epsilon}
$$

($\hat m$ och $\hat v$ är medelvärdena efter en korrektion för att de börjar på noll). Resultatet
är att varje parameter får ett steg som är anpassat efter hur stor och hur jämn dess gradient
brukar vara.

**Fem andra optimerare.** Koden kan byta ut Adam (`--optimizer`, se 4.15). De skiljer sig bara i
hur gradienten $g$ blir ett steg:

| Optimerare | Steget (förenklat, per vikt) |
|---|---|
| SGD | $\theta \leftarrow \theta - \eta\,g$ |
| Momentum | $v \leftarrow 0{,}9\,v + g$, sedan $\theta \leftarrow \theta - \eta\,v$ |
| Nesterov | som momentum, men gradienten tas där hastigheten är på väg |
| AdaGrad | steget delas med roten ur summan av alla tidigare $g^2$ |
| RMSProp | steget delas med roten ur ett glidande medel av $g^2$ |

Jag mätte alla sex på samma uppgift. Resultatet: ingen slog Adam, så Adam med $\eta = 6{,}3\cdot10^{-4}$
behålls. Det som betyder mest är inlärningstakten, inte optimeraren (inom en optimerare 25–128
poäng mellan tre värden, mellan optimerarnas bästa 22). Siffror och förbehåll i
[OPTIMERARE-SAMMANFATTNING.md](OPTIMERARE-SAMMANFATTNING.md). Formlerna är förenklade bilder av
`torch.optim`-implementationerna, som har fler detaljer (t.ex. korrektion av startvärden). Källor
till optimerarna (Ruder 2016, Kingma & Ba 2015) och vad jag faktiskt läste står i
[KALLKRITIK-OPTIMERING.md](KALLKRITIK-OPTIMERING.md), avsnitt 4.11 och 8.

**6. Mjuk uppdatering av målnätverket.** Efter varje lärsteg flyttas målnätverket en liten bit
mot det aktiva:

$$
\theta^{-} \leftarrow (1-\tau)\,\theta^{-} + \tau\,\theta
$$

Med $\tau = 0{,}001$ (standard) tar det omkring tusen lärsteg innan målnätverket i praktiken har
följt med, med $\tau = 0{,}016$ (referensen) omkring 60. Den siffran är min överslagsräkning
($1/\tau$), inte ett mått från träningen. Varför ett separat målnätverk? Om samma nätverk både
gav gissningen och facit skulle facit flytta sig varje gång vi rättade gissningen, som att
försöka träffa en måltavla som rör sig varje gång du siktar. Det långsamt följande målnätverket
håller facit relativt stilla en stund. I koden: `DQNAgent._learn` och `_soft_update_target`.

### 10.8 Erfarenhetsminnet: varför man inte lär direkt av det som just hände

Varje steg sparas som $(s, a, r, s', d)$ i `ReplayBuffer` (standard 100 000 platser, referensen
50 000; när det är fullt skrivs de äldsta över). Lärsteget slumpar ur minnet i stället för att
använda det senaste steget, av två skäl:

1. Efterföljande steg är nästan likadana (landaren har knappt flyttat sig). Att träna på dem i
   följd är som att läsa samma mening femtio gånger. Slumpade exempel från hela minnet är mer
   varierade.
2. Samma erfarenhet kan användas många gånger, vilket sparar dyra miljösteg.

Lärandet startar först när minnet har minst `warmup_steps` (1 000) övergångar, och sker sedan
vart `learn_every` (4:e) steg.

### 10.9 Hela träningen i ett diagram

**Ett miljösteg och ett lärsteg:**

```mermaid
flowchart TD
    A["Tillstånd s"] --> B["Aktivt nätverk ger Q-värden"]
    B --> C{"Slumptal < epsilon?"}
    C -- ja --> D["Slumpad handling"]
    C -- nej --> E["Handling med högst Q"]
    D --> F["Miljön ger r, s', terminated"]
    E --> F
    F --> G["Spara s, a, r, s', d i erfarenhetsminnet"]
    G --> H{"Minnet >= warmup och steg delbart med 4?"}
    H -- nej --> A
    H -- ja --> I["Slumpa B övergångar"]
    I --> J["Mål y: aktivt väljer handling, målnätverket värderar"]
    I --> K["Förutsägelse Q för gjord handling"]
    J --> L["Huber-förlust mellan Q och y"]
    K --> L
    L --> M["Gradient via backpropagation"]
    M --> N["Klipp gradient till längd 10"]
    N --> O["Adam uppdaterar aktivt nätverk"]
    O --> P["Målnätverket flyttas tau mot aktivt"]
    P --> A
```

**Vilka tal som går vart i ett lärsteg:**

```mermaid
flowchart LR
    BUF[("Erfarenhetsminne")] -- "B övergångar" --> ST["s, a"]
    BUF -- "B övergångar" --> NX["r, s', d"]
    ST --> ON1["Aktivt nätverk θ"]
    ON1 --> PRED["Q(s,a)"]
    NX --> ON2["Aktivt nätverk θ<br/>väljer a*"]
    NX --> TG["Målnätverk θ⁻<br/>värderar a*"]
    ON2 --> TG
    TG --> Y["Mål y = r + γ(1-d)·Q"]
    PRED --> LOSS["Huber-förlust"]
    Y --> LOSS
    LOSS -- "gradient bara till θ" --> ON1
    ON1 -. "tau-steg efter varje lärsteg" .-> TG
```

Observera pilen från förlusten: bara det aktiva nätverket rättas. Målnätverket har
`requires_grad_(False)` och får bara ändras via den mjuka uppdateringen.

### 10.10 Så följer du träningen

Två saker går att mäta i en körning: hur agenten spelar *under* träning (med slump) och hur den
spelar *utan* slump vid utvärdering. Filerna ligger i `runs/<namn>/` (se avsnitt 5).

| Vad du vill veta | Var du tittar | Hur det läses |
|---|---|---|
| Hur går det i träningen? | `episodes.csv`, kolumnen med rullande medel (100 episoder) | Stiger när agenten blir bättre. Ligger lägre än utvärderingen eftersom slumphandlingar ingår. |
| Hur mycket slump finns kvar? | kolumnen `epsilon` | Sjunker från 1 till golvet. Värdet är det som gällde när episoden började. |
| Hur bra är agenten på riktigt? | `evaluations.csv` (10 landningar utan slump var 50:e episod) | Medelvärde över 200 räknas som löst, men 10 landningar är brusigt. |
| Det pålitliga slutbetyget | `summary.json`, `final_evaluation` (100 landningar med `best.pt`) | Det mått som används i alla jämförelser. |
| Går inlärningen alls? | `mean_loss` i `episodes.csv` (träningsförlust) | Se varningen nedan. |
| Lär sig nätverket något som håller utanför minnet? | `val_loss` och `replay_loss` i `evaluations.csv` | Valideringsförlusten är mätt på utvärderingens egna landningar, minnesförlusten på ett jämnt urval ur erfarenhetsminnet. Se varningen nedan. |
| Hela förloppet | `learning_curve.png` och `training.mp4` | Videon visar hur landningen ser ut vid olika tidpunkter. |

**Varning om förlusten.** Förlusten är *inte* ett mått på hur bra agenten är. Målet $y$ byggs av
nätverket självt och flyttar sig när nätverket förbättras. Därför kan förlusten stiga även när
agenten blir bättre, och ett lågt värde säger inget om landningsförmåga. Använd belöningen och
utvärderingen för att bedöma framsteg, och förlusten bara för att upptäcka haverier (värden som
exploderar eller blir `nan`). Det här är en logisk följd av hur målet byggs.

**Mätt i optimerarstudien** (OPTIMERARE-SAMMANFATTNING.md, avsnitt 4): valideringsförlusten
ligger *under* tränings- och minnesförlusten (kvot 0,75–0,82), så det finns ingen tydlig
överanpassning. Sambandet mellan valideringsförlust och poäng är ca −0,02 bland de bästa
inställningarna, och SGD har dubbelt så hög förlust som Adam men bara 17 poäng lägre poäng. Förlusten
kan varna för helt misslyckade körningar (värden runt 1,7) men inte rangordna bra körningar.
Mätt på 16 grupper från studien, och bara på LunarLander.

**Ett konkret exempel på omfattningen.** Referenskörningen `exp1-ref-s1` (`summary.json`) tog
401 632 miljösteg på 1 000 episoder. Lärsteg tas vid varje fjärde steg efter uppvärmningen:
⌊401 632 / 4⌋ − ⌊999 / 4⌋ = 100 408 − 249 = **100 159 lärsteg**. Varje lärsteg tittar på 128
övergångar, alltså cirka 12,8 miljoner (återanvända) exempel, och ändrar 69 124 parametrar
ett litet steg. Siffrorna är uträknade ur loggen, inte uppmätta direkt.

### 10.11 Koppling till koden

| Matematik | Kod |
|---|---|
| Nätverket $Q(s;\theta)$, lager och ReLU | `build_q_network` i [network.py](../../lunar_lander/network.py) |
| Två nätverk, $\theta$ och $\theta^{-}$ | `DQNAgent.__init__` i [agent.py](../../lunar_lander/agent.py) |
| Epsilon-greedy | `DQNAgent.act`, `greedy_action` |
| Sänkning av epsilon | `EpsilonSchedule` i [exploration.py](../../lunar_lander/exploration.py) |
| Erfarenhetsminnet | `ReplayBuffer.add`, `sample` i [replay_buffer.py](../../lunar_lander/replay_buffer.py) |
| Målet $y$ (Double DQN) | `DQNAgent.compute_targets` |
| Förlust, backpropagation, klippning, Adam | `DQNAgent._learn` |
| $\theta^{-}\leftarrow(1-\tau)\theta^{-}+\tau\theta$ | `DQNAgent._soft_update_target` (`lerp_`) |
| När ett lärsteg tas | `DQNAgent._should_learn` |
| Episodloopen, loggning, utvärdering | `Trainer` i [training.py](../../lunar_lander/training.py) |

### 10.12 Källor och källkritik

Statusen visar vad jag faktiskt har kontrollerat. **Hämtad** betyder att jag läste sidan själv i
det här arbetet. **Från minnet** betyder att jag citerar vad verket är känt för, utan att ha
öppnat det nu. Den som ska citera ett sådant verk i en rapport bör slå upp det först.

| Källa | Används för | Typ | Status |
|---|---|---|---|
| Gymnasium: Lunar Lander (gymnasium.farama.org/environments/box2d/lunar_lander) | de 8 tillståndstalen, 4 handlingarna, belöning, gräns 200 | Officiell dokumentation | Hämtad |
| PyTorch: `torch.nn.Linear` (docs.pytorch.org) | startvärden $U(-k,k)$, $k=1/\sqrt{\text{in}}$ | Officiell dokumentation | Hämtad |
| PyTorch: `torch.nn.SmoothL1Loss` (docs.pytorch.org) | formeln, och att den är Huber med $\delta=\beta$ | Officiell dokumentation | Hämtad |
| Lillicrap m.fl. (2016), *Continuous control with deep reinforcement learning*, arXiv:1509.02971, ICLR 2016 | mjuk uppdatering av målnätverk (`tau`) | Konferensartikel | Hämtad: mjuk uppdatering $\theta' \leftarrow \tau\theta + (1-\tau)\theta'$ med $\tau \ll 1$. Värdet $\tau = 0{,}001$ såg jag bara i en sammanfattning, och ICLR 2016 är från minnet. |
| van Hasselt, Guez, Silver (2016), *Deep Reinforcement Learning with Double Q-learning*, arXiv:1509.06461, AAAI 2016 | Double DQN | Konferensartikel | Hämtad: målet $Y = R + \gamma\, Q(S', \operatorname{argmax}_a Q(S',a;\theta), \theta^-)$, där målnätverket i artikeln är en hård kopia |
| Mnih m.fl. (2015), *Human-level control through deep reinforcement learning*, Nature 518, 529–533 | DQN: erfarenhetsminne, målnätverk, Q-värden som mål | Tidskriftsartikel | Hämtad: målnätverket klonas var $C$:e uppdatering och felet klipps till $[-1, 1]$. Volym och sidor är från minnet. |
| Mnih m.fl. (2013), *Playing Atari with Deep Reinforcement Learning*, arXiv:1312.5602 | första DQN-versionen | Förtryck | Hämtad (titel, författare, NIPS Deep Learning Workshop 2013) |
| Kingma, Ba (2015), *Adam: A Method for Stochastic Optimization*, arXiv:1412.6980, ICLR 2015 | Adam | Konferensartikel | Hämtad (sammanfattningssidan) |
| Huber (1964), *Robust Estimation of a Location Parameter*, Annals of Mathematical Statistics 35(1) | Huber-förlusten | Tidskriftsartikel | Från minnet |
| Pascanu, Mikolov, Bengio (2013), *On the difficulty of training recurrent neural networks*, ICML, arXiv:1211.5063 | gradientklippning | Konferensartikel | Hämtad (sammanfattningssidan: föreslår normklippning). Att det var ICML är från minnet. |
| Lin (1992), *Self-improving reactive agents based on reinforcement learning, planning and teaching*, Machine Learning 8 | erfarenhetsminne (replay) | Tidskriftsartikel | Från minnet |
| Rumelhart, Hinton, Williams (1986), *Learning representations by back-propagating errors*, Nature 323 | backpropagation | Tidskriftsartikel | Från minnet |
| Nair, Hinton (2010), *Rectified Linear Units Improve Restricted Boltzmann Machines*, ICML | ReLU | Konferensartikel | Från minnet |
| Sutton, Barto (2018), *Reinforcement Learning: An Introduction*, 2:a uppl. | Bellman-ekvationen, begreppen Q-värde och epsilon-greedy, och problemet att kombinera funktionsapproximation, bootstrapping och off-policy ("den dödliga triaden") | Lärobok, fritt tillgänglig från författarna | Hämtad: Bellmans optimalitetsekvation för $q_*$ (kapitel 3, "Optimal Policies and Optimal Value Functions"), läst i utkastet till andra upplagan. Avsnittet om den dödliga triaden är från minnet (avsnitt 11.3 i den tryckta utgåvan enligt min kännedom). |

**Vad källorna stöder och inte stöder:**

- **Samma idé, annan skala.** Mnih m.fl. (2015) tränade ett faltningsnätverk på Atari-bilder och
  kopierade målnätverket *hårt* med jämna mellanrum. Här används ett litet fullt kopplat
  nätverk på åtta tal och en *mjuk* uppdatering. Det senare tar jag från Lillicrap m.fl., som
  skrev om kontinuerlig styrning, inte om DQN. Att kombinationen fungerar på LunarLander
  stöds av mina egna mätningar (avsnitt 4 i KALLKRITIK-OPTIMERING.md), inte av någon av
  artiklarna.
- **Lagerantal och bredd är konvention, inte härledda.** Att ta två dolda lager med 64 neuroner
  är ett vanligt val, inte ett som någon källa bevisar vara det bästa. I mina körningar gav 256
  troligen något bättre resultat än 64, medan 128 och 512 inte gick att skilja från 256.
- **Ingen garanti för att träningen konvergerar.** DQN kombinerar tre ingredienser (ett
  nätverk som approximerar funktionen, mål som byggs av nätverket självt, och inlärning från
  gammal data) som i teorin kan ge instabilitet. Därför varierar resultaten mellan frö, och
  därför används flera frö i jämförelserna.
- **Förklaringarna är mina förenklingar.** Liknelserna (neuron som viktad summa, dimma i en
  backe, rörlig måltavla) är pedagogiska bilder, inte definitioner. De matematiska formlerna
  och koden är det som gäller.
- **Siffror som är mina egna uträkningar:** parameterantalen (kontrollerade mot PyTorch),
  antalet lärsteg i exemplet (räknat ur `summary.json`) och tumregeln $1/\tau$.
