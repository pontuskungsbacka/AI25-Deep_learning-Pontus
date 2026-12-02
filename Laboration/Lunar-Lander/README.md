# Lunar Lander med DQN

| Otränad (slumpade startvikter) | Tränad (1 000 000 steg) |
|---|---|
| ![Otränad modell, tre landningar](resultat/landning-otranad.gif) | ![Slutmodellen, samma tre landningar](resultat/landning.gif) |

*Samma nätverk, samma tre landningar (frö 2 000 000–2 000 002, de första i rapportserien) och samma
sätt att välja handling: den handling nätverket värderar högst. Till vänster är nätverket som det
såg ut innan träningen, med slumpade startvikter. Det väljer huvudmotorn i större delen av stegen
och landar aldrig: över alla 300 landningar i rapportserien är medelpoängen −551 och den bästa
landningen −278. Till höger är slutmodellen. Landningarna är inte utvalda efter hur de gick: två
landar med över 300 poäng och den tredje är modellens sämsta av 300 landningar (61 poäng, under
gränsen 200 för en lyckad landning).*

En DQN-agent (Deep Q-Network) i PyTorch som lär sig landa i `LunarLander-v3` från Gymnasium.
Projektet innehåller koden, 99 tester, den tränade modellen, de sammanställda resultaten och en
dokumentation av hela vägen dit: vad som testades, vad som visade sig spela roll och vad som inte
går att påstå.

**Slutmodellen** (`models/dqn-1m-seed3.pt`) är en DQN tränad i 1 000 000 miljösteg. På 300 nya
landningar som varken träning eller modellval hade sett fick den **284,1 poäng i medel**
(standardavvikelse 22,4), och 99,7 % av landningarna nådde minst 200 poäng.

## Börja här

| Vill du… | Titta på |
|---|---|
| förstå hela förloppet och motiveringarna | [docs/PROCESSEN.md](docs/PROCESSEN.md) |
| se den tränade modellen | [models/](models/) (`dqn-1m-seed3.pt`, med `config.json` och `summary.json`) |
| se resultaten | [resultat/](resultat/) (diagram och tabeller), främst `oversikt-slutpoang.png` |
| läsa koden | [lunar_lander/](lunar_lander/), översikt i [docs/detaljer/ARKITEKTUR.md](docs/detaljer/ARKITEKTUR.md) |
| förstå idén steg för steg | `DQN-steg-for-steg.ipynb` |
| kontrollera att allt fungerar | `python -m pytest -q` (99 tester) |

## Resultat i korthet

Poängen är medel över 100 landningar. En landning är lyckad vid minst 200 poäng.

| Fråga | Svar | Stöd |
|---|---|---|
| Referensinställningar mot projektets första inställningar (fem frö vardera) | 263,6 mot 213,6 | starkt |
| Snabbt målnätverk (`tau` 0,016 mot 0,001) | +27,0 poäng (p 0,005) | starkt |
| Större nätverk (256 mot 64 neuroner per lager) | +13,6 poäng (p 0,11) | svagt |
| Batch, epsilon, inlärningstakt, buffert, Double DQN | ingen skillnad som går att skilja från slump (−5 till +8 poäng) | måttligt |
| Annan optimerare än Adam (SGD, Momentum, Nesterov, AdaGrad, RMSProp) | ingen bekräftad vinst, Adam behölls | måttligt |
| PPO (Stable-Baselines3) mot DQN med samma steg | DQN:s bästa kontrollpunkt 278,5 mot PPO 251,1, men DQN:s sista modell 258,9 skiljer sig inte från PPO | se förbehåll |

"Stöd" anger hur säkert resultatet är, inte hur stort det är. Alla jämförelser bygger på åtta frö
per inställning, om inget annat anges, och på exakta permutationstest. Förbehållen (DQN är
justerad här, PPO inte; resultaten gäller en dator och en miljöversion) står i
[docs/PROCESSEN.md](docs/PROCESSEN.md) avsnitt 6.

![Slutpoäng per inställning](resultat/oversikt-slutpoang.png)

## Installation

Koden är testad med Python 3.12 på Windows 11 (endast CPU). Från den här mappen:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Med `uv` går det att göra detsamma med `uv pip install -r requirements.txt`. Versionerna i
`requirements.txt` är pinnade till de som koden är testad med. `gymnasium[box2d]` behöver ibland
`swig` och ett C++-byggverktyg om det inte finns ett färdigt paket för din Python-version.

Kontrollera installationen:

```powershell
python -m pytest -q      # 99 tester, ca 1,5 minut
python -m ruff check .
```

## Använda modellen

Utvärdera slutmodellen. Kommandot nedan spelar samma 300 landningar som rapportserien och ger
exakt `medel 284.1 ± 22.4 | min 60.6 | lyckade 100%` (99,7 % avrundas till 100 %):

```powershell
python -m lunar_lander evaluate models\dqn-1m-seed3.pt --episodes 300 --seed 2000000
```

Titta på landningarna i ett fönster, eller gör om de två GIF-filerna ovan (`landning.gif` och
`landning-otranad.gif`):

```powershell
python -m lunar_lander evaluate models\dqn-1m-seed3.pt --episodes 5 --render
python -m scripts.skapa_gif
```

Modellfilen innehåller bara nätverkens vikter och inställningar och läses med
`torch.load(..., weights_only=True)`, alltså utan att köra någon kod.

## Träna och återskapa

Slutmodellen tränades med exakt detta kommando (tar ca 2 h 46 min på CPU, mer om flera träningar
körs samtidigt):

```powershell
python -m lunar_lander train --run-name slutmodell --seed 3 --hidden-size 256 --batch-size 128 --buffer-capacity 50000 --learning-rate 6.3e-4 --tau 0.016 --epsilon-decay 0.98 --epsilon-end 0.1 --episodes 100000 --max-env-steps 1000000 --no-stop-when-solved
```

Samma frö ger samma antal steg på samma dator, men inte nödvändigtvis bit-för-bit samma modell på
en annan. Poängen blir därför lika, inte identiska. Övriga kommandon:

```powershell
python -m lunar_lander train                      # standardinställningar, 800 episoder
python -m lunar_lander train --help               # alla inställningar
python -m lunar_lander train --resume runs\slutmodell\last.pt --episodes 500 --run-name slutmodell-2
python -m lunar_lander train --optimizer rmsprop --learning-rate 3e-4
python -m lunar_lander ppo                        # PPO (Stable-Baselines3) som jämförelse
python -m lunar_lander plot runs\slutmodell       # inlärningskurvan
```

Varje körning får en egen mapp under `runs/` (ignoreras av Git):

| Fil | Innehåll |
|---|---|
| `config.json` | exakta inställningar |
| `episodes.csv` | belöning, steg, epsilon, förlust och rullande medel per episod |
| `evaluations.csv` | löpande utvärdering utan utforskning |
| `best.pt` | agenten med bäst löpande utvärdering i körningen |
| `last.pt` | senaste läget inklusive erfarenhetsminne, för att fortsätta träna |
| `summary.json` | antal episoder, steg, tid och slututvärdering på 100 landningar |
| `learning_curve.png` | inlärningskurvan |
| `training.mp4` | video av utvalda träningsepisoder (`--video-every 0` stänger av) |

Ctrl+C avbryter säkert och sparar läget. `--episodes` vid `--resume` är antalet *nya* episoder.

**Vad som går att återskapa.** Slutmodellen, dess utvärdering och GIF-filen går att köra direkt
från repot. Sammanställningarna i `resultat/` finns som färdiga tabeller och diagram, men de
297 träningarna bakom dem (`runs/`, ca 1,9 GB) ligger inte i repot. Kommandona `compare`,
`optimizer-study` och `scripts.valj_slutmodell` kräver att man först kört om träningarna. Listan
över körningarna och deras inställningar finns i
[docs/detaljer/TRANINGSLOGG.md](docs/detaljer/TRANINGSLOGG.md).

## Det här är viktigt att veta

- **Terminerad är inte avklippt.** Bara `terminated` (landat, kraschat eller lämnat bilden) stoppar
  bootstrap i Bellmanmålet. Tidsgränsen (`truncated`) gör det inte.
- **Målnätverket uppdateras mjukt** med `tau` efter varje lärsteg. `--tau 1` blir en hård kopia.
- **Double DQN** är på som standard. `--no-double-dqn` ger ursprunglig DQN.
- **Utvärdering använder egna frö** och ren greedy-policy, så resultaten är jämförbara. Träningskurvans
  belöning inkluderar slumpmässiga handlingar och ser därför sämre ut än utvärderingen.
- **Notebooken är en förenklad variant.** `DQN-steg-for-steg.ipynb` använder hård kopiering av
  målnätverket var 1 000:e steg, inlärningstakt 5e-4 och epsilon som sjunker per steg. Projektets
  kod använder mjuk uppdatering och referensinställningarna, och är den som resultaten gäller.
- **En PyTorch-tråd** är standard eftersom nätverket är litet. Fler trådar gjorde det långsammare.

## Mappar

```
Lunar-Lander/
├── lunar_lander/            koden (21 moduler)
├── tests/                   99 tester
├── models/                  den slutliga modellen
├── resultat/                sammanställda diagram och tabeller, och landning.gif / landning-otranad.gif
├── scripts/                 valj_slutmodell.py (modellvalet) och skapa_gif.py
├── docs/                    PROCESSEN.md och detaljer/
├── DQN-steg-for-steg.ipynb  förenklad DQN i en notebook
├── requirements.txt         pinnade versioner
└── pyproject.toml           inställningar för ruff och pytest
```

## Hur AI-verktyg har använts

Koden, testerna och dokumentationen har tagits fram med hjälp av AI-agenter: Codex (OpenAI) i början
och därefter Claude Code (Anthropic) i resten av arbetet, där Claude Code också har gjort
källgranskningen av dokumentationen. Upplägget (vilka frågor som ställdes, att resultat skulle
bekräftas på nya frö, valet av slutmodell och vad som lämnas in) har bestämts av mig. Agenterna har
skrivit och kört koden och körningarna enligt dessa beslut. Alla siffror i dokumentationen har
kontrollerats mot körningarnas rådata. Jag har inte git-committat något som en agent har gjort
åt mig; all versionshantering har jag gjort själv.

## Källor och licenser

Ingen kod har avsiktligt kopierats från andra kodförråd. Det som används som bibliotek eller som
förlaga för värden:

| Vad | Hur det används | Licens |
|---|---|---|
| [Gymnasium](https://gymnasium.farama.org/environments/box2d/lunar_lander/) 1.4.0 | miljön `LunarLander-v3` | MIT |
| [PyTorch](https://pytorch.org/) 2.15.0 | nätverk och träning | se paketets licensfil (BSD-/Apache-lik) |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) 2.9.2 | PPO-jämförelsen (bara `ppo`-kommandot) | MIT |
| [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo), `hyperparams/dqn.yml` och `ppo.yml` | *värden* till referensinställningarna och PPO, översatta till den här koden. Ingen kod använd | MIT |
| [PyTorchs DQN-handledning](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html) | jämförelse av vanliga värden (batch, `tau`, inlärningstakt) och av tekniken med mjuk uppdatering. Ingen kod använd | – |
| NumPy, pandas, matplotlib, imageio, Pillow | beräkningar, diagram och GIF | BSD-3, BSD-3, PSF-baserad, BSD-2, MIT-CMU |
| pytest, ruff | tester och kodstil | MIT |

Metoderna kommer från: Mnih m.fl., *Human-level control through deep reinforcement learning*
(Nature, 2015); van Hasselt, Guez och Silver, *Deep Reinforcement Learning with Double Q-learning*
(AAAI, 2016); Lillicrap m.fl., *Continuous control with deep reinforcement learning* (mjuk
uppdatering av målnätverket, 2016); Kingma och Ba, *Adam* (ICLR, 2015); Sutton och Barto,
*Reinforcement Learning: An Introduction* (Bellmans optimalitetsekvation, kapitel 3); Schulman
m.fl., *Proximal Policy Optimization* (2017). Hur varje källa har lästs och vad som fortfarande
är från minnet står i [docs/detaljer/KALLKRITIK-OPTIMERING.md](docs/detaljer/KALLKRITIK-OPTIMERING.md)
avsnitt 3 och 8 och i [docs/detaljer/ARKITEKTUR.md](docs/detaljer/ARKITEKTUR.md) avsnitt 10.12.

## Begränsningar

- Resultaten gäller en miljöversion (`LunarLander-v3`, Gymnasium 1.4.0), en dator och poäng som
  enda mått.
- Skillnader under ca 15 poäng går inte att upptäcka med åtta frö per inställning, så "ingen
  skillnad" betyder "ingen stor skillnad".
- DQN är justerad i den här studien men PPO fick Zoons standardvärden, så jämförelsen säger inget om
  vilken algoritm som är bäst.
- Modellen klarar inte alla landningar: den sämsta av 300 gav 61 poäng.
