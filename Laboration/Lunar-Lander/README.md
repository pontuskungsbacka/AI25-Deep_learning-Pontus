# Lunar Lander med DQN

En liten, testad DQN-implementation i PyTorch för `LunarLander-v3`. Notebooken
`DQN-steg-for-steg.ipynb` förklarar idén steg för steg, och den här koden är samma idé som
något du kan träna, spara, återuppta, utvärdera och filma.

## Dokumentation

| Dokument | Innehåll |
|---|---|
| [docs/ARKITEKTUR.md](docs/detaljer/ARKITEKTUR.md) | Alla delar i detalj och hur de hänger ihop |
| [docs/TRANINGSLOGG.md](docs/detaljer/TRANINGSLOGG.md) | Hur många gånger agenten tränats, hur lång tid det tog, resultat och videor |
| [docs/KALLKRITIK-OPTIMERING.md](docs/detaljer/KALLKRITIK-OPTIMERING.md) | Källkritisk genomgång och rekommendationer för bättre träning |
| [docs/JAMFORELSE.md](docs/detaljer/JAMFORELSE.md) | Vad som tas från varje körning och hur de två samlade diagrammen läses |
| [docs/OPTIMERARE.md](docs/detaljer/OPTIMERARE.md) | Optimerarstudien (SGD, Momentum, Nesterov, AdaGrad, RMSProp mot Adam), förlust och mått: förhandsplan och resultat |
| [docs/OPTIMERARE-SAMMANFATTNING.md](docs/detaljer/OPTIMERARE-SAMMANFATTNING.md) | Optimerarstudien i korthet: Adam mot de andra, rättvisa i jämförelsen, tränings- och valideringsvärden |
| `studieplan.md` | Läsordning för kursmaterialet |

## Kom igång

Alla kommandon körs från den här mappen med repots miljö:

```powershell
..\..\.venv\Scripts\Activate.ps1
```

### Träna

```powershell
python -m lunar_lander train                      # standardinställningar, 800 episoder
python -m lunar_lander train --episodes 1000 --run-name min-korning --no-stop-when-solved
python -m lunar_lander train --help               # alla inställningar
```

Rekommenderad startpunkt, de inställningar som gav bäst resultat i loggen:

```powershell
python -m lunar_lander train --run-name referens --hidden-size 256 --batch-size 128 --buffer-capacity 50000 --learning-rate 6.3e-4 --tau 0.016 --epsilon-decay 0.98 --epsilon-end 0.1 --episodes 1000 --no-stop-when-solved
```

Varje körning får en egen mapp under `runs/` (ignoreras av Git):

| Fil | Innehåll |
|---|---|
| `config.json` | exakta inställningar |
| `episodes.csv` | belöning, steg, epsilon, förlust och rullande medel per episod |
| `evaluations.csv` | löpande utvärdering utan utforskning |
| `best.pt` | agenten med bäst utvärdering i körningen |
| `last.pt` | senaste läget inklusive erfarenhetsminne, för att fortsätta träna |
| `summary.json` | antal episoder, steg, tid och slututvärdering på 100 landningar |
| `learning_curve.png` | inlärningskurvan |
| `training.mp4` | video av utvalda träningsepisoder (`--video-every 0` stänger av) |

Ctrl+C avbryter säkert och sparar läget. Träningen stoppar av sig själv när en utvärdering
på 10 landningar når 200 (stäng av med `--no-stop-when-solved`). Den utvärderingen är
brusig, se källkritiken.

### Fortsätta träna

```powershell
python -m lunar_lander train --resume runs\min-korning\last.pt --episodes 500 --run-name min-korning-2
```

`--episodes` är antalet *nya* episoder. Agentens inställningar hämtas från checkpointen och
ändrade agentflaggor ignoreras (du får en varning).

### Jämföra alla körningar

```powershell
python -m lunar_lander compare      # runs\oversikt.csv, oversikt.md, oversikt-slutpoang.png, oversikt-kurvor.png
```

Alla körningar ritas med samma axlar och mot samma referens. Se
[docs/JAMFORELSE.md](docs/detaljer/JAMFORELSE.md) för vad varje diagram visar.
`--max-env-steps 1000000` begränsar träningen till ett antal miljösteg i stället för episoder.

### Välja optimerare

```powershell
python -m lunar_lander train --optimizer rmsprop --learning-rate 3e-4
python -m lunar_lander optimizer-demo   # runs\optimerare-demo.png: optimerarna på tre testlandskap
python -m lunar_lander optimizer-study  # runs\optimerare-*.png och .csv: studiens diagram och tabeller
```

`--optimizer` är `adam` (standard), `sgd`, `momentum`, `nesterov`, `adagrad` eller `rmsprop`. Varje utvärdering loggar också `val_loss` och `replay_loss` i `evaluations.csv`. Upplägg och tolkning: [docs/OPTIMERARE.md](docs/detaljer/OPTIMERARE.md), resultat i korthet: [docs/OPTIMERARE-SAMMANFATTNING.md](docs/detaljer/OPTIMERARE-SAMMANFATTNING.md).

### Utvärdera och titta

```powershell
python -m lunar_lander evaluate runs\run3-zoo-s42\best.pt --episodes 20
python -m lunar_lander evaluate runs\run3-zoo-s42\best.pt --episodes 5 --render
python -m lunar_lander plot runs\run3-zoo-s42
```

## Resultat i korthet

297 träningar (281 DQN, de flesta à 1000 episoder, de två första något kortare, åtta på 1 000 000 steg och 28 korta pilotkörningar på 250 episoder, och 16 PPO) (detaljer i
[TRANINGSLOGG.md](docs/detaljer/TRANINGSLOGG.md)).
Medelpoäng på 100 nya landningar, gränsen för löst är 200.

**Fem frö per inställning:**

| Inställning | Slutpoäng per frö | Medel |
|---|---|---|
| Standard | 204,7 / 220,7 / 221,3 / 211,4 / 210,0 | 213,6 |
| Referens | 275,8 / 259,1 / 243,5 / 277,1 / 262,8 | 263,6 |

Alla fem referenskörningar slog alla fem standardkörningar. Videor finns för run1–run4
(`runs/run1-standard-s42` m.fl.).

**Vad som spelar roll** (ett värde i taget från referensen, jämfört med referensens medel 257,8 över frö 1–8, samma referens som i
[JAMFORELSE.md](docs/detaljer/JAMFORELSE.md)):

| Ändring | Frö | Medel | Slutsats |
|---|---|---|---|
| `tau` 0,001 i stället för 0,016 | 8 | 230,8 | Sämre (−27,0, p ≈ 0,005) |
| Nätverk 64 i stället för 256 | 8 | 244,2 | Möjligen något sämre (−13,6, p ≈ 0,11) |
| Nätverk 128 | 5 | 252,3 | Går inte att skilja från 256 |
| Nätverk 512 | 5 | 270,8 | Inte säkerställt bättre, dubbelt så lång tid |
| `tau` 0,05 | 5 | 259,0 | Ingen vinst mot 0,016 |
| `tau` 0,004 | 5 | 256,0 | Lika bra som 0,016 (256,1 för samma frö) |

Batch, epsilon, inlärningstakt, buffert och Double DQN gav ingen skillnad i slutpoäng med åtta
frö vardera (−5 till +8 poäng, p ≥ 0,31).

**Epsilon per steg** (`--epsilon-decay-per step`) i stället för per episod gav heller ingen
skillnad: −3,2 och −0,9 poäng mot referensen för två scheman, åtta frö vardera (p ≥ 0,72).
Per episod är kvar som standard.

**Längre träning:** att fortsätta referensens åtta frö till 2000 episoder med `--resume` gav i
snitt +13 poäng (257,8 till 271,2), men det är inte säkerställt (6 av 8 bättre, parat p = 0,125).
**`tau` 0,002** gav 252,9, lika bra som 0,016 (p 0,55) och bättre än 0,001 (p 0,0062).

**PPO** (`python -m lunar_lander ppo`, Stable-Baselines3 med Zoos inställningar, 1 000 000 steg,
8 frö) gav 251,1 mot DQN-referensens 257,8 (p 0,38): samma slutpoäng. DQN nådde 200 på median
ca 110 000 steg, PPO på ca 557 000. DQN är justerad av mig, PPO kör standardvärden, så det är
ingen slutsats om vilken algoritm som är bäst.

Se [KALLKRITIK-OPTIMERING.md](docs/detaljer/KALLKRITIK-OPTIMERING.md) avsnitt 4.2 till 4.7 för tabeller,
osäkerhet och vad som inte kan påstås. Bilder: `runs/ablation.png`, `runs/fas3.png`,
`runs/fas4.png`, `runs/fas5.png`, `runs/fas6.png` och `runs/fas7.png`. De är inte jämförbara
med varandra: använd `runs/oversikt-slutpoang.png` och `runs/oversikt-kurvor.png`.

## Det här är viktigt att veta

- **Terminerad är inte avklippt.** Bara `terminated` (landat eller kraschat) stoppar
  bootstrap i Bellmanmålet. Tidsgränsen (`truncated`) gör det inte.
- **Målnätverket uppdateras mjukt** med `tau` efter varje lärsteg. `--tau 1` blir en hård kopia.
- **Double DQN** är på som standard. `--no-double-dqn` ger ursprunglig DQN.
- **Utvärdering använder egna frö** och ren greedy-policy, så resultaten är jämförbara. Träningskurvans
  belöning inkluderar slumpmässiga handlingar och ser därför sämre ut än utvärderingen.
- **En PyTorch-tråd** är standard eftersom nätverket är litet. Fler trådar gjorde det långsammare.

## Tester och kodkvalitet

```powershell
python -m pytest -q          # 99 tester, ca en minut
python -m ruff check .
python -m ruff format .
```

Miljön återskapas med `uv pip install -r requirements.txt` (versioner pinnade i filen).

**DQN med samma budget som PPO:** med referensens inställningar och 1 000 000 miljösteg (8 frö)
blev medelpoängen för *bästa* modellen 278,5 (spridning 3,5), +27,4 över PPO (p 0,0002). Men DQN är
instabil i slutskedet: *sista* modellen gav 258,9 (−19,6), lika med PPO (251,7, p 0,40). Fördelen
kräver alltså att man väljer en bra kontrollpunkt. PPO fick inga justerade inställningar.

**Bekräftelse på nya frö (9–16, åtta frö per grupp, förhandsregel p < 0,017):** buffert 100 000
(+10,4, p 0,034) och nätverk 512 (+8,2, p 0,16) bekräftades *inte*, men båda har positivt tecken
och buffert 100 000 gav mycket jämnare resultat (spridning 4,0 mot 11,6). Referensen och PPO höll
samma nivå på de nya fröna. Se `docs/KALLKRITIK-OPTIMERING.md` 4.8 och 4.9.

**Tredje frö-setet för buffert 100 000 (17–28, tolv frö per grupp, regel nedskriven i förväg):**
−8,3 mot referensen (p 0,39), alltså inte bekräftad och med fel tecken. Sammanslaget över de tre
seten +3,3 (p 0,43). Behåll referensens buffert på 50 000. Se `docs/KALLKRITIK-OPTIMERING.md` 4.10.
