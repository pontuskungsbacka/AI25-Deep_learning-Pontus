# Träningslogg

Alla siffror här kommer från filerna i `runs/` (`summary.json`, `episodes.csv`,
`evaluations.csv`) och från start- och sluttider som jag noterade när körningarna startade
och avslutades. Tolkning och rekommendationer finns i `KALLKRITIK-OPTIMERING.md`.

## 1. Hur många gånger har agenten tränats?

| Omgång | Antal träningar | Kodversion | Var |
|---|---|---|---|
| Begärd serie | **4** (run1–run4), 1000 episoder vardera = 4000 episoder | slutlig kod* | `runs/run1-…` till `runs/run4-…` |
| Tidigare försök | 2 (`baseline`, 800 episoder, och `baseline-2`, 200 nya episoder) | första versionen | `runs/_arkiv/` |
| Fas 1: fem frö per inställning | **6** (`exp1-*`, 3 standard + 3 referens), 1000 episoder vardera = 6000 episoder | slutlig kod | `runs/exp1-*` |
| Fas 2: ablation, en ändring i taget | **21** (`exp2-*`, 7 inställningar × 3 frö), 1000 episoder vardera = 21 000 episoder | slutlig kod | `runs/exp2-*` |
| Fas 3: bekräftelse och utforskning | **30** (`exp3-*`: 5 referens, 5+5 för `tau` 0,001 och nätverk 64, 15 för `tau` 0,05, nätverk 128 och 512), 1000 episoder vardera = 30 000 episoder | slutlig kod | `runs/exp3-*` |
| Fas 4: de fem återstående ändringarna och `tau` 0,004 | **30** (`exp4-*`: 5 ändringar × frö 4–8 = 25, `tau` 0,004 × frö 1–5 = 5), 1000 episoder vardera = 30 000 episoder | slutlig kod | `runs/exp4-*` |
| Fas 5: epsilon per steg | **16** (`exp5-*`: `stepslow` och `stepfast` × frö 1–8), 1000 episoder vardera = 16 000 episoder | slutlig kod + `EpsilonSchedule` | `runs/exp5-*` |
| Fas 6: längre träning och `tau` 0,002 | **16** (`exp6-long-*`: referensens frö 1–8 fortsatta 1000 episoder med `--resume`, `exp6-tau002-*`: frö 1–8), 1000 nya episoder vardera = 16 000 episoder | slutlig kod | `runs/exp6-*` |
| Fas 7: PPO mot DQN | **8** (`exp7-ppo-*`: frö 1–8, 1 015 808 miljösteg vardera, räknas inte i episoder) | slutlig kod + `ppo.py` | `runs/exp7-ppo-*` |
| Fas 8: DQN med 1 000 000 steg | **8** (`exp8-dqn1m-*`: referensens inställningar, frö 1–8, stoppade efter den episod som nådde 1 000 000 miljösteg, 2 886–3 889 episoder vardera = 27 565 episoder) | slutlig kod + `max_env_steps` | `runs/exp8-dqn1m-*` |
| Fas 9: bekräftelse på nya frö | **32** (`exp9-*`: referens, buffert 100 000, nätverk 512 och PPO × frö 9–16), 24 DQN-körningar à 1000 episoder = 24 000 episoder, 8 PPO à 1 015 808 miljösteg | slutlig kod (frusen kopia) | `runs/exp9-*` |
| Fas 10: tredje frö-set för buffert 100 000 | **24** (`exp10-*`: referens och buffert 100 000 × frö 17–28), 1000 episoder vardera = 24 000 episoder | slutlig kod (frusen kopia) | `runs/exp10-*` |
| Fas 11: optimerarstudien, urvalet (avsnitt 17) | **76** (28 pilotkörningar à 250 episoder, 3 Adam-omkörningar och 45 urvalskörningar à 1000 episoder) = 55 000 episoder | slutlig kod (frusen kopia) | `runs/pilot11-*`, `runs/exp11-*` |
| Fas 12: optimerarstudien, bekräftelse (avsnitt 18) | **24** (`exp12-*`: AdaGrad, Momentum och Nesterov × frö 9–16), 1000 episoder vardera = 24 000 episoder | slutlig kod (frusen kopia) | `runs/exp12-*` |
| **Totalt** | **297 träningar, 278 565 DQN-episoder** (199 565 efter fas 10, 55 000 i fas 11 och 24 000 i fas 12; de återupptagna körningarna räknas med sina 1000 nya episoder, PPO-körningarna ej) | | |

Därtill kom korta tekniska körningar som inte räknas som träningar: en profilering på 40
episoder, några hastighetsmätningar på 120 episoder och testsviten (två episoder per test).
Ingen av dem sparades som resultat.

\* Två ändringar gjordes i koden *efter* att serien startat: byte av font i videotexten och att
filmmiljön skapas först vid behov (se avsnitt 5). Ingen av dem ändrar själva inlärningen, men
filmade episoder spelas nu i en separat miljö med eget frö (`seed + episod`).

**Rättelse:** Jag skrev tidigare att `baseline-2` tränade 500 extra episoder under 15
minuter. Det stämde inte. Körningen stoppades av `stop_when_solved` vid episod 1000, efter
200 nya episoder (290 s), eftersom en utvärdering på 10 landningar då gav 212 poäng.

## 2. Datorn och upplägget

- Windows 11, 8 logiska processorkärnor, endast CPU (ingen GPU), PyTorch 2.15.0, Gymnasium 1.4.0.
- Fyra träningar kördes **samtidigt** med en PyTorch-tråd var. Under tiden gick även tester,
  hastighetsmätningar och en kodgranskning på samma dator, så alla tider är *under belastning*
  (se avsnitt 4).
- Gemensamt för alla fyra: 1000 episoder, `--no-stop-when-solved` (full kurva även efter att
  200 nåtts), löpande utvärdering var 50:e episod på 10 landningar, slututvärdering av
  `best.pt` på 100 nya landningar, video var 100:e episod.

## 3. De fyra träningarna

| | run1 | run2 | run3 | run4 |
|---|---|---|---|---|
| Mapp | `run1-standard-s42` | `run2-standard-s7` | `run3-zoo-s42` | `run4-zoo-s7` |
| Inställningar | standard | standard | referens | referens |
| Frö | 42 | 7 | 42 | 7 |
| Nätverk | 8-64-64-4 | 8-64-64-4 | 8-256-256-4 | 8-256-256-4 |
| Batch / buffert | 64 / 100 000 | 64 / 100 000 | 128 / 50 000 | 128 / 50 000 |
| Inlärningstakt | 5e-4 | 5e-4 | 6,3e-4 | 6,3e-4 |
| `tau` (målnätverk) | 0,001 | 0,001 | 0,016 | 0,016 |
| Epsilon: decay / slutvärde | 0,995 / 0,01 | 0,995 / 0,01 | 0,98 / 0,1 | 0,98 / 0,1 |
| Start (klockslag) | 22:35:06 | 22:35:07 | 22:35:09 | 22:35:10 |
| Slut (klockslag) | 23:23:42 | 23:19:44 | 23:14:56 | 23:17:54 |
| **Väggtid, start till slut** | **48 min 36 s** | **44 min 37 s** | **39 min 47 s** | **42 min 44 s** |
| Träningsloop (`training_seconds`) | 2870 s | 2615 s | 2343 s | 2508 s |
| varav filmning | 99 s | 98 s | 80 s | 88 s |
| Miljösteg totalt | 544 463 | 482 067 | 375 257 | 402 323 |
| Steg per sekund | 190 | 184 | 160 | 160 |
| Video (längd, storlek) | 1:48, 1,5 MB | 1:47, 1,5 MB | 1:22, 1,1 MB | 1:30, 1,2 MB |

Väggtiden är längre än `training_seconds` eftersom den även innehåller start (importer),
slututvärderingen på 100 landningar och ritningen av kurvan.

Alla fyra tillsammans: den sista körningen slutade 48 min 36 s efter att de startade.
Läggs de fyra träningsloopparna ihop blir det 10 336 s (2 h 52 min) beräkningstid. Det är den
tid de hade tagit efter varandra, om de inte hade stört varandra.

## 4. Resultat

Slututvärdering = `best.pt` spelar 100 landningar med fasta frö som aldrig användes under
träningen. `± ` är spridningen mellan landningar, inte mellan frö.

| | run1 | run2 | run3 | run4 |
|---|---|---|---|---|
| **Medelpoäng, 100 landningar** | **204,7 ± 55,3** | **220,7 ± 42,6** | **275,8 ± 31,0** | **259,1 ± 56,1** |
| Andel landningar över 200 | 69 % | 75 % | 98 % | 91 % |
| Sämsta / bästa landning | 37 / 277 | 104 / 313 | 140 / 320 | 42 / 318 |
| Bästa löpande utvärdering (10 landningar) | 220,7 | 239,8 | 292,8 | 281,8 |
| Första utvärdering ≥ 200: episod | 500 | 550 | 200 | 300 |
| …efter så många miljösteg | 269 991 | 280 315 | 104 982 | 147 753 |
| Utvärderingar ≥ 200 (av 20) | 5 | 6 | 15 | 15 |
| Medellängd på en episod (steg) | 544 | 482 | 375 | 402 |

Alla fyra uppnår medel ≥ 200 i slututvärderingen. De två körningarna med referensinställningar
når 200 på ungefär en tredjedel till hälften av stegen och ligger stabilt högre efteråt.

![Jämförelse](../../resultat/jamforelse.png)

(Bilden skapas av ett analysskript och ligger i `resultat/jamforelse.png`.)

## 5. Hur tiderna ska läsas

Fyra saker gör att tiderna ovan **inte** visar hur snabb koden är när den körs ensam:

1. **Parallell körning.** Fyra processer delade datorn (och dess minne) medan testsvit,
   mätningar och granskning också gick. Den första versionen av koden klarade ungefär
   360–420 steg per sekund när den kördes utan syskon (`baseline`: 423, `baseline-2`: 364), medan de här körningarna klarade 160–190.
2. **Onödig renderingsmiljö.** Under serien skapades träningsmiljön med `render_mode`, vilket
   får Gymnasium att skapa extra partiklar och gör varje steg ca 2,5 gånger långsammare
   (mätt: 2 200–2 900 mot 5 500–7 300 steg/s för miljön ensam). Det är åtgärdat efter
   serien: filmmiljön skapas nu bara för filmade episoder.
3. **Utvärderingarna räknas i tiden men inte i stegen.** `training_seconds` innehåller de 20
   löpande utvärderingarna (10 landningar var, ofta flera hundra steg per landning), men
   `env_steps` räknar bara träningssteg. Därför är "steg per sekund" i tabellen ett understatement,
   ofta med 20–30 %.
4. **Referensinställningarna kostar mer per steg** (större nätverk, större batch): 160 mot
   ca 187 steg/s. De behöver ändå färre steg, så totaltiden blev kortare.

Hastighetsmätning med den slutliga koden, ensam på datorn, 120 episoder, `video-every 0`:

| Mätning (samma kod, samma 120 episoder, 16 621 steg) | Steg per sekund |
|---|---|
| 1 PyTorch-tråd, ensam (två mätningar) | 981 och 798 |
| 4 PyTorch-trådar, ensam (två mätningar) | 559 och 564 |
| 1 tråd, fyra körningar samtidigt (fyra frö) | 509, 492, 509, 500 (summa ca 2 010) |

Slutsatser av mätningen:

- **En tråd är 1,4–1,8 gånger snabbare än fyra** för det här lilla nätverket.
- **Fyra samtidiga körningar ger ca 2,0–2,5 gånger mer total genomströmning** än en ensam,
  men varje körning blir ca hälften så snabb.
- Samma frö gav exakt samma antal steg (16 621) i alla fyra enkelkörningar, så träningen
  är reproducerbar på den här datorn med samma inställningar.
- Mätningen gäller de första 120 episoderna (korta episoder, tidig inlärning), så den kan
  inte direkt översättas till hela 1000-episodersserien.

## 6. Videorna

En video per träning, i respektive körnings mapp: `runs/<körning>/training.mp4` (600×400,
50 bilder/s, h264). Varje video visar träningsepisoder i följd: första episoden, sedan var
100:e och den sista. Bildtexten visar episod, steg, belöning hittills och epsilon.

**Känd brist:** I de här fyra videorna visas å, ä och ö i bildtexten som rutor (PIL:s
standardfont saknar dem). Texten går att läsa ("Tr□ning, episod 201 | steg 121 |
bel□ning 64"). Fonten är bytt i koden (verifierat på en testbild), så nya körningar får
korrekta tecken, men de här fyra är redan inspelade.

Så följer du träningen: jämför de tidiga episoderna med de sena. Epsilon i bildtexten visar
hur stor andel av handlingarna som fortfarande är slumpmässiga, och belöningen hittills visar
hur väl landningen går. Titta särskilt på hur belöningen vid samma steg skiljer sig mellan
tidiga och sena episoder.

## 7. Äldre körningar (första kodversionen)

| Körning | Episoder | Tid | Slututvärdering (100 landningar) |
|---|---|---|---|
| `_arkiv/baseline` | 800 | 940 s | 189,4 ± 76,5, 62 % över 200 |
| `_arkiv/baseline-2` (fortsättning) | +200 (800→1000) | 290 s | 211,2 ± 67,6, 71 % över 200 |

De sparades med ett äldre filformat och kan inte läsas med den nuvarande koden.

## 8. Fas 1 och 2: fler frö och ablation

Efter de fyra videoträningarna körde jag två serier till för att ersätta gissningar med
mätningar (upplägg i `KALLKRITIK-OPTIMERING.md` 4.1 och 4.2). Alla körningar: 1000 episoder,
`--no-stop-when-solved`, **utan video** (`--video-every 0`), löpande utvärdering var 50:e
episod, slututvärdering 100 landningar, sex körningar samtidigt med en PyTorch-tråd var.

| | Fas 1 | Fas 2 |
|---|---|---|
| Innehåll | 3 standard + 3 referens, frö 1–3 | 7 ablationer × frö 1–3 |
| Antal träningar | 6 | 21 |
| Start | 2026-11-29 23:50:36 | 2026-11-30 00:21:53 |
| Slut | 2026-11-30 00:21:31 | 2026-11-30 02:18:33 |
| **Väggtid** | **30 min 55 s** | **1 h 56 min 40 s** |
| Summa `training_seconds` | 9 864 s (2 h 44 min) | 38 237 s (10 h 37 min) |
| Miljösteg totalt | 2 615 722 | 8 379 170 |
| Steg per sekund och körning (snitt) | 265 | 219 |

Summan av `training_seconds` är den tid körningarna hade tagit efter varandra. Väggtiden är den
verkliga tiden. Väggtiden är ungefär en femtedel av summan eftersom sex körningar gick samtidigt.

(Totalsiffror för alla träningar finns sist i avsnitt 9.)

**Resultat:** se `KALLKRITIK-OPTIMERING.md` avsnitt 2.1 och 4.2 och bilden
`resultat/ablation.png`. Kortfattat: referens 263,6 mot standard 213,6 (fem frö vardera), och av
sju ändringar var det snabbare målnätverk (−40 när det sattes tillbaka) och större nätverk
(−22) som gav tydligast utslag.

## 9. Fas 3: bekräftelse och utforskning

30 körningar, 1000 episoder vardera, `--no-stop-when-solved`, utan video, sex samtidigt med en
PyTorch-tråd var. Upplägg och resultat: `KALLKRITIK-OPTIMERING.md` avsnitt 4.3.

| | Fas 3 |
|---|---|
| Antal träningar | 30 |
| Start | 2026-11-30 05:24:49 |
| Slut | 2026-11-30 09:31:54 |
| **Väggtid** | **4 h 07 min 05 s** |
| Summa `training_seconds` | 82 141 s (22 h 49 min) |
| Miljösteg totalt | 12 164 366 |
| Steg per sekund och körning (snitt) | 148 |

| Grupp (alla frö i gruppen) | Antal körningar | Snitt `training_seconds` | Steg per sekund och körning |
|---|---|---|---|
| Referens | 10 | 2 214 s | 173 |
| `tau` 0,001 | 8 | 2 552 s | 179 |
| Nätverk 64 | 8 | 1 769 s | 253 |
| `tau` 0,05 | 5 | 2 499 s | 153 |
| Nätverk 128 | 5 | 1 983 s | 211 |
| Nätverk 512 | 5 | 4 954 s | 74 |

(Grupperna innehåller även körningar från tidigare serier, så de gäller inte bara fas 3.
Nätverk 512 var den dyraste inställningen: ungefär 2,2 gånger så lång tid som referensen.)

Att fas 3 gick långsammare per körning än fas 2 (148 mot 219 steg/s) beror till stor del på att
fem körningar med nätverk 512 ingick, och att steg per sekund delar tiden med
utvärderingar som inte räknas som steg (se avsnitt 5). Jag har inte mätt fördelningen.

### Totalt efter fas 3

| | |
|---|---|
| Träningar | **63** (2 äldre + 4 videoträningar + 6 + 21 + 30) |
| Episoder | **62 000** |
| Summa `training_seconds` | 141 809 s, **ca 39 h 24 min** beräkningstid (de 61 läsbara körningarna 140 579 s plus de två äldre 1 230 s) |
| Väggtid för de fyra senaste serierna | 48 min 36 s + 30 min 55 s + 1 h 56 min 40 s + 4 h 07 min 05 s = **7 h 23 min** |

Siffran för beräkningstid är den tid körningarna hade tagit efter varandra utan att dela datorn.
Väggtiden är den verkliga, eftersom sex körningar gick samtidigt.

## 10. Fas 4: de fem återstående ändringarna och `tau` 0,004

30 körningar, 1000 episoder vardera, `--no-stop-when-solved`, utan video, sex samtidigt med en
PyTorch-tråd var. Upplägg och resultat: `KALLKRITIK-OPTIMERING.md` avsnitt 4.4.

| | Fas 4 |
|---|---|
| Antal träningar | 30 |
| Start | 2026-11-30 09:38:45 |
| Slut | 2026-11-30 13:42:38 |
| **Väggtid** | **4 h 03 min 53 s** |
| Summa `training_seconds` | 80 943 s (22 h 29 min) |
| Miljösteg totalt | 11 444 263 |
| Steg per sekund och körning (snitt) | 141 |

| Grupp (fas 4, frö 4–8; `tau` 0,004: frö 1–5) | Snitt `training_seconds` | Steg per sekund och körning |
|---|---|---|
| Batch 64 | 2 537 s | 156 |
| Långsam epsilon | 2 426 s | 133 |
| Inlärningstakt 5e-4 | 2 746 s | 140 |
| Buffert 100 000 | 2 917 s | 139 |
| Utan Double DQN | 2 627 s | 148 |
| `tau` 0,004 | 2 935 s | 133 |

Tiderna ska läsas som i avsnitt 5: sex samtidiga körningar delade datorn, och utvärderingarnas
steg räknas inte i steg per sekund.

### Totalt för hela projektet (efter fas 4)

| | |
|---|---|
| Träningar | **93** (2 äldre + 4 videoträningar + 6 + 21 + 30 + 30) |
| Episoder | **92 000** |
| Summa `training_seconds` | 222 752 s, **ca 61 h 53 min** beräkningstid (de 91 läsbara körningarna 221 522 s plus de två äldre 1 230 s) |
| Väggtid för de fem senaste serierna | 48 min 36 s + 30 min 55 s + 1 h 56 min 40 s + 4 h 07 min 05 s + 4 h 03 min 53 s = **11 h 27 min** |

## 11. Fas 5: epsilon per steg

16 körningar, 1000 episoder vardera, `--no-stop-when-solved`, utan video, sex samtidigt med en
PyTorch-tråd var. **Koden ändrades före den här fasen:** `epsilon_decay_per` och klassen
`EpsilonSchedule` lades till (standardläget per episod är oförändrat). Upplägg och resultat:
`KALLKRITIK-OPTIMERING.md` avsnitt 4.5.

| | Fas 5 |
|---|---|
| Antal träningar | 16 |
| Start | 2026-11-30 14:01:33 |
| Slut | 2026-11-30 16:33:41 |
| **Väggtid** | **2 h 32 min 08 s** |
| Summa `training_seconds` | 47 547 s (13 h 12 min) |
| Miljösteg totalt | 5 819 904 |
| Steg per sekund och körning (totalt steg / totalt sekunder) | 122 |

| Grupp (frö 1–8) | Snitt `training_seconds` | Miljösteg per körning | Steg per sekund och körning |
|---|---|---|---|
| `stepslow` (0,99996 per steg) | 2 845 s | 340 726 | 120 |
| `stepfast` (0,999808 per steg) | 3 098 s | 386 762 | 125 |

De två sista körningarna i vardera serien (frö 7 och 8) gick snabbare, 1 715–2 142 s, eftersom
färre körningar delade datorn då. Tiderna ska läsas som i avsnitt 5.

### Totalt för hela projektet (efter fas 5)

| | |
|---|---|
| Träningar | **109** (2 äldre + 4 videoträningar + 6 + 21 + 30 + 30 + 16) |
| Episoder | **108 000** |
| Summa `training_seconds` | 270 299 s, **ca 75 h 05 min** beräkningstid (de 107 läsbara körningarna 269 069 s plus de två äldre 1 230 s) |
| Väggtid för de sex senaste serierna | 11 h 27 min + 2 h 32 min 08 s = **13 h 59 min** |

## 12. Fas 6: längre träning och `tau` 0,002

16 körningar, sex samtidigt med en PyTorch-tråd var, `--no-stop-when-solved`, utan video.
Upplägg och resultat: `KALLKRITIK-OPTIMERING.md` avsnitt 4.6. Ingen kodändring gjordes före den här fasen.

| | Fas 6 |
|---|---|
| Antal träningar | 16 (8 återupptagna + 8 med `tau` 0,002) |
| Start | 2026-11-30 16:40:02 |
| Slut | 2026-11-30 18:15:32 |
| **Väggtid** | **1 h 35 min 30 s** |
| Summa `training_seconds` | 30 141 s (8 h 22 min) |
| Miljösteg totalt | 5 441 170 |

| Grupp (frö 1–8) | Snitt `training_seconds` | Snitt miljösteg per körning |
|---|---|---|
| Längre träning (episod 1001–2000, `--resume`) | 1 564 s | 266 558 |
| `tau` 0,002 (1000 episoder) | 2 204 s | 413 588 |

De återupptagna körningarna tog färre miljösteg än första 1000 episoderna (referensens snitt
381 350), vilket betyder kortare episoder senare i träningen. Tiderna ska läsas som i avsnitt 5:
antalet samtidiga körningar och annan belastning varierade, så de säger inget om schemat.

### Totalt för hela projektet (efter fas 6)

| | |
|---|---|
| Träningar | **125** (2 äldre + 4 videoträningar + 6 + 21 + 30 + 30 + 16 + 16) |
| Episoder | **124 000** nya träningsepisoder |
| Summa `training_seconds` | 300 440 s, **ca 83 h 27 min** beräkningstid (de 123 läsbara körningarna 299 210 s plus de två äldre 1 230 s) |
| Väggtid för de sju senaste serierna | 13 h 59 min + 1 h 35 min 30 s = **15 h 35 min** |

## 13. Fas 7: PPO mot DQN

8 PPO-körningar (`exp7-ppo-s1` till `s8`, Stable-Baselines3 2.9.2, Zoos inställningar), sex samtidigt
med en PyTorch-tråd var (de två sista startade när de första sex var klara). Upplägg och
resultat: `KALLKRITIK-OPTIMERING.md` avsnitt 4.7. Före fasen lades modulen `ppo.py`, kommandot
`ppo` och sju tester till (36 tester totalt).

| | Fas 7 |
|---|---|
| Antal träningar | 8 |
| Start | 2026-11-30 18:38:23 |
| Slut | 2026-11-30 21:22:16 |
| **Väggtid** | **2 h 43 min 53 s** |
| Summa `training_seconds` | 43 958 s (12 h 13 min) |
| Miljösteg totalt | 8 126 464 (1 015 808 per körning, 62 löpande utvärderingar vardera) |

| Grupp | `training_seconds` per körning | Kommentar |
|---|---|---|
| Frö 1–6 | 5 802–6 452 s (snitt ca 6 190 s) | sex samtidiga |
| Frö 7–8 | 3 681 s och 3 161 s | bara de två gick när de första sex var klara |
| Alla åtta | snitt 5 495 s | |

Tiderna ska läsas som i avsnitt 5: antalet samtidiga körningar skilde, så de säger inget om
algoritmen. PPO räknas i miljösteg i stället för episoder, så fasen ingår inte i
episodsumman nedan.

### Totalt för hela projektet (efter fas 7)

| | |
|---|---|
| Träningar | **133** (2 äldre + 4 videoträningar + 6 + 21 + 30 + 30 + 16 + 16 + 8 PPO) |
| Episoder | **124 000** nya DQN-träningsepisoder, plus 8 PPO-körningar mätta i miljösteg (8,1 miljoner) |
| Summa `training_seconds` | 344 398 s, **ca 95 h 40 min** beräkningstid (de 131 läsbara körningarna 343 168 s plus de två äldre 1 230 s) |
| Väggtid för de åtta senaste serierna | 15 h 35 min + 2 h 43 min 53 s = **18 h 19 min** |

## 14. Fas 8: DQN med 1 000 000 steg

8 DQN-körningar (`exp8-dqn1m-s1` till `s8`) med referensens inställningar och
`--max-env-steps 1000000 --no-stop-when-solved`: träningen stoppas efter den episod som når
budgeten, så alla körningar fick 1 000 016–1 000 161 miljösteg (samma budget som PPO i fas 7).
Upplägg och resultat: `KALLKRITIK-OPTIMERING.md` avsnitt 4.8. Före fasen lades `max_env_steps`
till i `TrainingConfig`.

| | Fas 8 |
|---|---|
| Antal träningar | 8 |
| Start | 2026-11-30 21:33:38 (frö 1–6), frö 7–8 när de första körningarna blev klara (se nedan) |
| Slut | 2026-12-01 00:41:58 |
| **Väggtid** | **3 h 08 min** |
| Summa `training_seconds` | 79 418 s (22 h 04 min) |
| Miljösteg totalt | 8 000 628 (1 000 016–1 000 161 per körning) |
| Episoder | 27 565 (2 886–3 889 per körning) |

| Grupp | `training_seconds` per körning | Kommentar |
|---|---|---|
| Frö 1–6 | 9 692–9 961 s | sex samtidiga, plus fas 9 från 00:17 |
| Frö 7–8 | 10 114 s och 10 014 s | startade ca 21:52, när tillräckligt många kärnor var lediga |
| Alla åtta | snitt 9 927 s | |

Anmärkning: `logs/exp8-dqn1m-s7.start` och `s8.start` skrevs över av ett andra, misslyckat
startförsök (mappen fanns redan) och visar därför 00:16–00:18. Starttiden ca 21:52 är räknad bakifrån
från körningens egen `training_seconds`. Tiderna är mätta under belastning och säger inget om
algoritmen (avsnitt 5).

### Totalt för hela projektet (efter fas 8)

| | |
|---|---|
| Träningar | **141** (133 + 8 DQN med 1 000 000 steg) |
| Episoder | **151 565** nya DQN-träningsepisoder, plus 8 PPO-körningar mätta i miljösteg |
| Summa `training_seconds` | 423 816 s, **ca 117 h 44 min** beräkningstid |
| Väggtid för de nio senaste serierna | 18 h 19 min + 3 h 08 min = **21 h 27 min** |

## 15. Fas 9: bekräftelse på nya frö (9–16)

32 körningar (`exp9-ref`, `exp9-buffer100k`, `exp9-hidden512`, `exp9-ppo`, frö 9–16), med en
**frusen kopia av koden** (så att ändringar i projektet under natten inte kunde påverka dem) och en
schemaläggare som höll högst åtta jobb igång (inklusive de sista fas 8-körningarna). Upplägg,
förhandsregel och resultat: `KALLKRITIK-OPTIMERING.md` avsnitt 4.9.

| | Fas 9 |
|---|---|
| Antal träningar | 32 (24 DQN à 1000 episoder, 8 PPO à 1 015 808 steg) |
| Start | 2026-12-01 00:22:05 |
| Slut | 2026-12-01 07:50:40 |
| **Väggtid** | **7 h 28 min** (överlappar fas 8 med ca 20 min) |
| Summa `training_seconds` | 191 485 s (53 h 11 min) |
| Miljösteg totalt | 8 126 464 (PPO) + 9 314 220 (DQN) |

| Grupp | `training_seconds` per körning | Kommentar |
|---|---|---|
| Referens | 3 108–4 502 s | |
| Buffert 100 000 | 1 639–4 774 s | de sista körningarna (frö 14) gick med färre samtidiga och blev därför snabbare |
| Nätverk 512 | 7 248–8 139 s | startade först, med flest samtidiga |
| PPO | 7 775–9 992 s | |

Tiderna är mätta under belastning som varierade och ska inte jämföras (avsnitt 5).

**Två driftproblem, inget påverkade resultaten:**

1. **Första startförsöket föll.** Schemaläggaren (00:17–00:21) anropade `bash` från Python, som på
   den här datorn är WSL-bash och inte ser `C:/`-sökvägar. 15 jobb föll direkt utan att skapa någon
   körningsmapp, och schemaläggaren räknade dem som klara och gick vidare i kön. Åtgärd: Git-bash
   anropas med full sökväg. Kön startades om från början 00:22.
2. **`exp9-buffer100k-s14` hängde sig vid start.** Efter 55 minuter hade processen 15 CPU-sekunder,
   ingen körningsmapp och tom logg. Jag stoppade den och körde samma kommando igen 07:22 med samma
   frusna kod. Den blev klar 07:50. Ingen körning har tagits bort eller bytts ut på grund av sitt
   resultat.

### Totalt för hela projektet (efter fas 9)

| | |
|---|---|
| Träningar | **173** (141 + 32) |
| Episoder | **175 565** nya DQN-träningsepisoder, plus 16 PPO-körningar mätta i miljösteg (16,3 miljoner) |
| Summa `training_seconds` | 615 301 s, **ca 170 h 55 min** beräkningstid |
| Väggtid för de tio senaste serierna | 21 h 27 min + 7 h 28 min − 20 min överlapp = **ca 28 h 35 min** |


## 16. Fas 10: tredje frö-set för buffert 100 000 (frö 17–28)

24 körningar (`exp10-ref` och `exp10-buffer100k`, tolv frö vardera, frö 17–28), med samma **frusna
kopia av koden** och samma schemaläggare (högst åtta samtidiga jobb) som i fas 9. Syftet var att
avgöra om buffert 100 000 (positiv men obekräftad i fas 9) håller på nya frö, med en regel som var
nedskriven före resultaten. Upplägg, regel och resultat: `KALLKRITIK-OPTIMERING.md` avsnitt 4.10.

| | Fas 10 |
|---|---|
| Antal träningar | 24 DQN à 1000 episoder |
| Start | 2026-12-01 08:12:58 |
| Slut | 2026-12-01 11:59:05 |
| **Väggtid** | **3 h 46 min** |
| Summa `training_seconds` | 100 255 s (27 h 51 min) |
| Miljösteg totalt | 9 540 772 (referens 4 591 586, buffert 100 000 4 949 186) |

| Grupp | `training_seconds` per körning | Summa |
|---|---|---|
| Referens | 2 619–5 598 s | 46 882 s |
| Buffert 100 000 | 3 008–6 338 s | 53 373 s |

Tiderna är mätta med upp till åtta samtidiga och varierande belastning (de första sex–åtta körde
samtidigt, de sista färre) och ska inte jämföras (avsnitt 5).

**Resultat i en rad:** buffert 100 000 gav 255,8 mot referensens 264,1 (−8,3, p 0,385), alltså inte
bekräftad och med fel tecken. Referensen höll nivån från fas 1 och fas 9.

**Inga driftproblem.** Alla 24 körningar startade och slutfördes i första försöket, ingen omkörning
och ingen körning bortvald. Schemaläggaren använde Git-bash med full sökväg (åtgärdat efter fas 9).

### Totalt för hela projektet (efter fas 10)

| | |
|---|---|
| Träningar | **197** (173 + 24) |
| Episoder | **199 565** nya DQN-träningsepisoder, plus 16 PPO-körningar mätta i miljösteg (16,3 miljoner) |
| Summa `training_seconds` | 715 556 s, **ca 198 h 46 min** beräkningstid |
| Väggtid för de elva senaste serierna | 28 h 35 min + 3 h 46 min = **ca 32 h 21 min** (fas 10 startade ca 22 min efter att fas 9 var klar) |

## 17. Fas 11: optimerarstudien (urvalet, frö 1–3)

Jämför SGD, Momentum, Nesterov, AdaGrad och RMSProp mot Adam, och mäter tränings-, minnes- och
valideringsförlust vid varje utvärdering. Förhandsplan (frågor, regler, förväntningar) och
resultat: `OPTIMERARE.md`. Tolkning och begränsningar: `KALLKRITIK-OPTIMERING.md` avsnitt 4.11.
Alla körningar använde referensinställningarna (256 × 256, batch 128, lr per optimerare, tau 0,016,
epsilon 0,98 till 0,1, buffert 50 000, 1000 episoder) i en **frusen kodkopia**, med högst åtta
samtidiga jobb.

| | Pilot | Adam-omkörning | Urval |
|---|---|---|---|
| Antal träningar | 28 à 250 episoder (frö 101) | 3 à 1000 (frö 1–3) | 45 à 1000 (frö 1–3) |
| Syfte | placera inlärningstakter | ny loggning, kontroll av reproducerbarhet | steg 1 i planen |
| Summa `training_seconds` | 28 436 s (7 h 54 min) | 11 647 s (3 h 14 min) | ca 131 000 s (ca 36 h 27 min) |
| Miljösteg totalt | 3 247 167 | 1 149 669 | 17 386 363 |

Urvalet gick 2026-12-01 21:22 till 2026-12-02 02:19, **väggtid 4 h 57 min**. Takten var ca 9
körningar i timmen. Tiderna är mätta med åtta samtidiga och ska inte jämföras (KALLKRITIK avsnitt 5).

**Reproducerbarhet.** `exp11-adam-lr6.3e-4-s1..3` gav exakt samma slutpoäng och miljösteg som
`exp1-ref-s1..3` (243,483 / 277,090 / 262,771), så den nya loggningen (`val_loss`, `replay_loss`,
separat slumpgenerator) påverkar inte träningen.

**Resultat i en rad:** bästa inlärningstakt per optimerare gav AdaGrad 265,9, Momentum 258,8,
Nesterov 253,8, RMSProp 251,3 och SGD 244,0 mot Adams 261,1. Ingen skillnad går att skilja från brus
(lägsta möjliga p vid tre mot tre frö är 0,10). Inlärningstakten spelar större roll än optimeraren.

**Inga driftproblem.** Alla 45 körningar startade och slutfördes i första försöket. Schemaläggaren
stoppade ingen. Ingen omkörning, ingen bortvald körning.

**Kandidater till steg 2 (enligt regeln):** AdaGrad 1e-1, Momentum 1e-3, Nesterov 3e-3. Steg 2 är
inte körd. Tre av fem bästa värden ligger i kanten av rutnätet (OPTIMERARE.md 8.1).

**Filer:** `resultat/optimerare-urval.csv`, `resultat/optimerare-forlusttabell.csv`,
`resultat/optimerare-lr-sweep.png`, `resultat/optimerare-forlust.png`,
`resultat/optimerare-forlust-mot-poang.png`, `resultat/optimerare-demo.png` samt `resultat/oversikt.csv`
(kategorierna "Optimerare: …") och `oversikt-*.png`.

### Totalt för hela projektet (efter fas 11)

| | |
|---|---|
| Träningar | **273** (197 + 28 pilot + 3 Adam + 45 urval) |
| Summa `training_seconds` | ca 715 556 s + 28 436 s + 11 647 s + ca 131 000 s = ca 886 700 s, **ca 246 h** beräkningstid |
| Väggtid, urvalet | 4 h 57 min |

## 18. Fas 12: optimerarstudien, bekräftelse (frö 9–16)

Steg 2 i planen (`OPTIMERARE.md` avsnitt 5 och 8.6): de tre kandidaterna som regeln pekade ut efter
urvalet, AdaGrad 1e-1, Momentum 1e-3 och Nesterov 3e-3, på frö 9–16 (8 frö vardera, 24 körningar,
`exp12-<optimerare>-lr<lr>-s9..16`), mot `exp9-ref` (Adam, redan körd). Referensinställningarna,
1000 episoder, frusen kodkopia, högst åtta samtidiga jobb. Tolkning: `KALLKRITIK-OPTIMERING.md`
avsnitt 4.12.

| | Fas 12 |
|---|---|
| Antal träningar | 24 DQN à 1000 episoder |
| Start | 2026-12-02 07:44:11 |
| Slut | 2026-12-02 10:19:59 (23 körningar), omkörningen 10:20:20–10:38:53 |
| **Väggtid** | **2 h 35 min** (+ 18 min för omkörningen) |
| Summa `training_seconds` | 68 104 s (18 h 55 min) |
| Miljösteg totalt | 9 489 803 (AdaGrad 2 921 282, Momentum 3 604 950, Nesterov 2 963 571) |

Tiderna är mätta med upp till åtta samtidiga och varierande belastning (Momentum 1 084–4 440 s,
varav 1 084 s är omkörningen som gick ensam) och ska inte jämföras (KALLKRITIK avsnitt 5).

**Resultat i en rad:** AdaGrad 251,7 (−10,5, p 0,36), Momentum 259,3 (−2,9, p 0,55) och Nesterov
261,4 (−0,8, p 0,86) mot Adams 262,2. Ingen är bekräftad enligt regeln (positiv och p < 0,0167).
AdaGrad föll 14 poäng från urvalet.

**Driftproblem.** En körning, `exp12-momentum-lr1e-3-s14`, kraschade vid start (6 s,
`OSError: WinError 6` vid inläsning av torchs `c10.dll`, ingen körningsmapp skapades). Samma
kommando kördes om ensam med samma frusna kod och gick igenom (264,4). Inget valdes bort.

**Filer:** `resultat/optimerare-bekraftelse.csv`, `resultat/oversikt.csv` (kategorin "Optimerare:
bekräftelse (frö 9–16)").

### Totalt för hela projektet (efter fas 12)

| | |
|---|---|
| Träningar | **297** (273 + 24) |
| Summa `training_seconds` | ca 886 700 s + 68 104 s = ca 954 800 s, **ca 265 h** beräkningstid |
