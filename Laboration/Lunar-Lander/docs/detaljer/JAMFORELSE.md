# Jämförelse av alla körningar

Det här dokumentet förklarar **vad man tittar på** i varje diagram och **vad som tas från varje
körning**. Tidigare hade varje fas sitt eget diagram med egen referens och egna axlar, vilket gjorde
dem svåra att jämföra. Nu finns två samlade diagram som ritas av samma kod för alla körningar:

```powershell
python -m lunar_lander compare          # skriver runs\oversikt.csv, oversikt.md och två diagram
python -m lunar_lander optimizer-study  # skriver optimerarstudiens diagram och tabeller (avsnitt 3.3)
```

Koden finns i `run_data.py`, `comparison.py`, `experiment_catalog.py` och `comparison_plots.py`
(se `ARKITEKTUR.md` 4.15), och för optimerarstudien i `optimizer_study.py` (4.16).

## 1. Läs det här först

| Du undrar | Titta på | Svaret är en |
|---|---|---|
| Hur bra blev inställningen? | `resultat/oversikt-slutpoang.png` | **siffra per körning** (slutpoäng) |
| Hur snabbt lärde den sig? | `resultat/oversikt-kurvor.png` | **kurva per grupp** (median över frö) |
| Vad kostade den? | tabellen i avsnitt 5 | miljösteg och tid |

Tre regler gäller för **alla** körningar och alla diagram:

1. **Varje fråga (kategori) har en egen referens, och allt i kategorin jämförs mot den.** I de sex
   första kategorierna är det DQN-referensen med frö 1–8 (medel 257,8). Bekräftelserna (*nya frö
   9–16*, *tredje frö-set 17–28* och optimerarnas bekräftelse) har varsin referens på sina frö,
   eftersom de frågar om resultaten håller på frö som inte valde ut dem. Optimerarkategorierna i
   urvalet jämförs mot Adam omkörd på frö 1–3.
2. **Bra** betyder slutpoängen, inte kurvan. Kurvan visar hastighet och är brusig.
3. **Steg** betyder miljösteg (en gång `env.step`), för att DQN, som räknar episoder, och PPO,
   som räknar steg, ska kunna ritas på samma axel.

## 2. Vad tas från en körning

Varje körningsmapp i `runs/` bidrar med exakt dessa sex saker, oavsett algoritm eller fas:

| # | Vad | Var det ligger | Hur det är mätt | Används till | Begränsning |
|---|---|---|---|---|---|
| 1 | **Slutpoäng** | `summary.json`, `final_evaluation.mean` | Bästa modellen spelar **100 nya landningar** (utvärderingsfrö = träningsfrö + 20 000), ren greedy-policy | Alla beslut. Pricken i slutpoängsdiagrammet | Det mest pålitliga måttet, men ett enda frö har ändå spridning på 10–25 poäng |
| 2 | **Lyckade landningar** | `summary.json`, `final_evaluation.success_rate` | Andelen av de 100 landningarna som gav ≥ 200 poäng | Kolumnen `success_rate` i tabellen | Lägre än medelpoängen antyder, eftersom en enda krasch väger tungt |
| 3 | **Löpande utvärdering** | `evaluations.csv` | **10 landningar** (frö + 10 000) efter var 50:e episod (DQN) eller varje insamling om 16 384 steg (PPO). Denna utvärdering väljer också vilken modell som blir "bästa" | Kurvorna, och "steg till första utvärdering ≥ 200" | Brusig (10 landningar). Visar hastighet, inte slutresultat |
| 4 | **Miljösteg** | `summary.json`, `env_steps` (plus `episodes.csv` för att placera en DQN-utvärdering på stegaxeln) | Antal anrop till `env.step` under träningen | X-axeln i kurvorna, kolumnen `env_steps` | Utvärderingens egna steg räknas inte |
| 5 | **Träningstid** | `summary.json`, `training_seconds` | Väggtid för träningsloopen | Kolumnen `seconds` | **Jämförs inte mellan grupper.** Antalet samtidiga körningar och annat på datorn varierade (se `TRANINGSLOGG.md` avsnitt 5) |
| 6 | **Frö** | `config.json` | Slumpfröet | Att rita en prick per frö och para ihop körningar | – |

**Vad som medvetet inte tas med** (men finns kvar i mapparna):

- **Träningsbelöningen** (`episodes.csv`, kolumnerna `reward` och `mean_reward_100`). Den inkluderar
  slumpmässiga handlingar (epsilon) och är därför lägre än utvärderingen. Den är bra för att se att
  en enskild körning lär sig, men inte för att jämföra inställningar. Den ritas bara i varje
  körnings egen `learning_curve.png` och i `jamforelse.png`.
- **Epsilon och förlust.** Diagnos för en körning, inte ett resultat. Träningsförlusten ligger i
  `episodes.csv` (`mean_loss`) och sedan optimerarstudien loggar `evaluations.csv` också
  valideringsförlust (`val_loss`) och minnesförlust (`replay_loss`). De används bara i
  optimerarstudiens diagram (avsnitt 3.3), aldrig för att välja inställning. Körningar före studien
  saknar de två kolumnerna.
- **`best.pt` och `last.pt`.** Modellerna själva. `best.pt` är det som slutpoängen mäter. `last.pt`
  används bara för `--resume`. (PPO:s sista modell redovisas separat i `KALLKRITIK-OPTIMERING.md` 4.7.)
- **Videor.** Bara för de fyra första körningarna.

**Hur en grupp räknas.** En grupp är 3–12 körningar med samma inställning och olika frö. För varje
grupp visas alltid: antal frö (n), medel av slutpoängen, spridning (standardavvikelse mellan frö),
skillnad mot kategorins referens och ett **exakt permutationstest** mot referensens frö (åtta, tolv
eller tre beroende på kategori). Testet är oparat (frön med samma nummer är inte parade) och **inte
korrigerat för att 41 grupper testas**. Med fem eller åtta frö syns bara skillnader över ca 15–20
poäng, så "ingen skillnad" betyder "ingen stor skillnad". Med tre frö mot tre frö (optimerarnas urval)
kan p inte bli lägre än 0,10, så urvalet kan inte visa något skilt, bara peka ut kandidater.

## 3. Diagrammen: de två samlade och optimerarstudiens

### 3.1 Slutpoäng: `resultat/oversikt-slutpoang.png`

![Slutpoäng per inställning](../../resultat/oversikt-slutpoang.png)

**Så läser du det:**

- Varje **rad** är en inställning. Varje **prick** är ett frö (en körning). Det **svarta strecket**
  är gruppens medel.
- **Rubrikerna** i fet stil är kategorier, det vill säga frågor. Under varje rubrik står
  **Referens** först (grå prickar), så att varje fråga kan läsas för sig.
- Den **streckade lodräta linjen** är kategorins referensmedel och det **grå fältet** är
  referensens spann (lägsta till högsta fröet), ritade inom just den kategorin. Den **prickade
  linjen vid 200** är gränsen för löst.
- Siffrorna till höger är: antal frö, medel och skillnad mot referensen.

**Vad du ska titta efter:** överlappar prickarna med referensens grå fält? Då går skillnaden inte att
skilja från slump med så få frö. **Standard** ligger helt under fältet. **Tau 0,001** har medel
(230,8) långt under referensen men dess spann överlappar fältets nedre del, och skillnaden bekräftades
i en uppföljning med åtta frö (p 0,005). **DQN med 1 000 000 steg** ligger ovanför hela fältet.

### 3.2 Kurvor: `resultat/oversikt-kurvor.png`

![Inlärningskurvor per kategori](../../resultat/oversikt-kurvor.png)

**Så läser du det:**

- En **ruta per kategori**, samma kategorier som i slutpoängsdiagrammet.
- X-axeln är **miljösteg**, y-axeln är den **löpande utvärderingen** (10 landningar). Y-axeln är
  gemensam för alla rutor. **X-axeln anpassas till rutans längsta kurva** (de flesta DQN-körningar
  slutar vid ca 400 000 steg, PPO och DQN med 1 000 000 steg går till 1 000 000), så titta på
  siffrorna på axeln när du jämför rutor.
- **Svart streckad kurva** = referensen. Den är med i varje ruta. Den **grå lodräta linjen** är där
  referensens träning slutade.
- Varje färgad kurva är **medianen över fröna** i gruppen. Där färre än hälften av körningarna har
  data lämnas kurvan tom, så att en kort körning inte styr slutet.
- Den **prickade linjen vid 200** är gränsen för löst.

**Vad du ska titta efter:** hur tidigt kurvan går över 200 och om den stannar där. Kurvorna är
brusiga (10 landningar per punkt), så små skillnader mellan kurvor betyder inget.
Fortsatta körningar (`DQN, 2000 episoder`) visas som referensens första 1000 episoder följt av de
nya, eftersom de fortsatte från samma körning.

### 3.3 Optimerarstudiens diagram och tabeller

Studien (Adam mot SGD, Momentum, Nesterov, AdaGrad och RMSProp, plan i `OPTIMERARE.md`) har egna
bilder, eftersom den frågar två saker som de samlade diagrammen inte visar: hur resultatet beror på
inlärningstakten, och vad förlusten säger. Resultat och slutsats finns i
[OPTIMERARE-SAMMANFATTNING.md](OPTIMERARE-SAMMANFATTNING.md). Här står bara **hur bilderna läses**.
Alla skapas av `python -m lunar_lander optimizer-study` (efter att alla körningar är färdiga).

| Fil | Visar | Så läser du den |
|---|---|---|
| `resultat/optimerare-lr-sweep.png` | slutpoäng mot inlärningstakt, en ruta per optimerare (urvalet, frö 1–3) | Prick = ett frö, svart streck = medel. Grått fält = Adams spann, streckad linje = Adams medel. **Titta på hur snabbt poängen faller när inlärningstakten ändras**, det skiljer mer än valet av optimerare |
| `resultat/optimerare-sammanfattning.png` | bästa inlärningstakt per optimerare i urval (frö 1–3) och bekräftelse (frö 9–16) | Grått fält och streckad linje är Adam på frö 9–16. En optimerare som ser bäst ut i urvalet och faller i bekräftelsen visar att urvalet överskattar (vinnarens förbannelse). Siffran under är medel |
| `resultat/optimerare-forlust.png` | tränings-, minnes- och valideringsförlust (rad 1, log-axel) och träningsbelöning och utvärdering (rad 2) mot miljösteg | Median över frö, en kolumn per optimerare. **Förlusten är inte ett kvalitetsmått** (målet flyttar sig): jämför med raden under, inte med andra kolumner |
| `resultat/optimerare-forlust-mot-poang.png` | valideringsförlust mot utvärderingspoäng, en prick per utvärdering | Ett moln utan tydlig lutning betyder att förlusten säger lite om hur bra agenten spelar. Spearman i förklaringen är rangkorrelationen |
| `resultat/optimerare-train-val.png` | vänster: de tre förlusterna per grupp, höger: träningsbelöning, utvärdering och slutpoäng | Median över träningens senare hälft. **Validering under träning och minne** betyder ingen tydlig överanpassning. **Utvärdering över träningsbelöning** beror på utforskningen |

Tabellerna: `optimerare-urval.csv` (alla 15 urvalsgrupper mot Adam, kolumnerna `delta` och `p`),
`optimerare-bekraftelse.csv` (kandidaterna mot Adam på frö 9–16, kolumnen `confirmed` är
förhandsregeln: positiv skillnad **och** p under 0,05 delat på antalet kandidater, alltså 0,0167),
`optimerare-forlusttabell.csv` (förluster, `gap` = validering delat med minne, och sambandet förlust–poäng
för alla grupper) och `optimerare-train-val.csv` (förlusterna bredvid måtten).

**Två saker att tänka på:** p-värdena i urvalet kommer från tre frö mot tre och kan bara vara
0,10, 0,20 och så vidare, så de är grova. Och körningarna före studien har ingen förlustloggning, så
Adam på frö 9–16 (`exp9-ref`) saknas i förlustdiagrammen.

## 4. Kartan: vilka körningar ingår i vilken grupp

Samma inställning har ibland körts i flera omgångar (frö 1–3 i en fas, frö 4–8 i en senare), så en
grupp kan bestå av körningar från flera mappar.

| Kategori | Grupp | Körningsmappar i `runs/` | Fas | Analys i `KALLKRITIK-OPTIMERING.md` |
|---|---|---|---|---|
| Utgångsläge | Referens (frö 1–8) | `exp1-ref-s1…3`, `exp3-ref-s4…8` | 1, 3 | 4.1, 4.3 |
| | Standard | `run1-standard-s42`, `run2-standard-s7`, `exp1-standard-s1…3` | start, 1 | 2.1, 4.1 |
| Målnätverket | tau 0,001 | `exp2-slowtarget-s1…3`, `exp3-slowtarget-s4…8` | 2, 3 | 4.3 |
| | tau 0,002 | `exp6-tau002-s1…8` | 6 | 4.6 |
| | tau 0,004 | `exp4-tau004-s1…5` | 4 | 4.4 |
| | tau 0,05 | `exp3-tau005-s1…5` | 3 | 4.3 |
| Nätverksstorlek | 64 | `exp2-hidden64-s1…3`, `exp3-hidden64-s4…8` | 2, 3 | 4.3 |
| | 128 | `exp3-hidden128-s1…5` | 3 | 4.3 |
| | 512 | `exp3-hidden512-s1…5` | 3 | 4.3 |
| Utforskning | Långsam epsilon | `exp2-slowepsilon-s1…3`, `exp4-slowepsilon-s4…8` | 2, 4 | 4.4 |
| | Epsilon per steg, lika långsamt | `exp5-stepslow-s1…8` | 5 | 4.5 |
| | Epsilon per steg, snabbare | `exp5-stepfast-s1…8` | 5 | 4.5 |
| Övriga inställningar | Batch 64 | `exp2-batch64-s1…3`, `exp4-batch64-s4…8` | 2, 4 | 4.4 |
| | Buffert 100 000 | `exp2-buffer100k-s1…3`, `exp4-buffer100k-s4…8` | 2, 4 | 4.4 |
| | Inlärningstakt 5e-4 | `exp2-lr5e4-s1…3`, `exp4-lr5e4-s4…8` | 2, 4 | 4.4 |
| | Utan Double DQN | `exp2-nodouble-s1…3`, `exp4-nodouble-s4…8` | 2, 4 | 4.4 |
| Träningslängd och algoritm | DQN, 2000 episoder | `exp6-long-s1…8` (fortsätter `exp1-ref`/`exp3-ref`) | 6 | 4.6 |
| | DQN, 1 000 000 miljösteg | `exp8-dqn1m-s1…8` | 8 | 4.8 |
| | PPO (Zoo), 1 000 000 miljösteg | `exp7-ppo-s1…8` | 7 | 4.7 |
| Bekräftelse med nya frö (9–16) | Referens (frö 9–16) | `exp9-ref-s9…16` | 9 | 4.9 |
| | Buffert 100 000 | `exp9-buffer100k-s9…16` | 9 | 4.9 |
| | Nätverk 512 | `exp9-hidden512-s9…16` | 9 | 4.9 |
| | PPO (Zoo) | `exp9-ppo-s9…16` | 9 | 4.9 |
| Bekräftelse, tredje frö-set (17–28) | Referens (frö 17–28) | `exp10-ref-s17…28` | 10 | 4.10 |
| | Buffert 100 000 | `exp10-buffer100k-s17…28` | 10 | 4.10 |
| Optimerare: SGD, Momentum, Nesterov, AdaGrad, RMSProp (en kategori var) | Adam (referens, frö 1–3) | `exp11-adam-lr6.3e-4-s1…3` | 11 | 4.11 |
| | tre inlärningstakter per optimerare, 15 grupper | `exp11-<optimerare>-lr<takt>-s1…3` | 11 | 4.11 |
| Optimerare: bekräftelse (frö 9–16) | AdaGrad 1e-1, Momentum 1e-3, Nesterov 3e-3 | `exp12-<optimerare>-lr<takt>-s9…16`, mot `exp9-ref` | 12 | 4.12 |

Referensen i den här kartan är, utom i bekräftelserna och optimerarkategorierna, **frö 1–8**. Äldre avsnitt i `KALLKRITIK-OPTIMERING.md` använder
ibland andra referensmängder (till exempel tio frö, 259,7, eller samma tre frö), så deras
skillnader kan avvika något från siffrorna här. De två frö som bara finns i vissa grupper (42 och 7
i `run1`–`run4`) ingår bara i Standard.

<!-- TABELL -->
## 5. Alla grupper i siffror

Samma tabell finns som `resultat/oversikt.csv` och `resultat/oversikt.md` (den senare är den som står här). Sorterad som i diagrammen. **Skillnad** och **p** är mot
kategorins referens (se avsnitt 2). **Första ≥ 200** är medianen över fröna av det första
miljösteget där den löpande utvärderingen (10 landningar) nådde 200. Tid är väggtid under varierande
belastning och ska inte jämföras (avsnitt 2).

| Kategori | Grupp | n | Medel | Spridning | Lägsta–högsta | Lyckade | Skillnad | p | Miljösteg | Första ≥ 200 | Tid (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Utgångsläge | Referens (frö 1–8) | 8 | 257,8 | 18,2 | 221,5–277,1 | 91 % | – | – | 381 350 | 110 665 | 2 161 |
| Utgångsläge | Standard | 5 | 213,6 | 7,2 | 204,7–221,3 | 73 % | −44,2 | 0,002 | 498 517 | 269 991 | 2 017 |
| Målnätverket (tau) | tau 0,001 | 8 | 230,8 | 14,4 | 197,6–242,5 | 78 % | −27,0 | 0,005 | 456 651 | 202 202 | 2 552 |
| Målnätverket (tau) | tau 0,002 | 8 | 252,9 | 14,2 | 222,0–263,5 | 88 % | −4,9 | 0,552 | 413 588 | 129 970 | 2 204 |
| Målnätverket (tau) | tau 0,004 | 5 | 256,0 | 14,4 | 237,0–274,0 | 88 % | −1,8 | 0,858 | 390 662 | 110 574 | 2 935 |
| Målnätverket (tau) | tau 0,05 | 5 | 259,0 | 11,6 | 245,0–270,7 | 91 % | +1,2 | 0,904 | 381 682 | 103 564 | 2 499 |
| Nätverksstorlek | Nätverk 64 | 8 | 244,2 | 13,5 | 227,3–273,0 | 91 % | −13,6 | 0,110 | 447 584 | 195 307 | 1 769 |
| Nätverksstorlek | Nätverk 128 | 5 | 252,3 | 23,4 | 215,2–271,3 | 87 % | −5,5 | 0,640 | 418 285 | 118 582 | 1 983 |
| Nätverksstorlek | Nätverk 512 | 5 | 270,8 | 14,5 | 245,3–281,1 | 95 % | +13,0 | 0,203 | 367 108 | 70 412 | 4 954 |
| Utforskning (epsilon) | Långsam epsilon (0,995, slut 0,01) | 8 | 252,5 | 28,0 | 194,7–278,9 | 89 % | −5,3 | 0,674 | 314 886 | 123 549 | 2 093 |
| Utforskning (epsilon) | Epsilon per steg, lika långsamt som referensen | 8 | 254,6 | 17,4 | 225,3–271,8 | 91 % | −3,2 | 0,720 | 340 726 | 121 662 | 2 845 |
| Utforskning (epsilon) | Epsilon per steg, snabbare | 8 | 256,9 | 14,4 | 228,2–276,3 | 92 % | −0,9 | 0,912 | 386 762 | 90 832 | 3 098 |
| Övriga inställningar | Batch 64 | 8 | 257,4 | 10,8 | 233,7–271,4 | 90 % | −0,4 | 0,958 | 400 245 | 92 951 | 2 280 |
| Övriga inställningar | Buffert 100 000 | 8 | 265,7 | 9,6 | 246,3–276,0 | 92 % | +7,8 | 0,314 | 397 928 | 84 986 | 2 532 |
| Övriga inställningar | Inlärningstakt 5e-4 | 8 | 258,1 | 18,4 | 217,6–274,0 | 90 % | +0,3 | 0,974 | 392 656 | 102 300 | 2 466 |
| Övriga inställningar | Utan Double DQN | 8 | 261,9 | 14,9 | 229,0–277,0 | 92 % | +4,1 | 0,631 | 377 297 | 86 811 | 2 237 |
| Träningslängd och algoritm | DQN, 2000 episoder (fortsatt referens) | 8 | 271,2 | 9,8 | 258,3–284,0 | 94 % | +13,4 | 0,082 | 647 908 | 110 665 | 3 725 |
| Träningslängd och algoritm | DQN, 1 000 000 miljösteg | 8 | 278,5 | 3,5 | 274,4–282,8 | 97 % | +20,7 | 0,002 | 1 000 078 | 110 665 | 9 927 |
| Träningslängd och algoritm | PPO (Zoo), 1 000 000 miljösteg | 8 | 251,1 | 10,2 | 230,0–263,6 | 97 % | −6,7 | 0,380 | 1 015 808 | 557 056 | 5 495 |
| Bekräftelse med nya frö (9–16) | Referens (frö 9–16) | 8 | 262,2 | 11,6 | 246,9–279,3 | 90 % | – | – | 384 696 | 93 818 | 3 722 |
| Bekräftelse med nya frö (9–16) | Referens (frö 1–8) | 8 | 257,8 | 18,2 | 221,5–277,1 | 91 % | −4,4 | 0,593 | 381 350 | 110 665 | 2 161 |
| Bekräftelse med nya frö (9–16) | Buffert 100 000 | 8 | 272,6 | 4,0 | 264,5–276,7 | 97 % | +10,4 | 0,034 | 412 065 | 101 014 | 3 735 |
| Bekräftelse med nya frö (9–16) | Nätverk 512 | 8 | 270,4 | 10,5 | 253,8–281,8 | 93 % | +8,2 | 0,156 | 367 517 | 81 968 | 7 549 |
| Bekräftelse med nya frö (9–16) | PPO (Zoo), 1 000 000 miljösteg | 8 | 255,0 | 16,8 | 217,6–274,3 | 96 % | −7,2 | 0,365 | 1 015 808 | 540 672 | 8 929 |
| Bekräftelse, tredje frö-set (17–28) | Referens (frö 17–28) | 12 | 264,1 | 12,6 | 234,4–279,4 | 92 % | – | – | 382 632 | 75 816 | 3 907 |
| Bekräftelse, tredje frö-set (17–28) | Buffert 100 000 | 12 | 255,8 | 25,9 | 180,2–272,7 | 88 % | −8,3 | 0,385 | 412 432 | 101 384 | 4 448 |
| Optimerare: SGD | Adam (referens, frö 1–3) | 3 | 261,1 | 16,9 | 243,5–277,1 | 92 % | – | – | 383 223 | 53 795 | 3 882 |
| Optimerare: SGD | SGD, lr 1e-2 | 3 | 218,2 | 10,0 | 207,3–226,8 | 79 % | −42,9 | 0,100 | 458 047 | 205 757 | 3 878 |
| Optimerare: SGD | SGD, lr 3e-2 | 3 | 244,0 | 12,6 | 236,2–258,5 | 85 % | −17,2 | 0,200 | 391 245 | 146 280 | 3 000 |
| Optimerare: SGD | SGD, lr 1e-1 | 3 | 146,3 | 63,8 | 76,2–201,2 | 53 % | −114,8 | 0,100 | 337 558 | 216 978 | 2 264 |
| Optimerare: Momentum | Momentum, lr 1e-3 | 3 | 258,8 | 6,5 | 254,2–266,2 | 92 % | −2,4 | 0,900 | 459 746 | 177 607 | 3 729 |
| Optimerare: Momentum | Momentum, lr 3e-3 | 3 | 252,9 | 13,0 | 238,2–262,9 | 87 % | −8,2 | 0,600 | 362 302 | 68 909 | 2 965 |
| Optimerare: Momentum | Momentum, lr 1e-2 | 3 | 203,7 | 52,1 | 155,6–259,0 | 80 % | −57,4 | 0,200 | 274 819 | 84 166 | 1 972 |
| Optimerare: Nesterov | Nesterov, lr 3e-3 | 3 | 253,8 | 7,2 | 248,7–262,0 | 89 % | −7,3 | 0,600 | 373 790 | 104 281 | 2 501 |
| Optimerare: Nesterov | Nesterov, lr 1e-2 | 3 | 231,8 | 41,2 | 184,3–258,7 | 80 % | −29,4 | 0,400 | 268 224 | 68 228 | 2 259 |
| Optimerare: Nesterov | Nesterov, lr 3e-2 | 3 | 125,4 | 3,0 | 122,0–127,8 | 45 % | −135,8 | 0,100 | 258 951 | 203 242 | 2 294 |
| Optimerare: AdaGrad | AdaGrad, lr 1e-2 | 3 | 240,0 | 9,7 | 228,9–246,3 | 84 % | −21,1 | 0,300 | 532 291 | 260 945 | 3 531 |
| Optimerare: AdaGrad | AdaGrad, lr 3e-2 | 3 | 237,9 | 29,3 | 204,8–260,5 | 84 % | −23,2 | 0,400 | 480 191 | 145 011 | 3 365 |
| Optimerare: AdaGrad | AdaGrad, lr 1e-1 | 3 | 265,9 | 11,2 | 253,0–272,7 | 93 % | +4,8 | 0,700 | 369 918 | 128 049 | 2 879 |
| Optimerare: RMSProp | RMSProp, lr 1e-4 | 3 | 231,4 | 28,6 | 206,4–262,6 | 76 % | −29,7 | 0,200 | 468 425 | 191 506 | 2 633 |
| Optimerare: RMSProp | RMSProp, lr 3e-4 | 3 | 251,3 | 20,8 | 228,7–269,6 | 85 % | −9,9 | 0,600 | 449 923 | 135 131 | 3 406 |
| Optimerare: RMSProp | RMSProp, lr 1e-3 | 3 | 226,3 | 24,1 | 200,9–248,9 | 76 % | −34,8 | 0,200 | 310 024 | 76 038 | 3 064 |
| Optimerare: bekräftelse (frö 9–16) | AdaGrad, lr 1e-1 (frö 9–16) | 8 | 251,7 | 26,6 | 201,2–274,1 | 88 % | −10,5 | 0,359 | 365 160 | 69 266 | 2 132 |
| Optimerare: bekräftelse (frö 9–16) | Momentum, lr 1e-3 (frö 9–16) | 8 | 259,3 | 7,1 | 244,9–265,7 | 94 % | −2,9 | 0,554 | 450 619 | 170 732 | 3 573 |
| Optimerare: bekräftelse (frö 9–16) | Nesterov, lr 3e-3 (frö 9–16) | 8 | 261,4 | 6,8 | 254,3–271,4 | 91 % | −0,8 | 0,864 | 370 446 | 117 997 | 2 808 |
<!-- /TABELL -->

## 6. De äldre diagrammen: vad de visar och hur de förhåller sig till de nya

De äldre diagrammen är kvar eftersom de visar detaljer som de samlade inte gör, men de är **inte
jämförbara med varandra**: de använder olika referenser, olika x-axlar och olika mått.

| Fil | Visar | X | Y | Vad en prick eller kurva är | Referens i bilden | Ersätts av |
|---|---|---|---|---|---|---|
| `<körning>/learning_curve.png` (en per körning) | En körnings träning | episod | belöning | blå = en episods **träningsbelöning**, rullande medel över 100, punkter med felstaplar = löpande utvärdering, nedre ruta = epsilon | – | Behåll: den enda bilden av en enskild körning |
| `resultat/jamforelse.png` | Standard mot referens, de fyra första körningarna | episod | rullande träningsbelöning och löpande utvärdering | en körning (frö 42 och 7) | – | Kurvdiagrammet (rutan *Utgångsläge*) |
| `resultat/ablation.png` | En ändring i taget, tre frö | – | slutpoäng | prick = frö, streck = medel | referens 261 (3 frö), standard 214 (3 frö) | Slutpoängsdiagrammet (8 frö) |
| `resultat/fas3.png` | Bekräftelse: tau och nätverksstorlek | – | slutpoäng | prick = frö, streck = medel | referens 260 (**10 frö**) | Slutpoängsdiagrammet |
| `resultat/fas4.png` | De fem återstående ändringarna med åtta frö | – | slutpoäng | prick = frö, streck = medel | referensens frö 1–8 | Slutpoängsdiagrammet |
| `resultat/fas5.png` | Epsilon per steg | – och episod | slutpoäng, samt epsilon per episod | prick = frö. Vänster: slutpoäng. Höger: epsilon | referensens frö 1–8 | Slutpoängsdiagrammet. Epsilonkurvan finns bara här |
| `resultat/fas6.png` | Längre träning och tau | 1000/2000 episoder, tau (logaritmisk) | slutpoäng | vänster: linje = ett frö före och efter (parad). Höger: prick = frö | referensens frö 1–8 | Delvis. **Den parade linjen mellan 1000 och 2000 episoder finns bara här** |
| `resultat/fas7.png` | PPO mot DQN | miljösteg | löpande utvärdering, och slutpoäng | vänster: median och spann över frö. Höger: prick = frö | referensens frö 1–8 | Båda samlade diagrammen |

**Varför de äldre ser olika ut:** `ablation.png` jämför mot en referens med tre frö, `fas3.png` mot
tio, och `jamforelse.png` ritar träningsbelöning (med slumpmässiga handlingar), vilket ger lägre
kurvor än utvärderingen. Det är därför man inte kan lägga dem bredvid varandra och läsa av skillnader.

## 7. Slutsatser från det samlade underlaget

Det här är det som de samlade diagrammen och tabellen stöder. Detaljer och förbehåll finns i
`KALLKRITIK-OPTIMERING.md`.

1. **Det som tydligt flyttade resultatet**: referensens samlade inställningar mot Standard (+44,
   213,6 → 257,8), och inom dem ett snabbare uppdaterat mål-nätverk (tau 0,016). Med tau 0,001 i
   stället hamnar referensen 27 poäng lägre (p 0,005). Standard skiljer sig från referensen i flera
   saker på en gång, så de 44 poängen kan inte fördelas på enskilda ändringar.
2. **Som ändrar små saker** (högst ca 14 poäng, inte säkerställt med åtta frö): buffert 100 000, nätverk 64
   och 128, epsilon per steg, batch 64, inlärningstakt 5e-4, utan Double DQN, tau 0,002–0,05.
3. **Mer träning hjälper DQN:s bästa modell**: 257,8 (381 000 steg), 271,2 (648 000), 278,5
   (1 000 000), och spridningen mellan frö krymper (18,2 → 3,5). Den stora effekten är mot
   referensen (p 0,002). Sista modellen efter 1 000 000 steg ger bara 258,9, så vinsten kräver att
   man väljer en bra kontrollpunkt.
4. **DQN 1 000 000 steg: bästa kontrollpunkten slog PPO** med Zoo-inställningar (+27,4, p 0,0002)
   vid samma miljöbudget, men **sista modellen gör det inte** (258,9 mot 251,7, p 0,40). Alla
   siffror i tabellen och diagrammen gäller bästa modellen. PPO är jämnare under träningen, DQN
   kommer till 200 mycket tidigare (110 665 mot 557 056 steg). Förbehåll i
   `KALLKRITIK-OPTIMERING.md` 4.8: DQN är justerad av mig, PPO inte.
5. **Bekräftelse på nya frö (9–16)**: varken buffert 100 000 (+10,4, p 0,034) eller nätverk 512
   (+8,2, p 0,16) uppfyllde förhandsregeln (p < 0,017). Båda har positivt tecken, och buffert
   100 000 är dessutom mycket jämnare (spridning 4,0 mot 11,6). Referensen (262,2) och PPO (255,0)
   höll samma nivå som på frö 1–8. Se `KALLKRITIK-OPTIMERING.md` 4.9.
6. **Tredje frö-setet (17–28, tolv frö per grupp, regel nedskriven i förväg) avgjorde buffert
   100 000: inte bekräftad.** Skillnaden mot referensen blev −8,3 (p 0,39), alltså fel tecken, och
   spridningen blev större (25,9 mot 12,6). Över alla tre frö-set blir skattningen +3,3 (p 0,43).
   Tidigare +7,8 och +10,4 var med största sannolikhet brus. Referensen (264,1) höll samma
   nivå som i de två första seten. Se `KALLKRITIK-OPTIMERING.md` 4.10.

7. **Optimerarna (fas 11 och 12): ingen slog Adam, så vi behåller Adam 6,3e-4.** Urvalet på frö 1–3
   pekade ut AdaGrad 1e-1, Momentum 1e-3 och Nesterov 3e-3. På åtta nya frö blev de −10,5, −2,9 och
   −0,8 poäng mot Adam (p 0,36, 0,55 och 0,86, gräns 0,0167), alltså ingen bekräftad. AdaGrad föll 14
   poäng från urvalet till bekräftelsen. Inlärningstakten betyder mer än optimeraren (25–128 poäng
   mellan tre värden inom en optimerare, 22 mellan optimerarnas bästa). Förlusten (tränings-, minnes-
   och valideringsförlust) följer optimerarens uppdateringsregel och inte spelkvaliteten, och det
   syns ingen överanpassning. **Förbehåll:** grundinställningen är justerad med Adam och ärvdes av de
   andra, så jämförelsen är inte helt rättvis mot dem. Se `OPTIMERARE-SAMMANFATTNING.md`.

## 8. Begränsningar i den samlade bilden

- **Olika många frö per grupp** (3–12). Fler frö ger en säkrare siffra, så en grupp med fem frö är
  mindre pålitlig än en med åtta, trots att pricken ser likadan ut. Antalet står alltid vid raden.
- **Flera tester utan korrigering.** Med 41 jämförelser mot en referens kan någon skillnad se ut att
  vara verklig av ren slump. Bekräftade resultat är de som testats om med åtta frö (tau 0,001 och
  Standard). Av dem som testats om på nya frö (4.9, 4.10, 4.12) bekräftades ingen av förhandsreglerna.
- **Optimerarnas urval har tre frö per grupp mot Adams tre**, så p kan inte bli lägre än 0,10. Där
  används tabellen för att välja kandidater, inte för att dra slutsatser.
- **Referensen är en blandning av fas 1 och fas 3** (frö 1–3 och 4–8), körda vid olika tillfällen.
  Det syns ingen systematisk skillnad mellan serierna, men det är inte testat separat.
- **Kurvorna bygger på 10 landningar per punkt** och visar hastighet. Beslut ska fattas på
  slutpoängen.
- **Tiderna** är mätta under olika belastning och används inte för att jämföra.

## 9. Skapa om allt

```powershell
python -m lunar_lander compare                       # alla körningar i runs\
python -m lunar_lander compare --runs-dir andra\runs # en annan mapp
python -m lunar_lander optimizer-study               # optimerarstudiens diagram och tabeller
```

`compare` skriver `oversikt.md`. Tabellen i avsnitt 5 är den filen: ersätt raderna mellan
`<!-- TABELL -->` och `<!-- /TABELL -->` (från och med tabellrubriken) när körningar tillkommit.
`optimizer-study` kräver att alla studiens körningar är färdiga och säger annars vilken grupp som
saknas.

Nya grupper läggs till i `default_groups()` och `default_categories()` i
`lunar_lander/experiment_catalog.py`. En körning utan `summary.json` (den pågår fortfarande) hoppas över och
räknas inte med i n.
