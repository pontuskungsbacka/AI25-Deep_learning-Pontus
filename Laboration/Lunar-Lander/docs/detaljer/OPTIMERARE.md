# Optimerarstudien: förlust, mått och optimerare

Det här dokumentet är **förhandsplanen**. Den är skriven före studiekörningarna (urvalet startar
kvällen 2026-12-01) och ändras inte efteråt, förutom att avsnitt 8 (resultat) fylls i. Om något
avviker från planen står det under avsnitt 9.

Källor: arXiv 1609.04747 (Ruder, översikt av gradientmetoder) och 1412.6980 (Adam) hämtades och
lästes under arbetet. Resten av teorin (Nesterov 1983, AdaGrad, RMSProp, DQN) står här **från
minnet** och är markerad så. Torch-standardvärdena är kontrollerade mot den installerade
versionen.

## 1. Frågor

1. **Förlust och mått.** Vad säger tränings- och valideringsförlusten om hur bra agenten spelar,
   jämfört med träningsbelöning och utvärderingspoäng?
2. **Optimerare.** Ger Momentum, Nesterov, AdaGrad, RMSProp eller vanlig SGD ett bättre eller
   jämförbart resultat än Adam, när alla får en rimlig inlärningstakt?
3. **Visualisering.** Hur ser uppdateringsreglerna ut på enkla landskap, och hur ser förlust- och
   måttkurvorna ut i själva DQN-träningen?

## 2. Vad som mäts: fyra kurvor (och en femte)

| Namn | Definition i projektet | Var det loggas |
|---|---|---|
| Träningsförlust | Medel av Huber-TD-förlusten över träningsstegen i varje episod | `episodes.csv`, `mean_loss` |
| Valideringsförlust | Samma förlust på övergångarna från utvärderingens egna giriga landningar. Agenten har aldrig lärt sig av dem | `evaluations.csv`, `val_loss` |
| Minnesförlust | Samma förlust på 2 048 jämnt fördelade övergångar ur erfarenhetsminnet, mätt vid utvärdering | `evaluations.csv`, `replay_loss` |
| Träningsmått | Belöningen i träningsepisoden (med utforskning) | `episodes.csv`, `reward` |
| Valideringsmått | Utvärderingens medelpoäng (10 landningar, utan utforskning) | `evaluations.csv`, `mean` |

**Varför det inte är som i vanlig övervakad inlärning (viktiga förbehåll):**

- DQN:s mål är *rörligt*: målnätverket och minnet ändras hela tiden, så förlusten har ingen fast
  botten. En förlust som stiger kan betyda att agenten börjat landa längre och möter nya
  situationer, alltså framsteg. Förlusten är därför **inte** ett kvalitetsmått.
- Valideringsdata är inte slumpmässigt undanhållen data ur samma fördelning. De kommer från den
  giriga policyn, medan minnet är fyllt av utforskande policyer. Skillnaden mellan validerings- och
  minnesförlust blandar alltså överanpassning och fördelningsskifte, och de går inte att skilja åt
  här.
- Träningsmåttet har utforskning (epsilon ≥ 0,1) och utvärderingen har det inte, så de ska inte
  jämföras som "tränings- mot testfel". Skillnaden visar mest vad utforskningen kostar.
- Förlusterna mäts med olika optimerare på samma skala (Huber), men en optimerare med låg förlust
  kan ändå spela sämre. Det är just det vi vill se, och vi mäter det med Spearman-korrelation
  mellan valideringsförlust och utvärderingspoäng.

## 3. Optimerarna

Alla är `torch.optim` med torch-standardvärden utom inlärningstakten (`lr`). Samma gradientklippning
(norm 10), samma Huber-förlust, samma nätverk och samma allt annat som referensen (hidden 256,
batch 128, buffert 50 000, tau 0,016, epsilon-avtagande 0,98, slut 0,1, 1000 episoder).

| Optimerare | Uppdatering (förenklat, g = gradient) | Torch-inställning |
|---|---|---|
| SGD | w ← w − lr·g | momentum 0 |
| Momentum | v ← 0,9·v + g; w ← w − lr·v | momentum 0,9 |
| Nesterov | som Momentum men gradienten tas i förväg, där hastigheten är på väg | momentum 0,9, `nesterov=True` |
| AdaGrad | G ← G + g²; w ← w − lr·g/(√G + ε), per vikt | eps 1e-10, ingen lr-avklingning |
| RMSProp | G ← 0,99·G + 0,01·g²; w ← w − lr·g/(√G + ε) | alpha 0,99, eps 1e-8, utan momentum |
| Adam | glidande medel av g (β₁ 0,9) och g² (β₂ 0,999), med bias-korrigering | eps 1e-8, `fused=True` |

Skillnaden mellan Adam och RMSProp i den här inställningen är alltså i praktiken momentum plus
bias-korrigering. Momentum 0,9 är det vanliga värdet ur litteraturen (från minnet) och har inte
tuningats. Ingen optimerare har viktavklingning.

## 4. Förväntningar (nedskrivna före resultaten)

Underlag: pilot med *ett* frö (101), 250 episoder, alltså andra frö än studiens (1–3). Piloten
användes bara för att placera inlärningstakterna. Dess poäng är inte resultat.

Före körningarna förväntar jag mig:

1. **Adam och RMSProp ligger nära varandra** (inom ca 15 poäng) och ligger överst, eftersom båda
   skalar steget per vikt.
2. **AdaGrad blir sämre sent i träningen**, eftersom summan G bara växer och steget krymper. Den
   kan ändå ligga bra vid 1000 episoder om inlärningstakten är tillräckligt hög.
3. **SGD blir sämst** och mest känslig för inlärningstakten, eftersom gradientens storlek varierar
   mycket i DQN.
4. **Momentum och Nesterov ligger nära varandra** (skillnad under ca 10 poäng) och mellan SGD och
   Adam.
5. **Förlust säger litet om poäng över optimerare**: Spearman mellan valideringsförlust och
   utvärderingspoäng ligger nära noll eller har svagt tecken i hela materialet. Inom en körning
   kan förlusten stiga medan poängen stiger.
6. **Valideringsförlust / minnesförlust är över 1** (agenten är sämre på sina egna giriga
   landningar än på minnet), men jag kan inte skilja överanpassning från fördelningsskifte.

Om något av detta *inte* håller är det ett resultat och redovisas så.

## 5. Upplägg

**Steg 0, pilot (klar).** 28 körningar à 250 episoder, frö 101 (`runs/pilot11-*`, 27 för de fem optimerarna och en för Adam), för att hitta
vilka inlärningstakter som ligger runt toppen för varje optimerare. Resultat och placering finns i
avsnitt 6. Ingen slutsats om vilken optimerare som är bäst dras ur piloten.

**Steg 1, urval (kvällen 2026-12-01).** Tre inlärningstakter per optimerare × frö 1–3 = 15 grupper,
45 körningar à 1000 episoder (`exp11-<optimerare>-lr<lr>-s<frö>`). Jämförelsen är Adam (6,3e-4,
omkörd med ny loggning på frö 1–3, `exp11-adam-lr6.3e-4-s1..3`). Adam-omkörningen gav exakt samma
slutpoäng som `exp1-ref-s1..3` (243,5, 277,1 och 262,8), så den nya loggningen påverkar inte
träningen. Adams medel på frö 1–3 är **261,1**. Körningarna går i en frusen kodkopia med högst åtta
samtidiga jobb. Körordningen är sådan att mittvärdet i varje rutnät körs först, så att ett
avbrott lämnar jämförbara grupper.

**Visualiseringar** (efter urvalet, `optimizer_study.py` och `optimizer_demo.py`):

- `python -m lunar_lander optimizer-demo`: optimerarna på tre testlandskap (smal dal, Rosenbrock,
  sadelpunkt), var och en med den inlärningstakt i rutnätet 1e-4 till 1 som ger lägst medelförlust
  (log-skala) på just landskapet. Det är en mekanismdemo. Rangordningen överförs inte till DQN, och
  stora inlärningstakter för Adam och RMSProp ser "bäst" ut här men svänger kring minimum.
- Inlärningstakt mot slutpoäng, en ruta per optimerare (urvalet).
- Tränings-, minnes- och valideringsförlust samt tränings- och utvärderingsmått mot miljösteg, en
  kolumn per optimerare (bästa inlärningstakt).
- Valideringsförlust mot utvärderingspoäng (Spearman) och en tabell (`loss_table`).

**Frusen kod.** Körningarna går i en kopia av `lunar_lander/` som tas vid start. Pilot och
Adam-omkörningen kördes i en tidigare kopia som bara skiljer sig i etiketter, demon och
jämförelsekoden, alltså inte i något som påverkar träningen (kontrollerat med `diff`).

**Steg 2, bekräftelse (senare, inte denna natt).** Bäst av tre inlärningstakter på tre frö är
utvalt, så skillnaden mot Adam överskattas (vinnarens förbannelse). Därför bekräftas på nya frö:

- *Kandidater:* för varje optimerare utom Adam, inlärningstakten med högst medelpoäng på frö 1–3.
  Optimeraren går vidare om den medelpoängen är **högst 10 poäng under Adams 261,1**, alltså minst
  251,1. Högst **tre** optimerare går vidare (de med högst medel). Funktionen är
  `optimizer_study.stage_two_candidates`.
- *Körning:* varje kandidat med sin utvalda inlärningstakt på frö 9–16 (`exp12-…`, åtta frö,
  frusen kodkopia), jämförd mot den befintliga `exp9-ref` (Adam, samma frö).
- *Beslutsregel:* en kandidat räknas som **bekräftat bättre än Adam** om skillnaden mot `exp9-ref`
  är positiv *och* exakt tvåsidigt permutationstest ger p < 0,05 / (antal kandidater), alltså
  p < 0,017 vid tre kandidater. Allt annat redovisas som obekräftat. Ingen annan jämförelse på de
  fröna räknas som bekräftande.
- Om ingen optimerare är konkurrenskraftig bekräftas inget, och resultatet är att Adam är kvar.

**Det som inte planeras:** jämförelser mellan optimerarna sinsemellan utöver det som står ovan,
fler frö för urvalet, finjustering av momentumvärdet eller av andra optimerar-parametrar.

## 6. Pilotresultat (frö 101, 250 episoder, poäng efter 100 landningar)

Adam (6,3e-4): 249,1.

| Optimerare | Inlärningstakt: poäng |
|---|---|
| SGD | 1e-3: −169 · 3e-3: −166 · 1e-2: −28 · **3e-2: 165** · 1e-1: 87 |
| Momentum | 1e-4: −223 · 3e-4: −65 · 1e-3: 164 · **3e-3: 232** · **1e-2: 230** · 3e-2: 78 |
| Nesterov | 1e-4: −104 · 3e-4: −83 · 1e-3: 75 · 3e-3: 121 · **1e-2: 157** · 3e-2: 94 |
| AdaGrad | 1e-3: −27 · 3e-3: 118 · 1e-2: 65 · **3e-2: 241** · 1e-1: 198 |
| RMSProp | 3e-5: −66 · 1e-4: 53 · **3e-4: 242** · 1e-3: 201 · 3e-3: 171 |

Rutnätet för urvalet (tre per optimerare, varje topp omsluten av ett värde på vardera sidan i
pilotens grova rutnät, utom Momentum där 3e-3 och 1e-2 låg lika):

| Optimerare | Inlärningstakter i urvalet |
|---|---|
| SGD | 1e-2 · 3e-2 · 1e-1 |
| Momentum | 1e-3 · 3e-3 · 1e-2 |
| Nesterov | 3e-3 · 1e-2 · 3e-2 |
| AdaGrad | 1e-2 · 3e-2 · 1e-1 |
| RMSProp | 1e-4 · 3e-4 · 1e-3 |

Rutnätet är med flit grovt (steg ca ×3). Pilotens enda frö är brusigt (bland annat är Nesterov
sämre än Momentum vid samma inlärningstakt, vilket troligen är brus), så toppen kan ligga
mellan två punkter.

## 7. Kritiska begränsningar (redan nu)

- **Orättvisa till Adams fördel.** Adams inlärningstakt 6,3e-4 kommer från Zoons "Tuned"-post och
  är bara jämförd med 5e-4 (8 frö, −1,6, p 0,84). Men resten av grundinställningen (nätverk,
  `tau`, batch, epsilon, buffert) är justerad med Adam i tidigare faser, och de andra optimerarna
  ärver den. De andra får dessutom ett grovt rutnät med tre inlärningstakter. Adam kan alltså vara
  bättre anpassad än alla andra, och utfallet "Adam bäst" säger inte att Adam är bäst vid optimal
  inlärningstakt för alla. Det motsatta (en annan optimerare vinner) är däremot ett starkt
  resultat, eftersom det vinner trots detta.
- **Vinnarens förbannelse** för de andra: det bästa av tre värden på tre frö är utvalt. Därför
  steg 2.
- **Tre frö i urvalet** ger bara synlighet för skillnader på minst ca 20–30 poäng (grov uppskattning, inte beräknad).
  Med standardavvikelse ca 17 mellan frö (Adam 243–277) betyder "inom 10 poäng" att optimeraren inte kan skiljas från Adam.
- **Rangordningen på landskapen (`optimizer-demo`) överförs inte till DQN.** Den visar
  uppdateringsregeln, inte vilken som är bäst här.
- **En nätverksstorlek, en förlustfunktion, ett värde på momentum, en klippgräns.** Andra
  inställningar kunde ändra rangordningen.
- **Samtidiga jobb.** Upp till åtta körs samtidigt, så tiderna är inte jämförbara mellan körningar.
- **Förlust som mått** har de förbehåll som står i avsnitt 2.
- **Beräkningstid.** Tidigare faser gav ca 6,5 körningar i timmen vid åtta samtidiga. 45 körningar
  tar alltså ca 7 timmar, och bekräftelsen (upp till 24 körningar) ryms inte samma natt.

## 8. Resultat (steg 1, urvalet)

*Förväntningarna i avsnitt 4 står kvar oförändrade ovan. Utfallet jämförs med dem i 8.3.*

Alla 45 körningar (2026-12-01 21:22 till 2026-12-02 02:19, väggtid 4 h 57 min, högst åtta samtidiga)
startade och slutfördes i första försöket. Siffrorna är slutpoäng efter 100 landningar, tre frö
(1–3). Adam är `exp11-adam-lr6.3e-4-s1..3`: **261,1** (243,5 · 277,1 · 262,8, spridning 16,9, 92 %
lyckade landningar, 383 223 miljösteg i snitt). Källa: `resultat/optimerare-urval.csv` (poäng) och
`resultat/optimerare-forlusttabell.csv` (förluster). Diagram: `resultat/optimerare-lr-sweep.png`,
`optimerare-forlust.png`, `optimerare-forlust-mot-poang.png`, `optimerare-demo.png`.

### 8.1 Slutpoäng per optimerare och inlärningstakt

Fet stil = bästa inlärningstakt för optimeraren. Skillnad och p gäller mot Adam (261,1). p är det
exakta tvåsidiga permutationstestet, tre mot tre.

| Optimerare | lr | Slutpoäng per frö (1 · 2 · 3) | Medel | Spridning | Skillnad mot Adam | p | Lyckade | Miljösteg |
|---|---|---|---|---|---|---|---|---|
| SGD | 1e-2 | 227 · 207 · 221 | 218,2 | 10,0 | −42,9 | 0,10 | 79 % | 458 047 |
| SGD | **3e-2** | 259 · 237 · 236 | **244,0** | 12,6 | −17,2 | 0,20 | 85 % | 391 245 |
| SGD | 1e-1 | 161 · 76 · 201 | 146,3 | 63,8 | −114,8 | 0,10 | 53 % | 337 558 |
| Momentum | **1e-3** | 256 · 266 · 254 | **258,8** | 6,5 | −2,4 | 0,90 | 92 % | 459 746 |
| Momentum | 3e-3 | 263 · 258 · 238 | 252,9 | 13,0 | −8,2 | 0,60 | 87 % | 362 302 |
| Momentum | 1e-2 | 156 · 259 · 196 | 203,7 | 52,1 | −57,4 | 0,20 | 80 % | 274 819 |
| Nesterov | **3e-3** | 249 · 251 · 262 | **253,8** | 7,2 | −7,3 | 0,60 | 89 % | 373 790 |
| Nesterov | 1e-2 | 259 · 184 · 252 | 231,8 | 41,2 | −29,4 | 0,40 | 80 % | 268 224 |
| Nesterov | 3e-2 | 126 · 122 · 128 | 125,4 | 3,0 | −135,8 | 0,10 | 45 % | 258 951 |
| AdaGrad | 1e-2 | 229 · 246 · 245 | 240,0 | 9,7 | −21,1 | 0,30 | 84 % | 532 291 |
| AdaGrad | 3e-2 | 261 · 248 · 205 | 237,9 | 29,3 | −23,2 | 0,40 | 84 % | 480 191 |
| AdaGrad | **1e-1** | 272 · 253 · 273 | **265,9** | 11,2 | +4,8 | 0,70 | 93 % | 369 918 |
| RMSProp | 1e-4 | 225 · 263 · 206 | 231,4 | 28,6 | −29,7 | 0,20 | 76 % | 468 425 |
| RMSProp | **3e-4** | 270 · 256 · 229 | **251,3** | 20,8 | −9,9 | 0,60 | 85 % | 449 923 |
| RMSProp | 1e-3 | 249 · 229 · 201 | 226,3 | 24,1 | −34,8 | 0,20 | 76 % | 310 024 |

**Läsning.**

- **Ingen optimerare kan skiljas från Adam.** Med tre mot tre frö är det *lägsta möjliga* p 0,10
  (två av tjugo uppdelningar är lika extrema), så ingen jämförelse kan nå under 0,10 hur stor
  skillnaden än är. Det här är en gräns i upplägget, inte ett resultat. Adams egen spridning
  mellan frö är 16,9, så skillnader på under ca 10–15 poäng går inte att avgöra.
- **Bästa inlärningstakt per optimerare**, i ordning: AdaGrad 265,9 (+4,8) · Adam 261,1 · Momentum
  258,8 (−2,4) · Nesterov 253,8 (−7,3) · RMSProp 251,3 (−9,9) · SGD 244,0 (−17,2). Alla ligger
  inom 22 poäng från Adam och fem av sex inom 10, men det är *bäst av tre* på tre frö (vinnarens
  förbannelse, avsnitt 7), så rangordningen mellan dem är inte belagd.
- **Inlärningstakten betyder mer än optimeraren.** Inom en optimerare skiljer det 25–128 poäng
  mellan de tre värdena. Mellan optimerarnas bästa värden skiljer det 22. Höga värden är
  tydligt dåliga för alla optimerare utom AdaGrad: Nesterov 3e-2 (alla tre frö ca 125), SGD 1e-1
  och Momentum 1e-2 (en med stor spridning).
- **Tre av fem optimerare har sitt bästa värde i kanten av rutnätet.** AdaGrad bäst vid 1e-1
  (högsta värdet; pilotens 250 episoder hade 3e-2 bäst), Momentum vid 1e-3 och Nesterov vid 3e-3
  (lägsta värdena; pilotens bästa låg högre). Toppen kan alltså ligga utanför det som testats, och
  kantvärdena är sannolikt inte optimala. Piloten (ett frö, 250 episoder) förutsade inte
  rangordningen vid 1000 episoder. Planen har ingen finjustering (avsnitt 5), så detta är en
  begränsning och inget som körts.
- **Miljösteg.** Alla körningar har 1000 episoder, inte lika många steg. Optimerarna med få steg
  (Nesterov 3e-2, Momentum 1e-2: 259 000–275 000 mot Adams 383 000) har haft kortare episoder. Om
  antalet uppdateringar följer antalet steg har de också fått färre uppdateringar (inte
  kontrollerat). Jämförelsen är alltså vid lika många *episoder*, inte lika många steg.

### 8.2 Kandidater till steg 2 enligt förhandsregeln

Regeln (avsnitt 5): bästa lr per optimerare, medel minst 251,1 (Adam minus 10), högst tre, bäst
först. Funktionen `optimizer_study.stage_two_candidates` gav:

1. **AdaGrad, lr 1e-1** (265,9)
2. **Momentum, lr 1e-3** (258,8)
3. **Nesterov, lr 3e-3** (253,8)

RMSProp 3e-4 (251,3) klarar marginalen med 0,2 poäng men är fjärde och faller bort mot taket på tre.
Bekräftelsetröskeln blir då p < 0,0167 på frö 9–16 mot `exp9-ref`. Steg 2 kördes inte samma natt,
som planen sa.

**Beslut att köra steg 2 (2026-12-02, nedskrivet före körningarna).** Användaren valde att köra
bekräftelsen som planen står, utan att först utöka rutnäten. Därför gäller planen oförändrad:
kandidaterna är de tre ovan med de inlärningstakter som valdes (AdaGrad 1e-1, Momentum 1e-3,
Nesterov 3e-3), frö 9–16, 1000 episoder, referensinställningarna, frusen kodkopia (`frozen12`, som
bara skiljer sig från urvalets kopia i `experiment_catalog.py` och `optimizer_study.py`, inget som
påverkar träningen), högst åtta samtidiga jobb, 24 körningar (`exp12-<optimerare>-lr<lr>-s9..16`).
Jämförelsen är mot `exp9-ref` (Adam, samma frö, redan körd). Beslutsregeln i avsnitt 5 gäller:
bekräftad om skillnaden är positiv och p < 0,0167 (exakt tvåsidigt permutationstest, åtta mot
åtta). Allt annat redovisas som obekräftat. Inga andra jämförelser på de fröna räknas som
bekräftande. Att tre toppar ligger i rutnätets kant (8.1) kvarstår som begränsning och ändrar inte
regeln. Ett p under 0,0167 med åtta mot åtta kräver en tydlig skillnad: den lägsta möjliga p vid
åtta mot åtta är 2/12 870 ≈ 0,00016.

### 8.3 Utfallet mot förväntningarna i avsnitt 4

| # | Förväntan (nedskriven före) | Utfall |
|---|---|---|
| 1 | Adam och RMSProp inom ca 15 poäng, båda överst | **Delvis.** RMSProp −9,9, alltså inom 15. Men RMSProp är femma av sex. AdaGrad och Momentum ligger över |
| 2 | AdaGrad blir sämre sent i träningen | **Stöds inte.** AdaGrad har bäst medel (265,9) vid 1e-1. Vid lägre lr (1e-2, 3e-2) är den 21–23 under Adam. Jag har inte analyserat kurvornas sena del separat, bara slutpoängen |
| 3 | SGD sämst och mest känslig | **Delvis.** SGD har lägst bästa värde (244,0), men bara 7 under RMSProp och inte skild från Adam (p 0,20). Mest känslig är Nesterov (125–254), inte SGD (146–244), men rutnäten ligger olika, så det är ingen ren jämförelse |
| 4 | Momentum och Nesterov inom ca 10 poäng, mellan SGD och Adam | **Stämmer.** 258,8 mot 253,8 (5,0), båda mellan 244,0 och 261,1 |
| 5 | Förlust säger litet om poäng, Spearman nära noll eller svagt tecken | **Delvis.** Se 8.4: nära noll för de bästa inställningarna (−0,02 över deras sammanslagna utvärderingar), men måttligt negativ över alla (−0,29), driven av dåliga inlärningstakter. Förlusten stiger medan poängen stiger i flera körningar, som väntat |
| 6 | Valideringsförlust/minnesförlust över 1 | **Stämmer inte.** Medianen i träningens senare hälft är 0,75. Över 1 endast för tre av 16 grupper (AdaGrad 1e-1: 1,03, SGD 1e-1: 1,08, Nesterov 3e-2: 1,14), alla med hög lr. SGD 1e-1 och Nesterov 3e-2 hade sämre poäng, men AdaGrad 1e-1 hade urvalets högsta medelpoäng (265,9) |

### 8.4 Förlust och mått (fråga 1)

Tabell: median över utvärderingarna i träningens senare hälft, per körning och sedan median över
frö. `gap` = valideringsförlust / minnesförlust. Spearman = rangkorrelation mellan
valideringsförlust och utvärderingspoäng över gruppens alla utvärderingar (minus = lägre förlust
hör ihop med högre poäng). Bästa lr per optimerare:

| Optimerare | lr | Träningsförlust | Minnesförlust | Valideringsförlust | gap | Spearman |
|---|---|---|---|---|---|---|
| Adam | 6,3e-4 | 0,543 | 0,567 | 0,474 | 0,89 | +0,32 |
| SGD | 3e-2 | 1,195 | 1,077 | 0,899 | 0,73 | +0,02 |
| Momentum | 1e-3 | 0,781 | 0,698 | 0,602 | 0,86 | +0,28 |
| Nesterov | 3e-3 | 0,775 | 0,746 | 0,606 | 0,81 | +0,14 |
| AdaGrad | 1e-1 | 0,667 | 0,600 | 0,613 | 1,03 | −0,15 |
| RMSProp | 3e-4 | 0,540 | 0,531 | 0,506 | 0,84 | +0,17 |

(Alla 16 grupper: `resultat/optimerare-forlusttabell.csv`.)

- **Förlust är inget kvalitetsmått här.** Slår man ihop alla utvärderingar från de sex bästa
  inställningarna (360 stycken) är Spearman −0,02. Medelvärdet av de sex gruppernas egna värden i
  tabellen är +0,13. Inom en grupp är tecknet oftast *plus* (hög förlust hör ihop med hög poäng), alltså motsatsen till vad
  man väntar sig av ett felmått. Tänkbar orsak (obelagd): en agent som landar längre möter fler
  och svårare situationer. Kurvorna visar det: i `optimerare-forlust.png` stiger tränings- och
  minnesförlusten för Momentum från ca 0,3 till ca 0,8 medan utvärderingspoängen stiger från ca 50
  till ca 250.
- **Över alla 16 grupper (15 från urvalet och Adam)** är rangkorrelationen mot poäng −0,29 (valideringsförlust),
  −0,47 (minnesförlust) och −0,51 (träningsförlust). Den kommer mest från att dåliga
  inlärningstakter har både hög förlust och låg poäng (SGD 1e-1, Nesterov 3e-2 har förluster
  1,7 respektive 1,7), alltså skillnaden *mellan* inställningar och inte inom en körning.
- **Optimerarna ligger på olika förlustnivåer vid samma poäng.** Adam och RMSProp (0,47–0,51)
  ligger lägst, SGD högst (0,90) trots att SGD 3e-2 spelar nästan lika bra. Förlusten visar alltså
  mest hur optimeraren stegar och säger litet om hur bra agenten är.
- **Validering under minne.** Agentens förlust på sina egna giriga landningar är lägre än på
  minnet (gap 0,75). Jag kan inte skilja om det beror på att giriga landningar är lättare att
  förutsäga eller på något annat (avsnitt 2). Det är *inte* ett tecken på överanpassning, som
  skulle ge gap över 1.

### 8.5 Vad jag kan och inte kan påstå

- **Kan:** att inget av de fem alternativen är klart bättre än Adam i det här urvalet, och att
  fyra av dem (AdaGrad, Momentum, Nesterov, RMSProp) kan ligga lika högt. Att inlärningstakten
  spelar större roll än valet av optimerare. Att förlusten inte följer spelkvaliteten.
- **Kan inte:** att Adam är bäst. Adam har fått mer justering (avsnitt 7) och ändå vinner inget
  över den, men urvalet har tre frö och en spridning på 17 poäng. Att AdaGrad är bäst (+4,8, p 0,7).
  Att optimerarna rangordnas som i tabellen.
- **Gäller bara** 1000 episoder, ett nätverk (256 × 256), Huber-förlust, gradientklippning 10 och
  momentum 0,9.

### 8.6 Steg 2: bekräftelse på nya frö (9–16)

Körd 2026-12-02 07:44 till 10:20 (omkörningen av en körning till 10:39), med de tre kandidaterna
från 8.2 och regeln från avsnitt 5, oförändrad. Frö 9–16, 1000 episoder, frusen kodkopia, högst åtta
samtidiga jobb. Jämförelse: `exp9-ref` (Adam, samma frö). Beslutsregel: positiv skillnad *och*
p < 0,0167 (exakt tvåsidigt permutationstest, åtta mot åtta). Källa:
`resultat/optimerare-bekraftelse.csv`, `resultat/oversikt.csv` (kategorin "Optimerare: bekräftelse").

| Grupp | Slutpoäng per frö (9 · 10 · … · 16) | Medel | Spridning | Lägsta | Lyckade | Skillnad mot Adam | p | Beslut |
|---|---|---|---|---|---|---|---|---|
| Adam (`exp9-ref`) | 260,1 · 267,8 · 249,2 · 254,6 · 246,9 · 279,3 · 273,8 · 265,9 | **262,2** | 11,6 | 246,9 | 90,4 % | – | – | – |
| AdaGrad 1e-1 | 253,2 · 262,9 · 267,4 · 273,2 · 261,3 · 220,5 · 201,2 · 274,1 | 251,7 | 26,6 | 201,2 | 88,2 % | −10,5 | 0,359 | inte bekräftad |
| Momentum 1e-3 | 264,3 · 244,9 · 265,7 · 263,0 · 260,5 · 264,4 · 253,4 · 258,2 | 259,3 | 7,1 | 244,9 | 93,5 % | −2,9 | 0,555 | inte bekräftad |
| Nesterov 3e-3 | 254,3 · 255,8 · 254,5 · 261,2 · 261,0 · 271,4 · 271,0 · 261,8 | 261,4 | 6,8 | 254,3 | 91,0 % | −0,8 | 0,864 | inte bekräftad |

**Beslut enligt den nedskrivna regeln: ingen optimerare är bekräftad som bättre än Adam.** Alla
tre skillnaderna är negativa (−10,5, −2,9, −0,8), och p-värdena (0,36–0,86) ligger långt över
gränsen 0,0167. Resultatet enligt avsnitt 5 är att **Adam är kvar**.

**Jämförelse med urvalet** (samma inställning, frö 1–3 mot frö 9–16):

| Kandidat | Urvalet (frö 1–3) | Bekräftelsen (frö 9–16) | Förändring |
|---|---|---|---|
| AdaGrad 1e-1 | 265,9 | 251,7 | −14,2 |
| Momentum 1e-3 | 258,8 | 259,3 | +0,5 |
| Nesterov 3e-3 | 253,8 | 261,4 | +7,6 |

AdaGrad, som hade högsta medlet i urvalet (+4,8 mot Adam), föll 14 poäng och ligger 10,5 under Adam
med klart större spridning (26,6 mot 11,6; två frö under 221). Det är vad vinnarens förbannelse
(avsnitt 7) förutsäger: en inställning som väljs för att den ser bäst ut på tre frö överskattas. Hos
Momentum och Nesterov är resultaten stabila eller bättre än i urvalet.

**Beskrivande, inte bekräftande (alla 11 frö, 1–3 + 9–16):** medel Momentum 259,2, Nesterov 259,3,
AdaGrad 255,6, Adam 261,9. Regeln räknar den här sammanslagningen inte som bekräftelse.

**Vad jag kan och inte kan påstå.**

- **Kan:** att varken AdaGrad 1e-1, Momentum 1e-3 eller Nesterov 3e-3 är bekräftade som bättre
  än Adam, och att Adam därför är kvar som standard. Att Momentum 1e-3 och Nesterov 3e-3 ligger
  jämsides med Adam (−2,9 och −0,8) på nya frö. Med en grov normalapproximation (±2 standardfel,
  ej beräknad av koden) kan en skillnad på ca ±10 poäng åt båda håll inte uteslutas för dem, och ca
  ±20 för AdaGrad. Att AdaGrads fördel i urvalet inte höll.
- **Kan inte:** att dessa optimerare är *lika bra* som Adam eller *sämre*. Åtta mot åtta frö med
  spridning 7–27 kan bara skilja skillnader på några tiotal poäng, och ett p över gränsen är inte
  bevis för ingen skillnad.
- **Spridningen** hos Momentum (7,1) och Nesterov (6,8) är lägre än hos Adam (11,6). Det är en
  observation och inte beslutsunderlag. Samma sorts låga spridning i ett litet urval (buffert 100 000,
  fas 9) höll inte i nästa frö-set (KALLKRITIK 4.9–4.10).
- **Gäller bara** de tre utvalda inlärningstakterna. Att tre toppar ligger i rutnätets kant (8.1) är
  fortfarande obehandlat: ingen finjustering är körd.

**Förlust, kandidaterna på frö 9–16** (samma mått som 8.4; `exp9-ref` har ingen förlustloggning, så
Adam saknas). Median över träningens senare hälft:

| Kandidat | Träningsförlust | Minnesförlust | Valideringsförlust | gap | Spearman |
|---|---|---|---|---|---|
| AdaGrad 1e-1 | 0,585 | 0,574 | 0,541 | 0,95 | +0,01 |
| Momentum 1e-3 | 0,754 | 0,741 | 0,531 | 0,73 | +0,32 |
| Nesterov 3e-3 | 0,735 | 0,693 | 0,559 | 0,79 | +0,31 |

Samma mönster som i 8.4: valideringsförlusten ligger *under* minnesförlusten (median 0,82 per
grupp, aldrig över 1 för någon grupp; enskilda utvärderingar kan ligga över 1, högst ca 2,8) och sambandet mellan förlust och poäng är svagt och med plustecken (+0,22 över de tre
grupperna). Förlust är fortsatt inget kvalitetsmått för DQN.

**Tid och steg:** 24 körningar, summa `training_seconds` 68 104 s (18 h 55 min), 9 489 803
miljösteg. Väggtid 2 h 35 min för de 23 första, plus 18 min för omkörningen.

## 9. Avvikelser från planen

- **Urvalet (steg 1):** inga avvikelser. Alla 45 körningar startade och slutfördes i första
  försöket, ingen stoppades av schemaläggaren, ingen omkörning och ingen bortvald.
- **Bekräftelsen (steg 2):** planen följdes oförändrad (kandidater, frö, regel, tröskel). En körning,
  `exp12-momentum-lr1e-3-s14`, kraschade vid start efter 6 sekunder med `OSError: WinError 6` när
  Windows skulle läsa in `c10.dll` i torch (ingen körningsmapp skapades, inget resultat fanns). Jag
  körde om *exakt samma kommando* (samma frö 14, samma frusna kod, samma flaggor) ensam efteråt, och
  den gick igenom: 264,4. Ingen körning valdes bort eller valdes ut på resultatet. Loggen från
  kraschen är sparad som `…s14.FEL-start.log` i scratchpaden. Samma åtgärd som för det hängda jobbet
  i fas 9.
- **Rättelse till avsnitt 7 (införd efter studien och nu inarbetad i avsnitt 7).** Avsnitt 7 sa
  först att Adams inlärningstakt 6,3e-4 "valdes i tidigare faser, delvis på samma frö 1–3". Det
  stämde inte: värdet kommer från Zoons "Tuned"-post (KALLKRITIK 3.2), och jag har bara jämfört det
  med 5e-4 (8 frö, −1,6, p 0,84). Det som är justerat med Adam i tidigare faser är
  *grundinställningen* (nätverk, `tau`, batch, epsilon, buffert), som de andra optimerarna ärvde.
  Se `OPTIMERARE-SAMMANFATTNING.md` avsnitt 2.
- **Frusen kod i steg 2** (`frozen12`) skiljer sig från urvalets bara i `experiment_catalog.py`
  (kandidaterna lades till) och `optimizer_study.py` (diagramaxlar), inte i något som påverkar
  träningen (kontrollerat med `diff`).
- **Efter resultaten ändrades** bara diagramkoden (`optimizer_study._draw_sweep_panel` visar nu
  bara rutnätets värden på x-axeln, eftersom etiketterna överlappade för Nesterov). Ingen
  beräkning och ingen regel ändrades.
