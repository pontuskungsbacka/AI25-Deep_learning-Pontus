# Optimerarstudien i korthet: Adam mot de andra

Sammanfattning av hela studien (urval på frö 1–3 och bekräftelse på frö 9–16). Detaljer, regler och
alla siffror: [OPTIMERARE.md](OPTIMERARE.md) (förhandsplan, resultat 8.1–8.6) och
[KALLKRITIK-OPTIMERING.md](KALLKRITIK-OPTIMERING.md) 4.11–4.12. Inga nya körningar gjordes för
den här sammanfattningen. Allt kommer från de 100 körningar som redan fanns (28 pilot, 3 Adam, 45
urval, 24 bekräftelse) och de äldre Adam-körningarna (`exp9-ref` m.fl.).

## 1. Beslut och svar

- **Vi fortsätter med Adam (inlärningstakt 6,3e-4) och avslutar studien här.** Ingen av de fem
  andra optimerarna slog Adam, så det finns inget skäl att byta.
- **Ingen optimerare är bekräftad som bättre än Adam.** De tre som uppfyllde regeln för
  bekräftelse blev sämre eller lika: AdaGrad −10,5, Momentum −2,9, Nesterov −0,8 poäng mot
  Adams 262,2 (p 0,36–0,86, gräns 0,0167). RMSProp och SGD kom inte med i bekräftelsen enligt
  regeln (de låg 9,9 respektive 17,2 under Adam i urvalet).
- **Momentum och Nesterov ligger jämsides med Adam.** Det är inte samma sak som "lika bra": med åtta
  frö kan vi inte se skillnader på några poäng.
- **Förlusten (träning och validering) säger inte hur bra agenten spelar.** Se avsnitt 4.
- **Adam har fått mer justering än de andra, men inte på det sätt jag först trodde.** Se avsnitt 2.
  Det gör jämförelsen något orättvis mot de andra, men det ändrar inte beslutet.

## 2. Har Adam fått mer optimering än de andra?

Kort svar: ja, men på *andra* inställningar än inlärningstakten. Och jag har en rättelse att göra.

**Rättelse.** I planen (OPTIMERARE.md avsnitt 7) och i KALLKRITIK 4.11 stod att Adams inlärningstakt
6,3e-4 "valdes i tidigare faser, delvis på frö 1–3". Det stämmer inte. Värdet 6,3e-4 kommer från
RL Baselines3 Zoos `dqn.yml` (underhållarnas "Tuned"-post för LunarLander). Jag har bara jämfört det
med ett annat värde, 5e-4, på åtta frö: ingen skillnad (−1,6, p 0,84). Jag har inte sökt efter
Adams inlärningstakt på frö 1–3.

**Vad varje optimerare faktiskt fick:**

| | Adam | SGD, Momentum, Nesterov, AdaGrad, RMSProp |
|---|---|---|
| Grundinställning (nätverk 256, batch 128, buffert 50 000, tau 0,016, epsilon 0,98 till 0,1) | Zoons "Tuned"-värden (översatta till min kod) och mina ablationer, ca 180 DQN-körningar i fas 1–10, **alla med Adam** | Ärvde exakt samma värden. Ingen egen justering |
| Inlärningstakt | Två värden jämförda (6,3e-4 och 5e-4, lika) | Pilot med 5–6 värden (ett frö, 250 episoder) och sedan tre värden på frö 1–3 |
| Momentum (β) och andra inre värden | torch-standard | torch-standard, Momentum/Nesterov fast 0,9 |
| Jämförelse | frö 1–3 och frö 9–16 | samma frö |

**Vad som talar för att orättvisan är begränsad:**

- Adams stora justeringsvinst ligger i `tau` och nätverksstorlek, inte i optimeraren. Referensen gav
  Adam 263,6 mot standardinställningens 213,6 (fem frö, +50). Av det kommer mest `tau` 0,016 (−40 om
  man sätter tillbaka det) och nätverk 256 (−22). Det är inte Adam-specifikt, och **de andra
  optimerarna fick samma `tau` och nätverk gratis**. Därför hamnar deras bästa (244–266) nära Adams
  referens och långt över Adam med standardinställning (213,6).
- På inlärningstakten, det som skiljer optimerare mest, fick de andra *mer* sökning än Adam, inte mindre.

**Vad som kan gynna Adam och som jag inte har kontrollerat:**

- `tau`, batch, nätverk, epsilon och gradientklippning är justerade med Adam. Ett annat
  `tau` eller en annan batchstorlek kan passa t.ex. SGD bättre. Hur mycket det skulle ge är okänt.
- Tre bästa värden (AdaGrad 1e-1, Momentum 1e-3, Nesterov 3e-3) låg i kanten av rutnätet, så deras
  verkliga toppar kan ligga utanför det jag testade. Momentum 0,9 är inte justerad.
- Det motsatta gäller också: urvalet (bäst av tre på tre frö) *överskattar* de andra. Det syntes
  tydligt för AdaGrad, som föll 14 poäng på nya frö. Bekräftelsen rättade den överskattningen och
  fördelade därmed resultatet till Adams fördel, vilket är rätt sätt att räkna.

**Vad det betyder.** Orättvisan kan dölja att ett alternativ egentligen vore bättre, men den kan inte
förklara att alternativen hamnade *nära* Adam. Och vi väljer Adam av ett annat skäl än att den vann:
ingen skilde sig, och Adam har redan en väl undersökt konfiguration (referensen, i flera frö-set).

**Vad en riktigt rättvis jämförelse skulle kräva (inte körd):** justera `tau`, batch och nätverk
för varje optimerare, söka inlärningstakten tätare och utanför kanterna, och köra minst åtta till tolv
frö per kandidat. Det är i storleksordningen ett dygn av körningar (grov uppskattning från takten 8–9
körningar i timmen). Vi har bestämt oss för att inte göra det.

## 3. Tydlig jämförelse av optimerarna

Bästa inlärningstakt per optimerare i urvalet (tre värden, frö 1–3, 1000 episoder), och för tre av
dem bekräftelsen (frö 9–16, åtta frö, mot Adam på samma frö).

| Optimerare | Bästa lr | Urval (frö 1–3) | mot Adam (261,1) | Bekräftelse (frö 9–16) | mot Adam (262,2) | p | Beslut | Känslighet för lr (bäst minus sämst av tre) | Valideringsförlust |
|---|---|---|---|---|---|---|---|---|---|
| **Adam** | 6,3e-4 | 261,1 | – | 262,2 | – | – | referens | ej mätt (5e-4 lika) | 0,47 |
| AdaGrad | 1e-1 | 265,9 | +4,8 | 251,7 | −10,5 | 0,36 | inte bekräftad | 28 | 0,61 |
| Momentum | 1e-3 | 258,8 | −2,4 | 259,3 | −2,9 | 0,55 | inte bekräftad | 55 | 0,60 |
| Nesterov | 3e-3 | 253,8 | −7,3 | 261,4 | −0,8 | 0,86 | inte bekräftad | 128 | 0,61 |
| RMSProp | 3e-4 | 251,3 | −9,9 | – | – | – | fjärde, föll bort mot taket på tre | 25 | 0,51 |
| SGD | 3e-2 | 244,0 | −17,2 | – | – | – | under marginalen (251,1) | 98 | 0,90 |

![Slutpoäng per optimerare](../../resultat/optimerare-sammanfattning.png)

**Var och en i klartext:**

- **Adam:** jämn och stabil (spridning 12–18 mellan frö i de olika frö-seten), hög poäng. Inlärningstakten
  är inte undersökt brett (bara 6,3e-4 mot 5e-4, lika), så hur känslig Adam är för den vet jag inte.
- **AdaGrad:** såg bäst ut i urvalet men höll inte. Behöver hög inlärningstakt (vid 1e-2 och 3e-2
  är den 21–23 poäng under Adam) och blev mer ojämn på nya frö (spridning 26,6, två frö under 221).
- **Momentum:** lika med Adam vid 1e-3, men tappar kraftigt vid 1e-2 (204). Jämn spridning (7,1).
- **Nesterov:** lika med Adam vid 3e-3 på nya frö, men mycket känslig: vid 3e-2 landar alla tre frö på
  ca 125.
- **RMSProp:** nära (−9,9) men inte bekräftad (kom inte med i steg 2 enligt regeln). Skiljer sig från
  Adam i praktiken bara genom att sakna momentum och bias-korrigering (OPTIMERARE.md avsnitt 3).
- **SGD:** lägst bästa värde (244,0) och högst förlust. Fungerar med rätt inlärningstakt men har inget
  försprång.
- **Det som betyder mest är inlärningstakten, inte optimeraren.** Inom en optimerare skiljer det
  25–128 poäng mellan tre värden. Mellan optimerarnas bästa skiljer det 22.

## 4. Tränings- och valideringsvärden: vad säger de?

Fem mått loggades (OPTIMERARE.md avsnitt 2): **träningsförlust** (under inlärningen),
**minnesförlust** (urval ur erfarenhetsminnet), **valideringsförlust** (på utvärderingens egna giriga
landningar, som agenten aldrig lärt sig av), **träningsbelöning** (med utforskning) och
**utvärderingspoäng** (utan utforskning). Siffrorna är median över träningens senare hälft.

![Tränings- mot valideringsvärden](../../resultat/optimerare-train-val.png)

| Grupp (frö) | Träningsförlust | Minnesförlust | Valideringsförlust | Träningsbelöning | Utvärdering | Slutpoäng |
|---|---|---|---|---|---|---|
| Adam (1–3) | 0,54 | 0,57 | 0,47 | 240 | 256 | 261 |
| AdaGrad 1e-1 (1–3) | 0,67 | 0,60 | 0,61 | 228 | 257 | 266 |
| Momentum 1e-3 (1–3) | 0,78 | 0,70 | 0,60 | 247 | 258 | 259 |
| Nesterov 3e-3 (1–3) | 0,78 | 0,75 | 0,61 | 225 | 248 | 254 |
| RMSProp 3e-4 (1–3) | 0,54 | 0,53 | 0,51 | 243 | 249 | 251 |
| SGD 3e-2 (1–3) | 1,20 | 1,08 | 0,90 | 175 | 210 | 244 |
| AdaGrad 1e-1 (9–16) | 0,59 | 0,57 | 0,54 | 233 | 236 | 252 |
| Momentum 1e-3 (9–16) | 0,75 | 0,74 | 0,53 | 247 | 253 | 259 |
| Nesterov 3e-3 (9–16) | 0,74 | 0,69 | 0,56 | 233 | 258 | 261 |

(`exp9-ref` har ingen förlustloggning, så Adam finns bara med på frö 1–3. Tabell: `resultat/optimerare-train-val.csv`.)

**Vad jag tar med mig:**

1. **Det finns ingen tydlig överanpassning.** Valideringsförlusten ligger *under* tränings- och
   minnesförlusten (förhållande validering/minne median 0,75–0,82; bara i 23 % av utvärderingarna är
   den högre än träningsförlusten). Typisk överanpassning vore tvärtom. Jag kan inte säga *varför*
   den är lägre: en trolig orsak (obelagd) är att giriga landningar är jämnare och lättare att
   förutsäga än utforskande, men det går inte att skilja från andra förklaringar.
2. **Måttet följer samma mönster: utvärderingen ligger över träningsbelöningen** med 3–35 poäng.
   Det beror på utforskningen (epsilon ≥ 0,1 i träning, noll i utvärdering), inte på underanpassning.
   Störst skillnad har SGD (35 poäng), som också är sämst.
3. **Förlust är inget kvalitetsmått för DQN.** Över de sex bästa inställningarnas sammanslagna
   utvärderingar (360 stycken) är sambandet mellan valideringsförlust och poäng −0,02 (medelvärdet
   av gruppernas egna värden är +0,13), och inom enskilda grupper oftast *plus* (hög förlust,
   hög poäng; ca +0,3 för Adam på frö 1–3 och för Momentum och Nesterov på frö 9–16). DQN:s mål rör sig, och en agent
   som lär sig landa längre möter nya, svårare situationer, så förlusten kan stiga medan poängen
   stiger. Det syns i kurvorna (`resultat/optimerare-forlust.png`).
4. **Över alla 16 grupper är sambandet måttligt negativt** (−0,29 för valideringsförlust, −0,47 för
   minnesförlust, −0,51 för träningsförlust). Det kommer från att *dåliga* inlärningstakter har både
   hög förlust och låg poäng (Nesterov 3e-2 och SGD 1e-1 har valideringsförlust 1,7), alltså skillnaden
   mellan inställningar, inte inom en körning.
5. **Förlustens nivå följer optimerarens uppdateringsregel, inte spelkvaliteten.** SGD har dubbelt
   så hög förlust som Adam (0,90 mot 0,47) men bara 17 poäng lägre poäng. Förlusten kan alltså inte
   användas för att rangordna optimerarna.
6. **Praktiskt bruk av förlusten:** de två sämsta grupperna (Nesterov 3e-2, SGD 1e-1) sticker ut med
   valideringsförlust runt 1,7, så den kan varna för *misslyckade* körningar. Mindre dåliga grupper
   syns inte (Momentum 1e-2, poäng 204, har 0,80), och den kan inte rangordna bra körningar. Välj på
   utvärderingspoäng på separata frö.

## 5. Slutsats

Fortsätt med Adam (6,3e-4) och referensinställningen. Momentum 1e-3 och Nesterov 3e-3 är
rimliga alternativ om man vill ha en enklare optimerare, men de ger ingen påvisbar vinst. AdaGrad 1e-1
och SGD rekommenderas inte. Förlust används inte som urvalsmått. Orättvisan mot de andra (grundinställningen
är justerad med Adam) är verklig men begränsad och ändrar inte beslutet.

## 6. Filer

- `resultat/optimerare-sammanfattning.png`, `resultat/optimerare-train-val.png`, `resultat/optimerare-train-val.csv`
  (den här sammanfattningen)
- `resultat/optimerare-lr-sweep.png`, `resultat/optimerare-forlust.png`, `resultat/optimerare-forlust-mot-poang.png`,
  `resultat/optimerare-demo.png`, `resultat/optimerare-urval.csv`, `resultat/optimerare-forlusttabell.csv`,
  `resultat/optimerare-bekraftelse.csv`, `resultat/oversikt.csv` (resultat)
- Kod: `lunar_lander/optimizer_study.py`, `lunar_lander/optimizers.py`,
  `lunar_lander/experiment_catalog.py`
