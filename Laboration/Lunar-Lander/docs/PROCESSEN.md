# Processen: så tränades och valdes modellen

Det här är den sammanhållna berättelsen om hur DQN-agenten för `LunarLander-v3` togs fram: vilka
frågor som ställdes, vad som kördes, vad som kom ut och vad som inte går att påstå. Alla siffror
kommer från körningarna och har kontrollerats mot rådata (se avsnitt 8). Den som vill ha mer
detaljer hittar dem i [detaljerna](detaljer/) (avsnitt 10).

## 1. Kort sammanfattning

- **Uppgiften:** träna en agent som landar i `LunarLander-v3` med DQN eller PPO och motivera hur
  resultatet mäts.
- **Vad som räknas som lyckat:** en landning är lyckad vid minst 200 poäng (Gymnasiums gräns). En
  modell räknas som löst när medelpoängen över 100 nya landningar är minst 200. Dessutom redovisas
  andelen landningar som når 200 och den sämsta landningen, eftersom ett bra medel kan dölja enstaka
  krascher.
- **Resultat:** den slutliga modellen (DQN, 1 000 000 miljösteg, frö 3) fick **284,1 poäng i medel
  över 300 landningar som varken träning eller urval hade sett**, och 99,7 % av landningarna nådde
  200. Alla åtta DQN-körningar med samma budget låg mellan 266 och 288.
- **Det som betydde mest:** ett snabbt målnätverk (`tau` 0,016 i stället för 0,001) och ett
  tillräckligt stort nätverk (256 i stället för 64 neuroner per lager). Batchstorlek, inlärningstakt,
  buffert, epsilon-schema, Double DQN och val av optimerare gav ingen skillnad som går att skilja
  från slump med åtta frö.
- **Arbetssättet:** 297 träningar. Frågor och beslutsregler skrevs ner innan resultaten sågs, och
  varje fynd bekräftades på nya frö innan det fick räknas.

## 2. Vad som finns i repot och vad som inte gör det

| Mapp eller fil | Innehåll |
|---|---|
| `lunar_lander/` | koden (DQN, träning, utvärdering, PPO-jämförelse, optimerarstudie) |
| `tests/` | 99 tester |
| `models/` | den slutliga modellen (`dqn-1m-seed3.pt`) med konfiguration och sammanfattning |
| `resultat/` | de sammanställda diagrammen och tabellerna som dokumentationen hänvisar till |
| `scripts/` | skriptet som valde slutmodell (`valj_slutmodell.py`) |
| `docs/` | den här filen och [detaljerna](detaljer/) |
| `DQN-steg-for-steg.ipynb` | förenklad DQN i en notebook, för att förstå principen |

**Råkörningarna ligger inte i repot.** Mappen `runs/` (297 träningar, ca 1,9 GB med checkpoints)
är utesluten med `.gitignore`. De siffror som dokumentationen bygger på finns kvar i
`resultat/oversikt.csv` och de andra tabellerna där. Det betyder att tabellerna i repot går att läsa
och kontrollera, men att de enskilda körningarna inte går att räkna om utan att köra om träningen.
Slutmodellen och dess utvärdering går däremot att köra om direkt (avsnitt 7).

## 3. Hur resultat mäts

**Poäng och lyckad landning.** Poängen är miljöns belöning summerad över en landning. En landning
med minst 200 poäng räknas som lyckad.

**Tre sorters utvärdering, med olika slumpfrö.** Samma landning får aldrig användas både för att
välja och för att rapportera, annars blir siffran för bra.

| Utvärdering | Landningar | Frö | Används till |
|---|---|---|---|
| Löpande, var 50:e episod | 10 | körningens frö + 10 000 | välja `best.pt` under träningen. Bullrig (standardfel ca 17–27 poäng) |
| Slutlig, efter träningen | 100 | körningens frö + 20 000 | **jämförelser mellan inställningar**. Alla tabeller bygger på den |
| Slutval av modell, serie A | 200 | 1 000 000 och uppåt | välja bland de åtta slutkandidaterna |
| Slutval av modell, serie B | 300 | 2 000 000 och uppåt | rapportera den valda modellen. Urvalet såg aldrig serie B |

**Jämförelser mellan inställningar** görs med flera slumpfrö per inställning (oftast åtta). Ett frö
är en egen träning, och två träningar med samma inställning kan skilja 10–25 poäng. Skillnaden mellan
två inställningar prövas med ett exakt permutationstest (tvåsidigt, oparat). Med åtta frö mot åtta
syns bara skillnader över ca 15–20 poäng, så "ingen skillnad" betyder här "ingen stor skillnad".

**Regler före resultat.** När ett resultat skulle bekräftas skrevs beslutsregeln ner först: positiv
skillnad och p under 0,0167 (0,05 delat på tre test). Det skyddar mot att man efteråt väljer den
tolkning som råkar passa.

**Vinnarens förbannelse.** Den inställning som ser bäst ut bland många är delvis bäst på grund av tur.
Därför bekräftades varje intressant fynd på nya frö (9–16, senare 17–28) innan det fick räknas.

## 4. Förloppet, fas för fas

Alla slutpoäng är medel över 100 landningar. "Referens" är de inställningar som bygger på
RL Baselines3 Zoos inställningar för `LunarLander-v3`, översatta till den här koden (256 × 256
neuroner, batch 128, buffert 50 000, inlärningstakt 6,3e-4, `tau` 0,016, epsilon 0,98 per episod ned
till 0,1). "Standard" är projektets första val (64 × 64 neuroner, batch 64, buffert 100 000,
inlärningstakt 5e-4, `tau` 0,001, epsilon 0,995 ned till 0,01). Skillnader mot referensen anges mot
referensens frö 1–8 (medel 257,8), om inget annat sägs.

![Slutpoäng per inställning](../resultat/oversikt-slutpoang.png)

### Fas 0: första versionen

Första koden tränade 800 episoder och gav 189,4 poäng (62 % över 200). Efter 200 episoder till blev
det 211,2. Det räckte för att visa att metoden fungerar, men inte för att säga något om vilka
inställningar som spelar roll. Dessa två körningar räknas som tidiga försök (`_arkiv`).

### Fas 1: standard mot referens

Fyra körningar (två frö per inställning) och därefter tre frö till per inställning, alltså fem frö
var. Resultat: standard **213,6**, referens **263,6**. Alla fem referenskörningar slog alla fem
standardkörningar. Om inställningarna inte spelade någon roll är sannolikheten för en så ren
uppdelning 1 av 252. **Slutsats:** referensinställningarna är bättre än standard. Orsaken är oklar,
eftersom sex saker skiljer (nätverksstorlek, inlärningstakt, batch, buffert, `tau` och epsilon-schema).
Double DQN är på i båda.

### Fas 2: en ändring i taget (tre frö)

Sju tester: de sex inställningarna sattes en i taget tillbaka till standard, och Double DQN stängdes
av. De som såg ut att spela roll var `tau` 0,001 (−39,7) och nätverk 64 (−21,9). De övriga låg inom
bruset. Med tre frö är det bara en misstanke (tre av tre åt samma håll har sannolikheten 1/8 för en
given riktning, och sju tester gjordes).

### Fas 3: bekräfta de två misstankarna

Fem nya frö per inställning gav åtta frö vardera. Resultat: `tau` 0,001 gav 230,8 (−27,0, p 0,005),
nätverk 64 gav 244,2 (−13,6, p 0,11). Dessutom utforskades "mer av samma sak": `tau` 0,05 (259,0),
nätverk 128 (252,3) och nätverk 512 (270,8, +13,0, p 0,20) gav ingen säkerställd vinst, och 512
tar ca dubbelt så lång tid. **Slutsats:** det snabba målnätverket är den enda ändring som är
bekräftad. Nätverksstorleken kan spela roll men är inte säkerställd.

### Fas 4: de fem övriga ändringarna med åtta frö

Batchstorlek, epsilon-schema, inlärningstakt, buffert och Double DQN. Skillnaderna mot referensen
låg mellan −5 och +8 poäng (p 0,31–0,97). **Slutsats:** ingen av dem går att skilja från slump med
åtta frö. En effekt under ca 15 poäng kan finnas men syns inte. `tau` 0,004 var lika bra som
0,016 (256,0 mot 256,1 för samma frö).

### Fas 5: epsilon per steg i stället för per episod

Per-episod-schemat ger olika utforskning för långa och korta episoder. Två per-steg-scheman prövades
(−3,2 och −0,9 poäng mot referensen, p 0,72 och 0,91). **Slutsats:** ingen skillnad i slutpoäng.
Per episod behölls som standard.

### Fas 6: längre träning och `tau` 0,002

Referensens åtta frö fick träna 1000 episoder till (totalt 2000): 257,8 blev 271,2 (+13,4). Sex av
åtta blev bättre och det parade testet gav p 0,125, så vinsten är inte säkerställd. `tau` 0,002
gav 252,9, lika bra som 0,016 (p 0,55) och bättre än 0,001 (p 0,0062).

### Fas 7: PPO mot DQN

PPO (Stable-Baselines3 med Zoos inställningar, 1 000 000 steg, åtta frö) gav 251,1 mot DQN-referensens
257,8 (p 0,38): samma slutpoäng. PPO behövde dock många fler steg för att nå 200 första gången (median
557 056 mot 110 665 för DQN). DQN är justerad i den här studien och PPO fick standardvärden, så
jämförelsen säger inget om vilken algoritm som är bäst.

### Fas 8: DQN med samma budget som PPO

DQN fick 1 000 000 miljösteg, som PPO. Den bästa kontrollpunkten per körning gav **278,5** (spridning
3,5 mellan frö), +20,7 mot referensen (p 0,0017) och +27,4 mot PPO (p 0,0002). Men den *sista*
modellen i varje körning gav bara 258,9, och den skiljer sig inte från PPO:s sista (251,7, p 0,40).
DQN svänger under träningens slutskede, så fördelen finns bara om man väljer kontrollpunkt. Det är skälet till att
modellerna sparas ofta och att `best.pt` väljs med en utvärdering. Det är också skälet till att det
slutliga urvalet gjordes på nya landningar (avsnitt 5).

### Fas 9: bekräfta på nya frö (9–16)

Buffert 100 000 gav +10,4 (p 0,034) och nätverk 512 gav +8,2 (p 0,156). Förhandsregeln krävde
p under 0,0167, så **ingen av dem bekräftades**. Nätverk 512 krympte från +13,0 till +8,2, som
vinnarens förbannelse förutsäger.

### Fas 10: tredje frö-set (17–28)

Buffert 100 000 fick en sista chans med tolv frö per grupp och regeln nedskriven på förhand. Resultat:
255,8 mot referensens 264,1 (−8,3, p 0,385), alltså fel tecken. De tidigare +7,8 och +10,4 var med
största sannolikhet slump. **Referensens buffert på 50 000 behölls.**

### Fas 11–12: finns det en bättre optimerare än Adam?

Fem optimerare (SGD, Momentum, Nesterov, AdaGrad, RMSProp) jämfördes med Adam, med tre
inlärningstakter var. I urvalet (frö 1–3) låg AdaGrad överst (265,9 mot Adams 261,1) men ingen
skillnad var större än bruset. De tre bästa gick vidare till en bekräftelse på åtta nya frö:
AdaGrad 251,7 (−10,5, p 0,36), Momentum 259,3 (−2,9, p 0,55) och Nesterov 261,4 (−0,8, p 0,86) mot
Adams 262,2. Ingen bekräftades, så **Adam behölls**. AdaGrad föll 14 poäng från urvalet, vilket är
vinnarens förbannelse i praktiken.

Studien mätte också träning-, minnes- och valideringsförlust. Förlusten säger litet om hur bra
agenten spelar (rangkorrelationen mellan valideringsförlust och poäng är −0,02 över de sex bästa
inställningarnas sammanslagna utvärderingar, men −0,29 över alla 16 grupper, där dåliga
inlärningstakter drar ner både poäng och förlust), och det finns ingen tydlig överanpassning: förlusten på agentens egna giriga
landningar är lägre än på minnet, inte högre. Mer om det i
[OPTIMERARE-SAMMANFATTNING.md](detaljer/OPTIMERARE-SAMMANFATTNING.md).

## 5. Valet av slutmodell

Beslutet var att den slutliga modellen ska vara den bästa DQN-modellen efter 1 000 000 miljösteg
(fas 8), eftersom det var den bästa nivån i hela studien. Men att välja den bästa av åtta på samma
100 landningar som den redan rapporterats på ger en något uppblåst siffra. Därför valdes slutmodellen
på nya landningar enligt en regel som skrevs innan något kördes
([valj_slutmodell.py](../scripts/valj_slutmodell.py)):

1. **Kontroll:** varje `best.pt` ska ge exakt den tidigare rapporterade slutpoängen igen. Det gjorde
   alla åtta.
2. **Urval:** alla åtta spelade samma 200 nya landningar (serie A). Högst medel vinner.
3. **Rapport:** alla åtta spelade ytterligare 300 nya landningar (serie B), som urvalet aldrig såg.

| Frö | Slutpoäng i fas 8 | Serie A (urval) | Serie B (rapport) | Andel ≥ 200 i B |
|---|---|---|---|---|
| 1 | 282,8 | 272,9 | 275,7 | 95,0 % |
| 2 | 274,9 | 283,2 | 287,5 | 99,7 % |
| **3 (vald)** | 279,4 | **284,0** | **284,1** | 99,7 % |
| 4 | 274,4 | 269,0 | 266,1 | 90,7 % |
| 5 | 274,8 | 277,6 | 277,8 | 96,3 % |
| 6 | 281,8 | 283,9 | 282,3 | 97,7 % |
| 7 | 282,0 | 280,0 | 283,8 | 99,0 % |
| 8 | 278,0 | 279,8 | 284,3 | 99,0 % |

Tabellen finns i [slutmodell-utvardering.csv](../resultat/slutmodell-utvardering.csv).

**Hur det ska läsas.**

- Frö 3 vann urvalet, men frö 6 var på bara 0,1 poäng när (283,9). På serie B är frö 3 tredje, och
  frö 2 och 8 ligger inom ett par standardfel. Skillnaden mellan de bästa kandidaterna är slump.
  Frö 3 är vald för att regeln pekade ut den, inte för att den bevisligen är bäst.
- Frö 3 är samtidigt den jämnaste: sämsta landningen i serie B är 61 poäng och standardavvikelsen
  22, mot 52–67 hos frö 1 och 4.
- Siffran var inte uppblåst. Medel över alla åtta modeller är 278,5 på träningens egna frö och 280,2
  på serie B.

![Inlärningskurva för slutmodellen](../resultat/dqn-1m-seed3-inlarningskurva.png)

## 6. Vad som är säkert och vad som inte är det

**Stöds starkt av data:**

- Referensinställningarna är bättre än standardinställningarna (fem frö mot fem, ren separation).
- Ett snabbt målnätverk (`tau` 0,016, och 0,002 eller över) är bättre än ett långsamt (0,001).
- Med 1 000 000 steg ger bästa kontrollpunkt över 270 poäng i medel i alla åtta körningar, och
  slutmodellen klarar 200 i 99,7 % av 300 nya landningar.

**Stöds svagt eller inte alls:**

- Att nätverk 64 är sämre än 256 (p 0,11), och att 512 är bättre (p 0,20).
- Att något av batch, epsilon-schema, inlärningstakt, buffert eller Double DQN spelar roll. Det som
  sägs är att effekten i så fall är mindre än ca 15 poäng.
- Att någon annan optimerare än Adam är bättre eller sämre. Jämförelsen är något orättvis mot de andra,
  eftersom resten av inställningarna justerades med Adam.
- Att DQN är bättre än PPO. DQN justerades här och PPO fick standardvärden, och DQN:s fördel
  gäller bara bästa kontrollpunkten.

**Gäller bara här:** en dator (CPU), en miljöversion (`LunarLander-v3`, Gymnasium 1.4.0) och poäng
som enda mått. Resultaten är inte prövade på andra miljöer.

## 7. Så återskapas resultatet

Installation, träningskommando och utvärdering står i [README.md](../README.md). I korthet: slutmodellen
kan utvärderas direkt med

```powershell
python -m lunar_lander evaluate models\dqn-1m-seed3.pt --episodes 100 --seed 2000000
```

och urvalet kan köras om med `python -m scripts.valj_slutmodell` (kräver de åtta råkörningarna i
`runs/`, som inte ligger i repot). Slutmodellen tränades med

```powershell
python -m lunar_lander train --run-name exp8-dqn1m-s3 --seed 3 --hidden-size 256 --batch-size 128 --buffer-capacity 50000 --learning-rate 6.3e-4 --tau 0.016 --epsilon-decay 0.98 --epsilon-end 0.1 --episodes 100000 --max-env-steps 1000000 --no-stop-when-solved
```

De exakta inställningarna står i `models/dqn-1m-seed3.config.json`. Samma frö ger samma antal steg på
samma dator, men inte nödvändigtvis bit-för-bit samma modell på en annan dator. Träningen tog ca
2 h 46 min för frö 3 (flera körningar samtidigt, se avsnitt 9).

## 8. Källkritik och rättelser under vägen

Dokumentationen granskades mot rådata och externa källor i slutet av projektet: alla jämförelsetal
räknades om med en separat implementation, antal tester och körningar kontrollerades mot koden och
mappen, och källorna för metoderna lästes (Gymnasium, Zoos inställningar, PyTorch, och artiklarna om
DQN, Double DQN och Adam). Följande hittades och rättades:

- Antalet träningar och tester i översikterna var inte uppdaterat efter de senaste faserna.
- En körning anges som begränsad till 1000 episoder, men det var miljöstegsbudgeten som styrde.
- Referensen bestod i vissa tabeller av tio frö och i andra av åtta frö. Nu används frö 1–8 genomgående.
- Ett påstående om att Adams inlärningstakt hade justerats på samma frö som urvalet stämde inte. Värdet
  kommer från Zoos inställningar.
- Ett par spann för bruset i utvärderingarna var fel.

Källorna för de metoder som används: Bellmans optimalitetsekvation (Sutton och Barto, *Reinforcement
Learning: An Introduction*, kapitel 3), Double DQN (van Hasselt m.fl., AAAI 2016), DQN och hård
kopiering av målnätverket (Mnih m.fl., *Nature* 2015), mjuk uppdatering (Lillicrap m.fl., 2016) och
Zoos inställningar (MIT-licens). Fullständig förteckning med hur varje källa lästs finns i
[KALLKRITIK-OPTIMERING.md](detaljer/KALLKRITIK-OPTIMERING.md) avsnitt 3 och 8 och i
[ARKITEKTUR.md](detaljer/ARKITEKTUR.md) avsnitt 10.12.

## 9. Resurser

297 träningar (281 DQN, 16 PPO), ca 278 600 DQN-episoder och ca 265 timmar beräkningstid på en
Windows-dator med 8 logiska kärnor, enbart CPU. Upp till åtta träningar kördes samtidigt, så
tidsuppgifterna i [TRANINGSLOGG.md](detaljer/TRANINGSLOGG.md) säger inget om hur snabb koden är ensam.

## 10. Detaljerna

| Dokument | Innehåll |
|---|---|
| [ARKITEKTUR.md](detaljer/ARKITEKTUR.md) | hur koden är byggd, och en genomgång av nätverket och träningen för den som aldrig sett ett neuralt nätverk |
| [JAMFORELSE.md](detaljer/JAMFORELSE.md) | hur diagrammen läses och alla 41 jämförelser i en tabell |
| [KALLKRITIK-OPTIMERING.md](detaljer/KALLKRITIK-OPTIMERING.md) | varje experiment med osäkerhet, och vad som inte får påstås |
| [OPTIMERARE.md](detaljer/OPTIMERARE.md) | förhandsplan och resultat för optimerarstudien |
| [OPTIMERARE-SAMMANFATTNING.md](detaljer/OPTIMERARE-SAMMANFATTNING.md) | optimerarstudien i korthet |
| [TRANINGSLOGG.md](detaljer/TRANINGSLOGG.md) | alla träningar, tider och rättelser |
