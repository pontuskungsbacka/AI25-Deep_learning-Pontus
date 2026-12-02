# Källkritiskt dokument: så optimerar du träningen

Syftet är att ge dig rekommendationer för hur agenten kan tränas bättre och snabbare, och
att visa **hur starkt** varje rekommendation stöds. Därför är varje påstående märkt med
vad det bygger på. Siffror från mina körningar finns i `TRANINGSLOGG.md`.

## 1. Kort svar

Uppdaterat efter 297 träningar (avsnitt 2 och 4). Det som är mätt skiljs här från det som är
hypotes. Referensen i det här avsnittet är genomgående referensens frö 1–8 (medel 257,8), samma
som i `JAMFORELSE.md`. Avsnitt 4.3 och 4.4 skrevs när referensen hade tio frö (259,7) och visar
de siffrorna som de då såg ut.

1. **Referensinställningarna är bättre än standard. Stöd: starkt för *att* skillnaden finns.**
   Med fem frö per inställning blev medelpoängen 263,6 mot 213,6. Alla fem referenskörningar
   (lägst 243,5) slog alla fem standardkörningar (högst 221,3).
2. **Det snabba målnätverket (`tau` 0,016 i stället för 0,001) är den enda enskilda ändring
   som är bekräftad.** Med `tau` 0,001 blev medelpoängen 230,8 (8 frö) mot referensens 257,8
   (frö 1–8), alla åtta körningarna under referensens medel, −27,0 poäng, p ≈ 0,005 (ca 0,04 efter
   korrigering för sju test). Stöd: **starkt** (avsnitt 4.3).
3. **Nätverksstorlek: 64 kan vara något sämre än 256, men 128, 256 och 512 går inte att
   skilja åt.** Skillnaden 64 mot 256 är −13,6 poäng, p ≈ 0,11 (mot de tio referensfröna i
   avsnitt 4.3 var den −15,6, p ≈ 0,053). Stöd: **svagt**.
4. **Mer än referensen ger inget bevisat:** `tau` 0,05 gav samma resultat som 0,016, och
   nätverk 512 gav +13,0 poäng (p ≈ 0,20, inte säkerställt) till drygt dubbla träningstiden.
5. **Effekten av `tau` mättas tidigt, redan vid 0,002.** För samma fem frö gav 0,001 227,3,
   0,002 255,2, 0,004 256,0 och 0,016 256,1. Med åtta frö gav 0,002 252,9 mot referensens 257,8
   (p 0,55) och 22 poäng mer än 0,001 (p 0,0062). Mellan 0,002 och 0,05 syns ingen skillnad.
   Stöd: **måttligt till starkt** (5–8 frö per nivå, avsnitt 4.4 och 4.6).
6. **De övriga fem ändringarna (batch 128, epsilon 0,98 till 0,1, inlärningstakt 6,3e-4,
   buffert 50 000, Double DQN) påverkar inte slutpoängen i mina data.** Med åtta frö vardera
   blev skillnaderna mot referensen mellan −5 och +8 poäng (p mellan 0,31 och 0,97). Med åtta
   frö syns effekter större än ca 15 poäng, så en mindre effekt kan finnas. Stöd: **måttligt**
   för "ingen stor effekt", men inte för "ingen effekt alls". Den enda skillnaden som syns
   är att långsam epsilon når 200 senare (median episod 350 mot 225) och varierar mer mellan
   frö (spridning 28 mot 17).
7. **Epsilon per steg i stället för per episod ger ingen skillnad i slutpoäng.** Två per-steg-scheman
   (lika långsamt som referensen och snabbare, åtta frö vardera) gav −3,2 och −0,9 poäng mot
   referensen (p 0,72 och 0,91). Räknat i episoder löser det långsamma schemat senare, men det
   försvinner nästan när man räknar i miljösteg. Stöd: **måttligt** för "ingen stor effekt" (avsnitt 4.5).
8. **Fatta beslut på slututvärderingen (100 landningar)**, inte på de löpande utvärderingarna
   (10 landningar). De senare svänger för mycket.
9. **Jämför i miljösteg, inte episoder.** Episoderna har olika längd.
10. **Längre träning (2000 i stället för 1000 episoder) gav i snitt +13 poäng, men det är inte
    säkerställt** (samma 8 frö, 6 av 8 bättre, parat p = 0,125). Frö med dålig start vann mest.
    Stöd: **svagt** (avsnitt 4.6).
11. **PPO med Zoos inställningar ger samma slutpoäng som DQN-referensen** (251,1 mot 257,8,
    p 0,38, åtta frö vardera), men behöver fler miljösteg: första löpande utvärdering ≥ 200 efter
    median 557 056 steg mot 110 665 för DQN. DQN har jag tränat och valt inställningar åt, PPO
    fick standardvärden. Stöd: **måttligt** för "ingen stor skillnad i slutpoäng", **svagt** för
    allt om stegeffektivitet (avsnitt 4.7). Upprepat på nya frö 9–16 (255,0 mot referensen 262,2,
    p 0,36) med samma bild (avsnitt 4.9).
12. **Med samma miljöbudget (1 000 000 steg) slår DQN:s *bästa kontrollpunkt* PPO:s med Zoos
    inställningar**: 278,5 mot 251,1 (+27,4, p 0,0002). **DQN:s sista modell gör det inte**: 258,9
    mot PPO:s 251,7 (+7,2, p 0,40), och −19,6 mot DQN:s egen bästa modell. DQN är instabil i
    slutskedet och vinner bara om man väljer kontrollpunkt. Förbehåll: DQN är justerad av mig, PPO
    inte (avsnitt 4.8). Stöd: **starkt** för "DQN:s bästa kontrollpunkt är bättre", **inget stöd** för
    "DQN är bättre" utan det urvalet.
13. **Bekräftelsen på nya frö bekräftade inte buffert 100 000 (+10,4, p 0,034) eller nätverk 512
    (+8,2, p 0,16) enligt min förhandsregel (p < 0,017).** Båda har positivt tecken. Nätverk 512
    krympte från +13,0 till +8,2, som vinnarens förbannelse förutsäger. Buffert 100 000 krympte inte
    och gav mycket jämnare resultat (spridning 4,0 mot 11,6). Stöd: **svagt** för små förbättringar,
    **måttligt** för "inte sämre än referensen" (avsnitt 4.9).
14. **Buffert 100 000 är avgjord som obekräftad: det tredje frö-setet (tolv frö per grupp, regel
    nedskriven i förväg) gav −8,3 mot referensen (p 0,39), alltså fel tecken.** Tre frö-set
    sammanslagna ger +3,3 (p 0,43). Det tidigare +7,8 och +10,4 var med största sannolikhet
    brus och vinnarens förbannelse, och spridningen blev större, inte mindre (25,9 mot 12,6).
    Behåll referensens buffert 50 000. Stöd: **måttligt** för "ingen förbättring som kan
    påvisas", **inget stöd** för "buffert 100 000 är bättre" och inget för "är sämre"
    (avsnitt 4.10).

## 2. Mina egna körningar som källa

**Vad det är:** 297 träningar på en dator (avsnitt 2.1 bygger på tio av dem). Första omgången (run1 till run4) hade två frö per
inställning och gav en hypotes. Andra omgången (`exp1-*`, tre nya frö per inställning) gav
fem frö per inställning. **Styrka:** direkt mätning på exakt den här koden och miljön.
**Svaghet:** en dator, en miljöversion, och inget annat mått än poäng i den här miljön.

### 2.1 Fem frö per inställning (fas 1)

| Vad som mättes | Standard, 5 frö | Referens, 5 frö |
|---|---|---|
| Slutpoäng per frö, 100 landningar | 204,7 / 220,7 / 221,3 / 211,4 / 210,0 | 275,8 / 259,1 / 243,5 / 277,1 / 262,8 |
| **Medel** | **213,6** | **263,6** |
| Standardavvikelse mellan frö | 7,2 | 13,7 |
| Första utvärdering ≥ 200 (episod, de tre nya fröna) | 500 / 850 / 450 | 100 / 100 / 250 |
| Utvärderingar ≥ 200 (av 20, de tre nya fröna) | 8 / 2 / 3 | 15 / 15 / 10 |

![Ablation](../../resultat/ablation.png)

**Vad jag får påstå:** Referensinställningarna gav högre slutpoäng i alla fem frö, och det
sämsta referensfröet (243,5) var bättre än det bästa standardfröet (221,3). Skillnaden i
medel (50 poäng) är mer än tre gånger spridningen mellan frö. Om inställningarna inte spelade
någon roll är sannolikheten för en så ren uppdelning av tio körningar 1 av 252 (exakt
permutationstest, ensidigt, ca 0,4 %; 0,8 % tvåsidigt). Referensen når också 200 tidigare.

**Vad jag inte får påstå:**

- Att skillnaden gäller andra datorer, miljöversioner eller en annan kodimplementation. Fem frö
  säger något om fröspridning, inte om allt annat.
- Att referensen är *optimal*. Den är bara bättre än standard.
- Att de tre nya fröna per inställning är jämförbara med run1–run4 i alla detaljer: de
  senare kördes med en något annan kodversion (filmade episoder i separat miljö, ingen
  ändring av inlärningen) och med film på.
- Att 200 poäng i medel betyder att varje landning lyckas. Standard hade 67–79 % landningar
  över 200 i de nya fröna, referensen 86–98 %.

**Brus i måttet.** Spridningen mellan landningar i en enskild utvärdering är 9–237 poäng (se
`evaluations.csv`), och den genomsnittliga standardavvikelsen per körning är 53–85 poäng. En
utvärdering på 10 landningar har därför ett standardfel på ungefär 17–27 poäng. Det syns i kurvorna: run1 gick från 198 till 45
till 176 mellan tre utvärderingar i följd. Slututvärderingen på 100 landningar har ett
standardfel på 3–6 poäng, men det mäter bara *landningsbrus*, inte skillnad mellan träningar.

## 3. Externa källor, en i taget

För varje källa anges hur jag har läst den, eftersom det avgör hur mycket du kan lita på
min beskrivning. **Hämtad** betyder att sidan lästes i sin helhet under den här sessionen.
**Sökträff** betyder att jag bara såg sammanfattning och metadata från en sökning, inte
fulltexten.

### 3.1 Gymnasium: LunarLander (dokumentation)

- **Typ och läsning:** Officiell dokumentation för miljön. **Hämtad.**
- **Använd för:** gränsen 200 poäng för en lyckad landning, belöningsstrukturen (bonus
  ±100 vid landning/krasch, +10 per ben i marken, bränslekostnad), att miljön har
  tidsgräns via en wrapper.
- **Tillförlitlighet:** Hög för miljöns regler, eftersom den skrivs av dem som underhåller miljön.
- **Begränsning:** Sidan anger inte tidsgränsens längd. Jag har inte fyllt i ett tal från minnet.
  Den säger inget om hur man bör träna.

### 3.2 RL Baselines3 Zoo: `hyperparams/dqn.yml`

- **Typ och läsning:** Konfigurationsfil i underhållarnas kodförråd. **Hämtad** (grenen
  `master`, text i klartext).
- **Använd för:** referensinställningen. Posten `LunarLander-v3` är märkt `# Tuned` av
  underhållarna: `n_timesteps` 1e5, `learning_rate` 6,3e-4, `batch_size` 128, `buffer_size`
  50 000, `gamma` 0,99, `target_update_interval` 250, `train_freq` 4,
  `exploration_fraction` 0,12, `exploration_final_eps` 0,1, nätverk 256-256.
- **Tillförlitlighet:** Måttlig till hög som *utgångspunkt*. Det är en aktivt underhållen
  samling från ett känt bibliotek, och värdena är avsedda för just den här miljön.
- **Begränsningar att känna till:**
  - "Tuned" är underhållarnas ord. Sidan anger inte hur mycket som söktes, hur många frö som
    användes eller vilket resultat värdena gav.
  - Värdena gäller *Stable-Baselines3:s* DQN. Min kod är inte samma implementation. Jag har
    därför **översatt** värdena, inte kopierat dem: deras hårda målnätverksuppdatering var
    250:e steg ersattes med mjuk uppdatering (`tau` 0,016). Tidsskalan motsvarar varandra: ett
    lärsteg tas var 4:e miljösteg, och 1/0,016 ≈ 62 lärsteg ≈ 250 miljösteg. Men en mjuk
    uppdatering är ett glidande medelvärde, inte en kopia, så likheten gäller bara
    tidsskalan. Deras epsilon som sjunker linjärt över de första 12 % av stegen
    ersattes med ett exponentiellt avtagande per *episod* (0,98). Det är approximationer, inte
    likvärdiga inställningar.
  - Filen på `master` kan ändras. Jag läste den den 29 november 2026 och kontrollerade
    värdena igen den 2 december 2026.
  - Jag har inte läst SB3:s dokumentation om vilken optimerare och förlust den använder, så
    jag påstår inte att resten av implementationen är lika.
- **Kontroll mot mina data:** Referensen tränar 1e5 steg. Min run3 nådde första utvärderingen
  ≥ 200 efter ca 105 000 steg. Det är en oberoende kontroll som pekar åt samma håll som källan,
  men det är en enda körning och inte ett bevis.

### 3.3 PyTorch-handledningen om DQN

- **Typ och läsning:** Officiell undervisningstext. **Hämtad.** Synlig rubrik anger att den
  skapades 2017 och uppdaterades 16 juni 2025. Maskinläsbara metadata anger 2023. Jag litar på den
  synliga rubriken.
- **Använd för:** jämförelse av vanliga hyperparametrar (batch 128, gamma 0,99, `tau` 0,005,
  inlärningstakt 3e-4, mjuk målnätverksuppdatering efter varje steg, Huber-förlust,
  gradientklippning) och för att min mjuka uppdatering är en etablerad teknik.
- **Tillförlitlighet:** Hög för *hur* DQN implementeras. Låg som facit för *värden* till
  LunarLander.
- **Begränsningar:** Handledningen tränar **CartPole**, ett mycket enklare problem, och
  värdena är valda för att visa tekniken. Sidan själv varnar att träning är brusig och att en
  omstart kan hjälpa. Den ger inga resultattabeller.

### 3.4 van Hasselt, Guez, Silver (2015/2016): Double DQN

- **Typ och läsning:** Referentgranskad artikel (AAAI 2016), arXiv:1509.06461. **Sökträff**
  (sammanfattning och metadata). Målformeln $Y = R + \gamma Q(S', \operatorname{argmax}_a
  Q(S',a;\theta), \theta^-)$ kontrollerades mot artikeln den 2 december 2026.
- **Använd för:** motiveringen att Double DQN minskar överskattning av Q-värden genom att
  skilja val från värdering av handling.
- **Tillförlitlighet:** Hög för själva idén, som är allmänt etablerad.
- **Begränsningar:** Resultaten kommer från Atari-spel med stora nätverk. De visar inte att Double
  DQN hjälper på LunarLander. **Jag har sedan provat att stänga av det** (avsnitt 4.2). Med tre
  frö gick det inte att se någon effekt av Double DQN i min kod och miljö: att ta bort det
  gav +4,1 poäng (8 frö, p ≈ 0,63, mot referensens frö 1–8), alltså ingen mätbar effekt.

### 3.5 Henderson m.fl. (2018): Deep Reinforcement Learning that Matters

- **Typ och läsning:** Konferensartikel (AAAI 2018), arXiv:1709.06560. **Sökträff.**
- **Använd för:** att slumpfrö, hyperparametrar och implementation kan ändra resultaten
  mycket, och att resultat bör redovisas över flera frö med spridningsmått. (Hur många frö
  källan själv använde har jag inte kontrollerat.)
- **Tillförlitlighet:** Hög som varning om metod.
- **Begränsningar:** Experimenten gäller policygradientmetoder i kontinuerlig kontroll,
  inte DQN. Slutsatsen om frövarians är överförbar i princip men siffrorna är det inte. Jag
  har inte läst fulltexten, så jag citerar inga enskilda tal härifrån.

### 3.6 Agarwal m.fl. (2021): Deep RL at the Edge of the Statistical Precipice

- **Typ och läsning:** NeurIPS 2021 (prisbelönt), arXiv:2108.13264. **Sökträff.**
- **Använd för:** att jämförelser med få körningar bör redovisas med intervallskattningar
  och robusta sammanfattningsmått, och inte bara med enskilda medelvärden.
- **Tillförlitlighet:** Hög som metodriktlinje.
- **Begränsningar:** Fokus är stora benchmark-uppsättningar (Atari m.fl.). För ett enskilt
  problem med fem frö räcker enklare mått, till exempel medel och spridning över fröna.

### 3.7 RL Baselines3 Zoo: `hyperparams/ppo.yml`

- **Typ och läsning:** Konfigurationsfil i underhållarnas kodförråd. **Hämtad** (grenen
  `master`, text i klartext, den 30 november 2026).
- **Använd för:** PPO-inställningarna i fas 7. Posten `LunarLander-v3`: `n_envs` 16,
  `n_steps` 1024, `batch_size` 64, `n_epochs` 4, `gamma` 0,999, `gae_lambda` 0,98,
  `ent_coef` 0,01, `n_timesteps` 1e6.
- **Tillförlitlighet:** Måttlig som *utgångspunkt*, av samma skäl som för `dqn.yml` (3.2).
- **Begränsningar:** Jag kör Stable-Baselines3 2.9.2 med dessa värden och standardnätverket
  (`MlpPolicy`). Jag har inte kontrollerat att zoon och min version ger samma resultat som
  underhållarna, och jag har inte läst hur många frö eller vilken poäng som ligger bakom
  värdena. Filen på `master` kan ändras.

## 4. Rekommendationer med styrka

| # | Rekommendation | Stöd | Bygger på | Hur du testar |
|---|---|---|---|---|
| 1 | Använd referensinställningarna som ny standard | **Starkt** (för att skillnaden finns) | 2.1: fem mot fem frö, ren separation, 1/252 | Gjort (4.1) |
| 2 | Behåll snabbt målnätverk (`tau` ca 0,016) | **Starkt** | 4.3: 8 frö, −27,0 poäng, p ≈ 0,005, alla 8 under referensens medel (frö 1–8) | Gjort. `tau` 0,05 ger ingen vinst |
| 3 | Använd minst 128 per lager, inte 64 | Svagt | 4.3: 64 mot 256 −13,6, p ≈ 0,11 (frö 1–8). 128 ≈ 256 | Fler frö på 64 mot 128 |
| 3b | Välj inte 512 av prestandaskäl | Måttligt | 4.3: +13,0, p ≈ 0,20, 2,2 gånger längre tid | Fler frö om träningstiden inte spelar roll |
| 4 | Minst fem frö per inställning | Starkt (som metod) | 3.5, 3.6, egna data (frövariation 7–25 poäng, ablationseffekter 4–40) | `--seed 1…5` |
| 5 | Basera beslut på slututvärderingen | Starkt | Egna data (standardfel 3–6 mot 17–27) | Använd `summary.json`, inte `evaluations.csv` |
| 6 | Mät i miljösteg | Måttligt | Egna data (episodlängd 290–545 steg per episod), 3.2 | Rita belöning mot kumulativa steg |
| 7 | Epsilon per steg eller per episod: välj fritt | Måttligt för "ingen stor effekt" | 4.5: −3,2 och −0,9 poäng, 8 frö, p ≥ 0,72 | Fler frö om du vill utesluta en effekt under ca 15 poäng |
| 8 | Double DQN: behåll eller ta bort spelar liten roll här | Måttligt för "ingen stor effekt" | 4.4: +4,1 poäng, 8 frö, p ≈ 0,63 (frö 1–8) | Fler frö om du vill utesluta en effekt under ca 15 poäng |
| 8b | Batch 64 eller 128, inlärningstakt 5e-4 eller 6,3e-4 och buffert 50 000 eller 100 000: välj fritt | Måttligt | 4.4: skillnader −0,4 till +7,8 (frö 1–8), p ≥ 0,31 | Fler frö om du vill utesluta en effekt under ca 15 poäng |
| 8c | `tau` mellan 0,002 och 0,05 duger lika bra: välj 0,016 eller 0,004 | Måttligt till starkt | 4.4 och 4.6: 0,004 256,0 mot 256,1 (frö 1–5), 0,002 252,9 mot 257,8 (8 frö, p 0,55) | Fler frö om du vill utesluta en effekt under ca 15 poäng |
| 9 | Avbryt inte träning på första utvärdering ≥ 200 | Måttligt | Egna data, se nedan | Kräv två i rad eller verifiera på 50 landningar |
| 10 | Träna längre om du vill ha några poäng till | Svagt | 4.6: +13,4, 6 av 8 frö bättre, parat p = 0,125 | Fler frö, och fler punkter än 1000 och 2000 |
| 11 | PPO (Zoo) och DQN ger samma slutpoäng här: välj efter vad som är knappt | Måttligt för "ingen stor skillnad", svagt för steg och tid | 4.7: 251,1 mot 257,8, p 0,38. DQN ca 5 gånger färre steg till första 200 | Justera PPO själv, eller ge DQN samma 1 000 000 steg |

**Om punkt 9:** I run1 gav utvärderingen vid episod 500 värdet 208 och vid 550 värdet 211, men
vid 600–650 värdena 155 och 162. I run2 kom 214 vid episod 550, följt av 199, 221 och 173. Om
`stop_when_solved` hade stoppat vid första träffen hade träningen avbrutits på en tur snarare än
en stabil nivå. Jag har inte mätt hur bra agenterna vid de tidpunkterna egentligen var, så
detta är en **hypotes som stöds av mönstret i kurvorna**, inte ett bevis.

### 4.1 Referens mot standard med fem frö (genomfört)

Tio körningar: fem standard och fem referens, 1000 episoder vardera. Resultat i 2.1.
Fröna 42 och 7 kommer från första omgången (run1–run4), fröna 1, 2 och 3 är nya
(`exp1-standard-s1…3`, `exp1-ref-s1…3`).

### 4.2 Ablation: en ändring i taget (genomfört, tre frö)

Utgångspunkt är referensen. En inställning sattes tillbaka till standard, resten oförändrat.
21 körningar, frö 1, 2 och 3, jämförda med referenskörningarna med samma frö
(`exp1-ref-s1…3`, medel 261,1, spridning 16,9). Slutpoäng på 100 landningar:

| Tillbaka till standard | Frö 1 / 2 / 3 | Medel | Skillnad mot referens | Frö sämre än sin referens |
|---|---|---|---|---|
| Referens (kontroll) | 243,5 / 277,1 / 262,8 | 261,1 | – | – |
| `--tau 0.001` (långsamt målnätverk) | 197,6 / 230,5 / 236,1 | 221,4 | **−39,7** | 3 av 3 |
| `--hidden-size 64` (litet nätverk) | 227,3 / 242,0 / 248,4 | 239,2 | **−21,9** | 3 av 3 |
| `--batch-size 64` | 256,8 / 261,2 / 233,7 | 250,6 | −10,5 | 2 av 3 |
| `--epsilon-decay 0.995 --epsilon-end 0.01` | 278,9 / 246,2 / 232,4 | 252,5 | −8,6 | 2 av 3 |
| `--no-double-dqn` | 277,0 / 264,9 / 229,0 | 257,0 | −4,1 | 2 av 3 |
| `--learning-rate 5e-4` | 265,6 / 253,7 / 274,0 | 264,5 | +3,3 | 1 av 3 |
| `--buffer-capacity 100000` | 271,8 / 274,9 / 259,3 | 268,6 | +7,5 | 2 av 3 |
| *Standard (alla sju tillbaka)* | *221,3 / 211,4 / 210,0* | *214,2* | *−46,9* | *3 av 3* |

**Hur jag läser tabellen:**

- Mellan frö med samma inställning varierar slutpoängen med en standardavvikelse på 8–25
  poäng. Medelvärdet av tre frö har därför en osäkerhet på ca 5–14 poäng, och skillnaden mellan
  två sådana medel ca 12–15. Allt under ca 25 poäng ligger i bruset. Det gäller de fem
  nedre raderna.
- **Långsamt målnätverk** (−40, ca tre gånger osäkerheten) är den starkaste signalen. **Litet
  nätverk** (−22, ca 1,5 gånger osäkerheten) är en tydlig men svagare signal. Båda har alla tre
  frö åt samma håll. Det är en misstanke jag vill bekräfta med fler frö, inte ett bevis:
  tre av tre åt samma håll har sannolikheten 1/8 vid ren slump för en given riktning (1/4 för
  någon av de två riktningarna), per test, och jag gjorde sju test.
- Summan av de enskilda effekterna (−74 netto om man lägger ihop alla sju, de två största ger
  −62) är större än den totala skillnaden mot standard (−47). Ändringarna verkar alltså inte
  bara addera, eller så är mätningarna brusiga. Jag kan inte skilja de två förklaringarna åt.
- **Tid till första utvärdering ≥ 200** pekar åt samma håll och är ett sekundärt mått. Referens:
  episod 100 / 100 / 250. Långsamt målnätverk: 400 / 300 / 350. Litet nätverk: 500 / 300 / 200.
  Långsam epsilon: 300 / 400 / 350 (slutpoängen är bra men den kommer dit senare). De
  övriga ligger nära referensen.
- Batchstorlek, inlärningstakt, buffertstorlek och Double DQN visar ingen tydlig effekt i
  slutpoäng. För **buffert** och **inlärningstakt** är punktskattningen till och med positiv,
  men inom bruset.

**Slutsats med rätt styrka:** Om du bara ska prova en sak i taget är `tau` och nätverksstorlek
de första kandidaterna. Jag har inte testat om högre `tau` än 0,016 eller större nätverk än 256
ger ännu mer, och jag har inte testat kombinationerna.

### 4.3 Bekräftelse och utforskning (genomfört, fas 3)

Mål: bekräfta de två misstankarna från 4.2 med fler frö, och se om mer av samma sak ger mer.
30 körningar, 1000 episoder vardera, utan video:

- **Bekräftelse:** `tau` 0,001 och nätverk 64 med frö 4–8 (tillsammans med frö 1–3 från 4.2 blir
  det 8 frö vardera), plus fem nya referenskörningar (frö 4–8). Referensen har därmed 10 frö:
  1, 2, 3 (fas 1), 42 och 7 (run3, run4) och 4–8.
- **Utforskning:** `tau` 0,05, nätverk 128 och nätverk 512, frö 1–5 vardera. Dessa jämförs med
  referensens frö 1–5 (medel 256,1).

Slutpoäng, 100 landningar. **Obs:** tabellen använder referensen på 10 frö (259,7), som var
referensen när fasen kördes. Mot referensens frö 1–8 (257,8), som resten av dokumentationen
använder, blir `tau` 0,001 −27,0 (p 0,005), nätverk 64 −13,6 (p 0,11) och nätverk 512 +13,0
(p 0,20), alltså något mindre skillnader men samma slutsatser:

| Grupp | Frö | Medel | Spridning mellan frö | Spann | Andel över 200 | Skillnad mot referens | p (permutationstest) |
|---|---|---|---|---|---|---|---|
| **Referens** | 10 | **259,7** | 17,0 | 221,5–277,1 | 92 % | – | – |
| `tau` 0,001 | 8 | 230,8 | 14,4 | 197,6–242,5 | 78 % | **−29,0** | **0,0015** |
| Nätverk 64 | 8 | 244,2 | 13,5 | 227,3–273,0 | 91 % | −15,6 | 0,053 |
| `tau` 0,05 | 5 | 259,0 | 11,6 | 245,0–270,7 | 91 % | +2,9 (mot frö 1–5) | 0,83 |
| Nätverk 128 | 5 | 252,3 | 23,4 | 215,2–271,3 | 87 % | −3,8 (mot frö 1–5) | 0,79 |
| Nätverk 512 | 5 | 270,8 | 14,5 | 245,3–281,1 | 95 % | +14,7 (mot frö 1–5) | 0,23 |

![Fas 3](../../resultat/fas3.png)

**Vad jag får påstå:**

- **`tau` 0,001 är sämre än 0,016.** Åtta av åtta körningar ligger under referensens medel, och
  det är det enda test som klarar även en korrigering för sju test (0,0015 × 7 ≈ 0,01).
  Tid till första utvärdering ≥ 200 är också längre: median episod 325 mot 225.
- **Högre `tau` än 0,016 ger inget:** 0,05 gav 259,0 mot 256,1 för samma frö, och fröna går åt
  båda hållen (+25, −15, −18, −5, +27). Kurvan verkar alltså plana ut mellan 0,016 och 0,05.
  Jag har inte prövat värden mellan 0,001 och 0,016.
- **Nätverk 64 är troligen något sämre** (−15,6, sju av åtta under referensens medel), men
  p ≈ 0,053 ligger precis på gränsen och jag gjorde sju test. Rakt av: en antydan, inte ett
  bevis.
- **128, 256 och 512 går inte att skilja åt** (252, 260, 271). 512 har den högsta punktskattningen
  men spridningen mellan frö är lika stor som skillnaden.

**Vad jag inte får påstå:**

- Att 512 är bättre än 256. Skillnaden (+14,7) ligger inom bruset med fem frö.
- Att `tau` 0,016 är optimalt. Jag har bara prövat 0,001, 0,016 och 0,05.
- Att resultaten gäller andra inställningar än referensens övriga värden. Allt är testat med
  referensens batch, buffert, epsilon och inlärningstakt.

**Kostnad.** Nätverk 512 gick i genomsnitt 74 steg/s mot 173 för referensen när sex körningar
delade datorn, och tog 4 954 s mot 2 214 s per körning (referensens medel). Det är 2,2 gånger
längre tid för en vinst som inte går att skilja från slump. Nätverk 64 gick ca 253 steg/s.
Tiderna är under parallell belastning och gäller ingen annan dator.

### 4.4 De fem återstående ändringarna med åtta frö, och `tau` 0,004 (genomfört, fas 4)

30 körningar, 1000 episoder vardera, utan video. För varje av de fem ändringar som låg i bruset
i 4.2 kördes frö 4–8, som tillsammans med frö 1–3 från 4.2 ger åtta frö. Dessutom `tau` 0,004
med frö 1–5. Jämförelsen är mot referensens tio frö (medel 259,7) och, för `tau` 0,004, mot
referensens frö 1–5 (256,1). P-värden är exakta permutationstest, tvåsidiga. **Obs:** mot
referensens frö 1–8 (257,8), som resten av dokumentationen använder, blir skillnaderna batch 64
−0,4 (p 0,96), långsam epsilon −5,3 (0,67), inlärningstakt +0,3 (0,97), buffert 100 000 +7,8
(0,31) och utan Double DQN +4,1 (0,63): samma slutsats, men intervallet −5 till +8 i stället för
−7 till +6.

| Tillbaka till standard | Frö | Medel | Spridning mellan frö | Spann | Andel över 200 | Skillnad mot referens | p |
|---|---|---|---|---|---|---|---|
| Referens | 10 | 259,7 | 17,0 | 221,5–277,1 | 92 % | – | – |
| Batch 64 | 8 | 257,4 | 10,8 | 233,7–271,4 | 90 % | −2,3 | 0,75 |
| Långsam epsilon (0,995, slut 0,01) | 8 | 252,5 | 28,0 | 194,7–278,9 | 89 % | −7,2 | 0,53 |
| Inlärningstakt 5e-4 | 8 | 258,1 | 18,4 | 217,6–274,0 | 90 % | −1,6 | 0,84 |
| Buffert 100 000 | 8 | 265,7 | 9,6 | 246,3–276,0 | 92 % | +5,9 | 0,42 |
| Utan Double DQN | 8 | 261,9 | 14,9 | 229,0–277,0 | 92 % | +2,2 | 0,78 |
| `tau` 0,004 | 5 | 256,0 | 14,4 | 237,0–274,0 | 88 % | −0,1 (mot frö 1–5) | 0,98 |

![Fas 4](../../resultat/fas4.png)

**Vad jag får påstå:**

- **Ingen av de fem ändringarna ger en slutpoängsskillnad som går att skilja från slump.**
  Skillnaderna ligger mellan −7 och +6 poäng, och p-värdena mellan 0,42 och 0,84. I 4.2 såg
  tre av dem ut att ha små negativa effekter (−4 till −11), och med fler frö drogs de mot noll.
  Det är ett skäl att inte läsa in något i tre frö.
- **`tau` 0,004 är lika bra som 0,016** för samma fem frö (256,0 mot 256,1), medan 0,001 gav
  227,3. Tillsammans med 0,05 (259,0 mot 256,1) tyder det på att effekten mättas mellan 0,001
  och 0,004. Det är fyra nivåer med fem frö vardera, så formen på kurvan mellan nivåerna är
  en gissning.
- **Långsam epsilon skiljer sig på tre sätt som inte är slutpoäng:** den når första
  utvärdering ≥ 200 senare (median episod 350 mot 225 för referensen), spridningen mellan frö är
  större (28 mot 17, lägsta 194,7) och körningarna använder färre miljösteg totalt (ca 315 000
  mot 375 000–400 000 för de andra grupperna), vilket betyder kortare episoder. Det är
  observationer, inte testade orsaker.

**Vad jag inte får påstå:**

- Att dessa fem inställningar saknar effekt. Med åtta frö syns bara effekter större än
  ca 15 poäng, och p ≈ 0,05 gällde för nätverk 64 med −15,6. Mindre effekter går inte att
  utesluta.
- Att de är bra i kombination med något annat än referensens övriga värden.
- Att något av dem är *bättre* än referensen. Den högsta punktskattningen (buffert 100 000,
  +5,9, p 0,42) är inom bruset.

**Praktisk slutsats:** När du provar vidare är det onödigt att jaga batchstorlek, buffert,
inlärningstakt eller Double DQN för att höja slutpoängen. De viktiga ändringarna i mina data är
snabbt målnätverk och att nätverket inte är för litet. Det som återstår är sådant jag inte
har testat: andra algoritmer, längre träning och kombinationer (epsilon per steg är
testat i 4.5).

### 4.5 Epsilon per steg i stället för per episod (genomfört, fas 5)

16 körningar, 1000 episoder vardera, `--no-stop-when-solved`, utan video, sex samtidigt. Koden
fick först en inställning `epsilon_decay_per` (`episode` eller `step`, se `ARKITEKTUR.md` 4.13).
Standardbeteendet är oförändrat. Alla övriga inställningar är referensens, och slutvärdet är
0,1 för båda. Jag testade två per-steg-scheman, båda geometriska (`epsilon * decay` varje steg),
med frö 1–8:

- **Lika långsamt (`stepslow`, 0,99996):** vald så att epsilon når 0,1 vid samma antal miljösteg
  som referensen.
- **Snabbare (`stepfast`, 0,999808):** vald så att epsilon når 0,1 efter ca 12 000 steg, vilket
  är i nivå med hur zoo-inställningen i 3.2 lägger sin utforskning (men zoo sjunker linjärt,
  det här är geometriskt).

Kalibreringen stämde (mätt ur `episodes.csv`, medel över åtta frö):

| Grupp | Epsilon når 0,1 efter steg | …efter episod | Epsilon vid episod 200 |
|---|---|---|---|
| Referens (per episod, 0,98) | 57 157 | 115 | 0,100 |
| `stepslow` | 58 055 | 219 | 0,210 |
| `stepfast` | 12 440 | 43,5 | 0,100 |

Poängjämförelsen är mot referensens **frö 1–8** (medel 257,8), alltså inte de tio frö som
används i 4.4, så att frö jämförs mot frö. P-värden är exakta permutationstest, tvåsidiga.

| Grupp | Frö | Medel | Spridning mellan frö | Spann | Andel över 200 | Skillnad mot referens | p |
|---|---|---|---|---|---|---|---|
| Referens (frö 1–8) | 8 | 257,8 | 18,2 | 221,5–277,1 | 91 % | – | – |
| `stepslow` | 8 | 254,6 | 17,4 | 225,3–271,8 | 91 % | −3,2 | 0,72 |
| `stepfast` | 8 | 256,9 | 14,4 | 228,2–276,3 | 92 % | −0,9 | 0,91 |

`stepslow` mot `stepfast`: −2,3 poäng, p = 0,78.

![Fas 5](../../resultat/fas5.png)

Sekundära mått (alla mot referensens frö 1–8, uppmätta efteråt, inte förhandsplanerade):

| Mått | Referens | `stepslow` | `stepfast` |
|---|---|---|---|
| Första utvärdering ≥ 200, medelepisod (utvärdering var 50:e) | 200,0 | 337,5 (p 0,0056) | 156,2 (p 0,28) |
| Första utvärdering ≥ 200, medel i miljösteg | 96 227 | 129 048 (p 0,089) | 95 336 (p 0,95) |
| Träningens belöning, snitt av sista 100 episoderna | 220,9 | 199,9 (p 0,28) | 213,0 (p 0,49) |
| Miljösteg totalt per körning | 381 350 | 340 726 (p 0,0096) | 386 762 (p 0,71) |
| `training_seconds` per körning | 2 161 | 2 845 | 3 098 |

**Vad jag får påstå:**

- **Epsilon per steg ger ingen slutpoängsskillnad som går att skilja från slump**, varken lika
  långsamt eller snabbare än referensen (−3,2 och −0,9 poäng, p 0,72 och 0,91). Med åtta mot åtta
  frö syns bara effekter större än ca 15 poäng.
- **Att `stepslow` "löser sent" är mest en fråga om enheten.** Räknat i episoder kom första
  utvärderingen ≥ 200 senare (337 mot 200, p 0,0056), men det är väntat: samma antal steg
  motsvarar många fler episoder när landaren svävar långa episoder, så epsilon ligger kvar
  högre längre i episoder (0,21 mot 0,10 vid episod 200). Räknat i miljösteg syns ingen säker
  skillnad (129 000 mot 96 000, p 0,089, men med bara åtta frö och stor spridning). Det stöder
  rekommendation 6, att jämföra i steg.
- **Den snabbare utforskningen (12 000 steg) gav ingen märkbar kostnad i slutpoäng.** Den ger heller
  ingen säker vinst: första utvärdering ≥ 200 efter 95 000 steg mot 96 000 för referensen.

**Vad jag inte får påstå:**

- Att per steg och per episod är likvärdiga. Effekter under ca 15 poäng går inte att utesluta.
- Att `stepfast` är sämre eller bättre än något annat. Både poäng och tid till första 200 ligger
  i bruset.
- Något om tid. Körningarna gick mer än 30 % långsammare per steg än referensens (ca 120
  mot 175 steg per sekund), men de delade dator med andra processer vid andra tillfällen
  än referensen. Frö 7 och 8, som gick sist med färre samtidiga körningar, tog 1 700–2 100 s,
  i nivå med referensen. Skillnaden är alltså belastning, inte schemat.
- Att slutvärdet 0,1 eller geometrisk sänkning är rätt val. Jag testade bara dessa.
- Att de sekundära måtten är korrigerade för att jag tittade på flera: p 0,0056 och 0,0096
  hör till ca tio extra test och skulle efter enkel korrigering (gånger tio) ligga vid eller över 0,05.

**Praktisk slutsats:** Epsilon per steg behöver inte användas för att höja slutpoängen i den här
miljön. Det är inte skadligt och gör att man kan jämföra utforskningen i steg mellan körningar,
så koden behåller båda lägena, med per episod som standard. Utforskning är nu mätt i tre
varianter (per episod 0,98, per steg lika långsamt och snabbare) utan synlig effekt på slutpoängen.

### 4.6 Längre träning och `tau` 0,002 (genomfört, fas 6)

16 körningar, sex samtidigt, `--no-stop-when-solved`, utan video.

**Längre träning (8 körningar).** Referensens frö 1–8 fortsatte 1000 episoder till med
`--resume` från respektive `last.pt` (erfarenhetsminne, optimerare och epsilon 0,1 följer med),
så att varje frö har 2000 episoder totalt. Samma frö gör att slututvärderingen spelar exakt samma
100 landningar som efter första 1000, så jämförelsen är **parvis per frö**. P-värdet är ett exakt
test med teckenvändning av de åtta skillnaderna (256 kombinationer). Slututvärderingen gäller
`best.pt` från den fortsatta körningen, vald på dess egna löpande utvärderingar, alltså samma
urvalsregel som i de första 1000 episoderna.

| Frö | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Medel | Spridning |
|---|---|---|---|---|---|---|---|---|---|---|
| Efter 1000 episoder | 243,5 | 277,1 | 262,8 | 275,6 | 221,5 | 266,7 | 259,1 | 256,3 | 257,8 | 18,2 |
| Efter 2000 episoder | 260,2 | 258,3 | 284,0 | 263,8 | 271,6 | 275,8 | 283,0 | 272,9 | 271,2 | 9,8 |
| Skillnad | +16,7 | −18,8 | +21,2 | −11,8 | +50,1 | +9,1 | +23,9 | +16,6 | **+13,4** | 21,5 |

Sex av åtta frö blev bättre. Parat p = 0,125 (oparat 0,082). Andel lyckade landningar 91 % mot
94 %. Lägsta fröet gick från 221,5 till 258,3.

**Tau 0,002 (8 körningar).** Referensen med bara `tau` ändrat, frö 1–8:

| Grupp | Frö | Medel | Spridning | Spann | Andel över 200 | Skillnad | p |
|---|---|---|---|---|---|---|---|
| Referens (`tau` 0,016, frö 1–8) | 8 | 257,8 | 18,2 | 221,5–277,1 | 91 % | – | – |
| `tau` 0,002 | 8 | 252,9 | 14,2 | 222,0–263,5 | 88 % | −4,9 mot referens | 0,55 |
| `tau` 0,001 (4.3) | 8 | 230,8 | – | – | – | −22,1 mot 0,002 | 0,0062 |

För samma fem frö (1–5): `tau` 0,001 gav 227,3, 0,002 gav 255,2, 0,004 gav 256,0 och 0,016 gav
256,1.

![Fas 6](../../resultat/fas6.png)

Löpande utvärdering (10 landningar), snitt över de åtta frön:

| Period | Medel | Sämsta utvärdering (snitt) | Andel utvärderingar ≥ 200 |
|---|---|---|---|
| Episod 501–1000 | 229,8 | 145,5 | 78 % |
| Episod 1001–1500 | 236,0 | 155,8 | 79 % |
| Episod 1501–2000 | 242,8 | 171,1 | 81 % |

**Vad jag får påstå:**

- **Längre träning gav i snitt +13 poäng, men det går inte att skilja från slump** (parat
  p = 0,125). Ett grovt 95 %-intervall för medelskillnaden (t-fördelning, åtta frö, min egen
  uträkning) är ca −5 till +31. Att kurvorna "planar ut" stämmer alltså inte helt, men en vinst är
  inte säkerställd heller.
- **Fröet med sämst start (frö 5, 221,5) står för mest av vinsten** (+50,1). Utan det blir
  medelvinsten +8,1. Att en svag körning lyfter mest är väntat, så vinsten kan delvis vara att
  svaga frö hämtar in, inte att starka frö blir bättre.
- **Spridningen mellan frö minskade** (18,2 till 9,8) och den sämsta löpande utvärderingen steg
  något (145 till 171). Det är observationer med få frö, inte testade.
- **`tau` 0,002 är lika bra som 0,016** (−4,9 poäng, p 0,55) och klart bättre än 0,001 (+22,1,
  p 0,0062). Effekten av `tau` är alltså redan mättad vid 0,002.

**Vad jag inte får påstå:**

- Att mer träning alltid hjälper, eller att 2000 är en bra gräns. Jag mätte två punkter.
- Att träningens egen belöning blev bättre. Rullande medel över de sista 100 träningsepisoderna
  var *lägre* efter 2000 episoder (193,6 mot 220,9). Jag har inte testat eller förklarat det, och
  måttet inkluderar slumphandlingar (epsilon 0,1).
- Att `tau` 0,002 är bättre än 0,016. Skillnaden är −4,9 i bruset.

**Praktisk slutsats:** Träna längre om du vill ha några poäng till och har tid. Förvänta dig inte
mer än en blygsam vinst. Ett `tau` mellan 0,002 och 0,05 ger samma resultat, så välj 0,016 eller
0,004 utan att grubbla. Tiden är mätt under belastning (`TRANINGSLOGG.md`, avsnitt 12).

### 4.7 PPO mot DQN (genomfört, fas 7)

8 PPO-körningar (Stable-Baselines3 2.9.2, frö 1–8), sex samtidigt med en PyTorch-tråd var. Jag
justerade ingenting: inställningarna är RL Baselines3 Zoos för `LunarLander-v3` (avsnitt 3.7).
Utvärderingen följer DQN-protokollet: 10 landningar (frö +10 000) efter varje insamling om 16 384
steg, `best.zip` väljs på den, och slututvärderingen spelar 100 nya landningar (frö +20 000) med
samma kod (`Evaluator`) som DQN. Jämförelsen är mot DQN-referensens frö 1–8. P-värdena är exakta
permutationstest, åtta mot åtta (12 870 kombinationer).

| Frö | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Medel | Spridning |
|---|---|---|---|---|---|---|---|---|---|---|
| DQN-referens | 243,5 | 277,1 | 262,8 | 275,6 | 221,5 | 266,7 | 259,1 | 256,3 | 257,8 | 18,2 |
| PPO, bästa modellen | 256,5 | 254,7 | 263,6 | 248,9 | 245,3 | 230,0 | 258,5 | 251,1 | 251,1 | 10,2 |
| PPO, sista modellen | 256,5 | 256,5 | 264,2 | 250,9 | 244,6 | 228,2 | 256,1 | 256,4 | 251,7 | 11,0 |

| Mått | DQN-referens | PPO | Skillnad | p |
|---|---|---|---|---|
| Slutpoäng, bästa modellen | 257,8 | 251,1 | −6,7 | 0,38 |
| Slutpoäng, sista modellen | 257,8 | 251,7 | −6,2 | 0,43 |
| Frö med slutpoäng ≥ 200 | 8 av 8 | 8 av 8 | – | – |
| Sämsta frö | 221,5 | 230,0 | – | – |
| Andel lyckade landningar (snitt) | 90,8 % | 97,1 % | +6,3 | 0,042 (ej korrigerat) |
| Miljösteg per körning (snitt) | 381 350 | 1 015 808 | 2,7 gånger fler | – |
| Första löpande utvärdering ≥ 200 (median, steg) | 110 665 | 557 056 | – | – |
| Löpande utvärdering vid ca 393 000 steg (median) | 248,0 | −21,8 | – | – |

![Fas 7](../../resultat/fas7.png)

**Vad jag får påstå:**

- **Slutpoängen går inte att skilja åt.** PPO ligger 6–7 poäng under DQN-referensen, p 0,38 och
  0,43, och med åtta frö syns bara effekter över ca 15 poäng. Bäst-modell och sista modell ger
  samma bild (−0,6 poäng mellan dem), så urvalet av `best.zip` förklarar ingenting.
- **PPO var mer jämn mellan frö i den här mätningen** (spridning 10,2 mot 18,2, sämsta frö
  230,0 mot 221,5). Det är en observation, inte ett testat resultat.
- **Andelen lyckade landningar var högre för PPO** (97,1 % mot 90,8 %, p 0,042). Det är ett av
  flera sekundärmått utan korrigering för flera test, så jag räknar det som en antydan.
- **Med dessa inställningar och i miljösteg nådde DQN 200 mycket tidigare**: median 110 665 steg
  mot 557 056 (PPO:s lägsta var 491 520). Vid DQN:s egen budget, ca 393 000 steg, låg DQN:s
  median på 248,0 och PPO:s på −21,8. PPO behövde alltså över hälften av sin miljöbudget
  för att nå samma nivå. Utvärderingspunkterna ligger olika tätt (DQN var 50:e episod, PPO var 16 384:e
  steg), så "första gången" har olika upplösning.
- **Vid slutet var båda lika.** Ingen av algoritmerna är bevisat bättre på slutpoäng här.

**Vad jag inte får påstå:**

- Att DQN är bättre än PPO, eller tvärtom. Jag mätte en miljö, två algoritmer och en PPO-inställning.
- Att DQN är "mer effektiv per steg" i allmänhet. Det gäller dessa inställningar. DQN-inställningarna
  har jag testat och valt bland över hundra körningar (4.1 till 4.6), medan PPO fick Zoos
  standardvärden utan egen justering. Det gynnar DQN. PPO fick dessutom 2,7 gånger fler
  miljösteg, vilket gynnar PPO på slutpoängen.
- Något om tid. PPO-körningarna tog i snitt 5 495 s (frö 1–6 ca 6 190 s med sex samtidiga, frö 7–8
  ca 3 420 s när bara två gick) mot DQN-referensens 2 161 s under annan belastning. Tiderna är
  mätta under belastning (`TRANINGSLOGG.md`, avsnitt 5) och säger inget om algoritmerna.
- Att PPO:s slutläge är stabilt. Frö 6 hade under sista fjärdedelen av träningen löpande
  utvärderingar på ≥ 200 bara ca 30 % av gångerna (29–31 % beroende på avgränsningen; sämsta 76), trots slutpoängen 230,0 för bästa
  modellen. Övriga sju frö låg alltid ≥ 213.

**Praktisk slutsats:** På Lunar Lander ger Zoos PPO-inställningar ungefär samma slutpoäng som
min DQN-referens, men DQN kommer dit på färre miljösteg. Välj därför efter vad som är knappt:
miljösteg talar för DQN, jämnhet mellan frö och att slippa justera själv kan tala för PPO.
Kör PPO med `python -m lunar_lander ppo`.

### 4.8 DQN med 1 000 000 steg mot PPO (genomfört, fas 8)

**Varför.** I fas 7 fick PPO 2,7 gånger fler miljösteg än DQN-referensen (1,02 miljoner mot 381 000),
vilket gynnar PPO på slutpoängen. För en rättvisare jämförelse fick DQN samma budget: referensens
inställningar (avsnitt 1) och frö 1–8, men träningen stoppas efter den episod som når 1 000 000
miljösteg (`--max-env-steps`, `--no-stop-when-solved`; episodtaket i `config.json` är 100 000, så
det är miljöstegsbudgeten som styr: körningarna blev 2 886–3 889 episoder). Det här var ett
tillägg *efter* att jag sett fas 7, inte en förhandsplanerad jämförelse. Åtta körningar, exakta
permutationstest.

| Grupp (frö 1–8) | Miljösteg | Medel | Spridning | Lägsta | Lyckade |
|---|---|---|---|---|---|
| DQN-referens | 381 350 | 257,8 | 18,2 | 221,5 | 90,8 % |
| DQN fortsatt (fas 6) | 647 908 | 271,2 | 9,8 | 258,3 | 94,1 % |
| **DQN 1 000 000 steg** | 1 000 078 | **278,5** | **3,5** | **274,4** | **97,1 %** |
| PPO (Zoo) | 1 015 808 | 251,1 | 10,2 | 230,0 | 97,1 % |

| Jämförelse | Skillnad | p |
|---|---|---|
| DQN 1 M mot DQN-referensen (381 000 steg) | +20,7 | 0,0017 |
| DQN 1 M mot PPO (samma budget) | +27,4 | 0,0002 |
| DQN 1 M mot DQN fortsatt (648 000 steg) | +7,3 | 0,072 |

**Vad jag får påstå:**

- **Med samma miljöbudget var DQN:s bästa kontrollpunkt bättre än PPO:s**: +27,4, p 0,0002, och
  alla åtta DQN-frö (274,4–282,8) låg över alla åtta PPO-frö (230,0–263,6). Det gäller *bästa
  modellen* (se nästa avsnitt: sista modellen ger ingen skillnad). I fas 7 fick DQN
  bara 381 000 steg mot PPO:s 1 000 000. Med lika budget är DQN:s bästa modell bättre, men det
  visar inte att DQN är bättre i allmänhet.
- **Mer träning hjälper DQN, med avtagande avkastning**: 381 000 steg 257,8, 648 000 steg 271,2,
  1 000 000 steg 278,5. Steget från 648 000 till 1 000 000 är +7,3 men inte säkerställt (p 0,072).
  Effekten mot referensen (p 0,0017) ligger under även en grov korrigering för de ca 20 jämförelserna i
  hela projektet (0,05 delat på 20 är 0,0025), men är inte förutbestämd.
- **Spridningen mellan frö i slutpoängen krymper kraftigt** (18,2 → 9,8 → 3,5). Det är en observation,
  och gäller bästa modellen. Sista modellen har spridning 20,8 (se nedan).

**Vad jag inte får påstå, och en egen reservation:**

- **Slutpoängen är högre än hur modellen låg under träningen.** Genomsnittet av den löpande
  utvärderingen efter 600 000 steg var 251,3 för DQN (frö 7: 230,6) mot slutpoängen 278,5.
  Skillnaden beror på att `best.pt` väljs som den bästa av många utvärderingar. Slutpoängen bygger
  på 100 *nya* landningar (inget urval på dem), så den är inte uppblåst av urvalet, men den visar
  hur bra den *bästa* modellen är, inte hur bra modellen är när träningen råkar stanna. Under sista
  fjärdedelen (de sista 25 % av varje körnings löpande utvärderingar) låg DQN:s löpande
  utvärdering ≥ 200 bara 67–100 % av gångerna (lägst frö 7 med 67 %; sämsta enskilda mätning
  32,7), medan sju av åtta PPO-frö alltid låg ≥ 213. Andelen beror på hur fjärdedelen avgränsas. **DQN är alltså bättre på
  "bästa modellen" men instabilare under träningens slutskede.** Det mättes sedan (se nedan).
- **Sista modellen (`last.pt`), mätt efteråt på samma 100 landningar som slututvärderingen:**
  DQN:s sista modeller gav i snitt **258,9** (spridning 20,8, lägsta 229,0), alltså −19,6 mot
  bästa modellen (278,5, p 0,023, oparat). Per frö: 282,6 · 229,0 · 246,6 · 247,7 · 268,0 · 288,1 ·
  241,8 · 267,0 (en av åtta var högre än bästa modellen, sju lägre, varav en bara 0,2). Kontroll: `best.pt` gav
  exakt de rapporterade slutpoängen igen, så mätningen är samma som den i tabellen. PPO:s sista
  modeller gav 251,7 (4.7), så **med sista modellen på båda sidor är skillnaden +7,2 och p 0,40:
  ingen skillnad.** DQN:s sista modeller skiljer sig inte heller från DQN-referensens bästa
  modeller (+1,0, p 0,92): fördelen med 1 000 000 steg finns bara om man väljer bästa
  kontrollpunkt under träningen.
- Att DQN generellt slår PPO. Jag har justerat DQN över hundra körningar (4.1–4.6) medan PPO fick
  Zoos standardvärden. En fair PPO-jämförelse skulle kräva samma justering av PPO (högre
  inlärningstakt, fler miljöer eller annan nätverksstorlek). Det är orättvist mot PPO.
- Något om tid. DQN 1 M tog ca 9 900 s mot PPO:s 5 500 s, men under olika belastning
  (`TRANINGSLOGG.md`). DQN:s inlärningssteg per miljösteg är dyrare, så PPO är sannolikt snabbare
  per miljösteg även i en ren mätning, men det har jag inte mätt.

**Praktisk slutsats:** Resultatet beror på vilken modell man tar. Väljer man *bästa kontrollpunkten*
med en löpande utvärdering (10 landningar, sparas under träningen) är DQN med 1 000 000 steg bättre än
PPO (+27,4, p 0,0002). Tar man *sista modellen* är de lika (+7,2, p 0,40). PPO är jämnare under hela
träningen, DQN kräver att man sparar och väljer en bra kontrollpunkt. Det första jag skrev i det här
avsnittet ("DQN slår PPO") var alltså sant bara under det urvalet, och det är det jag ska redovisa.

### 4.9 Bekräftelse med nya frö (genomfört, fas 9; planen skrevs före resultaten)

**Varför.** Fas 2 till 7 jämförde ett tjugotal inställningar mot samma referens med samma frö 1–8.
Det finns två fällor. Den första är *flera test*: bland ca 18 jämförelser ser en av dem ut att vara
verklig av ren slump (p < 0,05 väntas för en av tjugo). Den andra är *vinnarens förbannelse*: de
inställningar som ser bäst ut (buffert 100 000, +7,8, nätverk 512, +13,0) valdes *för att* de såg
bäst ut, så deras förbättring är i genomsnitt överskattad. Enda sättet att veta är att testa dem
på frö som inte valde ut dem.

**Upplägg.** Åtta nya frö (9–16) för varje grupp, 1000 episoder, samma kod och samma
utvärderingsprotokoll (en frusen kopia av koden används för hela natten):

| Grupp | Körningar | Syfte |
|---|---|---|
| Referens, nya frö | `exp9-ref-s9…16` | Egen referens på just de här fröna. Visar också om frö 1–8 och 9–16 ger samma nivå |
| Buffert 100 000 | `exp9-buffer100k-s9…16` | Bekräfta bästa DQN-kandidaten bland små effekter |
| Nätverk 512 | `exp9-hidden512-s9…16` | Bekräfta största enskilda effekten (+13,0 med fem frö) |
| PPO (Zoo) | `exp9-ppo-s9…16` | Upprepa PPO-resultatet på nya frö |

**Förväntningar, nedskrivna innan resultaten finns.** Om buffert 100 000 och nätverk 512 är
verkliga förbättringar bör de ligga ovanför `exp9-ref` med positiv skillnad. Om de är utvalda
bruset förväntar jag mig skillnader nära noll (|skillnad| under ca 8 poäng). PPO förväntas ligga
nära 251 (som på frö 1–8) och referensen nära 258.

**Beslutsregel.** Tre planerade jämförelser (två DQN-kandidater och PPO mot sin referens). En
kandidat räknas som bekräftad om skillnaden mot `exp9-ref` är positiv *och* exakt permutationstest
ger p < 0,017 (0,05 delat på tre, Bonferroni). Allt annat redovisas som obekräftat. Inga andra
jämförelser på de här fröna räknas som bekräftande.

**Kritiska begränsningar redan nu.** Åtta frö per grupp ger bara synlighet för effekter över ca
15 poäng, så en riktig men liten förbättring (några poäng) kan inte bekräftas oavsett. En
bekräftelse med åtta frö bevisar att en effekt av storleken +13 finns, men "inte bekräftad" betyder
inte att den inte finns. Dessutom körs sex till åtta jobb samtidigt, så tiderna är inte jämförbara.

**Resultat.** 32 körningar (frö 9–16), alla 1000 episoder resp. 1 015 808 steg, frusen kodkopia. Exakta
permutationstest, åtta mot åtta, tvåsidiga. Allt nedan som inte står under rubriken *Planen* är
efterhandsanalys.

| Grupp (frö 9–16) | Frö 9 till 16 | Medel | Spridning | Lägsta | Lyckade |
|---|---|---|---|---|---|
| Referens | 260,1 · 267,8 · 249,2 · 254,6 · 246,9 · 279,3 · 273,8 · 265,9 | 262,2 | 11,6 | 246,9 | 90,4 % |
| Buffert 100 000 | 276,7 · 271,3 · 273,6 · 270,3 · 274,9 · 276,7 · 272,7 · 264,5 | **272,6** | **4,0** | 264,5 | 96,9 % |
| Nätverk 512 | 272,7 · 253,8 · 265,9 · 281,8 · 273,4 · 279,2 · 257,3 · 279,4 | 270,4 | 10,5 | 253,8 | 93,2 % |
| PPO (Zoo) | 250,6 · 274,3 · 259,2 · 258,6 · 217,6 · 256,4 · 255,6 · 267,7 | 255,0 | 16,8 | 217,6 | 96,5 % |

**Planen (beslutsregeln: skillnad mot `exp9-ref` positiv och p < 0,017):**

| Jämförelse | Skillnad mot `exp9-ref` | p | Utfall |
|---|---|---|---|
| Buffert 100 000 | +10,4 | 0,034 | **Inte bekräftad** (positiv, men över 0,017) |
| Nätverk 512 | +8,2 | 0,156 | **Inte bekräftad** |
| PPO (Zoo) | −7,2 | 0,365 | Ingen skillnad mot DQN-referensen, som i fas 7 |

Förväntningarna jag skrev ner i förväg höll delvis. PPO hamnade där jag väntade (255,0 mot 251,1 på
frö 1–8, p 0,59 mellan fröseten) och referensen likaså (262,2 mot 257,8, p 0,59). För de två
kandidaterna sa jag att de skulle ligga nära noll om de var utvalt brus (under ca 8 poäng) och
ovanför referensen om de var verkliga. Nätverk 512 krympte från +13,0 (frö 1–5) till +8,2, vilket är
vad vinnarens förbannelse förutsäger, men de nya fröna ger ändå ett positivt tecken. Buffert 100 000
krympte inte: +7,8 på frö 1–8 och +10,4 på frö 9–16. Utfallet stöder alltså inte "bara brus" tydligt,
och bekräftar inte heller enligt min egen regel.

**Efterhandsanalys (inte förutbestämd, räknas inte som bekräftelse):**

- **Buffert 100 000 har samma tecken i båda fröseten** (+7,8 och +10,4). Slås de ihop, med
  etikettomkastning inom varje frö-set (Monte Carlo, 400 000 dragningar, tvåsidigt), blir
  skillnaden +9,1 och p 0,034. Nätverk 512 på samma sätt (13 frö mot 16): +10,6, p 0,061. De
  första fröna (1–8, resp. 1–5) är de som valde ut kandidaterna, så p-värdena är för optimistiska.
- **Buffert 100 000 gav mycket jämnare resultat**: spridning 4,0 mot referensens 11,6 (och 9,6 mot
  18,2 på frö 1–8), lägsta frö 264,5. Det är en observation om spridning, inte ett testat resultat,
  och det är det mest konsekventa mönstret i hela fas 9.
- **Referensen höll sig på samma nivå på nya frö** (262,2 mot 257,8, p 0,59), så mätningarna på
  frö 1–8 var inte ett lyckokast.
- **Nätverk 512 kostar mer beräkning** per steg (ca 2 gånger så lång väggtid, men tiderna är mätta
  under belastning och går inte att lita på).

**Vad jag får påstå:** Ingen av de två kandidaterna är bekräftad enligt regeln jag skrev i förväg.
Buffert 100 000 och nätverk 512 är sannolikt inte *sämre* än referensen, och buffert 100 000 pekar åt
rätt håll i båda fröseten, men en förbättring på några poäng kan inte påvisas med åtta frö per grupp.
Det jag tidigare skrev om att nätverk 512 gav +13 bör läsas som "ca +8 till +13, osäkert".

**Vad jag inte får påstå:** Att buffert 100 000 *är* bättre. Pooled p 0,034 är efterhandsanalys med
de utvalda fröna i. En bekräftelse kräver ett tredje, nytt frö-set med en förutbestämd regel.

**Praktisk slutsats (före 4.10):** Använd gärna buffert 100 000 (billig, i inget av fröseten sämre
än referensen, jämnare), men räkna inte med mer än några poäng. Ska man bara välja en sak som
flyttar resultatet är det träningslängden (4.8). **Reviderad av 4.10:** det tredje frö-setet
bekräftade inte buffert 100 000, så den rekommendationen står inte kvar.

### 4.10 Tredje frö-set för buffert 100 000 (plan skriven före resultaten)

**Varför.** Fas 9 (4.9) lämnade buffert 100 000 som ett öppet fall: positivt tecken i båda frö-seten
(+7,8 och +10,4) och mycket jämnare resultat, men p 0,034 mot en regel på 0,017. Frågan kan inte
avgöras med mer analys av samma data. Den kräver nya frö och en regel som är nedskriven innan
resultaten finns.

**Upplägg.** Tolv nya frö (17–28) för två grupper, 1000 episoder, samma frusna kodkopia och samma
utvärderingsprotokoll som fas 9: `exp10-ref-s17…28` (referensen) och `exp10-buffer100k-s17…28`
(buffert 100 000, allt annat som referensen). 24 körningar. Tolv i stället för åtta frö per grupp,
eftersom 4.9 visade att åtta inte räcker för en effekt på ca 8–10 poäng.

**Förväntning, nedskriven i förväg.** Om effekten är verklig men krympt av urvalet (som hos nätverk
512) väntar jag en skillnad på ca +5 till +10. Är den utvald brus väntar jag ca 0.
Spridningen i slutpoäng väntar jag ska vara mindre för buffert 100 000 än för referensen
(fas 9: 4,0 mot 11,6, fas 4: 9,6 mot 18,2).

**Beslutsregel (en enda jämförelse, därför ingen korrigering).** Buffert 100 000 räknas som
bekräftad om skillnaden mot `exp10-ref` är positiv *och* det exakta permutationstestet (tolv mot tolv,
tvåsidigt) ger p < 0,05. Annars redovisas den som obekräftad. Spridningen (standardavvikelse mellan
frö) redovisas som observation, inte som beslutsunderlag. En sammanslagen skattning över alla tre
frö-set (1–8, 9–16, 17–28) får redovisas som storleksskattning, men inte som bekräftelse.

**Kritiska begränsningar redan nu.** Med tolv frö och en spridning på ca 10 poäng har testet bara
runt 50 % chans att upptäcka en verklig effekt på +8, så ett p över 0,05 betyder inte att effekten
saknas. Körningarna delar dator (sex till åtta samtidiga), så tiderna är inte jämförbara.

**Resultat** (alla 24 körningar klara 2026-12-01 11:59, 1000 episoder vardera):

| Grupp | Slutpoäng per frö (17–28) | Medel | Spridning | Lägsta | Lyckade landningar |
|---|---|---|---|---|---|
| Referens (`exp10-ref`) | 274,8 · 234,4 · 266,5 · 273,9 · 266,5 · 246,6 · 257,2 · 267,4 · 268,4 · 264,4 · 279,4 · 269,9 | **264,1** | 12,6 | 234,4 | 92,1 % |
| Buffert 100 000 (`exp10-buffer100k`) | 252,7 · 272,7 · 271,8 · 260,0 · 267,7 · 180,2 · 262,7 · 259,0 · 268,6 · 269,8 · 268,5 · 236,0 | **255,8** | 25,9 | 180,2 | 88,2 % |

**Beslut enligt den nedskrivna regeln.** Skillnaden mot `exp10-ref` är **−8,3** (p 0,385, exakt
tvåsidigt permutationstest, tolv mot tolv). Regeln krävde positiv skillnad och p < 0,05, så buffert
100 000 är **inte bekräftad**. Det var ingen gränsfallsmiss: tecknet är fel.

**Mot förväntningarna.** Jag väntade +5 till +10 om effekten var verklig men krympt, och ca 0 om den
var utvald brus. Utfallet ligger på brussidan eller under den. Jag väntade mig också *mindre*
spridning för buffert 100 000 och fick större (25,9 mot 12,6). Den beror mest på ett frö (frö 22,
180,2, det enda under 200) och ett till (frö 28, 236,0). Utan de två vore medelvärdet 265,4 (tio
frö), men de får inte tas bort: de hör till mätningen, och referensens lägsta frö (frö 18, 234,4)
togs inte bort heller.

**Referensen höll.** `exp10-ref` (264,1) ligger nära både frö 1–8 (257,8, +6,3, p 0,38) och frö 9–16
(262,2, +1,9, p 0,74). Det stöder att referensen är stabil över frö-set och att de tre seten går att
jämföra.

**Buffert 100 000 över de tre seten:**

| Frö-set | Buffert 100 000 − referens | p (exakt, inom setet) |
|---|---|---|
| 1–8 | +7,8 | 0,314 |
| 9–16 | +10,4 | 0,034 |
| 17–28 | **−8,3** | **0,385** |
| Sammanslagen (stratifierad permutation inom varje set, Monte Carlo, 400 000 dragningar) | **+3,3** | 0,43 |

Det sammanslagna värdet är en storleksskattning och inte en bekräftelse (se regeln ovan). Alla 28
buffert-körningar: medel 263,4, spridning 18,8. Alla 28 referenskörningar: medel 261,8, spridning 13,9.
Buffert-medlet i tredje setet (255,8) ligger 16,8 under fas 9-setets (272,6, oparat p 0,04). Det
visar hur mycket ett åttafrösmedel kan svänga: den låga spridningen i fas 9 (4,0) var ett fenomen
i ett litet urval, inte en egenskap hos inställningen.

**Vad jag kan och inte kan påstå.**

- Kan: att buffert 100 000 inte är bekräftad som en förbättring, och att den tidigare
  rekommendationen (4.9) inte står kvar. Den sammanslagna skattningen +3,3 är liten mot spridningen.
- Kan inte: att buffert 100 000 är *sämre*. −8,3 med p 0,39 är inte skilt från noll. Med tolv frö
  och spridning 12–26 poäng är osäkerheten på flera poäng åt båda håll, och en liten verklig
  skillnad kan inte uteslutas.
- Kan inte: att p 0,034 i fas 9 var fel. Det var ett av många test, och det valdes för att det såg
  bäst ut. Det är den situation en förhandsregel och ett nytt frö-set är till för, och det
  fungerade som avsett: det hindrade en slutsats som inte höll.

**Praktisk slutsats.** Behåll referensens buffert på 50 000: den kostar mindre minne och är inte
sämre i något som kan påvisas. Alla enskilda DQN-parametrar är nu utredda; det som är kvar är
kombinationer och en justerad PPO (avsnitt 7).

**Driften.** Alla 24 körningar startade och slutfördes i första försöket (ingen omkörning, ingen
körning bortvald). Tiderna (46 882 s för referensen, 53 373 s för buffert 100 000) är mätta med upp
till åtta samtidiga och ska inte jämföras.

### 4.11 Optimerare och förlust (genomfört, fas 11; planen skrevs före resultaten)

Upplägg, regler, förväntningar och alla siffror står i `OPTIMERARE.md` (planen skrevs före
körningarna och ändrades inte). Här är det som är värt att granska kritiskt.

**Fråga.** Kan SGD, Momentum, Nesterov, AdaGrad eller RMSProp ge ett bättre eller jämförbart
resultat än Adam, och vad säger tränings- och valideringsförlusten om hur bra agenten spelar?

**Upplägg.** Piloten (28 körningar, 250 episoder, frö 101) placerade tre inlärningstakter per
optimerare. Urvalet körde dem på frö 1–3, 1000 episoder, referensinställningarna, frusen kodkopia
(45 körningar), mot Adam (6,3e-4, omkörd på samma frö med ny loggning; exakt samma poäng som före).

**Resultat (slutpoäng, bästa inlärningstakt per optimerare, tre frö).**

| Optimerare | Bästa lr | Medel | Skillnad mot Adam (261,1) | p |
|---|---|---|---|---|
| AdaGrad | 1e-1 | 265,9 | +4,8 | 0,70 |
| Momentum | 1e-3 | 258,8 | −2,4 | 0,90 |
| Nesterov | 3e-3 | 253,8 | −7,3 | 0,60 |
| RMSProp | 3e-4 | 251,3 | −9,9 | 0,60 |
| SGD | 3e-2 | 244,0 | −17,2 | 0,20 |

**Vad detta visar.** Ingen optimerare går att skilja från Adam. Med tre mot tre frö är det lägsta
möjliga p-värdet 0,10, så upplägget *kan inte* ge ett signifikant resultat, hur stor skillnaden än
är. Det som går att säga är storleksordningen: skillnaderna mot Adam är −17 till +5 poäng, mot en
spridning mellan frö på 17. Inlärningstakten spelade mer roll än optimeraren (25–128 poängs spann
inom en optimerare mot 22 mellan optimerarnas bästa).

**Förväntningarna.** Av sex nedskrivna förväntningar stämde en (Momentum och Nesterov nära
varandra och mellan SGD och Adam), tre delvis (Adam/RMSProp, SGD sämst, förlust mot poäng) och två
inte (AdaGrad sämre sent, valideringsförlust över minnesförlust). Jag väntade mig att AdaGrad skulle
bli sämre och att RMSProp skulle ligga överst tillsammans med Adam. AdaGrad fick i stället det
högsta medlet och RMSProp blev femma av sex. Hela tabellen står i `OPTIMERARE.md` 8.3.

**Förlusten som mått.** För de bästa inställningarna är Spearman mellan valideringsförlust och
poäng −0,02, och inom enskilda grupper oftast plus (hög förlust, hög poäng). Över alla 16 grupper är
den −0,29, men det drivs av att dåliga inlärningstakter har både hög förlust och låg poäng. DQN:s
mål rör sig, och en agent som landar längre möter nya situationer, så förlusten är inget
felmått. Skillnaden mellan validerings- och minnesförlust (gap 0,75) går inte att tolka som
överanpassning, eftersom valideringsdata kommer från en annan policy.

**Hot mot just den här slutsatsen** (som redan stod i planen, plus det som visade sig):

- **Tre frö och bäst av tre.** Det bästa värdet av tre inlärningstakter är utvalt på samma tre frö
  som det mäts på, så alla skillnader mot Adam är *uppblåsta uppåt* för de andra optimerarna. Adams
  grundinställning (inte inlärningstakten) är å andra sidan justerad med Adam i tidigare faser, delvis
  på frö 1–3. *Rättelse:* inlärningstakten 6,3e-4 kommer från Zoons "Tuned"-post och är inte sökt av
  mig (se `OPTIMERARE-SAMMANFATTNING.md` avsnitt 2).
- **Bästa värdet i rutnätets kant** för tre optimerare: AdaGrad 1e-1 (högsta), Momentum 1e-3 och
  Nesterov 3e-3 (lägsta). Piloten (ett frö, 250 episoder) pekade på andra mittvärden, så den var inte
  en tillförlitlig vägledning till 1000 episoder. Toppen kan ligga utanför det som testats, och
  siffrorna kan både under- och överskatta vad optimerarna klarar vid bästa inlärningstakt.
- **Lika många episoder, inte lika många steg.** De sämre inställningarna fick färre miljösteg
  (ca 260 000 mot Adams 383 000), så uppdateringarna är inte lika många.
- **Åtta samtidiga jobb.** Tiderna jämförs inte.
- **Rangordningen mellan optimerarna** är inte belagd, bara att ingen skiljer sig från Adam.

**Praktisk slutsats.** Byt inte optimerare: Adam är kvar som standard och inget alternativ är
bättre på ett sätt som kan påvisas. Tre kandidater (AdaGrad 1e-1, Momentum 1e-3, Nesterov 3e-3)
uppfyller förhandsregeln för steg 2 (frö 9–16 mot `exp9-ref`, p < 0,0167). Steg 2 är inte körd.
Om den körs vore det rimligt att först utöka rutnäten åt det håll där toppen ligger i kanten, men
det är en ändring av planen och ska skrivas ned i förväg. Förlust bör inte användas som
urvalsmått för DQN.

**Källor.** Ruder (arXiv 1609.04747) och Kingma & Ba (arXiv 1412.6980) hämtades och lästes.
Beskrivningen av Nesterov, AdaGrad och RMSProp står i `OPTIMERARE.md` avsnitt 3 *från minnet*.
Torch-standardvärdena är kontrollerade mot den installerade versionen.

### 4.12 Optimerare, bekräftelse på frö 9–16 (genomfört, fas 12; regeln skrevs före resultaten)

Upplägg, regel och alla siffror: `OPTIMERARE.md` avsnitt 5 och 8.6. Regeln (nedskriven i förväg,
oförändrad): en kandidat är bekräftad bara om skillnaden mot `exp9-ref` (Adam, frö 9–16) är positiv
och exakt tvåsidigt permutationstest ger p < 0,05 / 3 = 0,0167 (åtta mot åtta).

**Resultat (slutpoäng, frö 9–16).**

| Grupp | Medel | Spridning | Skillnad mot Adam | p | Beslut |
|---|---|---|---|---|---|
| Adam (`exp9-ref`) | 262,2 | 11,6 | – | – | – |
| AdaGrad 1e-1 | 251,7 | 26,6 | −10,5 | 0,36 | inte bekräftad |
| Momentum 1e-3 | 259,3 | 7,1 | −2,9 | 0,55 | inte bekräftad |
| Nesterov 3e-3 | 261,4 | 6,8 | −0,8 | 0,86 | inte bekräftad |

**Beslut: ingen optimerare bekräftad, Adam är kvar.** Alla tre skillnader är negativa, och det
var ingen gränsfallsmiss: p-värdena är 0,36–0,86.

**Vinnarens förbannelse syntes.** AdaGrad hade högsta medlet i urvalet (265,9, +4,8 mot Adam) och
föll till 251,7 på nya frö (−14,2), med större spridning (26,6; två frö under 221). Momentum
(258,8 → 259,3) och Nesterov (253,8 → 261,4) höll sig eller steg. Det stöder att förhandsregeln och
ett nytt frö-set behövdes: urvalets rangordning (AdaGrad överst) höll inte.

**Mot förväntningarna.** Jag skrev ingen ny förväntning för steg 2. Urvalet gav ett resultat som
fick mig att vänta mig att AdaGrad skulle vara närmast att bekräftas, men den föll mest.

**Vad jag kan och inte kan påstå.**

- Kan: att inget av de tre alternativen är bekräftat bättre än Adam, och att Momentum 1e-3 och
  Nesterov 3e-3 ligger jämsides med Adam (inom ca ±10 poäng, grov approximation) på nya frö.
- Kan inte: att de är *lika bra* som Adam. Åtta mot åtta frö kan inte skilja skillnader på några
  poäng.
- Kan inte: ta den lägre spridningen hos Momentum och Nesterov (7,1 och 6,8 mot 11,6) som en
  egenskap. Samma sorts observation för buffert 100 000 (4,0 mot 11,6) höll inte i nästa set (4.10).
- Kvarstår: tre bästa värden ligger i rutnätets kant (8.1 i `OPTIMERARE.md`). Ingen finjustering
  är körd, så optimerarnas bästa inlärningstakt är inte fastställd.

**Praktisk slutsats.** Byt inte optimerare: behåll Adam (6,3e-4). Momentum 1e-3 och Nesterov 3e-3 är
rimliga alternativ om man vill ha en enklare optimerare, men de ger ingen påvisbar vinst. Använd
inte förlust som urvalsmått för DQN (4.11).

**Driften.** En körning (`exp12-momentum-lr1e-3-s14`) kraschade vid start med `WinError 6` vid
inläsning av torch. Samma kommando kördes om ensam med samma frusna kod. Inget valdes bort eller
utvalt på resultatet. Alla andra 23 körningar slutfördes i första försöket.

## 5. Hot mot slutsatserna

| Hot | Konsekvens | Vad jag gjort / vad som återstår |
|---|---|---|
| Två frö per grupp | Kan inte skilja inställning från slump | Åtgärdat för referens mot standard: fem frö (4.1) |
| Sju ändringar samtidigt | Orsak okänd | Ablation med tre frö (4.2). Tre frö räcker bara för effekter över ca 25 poäng |
| Sju ablationstest, tre frö var | Risk att en av sju ser ut som en effekt av ren slump | Bekräftat för `tau` (8 frö, p ≈ 0,005 mot frö 1–8, ca 0,04 efter korrigering för sju test). Nätverk 64 är kvar som möjlig effekt (p ≈ 0,11 mot frö 1–8, 0,053 mot tio frö). De övriga fem är omtestade med åtta frö (4.4): inga effekter över ca 15 poäng |
| Referensen består av tre fröserier körda vid olika tillfällen (run3–4, fas 1, fas 3) | Skillnad i dagsform eller kod kunde skilja serierna åt | Referensens frö 1–8, 42, 7 ligger 221–277 utan synligt serieskifte, men det är inte testat separat |
| Körningarna i 4.2 och 4.3 delade dator (sex samtidigt) | Tider och steg per sekund är inte jämförbara med ensamma körningar | Poäng påverkas inte, bara tid |
| Frö 42 och 7 kördes med lite annan kod och med film på | Smal risk att de två frönas siffror skiljer sig systematiskt | Koden ändrade inte inlärningen, men det är inte separat testat |
| Fas 5 jämför mot referensens frö 1–8 och använde ändrad kod (`EpsilonSchedule`) | Kodändringen kunde i princip påverka även per-episod-läget | Standardläget är oförändrat och täcks av testerna, men referensen kördes inte om efter kodändringen |
| Fas 6: längre träning mäter bara två punkter (1000 och 2000 episoder) och åtta frö | Form på kurvan och effektstorlek okända | Redovisas med intervall och p-värde (4.6) |
| Fas 6: slututvärderingen efter 2000 episoder väljer `best.pt` bland de nya 1000 episodernas utvärderingar | Urvalet är nytt, men samma regel som första 1000 | Samma landningar i slututvärderingen, så jämförelsen är parvis |
| Fas 7: DQN är utvald och justerad i över hundra körningar, PPO fick Zoos värden och en enda inställning | Jämförelsen gynnar DQN i justering och PPO i antal miljösteg (2,7 gånger fler) | Redovisas öppet (4.7). Ingen slutsats om vilken algoritm som är bättre i allmänhet |
| Fas 7: PPO körs med frö 1–8 men är en annan algoritm än DQN | Samma frö ger samma utvärderingslandningar, men träningsslumpen är orelaterad | Oparat test (4.7) |
| Fas 7: PPO-tiderna mätta med sex samtidiga (frö 1–6) och två (frö 7–8) | Tid säger inget om algoritmen | Tid redovisas men tolkas inte (4.7) |
| Fas 8: DQN med 1 000 000 steg lades till efter att jag sett fas 7, inte förhandsplanerad | Jämförelsen mot PPO kunde ha valts för att ge ett tydligt resultat | Redovisas som tillägg (4.8). Effekten mot referensen (p 0,0017) klarar ca 20 test (0,0025) men inte mer |
| Fas 8: `best.pt` väljs bland många brusiga utvärderingar och DQN är instabil i slutskedet | Slutpoängen visar bästa modellen, inte hur modellen är när träningen stannar | `last.pt` är utvärderad (4.8): 258,9 mot 278,5 för bästa modellen, och lika med PPO. Slututvärderingen använder andra landningar än urvalet |
| Fas 9: åtta frö per grupp | En förbättring på några poäng kan inte bekräftas | Redovisas som "inte bekräftad" (4.9). Åtgärdat med ett tredje frö-set om tolv frö och förhandsregel (4.10): buffert 100 000 fick fel tecken |
| Fas 10: tolv frö per grupp ger bara ca 50 % chans att upptäcka en verklig effekt på +8 | Ett p över 0,05 betyder inte "ingen effekt" | Slutsatsen formuleras som "inte bekräftad" (4.10), inte som "ingen effekt" |
| Fas 10: bara buffert 100 000 fick ett tredje frö-set. Nätverk 512 (+8,2, p 0,16) är inte omtestat | Nätverk 512 är fortfarande bara "inte bekräftad" | Redovisat i 4.9. Skulle kräva ett eget frö-set |
| Fas 9: frö 14 för buffert 100 000 hängde sig vid start (15 CPU-sekunder på 55 minuter, ingen körningsmapp) | Ett frö saknades | Processen stoppades och samma kommando kördes om med samma frusna kod. Inget resultat bortvalt eller utvalt |
| Fas 11: tre frö per grupp och bäst av tre inlärningstakter | Lägsta möjliga p är 0,10, och de utvalda värdena är uppblåsta uppåt | Redovisas som "inte skild från Adam" (4.11). Steg 2 (frö 9–16, p < 0,0167) är planerat men inte körd |
| Fas 11: bästa inlärningstakten ligger i rutnätets kant för AdaGrad, Momentum och Nesterov | Toppen kan ligga utanför det testade | Redovisat (4.11). Ingen finjustering körd, eftersom planen inte hade någon |
| Fas 12: åtta mot åtta frö, tre kandidater | Bara skillnader på ca 15–20 poäng kan påvisas (p < 0,0167), inte små skillnader | Slutsatsen formuleras som "inte bekräftad", inte som "lika bra" (4.12) |
| Fas 12: en körning kraschade vid start (`WinError 6`, torch-DLL) och kördes om | En omkörning kan i princip väljas ut efter resultat | Samma kommando, samma frusna kod och frö, krasch efter 6 s utan resultat. Inget valdes bort (4.12) |
| Fas 11: förlust jämförs över optimerare, men valideringsdata kommer från en annan policy än träningsdata | Överanpassning och fördelningsskifte går inte att skilja | Redovisat i OPTIMERARE.md avsnitt 2 och 8.4 |
| Fas 5: sekundära mått (steg, tid till 200, tid) | Flera test utan korrigering, och utvärdering bara var 50:e episod | Redovisas som observationer (4.5) |
| Referensen är en approximation | Det jag testade är inte exakt zoo-inställningen | Beskrivet i 3.2 |
| `best.pt` väljs på brusig utvärdering | Risk att välja en tur | Slututvärdering sker på *andra* landningar än urvalet (frö +20 000 mot +10 000), så siffrorna är inte uppblåsta av urvalet |
| Fria körningar på delad dator | Tiderna är opålitliga | Tider redovisas som mätta men märkta (se logg, avsnitt 5) |
| Icke-deterministisk träning | Samma frö ger inte identisk körning | Frö ger jämförbara utvärderingar, inte identisk träning |
| En miljöversion, en dator | Överförbarhet okänd | Notera versionerna i `requirements.txt` |
| Slumpen i filmade episoder | Filmade episoder spelas i en separat miljö | Påverkar några episoder av 1000, men är en skillnad mellan filmade och ofilmade |

## 6. Beräkningstid: vad som är mätt och vad som är gissning

**Mätt av mig:** 1 tråd gav 798–981 steg/s mot 559–564 med 4 trådar (ensam, 120 episoder,
samma kod). Fyra samtidiga körningar med en tråd gav tillsammans ca 2 010 steg/s. Detaljer i
`TRANINGSLOGG.md` avsnitt 5. En mikromätning av ett enda lärsteg pekade åt samma håll och
antydde att fused Adam hjälper, men den var brusig eftersom datorn användes samtidigt, så
den visar riktning, inte exakt vinst. Jag har inte mätt fused Adam för sig på hela
träningen.

**Mätt av mig:** att `render_mode` på miljön gör stegen ca 2,5 gånger långsammare. Åtgärdat.

**Inte mätt:** hur mycket snabbare en handskriven numpy-version av handlingsvalet vore
(en mikromätning av en granskare antydde en stor skillnad per anrop, men jag har inte byggt
eller verifierat den). Det är en möjlig vinst, inte en känd.

**Praktisk regel:** Kör hellre fyra träningar parallellt med en tråd var än en i taget. I
kontrollmätningen blev den totala genomströmningen ca 2,0–2,5 gånger högre. De faktiska
fyra körningarna i serien gick långsammare per körning (160–190 steg/s) än kontrollmätningen
(ca 500 steg/s). Orsakerna är inte åtskilda i mina data: de hade en onödig renderingsmiljö,
löpande utvärderingar vars steg inte räknas, större nätverk i två av dem, filmning och annat
arbete på datorn. Jag kan alltså inte säga hur stor del av skillnaden som beror på vad.

## 7. Föreslagen ordning

1. ~~Kör 4.1, 4.2, 4.3 och 4.4.~~ Genomfört.
2. ~~Prova epsilon per steg (punkt 7 i tabellen).~~ Genomfört (4.5): ingen effekt på slutpoängen.
3. Prova kombinationer och större steg bara om du har en konkret hypotes. Enskilda parametrar
   med liten effekt (4.4) är inte värda fler körningar.
4. ~~Prova längre träning (`--resume`).~~ Genomfört (4.6): +13 poäng i snitt, inte säkerställt.
5. ~~Prova `tau` 0,002.~~ Genomfört (4.6): lika bra som 0,016, klart bättre än 0,001.
6. ~~Prova PPO som jämförelse.~~ Genomfört (4.7): samma slutpoäng, fler miljösteg.
7. ~~DQN med samma 1 000 000 steg som PPO.~~ Genomfört (4.8): +27,4 mot PPO, p 0,0002.
8. ~~Bekräfta buffert 100 000 och nätverk 512 på nya frö.~~ Genomfört (4.9): inte bekräftade enligt
   förhandsregeln, men positiva.
9. ~~`last.pt` för DQN 1 000 000 steg.~~ Genomfört (4.8): 258,9, −19,6 mot bästa modellen.
10. ~~Ett tredje frö-set för buffert 100 000.~~ Genomfört (4.10): −8,3 mot referensen (p 0,39),
    inte bekräftad, tecknet fel.
11. ~~Optimerarstudien, urvalet (SGD, Momentum, Nesterov, AdaGrad, RMSProp mot Adam).~~ Genomfört
    (4.11): ingen skild från Adam, inlärningstakten betyder mer än optimeraren.
12. ~~Steg 2 av optimerarstudien (AdaGrad 1e-1, Momentum 1e-3, Nesterov 3e-3 på frö 9–16).~~
    Genomfört (4.12): ingen bekräftad, Adam är kvar. Rutnätets kanter är fortfarande obehandlade.
13. Det som återstår i övrigt: justerad PPO för en rättvis jämförelse och kombinationer (nätverk 512 +
    längre träning). Enskilda parametrar är utredda.

## 8. Källförteckning

| Källa | Länk | Läst |
|---|---|---|
| Gymnasium, LunarLander | https://gymnasium.farama.org/environments/box2d/lunar_lander/ | Hämtad |
| RL Baselines3 Zoo, `dqn.yml` | https://raw.githubusercontent.com/DLR-RM/rl-baselines3-zoo/master/hyperparams/dqn.yml | Hämtad |
| RL Baselines3 Zoo, `ppo.yml` | https://raw.githubusercontent.com/DLR-RM/rl-baselines3-zoo/master/hyperparams/ppo.yml | Hämtad |
| PyTorch, handledning i förstärkningsinlärning (DQN) | https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html | Hämtad |
| van Hasselt m.fl., Double DQN | https://arxiv.org/abs/1509.06461 | Sökträff |
| Henderson m.fl., Deep RL that Matters | https://arxiv.org/abs/1709.06560 | Sökträff |
| Agarwal m.fl., Statistical Precipice | https://arxiv.org/abs/2108.13264 | Sökträff |
| Schulman m.fl., PPO | https://arxiv.org/abs/1707.06347 | Hämtad |
| Ruder, An overview of gradient descent optimization algorithms | https://arxiv.org/abs/1609.04747 | Hämtad |
| Kingma & Ba, Adam | https://arxiv.org/abs/1412.6980 | Hämtad |
| Mina körningar | `runs/run1-…` till `runs/run4-…`, `runs/exp1-*` till `runs/exp11-*`, `runs/pilot11-*` | Egna data |
