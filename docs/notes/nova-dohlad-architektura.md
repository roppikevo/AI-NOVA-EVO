# NOVA-EVO – systém dohľadu prispôsobený na reálny projekt (7.12.2026)

Vstup: návrh „Systém dohľadu nad učiacim mechanizmom“ (Tvorca 7.12). Mapované na existujúce prvky podľa záznamníka (výsledky, politiky, keeper, patche 197–245). Kód na serveri som dnes priamo nečítal. Stav ✅/🟡/❌ je podľa záznamov a pred stavbou ho treba overiť v repe.

Cieľ Tvorcu: jadro a mechanizmus bežia bez zásahu zvonku. Učenie aj kontrolu riadi systém sám.

---

## 1. Päť zmien oproti pôvodnému návrhu

1. **Sudca je samostatná vrstva, nie externé rozhranie.** V NOVA je nezávislý sudca (judge, skúšobná lehota, replikácia 200 úloh, Holm, tieň 218) jediný, kto vyhlási verziu za platnú (Tvorca 26.11). Nesmie byť pod dohľadom ani pod mechanizmom. Dohľad jeho verdikt len číta.
2. **„Učiaci mechanizmus nikdy nerozhoduje o svojom chode“ – upravené.** Doslova by to bolo proti poslaniu projektu (jadro má postupne preberať iniciatívu). Nové pravidlo: **jadro navrhuje, dohľad schvaľuje a vykonáva, sudca meria.** Treba teda kanál návrhov jadra (§3, chýba).
3. **Dohľad musí bežať ako kód na serveri, nie ako Claude v chate.** Dnes veľkú časť dohľadu robí Claude: číta `status.md`, píše predpovede, rozhoduje o ďalšom kroku. Bez toho, kým Claude nepríde, systém nezvolí ďalší krok. Skill `nova-evo-controller` je predloha pre tento kód, nie jeho náhrada.
4. **Pečať vs. nepretržitý chod – pevné pravidlo.** Počas zapečateného behu dohľad smie robiť len analýzy na CPU a merania mimo karty. Pečať sa nemení, recept sa nepridáva. Ak pravidlo „nikdy nestáť“ narazí na pečať, vyhrá pečať. Rozpor sa nevyhodnocuje za behu, eskaluje sa.
5. **Zdroj pravdy je server, nie projektové dokumenty.** Rozhodujú súbory `evo/director/*.jsonl|json`. Dokumenty `claude/nova-*.md` sú správy pre Tvorcu. Ak sa líšia, platí server.

---

## 2. Upravená schéma

```
┌──────────────────────────────────────────────────────────────────┐
│ TVORCA (roppik)  – schvaľuje len eskalácie (fronta rozhodnutí)     │
└──────────────────────────────────────────────────────────────────┘
                 ↕ nova-bridge: results/status.md, eskalacie.md, jobs/
┌──────────────────────────────────────────────────────────────────┐
│ NEZÁVISLÝ SUDCA (judge.py) – verdikt, lehota, replikácia, tieň 218 │
│ sady sudcu nikdy nevidí jadro ani dohľad pri výbere receptu         │
└──────────────────────────────────────────────────────────────────┘
                 ↕ (len verdikt, jednosmerne)
┌──────────────────────────────────────────────────────────────────┐
│ DOHĽAD (supervisor.py – NOVÝ proces, cron 15 min)                   │
│  Stavový register ← nova_digest.py + keeper.py                     │
│  Plánovač ← pravidlá riadiča (analýza pred tréningom)              │
│  Správca pre-commitu ← refute z patchu 208 + pečať 224             │
│  Obnova ← keeper (technická) + drive/oddych (receptová)            │
│  Kontrola konzistencie ← NOVÉ (kanárik + kontrolná páka)           │
│  Eskalácie ← NOVÉ (fronta rozhodnutí, nikdy nezastaví zvyšok)      │
│  Záznamník ← lessons, problems, register_*, hypotheses + NOVÉ      │
└──────────────────────────────────────────────────────────────────┘
                 ↕ príkazy / výsledky
┌──────────────────────────────────────────────────────────────────┐
│ UČIACI MECHANIZMUS                                                  │
│  Riaditeľ (director.py) · Tréner (package_train, train_line)       │
│  Sondy (classes, sondy 200/300) · Overovač mimo jadra (z019/z020)  │
│  Navrhovač (triedy chýb) · Nočný beh (engine/noc.py, patch 245)    │
│  Učitelia (zásobník hypotéz) · Hermes (len kód, sandbox)           │
│  Slučka samoopravy – ČAKÁ na vetu Tvorcu                           │
└──────────────────────────────────────────────────────────────────┘
                 ↕ návrhy jadra ↑  /  tréning ↓
┌──────────────────────────────────────────────────────────────────┐
│ JADRO – šampión v61 (88M) · kmeň NOVA8-170M krok 1 415 000 (zmraz.) │
│ rekurentný stav, S-sloty, vyhľadávanie, kopírovanie, premýšľanie   │
└──────────────────────────────────────────────────────────────────┘
```

---

## 3. Mapovanie: návrh → čo už NOVA má

| Komponent návrhu | Existujúci prvok v NOVA | Stav | Čo doplniť |
|---|---|---|---|
| Health Monitor | `nova_digest.py` (cron 30 min → `status.md`), `keeper.py` (cron 10 min: reštart riaditeľa, teplota < 75 °C, disk, 7 h nečinnosť) | 🟡 | Jeden strojovo čitateľný `state.json` každých 15 min. Digest je text pre Clauda, ostatné komponenty ho nečítajú. Pridať: zásobník hypotéz, otvorené analýzy, čas od posledného zápisu, rozpočet karty za deň. |
| Scheduler | `director.py`: rotácia, `hypothesis_step`, `fresh_think_step` (patch 197), drive/oddych receptov, režim „len text“; `noc.py` cez cron | 🟡 | Pravidlá riadiča nie sú v kóde: „analýza pred tréningom“, „karta stojí → fronta analýz“, „po limite späť k prerušenej činnosti“. Dnes ich vykonáva Claude. |
| Pre-commit Manager | Patch 208: `refute = {metric, min_gain, guard, max_drop}` povinný pre hypotézy učiteľov; pečať politiky s odtlačkom (224); predpovede v `claude/nova-predpoved-*.md` | 🟡 | Rozšíriť povinný `refute` na **každý** beh, aj nočné merania a vlastné cvičenie. Predpovede dnes píše Claude ručne. Chýba automatický pre-commit z histórie (baseline ± 2 sm) – presne takto vznikla predpoveď noci 7.12. |
| Escalation Manager | STOP súbory (Tvorca/ústava), keeper sa ich nedotkne | ❌ | Fronta `eskalacie.jsonl` + `results/eskalacie.md`. Schválenie Tvorcu ako súbor v `jobs/` (napr. `schvalenie-<id>.txt`), ktorý dohľad prečíta. Kým čaká, beží všetko ostatné. |
| Recovery Manager | Technická obnova: keeper (5 štartov/3 h, pauza 6 h). Receptová obnova: oddych rodiny, patch 206 (kolá s jednou zmenenou premennou), `register_mechanism.jsonl`, 1 technický opakovací beh | 🟡 | Tabuľka náhrad (skill riadiča §6) ako dáta, nie text. Krok „bola chyba v analýze?“ pred zápisom zlyhania. Pravidlo „3 bez pohybu → náhrada 1 → náhrada 2 → eskalácia“ v kóde. |
| Consistency Checker | Nič automatické. Lekcia z016 sa robí ručne. | ❌ | Automatická verzia ručných 20 príkladov (§4). |
| Knowledge Manager | Server: `lessons.json`, `problems.json`, `register_core.jsonl`, `register_mechanism.jsonl`, `classes.jsonl`, `abilities.jsonl`, `hypotheses.json`, `shadow_drift.jsonl`. Projekt: `nova-vysledky-*`, `register-napadov`, `beh-tried-politika` | 🟡 (rozdelené) | Na serveri doplniť `precommity.jsonl`, `rozhodnutia.jsonl`, `analyzy.jsonl` (fronta). Projektové dokumenty generovať zo servera, nie písať ručne. |
| Director | `director.py` | ✅ | – |
| Trainer | `package_train.py`, `train_line` | ✅ | – |
| Prober | sondy tried (200/155), sady z014, potvrdzovacia sada `b781179a…` | ✅ | – |
| Overovač | výber začiatku + overovač mimo jadra (z019 +28/−0, z020 +36/−0), `noc.py` | ✅ | Výsledok noci 8.12 rozhodne, či sa zisk reprodukuje na nových sadách. |
| Navrhovač | skúška na uloženom myslení (6.12) | 🟡 | Funguje ako analýza, nie ako stály krok cyklu. |
| Slučka samoopravy | – | ❌ (zámerne) | Podľa záznamu 6.12 sa nestavia bez vety Tvorcu. |
| **Sudca** (v návrhu chýba) | `judge.py`, lehota, replikácia, tieň 218 | ✅ | Dať ho do schémy ako samostatnú vrstvu (§1.1). |
| **Učitelia** (v návrhu len v rozhraní) | zásobník hypotéz (cieľ 10 spustiteľných, max 20, patche 198–208): Groq, Itera, Qwen3.6-35B-A3B, Qwen3.8-27B, Qwen3-14B; Hermes (len kód, sandbox) | 🟡 | Overiť Iteru (bezplatná akcia platila do 24.11). Na zapečatenom behu sú učitelia vypnutí. |

---

## 4. Čo v štruktúre chýba (podľa priority pre chod bez zásahu)

**P1 – bez toho systém sám nezvolí ďalší krok**
1. **`supervisor.py` na serveri.** Proces, ktorý vykonáva skill riadiča: číta `state.json`, uplatní pravidlá plánovača, zapíše rozhodnutie. Dnes túto rolu hrá Claude.
2. **Fronta analýz (`analyzy.jsonl`).** Checklist §4a ako spustiteľné úlohy na CPU: 92 úloh točenia, 36 úloh výberu začiatku, kotvy, miera prijatia receptov. Každá úloha má skript, vstupnú sadu, výstupný súbor a stav. Bez nej „vždy existuje ďalšia činnosť“ platí len na papieri.
3. **Automatický pre-commit.** Pre opakované merania (noc, sondy) sa predpoveď počíta z histórie: interval baseline ± 2 sm, párový znamienkový test, kontrolné pásmo jadra samého. Ručne len pre novú metódu, a tá sa aj tak eskaluje.

**P2 – bez toho autonómia prinesie falošný pokrok**
4. **Automatická kontrola konzistencie** (náhrada ručných 20 príkladov):
   - **kanárik:** 20 úloh so známou odpoveďou riešiteľa; analýza musí dať očakávaný výsledok;
   - **kontrolná páka:** to isté meranie s rozbitou pákou (zamiešané začiatky / formát bez obsahu) musí spadnúť. Ak nespadne, meria formát, nie páku – presne chyba z016;
   - neprejde → analýza sa nespustí na celú sadu a ide do eskalácie.
5. **Tabuľka náhrad ako dáta** (`nahrady.json`): trieda → cieľ, pre-commit, kontrola, zastavenie, náhrada 1, náhrada 2.
6. **Fronta eskalácií so súborovým schválením.** Tvorca nemusí byť v chate: odpovie súborom v `jobs/` a dohľad ho prevezme.

**P3 – bez toho nie je splnené poslanie (jadro ako hybná sila)**
7. **Kanál návrhov jadra.** `fresh_think_step` už vyberá najslabšiu schopnosť a Navrhovač triedi chyby. Chýba formálny návrh jadra v tvare, aký chce poslanie: čo neviem, pravdepodobná príčina, nový postup, očakávaný výsledok, ako sa overí, čo ak zlyhá. Ten prejde tým istým správcom pre-commitu ako hypotéza učiteľa.
8. **Porovnanie jadro vs. naprogramovaná stratégia.** Rovnaké podmienky, oddelený záznam (`zdroj: jadro | učiteľ | pravidlo`). Bez toho sa nedá dokázať, že návrhy jadra sú lepšie (podmienka Tvorcu z 15.10).
9. **Rozpočet karty za deň** (limit 50 %) – dnes sa nikde nepočíta.

---

## 5. Stavy systému (upravené)

| Stav | Čo sa deje | Kto rozhoduje |
|---|---|---|
| IDLE | karta stojí, berie sa z fronty | dohľad (plánovač) |
| ANALYZING | analýza na CPU, karta voľná alebo beží beh | dohľad, kontrola konzistencie |
| PREPARING | pre-commit, kontrola konzistencie | správca pre-commitu |
| TRAINING / MEASURING | beh na karte | riaditeľ; dohľad len sleduje |
| JUDGING | verdikt sudcu | sudca (dohľad nezasahuje) |
| SEALED | zapečatený beh – len analýzy, žiadne zmeny | pečať |
| ESCALATED | jedna vec čaká na Tvorcu, ostatné beží | dohľad |
| FINAL | 3 podmienky zo skillu riadiča §11 | Tvorca |

ANALYZING a TRAINING môžu bežať naraz: analýza ide na CPU, tréning na karte. Pôvodný návrh ich mal ako výlučné stavy, čo by zbytočne nechávalo kartu alebo CPU stáť.

---

## 6. Guardrails – zladenie s tým, čo už beží

| Limit | Návrh | Existuje | Výsledok |
|---|---|---|---|
| reštarty riaditeľa | – | keeper 5/3 h, potom 6 h pauza | ponechať |
| teplota karty | – | keeper < 75 °C + 30 min, max 3×/deň | ponechať |
| disk | – | keeper 15 GB / 5 GB | ponechať |
| nasadení/deň | 5 | nie | doplniť (dohľad) |
| tréningových experimentov/h | 1 | nie | doplniť |
| pokusy bez pohybu | 3 | politika 224: 2 zahodené alebo 3 bez posunu → blok | použiť politiku 224 (prísnejšia) |
| zmeny naraz | 1 | ústava (pravidlo 2) | ponechať |
| čas bez zápisu | 1 h | nie | doplniť |
| čas bez kontroly | 15 min | digest 30 min, keeper 10 min | nový `state.json` každých 15 min |
| rozpočet karty | 50 %/deň | nie | doplniť |
| STOP Tvorcu/ústavy | – | keeper sa ho nedotkne | dohľad tiež nikdy |

---

## 7. Hranica autonómie (čo sa nedá urobiť bez zásahu ani po dostavbe)

- **Nový kód / nový mechanizmus.** Systém spustí len to, čo je v katalógu (analýzy, náhrady, recepty, merania). Nový patch píše Claude alebo Hermes v sandboxe a pred nasadením ho overia testy. Kým Hermes nevie písať patche riaditeľa, je to vonkajší zásah.
- **Zmena sudcu, ústavy, pečate, väčšie jadro, slučka samoopravy** – vždy cez eskaláciu.
- Bez zásahu teda pôjde **cyklus z katalógu**: meraj → analyzuj → navrhni z katalógu → pre-commit → spusti → sudca → zapíš → ďalší krok. To je reálny cieľ prvého kroku autonómie.

---

## 8. Implementačný plán (každá fáza samostatne použiteľná, každá s lacným testom)

| Fáza | Čo | Stavia na | Test pred nasadením |
|---|---|---|---|
| 1 | `state.json` (zlúčiť digest + keeper) + na serveri `precommity.jsonl`, `rozhodnutia.jsonl`, `analyzy.jsonl` | nova_digest, keeper | simulácia stavov (karta stojí / beží / STOP); digest a keeper bežia ďalej nezmenené |
| 2 | `supervisor.py` v režime **len zápis** (rozhoduje, nič nespúšťa) | skill riadiča §2–5 | 48 h tieň: rozhodnutia dohľadu vs. čo urobil riaditeľ/Claude; zhoda a rozdiely do záznamu |
| 3 | fronta analýz + automatická kontrola konzistencie (kanárik + kontrolná páka) | checklist §4a, z016 | kontrolná páka musí na z016 dať „meria formát“ – teda chybu z016 musí chytiť spätne |
| 4 | automatický pre-commit pre opakované merania + tabuľka náhrad | refute 208, predpoveď noci 7.12 | automatický pre-commit pre noc 8.12 sa musí zhodovať s ručným (245–270, párový test) |
| 5 | eskalácie so súborovým schválením; dohľad začne **spúšťať** (len CPU analýzy a merania bez tréningu) | fáza 2 | jedna eskalácia na skúšku, Tvorca schváli súborom |
| 6 | dohľad spúšťa aj tréning z katalógu; kanál návrhov jadra + záznam `zdroj` | fázy 1–5, Navrhovač, fresh_think_step | eskalácia Tvorcovi pred zapnutím (nová autonómia nad kartou) |

Poradie zámerne odkladá „dohľad spúšťa tréning“ až na koniec. Najprv musí 48 h tieňa ukázať, že rozhoduje rovnako, ako by rozhodol človek podľa skillu.

---

## 9. Jedna veta

Väčšina motora už existuje (riaditeľ, sudca, keeper, digest, zásobník hypotéz, overovač, nočný beh). Chýba riadiaca jednotka ako proces na serveri – plánovač, pre-commit pre všetko, kontrola konzistencie a fronta eskalácií. Tú dnes ručne nahrádza Claude.
