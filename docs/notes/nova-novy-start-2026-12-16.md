# NOVA-EVO – štart nového chatu (stav 16.12.2026 ~17:45 UTC)

Nahrádza `claude/nova-novy-start-2026-12-12.md`, ktorý ostáva ako história. Podrobné výsledky všetkých kôl sú v `claude/nova-vysledky-2026-12-12-obnova.md`.

## 0. Ako pracuješ
- Odpovedáš po slovensky, stručne. Tvorca = roppik. Si „hnací motor“: programuješ, nasadzuješ, meriaš a zapisuješ, smer určuje Tvorca.
- **Doslovná veta Tvorcu** je jediný spôsob, ako otvoriť zavretú otázku alebo zmeniť pravidlo, prah, poradie či predpis. Každá zmena je samostatný predpis (`historia.predpis`) s jeho vetou. **Prah sa po výsledku nikdy nemení.**
- Kmeň ani prijaté základy sa neprepisujú. Checkpointy ani zálohy sa nemažú. Na PC idú len logy do 5 MB.
- Technickú chybu smieš opraviť sám (patch + testy + sonda + recertifikácia), pravidlá nie.
- Tvorca chce **správu až po výsledku testu** (kola), nie priebežne.

## 1. ŠETRIČ (Tvorca 16.12: kredit)
- Prepínač: `Desktop\nova-bridge\REZIM.txt`, prvý riadok `REZIM=SETRIC` (teraz) alebo `REZIM=PLNY`.
- **SETRIC:**
  - Stav čítaj LEN z `results\job-obnova-prehlad.log` (~1 KB). Server ho píše každých 5 min bez modelu (`~/nova-agent/obnova_prehlad.py`, cron). Obsahuje STAV, BEŽÍ, POZORNOSŤ áno/nie, posledné výsledky a prijaté základy.
  - Kontroluj raz na koniec kola. Tvorcovi píš len pri výsledku kola alebo keď platí POZORNOSŤ: ÁNO. Bez čítacích jobov, ak prehľad stačí.
- Ľahké otázky rieši Tvorca prepnutím modelu v aplikácii na Haiku alebo Sonnet. Zložité (patche, analýzy) Opus 5.5.

## 2. Infraštruktúra
- Server s GPU (RTX 4060 8 GB), projekt `/opt/ai/work/nova-evo` (.venv).
- Riadenie z PC cez pripojený priečinok `Desktop\nova-bridge`:
  - joby `jobs\job-NNNN-*.sh` → server `~/nova-agent/inbox` → výsledok v `results\job-NNNN-*.log/.status`;
  - podporné súbory (bez `job-`) commitni do `jobs\` skôr ako job;
  - **čísla jobov zdieľajú aj iné chaty** (napr. 2300, 2301 obsadené) – vždy over najvyššie v `jobs\sent` a `results`. Posledné moje: **2307**.
- Vzor nasadzovacieho jobu (napr. `job-2304`):
  1. kontrola, že HEAD je predchádzajúci patch;
  2. záloha do `~/nova-evo-backups/pre-NNN`;
  3. STOP_OBNOVA počas nasadenia;
  4. testy obnovy + celá sada + `test_guard`;
  5. commit „Patch NNN: …“;
  6. predpis;
  7. recertifikácia (`python -m evo.engine.certifikacia`);
  8. pri zlyhaní revert.
- **Testy NESMÚ písať do skutočného `evo/director/obnova`** (incident 13.12: test prepísal `kola.jsonl`, obnovený z histórie). Fixture musí presmerovať `O.DIR` a `O.STOP` do tmp. Test 271 to stráži.
- Commity sú len lokálne na serveri, nepushnuté.

## 3. Cyklus obnovy jadra (`evo/engine/obnova.py`, cron `obnova --slucka` každých 5 min, jedno kolo na proces)
- Kolo prebehne v krokoch:
  1. diagnostika základu → najslabšia trieda;
  2. hypotéza podľa poradia;
  3. materiál z jadra (vlastné reťaze, chyby, vzor);
  4. tréning kópie (balíček hodnosti 16);
  5. meranie kópie proti základu na nových úlohách;
  6. verdikt podľa zapečatených pravidiel;
  7. pri úspechu **potvrdenie na druhej novej sade**, až potom nový základ.
- Katalóg:

| hypotéza | čo robí |
|---|---|
| H1 | opakovanie |
| H2 | lr 5e-5 |
| H3 | 6 000 krokov |
| H4 | hodnosť 8 |
| H5 | vlastné chyby opravené overovačom |
| H6 | vzor chýb + reťaz zo štruktúry (skladač aj pre hĺbku 2) |

- **Poradie:**
  - nová trieda hĺbky 1: H5, H2, H1, H3, H4, H6;
  - hĺbka 2: H5, H6, H2, potom ostatné.
- **Pravidlá:**
  - hlavná trieda: 600 nových úloh, aspoň 20 zmien, viac ziskov ako strát, p < 0,05;
  - d0: najviac 9 strát z 300;
  - batéria ako sudca: žiadna metrika významne horšia;
  - stráž hĺbky 1 pri tréningu hĺbky 2: len významný pokles, znamienkový test (patch 278).
- **Predpisy:** `obnova:pravidla` v3, `obnova:ucenie`, `obnova:katalog`, `obnova:triedy`, `obnova:poradie`, `obnova:sada`, `obnova:hlbka2`, `obnova:oblasti`, `obnova:poradie-hlbka2`, `obnova:straz-d1`, `obnova:material-d2`.
- Zastavenie: `evo/director/STOP_OBNOVA`, alebo keď Tvorca zavrie `trening-170m`.
- Certifikát S1–S41, kód **`7f19fb753736a42d`** (patch 280, `d531304`).

## 4. Výsledky doteraz
- Prijaté základy (každý potvrdený na 2 nezávislých sadách):
  - **kmeň → 9a71a8a9** (H2, d1/forma1 74 → 85 %);
  - **→ dd918ec7** (H5, d1/forma0 89 → 94 %);
  - **→ 35f6d93e** (H6, d1/forma1 → ~90 %).
- **Hĺbka 1 zvládnutá:** skúška 543/542/559/562 zo 600. **Hĺbka 2 OTVORENÁ** 13.12 23:45.
- Hĺbka 2 na 35f6d93e: d2/forma1 ~70–76 %, d2/forma0 ~76 %. Vlastné reťaze d2 dávajú významné zisky (+28 až +62 zo 600), no kolá zastavovala:
  - stráž hĺbky 1 (hrubé straty 11 > 9) – opravené patchom 278;
  - batéria: selfwrite/chain −5 až −8 v 14 zo 16 kôl po patchi 276 – patch 279 dáva reťaze d2 len do tried d2 (overuje sa).
- Hĺbka 1 je pri strope (~93 %), ďalšie kolá na nej nič nepridali.
- Batéria mimo lámp je slabá (napr. arith/form 26 %, code 29–32 % = náhoda) – dôležité pre budúci výber oblastí.

## 5. Stav teraz
- 16.12 17:30 UTC beží **kolo 39 = H5-chyby na d2/forma0** (znovu otvorené vetou Tvorcu 16.12 18:16 „ano mozes…“). Potom kolo 40 = H6 na d2/forma0. Materiál existuje, kolo trvá ~70–80 min.
- Ostatné otázky na 35f6d93e sú zavreté. Po H5 a H6 bez úspechu bude znova STOP „katalóg“ a rozhodne Tvorca.
- Rozhodnuté do budúcnosti: po zvládnutí hĺbky 2 si jadro samo vyberá oblasť (logika, matematika, programovanie, jazyk; predpis `obnova:oblasti`). Mechanizmus sa postaví, keď sa hĺbka 2 priblíži k podmienke.
- Otvorené nápady (len so súhlasom Tvorcu): jadro samo navrhuje hypotézy do katalógu z vlastných vzorov chýb.

## 6. Prvé kroky v novom chate
1. Over pripojenie `Desktop\nova-bridge` a prečítaj `REZIM.txt` a `results\job-obnova-prehlad.log`.
2. Ak kolo 39/40 dobehlo, ohlás výsledok (3–5 riadkov) a zapíš ho do `claude/nova-vysledky-2026-12-12-obnova.md`.
3. Naplánuj kontrolu na odhadovaný koniec ďalšieho kola. V SETRIC nie častejšie.
