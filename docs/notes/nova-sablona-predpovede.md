# Šablóna predpovede (Tvorca 8.12.2026 17:32)

Predpoveď bude mať len tieto vety a žiadnu ďalšiu.

- **Otázka.** Jedna. Čo sa má rozhodnúť a čo sa z toho nezapína.
- **Sada.** Nové semienka, 300 úloh, mimo sady, na ktorej sa vzor našiel.
- **Zmena.** Jedna, vopred pomenovaná. Všetko ostatné je vypnuté.
- **Úspech.** Viac získaných ako stratených, jednostranne p < 0,05. Iný prah sa nedopĺňa po výsledku.
- **Kontrola.** Hĺbka 0 nestratí viac ako 3 body. Už prijaté úlohy sa nezmenia.
- **Nástroj.** Najprv aspoň 18 z 20 na uložených ukážkach. Ak nie, počty neplatia a beh sa neopakuje.
- **Koniec.** Jedno zlyhanie mechanizmus zavrie. Druhá sada a tretí beh nie sú.

## Platný režim (Tvorca 8.12.2026 21:19) – nahrádza zoznam zo 17:42
- **Skúšky a učenie bežia nonstop, kým Tvorca nepovie stop.** Na noc sa nečaká.
- **Skúšky:** cron každých 5 min spustí meranie (`noc-run.sh`: d1/forma1 300 + d0/forma1 300, semienka 20 000 000+, prienik s pamäťou slučky musí byť 0), **najskôr 15 min po dokončení** predchádzajúceho (šetrenie energie). Zastavenie len skúšok: súbor `evo/director/STOP_TESTY`.
- **Učenie:** riaditeľ beží (STOP odložený ako `STOP.pozastavene-20261208`, nič sa nemazalo); sudca rozhoduje o každom vyzývateľovi; skúšky čakajú, kým karta trénuje.
- **Hypotézy učiteľov** sa pýtajú len vzdialených modelov – lokálny učiteľ na kartu nejde (patch 250, commit 2f341d3).
- **Hlásenia Tvorcovi:** len výsledky skúšok alebo učenia (bez otázok); denné hlásenie 20:47 pri kľúčovej udalosti.
- **Stop:** slovo Tvorcu „stop“ → STOP (riaditeľ) + STOP_TESTY (skúšky).
- Platí ďalej: zavreté (medzera záveru, hĺbka 3, halucinácia čísla, patch 247) sa neotvárajú bez Tvorcu.
