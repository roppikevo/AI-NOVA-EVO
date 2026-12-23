# Brána 170M (Tvorca 8.12.2026 21:45: „Jadro 170M sa netrénuje, pokiaľ neprejde všetkými testami a sondami.“)

Kmeň `evo/director/kept/NOVA8-170M-koniec-1415000.pt` sa nesmie trénovať (package_train – aj blok 240, long_train, train_line), kým `evo/director/brana-170m.json` nemá všetkých šesť skúšok „prešiel“. Strážca: patch 251 (commit 49c80e5). Riaditeľ 170M netrénuje (línia „grown“, držaná od 1.12).

| # | skúška | prešiel, ak | výsledok (8.12) |
|---|---|---|---|
| T1 | sudca – celá batéria schopností vs v61 | žiadna metrika významne horšia | **NEPREŠIEL** – 26 metrík významne horších, 0 lepších (napr. arith/new 0,885→0,635; code/new 0,91→0,235; ordering/form 0,935→0,25; logic-if/form 0,885→0,335) |
| T2 | kotvy | ani jedna o > 3 body horšia | **NEPREŠIEL** – deduction/think 0,956→0,81 (−14,6); recall/form 0,335→0,30 (−3,5) |
| T3 | text (anglické sady sudcu) | strata 170M ≤ v61 | nemerané (brána už neprešla) |
| T4 | hĺbka 0 – jadro samo, nová sada | ≥ 297/300 | **prešiel** – noc 2: 300/300 |
| T5 | hĺbka 1 – jadro samo vs v61, nová sada | nie horšie | nemerané |
| T6 | sonda overovača – nová sada d1/forma1 | ≥ 20 zmien, zisky > straty, p < 0,05; d0 bez straty | **prešiel** – noc 2: +31/−0 |

**Stav brány: zatvorená** (`allowed() = False`). 170M sa netrénuje.

Čo to znamená: 170M je na celej batérii sudcu výrazne horší ako v61 – v61 tieto schopnosti nadobudol mesiacmi tréningu na svojej línii, 170M ich nikdy necvičil (trénovaný od nuly, anglický text). Čo to neznamená: 170M nie je horší v úlohách, ktoré sme merali na lampách (hĺbka 0 300/300, s overovačom stabilne +28 až +37 na nových sadách).

Dôsledok (fakt, nie návrh): brána v tomto tvare 170M nepustí k tréningu, kým nedosiahne úroveň v61 na batérii sudcu – a tú bez tréningu dosiahnuť nemôže. O ďalšom postupe rozhoduje Tvorca.

*(Doplnok pri zverejnení: neskôr bránu nahradila história – patch 257 – a cyklus obnovy smel trénovať kópie 170M len s platným certifikátom S1–S47, pozri `evo/engine/brana_170m.py`.)*
