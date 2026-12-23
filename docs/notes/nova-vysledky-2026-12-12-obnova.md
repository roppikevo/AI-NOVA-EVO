# Výsledok – cyklus obnovy jadra (12.–16.12.2026, kolá 1–38)

Tvorca 12.12: 21:09 „Chcem jadro, čo sa samo obnovuje a vylepšuje. Prejdeme na pôvodnú myšlienku.“, 21:14 „Otvaram trening 170m pre ciklus onovy“, 21:18 „Suhlasim“. Návrh: `nova-obnova-navrh-2026-12-12.md`.

## Zapečatené
- `obnova:pravidla`:
  - verzia 1 `985d988687622449` (21:18):
    - cieľ: aspoň 20 zmien, viac ziskov ako strát, p < 0,05;
    - d0: strata najviac 9 z 300;
    - batéria: žiadna metrika neklesne o 5 a viac bodov;
    - karta: len keď nebeží rotácia, jeden tréning naraz;
    - línia: kópie kmeňa 170M.
  - **verzia 2 `f5f556fb7262f964` (Tvorca 21:58 „Mozes tvoj navrh sa mi paci aplikuj.“):** batéria ako sudca. Metrika je horšia, len ak je významne horšia (párovo McNemar na tých istých úlohách, Holm cez všetky metriky, posun preferencie sa nepočíta – `abilities.compare`). Dôvod: pri ~30 metrikách po 200 úlohách by šum o 5 bodov zamietol takmer každú kópiu. Zmena prišla pred výsledkom prvého kola.
  - **verzia 3 `de4245b6f372cc77`** (Tvorca 22:28 a 22:29): v2 + potvrdenie na druhej novej sade.
- `obnova:ucenie` (`2308fb7a9282c21e`): úspech a kontrola v tvare, ktorý prijme história.
- Katalóg hypotéz H1–H4 (`obnova.KATALOG`, v odtlačku certifikátu): H1 opakovanie všetkých schopností, H2 lr 5e-5, H3 6 000 krokov, H4 hodnosť 8.

## Kolo 1 – H1-opakovanie na kmeni (pravidlá v1)
| čo | výsledok |
|---|---|
| hlavná trieda d1/forma1 (300 nových úloh) | kmeň 213 → kópia **257** (+57/−13, p ≈ 0) – prešla |
| kontrola d0/forma1 | 299 → **300** – prešla |
| batéria (v1: pokles o ≥ 5 bodov) | deduction/think −10,8; arith/form −7,5; deduction/form −5,5; chain/form −5,0; code/form −5,0 |
| **verdikt** | **zlyhanie** – otázka zavretá; základ ostáva kmeň |

## Kolo 2 – H2-lr (lr 5e-5) na kmeni, pravidlá v3 (batéria ako sudca + potvrdenie)
| čo | výsledok |
|---|---|
| hlavná trieda d1/forma1, 1. sada (300) | kmeň 223 → kópia **253** (+43/−13, p = 3,7e-05) |
| kontrola d0/forma1 | 299 → **300** |
| batéria | **žiadna metrika významne horšia** |
| **potvrdenie, 2. úplne nová sada** | 223 → **258** (+49/−14, p = 6e-06) – **POTVRDENÉ** |
| **verdikt** | **úspech – prvý nový základ cyklu `9a71a8a9`** (13.12 00:17 UTC) |

## Kolá 3–6 na 9a71a8a9 (trieda d1/forma0) – všetky zlyhanie
| kolo | hypotéza | d1/forma0 (300) | verdikt |
|---|---|---|---|
| 3 | H1 | +11/−12 (p = 0,66) | zlyhanie |
| 4 | H2 | +8/−5 (p = 0,29) | zlyhanie |
| 5 | H3 6 000 krokov | +12/−4 (p = 0,038), 16 zmien < 20 | zlyhanie (prah sa po výsledku nemení) |
| 6 | H4 hodnosť 8 | +9/−7 (p = 0,40) | zlyhanie |

Čítanie: vlastný materiál (overené reťaze + vlastné správne odpovede) na novom základe už nepridáva; všetky nastavenia dali malé, nevýznamné zmeny. **Prekážkou je materiál, nie nastavenie.** Cyklus zastal (STOP „katalóg“).

## Tvorca 13.12 08:02 „Zacni postupne vsetko.“
| patch | commit | čo |
|---|---|---|
| 266 | `3f83bc4` | **H5-chyby:** materiál z vlastných chýb slabej triedy – úlohy, ktoré základ sám nevyriešil a ktorým overovač opravil začiatok. Oproti H2 jedinou zmenou pridaný materiál. |
| 267 | `a41254a` | **Ďalšia trieda:** keď sa katalóg vyčerpá na slabine, cyklus prejde na ďalšiu triedu s vlastnými otázkami `obnova:<základ>:<hyp>:<hĺbka>f<forma>`. |
| 268 | `6cc373c` | **H6-vzor (bod 4 poslania):** jadro rieši 600 nových úloh; vyberie sa vlastnosť, pri ktorej chybuje významne častejšie (dolná Wilsonova hranica nad celkovou chybovosťou, ≥ 40 úloh); v generátore sa hľadajú nové úlohy s touto vlastnosťou; reťaz sa skladá zo štruktúry úlohy mimo jadra a prijme sa, len ak ju overovač uzná. Pôvod a licencia sa evidujú. |

**K bodu 4:** pre túto schopnosť je overiteľným a bezplatným zdrojom samotný generátor úloh so štruktúrou. Text z internetu by tu nemal ako dokázať merateľný prínos. Vyhľadávanie sa preto deje v priestore úloh podľa diagnostikovaného vzoru chýb.

## Kolo 7 – H5-chyby na 9a71a8a9, d1/forma0 → POTVRDENÉ, druhý základ `dd918ec7`
- Zber chýb (150 min, 24 450 nových úloh): jadro samo 20 388 (83,4 %); pri 1 771 (7,2 %) overovač opravil začiatok – materiál H5; 2 291 (9,4 %) bez opravy.
- 1. sada d1/forma0: 272 → **283** (+24/−13, p = 0,049); d0 300 → 299; batéria bez poklesu. Potvrdenie: 265 → **282** (+27/−10, p = 0,004).
- Učenie z vlastných opravených chýb posunulo d1/forma0 z ~89 % na ~94 % na dvoch nezávislých sadách. Rovnaké nastavenie bez materiálu chýb (kolo 4) dalo +8/−5 – zisk pripisujem materiálu chýb.

## Kolá 8–13 na dd918ec7 (d1/forma1)
| kolo | hypotéza | d1/forma1 (300) | verdikt |
|---|---|---|---|
| 8 | H1 | 270 → 273 (+6/−3) | zlyhanie |
| 9 | H2 | 261 → 271 (+14/−4, p = 0,015), 18 zmien < 20 | zlyhanie podľa pravidla |
| 10 | H3 | 260 → 265 (+9/−4) | zlyhanie |
| 11 | H4 | 275 → 274 (+4/−5) | zlyhanie |
| 12 | H5 | – | pád (CUDA OOM v starom procese) |
| 13 | H5 (opakovanie) | 263 → 277 (+27/−13, p = 0,019); **potvrdenie 275 → 281 (+16/−10, p = 0,16) – neoverené** | zlyhanie |

Kolo 13: bez potvrdenia by sa prijal výsledok, ktorý sa nezopakoval – presne prípad, kvôli ktorému Tvorca zaviedol potvrdenie.

## Tvorca 13.12 18:42 – poradie a väčšia sada
| patch | predpis | čo |
|---|---|---|
| 269 | `obnova:poradie` | Na novej triede poradie H5, H2, potom ostatné (H1, H3, H4, H6). |
| 270 | `obnova:sada` | Hlavná trieda na **600** nových úlohách (prvé meranie aj potvrdenie), prah bez zmeny; d0 ostáva 300. |

## INCIDENT 13.12 17:51 – test patchu 270 prepísal kola.jsonl
- Test zapisoval do `O.DIR`, fixture ho nepresmerovala. Denník kôl prišiel o 27 záznamov; verdikty, merania a zavreté otázky ostali v `historia/` a `stav.json`. Obnovené z logov, označené `"rekonstrukcia"`.
- Oprava (patch 271): fixtures presmerujú `O.DIR` a `O.STOP`; test 271 overí, že do skutočného adresára obnovy sa len pripisuje.

## Tvorca 13.12 19:31 – podmienené otvorenie hĺbky 2 (patch 272)
- „pokial sa jadro prepracuje mozeme otvorit hlbku 2“, voľba „Obe d1 triedy ≥ 90 %“. Skúška raz na základ: 2 nové sady po 600 v d1/forma1 a 2 v d1/forma0, všetky ≥ 90 %. Pri tréningu hĺbky 2 sa hĺbka 1 stráži.
- Skúška na dd918ec7: 525, 541, 545, 553 zo 600 – **nesplnená** (87,5 % na jednej sade).

## Tvorca 13.12 19:41 – jadro si samo vyberá oblasť (po zvládnutí hĺbky 2)
- Predpis `obnova:oblasti`: logika, matematika, programovanie, jazyk. Batéria dd918ec7 mimo lámp je na úrovni náhody: arith/form 26 %, code 29–32 %, recall 24–25 %.

## Patch 273 – jedno kolo na proces
- Po každom kole sa slučka nahradí novým procesom (`os.execv`) – čistá pamäť karty a aktuálny kód.

## Kolo 14 – H6-vzor na dd918ec7, d1/forma1 → POTVRDENÉ, tretí základ `35f6d93e`
- Vzor chýb, ktorý jadro samo našlo: úlohy s **3 pravidlami** chybovosť 16,2 % (pri celkovej 8,8 %). Generátor dodal 2 000 nových úloh s overenou reťazou.
- 1. sada: 269 → **281** (+16/−4, p = 0,006); potvrdenie: 269 → 281 (+16/−4, p = 0,006) – zhoda na dvoch nezávislých sadách (prienik 0, rôzne odtlačky) preverená.

## Skúška hĺbky 2 na 35f6d93e – SPLNENÁ, hĺbka 2 OTVORENÁ (13.12 23:45)
- d1/forma1: 543, 542; d1/forma0: 559, 562 zo 600.
- Diagnostika: d2/forma1 109/150 (73 %), d2/forma0 111/150 (74 %).

## Kolá 15–20 na 35f6d93e, d2/forma1
| kolo | hypotéza | d2/forma1 (600) | verdikt |
|---|---|---|---|
| 15 | H5 | 455 → 467 (+59/−47) | zlyhanie (materiál len 176 príkladov) |
| 16 | H2 | 444 → 416 (+34/−62) | zlyhanie – materiál bez reťazí d2 hĺbku 2 zhoršuje |
| 17 | H1 | 447 → 415; batéria compare/new −17,5 | zlyhanie |
| 18 | H3 | 438 → 437 | zlyhanie |
| 19 | H4 | 410 → 393 | zlyhanie |
| 20 | H6 (skladač d2, patch 274) | 423 → 461 (+91/−53, p = 0,001); **potvrdenie 455 → 453 – neoverené** | zlyhanie |

Rozptyl medzi sadami hĺbky 2 je veľký (ten istý základ 423 a 455 zo 600); potvrdenie zastavilo falošný pokrok.

## Patch 274, 275
- 274: skladač reťaze H6 cez viac pravidiel (najkratšia cesta k záveru, ktorému odporuje iné pozorovanie); overené 300/300 na d1 aj d2.
- 275: falošný STOP „katalóg vyčerpaný“ – neoverené potvrdenie už nezahodí diagnostiku nezmeneného základu; STOP až po aktuálnej diagnostike.

## Kolá 21–22 na 35f6d93e, d2/forma0
- 21 (H5): 445 → 463 (+69/−51, p = 0,06); stráž hĺbky 1 11 strát pri limite 9.
- 22 (H6, s vlastnými reťazami d2): vzory 4 pravidlá 36,8 %, 3 pravidlá 34,9 %; **459 → 515 (+90/−34, p < 0,0001)**, no stráž hĺbky 1 +7/−11 (hrubé straty 11 > 9) kolo zastavila. Pravidlo stráže (hrubé straty) navrhol Claude v patchi 272; verdikt platí, prah sa po výsledku nemení.

## Tvorca 14.12 14:06 „Ano“
| patch | čo |
|---|---|
| 276 | vlastné overené reťaze d2 raz na základ, do materiálu všetkých hypotéz |
| 277 | predpis `obnova:poradie-hlbka2`: na hĺbke 2 poradie H5, H6, H2, potom ostatné |

## Kolá 23–38 na 35f6d93e a STOP „katalóg vyčerpaný“ (15.12 19:50)
| kolo | trieda | hyp. | hlavná (zo 600) | zastavilo |
|---|---|---|---|---|
| 23 | d2/forma0 | H2 | 461 → 506 (+68/−23) | batéria: selfwrite/chain −7,2; compare/new −9,5 |
| 24 | d2/forma0 | H1 | 439 → 501 (+90/−28) | batéria: selfwrite/chain −8,0; compare/new −16,0 |
| 25 | d2/forma0 | H3 | 452 → 489 (+68/−31) | batéria: selfwrite/chain −6,8 |
| 26 | d2/forma0 | H4 | 462 → 490 (+60/−32) | batéria: selfwrite/chain −7,8; compare/new −13,0 |
| 27 | d1/forma0 | H5 | 566 → 557 | pravidlo (bez zisku) |
| 28 | d1/forma0 | H2 | 565 → 549 | batéria: selfwrite/chain −7,6 |
| 29 | d1/forma0 | H1 | 557 → 548 | batéria |
| 30 | d1/forma0 | H3 | 567 → 564 | batéria |
| 31 | d1/forma0 | H4 | 560 → 556 | batéria |
| 32 | d1/forma0 | H6 | 557 → 563 (+17/−11) | pravidlo (nevýznamné) |
| 33 | d1/forma1 | H5 | 562 → 556 | batéria |
| 34 | d1/forma1 | H2 | 557 → 557 | batéria |
| 35 | d1/forma1 | H1 | 560 → 556 | batéria |
| 36 | d1/forma1 | H3 | 551 → 552 | batéria |
| 37 | d1/forma1 | H4 | 547 → 555 (+18/−10) | batéria |
| 38 | d1/forma1 | H6 | 553 → 559 (+15/−9) | batéria |

- **Hĺbka 2 sa dá učiť:** všetky hypotézy po pridaní vlastných reťazí d2 dali na d2/forma0 významný zisk (+28 až +62 zo 600).
- **Prijatiu bránili:** stráž hĺbky 1 (hrubé straty) a pokles selfwrite/chain v batérii takmer v každom kole od patchu 276 (najpravdepodobnejšie preto, že reťaze d2 išli aj do tried hĺbky 1).

## Tvorca 16.12 18:16 „ano mozes. report mi daj iba po vykonani testu.“
| patch | predpis | čo |
|---|---|---|
| 278 | `obnova:straz-d1` | stráž hĺbky 1 ako batéria: kolo zastaví len významný pokles (jednostranný znamienkový test) |
| 279 | `obnova:material-d2` | vlastné reťaze hĺbky 2 len pri triedach hĺbky 2 |
| 280 | – | znovu otvorené `obnova:35f6d93e:H5-chyby:d2f0` a `…:H6-vzor:d2f0` vetou Tvorcu |

Pokračovanie: `nova-vysledky-2026-12-16-hlbka2.md` (kolo 39 – prvé prijatie na hĺbke 2).
