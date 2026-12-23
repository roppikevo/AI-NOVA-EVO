# NOVA-EVO – register nápadov (zatiaľ neimplementované)

## OTVORENÝ PROBLÉM: jadro nečíta vlastný záver (zapísané 8.12.2026, Tvorca 10:56)
- **Pozorovanie (job 2151, 16 úloh prijatých druhou voľbou čísla, nová sada d1):** v 12 zo 16 úloh jadro napísalo správnu reťaz so správnym záverom a pri výbere odpovede vybralo inú, nesprávnu dvojicu (reťaz správna 12/12, výber jadra 0/12). Vlastný výber jadra správny 2/16 pred, 4/16 po druhej voľbe; lampa (číta dvojicu z myslenia mimo jadra) správna 15/16 už pred.
- **Význam (Tvorca):** to je medzera. Žiadny ďalší mechanizmus okolo overovača ju neobíde, kým toto číslo nie je zmerané a vyriešené. Skóre jadra s overovačom nesú lampy, nie jadro.
- **Meranie 1 (job 2152):** d1 neplatné (nástroj 15/20). A 113, B 99, C 88 **neplatia**. Kontrola d0 (platná, bez rozhodnutia): A 85, B 213, C 2.
- **Oprava (job 2155, definícia A):** nástroj **17/20** → neplatné.
- **Uzáver merania (Tvorca 8.12 15:42):** meranie končí, tretí beh nebude, nová predpoveď sa v ten deň nepísala. Nástroj na d1 nevie prečítať rozpor napísaný vo vete. Medzera **otvorená – nepotvrdená, nevyvrátená**; platí k nej len kontrola d0 (85/298) a rozbor 16. Ani jedno nezapína mechanizmus. Overovač začiatku ostáva, ako bol.
- **Podmienky opätovného otvorenia:** nová, inak postavená predpoveď (s iným čítaním rozporu) a rozhodnutie Tvorcu.
- **Uzavreté v súvislosti:** druhá voľba čísla záveru (patch 247) – neprešla (+1/−0, p = 0,5), vypnutá.

## UZAVRETÉ: Halucinácia čísla v závere (otvorené 7.12.2026, uzavreté 8.12.2026)
- **Pôvodné pozorovanie (job 2143, neplatné meranie):** 4 z 28 – z vybranej podmnožiny (len úlohy so zlým číslom záveru), preto nadsadené.
- **Rozbor (job 2157, 8.12, uložené vlastné myslenia, predpoveď claude/nova-predpoved-halucinacia-cisla-2026-12-08.md):** d1 **3/300 = 1 %** (všetky v závere, všetky „(5)“ pri 4 pozorovaniach); d0 **0/300**. Predpoveď 2–10 % vyvrátená nadol.
- **Rozhodnutie podľa pravidla (< 2 %):** trieda je zriedkavá → **uzavreté**, nič sa nezapína.
- **Podmienky opätovného otvorenia:** ak sa na inej triede alebo po zmene kmeňa podiel dostane nad 5 %.

## Hĺbka 3 – useknutie stropom 80 (zapísané 8.12.2026; Tvorca 10:56: zatiaľ neotvárať)
- 93/150 (62 %) vlastných myslení d3 narazí na strop 80 bez „contradict“ → čiastočná príčina; všetkých 92 „točí sa“ v d3 je useknutie.
- 57/150 s „contradict“ overovač neprijal – iná príčina, nerozobraté.

## Kontrola s transformerom – rozhodnutia VOPRED (Tvorca 23.11 21:39; 24.11: test sa robí až pri 170M)
Zapísané pred akýmkoľvek tréningom, aby sa výsledok nevykladal pod tlakom (poučenie z pilota 210/212 a z 215). Platí aj pre test pri 170M: recept, metriku, cenu a hranice treba doplniť pred tréningom 170M, nie po ňom.

**Otázka:** je rekurentné jadro NOVA horšie než bežný transformer pri **rovnakom tréningu**? Podmienky: rovnaká veľkosť, rovnaký tokenizér, rovnaké dáta v rovnakom poradí, rovnaký počet tokenov, rovnaké vyhodnotenie. Model nad 100M parametrov potrebuje súhlas Tvorcu (ústava).

**Bez premýšľania u oboch.** Prenos 219 (200 úloh, v61) ukázal, že premýšľanie na necvičených druhoch škodí: logic-if 0,875 → 0,355, ordering 0,92 → 0,475 (p ≈ 0). Premýšľanie by teda bolo rušivý faktor. Ak bude treba, otestuje sa neskôr zvlášť.

**Spravodlivý východiskový bod (moja doplnená podmienka).** Šampión je výsledok mesiacov evolúcie, nie jedného tréningu. NOVA sa preto musí natrénovať od nuly rovnakým receptom, alebo sa použije jej najskorší kontrolný bod so známym počtom tokenov.

**Hlavná metrika (jedna, určená vopred):** priemerná presnosť priamych schopností sudcu (bez premýšľania), vzorky select aj replicate. Druhá metrika: strata textu na sadách sudcu. Párovo po úlohách, McNemar.

| výsledok (body hlavnej metriky) | výklad | návrh dôsledku (rozhoduje Tvorca) |
|---|---|---|
| NOVA ≥ transformer − 2 | architektúra nie je horšia | pokračovať |
| −7 < NOVA < −2 | mierne horšia, konkurencieschopná | pokračovať, ale zdôvodniť rekurenciu (cena behu, pevný stav) |
| NOVA ≤ transformer − 7 | výrazne horšia | prehodnotiť jadro: transformer alebo zúžiť projekt na sudcu a metodiku |

- **Rozpočet:** 1–2 dni karty v samostatnom okne. Potrebuje súhlas Tvorcu.

## „Premýšľanie škodí" – je to otázka škály alebo tréningu? (posudok 24.11)
- **Z histórie sa to zistiť nedá.** Modely 24M a 53M majú v tokenizéri značky premýšľania, ale premýšľanie sa nikdy necvičili. Cvičenie začalo až na 88M v55 (12.11, H-T1). Ich „premýšľanie\" by nemeralo nič porovnateľné.
- **Čo sa dá urobiť lacno (len meranie, bez tréningu):** prenos na verziách 88M v55 až v61, teda pri rastúcej dávke cvičenia premýšľania. Spolu s podielom useknutia (221). Výklad určený vopred:
  - škoda rastie s cvičením → naučený formát, problém tréningu; 170M to samo nevyrieši;
  - škoda je od v55 rovnaká → vzniká hneď pri zavedení formátu; riešenie je v procedúre (napr. cvičiť premýšľanie aj na iných druhoch);
  - škodu vysvetľuje useknutie → model na necvičených druhoch píše až po strop; riešenie je naučiť ho premýšľanie ukončiť.

## Useknutie premýšľania stropom (patch 221, potvrdené 24.11)
**Skutočná dĺžka postupu v tokenoch** (medián; podiel postupov dlhších ako 80):

| hĺbka | plný postup | krátky postup |
|---|---|---|
| 0 | 28 (0 %) | 29 (0 %) |
| 1 | 57 (0 %) | 37 (0 %) |
| 2 | 86 (61 %) | 45 (0 %) |
| 3 | **115 (100 %)** | 53 (0 %) |

- **Useknuté premýšľanie v pokusoch kurikula 21–22:** hĺbka 2 19–23 %, hĺbka 3 35–36 %. Varovanie sa zapísalo.
- **Návrh patchu 222:** kompaktný plný postup. Ostáva značka „podľa pravidla …, teda X\", ktorá odlišuje odvodený fakt od pozorovania (podľa 215 to chráni hĺbku 0). Vypadne len opakovaný text pravidla. Odhad hĺbky 3 je ~65 tokenov; pred nasadením sa zmeria (≤ 75). Strop sudcu sa nemení.

## Verifikácia atribúcie v pilotoch (Tvorca 22.11)
- **Prečo:** pilot 210/211 správne zistil problém (hĺbka 1 klesala), ale príčinu pripísal krátkemu postupu. Pokusy 4–6 s plným postupom ukázali, že príčinou bolo zloženie materiálu (čistá úroveň 0). Po 212 sa to stalo druhýkrát (hĺbka 0). Diagnostika 215 nakoniec ukázala, že pri zmesi je vinníkom krátky zápis hlbokých riadkov.
- **Nápad:** keď pilot zmení nastavenie A, lebo predpokladá, že A je príčina, a problém pretrváva, má automaticky:
  - zapísať, že atribúcia A sa nepotvrdila,
  - vrátiť A,
  - prejsť na overenie alternatívnej príčiny B.
- Ide o meta-učenie na úrovni riaditeľa, nie jadra.
- **Kedy:** keď bude viac pilotov.

## Pravidlo pomalého zabúdania a prekliatie víťaza (Tvorca 23.11)
- **Riziko v princípe:** porovnanie s **najlepším** šampiónom od 5.11 – maximum z mnohých meraní je nadsadené šumom.
- **deduction/think:** v57 0.962, v58 0.984, v59 0.986, v60 0.976, **v61 0.956**.

## Návrh na úpravu sudcu (externý posudok, Tvorca 23.11 17:35)
Diagnóza posudku: sudca je „nerovnomerne slepý\". 200 úloh s Holmom cez 30 metrík nevidí ani 5 bodov, deduction/think (500 úloh, maximum, bez replikácie) blokuje šum a text zatvára prah 0,3 %.

Šesť bodov:
1. drift voči mediánu a povinná replikácia;
2. väčšia sila testu (čeľade, log-prob v tieni, dohranie na hrane, confirm ako nulový pokus);
3. text: podlaha 0,10, bootstrap trezoru a jednorazový pečatný trezor;
4. skúšobná lehota aj pre schopnosti a posun semienok;
5. pasce ako rovnocennosť;
6. čísla pod pečať.

Drobnosti: parafrázy Tvorcu, interval pre skúšku kódu, kotva po sadách.

### Overenie na dátach (23.11, bez zmeny sudcu)
| otázka | výsledok |
|---|---|
| polšírka 95 % intervalu zisku textu (190 pokusov) | medián **0,007 %** (0,002–0,12) → prah 0,3 % je ~40× šum merania |
| pokusy so ziskom 0–0,3 % | 124, z toho 121 s intervalom celým pod nulou |
| zisk 0,1–0,3 % a interval pod nulou | 23 |
| trezor > 0 | 131 zo 190 |
| skúška kódu | 79 úloh (strata 2 = 2,5 %) |
| pasce: logic-if/form „no\" | 133; deduction/new 66 |

### Pripomienky
- Interval bootstrapu meria len šum na pevných sadách. Nezachytí rozptyl medzi tréningami ani výber z tisícov pokusov. Podlaha 0,10 má zmysel len spolu s jednorazovým pečatným trezorom (Tvorca súhlasí: neskôr, spolu).
- Odtlačok celých súborov do pečate nefunguje, lebo súbory sa menia skoro denne. Lepšie: čísla do JSON a malý samostatný modul pravidiel.
- Pasce ako rovnocennosť nejdú ani pri 60 pasciach (polšírka ~8 bodov). Tvorca: pasce nemeniť.
- Posun semienok po vydaní: bloky majú rôznu obtiažnosť, preto až s kalibráciou.

## Patch 218 – tieň pomalého zabúdania (Tvorca 23.11 17:44: „priprav len tieň\")
- Rozhoduje naďalej drift voči maximu.
- Tieň sa zapisuje do `evo/director/shadow_drift.jsonl` až po verdikte živého pokusu, pred zahodením vyzývateľa. Ak tieň zlyhá, riaditeľ beží ďalej.
- Pre každú metriku okrem písania sa zapisuje:
  - **maximum:** šampión, presnosť, p a či je metrika vo worse;
  - **medián:** jedna tabuľa na verziu (prvá s metrikou od 5.11 09:30), pri párnom počte priemer dvoch prostredných a test voči obom;
  - **p voči mediánu** s vlastným Holmom, len kde vyzývateľ viac stratil;
  - **príznak:** významne horšie voči mediánu a zároveň pod súčasným šampiónom;
  - **replicate** len pre príznaky (Holm len cez ne), meranie mimo histórie tabúľ; mediánové tabule sa zmerajú raz a uložia;
  - **tretí stĺpec:** významne horšie než súčasný šampión.
- Do tieňa nepatrí prah 0,3 %, trezor, pečať, nové semienka ani pasce.

### Tieň na starých 82 vyzývateľoch v61 (len vzorka select – replicate nemožný)
| | vyzývateľov |
|---|---|
| dnešné pravidlo (maximum) označí | **42** (deduction/think 40, chain-think 2) |
| medián (jedna tabuľa na verziu) označí | **2** (chain-think) |
| významne horšie než samotná v61 | 20 (conflict/think 14, deduction/think 3, chain-think 3) |
| medián aj horšie ako v61 | 2 |

Pozor: medzi verziami od 5.11 je aj v56 s deduction/think 0,584 (pred tréningom premýšľania). Pri 6 verziách sú preto prostredné v57 (0,962) a v60 (0,976).
