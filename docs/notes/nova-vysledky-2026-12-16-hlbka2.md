# Výsledky cyklu obnovy od 16.12.2026 – pokračovanie dokumentu `nova-vysledky-2026-12-12-obnova.md`

(Nový dokument kvôli šetriču: dlhý dokument sa už neprepisuje celý.)

## Kolo 39 – H5-chyby na 35f6d93e, d2/forma0 (znovu otvorené vetou Tvorcu 16.12), štart 17:30 UTC – ÚSPECH a POTVRDENÉ → štvrtý nový základ `cb5d914b`
- 18:54 prvé meranie: d2/forma0 440 → **488** zo 600 (+83/−35, p ≈ 6e-06); d0 300 → 299 (+0/−1); stráž hĺbky 1 +3/−8 (podľa `obnova:straz-d1` nevýznamné); batéria bez významného poklesu.
- 19:04 potvrdenie na druhej novej sade: 442 → **490** (+79/−31, p ≈ 3e-06); d0 300 → 299. **Nový základ cb5d914b** – prvé prijatie na hĺbke 2 (d2/forma0 ~73,5 % → ~81,5 %).
- Pri kolách 21 a 22 rovnaký druh zisku zastavila stará stráž (hrubé straty). Rozhodnutie Tvorcu zo 16.12 (stráž ako batéria, patch 278) a reťaze d2 len pri triedach d2 (patch 279) tentoraz zisk prepustili.
- Reťaz základov: kmeň → 9a71a8a9 → dd918ec7 → 35f6d93e → **cb5d914b**.

## Kolo 40 – H5-chyby na cb5d914b, d2/forma1, štart 16.12 19:11 UTC – ÚSPECH a POTVRDENÉ → piaty nový základ `2de2abc8`
- 17.12 00:32 prvé meranie 507 → 524 zo 600 (+42/−25); stráž hĺbky 1 +7/−7.
- 00:42 potvrdenie 495 → 514 (+50/−31). Reťaz: kmeň → 9a71a8a9 → dd918ec7 → 35f6d93e → cb5d914b → **2de2abc8**.

## Kolo 41 – H5-chyby na 2de2abc8 – zlyhanie (17.12 05:57)
- hlavná 491 → 485 (+26/−32); stráž hĺbky 1 +10/−7.

## Kolo 42 – H6-vzor na 2de2abc8, d2/forma0 – zlyhanie (17.12 ~07:25)
- vzor chýb „pravidla=4“ (chybovosť 25 %); hlavná 481 → 490 (+27/−18, p = 0,116) – pravidlo nesplnené; d0 299 → 299.

## Qwen4 a patch 281 (Tvorca 17.12 07:43–08:0x)
- Tvorca 07:43 „Mozes zahrnut do ucenia aj qwen4“, 07:52 „Navrhujem zasobaren a vyhradit mu pamet aj kartu. Navrhujem 50 hypotez. A tie sa dostanu do ucenia. Treba zapojit aj logiku matematiku aprogramovanie.“ Voľby: 20 logika / 15 mat. / 15 prog.; matematika a programovanie s rovnakým sudcom ako logika; hypotézy Qwen4 hneď po zásobárni, pred H1–H4 (H5, H6 ostávajú prvé).
- Súbory Qwen4 (SC117 UD-Q3_K_XL, 2 časti, 30,9 GB) sú v poriadku – „zlý súčet“ zo 16.12 bola chyba očakávaného súčtu v sťahovacom skripte (Hugging Face uvádza súčet zhodný so súborom).
- **Patch 281 nasadený 07:31 UTC** (commit `70002aa`): triedy mat/forma1, mat/forma0, prog/forma1, prog/forma0 (`evo/engine/oblasti.py`, anglické úlohy, overovač počíta zo zadania), hypotézy učiteľa zo zásobárne platia len so zapečateným odtlačkom (`obnova:katalog-qwen4`), pomoc učiteľa sa zapisuje oddelene (`material_ucitela`). Prvý pokus (job 2336) sa vrátil na teste S33, opravené. 943 testov, certifikát S1–S43, kód `7f282ebf0a9dd753`. Predpisy `obnova:oblasti-mat-prog`, `obnova:qwen4-rozdelenie`, `obnova:poradie-qwen4`; otázka `obnova:oblasti-mat-prog` otvorená.
- Diagnostika 2de2abc8 (40 úloh na typ a formu, náhoda 25 %): matematika výraz 10/3, postupnosť 7/6, rovnica 4/7, zvyšok 14/17; programovanie 7–15 zo 40 na všetkých typoch (približne na úrovni náhody). Logika d2 252/300 (pravidlá=4 58/84, zmeny=2 43/57, začiatok off 46/62).
- **Prekážka:** llama.cpp na serveri (`d30500b`) nepozná architektúru `qwen4exp` (chyba „unknown pre-tokenizer type: qwen4“). Tvorca 17.12 14:02 „Ano“ → samostatná llama.cpp `9bc3a15` v `~/llama.cpp-q4` (router nezmenený). Prvé spustenie 17.12 13:11 UTC zlyhalo na ceste ku knižnici (`libllama-server-impl.so`), opravené až 18.12 07:09 (LD_LIBRARY_PATH) – karta ~18 h nevyužitá.
- **Zásobáreň 18.12 07:10–14:27 UTC:** Qwen4 na karte (n-cpu-moe 34, 6 GB, ~20 tok/s). 50 hypotéz (20/15/15) podľa diagnostiky; 19 024 overených riešení (8 269 jedinečných). Slabé: Q4-P03 56, Q4-P08 71, Q4-P10 126 (chyby medzivýpočtov). Kontrola (job 2350): 40 náhodných riešení na hypotézu mat/prog znova overených, 0 chýb. **Zapečatené** `obnova:katalog-qwen4` (odtlačok `3169b225e8d66640`), STOP_OBNOVA odstránený 15:05 UTC.
- Nová diagnostika 2de2abc8 (150 na triedu): d1 136/140, d2 128/127, **mat 27/30, prog 29/37** (náhoda ~37).

## Kolo 43 – Q4-M01 na 2de2abc8, mat/forma1 (prvé kolo s hypotézou Qwen4) – zlyhanie (18.12 16:42)
- hlavná 134 → 124 zo 600 (+79/−89, p = 0,80); d0 300 → 300; batéria horšie: skills/arith/new −17 bodov, skills/flaw/form −7,5.
- Jadro je na matematike pri náhode, preto veľa zmien oboma smermi; materiál učiteľa (dlhšie vety „Following order of operations…“) zhoršil jednoduché počítanie v batérii.

## Kolo 44 – Q4-M02 na 2de2abc8, mat/forma1 – zlyhanie (18.12 18:02)
- hlavná 133 → **100** zo 600 (+60/−93, p = 0,997 – kópia horšia); d0 299 → 300; batéria horšie: skills/sequence/new −17 bodov.
- Druhé kolo za sebou, kde materiál Qwen4 na matematike zhoršil matematiku v batérii (43: arith/new −17, 44: sequence/new −17). Návrh príčiny a možností poslaný Tvorcovi (nič nezmenené).

## Kolo 45 – Q4-M03 na 2de2abc8, mat/forma1 – zlyhanie (18.12 19:21)
- hlavná 116 → 111 zo 600 (+61/−66, p = 0,70); d0 300 → 300; batéria horšie: skills/deduction/form −7,5.
- Kolo 46 = Q4-M04 na mat/forma1, štart 19:21. Tvorca na návrh A/B/C zatiaľ neodpovedal.

## Kolo 46 – Q4-M04 na 2de2abc8, mat/forma1 – zlyhanie (18.12 20:40)
- hlavná 131 → 127 zo 600 (+85/−89, p = 0,65); d0 300 → 300; batéria horšie: skills/arith/new −13,5 (tretí pokles matematiky v batérii zo štyroch kôl).
- Kolo 47 = Q4-M05 na mat/forma1, štart 20:40. Čaká sa na rozhodnutie Tvorcu o presune logiky Qwen4 dopredu a o rebríku náročnosti.

## Kolo 47 – Q4-M05 na 2de2abc8, mat/forma1 – zlyhanie (18.12 ~22:00)
- hlavná 118 → 115 (+81/−84, p = 0,62); batéria horšie 3 metriky (arith/new −19 a ďalšie).

## Rozhodnutie Tvorcu 18.12 22:20 „suhlasim“ + patch 282
- Job 2362 (22:00 UTC): oblasti mat/prog dočasne zavreté, predpis `obnova:poradie-qwen4-logika`; ďalšia úloha Q4-L01 na d2/forma0.
- **Patch 282 nasadený 22:13 UTC** (commit `a03278e`): rebrík náročnosti mat/prog (stupne 1–4; stupeň 4 = úlohy patchu 281 a hypotézy Qwen4 M/P), skúška stupňa (obe formy, 2 nové sady po 600, každá ≥ 90 % – ako hĺbka 2, raz na základ a stupeň), H7 = krátke reťaze zo skladača („4 * 5 = 20; 3 + 20 = 23“), triedy s otvorenou hypotézou učiteľa prvé. 959 testov, certifikát S1–S44, kód `47523c3f4a4f7a11`. Predpis `obnova:rebrik`, oblasti znovu otvorené.
- Skúška mat1 na 2de2abc8: **nesplnená** – 156, 128 (forma 1), 167, 141 (forma 0) zo 600 (~25 %). Jadro s vlastným myslením je aj na jednej operácii pri náhode (batéria bez myslenia arith/new ~62 %) – myslenie jadra na číslach je zatiaľ nezmysel; H7 má naučiť krátke výpočty v myslení.

- Skúška prog1 na 2de2abc8: **nesplnená** – 147, 153, 158, 162 zo 600 (~25 %).

## Kolo 48 – H5-chyby na 2de2abc8, d2/forma1 – zlyhanie (19.12 02:53)
- Zber chýb narazil na limit 150 min (658 riadkov). hlavná 481 → 493 zo 600 (+44/−32, p = 0,10); d0 299 → 299; stráž d1 +9/−4; batéria bez poklesu.
- Kolo 49 = H6-vzor na d2/forma1 (vzor „pravidla=4“, chybovosť 39 %), štart 02:53; potom Q4-L01.

## Kolo 49 – H6-vzor na 2de2abc8, d2/forma1 – zlyhanie (19.12 04:26)
- hlavná 506 → 503 zo 600 (+19/−22, p = 0,73); d0 300 → 300; stráž d1 +1/−6 (nevýznamné); batéria bez poklesu.
- Kolo 50 = **Q4-L01** na d2/forma1 (prvá hypotéza Qwen4 na logike, 400 overených riešení učiteľa), štart 04:26.

## Kolo 50 – Q4-L01 na 2de2abc8, d2/forma1 – zlyhanie (19.12 05:52)
- hlavná 487 → 488 zo 600 (+24/−23, p = 0,5); d0 299 → 299; stráž d1 +3/−4; batéria bez poklesu. Materiál učiteľa na logike nič nepokazil, ale ani nepohol.
- Kolo 51 = Q4-L02 na d2/forma1 (300 riešení), štart 05:52.

## Kolo 51 – Q4-L02 na 2de2abc8, d2/forma1 – zlyhanie (19.12 06:49)
- hlavná 503 → 499 zo 600 (+10/−14, p = 0,85); d0 300 → 300. Kolo 52 = Q4-L03 (500 riešení), štart 06:49.

## Kolá 52–53 – Q4-L03 – PÁD (OOM), cyklus v stave „chyba“ (19.12 08:20)
- Príčina: starý riaditeľ 88M (`evo.engine.director`, beží od 8.12) berie kartu podľa obsadenej pamäte, zámok karty cyklu (`/tmp/nova-karta.lock`) nekontroloval. V medzere po tréningu kola 52 (07:50) spustil vlastný tréning (pokus 1323, 4–4,7 GB) → meranie kola 52 a opakovaný tréning v kole 53 spadli na CUDA OOM → po druhom páde cyklus stojí („spadlo druhýkrát“).
- **Patch 283 v kóde** (commit `f3a3062`, 961 testov, certifikát platí): riaditeľ nevezme kartu, kým zámok drží cyklus obnovy alebo rotácia.

## INCIDENT 19.12 11:33 UTC – zmazané základy obnovy pri reštarte riaditeľa
- Tvorca 12:31 „Suhlasim“ na reštart riaditeľa (aby načítal patch 283). Reštart cez STOP + `director-run.sh` (job 2383) – riaditeľ pri štarte volá `recover()`, ktorá **zmaže všetky `*.pt` v `evo/director/challengers`** (považuje ich za svoje prerušené pokusy). Cyklus obnovy si tam ukladal prijaté základy → zmazané všetky: 9a71a8a9, dd918ec7, 35f6d93e, cb5d914b, 2de2abc8 aj neprijaté kópie. Riaditeľ bežal od 8.12, takže sa to doteraz nestalo. Túto funkciu som pred reštartom neskontroloval – moja chyba.
- Kmeň `evo/director/kept/NOVA8-170M-koniec-1415000.pt` je v poriadku. Záloha full-20261212-1550 je staršia ako prvý prijatý základ (13.12 00:11).
- Hneď po zistení (11:51): `evo/director/STOP` (riaditeľ nezapisuje na disk – ochrana voľných blokov pre prípadné obnovenie); cyklus obnovy stojí v stave „chyba“. Sudo bez hesla nie je, `debugfs` je k dispozícii (vyžaduje root).
- Materiály na pretrénovanie celej reťaze (rovnaké recepty, seed 1) sú na disku: kmeň (self_chains_170m_accepted + obnova-kmen-opakovanie), 9a71a8a9 (retaze, chyby-d1f0, opakovanie), dd918ec7 (retaze, vzor-d1f1, opakovanie), 35f6d93e (retaze, retaze-d2, chyby-d2f0), cb5d914b (retaze, retaze-d2, chyby-d2f1).
- Čaká na rozhodnutie Tvorcu: A) pretrénovať reťaz (najprv oprava: základy mimo `challengers`, `recover()` maže len `attempt-*`), B) pokus o obnovenie zmazaných súborov s rootom, C) začať obnovu od kmeňa.
- Tvorca 13:50 „Chod postupne a podla vysledku.“ → cesta A.
  - **Patch 284** (`f8e7a4d`): `recover()` riaditeľa nemaže súbory `NOVA8-170M-obnova-*` (základy ostávajú na pôvodných cestách, aby ID základov a otázky sedeli s históriou).
  - **Patch 284b** (`2512b23`): zámok karty kontroluje len skutočný svet riaditeľa (oprava testov patchu 283).
  - Tvorca 13:54 „Malo by sa automaticky vsetko tocit ked nema nove hypotezy tak stare a nevyriesene. Nechcem aby sa zastavoval. Hlavne logika a programovanie.“ → **Patch 285** (`d088bd4`, 972 testov, certifikát S1–S45 `02c61b144db45f50`): po vyčerpaní katalógu návrat k nevyriešeným hypotézam (nové sady, rovnaké pravidlá aj potvrdenie, najprv najbližšie, nie zavreté Tvorcom), technická chyba po 2. páde kolo preskočí (neplatné), poradie oblastí logika → programovanie → matematika; predpisy `obnova:navrat`, `obnova:priorita-oblasti`.
  - Prvý pokus o rekonštrukciu (13:03) zastavila brána 170M – certifikát bol práve neplatný počas nasadzovania; znova spustená 13:13 UTC (`~/nova-agent/rekonstrukcia/beh.py`, log `job-2390-rekonstrukcia-beh.log`): 5 krokov, každý tréning + overenie proti predchodcovi (600 + d0 300, pravidlo prijatia).

### Výsledok rekonštrukcie (19.12 13:13–18:51 UTC)
| krok | trieda | predchodca → kópia (zo 600) | zisky/straty | p | d0 | výsledok |
|---|---|---|---|---|---|---|
| 9a71a8a9 | d1/forma1 | 443 → 521 | +99/−21 | < 1e-6 | 299 → 299 | overený |
| dd918ec7 | d1/forma0 | 525 → 550 | +55/−30 | 0,004 | 300 → 300 | overený |
| 35f6d93e | d1/forma1 | 546 → 560 | +27/−13 | 0,019 | 299 → 300 | overený |
| cb5d914b | d2/forma0 | 472 → 508 | +72/−36 | 0,0003 | 300 → 299 | overený |
| 2de2abc8 | d2/forma1 | 484 → 497 | +46/−33 | 0,088 | 300 → 300 | **neoverený** |
- Podľa výsledku: základ = posledný overený **cb5d914b** (job 2397, 19:2x UTC); pretrénovaná kópia 2de2abc8 ostáva na disku, nepoužíva sa. Riaditeľ znova spustený s patchmi 283/284/284b – súbory `NOVA8-170M-obnova-*` po jeho štarte ostali (patch 284 funguje).
- Prvé kolá na cb5d914b (19.12 19:4x–20:2x): tréningy H5 d2/forma1 (2×) a H6 d2/forma1 (1×) padli na CUDA OOM – nový proces riaditeľa držal ~4 GB karty aj v nečinnosti (gpu_busy/waiting). Patch 285 zafungoval: H5 d2/forma1 preskočené ako neplatné, cyklus išiel ďalej. 20:59 UTC riaditeľ zastavený (STOP, vratné) – karta voľná pre obnovu, H6 d2/forma1 (kolo 58) trénuje ďalej.
- Tvorca 19.12 22:30 SEČ: „pre nas je priorita 170m“ → riaditeľ 88M zostáva zastavený (STOP s jeho vetou, job 2401). Karta patrí len obnove 170M.

## Kolo 58 – H6-vzor na cb5d914b, d2/forma1 – ÚSPECH a POTVRDENÉ → nový základ `ff8b123d` (19.12 22:02 UTC)
- hlavná 480 → **502** zo 600 (+43/−21, p = 0,004); d0 300 → 300; stráž d1 276 → 275 (+2/−3); batéria bez poklesu; lampa 20/0. Kópia `NOVA8-170M-obnova-cb5d914b-H6-vzor-e1471690a0405541.pt`.
- 22:02 potvrdenie na druhej sade: 483 → **498** (+43/−28, p = 0,048); d0 300 → 300. **POTVRDENÉ → nový základ `ff8b123d`**. Reťaz: kmeň → 9a71a8a9 → dd918ec7 → 35f6d93e → cb5d914b → **ff8b123d** (náhrada za stratený 2de2abc8, tá istá trieda d2/forma1).
- 22:13 skúška mat1 na ff8b123d: nesplnená (136, 153, 136, 145 zo 600 – stále pri náhode).

## Kolá 59–70 na ff8b123d (20.12) – hypotézy Qwen4 na logike d2/forma0, všetky zlyhanie
- Q4-L04 … Q4-L10: hlavná bez významnej zmeny (napr. L06 485→496 +26/−15, L09 494→494 +21/−21, L10 487→487 +20/−20 a stráž d1 −10 nad limit). d0 bez straty.

## Kolo 71 – Q4-L11 na ff8b123d, d2/forma0 – ÚSPECH prvého merania (20.12 19:47 UTC)
- hlavná 483 → **497** zo 600 (+22/−8); stráž d1 +1/−3. Prvý úspech hypotézy Qwen4 (po L01–L10 bez účinku).
- 19:58 potvrdenie: 494 → 495 (+14/−13) – **neoverené**, základ ostáva ff8b123d.

## Patch 286 – H8 učenie s odmenou (Tvorca 20.12 20:57 + 21:00), nasadený 20:35 UTC
- Tvorca 20:57 „mozno bolo by dobre dat jadru nejake odmenovanie. ked sa mu nieco podari aby mal aj odmenu skor si bude vedome svojho posunu.“, 21:00 „sprav to odmenovanie a ked bude krivka na hranici nahody tak podla toho dostane hodnotu.“ + súhlas s meraním krivky a sondou na čísla.
- Commit `453cf47`, 985 testov, certifikát S1–S46 (kód `a07f4daf52878678`), predpis `obnova:odmena` (`bfaceb5c357ba0a9`).
- `evo/learning/odmena.py`: jadro napíše na úlohu 8 vlastných pokusov myslenia (prvý chamtivo ako pri meraní), to isté meranie ako v cykle ich ohodnotí **voči náhode** c = 1/počet možností: správne z vlastného myslenia (lampy) 1, správny tip bez lámp 0, zle −c/(1−c) → pri hádaní je očakávaná odmena 0. Učí sa výhoda v skupine (lepšie pokusy posilní, horšie oslabí); kotva proti zabúdaniu = vlastné reťaze + opakovanie + text. Balíky hodnosti 16, lr 5e-5, 400 krokov × 8 úloh alebo 75 min; zapisuje krivku odmeny (`<kópia>.odmena.json`).
- H8 ide na každej triede prvá (zmena „postup“), pravidlá prijatia, potvrdenie a stráž bez zmeny. Skúška trénera na procesore (2 kroky, aj vetva gradientu) prešla.

### Meranie 286 – výsledok (ff8b123d, 20.12 21:20 UTC, CPU)
- Podľa hĺbky: d0 300/300 (100 %), d1 277/300 (92,3 %), d2 490/600 (81,7 %), d3 175/300 (58,3 %) – plynulý pokles, nie zlom.
- Podľa počtu pravidiel (všetky hĺbky): 0–1 pravidlo 100 %, 2 → 97,4 %, 3 → 80,1 %, 4 → 64,4 %, 5 → 42,2 %. V hĺbke 2: 2 pravidlá 205/206, 3 → 79 %, 4 → 66,7 %. Začiatok a počet pozorovaní takmer bez vplyvu. **Slabina = výber správneho pravidla medzi rušivými pravidlami**, každé pravidlo navyše −15 až −20 bodov.
- Čísla: tokenizér 0–100 jeden token, 3–4 ciferné čísla delí nepravidelne („4|87“, „12|3“, „48|21“). Bez myslenia: zopakovanie 3–4 ciferného 97 %, dvojciferného 57 %, väčšie z dvoch 62 % (náhoda 50), nasledujúce číslo 0 % (systematicky zle), a+b jednociferné 18 % (pod náhodou). mat1 forma 0 bez myslenia 49 %, s myslením 19 % – myslenie jadra na číslach je šablóna logiky („every kelin is a kopin…“), pri programoch sa zacyklí. Jadro nevie počítať a jeho myslenie má jediný naučený tvar.

### Kolo 73 – H8 na ff8b123d d2/forma0: pád na CUDA OOM (21:34) → patch 286b
- 3600 úloh pripravených; tréning spadol pri výbere možnosti (64 kontextov naraz – logity cez celý slovník). Patch 286b (`264406e`, 986 testov, certifikát platí): hodnotenie po 8 ako lampy, spätný prechod po 8.

## Kolo 74 – H8-odmena na ff8b123d, d2/forma0 – ÚSPECH a POTVRDENÉ → nový základ `633aef01` (20.12 23:25 UTC)
- Tréning 21:50–22:47 (400 krokov × 8 úloh × 8 pokusov, 57 min). Krivka odmeny (0 = náhoda, max 1): kroky 1–25 +0,766 (chamtivo z myslenia 82 %) → 226–250 +0,865 (91 %) → 376–400 +0,838 (88 %). Skupín so signálom 16–30 % (väčšina úloh mala všetkých 8 pokusov rovnako).
- Prvé meranie: hlavná 497 → **545** zo 600 (+59/−11, p < 1e-6); d0 300 → 300; stráž d1 283 → 279 (+8/−12, p = 0,25, nevýznamné); batéria bez poklesu.
- Potvrdenie na druhej sade: 479 → **552** (+81/−8, p < 1e-6); d0 299 → 300. **Nový základ 633aef01** – d2/forma0 z ~81 % na ~91 %. Najväčší zisk jedného kola v celom cykle obnovy a prvý skok cez 90 % na hĺbke 2.
- Reťaz: kmeň → 9a71a8a9 → dd918ec7 → 35f6d93e → cb5d914b → ff8b123d → **633aef01**.

## Kolo 75 – H8-odmena na 633aef01, d2/forma1 – zlyhanie (21.12 02:35 UTC)
- Krivka odmeny +0,839 → +0,883 (chamtivo z myslenia 88,5 % → 92,5 %).
- hlavná 545 → 545 zo 600 (+6/−6); stráž d1 +1/−4. Základ 633aef01 má aj d2/forma1 už ~91 % (zisk z kola 74 sa preniesol aj na druhú formu).

## Kolo 76 – H5-chyby na 633aef01, d2/forma1 – zlyhanie (21.12 06:31 UTC)
- Zber chýb 02:35–05:05 (812 riadkov, pri ~91 % je chýb málo). hlavná 546 → 540 (+25/−31, p = 0,83); stráž d1 +11/−9.

## Kolo 77 – H6-vzor na 633aef01, d2/forma1 – zlyhanie (21.12 08:03 UTC)
- Vzor chýb „pravidla=4“ už len 16,9 % (predtým 35,7 %), celková chybovosť 9,2 %. hlavná 529 → 521 (+12/−20, p = 0,94); stráž d1 +7/−1.

## Patch 287 – hĺbka 3 v cykle (Tvorca 21.12 09:19), nasadený 08:32 UTC
- Tvorca zvolil „Hĺbka 3 do cyklu“ („Pridať ju ako triedu s rovnakým sudcom a pravidlami a odmenu H8 na nej spustiť ako prvú.“).
- Commit `be9bc4b`, 992 testov, certifikát S1–S47 (kód `78968f782a3482db`), predpis `obnova:hlbka3` (`3b54b5e416b82cff`), otázka `obnova:hlbka-3` otvorená jeho vetou.
- Triedy d3/forma1 a d3/forma0; rovnaký sudca (hlavná sada 600, p < alfa, d0 300, batéria, potvrdenie); stráž hĺbky 2 tej istej formy (300, významný pokles); vlastné reťaze hĺbky 3; trieda hĺbky 3 s otvorenou H8 ide pred ostatné.

## Kolá 78–104 (21.12 08:03 – 23.12 11:58 UTC)
- Q4-L01 na 633aef01 d2/forma1: zlyhanie, 541 → 536 (+10/−15).
- **H8 na 633aef01, d3/forma0 – POTVRDENÉ → základ `ece9553e`** (21.12 13:48): 433 → 518 (+107/−22); potvrdenie 412 → 521 (+131/−22); d0 300 → 300; stráž d2 274 → 275. Krivka odmeny +0,357 → +0,777.
- **H8 na ece9553e, d3/forma1 – POTVRDENÉ → základ `bb2a40e5`** (21.12 18:56): 523 → 533 (+19/−9, p = 0,044); potvrdenie 527 → 548 (+32/−11, p = 0,001); stráž d2 269 → 275.
- Na bb2a40e5 24 kôl za sebou bez prijatia: H8 d3/forma0 541 → 546, H8 d3/forma1 522 → 521, H8 d2/forma0 538 → 545 (+10/−3, p = 0,046, pravidlo nesplnené), H5 a H6 d2/forma0, Q4-L01 až L19 d2/forma0. Z 19 kôl Qwen4 skončilo 17 nižšie ako základ (napr. L13 547 → 517, L18 545 → 519).
- Diagnostika bb2a40e5 (zo 150): d1 128/132, d2 133/131, d3 136/134 (forma 1 / forma 0).
- **Zistenie 1 – hĺbka 1 klesla:** d1/forma0 má na bb2a40e5 v strážnych sadách priemerne ~263/300 (~88 %, 21 sád), na ff8b123d mala 283/300 (jedna sada). Patch 287 stráži pri kolách na d3 len d2, d1 nie – medzera v návrhu patchu 287.
- **Zistenie 2 – úlohy sa minuli:** mat1 (obe formy) a prog1/forma1 už nemajú žiadnu nepoužitú úlohu (diagnostika 0/0). Stupeň 1 sa tam nedá merať ani trénovať, kým sa nerozšíri rozsah úloh.

## UZAVRETIE PROJEKTU (Tvorca 23.12.2026 14:08 „Dokonci co je rozrobene aby sme mali uzavretie projektu. Sprav zaverecnu spravu a uverejni to na github.“)
- Kolo 105 (Q4-L20) dobehlo 13:24 UTC; potom `evo/director/STOP_OBNOVA` s jeho vetou – cyklus stojí (vratné). Riaditeľ 88M stojí od 19.12. Nič sa nezmazalo.
- Záverečné meranie (300 nových úloh na triedu, jadro samo), kmeň 170M → bb2a40e5: d0 300/300 → 300, 299 → 298; d1/f0 260 → 259 (+23/−24); d1/f1 230 → 268; d2/f0 246 → 271; d2/f1 187 → 281; d3/f0 140 → 268; d3/f1 135 → 265. Batéria: conflict/think 0,39 → 0,56, ostatné ±9 bodov, arith/form a code/form pri náhode.
- História cyklu: 99 kôl (85 zlyhanie, 12 úspech prvého merania, 9 potvrdených, 2 neplatné); potvrdené H2 1, H5 3, H6 2, H8 3; Qwen4 41 kôl, 0 potvrdených.
- Záverečná správa: `FINAL_REPORT.md`.

## Kontrola kódu a merania (18.12 ~20:20 UTC, CPU, 60 úloh na triedu, základ 2de2abc8)
- Chyba v kóde sa nenašla: overovač, materiál (0 chýb vo vzorkách), poradie, oddelený zápis pomoci učiteľa aj formát riadkov (`prompt + "\n" + text`, ako vlastné reťaze) sedia.
- **Zistenie:** jadro matematiku ani programovanie nevie – bez myslenia 14/16/15/11 zo 60, s myslením 17/13/12/15 zo 60 (náhoda 15). Jeho „myslenie“ na týchto úlohách je nezmysel z naučených vzorov („every tesuk is a kopin…“, reťaze lámp). Hlavná trieda je preto čistý šum (veľa zmien oboma smermi).
- **Chyba návrhu (patch 281):** úlohy oblastí sú ťažšie, než na čo jadro stačí (dve operácie, čísla do 99, rovnice, programy s cyklami), hoci batéria ukazuje, že jednoduché `a op b` zvláda na 62 %. Chýba postupnosť náročnosti (od toho, čo jadro takmer vie).
- Text „kontrola stratila 10 > 9“ pri zlyhaní batérie je len spôsob zápisu (batéria sa počíta ako zlyhanie kontroly), nie skutočná strata d0.
