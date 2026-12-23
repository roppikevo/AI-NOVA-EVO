# NOVA-EVO – Vrstva 2 (Validácia) a Vrstva 4 (História), patch 252/253 (9.12.2026)

Zadanie Tvorcu 9.12 05:39: implementovať vrstvy 2 a 4, „bez nich budeme stále riskovať nečistú atribúciu a opakovanie“. Text „špecifikácie z 8.12“ s týmito názvami sa v projekte nenašiel. Vrstvy sú postavené podľa `nova-dohlad-architektura.md` (§4 P1.3, P2.4, Knowledge Manager) a šablóny otázky z 8.12 17:32.

Commit `8b41bf2`, testy 775 passed (+16 nových). Nič sa neučí, kmeň a šampión v61 sa nemenia.

## Vrstva 4 – História (`evo/engine/historia.py`)
Registre na serveri v `evo/director/historia/`. Do registrov sa len pripisuje, nič sa z nich nemaže.

| súbor | čo drží |
|---|---|
| `precommity.jsonl` | predpoveď zapísaná pred behom (otázka, jedna zmena, základ/beh, úspech, kontrola, koniec) s odtlačkom |
| `behy.jsonl` | každý beh: pre-commit, odtlačok sady, výsledok, verdikt |
| `sady.jsonl` | odtlačky každej úlohy, ktorá už bola v meraní alebo vo validácii |
| `rozhodnutia.jsonl` | zavreté otázky (Tvorca alebo dohľad podľa pre-commitu) |

**Strážcovia**
- **Opakovanie.** Zavretú otázku nikto znova neotvorí: ani nová sada, ani tretí beh. Znova ju môže otvoriť len záznam od Tvorcu.
  - Zasiate uzavretia Tvorcu: medzera záveru, hĺbka 3, halucinácia čísla, druhá voľba 247, d2, tréning 170M.
  - Druhý otvorený pre-commit na tú istú otázku sa odmietne.
- **Atribúcia.** Ramená behu sa smú líšiť práve v jednej veci a tá musí byť vopred pomenovaná ako zmena. Pri dvoch rozdieloch sa pre-commit odmietne.
- **Sada.** Žiadna úloha sa nepoužije dvakrát. Kontroluje sa voči pamäti slučky aj voči registru sád; odmietnu sa aj duplicity vnútri sady.

**Rozhodnutie** sa robí automaticky podľa pre-commitu. Nová debata sa nevedie.
- Úspech: viac získaných ako stratených, p < alfa a kontrola nestratí nad limit.
- Druhý beh na ten istý pre-commit sa odmietne.
- Ak sa pre-commit po zápise zmení (nesedí odtlačok), uzavretie sa odmietne.
- Zlyhanie alebo neplatný nástroj otázku automaticky zavrie (pravidlo „jedno zlyhanie zavrie“).

## Vrstva 2 – Validácia (`evo/engine/validacia.py`)
Automatická náhrada ručnej kontroly na 20 príkladoch (lekcie z016 a 2152/2155). Pred každým počítaným meraním sa nástroj overí na 20 vlastných ukážkach. Ukážky sú mimo počítanej sady a zapíšu sa do registra sád.
- **Kanárik.** Správna reťaz zo štruktúry úlohy, zostavená bez jadra, musí byť uznaná aspoň v 18 z 20 prípadov.
- **Kontrolná páka.** Reťaz v rovnakom tvare, ale so záverom na neodporujúcom pozorovaní, smie byť uznaná najviac v 2 z 20 prípadov.
- Neprejde → počty z behu neplatia, beh sa neopakuje, zápis do histórie.

## Overenie
| kontrola | výsledok |
|---|---|
| lampy nočného behu, d1/forma1 · d0/forma1 · d1/forma0 · d2/forma1 | kanárik 20/20, páka 0/20 na každej triede → platný |
| overovač `fits()` na tých istých ukážkach | správna reťaz 20/20, rozbitá 0/20 |
| spätne: nástroj, ktorý číta len tvar („contradict“) | kanárik 20, **páka 20 → neplatný** („meria formát, nie obsah“) – chyba typu z016 sa chytí |
| nové testy (16) + celá sada | 775 passed |
| prvý nočný beh s vrstvami (noc 25, 05:55) | validácia 20/0 na oboch triedach; d1/forma1 230 → 259 (+29/−0, p < 0,001); d0/forma1 299 → 300; zapísané 4 sady (640 úloh) a 2 behy |

## Napojenie
`noc.py`: sady sa vyberajú mimo pamäte slučky aj mimo registra sád. Pred počítaním prebehne validácia každej triedy a strážca sád. Každá trieda sa zapíše do `sady.jsonl` a `behy.jsonl`. STOP_TESTY a 15-min odstup platia ako doteraz.

## Čo to neznamená
- Validácia overuje čítací nástroj (lampy, overovač). Neoveruje model ani nevolí sudcu.
- Hybrid pri tichej lampe stále padá na výber možnosti modelom. Táto časť sa validuje iba nepriamo.
- Pre-commit pre novú otázku stále vzniká až z vety Tvorcu podľa šablóny. Vrstva ho len vynúti a uzavrie.
