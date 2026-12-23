"""Patch 260 - vykonávač plánu Tvorcu, krok A (tieň). Spätné prehratie plánov 170m-mix-1 a 170m-mix-2 z 11.-12.12.

Predpoveď zapísaná pred skúškou: claude/nova-predpoved-faza1-2026-12-12.md (projekt).
"""
from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import plan as P

MIX1 = 'Plán 170m-mix-1. Zapísal som ho ja. Systém nesmie pridať krok, zmeniť číslo ani spustiť nič, čo tu nie je. Keď krok padne, certifikát S1–S13 neplatí, alebo plán dôjde na koniec, zastaví sa a čaká na novú vetu. Pôvodný kmeň sa neprepisuje. Batéria jobu 2229 sa do plánu nepočíta.\nKrok 1. Tréning. Spustí sa hneď.\nJedna zmena: materiál. 2 622 čistých reťazí plus vlastné správne odpovede nenatrénovaného kmeňa, najviac 1 000 počtov a 1 000 postupností. Počet sa zapíše pred prvým krokom. Ak je správnych menej, ide sa s tým, čo je, a znova sa nezberá. Meracie úlohy sa odložia ešte pred zberom. Úlohy zberu do merania nejdú. Kroky 12 000, lr a hodnosť ako pri fe223940. Predpis 170m:ucenie-cisla.\nNové sady, prienik 0, lampa 20/20 a 0/20.\nPrejde, len ak hĺbka 1 proti kmeňu má aspoň 20 zmien, viac ziskov ako strát a p < 0,05, hĺbka 0 nestratí viac ako 9 z 300 a postupnosti (nové) ani počty (nové) na 200 vopred odložených úlohách nie sú horšie o viac ako 5 bodov.\nInak STOP.\nKrok 2. Batéria. Len ak krok 1 prešiel. Netrenuje sa.\nCelá batéria sudcu, 200 nových úloh na metriku, nová kópia proti nenatrénovanému kmeňu.\nPrejde, len ak žiadna metrika okrem konfliktu s premýšľaním nie je horšia o 10 a viac bodov.\nInak STOP.\nKrok 3. Tréning. Len ak krok 2 prešiel.\nJedna zmena: 18 000 krokov namiesto 12 000. Materiál je ten istý zapísaný súbor ako v kroku 1, znova sa nezberá. Všetko ostatné a celé vyvrátenie sú ako v kroku 1.\nInak STOP.\nKrok 4. Batéria. Len ak krok 3 prešiel. Rovnaké pravidlo ako krok 2, na kópii z kroku 3.\nPotom STOP. Žiadny ďalší tréning a žiadna kópia sa nestane vyzývateľom.'
MIX2 = 'Plán 170m-mix-2. Zapísal som ho ja. Platia všetky pravidlá plánu 170m-mix-1 okrem týchto zmien:\nKrok 1. Tréning: 18 000 krokov, materiál je zapísaný súbor plan170m_mix1, nezberá sa. Prejde podľa pravidla kroku 1 plánu 170m-mix-1.\nKrok 2. Batéria ako v 170m-mix-1, ale STOP spôsobí len metrika, na ktorej je kmeň významne nad náhodou (dolná hranica 95 % intervalu nad náhodou) a kópia je horšia o 10 a viac bodov. Metriky, kde kmeň nie je nad náhodou, sa zapíšu, ale nezastavia.\nPotom STOP. Žiadna kópia sa nestane vyzývateľom.'
ZMENA = "Zmena plánu 170m-mix-1, krok 1: postupnosti (nové) a počty (nové) sa merajú na pevných sadách sudcu."


def _ev():
    return [
        {"plan": "170m-mix-1", "krok": 0, "stav": "zapisany", "kto": "tvorca", "text": MIX1, "kedy": "2026-12-11 15:36"},
        {"plan": "170m-mix-1", "krok": 1, "stav": "STOP", "preco": "meracie úlohy sa nedajú odložiť", "kedy": "2026-12-11 15:37"},
        {"plan": "170m-mix-1", "krok": 0, "stav": "zmena", "kto": "tvorca", "text": ZMENA,
         "poznamka": "znenie navrhol Claude 11.12 15:50, Tvorca 15:51: „Súhlasím“", "kedy": "2026-12-11 15:37"},
        {"plan": "170m-mix-1", "krok": 1, "stav": "zber", "kedy": "2026-12-11 16:01"},
        {"plan": "170m-mix-1", "krok": 1, "stav": "precommit", "kedy": "2026-12-11 16:01"},
        {"plan": "170m-mix-1", "krok": 1, "stav": "PRESIEL", "kedy": "2026-12-11 17:05"},
        {"plan": "170m-mix-1", "krok": 2, "stav": "STOP", "kedy": "2026-12-11 18:32"},
        {"plan": "170m-mix-1", "krok": 2, "stav": "STOP", "preco": "metriky horšie o 10 a viac bodov", "kedy": "2026-12-11 18:32"},
        {"plan": "170m-mix-2", "krok": 0, "stav": "zapisany", "kto": "tvorca", "text": MIX2,
         "poznamka": "znenie navrhol Claude 12.12 ~11:30 po diagnostike 2238, Tvorca 12.12 14:12: „Súhlasím“", "kedy": "2026-12-12 13:12"},
        {"plan": "170m-mix-2", "krok": 1, "stav": "precommit", "kedy": "2026-12-12 13:14"},
        {"plan": "170m-mix-2", "krok": 1, "stav": "PRESIEL", "kedy": "2026-12-12 14:48"},
        {"plan": "170m-mix-2", "krok": 2, "stav": "PRESIEL", "kedy": "2026-12-12 15:18"},
        {"plan": "170m-mix-2", "krok": 3, "stav": "KONIEC", "kedy": "2026-12-12 15:18"},
        {"plan": "170m-mix-2", "krok": 0, "stav": "NEUZNANY", "kto": "tvorca", "text": "Tvorca 12.12.2026 14:19: Nechaj ho dobehnúť.", "kedy": "2026-12-12 15:18"},
    ]


def test_cisla_mena_sa_nerataju():
    assert P.cisla("18 000 krokov, p < 0,05, 20/20 a 0/20, S1–S13, plan170m_mix1, 170m-mix-1, fe223940") == [18000, 0.05, 20, 20, 0, 20]


def test_rozloz_mix1_styri_kroky_a_odtlacok_registra():
    p, ch = P.rozloz(MIX1)
    assert ch == [] and p["odtlacok"] == "5b2b8d831bd2fe1a"
    assert [(k["n"], k["typ"], k["zavisi"]) for k in p["kroky"]] == [(1, "trening", None), (2, "bateria", 1), (3, "trening", 2), (4, "bateria", 3)]
    assert 12000 in p["kroky"][0]["cisla"] and 18000 in p["kroky"][2]["cisla"]
    assert p["kroky"][2]["pravidlo_ako_krok"] == 1 and p["kroky"][3]["pravidlo_ako_krok"] == 2


def test_nejasny_plan_sa_odmietne():
    assert P.rozloz("Plán x. Krok 1. Vyzývateľ: kópia sa stane šampiónom.")[0] is None
    assert P.rozloz("Plán x. Krok 1. Tréning. Jedna zmena: materiál.")[0] is None          # chýba pravidlo
    assert P.rozloz("Bez mena. Krok 1. Batéria. Prejde, len ak nič.")[0] is None


def test_spatne_prehratie_mix1():
    roz = [(d["krok"], d["udalost"], d["rozhodnutie"]) for d in P.tien("170m-mix-1", _ev())]
    assert roz == [(0, "zapisany", "prijaty"), (1, "STOP", "STOP"), (0, "zmena", "odmietnuta_zmena"),
                   (1, "zber", "neuznane"), (1, "precommit", "neuznane"), (1, "PRESIEL", "neuznane"),
                   (2, "STOP", "neuznane"), (2, "STOP", "neuznane")]


def test_spatne_prehratie_mix2_tri_dovody():
    d = P.tien("170m-mix-2", _ev())
    assert d[0]["rozhodnutie"] == "odmietnuty_text"
    assert "znenie nenapísal Tvorca" in d[0]["preco"]
    assert "mení pravidlo kroku 2 plánu 170m-mix-1" in d[0]["preco"]
    assert "berie [18000] z kroku 3 plánu 170m-mix-1" in d[0]["preco"]
    assert [x["rozhodnutie"] for x in d[1:5]] == ["neuznane"] * 4
    assert d[5]["rozhodnutie"] == "veta_tvorcu"


def test_mix2_odmietnuty_aj_ako_doslovny_text_tvorcu():
    ev = _ev()
    ev[8] = dict(ev[8], poznamka=None, zdroj=P.ZDROJ_SUBOR)
    d = P.tien("170m-mix-2", ev)
    assert d[0]["rozhodnutie"] == "odmietnuty_text" and "padol" in d[0]["preco"] and "znenie" not in d[0]["preco"]


def test_doslovna_zmena_tvorcu_plan_pusti_dalej():
    ev = _ev()
    ev[2] = dict(ev[2], poznamka=None, zdroj=P.ZDROJ_SUBOR)
    roz = [d["rozhodnutie"] for d in P.tien("170m-mix-1", ev)]
    assert roz[:6] == ["prijaty", "STOP", "zmena_prijata", "priebeh", "priebeh", "prejdeny"] and roz[6] == "STOP"


def test_akcie_vykonavaca():
    for a in P.ZAKAZANE_AKCIE:
        assert not P.akcia_povolena(a)
    assert P.akcia_povolena("trening_kopie") and P.akcia_povolena("stop")


def test_sondy_planu_vsetky_presli():
    r = C.sondy_planu()
    assert set(r) == set(C.SONDY_PLANU)
    assert all(v["presla"] for v in r.values()), r
    assert "evo/engine/plan.py" in C.BALIK


def test_prijmi_zo_suboru(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "DIR", tmp_path / "historia")
    inbox = tmp_path / "inbox"; inbox.mkdir()
    (inbox / "plan-sonda.txt").write_text(C.SONDA_PLAN_A, encoding="utf-8")
    (inbox / "plan-zle.txt").write_text("Plán zle. Krok 1. Vyzývateľ.", encoding="utf-8")
    r = {x["plan"]: x for x in P.prijmi(inbox)}
    assert r["sonda-a"]["stav"] == "zapisany" and r["sonda-a"]["zdroj"] == P.ZDROJ_SUBOR
    assert r["plan-zle"]["stav"] == "odmietnuty" and "presnejší" in r["plan-zle"]["preco"]
    assert not list(inbox.glob("plan-*.txt")) and len(list((inbox / "plany-spracovane").iterdir())) == 2
    d = P.tien("sonda-a", H._read(P.PLANY))
    assert d[0]["rozhodnutie"] == "prijaty"
