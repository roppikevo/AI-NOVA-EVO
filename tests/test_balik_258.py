"""Patch 258: the package around learning - measurement without verdict, research only on open questions, rule
fingerprints, health alarm only on silence, certification S1-S12."""
import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import meranie as M
from evo.engine import prieskum as P
from evo.engine import samooprava as S
from evo.engine import validacia as V
from evo.engine import zdravie as Z


@pytest.fixture(autouse=True)
def tmp_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "DIR", tmp_path / "historia")
    H.seed_closed()
    yield


def chain_items(n):
    out = []
    for i in range(n):
        out.append({"prompt": f"t{i}", "lang": "en", "options": ["a", "b"], "answer": 0,
                    "struct": {"facts": [("A", True), ("B", True), ("C", False), ("D", True)],
                               "rules": [(("A", True), ("C", True))]}})
    return out


def content_tool(its, ths):
    return "".join("1" if S.fits(it, t) else "0" for it, t in zip(its, ths))


def test_all_probes_pass_and_certificate_valid():
    k = {"i": 0}

    def real(n):
        k["i"] += 1
        return [{**it, "prompt": f"r{k['i']}-{j}"} for j, it in enumerate(chain_items(n))]
    _rot_predpisy()
    rec = C.certifikuj(content_tool, real, set(), FakeRot())
    assert rec["vsetky"], {s: v for s, v in rec["sondy"].items() if not v["presla"]}
    assert C.platny() == []


def test_broken_package_fails_certification():
    rec = C.certifikuj(lambda its, ths: "1" * len(its), lambda n: chain_items(n), set())
    assert not rec["vsetky"] and not rec["sondy"]["S1"]["presla"]
    assert C.platny()


def test_measurement_has_no_verdict():
    r = M.zapis("b", "s", "d1", 250, 300, up=30, down=0)
    assert not (set(r) & M.ZAKAZANE) and r["interval"][0] < 250 / 300 < r["interval"][1]


def test_research_only_open_and_one_per_question():
    assert P.navrh(H.OTAZKA_170M, "h", "recept", "v", "t")[0] is None
    assert P.navrh("q", "h", "recept", "", "t")[0] is None
    assert P.navrh("q", "h", "recept", "v", "t")[0]
    assert P.navrh("q", "h2", "recept", "v", "t")[0] is None


def test_rule_change_needs_reason():
    a = H.predpis("x", {"uspech": {"typ": "znamienko", "alfa": 0.05}, "kontrola": {"trieda": "d0", "max_strata": 0}}, "prvý")
    assert H.predpis("x", a["pravidlo"], "") == a
    with pytest.raises(ValueError):
        H.predpis("x", {"uspech": {"typ": "znamienko", "alfa": 0.01}, "kontrola": {"trieda": "d0", "max_strata": 0}}, " ")


def test_health_alarm_only_on_silence():
    assert Z.posud(0, 31, None)["alarm"]
    assert not Z.posud(0, 31, "riaditeľ: waiting_for_hypothesis")["alarm"]
    assert not Z.posud(0, 10, None)["alarm"]
    assert Z.posud(90, 100, None)["stav"] == "beží"


def test_170m_needs_package_precommit_and_certificate():
    H.reopen(H.OTAZKA_170M, "otváram")
    rec, why = H.precommit(H.OTAZKA_170M, "recept", {"recept": "a"}, {"recept": "b"},
                           {"typ": "znamienko", "alfa": 0.05}, {"trieda": "d0", "max_strata": 0},
                           dovod_novy="nový", ocakava="o", vyvrati="v")
    assert rec is None and any("predpis" in w for w in why)


def test_170m_blocked_without_certificate():
    from evo.engine import brana_170m as B
    odtl = H.predpis("170m", {"uspech": {"typ": "znamienko", "alfa": 0.05, "min_zmien": 20},
                              "kontrola": {"trieda": "d0", "max_strata": 0}}, "t")["odtlacok"]
    H.reopen(H.OTAZKA_170M, "otváram")
    pc, why = H.precommit_balik(H.OTAZKA_170M, "recept", {"recept": "a"}, {"recept": "b"}, odtl, "o", "v",
                                dovod_novy="nový dôvod")
    assert why == []
    assert H.povol_170m(pc["id"], [{"prompt": "z1"}], {"n": 20, "kanarik": 20, "paka": 0})[0]
    assert any("certifik" in w for w in H.pust_170m())
    with pytest.raises(SystemExit):
        B.guard("x-170M")


class FakeRot:
    """Rovnaké rozhodovanie ako rotácia 256 (verdikt), na skúšku sondy S13."""
    TRI_USEK = ("sedí", "useknuté", "iné")
    PRAVIDLO = {"noc": "text noc", "useknutie": "text usek"}
    ZOZNAM = [{"druh": "noc", "classes": [("d1", 1, 300), ("d0", 1, 300)]}, {"druh": "useknutie"}]
    MIN = 20

    @staticmethod
    def _key(c):
        return f"{c[0]}/forma{c[1]}"

    def verdikt(self, rec, pol):
        if pol["druh"] == "noc":
            h, k = rec["triedy"]["d1/forma1"], rec["triedy"]["d0/forma1"]
            ok = h["up"] + h["down"] >= self.MIN and h["up"] > h["down"] and h["p"] < 0.05 and k["down"] <= 9 * k["n"] / 300
            return ("uspech" if ok else "zlyhanie"), ""
        p = rec["pocty"]
        nf = p[self.TRI_USEK[1]] + p[self.TRI_USEK[2]]
        podiel = p[self.TRI_USEK[1]] / nf
        v = rec["validacia"]
        if podiel > 0.5 and v["platny"] and v["kanarik"] >= 18:
            return "uspech", ""
        if podiel < 0.25:
            return "zlyhanie", ""
        return "bez_vety", ""


def _rot_predpisy():
    H.predpis(C.ROT_NOC, C.ROT_NOC_CISLA, "t")
    H.predpis(C.ROT_USEK, C.ROT_USEK_CISLA, "t")
    for k, v in FakeRot.PRAVIDLO.items():
        H.predpis(f"rotacia:{k}", {"text": v}, "t")


def test_s13_catches_silent_rotation_threshold_change():
    _rot_predpisy()
    ok, det = C.sonda_rotacie(FakeRot())
    assert ok, det
    tiche = FakeRot(); tiche.MIN = 19
    ok, det = C.sonda_rotacie(tiche)
    assert not ok and det["19/0 (pod minimom)"] is False
    text = FakeRot(); text.PRAVIDLO = {"noc": "iný text", "useknutie": "text usek"}
    assert not C.sonda_rotacie(text)[0]


def test_certificate_without_rotation_is_not_complete():
    _rot_predpisy()
    rec = C.certifikuj(content_tool, lambda n: [{**it, "prompt": f"x{n}-{j}"} for j, it in enumerate(chain_items(n))], set())
    assert not rec["vsetky"] and not rec["sondy"]["S13_rotacia"]["presla"]


def test_reason_from_rotation_needs_certified_rotation():
    odtl = H.predpis("170m", {"uspech": {"typ": "znamienko", "alfa": 0.05, "min_zmien": 20},
                              "kontrola": {"trieda": "d0", "max_strata": 0}}, "t")["odtlacok"]
    H.reopen(H.OTAZKA_170M, "otváram")
    pc, why = H.precommit_balik(H.OTAZKA_170M, "recept", {"recept": "a"}, {"recept": "b"}, odtl, "o", "v",
                                dovod_novy="rotácia d1/forma1 ukázala +398/-0")
    assert pc is None and any("S13" in w for w in why)
