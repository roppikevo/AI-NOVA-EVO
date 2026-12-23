"""Patch 271: testy cyklu obnovy nesmú zapisovať do skutočného evo/director/obnova (13.12 17:51 test patchu 270
prepísal kola.jsonl). Tento test spustí všetky testy obnovy v podprocese a overí, že skutočný adresár sa nezmenil."""
import subprocess
import sys
from pathlib import Path

SKUTOCNY = Path("evo/director/obnova")


def _obsah() -> dict:
    if not SKUTOCNY.exists():
        return {}
    return {p.name: p.read_bytes() for p in sorted(SKUTOCNY.iterdir()) if p.is_file() and not p.name.endswith(".tmp")}


def test_testy_obnovy_nezapisuju_do_skutocneho_adresara():
    pred = _obsah()
    testy = sorted(str(p) for p in Path("tests").glob("test_obnova_26*.py")) + sorted(
        str(p) for p in Path("tests").glob("test_obnova_27*.py") if p.name != "test_obnova_271.py")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *testy], capture_output=True, text=True)
    po = _obsah()
    zmenene = {k for k in set(pred) | set(po) if pred.get(k) != po.get(k)}
    # bežiaci cyklus smie počas testu len pripisovať (kola.jsonl, stav.json sa môže zmeniť len cyklom - ten počas
    # nasadenia stojí): kola.jsonl musí začínať starým obsahom, nič sa neprepíše
    if "kola.jsonl" in zmenene and pred.get("kola.jsonl") and po.get("kola.jsonl", b"").startswith(pred["kola.jsonl"]):
        zmenene.discard("kola.jsonl")
    assert not zmenene, f"testy zmenili skutočný adresár obnovy: {zmenene}\n{r.stdout[-2000:]}"
