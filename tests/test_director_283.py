"""Patch 283/284b: riaditeľ nevezme kartu, kým zámok karty drží cyklus obnovy alebo rotácia (19.12 OOM kola 52/53).
Zámok kontroluje skutočný svet riaditeľa (World.karta_zamknuta); testovacie náhrady sveta bez tejto metódy nie."""
import fcntl

from evo.engine import director as D
from evo.engine import plan as P


class Svet:
    def __init__(self, mb):
        self.mb = mb

    def gpu_used_mb(self):
        return self.mb

    def unload_teachers(self):
        pass

    def sleep(self, s):
        pass


class SvetSoZamkom(Svet):
    def karta_zamknuta(self):
        return D.karta_zamknuta()


def test_rovnaky_zamok_ako_cyklus_obnovy():
    assert D.KARTA_LOCK == P.KARTA_LOCK
    assert D.World.karta_zamknuta is not None


def test_zamknuta_karta_riaditel_neberie(tmp_path, monkeypatch):
    lock = tmp_path / "karta.lock"
    monkeypatch.setattr(D, "KARTA_LOCK", str(lock))
    monkeypatch.setattr(D, "gpu_reserved", lambda: False)
    assert not D.karta_zamknuta() and D.gpu_is_free(SvetSoZamkom(0))
    fh = open(lock, "a")
    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        assert D.karta_zamknuta()
        assert not D.gpu_is_free(SvetSoZamkom(0))
        assert D.gpu_is_free(Svet(0))                 # náhrada sveta v testoch skutočný zámok nevidí
    finally:
        fh.close()
    assert not D.karta_zamknuta() and D.gpu_is_free(SvetSoZamkom(0))
    assert not D.gpu_is_free(SvetSoZamkom(D.GPU_BUSY_MB + 1))
