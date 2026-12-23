"""
NOVA deepseek_web: a real (Chromium) browser on an invisible screen (Xvfb) that uses chat.deepseek.com under the
project's own Google account, so NOVA can ask DeepSeek as a teacher. Everything asked stays visible in that
account's DeepSeek chat history (the Creator can check what NOVA asks).

    xvfb-run -a python -m nova.deepseek_web login            # sign in through Google (once; the profile keeps it)
    xvfb-run -a python -m nova.deepseek_web ask "question"   # one question -> answer (logged)
    xvfb-run -a python -m nova.deepseek_web status           # is the profile signed in?

Credentials: ~/.config/nova/deepseek.json (chmod 600, never in git):
    {"email": "...", "password": "...", "birthday": "1980-04-11"}
Browser profile (cookies): ~/.config/nova/deepseek-profile
Log of every question/answer: data/teacher_deepseek/qa.jsonl  (answers are UNVERIFIED teacher material - the judge
and the checkers decide, nothing goes straight into the weights)
Screenshots of each step (for debugging): ~/nova-agent/outbox/ds-*.png

Limits: one question at a time (lock), at least `min_gap_seconds` between questions, at most `max_per_day`.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

CONFIG = {
    "cred_file": "~/.config/nova/deepseek.json",
    "profile_dir": "~/.config/nova/deepseek-profile",
    "usage_file": "~/.config/nova/deepseek_usage.json",
    "lock_file": "~/.config/nova/deepseek.lock",
    "shots_dir": "~/nova-agent/outbox",
    "log_dir": "data/teacher_deepseek",
    "chat_url": "https://chat.deepseek.com/",
    "min_gap_seconds": 20,
    "max_per_day": 150,
    "answer_timeout_seconds": 240,
}

MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December"]


def P(key: str) -> Path:
    return Path(os.path.expanduser(CONFIG[key]))


def load_cred() -> dict:
    p = P("cred_file")
    if not p.exists():
        raise RuntimeError(f"missing {p}")
    os.chmod(p, 0o600)
    return json.loads(p.read_text(encoding="utf-8"))


class Session:
    def __init__(self, shots: bool = True):
        self.shots = shots
        self.step = 0

    def __enter__(self):
        from playwright.sync_api import sync_playwright
        self.xvfb = None
        env = dict(os.environ)
        if not env.get("DISPLAY"):                 # called from the director: its own invisible screen
            r, w = os.pipe()
            self.xvfb = subprocess.Popen(["Xvfb", "-displayfd", str(w), "-screen", "0", "1366x860x24", "-nolisten", "tcp"],
                                         pass_fds=(w,), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.close(w)
            num = os.read(r, 16).decode().strip()
            os.close(r)
            if not num:
                self.xvfb.terminate()
                raise RuntimeError("Xvfb did not start")
            env["DISPLAY"] = f":{num}"
        self.pw = sync_playwright().start()
        prof = P("profile_dir")
        prof.mkdir(parents=True, exist_ok=True)
        self.ctx = self.pw.chromium.launch_persistent_context(
            str(prof), headless=False, locale="sk-SK", timezone_id="Europe/Bratislava",
            viewport={"width": 1366, "height": 860},
            args=["--disable-blink-features=AutomationControlled", "--no-first-run", "--no-default-browser-check"],
            ignore_default_args=["--enable-automation"], env=env)
        self.ctx.add_init_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined});")
        self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()
        return self

    def __exit__(self, *exc):
        try:
            self.ctx.close()
        finally:
            self.pw.stop()
            if self.xvfb is not None:
                self.xvfb.terminate()

    def shot(self, name: str, page=None):
        if not self.shots:
            return
        self.step += 1
        d = P("shots_dir")
        d.mkdir(parents=True, exist_ok=True)
        try:
            (page or self.page).screenshot(path=str(d / f"ds-{self.step:02d}-{name}.png"))
        except Exception as e:  # noqa: BLE001
            print(f"(screenshot {name} failed: {type(e).__name__})")

    # ------------------------------------------------------------------ state
    def chat_ready(self, page=None) -> bool:
        page = page or self.page
        try:
            return page.locator("textarea").first.is_visible(timeout=3000) and "sign_in" not in page.url
        except Exception:  # noqa: BLE001
            return False

    def open_chat(self) -> bool:
        self.page.goto(CONFIG["chat_url"], wait_until="domcontentloaded", timeout=60000)
        self.page.wait_for_timeout(5000)
        return self.chat_ready()

    # ------------------------------------------------------------------ login
    def login(self) -> bool:
        cred = load_cred()
        if self.open_chat():
            print("already signed in")
            self.shot("already-in")
            return True
        self.shot("sign-in-page")
        print("url:", self.page.url)
        for txt in ["Len nevyhnutné cookies", "Only necessary cookies", "Reject", "Prijať všetky cookies"]:
            try:
                b = self.page.get_by_text(txt, exact=True).first
                if b.is_visible(timeout=800):
                    b.click()
                    self.page.wait_for_timeout(1000)
                    break
            except Exception:  # noqa: BLE001
                pass
        google = None
        cands = self.page.get_by_text(re.compile(r"(cez|with|using)\s+Google", re.I))
        for i in range(cands.count()):
            loc = cands.nth(i)
            try:
                if loc.is_visible(timeout=1000):
                    google = loc
                    break
            except Exception:  # noqa: BLE001
                pass
        if google is None:
            print("no Google button found; page text:\n", self.page.inner_text("body")[:1500])
            return False
        gpage = self.page
        try:
            with self.ctx.expect_page(timeout=8000) as newp:
                google.click()
            gpage = newp.value                                  # Google opened in a popup
        except Exception:  # noqa: BLE001
            pass                                               # or the same tab was redirected
        gpage.wait_for_load_state("domcontentloaded")
        gpage.wait_for_timeout(3000)
        self.shot("google-1", gpage)
        if not self.google_flow(gpage, cred):
            return False
        # back on DeepSeek
        for _ in range(30):
            self.page.wait_for_timeout(2000)
            if self.chat_ready():
                break
            if self.page.url.startswith("https://chat.deepseek.com") and "sign_in" in self.page.url:
                self.page.goto(CONFIG["chat_url"], wait_until="domcontentloaded")
        self.shot("after-login")
        ok = self.chat_ready()
        print("signed in" if ok else f"not signed in, url {self.page.url}")
        return ok

    def google_flow(self, g, cred: dict) -> bool:
        """Account chooser / e-mail / password / birthday / consent - whatever Google shows, a few rounds."""
        for rnd in range(12):
            if g.is_closed():
                return True
            url = g.url
            if "accounts.google.com" not in url:
                return True
            body = g.inner_text("body")[:3000]
            done_something = False
            chooser = g.locator(f"[data-identifier='{cred['email']}']").first
            if chooser.count() and chooser.is_visible():
                chooser.click(); done_something = True
            elif g.locator("input[type=email]").first.is_visible():
                g.locator("input[type=email]").first.fill(cred["email"])
                g.keyboard.press("Enter"); done_something = True
            elif g.locator("input[type=password]").first.is_visible():
                g.locator("input[type=password]").first.fill(cred["password"])
                g.keyboard.press("Enter"); done_something = True
            elif self.birthday(g, cred):
                done_something = True
            else:
                for txt in ["Continue", "Pokračovať", "Allow", "Povoliť", "I understand", "Rozumiem", "Next", "Ďalej",
                            "Confirm", "Potvrdiť"]:
                    b = g.get_by_role("button", name=re.compile(rf"^{txt}$", re.I)).first
                    try:
                        if b.is_visible(timeout=500):
                            b.click(); done_something = True
                            break
                    except Exception:  # noqa: BLE001
                        pass
            g.wait_for_timeout(4000)
            if not g.is_closed():
                self.shot(f"google-r{rnd}", g)
            if not done_something:
                print(f"Google step not understood (url {url}). Page text:\n{body[:1500]}")
                if re.search(r"browser or app may not be secure|prehliadač alebo aplikácia nemusí byť bezpečn|"
                             r"Couldn.t sign you in|Nepodarilo sa vás prihlásiť", body, re.I):
                    print("GOOGLE_BLOCKED: Google refused the automated browser")
                return False
        return False

    def birthday(self, g, cred: dict) -> bool:
        bd = cred.get("birthday")
        if not bd or not re.search(r"birth|narod", g.inner_text("body"), re.I):
            return False
        y, m, d = (int(x) for x in bd.split("-"))
        hit = False
        for sel, val in [("input[name=day], #day", str(d)), ("input[name=year], #year", str(y))]:
            loc = g.locator(sel).first
            if loc.count() and loc.is_visible():
                loc.fill(val); hit = True
        month = g.locator("select#month, select[name=month]").first
        if month.count():
            try:
                month.select_option(str(m))
            except Exception:  # noqa: BLE001
                month.select_option(label=MONTHS_EN[m - 1])
            hit = True
        if hit:
            g.keyboard.press("Enter")
        return hit

    # ------------------------------------------------------------------ asking
    def ask(self, question: str) -> str:
        if not self.open_chat():
            raise RuntimeError("not signed in - run login first")
        # a fresh chat for each question
        for txt in ["New chat", "Nový chat", "Nový rozhovor"]:
            b = self.page.get_by_text(txt, exact=True).first
            try:
                if b.is_visible(timeout=800):
                    b.click(); self.page.wait_for_timeout(1500)
                    break
            except Exception:  # noqa: BLE001
                pass
        before = self.page.locator(".ds-markdown").count()
        box = self.page.locator("textarea").first
        box.fill(question)
        box.press("Enter")
        t0 = time.time()
        last, stable = "", 0
        while time.time() - t0 < CONFIG["answer_timeout_seconds"]:
            self.page.wait_for_timeout(2000)
            md = self.page.locator(".ds-markdown")
            if md.count() > before:
                txt = md.last.inner_text()
                stable = stable + 1 if txt == last and txt else 0
                last = txt
                if stable >= 3:
                    break
        self.shot("answer")
        if not last:
            raise RuntimeError("no answer read (selector .ds-markdown found nothing)")
        return last.strip()


# ------------------------------------------------------------------ limits and log

def take_slot():
    p = P("usage_file")
    day = time.strftime("%Y-%m-%d")
    u = json.loads(p.read_text()) if p.exists() else {}
    if u.get("day") != day:
        u = {"day": day, "count": 0, "last": 0}
    if u["count"] >= CONFIG["max_per_day"]:
        raise RuntimeError(f"daily limit {CONFIG['max_per_day']} reached")
    wait = CONFIG["min_gap_seconds"] - (time.time() - u["last"])
    if wait > 0:
        time.sleep(wait)
    u["count"] += 1
    u["last"] = time.time()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(u))


def log_qa(question: str, answer: str, purpose: str):
    d = Path(CONFIG["log_dir"])
    d.mkdir(parents=True, exist_ok=True)
    with (d / "qa.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "purpose": purpose, "question": question,
                            "answer": answer, "source": "deepseek-web (project Google account)",
                            "verified": False, "status": "EXPERIMENTAL"}, ensure_ascii=False) + "\n")


def ask_once(question: str, purpose: str = "", shots: bool = False) -> str:
    """For other NOVA modules: one question, with the lock, the limits and the log."""
    lock = P("lock_file")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        take_slot()
        with Session(shots=shots) as s:
            ans = s.ask(question)
        log_qa(question, ans, purpose)
        return ans


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("login")
    sub.add_parser("status")
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--purpose", default="manual test")
    args = ap.parse_args(argv)
    if args.cmd == "login":
        with Session() as s:
            return 0 if s.login() else 2
    if args.cmd == "status":
        with Session() as s:
            ok = s.open_chat()
            s.shot("status")
            print("signed in" if ok else f"NOT signed in (url {s.page.url})")
            return 0 if ok else 2
    print(ask_once(args.question, args.purpose, shots=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
