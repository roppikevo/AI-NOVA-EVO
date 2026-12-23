"""Triedy matematiky a programovania v cykle obnovy (patch 281).

Tvorca 17.12.2026 07:52: „Navrhujem zasobaren a vyhradit mu pamet aj kartu. Navrhujem 50 hypotez. A tie sa dostanu do
ucenia. Treba zapojit aj logiku matematiku aprogramovanie.“ + voľby 08:0x: „20 logika / 15 mat. / 15 prog.“,
„Áno, rovnaké pravidlá“ (sudca ako pri logike), „Hneď po zásobárni, pred ďalšími H1–H4“.

Dve nové oblasti, každá s dvoma triedami ako logika: forma 0 (otázka, odpoveď na ďalšom riadku) a forma 1 (neznámy
tvar „Question: ... Answer:“). Úlohy sú len anglicky (170M je anglické jadro), s presnou odpoveďou z generátora.
Overovač je oddelený od generátora: výsledok počíta znova z textu zadania (výraz cez ast, postupnosť z čísel v zadaní,
program sa spustí v obmedzenom priestore), nie zo štruktúry, ktorú generátor vyrobil.

Meranie triedy: jadro samo najprv premýšľa (<think>, ako lampy), potom sa vyberie najpravdepodobnejšia možnosť.
Čítanie lámp je len pre úlohy protirečenia, tu sa počíta výber možnosti po vlastnom myslení jadra.
"""
from __future__ import annotations

import ast
import hashlib
import operator
import random
import re

OBLASTI = ("mat", "prog")
TRIEDY = (("mat", 1), ("mat", 0), ("prog", 1), ("prog", 0))
FORM1 = "Question: {p} Answer:"
# tvary otázky pre materiál (ako skills.FORMS, anglicky); forma 1 je samostatná trieda, preto smie byť aj v materiáli
TVARY = {0: "{p}", 1: FORM1, 2: "Task: {p}\nSolution:", 3: "The correct answer to “{p}” is", 4: "Problem – {p} | result:",
         5: "{p}\nResult:", 6: "Solve: {p} →", 7: "{p} The right reply is:", 8: "Work it out. {p} Conclusion:",
         9: "Think it over: {p}\nThe solution is:", 10: "[{p}] =>", 11: "Exercise 1: {p} Outcome:"}
TYPY = {"mat": ("vyraz", "postupnost", "rovnica", "zvysok"),
        "prog": ("premenne", "cyklus", "podmienka", "zoznam", "while", "funkcia", "retazec", "vnoreny")}
PROG_OTAZKA = "\n# What does this program print?"


def _opts(rng: random.Random, right, wrong: list) -> tuple[list[str], int]:
    seen, out = {str(right)}, [str(right)]
    for w in wrong:
        if str(w) not in seen:
            seen.add(str(w))
            out.append(str(w))
    k = 1
    while len(out) < 4:                         # vždy štyri možnosti (náhoda 25 %)
        for c in (right + k, right - k):
            if str(c) not in seen and len(out) < 4:
                seen.add(str(c))
                out.append(str(c))
        k += 1
    out = out[:4]
    rng.shuffle(out)
    return out, out.index(str(right))


def _tvar(it: dict, fmt: int) -> dict:
    it["fmt"] = fmt
    if fmt:
        it["base_prompt"] = it["prompt"]
        it["prompt"] = TVARY[fmt].format(p=it["prompt"])
        it["sep"] = " "
    return it


# ---------------------------------------------------------------------------------------------------- matematika

def _mat(rng: random.Random, typ: str) -> tuple[str, int, list]:
    if typ == "vyraz":
        op1, op2 = rng.choice("+-*"), rng.choice("+-*")
        a = rng.randint(2, 12) if op1 == "*" else rng.randint(2, 99)
        b = rng.randint(2, 12) if "*" in (op1, op2) else rng.randint(2, 99)
        c = rng.randint(2, 12) if op2 == "*" else rng.randint(2, 99)
        # generátor: prednosť násobenia ručne (overovač počíta inak - cez ast zo zadania)
        if op2 == "*" and op1 != "*":
            r = a + b * c if op1 == "+" else a - b * c
            zle = (a + b) * c if op1 == "+" else (a - b) * c
        else:
            x = a * b if op1 == "*" else a + b if op1 == "+" else a - b
            r = x * c if op2 == "*" else x + c if op2 == "+" else x - c
            zle = a * (b + c) if op1 == "*" and op2 == "+" else a * (b - c) if op1 == "*" and op2 == "-" else \
                a + (b - c) * 2 if op2 == "-" else r + 2 * c
        return f"What is {a} {op1} {b} {op2} {c}?", r, [zle, r + 1, r - 1, r + 10, r - 10]
    if typ == "postupnost":
        if rng.random() < 0.7:
            s, d = rng.randint(1, 299), rng.choice([k for k in range(-19, 31) if k not in (0, 1, -1)])
            m = rng.choice((4, 5))
            seq = [s + i * d for i in range(m)]
            r = s + m * d
            zle = [r + d, r - d, seq[-1] + 1]
        else:
            s, q = rng.randint(1, 9), rng.choice((2, 3))
            seq = [s * q ** i for i in range(4)]
            r = s * q ** 4
            zle = [seq[-1] + (seq[-1] - seq[-2]), r * q, r - q]
        return f"Continue the sequence: {', '.join(map(str, seq))}, ?", r, zle
    if typ == "rovnica":
        x = rng.randint(2, 150)
        if rng.random() < 0.5:
            a = rng.randint(2, 200)
            return f"If x + {a} = {x + a}, what is x?", x, [x + a, a, x + 1, x - 1]
        a = rng.randint(2, 19)
        return f"If {a} * x = {a * x}, what is x?", x, [a * x - a, x + a, x + 1, x - 1]
    a, b = rng.randint(10, 999), rng.randint(3, 19)
    r = a % b
    return f"What is the remainder when {a} is divided by {b}?", r, [a // b, r + 1, b - r, (r + 2) % b + 3]


def mat_item(seed: int, fmt: int = 0, typ: str | None = None) -> dict:
    rng = random.Random(f"mat:{seed}")
    typ = typ or rng.choice(TYPY["mat"])
    q, r, zle = _mat(rng, typ)
    o, i = _opts(rng, r, zle)
    return _tvar({"prompt": q, "options": o, "answer": i, "lang": "en", "kind": "mat", "seed": seed,
                  "feat": {"typ": typ}}, fmt)


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def _ev(n):
    if isinstance(n, ast.Expression):
        return _ev(n.body)
    if isinstance(n, ast.Constant) and isinstance(n.value, int):
        return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
        return _OPS[type(n.op)](_ev(n.left), _ev(n.right))
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        return -_ev(n.operand)
    raise ValueError("nepovolený výraz")


def mat_over(prompt: str) -> int | None:
    """Overovač matematiky: výsledok len z textu zadania (bez generátora)."""
    p = prompt
    m = re.search(r"(?:What is|Compute|How much is) ([\d\s+\-*]+)[?.]", p) or re.search(r"^([\d\s+\-*]+) = \?", p)
    if m and "remainder" not in p:
        return _ev(ast.parse(m.group(1).strip(), mode="eval"))
    m = re.search(r"remainder when (\d+) is divided by (\d+)", p)
    if m:
        return divmod(int(m.group(1)), int(m.group(2)))[1]
    m = re.search(r"If x \+ (\d+) = (-?\d+), what is x", p)
    if m:
        return int(m.group(2)) - int(m.group(1))
    m = re.search(r"If (\d+) \* x = (\d+), what is x", p)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return b // a if b % a == 0 else None
    m = re.search(r"Continue the sequence: ([\d,\s\-]+), \?", p)
    if m:
        s = [int(x) for x in m.group(1).split(",")]
        d = {s[i + 1] - s[i] for i in range(len(s) - 1)}
        if len(d) == 1:
            return s[-1] + d.pop()
        if all(s[:-1]) and s[1] % s[0] == 0:
            q = s[1] // s[0]
            if q not in (0, 1) and all(s[i + 1] == s[i] * q for i in range(len(s) - 1)):
                return s[-1] * q
    return None


# -------------------------------------------------------------------------------------------------- programovanie

def _prog(rng: random.Random, typ: str) -> str:
    a, b, c = rng.randint(1, 20), rng.randint(2, 9), rng.randint(1, 15)
    v = rng.choice("xyzabn")
    if typ == "premenne":
        return f"{v} = {a}\nk = {v} * {b}\n{v} = k - {c}\nprint({v} + k)"
    if typ == "cyklus":
        return (f"s = {rng.randint(0, 9)}\nfor i in range({rng.randint(0, 3)}, {b + rng.randint(2, 6)}):\n"
                f"    if i % {rng.choice((2, 3, 4))} == {rng.choice((0, 1))}:\n        s += i + {c}\nprint(s)")
    if typ == "podmienka":
        return (f"{v} = {a}\nif {v} > {c}:\n    {v} = {v} - {c}\nelif {v} == {c}:\n    {v} = 0\nelse:\n"
                f"    {v} = {v} * {b}\nprint({v})")
    if typ == "zoznam":
        xs = [rng.randint(1, 30) for _ in range(rng.randint(3, 6))]
        k = rng.randrange(len(xs))
        return rng.choice((f"v = {xs}\nprint(sum(v) - v[{k}])", f"v = {xs}\nprint(len(v) * v[{k}])",
                           f"v = {xs}\nprint(max(v) + min(v))", f"v = {xs}\nprint(v[{k}:][0] + len(v[:{k}]))"))
    if typ == "while":
        return f"n = {a + 10}\nc = 0\nwhile n > {c}:\n    n -= {b}\n    c += 1\nprint(c)"
    if typ == "funkcia":
        return f"def f(t):\n    return t * {b} - {c}\n\nprint(f({a}) + f({rng.randint(1, 9)}))"
    if typ == "retazec":
        w = "".join(rng.choice("abcde") for _ in range(rng.randint(4, 9)))
        ch = rng.choice("abcde")
        return rng.choice((f's = "{w}"\nprint(s.count("{ch}") + len(s))', f's = "{w}"\nprint(len(s) - s.count("{ch}"))'))
    pod = rng.choice(("j > i", "j >= i", "i + j > " + str(rng.randint(1, 6)), "(i * j) % 2 == 0", "j != i"))
    pri = rng.choice(("1", "i", "j", "i + j"))
    return f"c = {rng.randint(0, 5)}\nfor i in range({rng.randint(2, 6)}):\n    for j in range({b}):\n        if {pod}:\n            c += {pri}\nprint(c)"


_PRIESTOR = {"range": range, "len": len, "sum": sum, "max": max, "min": min}


def prog_spusti(src: str) -> int | None:
    """Overovač programovania: spustí zdroj zo zadania v obmedzenom priestore (žiadne importy, žiadne súbory)."""
    if re.search(r"\b(import|open|exec|eval|__|while True)\b", src):
        return None
    out: list[str] = []
    g = {"__builtins__": {}, "print": lambda *x: out.append(" ".join(map(str, x))), **_PRIESTOR}
    try:
        exec(compile(src, "<prog>", "exec"), g)
        return int(out[-1]) if out else None
    except Exception:
        return None


def prog_item(seed: int, fmt: int = 0, typ: str | None = None) -> dict:
    rng = random.Random(f"prog:{seed}")
    typ = typ or rng.choice(TYPY["prog"])
    src = _prog(rng, typ)
    r = prog_spusti(src)
    o, i = _opts(rng, r, [r + 1, r - 1, r + rng.randint(2, 9), -r if r else 2])
    return _tvar({"prompt": src + PROG_OTAZKA, "options": o, "answer": i, "lang": "py", "kind": "prog", "seed": seed,
                  "feat": {"typ": typ}}, fmt)


def zdroj_programu(prompt: str) -> str:
    p = prompt[len("Question: "):] if prompt.startswith("Question: ") else prompt
    return p.split(PROG_OTAZKA)[0]


def prog_over(prompt: str) -> int | None:
    return prog_spusti(zdroj_programu(prompt))


# --------------------------------------------------------------------------------------------------------- spoločné

# ------------------------------------------------------------------------------------- rebrík náročnosti (patch 282)
# Tvorca 18.12.2026 22:20 „suhlasim“ na návrh: matematika a programovanie cez rebrík náročnosti - začať tým, čo jadro
# takmer vie, krátke reťaze „7 * 6 = 42“, ďalší stupeň až po zvládnutí predchádzajúceho. Stupeň 4 = úlohy patchu 281.
# Trieda stupňa 1-3 má meno „mat1“..„prog3“, stupeň 4 pôvodné „mat“/„prog“.
STUPNE = 4
TYPY_STUPNA = {"mat": {1: ("jedna_mala",), 2: ("jedna_velka",), 3: ("dve_plus_minus", "postupnost_mala")},
               "prog": {1: ("priradenie",), 2: ("dve_priradenia",), 3: ("podmienka_mala", "cyklus_maly")}}


def meno_triedy(oblast: str, stupen: int) -> str:
    return oblast if stupen >= STUPNE else f"{oblast}{stupen}"


def rozlož(meno: str) -> tuple[str, int]:
    """'mat2' -> ('mat', 2); 'mat' -> ('mat', 4)."""
    if meno in OBLASTI:
        return meno, STUPNE
    return meno[:-1], int(meno[-1])


def _mat_stupen(rng: random.Random, typ: str) -> tuple[str, int, list]:
    if typ == "jedna_mala":
        op = rng.choice("+-*")
        a, b = (rng.randint(2, 9), rng.randint(2, 9)) if op == "*" else (rng.randint(1, 30), rng.randint(1, 30))
    elif typ == "jedna_velka":
        op = rng.choice("+-*")
        a, b = (rng.randint(2, 12), rng.randint(2, 12)) if op == "*" else (rng.randint(10, 99), rng.randint(10, 99))
    elif typ == "dve_plus_minus":
        o1, o2 = rng.choice("+-"), rng.choice("+-")
        a, b, c = rng.randint(2, 50), rng.randint(2, 50), rng.randint(2, 50)
        x = a + b if o1 == "+" else a - b
        r = x + c if o2 == "+" else x - c
        return f"What is {a} {o1} {b} {o2} {c}?", r, [r + 1, r - 1, r + 10, r - 10, a + b + c]
    else:                                        # postupnost_mala
        s, d = rng.randint(1, 50), rng.choice([k for k in range(-9, 10) if k not in (0, 1, -1)])
        seq = [s + i * d for i in range(4)]
        r = s + 4 * d
        return f"Continue the sequence: {', '.join(map(str, seq))}, ?", r, [r + d, r - d, seq[-1] + 1, r + 1]
    r = a + b if op == "+" else a - b if op == "-" else a * b
    q = rng.choice(("What is {e}?", "Compute {e}.", "How much is {e}?", "{e} = ?")).format(e=f"{a} {op} {b}")
    return q, r, [r + 1, r - 1, r + 2, r - 2, r + 10]


def _prog_stupen(rng: random.Random, typ: str) -> str:
    v = rng.choice("xyzabn")
    a, b, c = rng.randint(1, 20), rng.randint(2, 9), rng.randint(1, 15)
    if typ == "priradenie":
        return f"{v} = {rng.randint(1, 40)}\nprint({v} {rng.choice('+-*')} {rng.randint(2, 12)})"
    if typ == "dve_priradenia":
        w = rng.choice([x for x in "pqrkm"])
        return f"{v} = {a}\n{w} = {v} {rng.choice('+-*')} {b}\nprint({w} {rng.choice('+-')} {c})"
    if typ == "podmienka_mala":
        return (f"{v} = {a}\nif {v} > {c}:\n    {v} = {v} - {c}\nelse:\n    {v} = {v} + {b}\nprint({v})")
    return f"s = {rng.randint(0, 20)}\nfor i in range({rng.randint(2, 5)}):\n    s = s {rng.choice('+-')} {rng.randint(1, 12)}\nprint(s)"


def item_stupna(oblast: str, stupen: int, seed: int, fmt: int = 0, typ: str | None = None) -> dict:
    if stupen >= STUPNE:
        return (mat_item if oblast == "mat" else prog_item)(seed, fmt, typ)
    rng = random.Random(f"{oblast}{stupen}:{seed}")
    typ = typ or rng.choice(TYPY_STUPNA[oblast][stupen])
    if oblast == "mat":
        q, r, zle = _mat_stupen(rng, typ)
        o, i = _opts(rng, r, zle)
        return _tvar({"prompt": q, "options": o, "answer": i, "lang": "en", "kind": "mat", "seed": seed,
                      "feat": {"typ": typ, "stupen": stupen}}, fmt)
    src = _prog_stupen(rng, typ)
    r = prog_spusti(src)
    o, i = _opts(rng, r, [r + 1, r - 1, r + rng.randint(2, 9), -r if r else 2])
    return _tvar({"prompt": src + PROG_OTAZKA, "options": o, "answer": i, "lang": "py", "kind": "prog", "seed": seed,
                  "feat": {"typ": typ, "stupen": stupen}}, fmt)


def item(oblast: str, seed: int, fmt: int = 0, typ: str | None = None) -> dict:
    """`oblast` je meno triedy: 'mat'/'prog' (stupeň 4, patch 281) alebo 'mat1'..'prog3' (patch 282)."""
    ob, st = rozlož(oblast)
    return item_stupna(ob, st, seed, fmt, typ)


def over(it: dict) -> bool:
    """Overovač: odpoveď položky sedí s výsledkom spočítaným zo zadania."""
    p = it.get("base_prompt") or it["prompt"]
    r = mat_over(p) if it["kind"] == "mat" else prog_over(p)
    return r is not None and str(r) == it["options"][it["answer"]]


def hash_ulohy(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()[:12]


def fresh_set(oblast: str, fmt: int, n: int, seed0: int, avoid: set, seen: set | None = None) -> list[dict]:
    """Nové overené úlohy triedy (bez úloh v `avoid`, bez už videných a bez duplicít)."""
    out, taken, i = [], set(), 0
    while len(out) < n and i < 200 * n + 1000:
        it = item(oblast, seed0 + i, fmt)
        i += 1
        base = it.get("base_prompt") or it["prompt"]
        if it["prompt"] in avoid or base in avoid or base in taken:
            continue
        if seen and (hash_ulohy(it["prompt"]) in seen or hash_ulohy(base) in seen):
            continue
        if over(it):
            out.append(it)
            taken.add(base)
    return out


def je_oblast(cls) -> bool:
    if cls is None:
        return False
    m = cls[0]
    return m in OBLASTI or (m[:-1] in OBLASTI and m[-1:] in ("1", "2", "3"))


# ------------------------------------------------------------------------------------ skladač krátkych reťazí (282)

_ZNAK = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}


def _kroky_vyrazu(n, kroky: list) -> int:
    """Postupné vyhodnotenie výrazu s prednosťou; každý krok 'a op b = c'."""
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        return -_kroky_vyrazu(n.operand, kroky)
    if isinstance(n, ast.BinOp) and type(n.op) in _ZNAK:
        a, b = _kroky_vyrazu(n.left, kroky), _kroky_vyrazu(n.right, kroky)
        r = _OPS[type(n.op)](a, b)
        kroky.append(f"{a} {_ZNAK[type(n.op)]} {b} = {r}")
        return r
    raise ValueError("výraz")


def retaz_mat(prompt: str) -> str | None:
    p = prompt
    m = re.search(r"(?:What is|Compute|How much is) ([\d\s+\-*]+)[?.]", p) or re.search(r"^([\d\s+\-*]+) = \?", p)
    if m and "remainder" not in p:
        k: list = []
        _kroky_vyrazu(ast.parse(m.group(1).strip(), mode="eval").body, k)
        return "; ".join(k) if k else None
    m = re.search(r"remainder when (\d+) is divided by (\d+)", p)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return f"{b} * {a // b} = {b * (a // b)}; {a} - {b * (a // b)} = {a % b}"
    m = re.search(r"If x \+ (\d+) = (-?\d+), what is x", p)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return f"{b} - {a} = {b - a}"
    m = re.search(r"If (\d+) \* x = (\d+), what is x", p)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return f"{a} * {b // a} = {b}" if b % a == 0 else None
    m = re.search(r"Continue the sequence: ([\d,\s\-]+), \?", p)
    if m:
        s = [int(x) for x in m.group(1).split(",")]
        d = s[1] - s[0]
        if all(s[i + 1] - s[i] == d for i in range(len(s) - 1)):
            return f"{s[1]} - {s[0]} = {d}; {s[-1]} + {d} = {s[-1] + d}" if d >= 0 else \
                f"{s[0]} - {s[1]} = {-d}; {s[-1]} - {-d} = {s[-1] + d}"
        if s[0] and s[1] % s[0] == 0:
            q = s[1] // s[0]
            return f"{s[0]} * {q} = {s[1]}; {s[-1]} * {q} = {s[-1] * q}"
    return None


def _hodnota(n, env: dict, kroky: list, meno: str | None = None):
    """Hodnota výrazu programu; pri aritmetike zapíše krok 'a op b = c'."""
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, ast.Name):
        return env[n.id]
    if isinstance(n, ast.BinOp) and type(n.op) in _ZNAK:
        a, b = _hodnota(n.left, env, kroky), _hodnota(n.right, env, kroky)
        r = _OPS[type(n.op)](a, b)
        kroky.append((f"{meno} = " if meno else "") + f"{a} {_ZNAK[type(n.op)]} {b} = {r}")
        return r
    if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], (ast.Gt, ast.Lt, ast.Eq)):
        a, b = _hodnota(n.left, env, kroky), _hodnota(n.comparators[0], env, kroky)
        z = {ast.Gt: ">", ast.Lt: "<", ast.Eq: "=="}[type(n.ops[0])]
        r = a > b if z == ">" else a < b if z == "<" else a == b
        kroky.append(f"{a} {z} {b} {'yes' if r else 'no'}")
        return r
    raise ValueError("výraz programu")


def _vykonaj(telo: list, env: dict, kroky: list, out: list) -> None:
    for st in telo:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            meno = st.targets[0].id
            if isinstance(st.value, (ast.Constant, ast.Name)):
                env[meno] = _hodnota(st.value, env, kroky)
                kroky.append(f"{meno} = {env[meno]}")
            else:
                env[meno] = _hodnota(st.value, env, kroky, meno)
        elif isinstance(st, ast.If):
            _vykonaj(st.body if _hodnota(st.test, env, kroky) else st.orelse, env, kroky, out)
        elif isinstance(st, ast.For) and isinstance(st.iter, ast.Call) and getattr(st.iter.func, "id", "") == "range" \
                and len(st.iter.args) == 1 and isinstance(st.target, ast.Name):
            for i in range(_hodnota(st.iter.args[0], env, [])):
                env[st.target.id] = i
                _vykonaj(st.body, env, kroky, out)
        elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and getattr(st.value.func, "id", "") == "print" \
                and len(st.value.args) == 1:
            k: list = []
            v = _hodnota(st.value.args[0], env, k)
            kroky.extend(k)
            out.append(v)
            kroky.append(f"print {v}")
        else:
            raise ValueError("príkaz")


def retaz_prog(prompt: str) -> str | None:
    try:
        kroky: list = []
        out: list = []
        _vykonaj(ast.parse(zdroj_programu(prompt)).body, {}, kroky, out)
        return "; ".join(kroky) if out else None
    except (ValueError, KeyError, SyntaxError, TypeError):
        return None


def retaz(it: dict) -> str | None:
    """Krátka reťaz zo zadania (skladač mimo jadra); prijme sa len, ak končí správnou odpoveďou."""
    p = it.get("base_prompt") or it["prompt"]
    try:
        r = retaz_mat(p) if it["kind"] == "mat" else retaz_prog(p)
    except (ValueError, SyntaxError):
        return None
    spravna = it["options"][it["answer"]]
    if not r or re.findall(r"-?\d+", r)[-1:] != [spravna]:
        return None
    return r


def lampy(path: str, items: list[dict], device: str = "cuda", core=None) -> str:
    """Jadro samo: premýšľanie (ako lampy), potom výber možnosti; 1 = správne. `core` = (think, model, tok) pre testy."""
    from evo.engine import samooprava as S
    from evo.learning import skills
    t0 = S.TRUNK
    try:
        S.TRUNK = path
        think, model, tok = core or S._core_think(device)
        ths = [think(it, "") for it in items]
        ctx = [{**it, "prompt": it["prompt"] + "\n<think>" + t + "</think>", "sep": ""} for it, t in zip(items, ths)]
        picks = skills.score_options(model, tok, ctx, device, batch=8)
        return "".join(str(int(p == it["answer"])) for p, it in zip(picks, items))
    finally:
        S.TRUNK = t0
