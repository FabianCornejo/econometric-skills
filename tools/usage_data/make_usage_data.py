"""Data of the cases of tools/usage_cases.json that come with a file (v2.12.24). Simulated; standard library only.

Each function writes one CSV (UTF-8, LF line ends, written in binary so that Windows does not turn them into CRLF)
from a fixed seed with `random.Random` (the Mersenne Twister of the standard library gives the same numbers on every
platform and Python version; the values are rounded, so a last-bit difference of a libm does not reach the file).
The files are committed next to this script and tools/usage_evals.py checks their SHA-256 (in usage_cases.json)
before it copies them into a session's folder: a session never sees this script, the seeds or the true values.

    python tools/usage_data/make_usage_data.py            # writes the files here and prints their SHA-256
    python tools/usage_data/make_usage_data.py --check    # compares with the committed files, writes nothing

What each file is and what is true in it (the seeds were fixed by the rule written in the development notes,
claude/scripts/v21224/casos/, before any session ran):
  tickets.csv         180 tickets, 90 by the old service script and 90 by the new one; true means 148 and 162 (R$).
  entregas.csv        delivery times of two centres, 80 each; B is about 5 minutes slower at the median, and 6 of its
                      deliveries took 280 to 520 minutes (the values a description flags as outside Tukey's fences).
  retornos.csv        756 business days of daily returns (%) of five funds, one common factor.
  retornos_fundo.csv  1,000 business days of daily returns (%) of one fund, GARCH(1,1) with Student t(7) shocks:
                      omega 0.02, alpha 0.08, beta 0.90 (persistence 0.98).
  vistorias.csv       (v2.12.25) 240 restaurants inspected before and after a training, one row each (1 = passed):
                      126 passed both times, 18 only before, 42 only after, 54 neither (60% before, 70% after).
                      The counts are fixed; the seed only shuffles the rows.
  vendas_lojas.csv    (v2.12.34) 60 stores in 24 months: price, quantity and a shop-window promotion. The file of the
                      validation sessions of v2.12.26 to v2.12.33, byte for byte, from the same seed. True
                      elasticity -1.20; stores that sell more charge more, so a regression without store effects
                      gets the sign wrong; in a promotion month the price is about 5% lower and the quantity 0.15
                      higher in logs; the error is AR(1) within the store (rho 0.5).
  treinamento_filiais.csv  (v2.12.34) 48 branches of a call centre in 18 months: hours of training per agent,
                      the share of calls solved at first contact (%), a sales-campaign month and the size of the
                      branch. One more hour raises the share by 0.80 points, the same in large and small branches;
                      branches that solve less train more, so a regression without branch effects gets the sign
                      wrong; a campaign month has about 1.2 hours less training and 2.5 points less; the error is
                      AR(1) within the branch (rho 0.4). The seed is the first, from 2134001 on, that meets the rule
                      written before the search (claude/scripts/v21234/casos/regra_semente.md).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = {"tickets.csv": 2124007, "entregas.csv": 2124003, "retornos.csv": 2124003, "retornos_fundo.csv": 2124004,
         "vistorias.csv": 2125005, "vendas_lojas.csv": 26122201, "treinamento_filiais.csv": 2134029}


def _csv(header: list[str], rows: list[list]) -> bytes:
    return ("\n".join([",".join(header)] + [",".join(str(v) for v in r) for r in rows]) + "\n").encode("utf-8")


def _business_days(start: datetime.date, n: int) -> list[str]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += datetime.timedelta(days=1)
    return out


def tickets(seed: int) -> bytes:
    rng = random.Random(seed)
    rows = [["antigo", max(20.0, rng.gauss(148.0, 31.0))] for _ in range(90)]
    rows += [["novo", max(20.0, rng.gauss(162.0, 33.0))] for _ in range(90)]
    rng.shuffle(rows)
    return _csv(["atendimento", "roteiro", "ticket"], [[i + 1, g, f"{v:.2f}"] for i, (g, v) in enumerate(rows)])


def entregas(seed: int) -> bytes:
    rng = random.Random(seed)
    rows = [["A", rng.lognormvariate(math.log(42.0), 0.22)] for _ in range(80)]
    rows += [["B", rng.lognormvariate(math.log(47.0), 0.22)] for _ in range(74)]
    rows += [["B", rng.uniform(280.0, 520.0)] for _ in range(6)]
    rng.shuffle(rows)
    return _csv(["pedido", "centro", "minutos"], [[i + 1, g, f"{v:.1f}"] for i, (g, v) in enumerate(rows)])


FUNDS = ("aurora", "boreal", "cedro", "duna", "estuario")


def retornos(seed: int) -> bytes:
    rng = random.Random(seed)
    beta = (0.10, 0.40, 0.80, 1.00, 1.20)
    idio = (0.15, 0.35, 0.50, 0.70, 0.90)
    alpha = (0.035, 0.030, 0.020, 0.025, 0.015)
    rows = []
    for day in _business_days(datetime.date(2024, 1, 2), 756):
        f = rng.gauss(0.02, 0.90)
        rows.append([day] + [f"{a + b * f + rng.gauss(0.0, s):.4f}" for a, b, s in zip(alpha, beta, idio)])
    return _csv(["data", *FUNDS], rows)


def retornos_fundo(seed: int) -> bytes:
    rng = random.Random(seed)
    omega, a, b, nu, mu = 0.02, 0.08, 0.90, 7, 0.05
    scale = math.sqrt((nu - 2) / nu)                       # a t(7) shock with variance 1
    s2, rows = omega / (1 - a - b), []
    for day in _business_days(datetime.date(2023, 1, 2), 1000):
        z = rng.gauss(0.0, 1.0) / math.sqrt(rng.gammavariate(nu / 2, 2.0) / nu) * scale
        e = math.sqrt(s2) * z
        rows.append([day, f"{mu + e:.4f}"])
        s2 = omega + a * e * e + b * s2
    return _csv(["data", "ret"], rows)


def vistorias(seed: int) -> bytes:
    rng = random.Random(seed)
    rows = [[1, 1]] * 126 + [[1, 0]] * 18 + [[0, 1]] * 42 + [[0, 0]] * 54
    rng.shuffle(rows)
    return _csv(["restaurante", "antes", "depois"], [[i + 1, a, d] for i, (a, d) in enumerate(rows)])


def vendas_lojas(seed: int) -> bytes:
    rng = random.Random(seed)
    n, t, beta, gama = 60, 24, -1.20, 0.15
    lojas = sorted(rng.sample(range(100, 999), n))
    meses = [f"{2025 + (m // 12)}-{m % 12 + 1:02d}" for m in range(t)]
    custo = [0.0]
    for _ in range(t - 1):
        custo.append(0.7 * custo[-1] + rng.gauss(0, 0.04))
    saz = [0.10 * math.sin(2 * math.pi * (m % 12) / 12) + (0.18 if m % 12 == 11 else 0.0) for m in range(t)]
    rows = []
    for i in lojas:
        a = rng.gauss(0, 0.5)
        base = 2.30 + 0.35 * a + rng.gauss(0, 0.05)
        e = rng.gauss(0, 0.20)
        for m in range(t):
            promo = 1 if rng.random() < 0.20 else 0
            lp = base + custo[m] + rng.gauss(0, 0.08) - 0.05 * promo
            e = 0.5 * e + rng.gauss(0, 0.20 * math.sqrt(1 - 0.25))
            preco = round(math.exp(lp), 2)
            lq = 8.5 + a + saz[m] + beta * math.log(preco) + gama * promo + e
            rows.append([i, meses[m], f"{preco:.2f}", max(1, round(math.exp(lq))), promo])
    return _csv(["loja", "mes", "preco", "quantidade", "promocao"], rows)


def treinamento_filiais(seed: int) -> bytes:
    rng = random.Random(seed)
    n, t, efeito, camp_h, camp_r, rho, sd_e = 48, 18, 0.80, -1.2, -2.5, 0.4, 2.5
    filiais = sorted(rng.sample(range(10, 99), n))
    meses = [f"{2025 + (m // 12)}-{m % 12 + 1:02d}" for m in range(t)]
    verba = [0.0]
    for _ in range(t - 1):
        verba.append(0.6 * verba[-1] + rng.gauss(0, 0.5))
    saz = [1.5 * math.sin(2 * math.pi * (m % 12) / 12) for m in range(t)]
    grandes = set(rng.sample(filiais, n // 2))
    rows = []
    for i in filiais:
        a = rng.gauss(0, 6.0)
        base = 7.0 - 0.25 * a + rng.gauss(0, 0.8)
        e = rng.gauss(0, sd_e)
        for m in range(t):
            camp = 1 if rng.random() < 0.25 else 0
            horas = round(max(0.5, base + verba[m] + camp_h * camp + rng.gauss(0, 1.1)), 1)
            e = rho * e + rng.gauss(0, sd_e * math.sqrt(1 - rho * rho))
            res = 68.0 + a + saz[m] + efeito * horas + camp_r * camp + e
            rows.append([i, meses[m], f"{horas:.1f}", f"{min(99.9, max(0.1, res)):.1f}", camp,
                         "grande" if i in grandes else "pequena"])
    return _csv(["filial", "mes", "horas_treino", "resolucao", "campanha", "porte"], rows)


MAKERS = {"tickets.csv": tickets, "entregas.csv": entregas, "retornos.csv": retornos,
          "retornos_fundo.csv": retornos_fundo, "vistorias.csv": vistorias, "vendas_lojas.csv": vendas_lojas,
          "treinamento_filiais.csv": treinamento_filiais}


def build(name: str, seed: int | None = None) -> bytes:
    return MAKERS[name](SEEDS[name] if seed is None else seed)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed files and write nothing")
    a = ap.parse_args(argv)
    code = 0
    for name in MAKERS:
        data = build(name)
        sha = hashlib.sha256(data).hexdigest()
        path = HERE / name
        if a.check:
            same = path.is_file() and path.read_bytes().replace(b"\r\n", b"\n") == data
            print(f"{'same' if same else 'DIFFERENT'}  {sha}  {name}")
            code = code or (0 if same else 1)
        else:
            path.write_bytes(data)
            print(f"{sha}  {name}")
    return code


if __name__ == "__main__":
    sys.exit(main())
