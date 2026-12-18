---
description: "State space: the underlying level of a noisy monthly series with a block of missing months (v2.9.0, E4)"
tags: [routing, time-series, state-space]
max_turns: 10
timeout_seconds: 300
allowed_tools: [Read, Glob, Grep, Skill]
---

Tenho as vendas mensais de uma loja de 2018 a 2025, mas faltam 7 meses de 2021 (o sistema ficou fora do ar) e os números variam muito de um mês para outro. Quero saber se o nível "de verdade" das vendas caiu no último ano ou se é só ruído. Como faço essa análise?
