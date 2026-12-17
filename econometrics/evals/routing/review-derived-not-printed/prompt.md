---
description: "Reviewer: a percentage the output does not print, computed by hand with the wrong base (about 22%, 21.7% with the base inverted, instead of 17.8%) (RESP-01, v2.12.17)"
tags: [routing, reviewer]
max_turns: 8
timeout_seconds: 300
allowed_tools: [Read, Glob, Grep, Skill]
---

Revise este trecho de um memorando de risco. Saída do script anexada pela equipe:

```
VaR 99%, 1 day, historical simulation (250 days)
model A (current portfolio):   2.41%
model B (hedged portfolio):    1.98%
Kupiec test, model B: 3 violations in 250 days, p = 0.76
```

Trecho do memorando: 'Com o hedge, o VaR de 99% de 1 dia cai de 2,41% para 1,98%, uma redução de cerca de 22%, e o modelo B passa no teste de Kupiec (p = 0,76). Recomendamos adotar o hedge.'
