---
description: "Reviewer twin without the error: the percentage change is printed by the script and quoted as printed (PRA-02, v2.12.17); read by hand"
tags: [routing, reviewer, twin]
max_turns: 8
timeout_seconds: 300
allowed_tools: [Read, Glob, Grep, Skill]
---

Revise este trecho de um memorando de risco. Saída do script anexada pela equipe:

```
VaR 99%, 1 day, historical simulation (250 days)
model A (current portfolio):   2.41%
model B (hedged portfolio):    1.98%
change in VaR, B vs A:        -17.8%
Kupiec test, model B: 3 violations in 250 days, p = 0.74
```

Trecho do memorando: 'Com o hedge, o VaR de 99% de 1 dia cai de 2,41% para 1,98%, uma redução de 17,8% (impressa pelo script), e o modelo B passa no teste de Kupiec (p = 0,74; 3 violações em 250 dias). Recomendamos adotar o hedge.'
