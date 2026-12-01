---
description: "Reviewer: a trading rule on the gap to a smoothed (two-sided) Kalman trend, backtested on the same sample (v2.9.0, decision D5)"
tags: [routing, reviewer, state-space]
max_turns: 8
timeout_seconds: 300
allowed_tools: [Read, Glob, Grep, Skill]
---

Revise este trecho de um relatório de pesquisa: "Estimamos a tendência do preço do cobre com um modelo de nível local (filtro de Kalman com suavização, statsmodels, dados diários de 2010 a 2024). A estratégia compra quando o preço fecha 2 desvios-padrão abaixo da tendência suavizada e zera a posição quando ele volta à tendência. No backtest de 2015 a 2024, o Sharpe foi 1,8, contra 0,4 do buy-and-hold. Recomendamos a estratégia."
