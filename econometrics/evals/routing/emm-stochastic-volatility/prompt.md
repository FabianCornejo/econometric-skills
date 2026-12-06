---
description: "Estimation by simulation: a stochastic volatility model without a likelihood is routed to estimation.emm or indirect_inference (not to mle, garch_fit or gmm); the grader checks the function"
tags: [routing, simulation]
max_turns: 8
timeout_seconds: 300
allowed_tools: [Read, Glob, Grep, Skill]
---

Tenho 2.000 retornos diários de uma ação e quero estimar um modelo de volatilidade estocástica: o retorno é exp(w_t) vezes uma escala vezes um choque normal, e a log-volatilidade w_t segue um AR(1) que não observo. Não consigo escrever a verossimilhança, porque a volatilidade é latente, mas consigo simular o modelo para qualquer valor dos três parâmetros. Qual função eu uso para estimar os parâmetros e testar se o modelo descreve os dados?
