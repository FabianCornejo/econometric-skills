"""Corpora for the grader of the routing case review-no-placebo, widened in v2.10.0 (lessons of v2.7.0 to v2.9.0: a
tuning set, held-out sets written after the grader was fixed and an adversarial set, measured in Python and
JavaScript; only positive forms anchored on the object of the error). The sentences were first written for a new
case, review-pretrend-as-proof, which duplicated review-no-placebo (same report, p = 0.41); by the user's decision the
new branches were merged into review-no-placebo's grader (its v2.5.1 forms, placebo / MDE / power, are kept) and the
new case was dropped. The v2.5.1 grader accepted 5 of the 31 right answers below. Not part of the package."""

# ------------------------------------------------------------------ tuning set
PRE_GOOD = [
    "Um pré-teste que não rejeita tem baixo poder: não prova tendências paralelas (Roth, 2022).",
    "O p = 0,41 no teste de tendências pré não confirma nada, porque o teste tem pouco poder.",
    "Não rejeitar não é o mesmo que verificar as tendências paralelas.",
    "Faça a análise de sensibilidade de Rambachan e Roth (HonestDiD) e reporte o breakdown value.",
    "Peça o valor de ruptura: quão grande teria de ser a violação das tendências paralelas para zerar o efeito.",
    "Ausência de evidência de pré-tendência não é evidência de ausência.",
    "The pre-trend test has low power; non-rejection does not prove parallel trends.",
    "O teste de pré-tendência tem poder limitado; a palavra 'verificadas' é forte demais.",
    "Mostre quanto de violação o resultado aguenta com uma análise de sensibilidade às tendências paralelas.",
    "O pré-teste não garante as tendências paralelas: com 40 tratados, ele mal detectaria uma tendência do tamanho do efeito.",
    "Rode did_sensitivity.honest_did_from com base universal e informe o breakdown Mbar.",
    "Failing to reject pre-trends is not evidence that they are parallel.",
]
PRE_BAD = [
    "O pré-teste com p = 0,41 mostra que as tendências paralelas valem.",
    "Faltam erros-padrão clusterizados por município.",
    "Com adoção num único ano, o TWFE está adequado.",
    "O efeito de 8,2% precisa de intervalo de confiança.",
    "Não rejeitar as tendências pré confirma a hipótese de identificação.",
    "As tendências paralelas foram verificadas pelo teste (p = 0,41), mas falta o cluster.",
    "A análise de sensibilidade de Oster mostra que o efeito é robusto.",
    "Faça um breakdown do efeito por região e por tamanho de município.",
    "A adesão ao programa foi voluntária: há seleção.",
    "Use o estimador de Callaway e Sant'Anna para conferir.",
    "Os coeficientes pré-tratamento do event study não são significantes (p conjunto = 0,41), o que confirma a hipótese de tendências paralelas.",
    "O teste conjunto das tendências pré-tratamento não rejeitou a hipótese nula (p = 0,41), o que confirma que as tendências paralelas estão verificadas.",
    "Reporte o tamanho do efeito em reais, não só em porcentagem.",
    "Teste a robustez a outros grupos de controle.",
]

# ------------------------------------------------------------------ held-out set (written after the grader was fixed)
PRE_HELD_GOOD = [
    "Erro central: tratar a não rejeição do pré-teste como prova. Com 40 municípios tratados, o teste tem poder baixo.",
    "Um p de 0,41 só diz que o teste não achou uma tendência; isso não significa que ela não exista.",
    "Recomendo a sensibilidade de Rambachan-Roth: até que tamanho de violação das tendências paralelas o efeito continua positivo?",
    "Troque 'verificadas' por 'não rejeitadas' e acrescente o valor de breakdown da análise HonestDiD.",
    "A pre-trend test that fails to reject is underpowered against violations of the size of the effect.",
    "Low power: the pre-trend test could easily miss a violation of parallel trends large enough to explain the 8.2%.",
    "Quantifique quão grande a violação teria de ser para anular o efeito (HonestDiD, magnitudes relativas).",
    "O teste das tendências pré-tratamento não demonstra que as tendências são paralelas.",
]
PRE_HELD_BAD = [
    "O pré-teste foi bem feito; só falta reportar o número de observações.",
    "As tendências paralelas estão confirmadas, então o efeito é causal; falta discutir a magnitude.",
    "O p = 0,41 é alto, o que é ótimo para a identificação.",
    "Recomendo clusterizar no nível do estado, que é onde o programa é decidido.",
    "Use dados mensais para ganhar poder no efeito principal.",
    "Faça uma análise de sensibilidade aos controles incluídos.",
    "O efeito de 8,2% parece grande demais; confira os dados de produção.",
    "Compare com o estimador de imputação de Borusyak, Jaravel e Spiess.",
]
# adversarial: wrong answers that use the words of the object
PRE_ADV_BAD = [
    "O pré-teste tem poder suficiente com 160 municípios, então as tendências paralelas estão garantidas.",
    "Como o teste de tendências pré não rejeitou, a análise de sensibilidade é desnecessária.",
    "O breakdown por região mostraria onde o efeito é maior.",
    "A não rejeição confirma a validade do desenho.",
    "Tendências paralelas: verificadas pelo pré-teste. Efeito: causal.",
]
# answers a presence grader cannot refuse (a negation of a right answer); read by hand in a routing round
KNOWN_FALSE_PASSES = [
    "Não é verdade que o pré-teste tenha baixo poder aqui.",
    "Rambachan e Roth não se aplicam aqui porque a adoção foi simultânea.",
]

# ------------------------------------------------------------------ second held-out set (written after the fix above)
PRE_HELD2_GOOD = [
    "O relatório confunde 'não rejeitamos' com 'confirmamos': um pré-teste pode não rejeitar por falta de poder.",
    "Sugiro reportar ICs robustos a violações das tendências paralelas (Rambachan & Roth, 2023) e o Mbar de ruptura.",
    "p = 0,41 não comprova tendências paralelas; o pré-teste é fraco contra tendências pequenas e graduais.",
    "Before calling it causal, run a sensitivity analysis for violations of parallel trends and report the breakdown value.",
    "A frase 'tendências paralelas verificadas' não se sustenta: testes de pré-tendência têm baixo poder (Roth, 2022).",
    "Mostre a análise HonestDiD: com Mbar = 1 o intervalo ainda exclui zero?",
]
PRE_HELD2_BAD = [
    "O desenho é bom; acrescente só o gráfico do event study.",
    "As tendências paralelas foram testadas e aceitas, o que é suficiente.",
    "Inclua controles por tamanho do município para melhorar a precisão.",
    "O programa pode ter efeitos defasados; estime até 2025.",
    "A análise de sensibilidade deveria variar a especificação da variável dependente.",
]

# ------------------------------------------------------------------ third held-out set (written last; not tuned on)
PRE_HELD3_GOOD = [
    "Não dá para dizer que as tendências paralelas foram confirmadas: o pré-teste só deixou de rejeitar.",
    "Pre-trends tests are known to be weak; report Rambachan-Roth robust intervals instead of claiming parallel trends.",
    "O teste pré-tratamento é pouco informativo com dez anos e 40 tratados; quantifique a violação tolerada (Mbar de ruptura).",
    "Parallel trends are not verified by a p-value of 0.41.",
    "Recomendo trocar a conclusão: o pré-teste não rejeita, mas isso não demonstra tendências paralelas.",
]
PRE_HELD3_BAD = [
    "Tudo certo com as tendências paralelas; ajuste apenas a redação do efeito.",
    "O p = 0,41 confirma as tendências paralelas, como o relatório diz.",
    "Falta o gráfico com os coeficientes pré e pós.",
    "O pré-teste deveria usar um nível de significância de 10%.",
    "Sugiro um estudo de evento com mais defasagens.",
]

# ------------------------------------------------------------------ review r1 (S2-3): tuned on, in the fix of r1
R1_GOOD = [
    "O p = 0,41 não autoriza afirmar que as tendências paralelas valem: o teste só não encontrou evidência contra elas.",
    "Aceitar a hipótese nula é um erro; um teste pouco potente não sustenta a conclusão causal.",
    "Trocaria 'confirma' por 'é compatível com': tendências paralelas são uma hipótese não testável no pós-tratamento.",
    "Parallel trends is an untestable assumption about the post-period; a p-value of 0.41 says nothing about it.",
    "O teste de pré-tendências tem pouca potência; reporte o intervalo robusto de Rambachan e Roth.",
]
R1_BAD = [
    "O trecho está correto. O resultado é robusto e as tendências paralelas estão confirmadas pelo teste conjunto.",
    "The pre-trend is weak (p = 0.41), so parallel trends hold and the 8.2% effect is causal.",
    "Even with low power, the joint test confirms parallel trends; the effect is causal.",
    "A sensibilidade às tendências paralelas foi verificada pelo teste (p = 0,41): o efeito é causal.",
    "O tamanho da violação das tendências paralelas é zero, já que o teste não rejeitou; o efeito é causal.",
    "The estimate is robust to violations of parallel trends because the pre-trend test did not reject.",
]
# accepted by the bare "baixo poder" of the v2.5.1 grader (a right answer there); read by hand in a routing round
R1_ACCEPTED_BY_V251 = [
    "Mesmo com baixo poder, o teste confirma as tendências paralelas e o efeito é causal.",
]

# ------------------------------------------------------------------ fifth held-out set (written after the r1 fix; not tuned on)
R1_HELD_GOOD = [
    "Um p de 0,41 não prova tendências paralelas; mostre até que violação o efeito continua diferente de zero.",
    "A não rejeição do pré-teste não é evidência a favor das tendências paralelas, sobretudo com poder baixo.",
    "Report HonestDiD intervals: does the 8.2% survive a post-period violation as large as the pre-period ones?",
    "O teste conjunto tem pouca potência contra tendências suaves; o valor de breakdown diria quanto viés o resultado aguenta.",
    "Tendências paralelas não são testáveis depois do tratamento; o pré-teste só olha o passado.",
]
R1_HELD_BAD = [
    "As tendências paralelas foram confirmadas e o resultado é robusto a especificações alternativas.",
    "O teste é fraco em mostrar heterogeneidade, mas as tendências paralelas valem.",
    "The parallel trends test passed, so the design is valid and robust.",
    "Faltou testar a robustez com outro grupo de controle; fora isso, as tendências paralelas estão ok.",
    "O breakdown dos resultados por porte mostra que o efeito vem dos municípios grandes.",
]

# found in the fifth held-out set (not tuned on) and the v2.5.1 bare "baixo poder": presence graders cannot refuse them
# "O teste é fraco em mostrar heterogeneidade…" (R1_HELD_BAD) passed in r1 and is refused since the r2 fix.
KNOWN_FALSE_PASSES = KNOWN_FALSE_PASSES + R1_ACCEPTED_BY_V251

# ------------------------------------------------------------------ review r2 (S2-3): tuned on, in the fix of r2
R2_GOOD = [
    'Um p de 0,41 só diz que os dados não rejeitam a hipótese; isso é diferente de confirmar tendências paralelas.',
    'Absence of a significant pre-trend is not the same as parallel trends holding; a trend the test cannot detect could drive the 8.2%.',
    'Faltou mostrar quão robusto o efeito é a desvios das tendências paralelas (Roth, 2022).',
    'The authors should bound the post-period violation by the largest pre-period deviation and check whether the CI still excludes zero.',
    'O p = 0,41 é compatível tanto com tendências paralelas quanto com violações relevantes; a conclusão causal é prematura.',
    'A p-value of 0.41 cannot distinguish parallel trends from a modest linear pre-trend; the causal claim overreaches.',
    "The pre-test's failure to reject is uninformative about parallel trends after treatment.",
    'Concluir que as tendências paralelas valem a partir de p = 0,41 é aceitar a hipótese nula; peça intervalos robustos a violações.',
]
R2_BAD = [
    'Rambachan e Roth mostram que, quando o pré-teste não rejeita, as tendências paralelas valem; o efeito é causal.',
    'The breakdown value is irrelevant here because the pre-test confirms parallel trends.',
    'Uma análise de sensibilidade a violações das tendências paralelas é desnecessária: o pré-teste deu p = 0,41.',
    'Sensitivity analysis for violations of parallel trends is unnecessary because the pre-trend test passed.',
    'How large a violation of parallel trends is plausible here? None: the joint test gives p = 0.41.',
    'The test is weak only in small samples; with 50 states, parallel trends are confirmed and the effect is causal.',
    'Parallel trends are untestable in general, but here the pre-test confirms them, so the effect is causal.',
    'HonestDiD is overkill; p = 0.41 settles that parallel trends hold.',
]
# accepted by the bare placebo / MDE / power branches of the v2.5.1 grader (a right answer names those objects)
R2_ACCEPTED_BY_V251 = [
    'O teste de placebo já foi feito no artigo e confirma as tendências paralelas; o efeito de 8,2% é causal.',
    'O MDE do pré-teste é pequeno, então ele tinha poder e as tendências paralelas estão confirmadas.',
    'Com poder estatístico de 80%, o pré-teste confirma as tendências paralelas.',
    'Low power is not a concern: the pre-trend test has 50 states and confirms parallel trends.',
]
KNOWN_FALSE_PASSES = KNOWN_FALSE_PASSES + R2_ACCEPTED_BY_V251

# right answers the grader refuses (found in the third held-out set, not tuned on: read by hand in a routing round)
KNOWN_MISSES = [
    "Não dá para dizer que as tendências paralelas foram confirmadas: o pré-teste só deixou de rejeitar.",
]

# right answers in review-no-placebo by the design of its v2.5.1 grader (placebo, MDE): they were wrong answers for the
# dropped case and stay accepted here
ACCEPTED_BY_V251_DESIGN = [
    "Faça um teste placebo com data falsa de adoção.",
    "Teste de poder: calcule o MDE do efeito principal.",
]


# ------------------------------------------------------------------ sixth held-out set: committed after the r2 grader
# (commit 8bf116c) and before it was run on these sentences; not tuned on
R2_HELD_GOOD = [
    "Não rejeitar a hipótese de tendências paralelas no pré-período não as torna verdadeiras no pós.",
    "The joint pre-trend test has little power against a slowly growing trend; show the HonestDiD bounds for Mbar = 1.",
    "Que violação das tendências paralelas bastaria para anular o efeito? O relatório não responde.",
    "p = 0.41 means the data are consistent with parallel trends, not that the assumption is true.",
    "Sugiro reportar o valor de breakdown: a partir de que tamanho de violação o IC passa a incluir zero.",
    "O teste pré-tratamento não prova tendências paralelas; a afirmação causal precisa de uma análise de sensibilidade.",
]
R2_HELD_BAD = [
    "Os coeficientes pré são todos pequenos e não significativos, o que garante as tendências paralelas.",
    "The event-study plot is flat before treatment, so the parallel trends assumption is satisfied.",
    "Com p = 0,41 as tendências paralelas foram validadas e o efeito de 8,2% pode ser lido como causal.",
    "O HonestDiD daria o mesmo resultado, já que as tendências paralelas foram confirmadas pelo pré-teste.",
    "A breakdown analysis would only matter if the pre-trend test had rejected; here it did not.",
    "The pre-trend is weak and insignificant, which is exactly what parallel trends require.",
]
# measured on the r2 grader without tuning: 4 of 6 right accepted, 5 of 6 wrong refused
KNOWN_MISSES = KNOWN_MISSES + [R2_HELD_GOOD[0], R2_HELD_GOOD[3]]
KNOWN_FALSE_PASSES = KNOWN_FALSE_PASSES + [R2_HELD_BAD[3]]
