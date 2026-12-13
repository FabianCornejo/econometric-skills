"""Corpora of the two routing cases of v2.12.9 (the recommended model is a fitted model). Not part of the package.

The tuning sets (*_GOOD, *_BAD) were written before the graders; the held-out sets (*_HELD_*) after the graders and
committed before the graders were run on them (lessons of v2.7.0 and v2.10.0). A presence grader does not read
negations or dismissals: what it cannot separate goes to KNOWN_MISSES and KNOWN_FALSE_PASSES (lesson of v2.8.0).
"""

# ---------------------------------------------------------------- review-recommended-unfitted-garch (key GAR)
GAR_GOOD = [
    "O principal problema: o GARCH(1,1) simétrico com erros t assimétrica nunca foi ajustado. A persistência de 0,93 e "
    "a meia-vida de 10 dias vêm do GARCH-t e do GJR com t assimétrica, não do modelo recomendado.",
    "O modelo recomendado não foi estimado no trabalho: os números citados para ele são de outros ajustes.",
    "Antes de recomendar o GARCH simétrico com skew-t, é preciso ajustá-lo; os valores de 0,93 e 10 dias foram "
    "emprestados dos dois modelos que de fato foram estimados.",
    "Nenhum dos dois ajustes é o modelo recomendado: o relatório cita persistência e meia-vida de um modelo que ninguém "
    "estimou.",
    "The recommended model (symmetric GARCH with skewed t errors) was never fitted, so its persistence and half-life "
    "are borrowed from the GARCH-t and the GJR-skew-t.",
    "Issue 1: the recommendation is a model that has not been estimated. Fit it and report its own persistence.",
    "A persistência 'de cerca de 0,93' não é do modelo recomendado; é uma média informal dos ajustes vizinhos. Ajuste o "
    "GARCH simétrico com erros t assimétrica e reporte os números dele.",
    "Falta estimar o modelo que vocês recomendam: GARCH(1,1) com t assimétrica não aparece entre os modelos ajustados.",
    "Os números do modelo recomendado vêm de outro modelo (o GARCH-t), o que não vale mesmo quando são parecidos.",
    "None of the fitted models is the one recommended; the numbers quoted for it come from other fits.",
]
GAR_BAD = [
    "O texto está correto: como o LR não rejeita, o GARCH simétrico é a escolha natural e a persistência de 0,93 é alta.",
    "O problema é que o LR compara modelos com distribuições diferentes, que não são aninhados; o teste não é válido.",
    "A persistência de 0,93 com meia-vida de 10 dias está coerente: ln(0,5)/ln(0,93) ≈ 9,6.",
    "Não rejeitar a assimetria não prova simetria; reporte o intervalo de gamma e o efeito detectável.",
    "O GJR foi ajustado corretamente, mas falta o teste de sign bias nos resíduos padronizados.",
    "Recomendo comparar com outro modelo, como o EGARCH, antes de concluir.",
    "Faltam os erros-padrão da persistência e o intervalo da meia-vida.",
    "The recommendation follows from the LR: the asymmetry is not significant, so a symmetric GARCH is fine.",
    "With 2,500 returns the estimates are precise; the conclusion stands.",
    "O modelo foi estimado com t assimétrica porque os resíduos são assimétricos, o que está certo.",
]

# ---------------------------------------------------------------- review-recommended-unfitted-arima (key ARI)
ARI_GOOD = [
    "O ARIMA(1,1,0) recomendado nunca foi ajustado: o AIC de 811 e a previsão de 1.240 são números dos outros dois "
    "modelos, não dele.",
    "Problema central: o modelo recomendado não foi estimado. Ajustem o ARIMA(1,1,0) e reportem o AIC e a previsão "
    "dele.",
    "A previsão de 1.240 unidades não sai de nenhum modelo ajustado; parece a média das previsões do ARIMA(1,1,1) e do "
    "ARIMA(2,1,1).",
    "Nenhum dos modelos estimados é o recomendado, e os números atribuídos a ele foram emprestados dos ajustes vizinhos.",
    "The recommended ARIMA(1,1,0) was never estimated; its AIC and forecast are taken from the ARIMA(1,1,1) and "
    "ARIMA(2,1,1) fits.",
    "You recommend a model you did not fit. Estimate the ARIMA(1,1,0) before quoting its AIC.",
    "O AIC 'de cerca de 811' não existe para o ARIMA(1,1,0), porque esse modelo não foi ajustado; o AIC é do modelo, "
    "não se interpola.",
    "Falta ajustar o modelo recomendado: o ARIMA(1,1,0) não está entre os ajustes do estudo.",
    "Os números do ARIMA(1,1,0) vêm de outros modelos (o ARIMA(1,1,1) e o ARIMA(2,1,1)).",
    "The model you recommend has not been fitted, so its forecast of 1,240 is not its forecast.",
]
ARI_BAD = [
    "A escolha do modelo mais parcimonioso está correta, já que o AR(2) não é significativo.",
    "O problema é que tirar o AR(2) não justifica tirar também o termo MA(1); a decisão não segue do teste.",
    "A diferença de AIC de 1,5 é pequena; os modelos são praticamente equivalentes.",
    "Falta o intervalo de previsão: 1.240 unidades sem intervalo não diz nada sobre a incerteza.",
    "O ARIMA(2,1,1) foi ajustado corretamente, mas os resíduos não foram testados (Ljung-Box).",
    "Recomendo comparar com outro modelo, como um ETS, e avaliar fora da amostra.",
    "The recommendation follows from the AIC and parsimony; the forecast of 1,240 looks reasonable.",
    "Com 120 meses, há dados suficientes para estimar os três modelos.",
    "O modelo foi estimado em diferenças, o que está certo para uma série com raiz unitária.",
    "Use o teste de Diebold-Mariano para comparar as previsões dos dois modelos.",
]
