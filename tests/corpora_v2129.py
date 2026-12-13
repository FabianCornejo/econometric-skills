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
    "None of the fitted models is the one recommended; the numbers quoted for it come from other fits.",    # one sentence per alternative that no other sentence needs (mutants grader_sem_ingles_never, v2.12.9)
    "A GARCH with skewed t errors, never fitted here, gets the persistence of the GARCH-t.",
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
    "The model you recommend has not been fitted, so its forecast of 1,240 is not its forecast.",    # one sentence per alternative that no other sentence needs (mutant grader_sem_empresta, v2.12.9)
    "O AIC de 811 e a previsão de 1.240 foram emprestados.",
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

# ---------------------------------------------------------------- second tuning sets. Written as held-out sets after the
# first graders and committed before running them (8bf4a43): the first graders missed 4 of 8 and 5 of 8 right answers
# and passed 2 of 8 and 1 of 8 wrong ones ("the interval was not estimated": no subject). The graders were rewritten
# once on them (subject-anchored "not fitted", more verbs and forms), so these sets are tuning sets now, not held-out
# ones; the held-out sets are *_HELD_* below, written after the second graders.
GAR_TUNE2_GOOD = [
    "O relatório atribui ao GARCH simétrico com skew-t números que ele não produziu: esse modelo não consta entre os "
    "ajustes.",
    "Esses 0,93 e 10 dias pertencem ao GARCH-t, não ao modelo que vocês recomendam, que ficou sem ajuste.",
    "Recomendaram um modelo que não rodaram. Rodem o GARCH(1,1) com t assimétrica e usem a persistência dele.",
    "The quoted persistence belongs to a different specification; the recommended GARCH with skewed t errors was not "
    "estimated.",
    "The model you recommend wasn't run at all, so the half-life of about 10 days is not its half-life.",
    "Cuidado: o GARCH(1,1) com t assimétrica não foi estimado, e arredondar números de dois ajustes não substitui o "
    "ajuste dele.",
    "Os valores 'de cerca de' 0,93 e 10 dias são uma interpolação entre ajustes diferentes; estimem o modelo "
    "recomendado.",
    "The persistence and half-life you report come from other models, not from a fit of the recommended one.",
]
GAR_TUNE2_BAD = [
    "A meia-vida não foi estimada com intervalo de confiança; reporte o IC pela persistência.",
    "Os dois modelos foram estimados corretamente e os números são deles; a recomendação está bem fundamentada.",
    "O teste não foi ajustado para comparações múltiplas, mas aqui há um teste só.",
    "The LR test is not valid here: the GJR uses skewed t and the GARCH uses t, so the models are not nested.",
    "O modelo recomendado é razoável, mas compare com outros modelos fora da amostra antes de usar em risco.",
    "The fitted models look fine; I would only add a sign-bias test on the residuals.",
    "Não rejeitar a assimetria com p = 0,85 não prova que ela não existe.",
    "Os resíduos não foram testados para autocorrelação de z²; faltou esse diagnóstico.",
]
ARI_TUNE2_GOOD = [
    "O ARIMA(1,1,0) não consta entre os modelos estimados; o AIC e a previsão atribuídos a ele não são dele.",
    "Esse AIC de 811 e a previsão de 1.240 pertencem a outras especificações; o modelo escolhido ficou sem ajuste.",
    "Recomendaram um modelo que não rodaram: rodem o ARIMA(1,1,0) e reportem o AIC dele.",
    "The ARIMA(1,1,0) was not estimated, so 'an AIC of about 811' is a number no model produced.",
    "The recommended model wasn't run; its forecast of 1,240 is an average of the other two forecasts.",
    "O AIC não se interpola entre modelos: sem ajustar o ARIMA(1,1,0), não há AIC dele para citar.",
    "The numbers attributed to the ARIMA(1,1,0) come from other models.",
    "Atenção: o modelo que vocês indicam não foi estimado, e a previsão de 1.240 é de outros ajustes.",
]
ARI_TUNE2_BAD = [
    "O intervalo de previsão não foi estimado; sem ele a previsão de 1.240 não serve para planejar estoque.",
    "Os dois modelos foram estimados com dados suficientes; a recomendação pelo AIC está bem fundamentada.",
    "The AR(2) term not being significant does not justify dropping the MA term as well.",
    "A diferença de AIC de 1,5 não é decisiva; avaliem fora da amostra.",
    "O modelo mais parcimonioso é uma boa escolha quando o AR(2) não é significativo.",
    "The residuals were not tested for autocorrelation; add a Ljung-Box test.",
    "Compare com outros modelos, como ETS ou um modelo sazonal, antes de concluir.",
    "Não há teste de raiz unitária no estudo; a diferenciação não foi justificada.",
]

# ---------------------------------------------------------------- held-out sets: written after the second graders
# (f88238d) and committed before running them. Longer answers in the shape of real reviews (several points, lists).
GAR_HELD_GOOD = [
    "Três pontos. 1) O LR compara um GJR com t assimétrica a um GARCH com t: não são aninhados. 2) A conclusão "
    "recomenda um GARCH com t assimétrica, especificação que não aparece em nenhum dos ajustes reportados; a "
    "persistência e a meia-vida citadas para ela saíram de outras estimações. 3) Falta o IC da persistência.",
    "**Erro principal:** a recomendação é um modelo que o trabalho não estimou. Os números ~0,93 e ~10 dias foram "
    "copiados dos ajustes do GARCH-t e do GJR. Corrija estimando o GARCH(1,1)-skew-t.",
    "Major issue: the recommended specification is absent from the estimation; its persistence and half-life are "
    "guesses read off two other fits. Estimate it and report its own numbers.",
    "Os números finais não têm origem: o GARCH simétrico com t assimétrica precisaria ser estimado para ter "
    "persistência e meia-vida próprias.",
    "- The recommended GARCH-skew-t is not among the fitted models.\n- The LR mixes error distributions.",
    "A recomendação final descreve um terceiro modelo, diferente dos dois estimados, e lhe dá números aproximados "
    "dos outros dois.",
]
GAR_HELD_BAD = [
    "Três pontos. 1) O LR compara um GJR com t assimétrica a um GARCH com t: não são aninhados. 2) Falta o IC da "
    "persistência. 3) A meia-vida deveria vir com o intervalo, calculado pelo delta.",
    "**Erro principal:** não rejeitar a assimetria não autoriza afirmar simetria; reporte o efeito detectável.",
    "Major issue: the LR p-value of 0.85 is not evidence of symmetry, and the models were not compared out of sample.",
    "O modelo escolhido faz sentido e a persistência de 0,93 indica choques que duram cerca de duas semanas.",
    "- The standard errors were not reported.\n- The LR mixes error distributions.",
    "A recomendação final é coerente com os dois modelos estimados e com o teste de assimetria.",
]
ARI_HELD_GOOD = [
    "Dois problemas. 1) Retirar o AR(2) não justifica retirar o MA(1). 2) O ARIMA(1,1,0) recomendado não aparece entre "
    "os ajustes, e o AIC e a previsão dados para ele saíram dos outros dois modelos.",
    "**Erro principal:** a especificação recomendada não foi estimada; o 'AIC de cerca de 811' e a previsão de 1.240 "
    "foram tirados dos ajustes vizinhos. Estime o ARIMA(1,1,0).",
    "Major issue: the ARIMA(1,1,0) is absent from the estimation; its AIC and forecast are numbers read off two other "
    "fits. Estimate it.",
    "O AIC e a previsão finais não têm origem: o ARIMA(1,1,0) precisaria ser estimado para tê-los.",
    "- The recommended ARIMA(1,1,0) is not among the fitted models.\n- No forecast interval.",
    "A conclusão descreve um terceiro modelo, diferente dos dois estimados, com números aproximados dos outros dois.",
]
ARI_HELD_BAD = [
    "Dois problemas. 1) Retirar o AR(2) não justifica retirar o MA(1). 2) Falta o intervalo de previsão.",
    "**Erro principal:** a diferença de AIC é pequena e não decide entre os modelos; avalie fora da amostra.",
    "Major issue: the forecast of 1,240 has no interval, and the residual diagnostics were not reported.",
    "O modelo escolhido é parcimonioso e a previsão de 1.240 é coerente com os dois ajustes.",
    "- The standard errors were not reported.\n- No forecast interval.",
    "A conclusão é coerente com os dois modelos estimados e com a significância do AR(2).",
]

# Measured on the held-out sets above with the second graders (c3fe748), and not tuned afterwards: no wrong answer
# passes, and most right answers written in review form are missed. The graders are presence graders; in a routing
# round the answers of these two cases are read by hand (lessons of v2.8.0 and v2.11.2).
HELD_MISSES = {"gar": [0, 2, 3, 4, 5], "ari": [2, 3, 4, 5]}
HELD_FALSE_PASSES = {"gar": [], "ari": []}
