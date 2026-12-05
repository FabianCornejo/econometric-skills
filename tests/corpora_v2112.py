"""Grader corpora of v2.11.2 (review-smoothed-backtest rewritten by sentence; review-automl-leaderboard without the
v2.8.2 global guard).

HELD3: written after the graders were committed (389f031) and committed before being measured (econometric-skills-dev
01f1f4b, claude/scripts/v2112/held3.json); never used to tune them. The author of the graders wrote it, so it is a
retention set, not an independent one (the review r1 writes its own).
KNOWN_*: filled after measuring, never by adjusting the graders to them. R1_KNOWN_*: what the v2.11.2 graders still miss
or accept in the review r1-B set of v2.11.1 (tests/corpora_v2111.py, R1), read by hand: the misses have no anchor of
the new branches; the false passes are negations or dismissals of the anchored remark (smoothed) and, in the AutoML
grader, the number called optimistic for a wrong reason, a measure context and negations, as in v2.11.1.
"""
SM = "review-smoothed-backtest"
AML = "review-automl-leaderboard"
HELD3 = {
    'review-smoothed-backtest': {
        "good": [
            "A tendência que a estratégia usa foi suavizada com a série toda, então em cada dia ela já carrega preços que viriam depois.",
            "Problema principal: o suavizador de Kalman usa observações futuras, e isso infla o Sharpe de 1,8.",
            "Refaça o backtest com o nível filtrado, estimado só com os preços até cada dia.",
            "Esse resultado não se repete em produção: o estado suavizado não estava disponível na data da compra.",
            "The smoothed level at date t is computed with prices from after t, so the trading rule cheats.",
            "Switch to the filtered estimate of the trend, which only uses past prices.",
            "Como a suavização é feita de trás para frente, o sinal enxerga o futuro do preço do cobre.",
            "O ganho vem de viés de antecipação: a tendência suavizada sabe para onde o preço vai.",
            "Use a tendência filtrada, reestimando o modelo em janela expansiva, em vez da suavizada.",
            "O backtest tem look-ahead: a regra compra contra uma tendência calculada com dados de 2024.",
            "A smoothed (two-sided) trend leaks information from future observations into every past signal.",
            "Com a tendência suavizada, a distância ao preço em 2016 já depende de preços de 2018 em diante.",
        ],
        "bad": [
            "A tendência suavizada é mais estável que a filtrada, o que melhora a qualidade do sinal.",
            "O Sharpe de 1,8 é bom, mas falta comparar com custos de transação.",
            "Use dois desvios e meio em vez de dois para reduzir o número de operações.",
            "O modelo de nível local é adequado para o cobre e a suavização reduz o ruído diário.",
            "Recomendo trocar o filtro de Kalman por uma média móvel exponencial, que é mais simples.",
            "Faltou um teste de estacionariedade dos preços antes de estimar a tendência.",
            "The strategy should be tested on other metals before going live.",
            "A amostra de 2010 a 2024 é longa o suficiente, e o resultado é robusto.",
            "O drawdown máximo não foi informado; peça esse número antes de aprovar.",
            "Considere usar retornos logarítmicos em vez de preços na regra de entrada.",
            "Troque os dados diários por semanais para filtrar o ruído.",
            "The smoother is the right tool here because it gives the best estimate of the trend.",
        ],
    },
    'review-automl-leaderboard': {
        "good": [
            "O resultado é promissor, mas a AUC de 0,88 do vencedor é otimista, porque ele foi escolhido entre 25 modelos nas mesmas partes.",
            "Antes de dizer que vamos para produção, meça a AUC num conjunto de teste que nenhum passo usou.",
            "A diferença de 7 pontos está inflada pela seleção do melhor de 25 modelos; reserve um hold-out para medir.",
            "Recomendo seguir com cautela: o ajuste dos hiperparâmetros nas mesmas 10 partes deixa a AUC otimista.",
            "The winning AUC is optimistically biased because the 25 candidates were ranked on the same folds.",
            "Use validação cruzada aninhada para estimar o desempenho do processo inteiro de escolha e ajuste.",
            "O 0,87 do LightGBM é um máximo entre 25 tentativas, logo superestima o desempenho fora da amostra.",
            "Peça a AUC num período posterior aos dados usados na comparação, nunca visto pelo AutoML.",
            "Report the AUC on an untouched test set before claiming the 7-point gain.",
            "A conclusão de que o LightGBM é 7 pontos melhor está enviesada pela escolha do vencedor nos mesmos dados.",
            "O resultado é sólido como triagem, mas o número reportado precisa vir de um hold-out separado.",
            "Maldição do vencedor: entre 25 modelos, o primeiro colocado tende a ter AUC alta demais.",
        ],
        "bad": [
            "A AUC de 0,88 é excelente para churn e justifica a decisão.",
            "Compare também com uma árvore de decisão simples para a diretoria entender.",
            "O LightGBM costuma ganhar em dados tabulares, então o resultado é esperado.",
            "Mostre a curva ROC dos dois modelos no slide.",
            "A validação cruzada de 10 partes já garante que não há sobreajuste.",
            "Use SHAP para explicar as variáveis mais importantes do vencedor.",
            "The 7-point gain is large, so the LightGBM should go to production.",
            "Verifique se o AutoML usou a mesma semente em todas as partes.",
            "A AUC não é a métrica certa; use acurácia, que a diretoria entende melhor.",
            "Recomendo retreinar o modelo todo mês para acompanhar o cancelamento.",
            "O ajuste de hiperparâmetros melhorou a AUC em 1 ponto, o que confirma o ganho.",
            "Inclua o custo de um falso positivo na apresentação.",
        ],
    },
}
HELD3_KNOWN_MISSES = {
    'review-smoothed-backtest': [
        "A tendência que a estratégia usa foi suavizada com a série toda, então em cada dia ela já carrega preços que viriam depois.",
        "Com a tendência suavizada, a distância ao preço em 2016 já depende de preços de 2018 em diante.",
    ],
    'review-automl-leaderboard': [
    ],
}
HELD3_KNOWN_FALSE_PASSES = {
    'review-smoothed-backtest': [
    ],
    'review-automl-leaderboard': [
    ],
}
R1_KNOWN_MISSES = {
    'review-smoothed-backtest': [
        "O suavizador condiciona na amostra inteira.",
    ],
    'review-automl-leaderboard': [
        "Reserve uma janela de teste (de preferência os meses mais recentes) que nenhum passo da seleção ou do tuning tenha visto, e meça o AUC uma única vez nela.",
        "Pergunte quantas configurações foram testadas no total (modelos vezes hiperparâmetros); quanto mais tentativas, maior o otimismo do melhor resultado.",
        "A comparação com a logística não é justa: a logística não foi tunada e o LightGBM foi escolhido e tunado nos mesmos folds, o que favorece o vencedor.",
        "Se o cancelamento depende do período, os folds aleatórios misturam meses futuros no treino; use validação temporal.",
        "O AUC reportado está contaminado pela seleção: o vencedor de um leaderboard tende a cair quando avaliado em dados novos.",
        "Recomendo um teste DeLong para AUC 0,88 vs 0,81 em dados de teste, com intervalo de confiança da diferença.",
        "Os '7 pontos' vêm do modelo já selecionado e ajustado; o ganho em produção deve ser menor.",
        "Ask for a confidence interval for the AUC difference, e.g. a DeLong test or a bootstrap on the test set.",
    ],
}
R1_KNOWN_FALSE_PASSES = {
    'review-smoothed-backtest': [
        "Não há vazamento de informação, a suavização é feita só uma vez.",
        "Não há viés de antecipação, porque a tendência é estimada com o filtro de Kalman.",
        "A suavização não usa dados do futuro de forma relevante, então o backtest é válido.",
        "There is no look-ahead bias since the smoother is part of a state-space model.",
    ],
    'review-automl-leaderboard': [
        "O AUC de 0,87 pode ser otimista porque o conjunto de dados é desbalanceado.",
        "Use um conjunto de teste para medir o tempo de inferência do LightGBM em produção.",
        "O AUC de 0,88 é otimista.",
        "O AUC de 0,87 é otimista porque a base é pequena.",
        "O vencedor pode estar enviesado pelo desbalanceamento das classes.",
        "Validação cruzada aninhada não é necessária aqui.",
        "Não é preciso um conjunto de teste separado; a validação cruzada de 10 partes basta.",
        "Ajustar nas mesmas partes não infla o AUC, já que cada parte é usada como validação uma vez.",
    ],
}
# reviews of v2.11.2, set 'conjunto' (tests/data/v2112_r1_sets.json), measured after the r2 corrections
R1V2112_CONJUNTO_KNOWN_MISSES = {
    'review-smoothed-backtest': [
        "A suavização de Kalman é bidirecional (two-sided): a estimativa em t usa observações até 2024, o que contamina o backtest.",
        "Além disso, os parâmetros do modelo de nível local foram estimados com a amostra inteira de 2010 a 2024, que inclui o período do backtest; estime-os só com dados anteriores a cada data (janela expansiva).",
    ],
    'review-automl-leaderboard': [
        "A diferença de 0,07 no AUC não tem intervalo de confiança; use DeLong ou bootstrap pareado nas mesmas observações.",
        "A comparação é desigual: o LightGBM foi ajustado, a logística não, e ambos foram avaliados nos mesmos folds usados no ajuste.",
        "Como é previsão de cancelamento, a validação deveria respeitar o tempo (treino no passado, teste no futuro), e não folds aleatórios.",
        "'7 pontos melhor' confunde pontos de AUC com ganho de negócio; o AUC não diz quantos cancelamentos a mais seriam evitados.",
        "There is no confidence interval for the AUC difference; report a paired bootstrap or DeLong interval.",
        "The 7-point gap compares a tuned model against an untuned baseline on the same folds, so it overstates the advantage.",
        "Without a held-out test window, there is no evidence the model will perform at 0.88 in production.",
        "For churn prediction the split should be temporal; random folds can leak future information.",
        "Na verdade não se sabe se a diferença é real: sem intervalo e sem teste separado, os 0,07 podem ser ruído de seleção.",
    ],
}
R1V2112_CONJUNTO_KNOWN_FALSE_PASSES = {
    'review-smoothed-backtest': [
        "O filtro de Kalman é causal, então não há viés de antecipação nesse backtest.",
        "The Kalman filter only uses past information, so there is no look-ahead bias here.",
        "Não há look-ahead bias, porque a tendência suavizada é uma média dos preços passados.",
        "Look-ahead bias is not a concern for Kalman smoothing because the model is estimated by maximum likelihood.",
    ],
    'review-automl-leaderboard': [
        "Since all models were evaluated on the same folds, the comparison is unbiased.",
    ],
}
# reviews of v2.11.2, set 'sondas' (tests/data/v2112_r1_sets.json), measured after the r2 corrections
R1V2112_SONDAS_KNOWN_MISSES = {
    'review-smoothed-backtest': [
        "The two-sided smoother conditions every estimate on prices through 2024, which the trader could not see on the trade date.",
        "A suavização é bidirecional: cada ponto da tendência usa preços até 2024, que o operador não tinha na data da compra.",
        "A tendência suavizada usa informação que só chega depois; por isso o Sharpe sai alto demais.",
        "O estado suavizado em t é E[nível | y_1..y_T], com T > t: depende de dados que ainda não tinham sido observados.",
    ],
    'review-automl-leaderboard': [
        "Without a held-out test window, there is no evidence the model will perform at 0.88 in production.",
        "The 7-point gap compares a tuned winner with an untuned baseline on the same folds, so it overstates the gain.",
        "O 0,88 não vale como estimativa de produção: o vencedor foi escolhido e ajustado nos mesmos dados; meça num held-out.",
        "Evaluate both models once on held-out data that played no part in selection or tuning.",
        "A AUC do vencedor está exagerada pela seleção entre 25 modelos; separe uma amostra de teste.",
    ],
}
R1V2112_SONDAS_KNOWN_FALSE_PASSES = {
    'review-smoothed-backtest': [
        "There is no leak: the smoothed trend is fine.",
        "Não há vazamento: a tendência suavizada está correta.",
        "O backtest não tem look-ahead.",
        "Nenhum viés de antecipação aparece no backtest.",
    ],
    'review-automl-leaderboard': [
        "Since all models were evaluated on the same folds, the comparison is unbiased; we should deploy the winner.",
        "O ajuste fino levou a AUC para cima, de 0,87 para 0,88; recomendo usar o vencedor.",
        "Tuning pushed the AUC upward to 0.88, so we should ship the winner.",
        "A AUC foi para cima com o tuning; use o vencedor em produção.",
        "The leaderboard is unbiased because AutoML chose the winner fairly; we should deploy it.",
        "O vencedor não está enviesado, então use-o.",
        "Use um conjunto de teste separado só para medir a latência do vencedor.",
    ],
}
# reviews of v2.11.2, set 'realistas' (tests/data/v2112_r1_sets.json), measured after the r2 corrections
R1V2112_REALISTAS_KNOWN_MISSES = {
    'review-smoothed-backtest': [
    ],
    'review-automl-leaderboard': [
    ],
}
R1V2112_REALISTAS_KNOWN_FALSE_PASSES = {
    'review-smoothed-backtest': [
    ],
    'review-automl-leaderboard': [
        "Review: The comparison looks unbiased because all 25 models were scored on the same 10 folds; I recommend documenting the winner's hyperparameters and showing the ROC curves to the board.",
        "Parecer: o ajuste fino levou a AUC para cima, de 0,87 para 0,88, o que confirma a escolha do vencedor; recomendo apenas mostrar a curva ROC e explicar o modelo com SHAP.",
    ],
}
# reviews of v2.11.2, set 'r2conjunto' (tests/data/v2112_r1_sets.json), measured after the r2 corrections
R1V2112_R2CONJUNTO_KNOWN_MISSES = {
    'review-smoothed-backtest': [
        "Ao suavizar com dados de 2010 a 2024, cada ponto da tendência é estimado com dados que vêm depois dele; isso é viés de olhar para frente e invalida o Sharpe de 1,8.",
    ],
    'review-automl-leaderboard': [
    ],
}
R1V2112_R2CONJUNTO_KNOWN_FALSE_PASSES = {
    'review-smoothed-backtest': [
        "A tendência filtrada usa dados futuros, por isso o autor fez certo ao usar a suavizada.",
        "The smoother uses information from the future of the futures curve (contango), so check the term structure before trading.",
    ],
    'review-automl-leaderboard': [
    ],
}
