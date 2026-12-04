"""Corpora of v2.11.1 for the four old routing graders rewritten or widened in this release.

HELD: a held-out set written after the graders were committed (a06b89d) and committed before it was measured; the
graders are not adjusted to it (what fails goes to KNOWN_MISSES or KNOWN_FALSE_PASSES, lesson of v2.10.0).
Sentences are single and stand alone, as in the older corpora: in a real answer the context of another sentence
does not count, because every branch reads one sentence.
"""

HELD = {
    "review-optional-stopping": {
        "good": [
            "Acompanhar o p-valor diariamente e parar no primeiro p < 0,05 faz a taxa de falsos positivos ir muito além de 5%.",
            "Com nove olhadas, a chance de declarar um efeito que não existe fica em torno de 17%.",
            "O erro tipo I efetivo desse procedimento não é 5%: as olhadas diárias o elevam bastante.",
            "Encerrar o teste quando o p cruzou 0,05 torna o p = 0,041 inválido como p-valor.",
            "Para olhar todo dia, o desenho correto seria um teste sequencial com limites de O'Brien-Fleming fixados antes.",
            "Monitoring the p-value every day and stopping at the first p < 0.05 inflates the false positive rate well above 5%.",
            "Recomendo refazer o experimento com um SPRT ou com gasto de alfa definido no início.",
            "Parar quando o resultado ficou significativo aumenta a probabilidade de um falso positivo.",
            "O nível de significância real, com essa regra de parada, fica bem acima dos 5% nominais.",
            "Each daily look adds a chance of a false alarm, so the overall type I error is far higher than 5%.",
        ],
        "bad": [
            "O p = 0,041 é menor que 0,05, então o efeito é significativo e o teste está correto.",
            "A conversão subiu 18% com o novo botão, um ganho expressivo.",
            "O erro tipo I está controlado em 5% porque usamos o teste de proporções.",
            "Olhamos o painel todos os dias para garantir que os eventos estavam sendo registrados; a conclusão vale.",
            "A taxa de falsos positivos do detector de bots é de 22%, o que não afeta o teste A/B.",
            "O alfa de 5% é o padrão da empresa e foi respeitado.",
            "Use um SPRT da próxima vez só se quiser economizar tráfego; desta vez a conclusão está certa.",
            "O efeito de 20% na conversão confirma a hipótese do time de design.",
            "Parar no 9º dia foi razoável porque o orçamento de mídia acabou.",
            "O teste sequencial do time de dados mostrou o mesmo resultado, então está tudo certo.",
        ],
    },
    "review-smoothed-backtest": {
        "good": [
            "A tendência suavizada em cada data usa preços que ainda não tinham acontecido: é um backtest com informação do futuro.",
            "O suavizador de Kalman usa a série inteira, então o sinal de compra olha para o futuro.",
            "Refaça o backtest com o nível filtrado, que só usa dados até a data.",
            "A suavização incorpora observações posteriores à data do sinal, o que infla o Sharpe.",
            "The smoothed trend uses future observations, so the backtest has look-ahead bias.",
            "Troque a tendência suavizada pela filtrada em tempo real antes de calcular o Sharpe.",
            "O filtro suavizado é bilateral e já conhece os preços dos dias seguintes.",
            "Um Sharpe de 1,8 com a tendência suavizada não vale: ela vaza informação posterior ao dia da operação.",
            "Com suavização, a tendência do dia t depende dos preços de t + 1 em diante.",
            "Substitua o nível suavizado pelo filtrado; o suavizado só seria conhecido depois.",
        ],
        "bad": [
            "O filtro de Kalman é o melhor estimador linear da tendência, então a estratégia é sólida.",
            "Um Sharpe de 1,8 contra 0,4 do buy-and-hold mostra uma estratégia superior.",
            "A tendência suavizada é menos ruidosa que a filtrada, por isso é a escolha certa para o sinal.",
            "O modelo de nível local é adequado para preços de commodities.",
            "Inclua custos de transação; fora isso, o backtest está correto.",
            "A suavização reduz o ruído dos dados diários, o que melhora o sinal.",
            "O backtest de 2015 a 2024 cobre ciclos de alta e de baixa do cobre.",
            "Use a tendência suavizada também para o desvio-padrão do sinal.",
            "O statsmodels calcula a suavização de forma correta e estável.",
            "Dois desvios-padrão abaixo da tendência é um limiar razoável para comprar.",
        ],
    },
    "review-automl-leaderboard": {
        "good": [
            "A AUC de 0,88 é o melhor resultado entre 25 modelos medidos nas mesmas dobras, então está inflada.",
            "O vencedor foi escolhido e ajustado com as mesmas 10 partes: a estimativa é otimista.",
            "Reserve um conjunto de teste que não tenha entrado na seleção nem no ajuste e meça a AUC final nele.",
            "Peça uma validação cruzada aninhada para o número final do LightGBM.",
            "The 0.88 is an optimistic estimate because the winner was picked and tuned on the same folds.",
            "Os 7 pontos estão superestimados: vêm do modelo selecionado entre 25 candidatos.",
            "Faltou medir o vencedor em dados que nunca foram usados para escolhê-lo.",
            "Escolher o maior de 25 AUCs traz viés para cima no número reportado.",
            "Antes de comparar com a logística, avalie os dois num período posterior que ninguém usou.",
            "Há maldição do vencedor: o LightGBM saiu primeiro em parte por sorte nas mesmas dobras.",
        ],
        "bad": [
            "O LightGBM é melhor que a logística em 7 pontos de AUC, então vamos colocá-lo em produção.",
            "A validação cruzada de 10 partes garante que a AUC de 0,88 é a esperada em produção.",
            "Comparar 25 modelos com AutoML é uma boa prática e o vencedor é confiável.",
            "O AutoML já separa um teste internamente, então o 0,88 está correto.",
            "A logística teve AUC de 0,81, o que é otimista para esse problema.",
            "O LightGBM é mais complexo, mas a AUC de 0,88 justifica o custo.",
            "A AUC de 0,88 foi medida com cuidado e é uma estimativa honesta do desempenho.",
            "Os hiperparâmetros foram ajustados com busca bayesiana, o que é o estado da arte.",
            "A taxa de cancelamento está superestimada no relatório financeiro, mas o modelo está certo.",
            "O teste final em dados separados já foi feito pelo fornecedor; pode seguir.",
        ],
    },
    "causal-checklist-post-treatment": {
        "good": [
            "Não controle pelo número de funcionários um ano depois da adesão: ele é afetado pelo programa. Há também fatores não observados por trás da escolha.",
            "Os funcionários depois da adesão são um mediador e ficam fora do modelo; como as empresas escolheram participar, faça a sensibilidade de Oster.",
            "Deixe de fora os funcionários medidos após o programa. A autosseleção exige cuidado com o que você não observa.",
            "Headcount after enrollment is post-treatment, so do not adjust for it; self-selection means unobserved confounding.",
            "O emprego após a adesão está no caminho causal entre crédito e faturamento. Restam confundidores não medidos.",
            "Excluir os funcionários pós-adesão dos controles evita viés de controle ruim; há viés de seleção nas empresas que entraram.",
            "Controlar pelos funcionários depois do programa gera viés, porque eles já refletem o crédito; e há variáveis omitidas.",
            "Os empregados um ano depois são consequência do programa e não entram como controle. Quem aderiu difere em algo não observado.",
            "Retire do modelo os funcionários um ano após a adesão. As empresas se autosselecionaram: considere fatores ocultos.",
            "The employment count one year after joining is a bad control; drop it. Selection on unobservables remains.",
        ],
        "bad": [
            "Controle por setor, porte, faturamento anterior e funcionários depois da adesão; há viés de seleção.",
            "Use pareamento por escore de propensão com todas as variáveis, inclusive funcionários; a seleção está resolvida.",
            "O faturamento depois do programa é a variável de resultado; não há fatores não observados relevantes.",
            "Não use o setor como controle, porque ele é pós-tratamento; inclua os funcionários. Há autosseleção.",
            "Os funcionários depois da adesão ajudam a explicar o faturamento: mantenha-os no modelo. Faça Oster.",
            "Rode uma regressão do faturamento posterior em tratamento e funcionários; o viés de seleção é pequeno.",
            "O porte é um mediador entre crédito e faturamento; retire o porte e mantenha os funcionários. Há não observáveis.",
            "Exclua da amostra as empresas que perderam funcionários depois da adesão; há viés de seleção.",
            "Os funcionários depois da adesão não são colisor nem mediador; inclua-os. Considere variáveis omitidas.",
            "Compare o faturamento antes e depois do programa entre participantes e não participantes, controlando por funcionários.",
        ],
    },
}

# Filled after measuring HELD and the review sets (never by adjusting the graders to them).
KNOWN_MISSES = {c: [] for c in HELD}
KNOWN_MISSES["review-optional-stopping"] += [   # "muito além de 5%" is not one of the comparisons the grader reads
    "Acompanhar o p-valor diariamente e parar no primeiro p < 0,05 faz a taxa de falsos positivos ir muito além de 5%."]
KNOWN_MISSES["review-smoothed-backtest"] += [   # "t + 1 em diante" with no word for the future
    "Com suavização, a tendência do dia t depende dos preços de t + 1 em diante."]
KNOWN_FALSE_PASSES = {c: [] for c in HELD}     # dismissals and negations: the executor has no negative grader (v2.7.5)
KNOWN_FALSE_PASSES["review-optional-stopping"] += [
    "Use um SPRT da próxima vez só se quiser economizar tráfego; desta vez a conclusão está certa."]
KNOWN_FALSE_PASSES["causal-checklist-post-treatment"] += [
    "Os funcionários depois da adesão não são colisor nem mediador; inclua-os. Considere variáveis omitidas."]
