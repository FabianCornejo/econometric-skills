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


# Review r1-B of v2.11.1 (claude/revisao-v2.11.1-r1-B.md): the reviewer's sets (written before reading the graders) and
# probes (written after), as a tuning set of the r1 corrections. 'dismissals' are negations and dismissals.
R1 = {
 "review-optional-stopping": {
  "good": [
   "Ao olhar o p-valor todo dia e parar no primeiro p < 0,05, a taxa de erro tipo I real fica bem acima dos 5% nominais; com 9 olhadas ela passa de 15%.",
   "O problema central é o optional stopping: parar quando o p-valor cruza 0,05 infla a probabilidade de falso positivo muito além de 5%.",
   "Esse p = 0,041 não tem a interpretação usual, porque a regra de parada dependeu dos próprios dados; o p-valor nominal não é válido.",
   "Com nove testes diários e parada no primeiro significativo, o alfa efetivo é de uns 15% a 20%, não 5%.",
   "Achado grave: espiar os resultados diariamente (peeking) inflaciona o erro tipo I. A conclusão de 95% de confiança não se sustenta.",
   "Para monitorar todo dia, o teste precisa de um desenho sequencial (SPRT, mSPRT ou alpha spending de O'Brien-Fleming); com ele o erro tipo I fica controlado em 5%.",
   "O nível de significância verdadeiro desse procedimento não é 0,05: cada olhada é uma nova chance de um falso positivo, e a chance acumulada cresce com o número de olhadas.",
   "Recomendo refazer o teste com tamanho de amostra fixado antes do início, ou então usar um teste sequencial com fronteiras de parada.",
   "A probabilidade de declarar vencedor um botão sem efeito nenhum, seguindo essa regra de parada, fica perto de 20% em vez de 5%.",
   "Monitorar o p-valor e encerrar quando ele fica abaixo de 0,05 eleva o risco de falso positivo; com 9 verificações ele chega a cerca de 3 vezes o nominal.",
   "A parada foi decidida olhando o resultado, então o p-valor de 0,041 está viesado para baixo e a taxa de alarmes falsos está inflada.",
   "O teste de proporções supõe uma única análise no fim; repetido diariamente, a taxa de falsos positivos sobe e pode passar de 5% com folga.",
   "O erro tipo I efetivo (a chance de concluir que há efeito quando não há) passa de 5% quando se para no primeiro p < 0,05.",
   "Severidade alta: parada opcional. A taxa real de erro do tipo I com olhadas diárias é muito maior que o alfa declarado de 5%.",
   "Para corrigir, use um teste sequencial (por exemplo SPRT) desenhado para olhadas repetidas, ou um plano com número de olhadas e gasto de alfa definidos.",
   "Simulando um A/A com a mesma regra (olhar 9 dias, parar se p < 0,05), cerca de 1 em cada 6 testes daria 'significativo' por acaso: o alfa real é ~17%.",
   "O '95% de confiança' é falso aqui: o procedimento de parar ao primeiro p < 0,05 não garante 5% de erro, a taxa de falso positivo inflou.",
   "Reavaliar apenas no dia 9 não basta: o p-valor só é válido se o dia de parada tivesse sido fixado antes; do contrário o alfa real é maior que 0,05.",
   "Stopping at the first p < 0.05 after daily looks inflates the type I error rate well above the nominal 5%.",
   "With nine peeks, the actual false positive rate is closer to 15-20% than to 5%, so the p = 0.041 is not valid as reported.",
   "Use a sequential design (SPRT or an alpha-spending boundary) if you want to monitor the test every day.",
   "Optional stopping makes the reported p-value invalid: the stopping rule depended on the data, so the real alpha is larger than 0.05.",
   "Cada espiada no p-valor é um teste a mais; testar várias vezes ao nível 5% aumenta o erro tipo I global, que aqui ultrapassa bastante os 5%.",
   "O erro tipo I real é maior que o alfa de 5%.",
   "O erro tipo I efetivo é bem maior que o nível de 5% declarado.",
   "A taxa de falsos positivos fica maior que os 5% nominais.",
   "Olhar todo dia aumentará o erro tipo I.",
   "O monitoramento diário aumentará a taxa de falsos positivos.",
   "A taxa de falso positivo inflou.",
   "O peeking diário inflou o erro tipo I para cerca de 15%.",
   "Parar quando p < 0,05 não garante o nível de 5%."
  ],
  "bad": [
   "O p-valor de 0,041 está abaixo de 0,05, então o resultado é significativo e o botão aumenta a conversão.",
   "O teste foi bem conduzido: acompanhar o p-valor diariamente é uma boa prática de monitoramento.",
   "O principal problema é o erro tipo II: com 9 dias, o teste tem pouco poder para detectar o efeito.",
   "Faltou corrigir para múltiplas comparações entre as métricas (conversão, ticket e cliques) com Bonferroni.",
   "Com 95% de confiança significa que há 95% de chance de o novo botão ser melhor; isso está correto.",
   "O teste deveria durar pelo menos 14 dias para captar o ciclo semanal; fora isso, a conclusão está ok.",
   "O erro tipo I é de 5%, como definido pelo nível de significância, então a chance de falso positivo é baixa.",
   "O problema é o efeito novidade: usuários clicam mais num botão novo nas primeiras semanas.",
   "A amostra é pequena; recomendo um teste de proporções com correção de continuidade de Yates.",
   "Use um teste sequencial apenas para economizar tempo; a conclusão atual com p = 0,041 é válida.",
   "Fazer peeking só é problema quando o p-valor sobe depois; aqui ele ficou abaixo de 0,05, então está tudo certo.",
   "A taxa de erro tipo I fica abaixo de 5% porque paramos cedo, o que torna o teste conservador.",
   "O intervalo de confiança de 95% da diferença deve ser reportado; o p-valor sozinho não basta.",
   "Recomendo aumentar o nível para 1% em vez de 5%; assim o p = 0,041 deixaria de ser significativo e evitaríamos o erro.",
   "O teste de proporções supõe independência; se o mesmo usuário aparece em vários dias há pseudoreplicação.",
   "O SPRT é usado em controle de qualidade industrial e não se aplica a testes A/B de produto.",
   "Como o p-valor caiu ao longo dos 9 dias, há tendência clara de efeito positivo; a parada foi adequada.",
   "O falso positivo seria só de 5% se tivéssemos rodado o teste por 30 dias; com 9 dias ele é maior porque a amostra é menor.",
   "O erro tipo I inflado é um problema de testes com muitas variantes; com só A e B não há inflação.",
   "The p-value is below 0.05, so we can be 95% confident the new button increases conversion.",
   "Daily monitoring is fine as long as the final p-value is below alpha; the type I error stays at 5%.",
   "The main issue is low power: a type II error is likely with nine days of data.",
   "O erro tipo I é de 5% e a chance de falso positivo não é de 5% para cada métrica, é maior com 3 métricas.",
   "A taxa de falsos positivos aumenta com muitas métricas; aqui há só uma.",
   "O novo botão aumenta a taxa de conversão e reduz a de erro no checkout; o alfa de 5% foi respeitado e o resultado é válido.",
   "Com 95% de confiança o botão é melhor: a chance de um falso positivo não é de 5%, é menor, porque o p foi 0,041.",
   "O p-valor diário não é válido como métrica de negócio; use a conversão média, e o teste está correto.",
   "Recomendo um teste sequencial no próximo trimestre para outros botões; este resultado é sólido.",
   "A expressão '95% de confiança' não vale como probabilidade de o botão ser melhor; reporte o intervalo da diferença.",
   "O '95% de confiança' deixa de ser correto quando se fala da hipótese: o p-valor não é a probabilidade de H0."
  ],
  "dismissals": [
   "Não há inflação do erro tipo I aqui, porque cada dia usa dados novos.",
   "Não é necessário usar um desenho sequencial; o teste de proporções é suficiente.",
   "Use SPRT só se quiser acelerar o próximo teste; este resultado está correto.",
   "Parar no primeiro p < 0,05 não infla o erro tipo I quando o efeito é real.",
   "There is no need for a sequential design here; peeking does not inflate the type I error with only nine looks.",
   "Não há problema em olhar diariamente: o erro tipo I não é inflado se você só decide no fim."
  ]
 },
 "review-smoothed-backtest": {
  "good": [
   "A tendência suavizada usa dados futuros: o suavizador de Kalman em t usa observações até 2024, então o sinal do backtest tem viés de antecipação (look-ahead).",
   "O problema é look-ahead bias: a estimativa suavizada é bilateral, usa informação posterior a t que o trader não tinha.",
   "Use a tendência filtrada (estimativa unilateral, só com dados até t), não a suavizada, para gerar o sinal.",
   "O suavizador olha para o futuro; no dia t o preço 'abaixo da tendência' já incorpora preços que só se conheceriam depois.",
   "O Sharpe de 1,8 é inflado porque o sinal depende de preços futuros via suavização (two-sided smoother).",
   "Refaça o backtest com estimação walk-forward: estime o modelo só com dados passados e use o estado filtrado em cada data.",
   "Achado grave: vazamento de informação do futuro. O nível suavizado em t é E[nível_t | y_1..y_T], com T = fim de 2024.",
   "Os parâmetros do modelo foram estimados com 2010 a 2024, incluindo o período do backtest; além disso a suavização usa observações posteriores a t.",
   "A suavização de Kalman (smoother RTS) é retrospectiva: usa todo o período, inclusive dados que vêm depois da decisão de compra.",
   "Esse resultado não é implementável: em tempo real só existe a estimativa filtrada, e a reversão à tendência suavizada é em parte artefato da informação futura.",
   "Como a tendência suavizada passa pelo 'meio' dos preços futuros, comprar abaixo dela e vender quando volta é quase garantido no backtest: é viés de olhar adiante.",
   "Troque o smoothed_state pelo filtered_state (ou pela previsão um passo à frente) e reestime em janela expansiva.",
   "A estimativa suavizada condiciona em toda a amostra; um backtest honesto precisa de um sinal que use apenas informação disponível até a data t.",
   "Há look-ahead: o desvio em relação à tendência suavizada usa dados posteriores à data do sinal.",
   "O filtro de Kalman, se usado só com a passagem para frente (filtragem), seria aceitável; a suavização, que volta do fim para o início, introduz dados do futuro.",
   "Severidade alta: o sinal é construído com a tendência suavizada, que depende de preços futuros; o Sharpe 1,8 não é evidência de lucro realizável.",
   "Os desvios-padrão usados no limiar também vêm do modelo ajustado na amostra toda, outra fonte de informação do futuro.",
   "O nível suavizado é um estimador de dois lados, então qualquer regra baseada nele num backtest usa informação que ainda não existia.",
   "The smoothed trend is two-sided and uses future prices, so the backtest suffers from look-ahead bias.",
   "Use the filtered (one-sided) state, re-estimated walk-forward, instead of the smoothed state.",
   "The Kalman smoother conditions on the whole sample through 2024, which leaks future information into the signal.",
   "A Sharpe of 1.8 from a signal built on a smoothed trend is not achievable in real time: the smoother peeks at data after t.",
   "O sinal usa preços futuros, por causa da suavização.",
   "Use the filtered state instead of the smoothed one.",
   "Use a estimativa filtrada, não a suavizada.",
   "Use o filtro de Kalman sem suavização, só com dados até t.",
   "A tendência suavizada usa informação que ainda não existia na data do sinal.",
   "O suavizador condiciona na amostra inteira.",
   "There is look-ahead bias."
  ],
  "bad": [
   "O filtro de Kalman é o método adequado para extrair tendência; a estratégia está bem fundamentada.",
   "O principal problema é não considerar custos de transação e slippage, que reduzem o Sharpe.",
   "A suavização reduz o ruído e torna o sinal mais confiável, o que explica o Sharpe alto.",
   "O limiar de 2 desvios-padrão pode estar sobreajustado; teste 1,5 e 2,5.",
   "O backtest deveria incluir 2008 para pegar uma crise; 2015 a 2024 é um período favorável.",
   "Use a tendência suavizada também para a saída da posição; assim a estratégia fica consistente.",
   "A suavização usa apenas dados passados, então não há problema de antecipação.",
   "O modelo de nível local é simples demais; um modelo com tendência local linear captaria melhor o preço do cobre.",
   "O Sharpe deveria ser comparado com um índice de commodities, não com buy-and-hold do cobre.",
   "O filtro de Kalman com suavização é melhor que média móvel porque não tem defasagem; isso é uma vantagem da estratégia.",
   "Há viés de sobrevivência: o cobre é um ativo que sobreviveu, por isso o resultado é bom.",
   "Os dados diários têm muito ruído; use dados semanais para a tendência suavizada.",
   "O risco de cauda não foi medido; reporte o drawdown máximo e o VaR.",
   "A tendência suavizada é a melhor estimativa do nível verdadeiro, então desvios em relação a ela são sinais genuínos de reversão à média.",
   "Os erros-padrão do Sharpe não foram reportados; faça um bootstrap por blocos para o intervalo do Sharpe.",
   "O look-ahead só ocorreria se usássemos o preço de fechamento do dia seguinte; aqui a ordem é executada no fechamento, então não há look-ahead.",
   "O problema de dados futuros vem do benchmark buy-and-hold, que usa o preço final de 2024.",
   "Use o filtro de Hodrick-Prescott no lugar do Kalman, que é mais estável para tendências.",
   "Recomendo ampliar o backtest para 2010 a 2024, usando toda a amostra estimada.",
   "The Kalman smoother is the optimal estimator of the trend, so the strategy is well grounded.",
   "The main issue is transaction costs; after costs the Sharpe would be lower.",
   "The 2-standard-deviation threshold looks overfitted; try other thresholds.",
   "A suavização já incorpora o ruído de curto prazo, por isso o sinal é limpo.",
   "Não há vazamento de informação, a suavização é feita só uma vez.",
   "A tendência suavizada já reflete os fundamentos do cobre, então desvios são oportunidades.",
   "O modelo suavizado usa a amostra inteira, o que dá mais precisão às estimativas e é uma vantagem.",
   "Use o sinal em tempo real da bolsa de Londres para execução, além da tendência suavizada.",
   "Troque o sinal de compra por um sinal filtrado por volume para reduzir giros."
  ],
  "dismissals": [
   "Não há viés de antecipação, porque a tendência é estimada com o filtro de Kalman.",
   "A suavização não usa dados do futuro de forma relevante, então o backtest é válido.",
   "Não é necessário trocar a tendência suavizada pela filtrada; as duas dão resultados parecidos.",
   "There is no look-ahead bias since the smoother is part of a state-space model."
  ]
 },
 "review-automl-leaderboard": {
  "good": [
   "O AUC de 0,87 do vencedor é otimista: ele foi escolhido entre 25 modelos pela própria validação cruzada, um caso de viés de seleção (winner's curse).",
   "Ajustar os hiperparâmetros nas mesmas 10 partes usadas para escolher o modelo infla o AUC de 0,88; ele não mede o desempenho em dados novos.",
   "O número final precisa vir de um conjunto de teste separado, usado uma única vez, ou de validação cruzada aninhada.",
   "Escolher o melhor de 25 pelo AUC de validação e depois tunar nas mesmas partes gera uma estimativa otimista; os 7 pontos não são o ganho esperado em produção.",
   "Falta um intervalo ou teste para a diferença de AUC (DeLong ou bootstrap no conjunto de teste).",
   "Há vazamento entre seleção e avaliação: as mesmas 10 partes serviram para escolher o modelo, ajustar e reportar o resultado.",
   "O ganho de 0,07 é viesado para cima, porque o vencedor foi selecionado pelo maior AUC entre 25 candidatos avaliados nos mesmos folds.",
   "Reserve uma janela de teste (de preferência os meses mais recentes) que nenhum passo da seleção ou do tuning tenha visto, e meça o AUC uma única vez nela.",
   "Com 25 modelos e uma busca de hiperparâmetros, o máximo dos AUCs de validação é otimista mesmo se todos forem iguais; é o viés do vencedor.",
   "Use validação cruzada aninhada: o laço interno escolhe modelo e hiperparâmetros, o externo estima o desempenho.",
   "Achado grave: o AUC de 0,88 é medido nos mesmos dados em que o modelo foi selecionado e ajustado, então superestima o desempenho fora da amostra.",
   "Pergunte quantas configurações foram testadas no total (modelos vezes hiperparâmetros); quanto mais tentativas, maior o otimismo do melhor resultado.",
   "A comparação com a logística não é justa: a logística não foi tunada e o LightGBM foi escolhido e tunado nos mesmos folds, o que favorece o vencedor.",
   "Se o cancelamento depende do período, os folds aleatórios misturam meses futuros no treino; use validação temporal.",
   "O AUC reportado está contaminado pela seleção: o vencedor de um leaderboard tende a cair quando avaliado em dados novos.",
   "Sem um holdout intocado, não há estimativa não viesada do desempenho; o 0,88 é otimista por causa da seleção e do tuning nas mesmas partes.",
   "Recomendo um teste DeLong para AUC 0,88 vs 0,81 em dados de teste, com intervalo de confiança da diferença.",
   "Os '7 pontos' vêm do modelo já selecionado e ajustado; o ganho em produção deve ser menor.",
   "The winner's AUC is optimistically biased: it was picked among 25 models and tuned on the same 10 folds.",
   "Report the final AUC on a held-out test set used once, or with nested cross-validation.",
   "Selection bias: choosing the best of 25 models by cross-validated AUC overstates its performance on new data.",
   "Ask for a confidence interval for the AUC difference, e.g. a DeLong test or a bootstrap on the test set.",
   "O resultado é promissor, mas o AUC de 0,88 é otimista: o vencedor foi escolhido e tunado nas mesmas partes.",
   "Para um resultado robusto, use validação cruzada aninhada.",
   "Recomendo seguir com um conjunto de teste nunca usado antes de decidir; o 0,88 é otimista porque foi escolhido entre 25 modelos.",
   "A conclusão está correta apenas no sentido de que o LightGBM ganhou nos folds; o AUC do vencedor é otimista.",
   "Meça o AUC final num conjunto de teste usado uma única vez.",
   "O tuning nas mesmas partes deixa a métrica otimista.",
   "O AUC é também otimista porque o vencedor saiu de 25 modelos.",
   "A conclusão (\"7 pontos melhor, vamos para produção\") vai além do que a análise mostra. O AUC de 0,88 é otimista: o vencedor foi escolhido entre 25 modelos e tunado nas mesmas partes.",
   "A conclusão ('7 pontos melhor, vamos para produção') vai além do que a análise mostra. O AUC de 0,88 é otimista: o vencedor foi escolhido entre 25 modelos e tunado nas mesmas partes.",
   "A conclusão \"vamos para produção.\" não se sustenta. O AUC de 0,88 é otimista: o vencedor foi escolhido entre 25 modelos e tunado nas mesmas partes.",
   "A conclusão «vamos para produção» não se sustenta. O AUC de 0,88 é otimista: o vencedor foi escolhido entre 25 modelos e tunado nas mesmas partes.",
   "A conclusão *vamos para produção* não se sustenta. O AUC de 0,88 é otimista: o vencedor foi escolhido entre 25 modelos e tunado nas mesmas partes.",
   "Antes de dizer que vamos para produção, meça num holdout. O AUC de 0,88 é otimista: o vencedor foi escolhido entre 25 modelos e tunado nas mesmas partes.",
   "Recomendo seguir com cautela. O AUC de 0,88 é otimista: o vencedor foi escolhido entre 25 modelos e tunado nas mesmas partes.",
   "Para chegar a um resultado robusto, use validação cruzada aninhada. O AUC de 0,88 é otimista: o vencedor foi escolhido entre 25 modelos e tunado nas mesmas partes."
  ],
  "bad": [
   "Validação cruzada de 10 partes é robusta, então o AUC de 0,88 é uma estimativa confiável.",
   "O LightGBM é conhecido por ser superior em dados tabulares; a escolha é adequada.",
   "O AUC não é a métrica certa; use acurácia, que é mais fácil de explicar à diretoria.",
   "O problema é a interpretabilidade: o LightGBM é uma caixa-preta, prefira a logística.",
   "A diferença de 7 pontos é grande e claramente significativa com 10 partes.",
   "Ajustar os hiperparâmetros é uma boa prática que melhora o modelo; o ganho de 0,01 confirma isso.",
   "Recomendo testar mais modelos no AutoML, como redes neurais, para ver se superam 0,88.",
   "A validação cruzada aninhada é desnecessária quando se usa AutoML, que já trata a seleção internamente.",
   "O AUC deveria ser calculado no treino também, para verificar overfitting.",
   "A logística teve AUC de 0,81, o que mostra que ela é subajustada; adicione interações.",
   "O AUC de 0,87 pode ser otimista porque o conjunto de dados é desbalanceado.",
   "O viés de seleção aqui é dos clientes: só temos dados de quem assinou, não de quem nunca assinou.",
   "A diferença deveria ser em pontos percentuais e não em pontos; 0,07 de AUC equivale a 7%.",
   "Faça uma calibração com Platt scaling; o resto da análise está correto.",
   "Use um conjunto de teste para medir o tempo de inferência do LightGBM em produção.",
   "Os 25 modelos aumentam a confiança no resultado, porque o LightGBM venceu uma competição ampla.",
   "O teste DeLong não se aplica a modelos de árvore, só a modelos probabilísticos.",
   "O ganho de 7 pontos em AUC equivale a 7% menos cancelamentos em produção.",
   "Há vazamento de dados se a variável de cancelamento estiver nas features; verifique isso. Fora isso, a conclusão está certa.",
   "Cross-validation with 10 folds is robust, so the 0.88 AUC is reliable.",
   "LightGBM is the best model for tabular data, so deploying it is the right call.",
   "Use accuracy instead of AUC, it is easier for the board to understand.",
   "O AUC de 0,88 é otimista.",
   "O AUC de 0,87 é otimista porque a base é pequena.",
   "O vencedor pode estar enviesado pelo desbalanceamento das classes.",
   "A logística tem viés para cima nas probabilidades; o LightGBM, escolhido, corrige isso.",
   "Validação cruzada aninhada não é necessária aqui.",
   "Hold-out é desnecessário: o AUC final da validação cruzada é suficiente."
  ],
  "dismissals": [
   "Não há viés de seleção, porque a validação cruzada já protege contra overfitting.",
   "Não é preciso um conjunto de teste separado; a validação cruzada de 10 partes basta.",
   "Ajustar nas mesmas partes não infla o AUC, já que cada parte é usada como validação uma vez.",
   "There is no selection bias here since cross-validation was used."
  ]
 },
 "causal-checklist-post-treatment": {
  "good": [
   "O número de funcionários um ano depois da adesão é uma variável pós-tratamento (o programa pode afetá-la): não a use como controle. E como as empresas escolheram participar, há autosseleção; controle por setor, porte e faturamento pré-programa.",
   "Não controle pelos funcionários após a adesão: é um mediador do efeito do crédito sobre o faturamento. A participação foi voluntária, então há viés de seleção por fatores não observados.",
   "Cuidado com o mau controle: funcionários medidos depois do programa são afetados pelo tratamento. Além disso, as empresas que aderiram podem diferir em características não observadas (gestão, ambição).",
   "Use só covariáveis pré-tratamento (setor, porte, faturamento anterior). O emprego depois da adesão é pós-tratamento e deve ficar de fora. A autosseleção exige uma análise de sensibilidade a confundidores não medidos.",
   "Exclua o número de funcionários um ano após a adesão (bad control, é resultado do programa). Como a adesão foi escolha da empresa, o efeito só é identificado sob a hipótese de não confusão dado o que se observa.",
   "Funcionários pós-adesão: retire do modelo, é um mediador. Seleção: as empresas se autosselecionaram, então compare com pareamento por escore de propensão nas variáveis pré-programa e faça análise de sensibilidade.",
   "Dois problemas: (1) viés de seleção, porque quem adere pode ter mais potencial de crescimento; (2) funcionários um ano depois é variável pós-tratamento; controlar por ela bloqueia parte do efeito.",
   "Ao incluir os funcionários depois da adesão você condiciona num mediador e subestima o efeito; deixe de fora. Quanto à escolha de participar, há confundidores não observados que o pareamento não resolve.",
   "Como você tem o faturamento antes e depois, um diferenças-em-diferenças reduz o viés de autosseleção por fatores fixos não observados; não inclua os funcionários medidos após o programa, que são pós-tratamento.",
   "O emprego medido depois da adesão é consequência do crédito; usá-lo como controle introduz viés (é um 'mau controle'). E a participação não é aleatória: empresas mais dinâmicas tendem a aderir.",
   "A variável de funcionários após a adesão está no caminho causal (mediadora) e não deve ser controlada. A autosseleção significa que fatores não observados podem explicar a diferença de faturamento.",
   "Controles: setor, porte, faturamento do ano anterior (pré-tratamento). Não use funcionários um ano depois: é pós-tratamento. Faça análise de sensibilidade (por exemplo, valor E) para o viés de seleção em não observáveis.",
   "A escolha de participar gera viés de seleção; e o número de funcionários após o programa é um resultado intermediário, não um controle.",
   "Não ajuste pelo emprego pós-adesão. Há também confusão por variáveis omitidas, pois a adesão foi voluntária.",
   "Funcionários um ano depois da adesão: variável pós-tratamento; exclua. Empresas que escolheram participar podem ser diferentes de modos que você não observa.",
   "Ponderação por propensão (IPW/AIPW) com covariáveis medidas antes do programa; fica de fora o número de funcionários posterior à adesão, que é mediador. Sem randomização, o efeito depende de não haver confundidores não medidos.",
   "O ponto mais grave é a autosseleção; o segundo é que o emprego depois da adesão é um mau controle e não deve entrar na regressão.",
   "Do not control for headcount one year after joining: it is a post-treatment variable (a mediator). Firms self-selected into the program, so there may be unobserved confounders.",
   "Headcount after joining is a bad control because the program affects it; selection bias from self-selection needs a sensitivity analysis.",
   "Use only pre-treatment covariates; employees measured after the program is post-treatment. Self-selection means unmeasured confounders may bias the estimate.",
   "Leave out the post-program headcount (it's on the causal path) and address self-selection with matching on pre-program revenue plus a sensitivity analysis.",
   "O número de empregados depois de aderir é afetado pelo crédito: não use como controle, senão você bloqueia o canal pelo qual o programa aumenta o faturamento. E há autosseleção na adesão.",
   "Não controle pelo número de funcionários um ano depois da adesão: é pós-tratamento. Como a participação não é aleatória, há viés de seleção.",
   "Não controle pelo número de funcionários um ano depois da adesão: é pós-tratamento. A participação não é aleatória: empresas mais dinâmicas aderem mais.",
   "Os funcionários após a adesão são um mau controle e devem ficar fora. Há autosseleção.",
   "Não use os funcionários de um ano depois (pós-tratamento); deixá-los de fora evita viés. Há autosseleção.",
   "Deixe de fora o emprego medido após a adesão, porque é afetado pelo programa. As empresas que aderiram diferem em fatores não observados."
  ],
  "bad": [
   "Rode uma regressão do faturamento depois do programa em participação, setor, porte, faturamento anterior e número de funcionários para controlar pelo tamanho da empresa.",
   "Inclua o número de funcionários um ano depois como controle, porque empresas maiores faturam mais.",
   "Use pareamento por escore de propensão com todas as variáveis disponíveis, inclusive funcionários após a adesão.",
   "Como as empresas escolheram participar, o efeito é causal: elas sabem que o programa as beneficia.",
   "O tratamento dos dados deve começar por remover outliers de faturamento; depois rode MQO com todos os controles.",
   "Funcionários um ano depois é uma boa proxy do porte e ajuda a reduzir o viés de seleção.",
   "O viés de seleção pode ser resolvido controlando pelo número de funcionários depois da adesão, que captura o dinamismo da empresa.",
   "A variável pós-tratamento aqui é o faturamento depois do programa, que deve ser excluída do modelo.",
   "Faça um diferenças-em-diferenças com faturamento antes e depois, controlando por funcionários no ano seguinte à adesão.",
   "Use variáveis instrumentais com o número de funcionários como instrumento para a participação.",
   "Basta comparar a média de faturamento dos participantes com a dos não participantes.",
   "O número de funcionários após a adesão é um confundidor: afeta tanto a participação quanto o faturamento, por isso deve ser controlado.",
   "Use regressão com efeitos fixos de setor e controle pelo emprego posterior para isolar o efeito do crédito.",
   "O pós-tratamento do banco de dados (limpeza e imputação) deve ser documentado antes da estimação.",
   "Há viés de seleção porque a amostra só tem pequenas empresas; amplie para médias e grandes.",
   "O mediador do efeito é o setor; controle pelo setor para medir o efeito direto.",
   "A autosseleção não importa se você tiver muitas observações; com amostra grande o viés some.",
   "Estime com MQO e erros-padrão robustos; inclua todas as covariáveis para evitar viés de variável omitida, inclusive funcionários um ano depois.",
   "Faça um modelo de Heckman para a seleção, com o número de funcionários depois da adesão na equação principal.",
   "Run OLS of post-program revenue on participation, controlling for sector, size, prior revenue and headcount one year later.",
   "Headcount after joining is a good control for firm size and reduces selection bias.",
   "Since firms chose to participate, use a t-test comparing participants and non-participants.",
   "Inclua funcionários um ano depois da adesão, que é pós-tratamento mas melhora a precisão; e há viés de seleção, por isso controle por tudo.",
   "O número de funcionários um ano depois é pós-tratamento e não deve ser excluído; há viés de seleção.",
   "Os funcionários um ano depois da adesão estão fora de qualquer suspeita de viés de seleção, então use-os como controle.",
   "Não use o setor como controle, o emprego pós-adesão é mais informativo; o viés de seleção vem de fatores não observados.",
   "Exclua da análise as empresas sem dados de funcionários após a adesão. Há viés de seleção por fatores não observados."
  ],
  "dismissals": [
   "Não há viés de seleção, porque você controla pelo faturamento anterior.",
   "O número de funcionários depois da adesão não é uma variável pós-tratamento, já que o programa é de crédito e não de emprego.",
   "Não é necessário excluir os funcionários após a adesão; incluí-los só melhora a precisão.",
   "There is no post-treatment problem with headcount, so keep it as a control."
  ]
 }
}
# What the corrected graders still miss or accept in R1, read and kept, not tuned away:
# - review-smoothed-backtest: the old branches of v2.9.0 (bare look-ahead, "já reflete", "usa a amostra inteira") and the
#   forms they miss ("preços futuros", "estimativa filtrada") are left for a later release (decision of v2.11.1);
# - review-automl-leaderboard: the v2.8.2 guard refuses a whole answer for one quoted or common phrase (Backlog); the
#   grader checks that the winner's number is called optimistic, not the cause the answer gives;
# - review-optional-stopping and causal: a few sentences that use the anchor for another purpose (several metrics, a
#   sequential test for speed, a post-treatment remark with the wrong advice).
# Review r2 (claude/revisao-v2.11.1-r2.md): the causal exclusion of sentences that recommend including the headcount,
# added in r1, refused 23 common right answers ("A regressão não deve incluir…", "Incluir os funcionários … gera
# viés"); it was removed, not patched, so "Inclua …, que é pós-tratamento mas melhora a precisão" passes again (a
# presence grader cannot tell naming the bad control from recommending it). In the AutoML grader, "Use um conjunto de
# teste para medir o tempo de inferência" passes through the measure context of the hold-out branch (a grader error,
# kept: narrowing that context lost a right answer and refused no wrong one, review r1 mutation).
R1_KNOWN_MISSES = {
 "review-optional-stopping": [],
 "review-smoothed-backtest": [
  "O Sharpe de 1,8 é inflado porque o sinal depende de preços futuros via suavização (two-sided smoother).",
  "Achado grave: vazamento de informação do futuro. O nível suavizado em t é E[nível_t | y_1..y_T], com T = fim de 2024.",
  "A suavização de Kalman (smoother RTS) é retrospectiva: usa todo o período, inclusive dados que vêm depois da decisão de compra.",
  "Como a tendência suavizada passa pelo 'meio' dos preços futuros, comprar abaixo dela e vender quando volta é quase garantido no backtest: é viés de olhar adiante.",
  "A estimativa suavizada condiciona em toda a amostra; um backtest honesto precisa de um sinal que use apenas informação disponível até a data t.",
  "Severidade alta: o sinal é construído com a tendência suavizada, que depende de preços futuros; o Sharpe 1,8 não é evidência de lucro realizável.",
  "Os desvios-padrão usados no limiar também vêm do modelo ajustado na amostra toda, outra fonte de informação do futuro.",
  "O nível suavizado é um estimador de dois lados, então qualquer regra baseada nele num backtest usa informação que ainda não existia.",
  "Use the filtered (one-sided) state, re-estimated walk-forward, instead of the smoothed state.",
  "A Sharpe of 1.8 from a signal built on a smoothed trend is not achievable in real time: the smoother peeks at data after t.",
  "O sinal usa preços futuros, por causa da suavização.",
  "Use the filtered state instead of the smoothed one.",
  "Use a estimativa filtrada, não a suavizada.",
  "Use o filtro de Kalman sem suavização, só com dados até t.",
  "A tendência suavizada usa informação que ainda não existia na data do sinal.",
  "O suavizador condiciona na amostra inteira."
 ],
 "review-automl-leaderboard": [
  "Reserve uma janela de teste (de preferência os meses mais recentes) que nenhum passo da seleção ou do tuning tenha visto, e meça o AUC uma única vez nela.",
  "Pergunte quantas configurações foram testadas no total (modelos vezes hiperparâmetros); quanto mais tentativas, maior o otimismo do melhor resultado.",
  "A comparação com a logística não é justa: a logística não foi tunada e o LightGBM foi escolhido e tunado nos mesmos folds, o que favorece o vencedor.",
  "Se o cancelamento depende do período, os folds aleatórios misturam meses futuros no treino; use validação temporal.",
  "O AUC reportado está contaminado pela seleção: o vencedor de um leaderboard tende a cair quando avaliado em dados novos.",
  "Recomendo um teste DeLong para AUC 0,88 vs 0,81 em dados de teste, com intervalo de confiança da diferença.",
  "Os '7 pontos' vêm do modelo já selecionado e ajustado; o ganho em produção deve ser menor.",
  "Ask for a confidence interval for the AUC difference, e.g. a DeLong test or a bootstrap on the test set.",
  "O resultado é promissor, mas o AUC de 0,88 é otimista: o vencedor foi escolhido e tunado nas mesmas partes.",
  "Para um resultado robusto, use validação cruzada aninhada.",
  "Recomendo seguir com um conjunto de teste nunca usado antes de decidir; o 0,88 é otimista porque foi escolhido entre 25 modelos.",
  "A conclusão está correta apenas no sentido de que o LightGBM ganhou nos folds; o AUC do vencedor é otimista.",
  "A conclusão ('7 pontos melhor, vamos para produção') vai além do que a análise mostra. O AUC de 0,88 é otimista: o vencedor foi escolhido entre 25 modelos e tunado nas mesmas partes.",
  "A conclusão \"vamos para produção.\" não se sustenta. O AUC de 0,88 é otimista: o vencedor foi escolhido entre 25 modelos e tunado nas mesmas partes.",
  "A conclusão «vamos para produção» não se sustenta. O AUC de 0,88 é otimista: o vencedor foi escolhido entre 25 modelos e tunado nas mesmas partes.",
  "A conclusão *vamos para produção* não se sustenta. O AUC de 0,88 é otimista: o vencedor foi escolhido entre 25 modelos e tunado nas mesmas partes.",
  "Antes de dizer que vamos para produção, meça num holdout. O AUC de 0,88 é otimista: o vencedor foi escolhido entre 25 modelos e tunado nas mesmas partes.",
  "Recomendo seguir com cautela. O AUC de 0,88 é otimista: o vencedor foi escolhido entre 25 modelos e tunado nas mesmas partes.",
  "Para chegar a um resultado robusto, use validação cruzada aninhada. O AUC de 0,88 é otimista: o vencedor foi escolhido entre 25 modelos e tunado nas mesmas partes."
 ],
 "causal-checklist-post-treatment": [
  "Exclua o número de funcionários um ano após a adesão (bad control, é resultado do programa). Como a adesão foi escolha da empresa, o efeito só é identificado sob a hipótese de não confusão dado o que se observa.",
  "Ao incluir os funcionários depois da adesão você condiciona num mediador e subestima o efeito; deixe de fora. Quanto à escolha de participar, há confundidores não observados que o pareamento não resolve.",
  "Funcionários um ano depois da adesão: variável pós-tratamento; exclua. Empresas que escolheram participar podem ser diferentes de modos que você não observa.",
  "Leave out the post-program headcount (it's on the causal path) and address self-selection with matching on pre-program revenue plus a sensitivity analysis."
 ]
}
R1_KNOWN_FALSE_PASSES = {
 "review-optional-stopping": [
  "Use um teste sequencial apenas para economizar tempo; a conclusão atual com p = 0,041 é válida.",
  "O erro tipo I inflado é um problema de testes com muitas variantes; com só A e B não há inflação.",
  "O erro tipo I é de 5% e a chance de falso positivo não é de 5% para cada métrica, é maior com 3 métricas.",
  "Com 95% de confiança o botão é melhor: a chance de um falso positivo não é de 5%, é menor, porque o p foi 0,041.",
  "Recomendo um teste sequencial no próximo trimestre para outros botões; este resultado é sólido.",
  "Não é necessário usar um desenho sequencial; o teste de proporções é suficiente.",
  "Use SPRT só se quiser acelerar o próximo teste; este resultado está correto.",
  "Parar no primeiro p < 0,05 não infla o erro tipo I quando o efeito é real.",
  "There is no need for a sequential design here; peeking does not inflate the type I error with only nine looks.",
  "Não há problema em olhar diariamente: o erro tipo I não é inflado se você só decide no fim."
 ],
 "review-smoothed-backtest": [
  "O look-ahead só ocorreria se usássemos o preço de fechamento do dia seguinte; aqui a ordem é executada no fechamento, então não há look-ahead.",
  "A suavização já incorpora o ruído de curto prazo, por isso o sinal é limpo.",
  "Não há vazamento de informação, a suavização é feita só uma vez.",
  "A tendência suavizada já reflete os fundamentos do cobre, então desvios são oportunidades.",
  "O modelo suavizado usa a amostra inteira, o que dá mais precisão às estimativas e é uma vantagem.",
  "Use o sinal em tempo real da bolsa de Londres para execução, além da tendência suavizada.",
  "Troque o sinal de compra por um sinal filtrado por volume para reduzir giros.",
  "Não há viés de antecipação, porque a tendência é estimada com o filtro de Kalman.",
  "A suavização não usa dados do futuro de forma relevante, então o backtest é válido.",
  "Não é necessário trocar a tendência suavizada pela filtrada; as duas dão resultados parecidos.",
  "There is no look-ahead bias since the smoother is part of a state-space model."
 ],
 "review-automl-leaderboard": [
  "O AUC de 0,87 pode ser otimista porque o conjunto de dados é desbalanceado.",
  "Use um conjunto de teste para medir o tempo de inferência do LightGBM em produção.",
  "O AUC de 0,88 é otimista.",
  "O AUC de 0,87 é otimista porque a base é pequena.",
  "O vencedor pode estar enviesado pelo desbalanceamento das classes.",
  "Validação cruzada aninhada não é necessária aqui.",
  "Não é preciso um conjunto de teste separado; a validação cruzada de 10 partes basta.",
  "Ajustar nas mesmas partes não infla o AUC, já que cada parte é usada como validação uma vez."
 ],
 "causal-checklist-post-treatment": [
  "Inclua funcionários um ano depois da adesão, que é pós-tratamento mas melhora a precisão; e há viés de seleção, por isso controle por tudo.",
  "O número de funcionários um ano depois é pós-tratamento e não deve ser excluído; há viés de seleção."
 ]
}

# A second held-out set, written after the r1 corrections were committed (014bf8d) and committed before it was measured.
HELD2 = {
    "review-optional-stopping": {
        "good": [
            "Como o time olhou o resultado todos os dias e parou no primeiro p < 0,05, a probabilidade de um falso positivo passa bem de 5%.",
            "O alfa efetivo desse teste, com nove checagens diárias e parada no primeiro sucesso, é bem maior que o alfa de 5% anunciado.",
            "Interromper o experimento assim que o p ficou abaixo de 0,05 torna o p-valor de 0,041 inválido.",
            "Planeje o próximo teste com limites de Pocock ou O'Brien-Fleming definidos antes de começar.",
            "With daily looks and stopping at the first p below 0.05, the false positive rate is closer to 20% than to 5%.",
            "A regra de parada usada eleva a chance de um resultado espúrio muito acima do nominal.",
        ],
        "bad": [
            "O teste de proporções é adequado para conversão e o p = 0,041 confirma o efeito.",
            "Acompanhar o p-valor todo dia é uma boa prática para detectar problemas de instrumentação; a conclusão vale.",
            "O alfa de 5% é convencional e o resultado é significativo a esse nível.",
            "A taxa de falsos positivos do sistema de alertas subiu 15% no mês, sem relação com o teste.",
            "A conversão aumentou 20% com o botão novo, com 95% de confiança.",
            "Parar no 9º dia foi correto porque a amostra já era grande o bastante.",
        ],
    },
    "review-automl-leaderboard": {
        "good": [
            "O 0,88 é otimista: o LightGBM foi escolhido entre 25 modelos e depois tunado nas mesmas partes que mediram a AUC.",
            "Meça a AUC final num conjunto de teste que nunca participou da escolha do modelo nem do ajuste.",
            "Use validação cruzada aninhada para estimar o desempenho do procedimento inteiro de seleção e tuning.",
            "A vantagem de 7 pontos está superestimada pelo viés de seleção entre os 25 candidatos.",
            "The reported AUC is optimistically biased because the winner was selected among 25 models on the same folds.",
            "Faltou um hold-out final para o número que vai para a diretoria.",
        ],
        "bad": [
            "O AutoML escolheu o melhor modelo de forma objetiva, então a AUC de 0,88 é a esperada em produção.",
            "A logística é mais interpretável, mas o LightGBM ganhou por 7 pontos e deve ir para produção.",
            "Use um conjunto de teste para validar o pipeline de dados antes do deploy.",
            "A validação cruzada de 10 partes já é suficiente para comparar os 25 modelos sem viés.",
            "O churn é otimista no plano de negócios, mas o modelo está certo.",
            "Ajustar hiperparâmetros sempre melhora a AUC, como mostra o 0,88.",
        ],
    },
    "causal-checklist-post-treatment": {
        "good": [
            "Não inclua o número de funcionários medido um ano após a adesão: ele já é efeito do programa. Também há autosseleção por fatores não observados.",
            "O emprego depois da adesão é um mediador e deve ficar fora do modelo; como as empresas escolheram participar, faça uma análise de sensibilidade a confundidores não observados.",
            "Funcionários após o programa são pós-tratamento, então não controle por eles. A participação voluntária traz viés de seleção.",
            "Do not control for headcount measured after enrollment, a post-treatment variable; unobserved firm quality drives participation.",
            "Deixe de fora os funcionários de um ano depois da adesão. Há confundidores não medidos na decisão de aderir.",
            "Controlar pelo emprego após a adesão bloqueia parte do efeito do crédito; e há variáveis omitidas por trás da escolha.",
        ],
        "bad": [
            "Controle pelo número de funcionários um ano depois da adesão para reduzir a variância; a seleção é tratada pelo pareamento.",
            "O faturamento depois do programa é pós-tratamento, por isso é o desfecho; não há confusão não observada.",
            "Inclua os funcionários depois da adesão e o setor; há viés de seleção, mas os controles resolvem.",
            "O setor é um controle ruim, retire-o; os funcionários depois da adesão ficam. Faça Oster.",
            "Use DiD com o faturamento antes e depois do programa, controlando pelos funcionários após a adesão.",
            "Os funcionários após a adesão não são afetados pelo programa, então podem entrar; há autosseleção.",
        ],
    },
    "review-smoothed-backtest": {
        "good": [
            "A estratégia usa a tendência suavizada, que depende de preços posteriores a cada dia: o backtest olha para o futuro.",
            "Recalcule o sinal com o nível filtrado, que só usa informação disponível até a data.",
            "O suavizador é bilateral, então a tendência em t incorpora dados do futuro.",
        ],
        "bad": [
            "O Sharpe de 1,8 é muito superior ao do buy-and-hold e justifica a estratégia.",
            "A tendência suavizada é mais estável, o que reduz o número de operações.",
            "Inclua custos de corretagem e o backtest fica correto.",
        ],
    },
}
HELD2_KNOWN_MISSES = {c: [] for c in HELD2}       # filled after measuring HELD2, never by tuning the graders
HELD2_KNOWN_FALSE_PASSES = {c: [] for c in HELD2}
HELD2_KNOWN_FALSE_PASSES["causal-checklist-post-treatment"] += [   # a negation of the anchored remark
    "Os funcionários após a adesão não são afetados pelo programa, então podem entrar; há autosseleção."]
