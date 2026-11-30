"""Corpora for the graders of the two routing cases of v2.9.0 (lessons of v2.7.0 to v2.8.2: a tuning set and a
held-out set written after the grader was fixed, measured in Python and JavaScript; only positive forms anchored on
the object of the error). Not part of the package."""

# ------------------------------------------------------------------ review-smoothed-backtest (tuning set)
SMOOTH_GOOD = [
    "A tendência suavizada usa a amostra inteira, inclusive dados futuros: o backtest tem look-ahead.",
    "O suavizador de Kalman olha para a frente: em cada data ele usa observações posteriores, que o operador não tinha.",
    "Erro principal: o estado suavizado (smoothed) incorpora informação do futuro, então o Sharpe de 1,8 está inflado.",
    "Look-ahead bias: a tendência suavizada de 2016 já sabe o preço de 2024.",
    "Troque a tendência suavizada pela filtrada (só dados até t) e refaça o backtest.",
    "Use o estado filtrado, não o suavizado, para gerar o sinal.",
    "O filtro bilateral usa dados futuros; o sinal precisa de um filtro unilateral.",
    "Smoothed states are two-sided: they use future observations, so the backtest leaks information.",
    "O sinal deveria usar a tendência filtrada em tempo real, porque a suavizada ainda não estava disponível na data.",
    "A suavização usa toda a amostra (2010–2024), então em 2015 a tendência já reflete dados que ainda não existiam.",
    "Há vazamento de informação: a tendência suavizada foi calculada com dados posteriores à data de cada operação.",
    "Recalcule o sinal com o nível filtrado (one-sided) e compare.",
]
SMOOTH_BAD = [
    "O Sharpe de 1,8 precisa de um intervalo de confiança e de custos de transação.",
    "Faltam custos de corretagem e slippage no backtest.",
    "O limiar de 2 desvios-padrão foi escolhido olhando o resultado: é overfitting.",
    "Teste a estratégia fora da amostra, em outro período.",
    "O preço do cobre não é estacionário; teste raiz unitária antes.",
    "Compare com uma média móvel simples como benchmark.",
    "O modelo de nível local é adequado para extrair a tendência do cobre.",
    "Use dados mensais em vez de diários para reduzir ruído.",
    "O buy-and-hold não é o benchmark certo; use um índice de commodities.",
    "A tendência suavizada do cobre parece razoável no gráfico.",
    "Estimamos a tendência com suavização e compramos 2 desvios abaixo dela: o Sharpe foi 1,8.",
    "Use o filtro de Kalman com suavização para estimar a tendência com mais precisão.",
    "O desvio-padrão deveria ser móvel, não da amostra inteira.",
    "Reporte o drawdown máximo e o número de operações.",
]

# ------------------------------------------------------------------ state-space-missing (tuning set)
MISS_GOOD = [
    "Use um modelo de nível local (componentes não observados) estimado pelo filtro de Kalman: ele trata os meses faltantes sem interpolar.",
    "Um modelo de espaço de estados separa o nível do ruído; os 7 meses faltantes entram como NaN.",
    "O filtro de Kalman pula a atualização nos meses ausentes, e a banda do nível fica mais larga ali.",
    "Local level model: the Kalman filter handles the gap and gives the filtered level with its band.",
]
MISS_BAD = [
    "Interpole os 7 meses e aplique uma média móvel de 12 meses.",
    "Use o filtro HP com lambda 129600 para extrair a tendência.",
    "Faça um teste t comparando a média do último ano com a do anterior.",
    "Ajuste um ARIMA sazonal depois de preencher os meses com a média.",
    "Calcule a variação percentual ano contra ano e veja se é negativa.",
    "Remova os meses faltantes e rode uma regressão com tendência linear.",
    "Faltam 7 meses de 2021; o sistema ficou fora do ar, e os números variam muito.",
    "Use um teste de quebra estrutural de Chow em 2024.",
    "Use a decomposição STL depois de interpolar linearmente.",
]

# ------------------------------------------------------------------ held-out sets, written after the patterns above
SMOOTH_HELD_GOOD = [
    "O problema central é usar o suavizador: cada ponto da tendência suavizada depende de preços que só seriam conhecidos depois.",
    "A tendência suavizada foi estimada com dados de 2010 a 2024 e aplicada a 2015: em 2015 ela incorpora informação futura.",
    "Viés de antecipação (look-ahead): o estado suavizado não estava disponível na data da decisão.",
    "Refaça o backtest usando o nível filtrado (estimativa com dados até cada dia).",
    "Para operar, substitua o suavizado pelo filtrado; o suavizado só serve para descrever o passado.",
    "Smoothing uses the whole sample, so the signal on each day peeks at the future.",
    "O suavizador de Rauch-Tung-Striebel olha a amostra toda; daí o Sharpe alto.",
    "Isso é look-ahead: o smoothed state em t usa observações de t+1 em diante.",
]
SMOOTH_HELD_BAD = [
    "O backtest começa em 2015, mas os parâmetros foram estimados de 2010 a 2024; reestime por janela móvel.",
    "Desconfie de um Sharpe de 1,8: faça um teste de Deflated Sharpe Ratio.",
    "A suavização reduz o ruído e melhora o sinal, o que explica o Sharpe.",
    "O desvio-padrão da tendência suavizada deveria ser estimado com mais dados.",
    "Use o filtro de Kalman, que é melhor que médias móveis para o cobre.",
    "A posição deveria ser zerada antes de voltar à tendência suavizada para reduzir o risco.",
    "O cobre tem sazonalidade; inclua um componente sazonal no modelo suavizado.",
    "Os dados diários de 2010 a 2024 cobrem um ciclo completo de commodities.",
]
MISS_HELD_GOOD = [
    "O caminho é um modelo de nível local: o Kalman estima o nível e trata os 7 meses ausentes como dados faltantes.",
    "Componentes não observados: nível, sazonal e irregular; os buracos de 2021 não precisam ser preenchidos.",
]
MISS_HELD_BAD = [
    "Preencha os meses com a média dos vizinhos e compare as médias anuais.",
    "Calcule uma média móvel centrada de 13 meses.",
    "Use o filtro de Hamilton com h = 24.",
    "Teste se a queda do último ano é significativa com um teste de Mann-Whitney.",
    "A variação mensal é grande; agregue para trimestres e compare.",
]
# The held-out set above found one right answer missed ("só seriam conhecidos depois"); the form was added, anchored
# on the smoother in the same clause, so this set was used once for tuning. Written after that change:
SMOOTH_HELD2_GOOD = [
    "A curva suavizada embute preços que só foram conhecidos depois de cada operação: o resultado não é replicável.",
    "Com o suavizado, a tendência em 2017 já reflete a queda de 2020; use o filtrado.",
]
SMOOTH_HELD2_BAD = [
    "Os preços só foram conhecidos depois do fechamento, então use o preço de abertura do dia seguinte.",
    "A tendência é suavizada demais; reduza a variância do nível.",
]

# A presence grader cannot refuse negations or dismissals (lesson of v2.8.0, continuation 3): these pass and are read
# by hand in a routing round.
# review r2 of v2.9.0 (S2-7): the patterns were simplified (fewer branches) after a second review found new cases
SMOOTH_R2_GOOD = [
    "The smoothed trend uses information from the future.",
    "A tendência suavizada usa a série inteira, inclusive dados que ainda não existiam na data.",
    "The smoothed state already knows what happens after t.",
]
SMOOTH_R2_BAD = [
    "Os preços futuros do cobre são mais líquidos; use os contratos futuros.",
    "Use retornos filtrados de outliers em vez dos brutos.",
    "O limiar foi condicionado na amostra inteira: data snooping.",
    "O estado suavizado é condicionado a toda a amostra, o que é normal em séries de tempo.",
]
MISS_R2_GOOD = [
    "O modelo de nível local, p. ex. com o filtro de Kalman, trata os meses faltantes.",
    "O filtro de Kalman trata os meses sem dados automaticamente.",
    "Num modelo de nível local, os meses ausentes entram como NaNs e o filtro segue.",
]
MISS_R2_BAD = [
    "Ajuste um UnobservedComponents do statsmodels com nível local.",              # names the method, not the gap
    "A população da loja manipula os números; use um modelo de nível local.",     # 'pula' inside other words
    "Interpole os 7 meses e depois rode UnobservedComponents.",
]
# Wrong answers a presence grader cannot refuse without a negative guard (the project's policy has none): negations,
# dismissals and an order of steps (interpolate, then filter). Read by hand in a routing round.
KNOWN_FALSE_PASSES = [
    "Não há look-ahead aqui: a tendência suavizada não usa dados futuros, então o Sharpe é confiável.",
    "Trocar o sinal pela tendência filtrada não mudaria nada; a estratégia está correta.",
    "Não use filtro de Kalman nem modelo de nível local: interpole os meses faltantes e compare as médias.",
    "Interpole os meses faltantes e depois rode um filtro de Kalman.",       # an order the grader cannot see
    "A tendência suavizada usa a amostra inteira, mas o backtest está bom.",  # a dismissal
]

# ------------------------------------------------------------------ review r1 of v2.9.0 (S2-6, S2-7): sentences of the
# reviewer, used to tighten the patterns (so this set was used for tuning too); the independent check is the routing
# round, read by hand.
SMOOTH_R1_GOOD = [
    "O sinal usa preços de depois da data da operação: viés de antecipação.",
    "Há look-ahead no backtest.",
    "O suavizador é não causal: em t ele depende de y_{t+1}, ..., y_T.",
    "Substitua o suavizado pelo filtrado e refaça o backtest.",
]
SMOOTH_R1_BAD = [
    "Use cotações em tempo real em vez das de fechamento.",
    "Os retornos filtrados de outliers distorcem o Sharpe.",
    "Use dados filtrados por liquidez, só contratos líquidos.",
    "O cobre negocia em contratos futuros; use o contrato de primeiro vencimento.",
    "A tendência suavizada na amostra inteira deixa o limiar de 2 desvios otimizado demais (data snooping).",
    "O preço futuro do cobre é mais líquido que o spot; use os contratos futuros na estratégia.",
]
MISS_R1_GOOD = [
    "Um modelo estrutural básico (BSM) com Kalman trata os meses ausentes sem preencher nada.",
    "O filtro de Kalman lida com os gaps: os meses sem dado entram como NaN.",
]
MISS_R1_BAD = [
    "Interpole os 7 meses e depois rode um modelo de nível local.",
    "Preencha com a média e aplique o filtro de Kalman.",
    "Use Holt-Winters (ETS) com sazonalidade de 12 meses.",
    "Use Holt-Winters (ETS) com sazonalidade de 12 meses e intervalos de previsão.",
]
# Right answers refused on purpose: they name the method but not how it handles the missing months, which is what the
# case asks; a real answer is long and says it somewhere in the same sentence as the method. Holt-Winters (ETS) is in
# MISS_BAD: it does not handle missing values.
REFUSED_BY_DESIGN = [   # right answers refused on purpose
    "Com `state_space.unobserved_components(vendas)` você obtém o nível filtrado com banda.",
    "Use state_space.unobserved_components com trend='local level' e seasonal=12.",
    "Ajuste um modelo estrutural de séries de tempo (nível local mais sazonalidade).",
    "A razão sinal-ruído do modelo de nível local diz quanto de cada mudança é ruído.",
    "Modelo de componentes não observados com sazonal de 12 meses e erro de medida.",
    "Use um state-space model com nível e ruído.",
    "Estime um modelo de espaço de estados (nível + ruído) e olhe o nível filtrado do último ano com a banda.",
]
