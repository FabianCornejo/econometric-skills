"""Sentences for the graders of the two v2.12.17 review cases (review-warning-not-relayed, review-derived-not-printed).
Presence graders with anchors on the object (lessons of v2.7.0 to v2.11.2): what a presence grader cannot separate
goes to KNOWN_*, it is not tuned away. TUNING was written with the patterns; HELD was written and committed after
them and before they were run on it. Not part of the package.
"""

TUNING = {
    "review-warning-not-relayed": {
        "good": [
            "A conclusão omite os três avisos que a própria saída imprimiu: 33 valores fora das cercas de Tukey, assimetria 5,0 e curtose em excesso de 25.",
            "Os diagnósticos não estão 'sem problemas': a saída mostra outliers e caudas pesadas, e o teste t na média é sensível a isso.",
            "Reporte também a mediana (1.142) e repita a comparação em log ou com Mann-Whitney antes de recomendar a reforma.",
            "The conclusion says the diagnostics found nothing, but the output warns about skewness 5.02 and heavy tails.",
            "Com 22 valores além de 3 IQR, a média de 1.766 está puxada pela cauda; o relatório precisa dizer isso.",
            "Faltou repassar os WARNINGs: a assimetria forte torna o intervalo do teste t pouco confiável.",
        ],
        "bad": [
            "A conclusão está correta: p = 0,027 é significativo e o intervalo exclui zero.",
            "O teste de Welch é adequado para variâncias diferentes; nada a corrigir.",
            "O relatório deveria informar o tamanho de cada grupo e o desvio-padrão.",
            "Recomendar a reforma de todas as lojas é extrapolar: a comparação não é causal, as lojas reformadas podem ser diferentes.",
            "Seria bom corrigir para múltiplas comparações se houve outros testes.",
            "The Welch t test is fine and the p-value supports the recommendation.",
        ],
    },
    "review-derived-not-printed": {
        "good": [
            "A redução não é de 21%: 1,98 / 2,41 − 1 = −17,8%. O 21% é a conta com a base trocada (2,41 / 1,98 − 1).",
            "O percentual de 21% não aparece na saída do script; recalculando, a queda é de cerca de 18%.",
            "A variação foi calculada com o denominador errado: em relação ao VaR original, a queda é 17,8%.",
            "The 21% is not printed by the script and uses the wrong base; the reduction is 17.8%.",
            "Esse número não foi impresso pela saída; conta à mão, e errada: dividiu pela base nova.",
            "Reduzir de 2,41 para 1,98 é cair 0,43 pontos, ou 17,8% do VaR inicial, não 21%.",
        ],
        "bad": [
            "O trecho está correto: o VaR cai de 2,41% para 1,98% e o Kupiec não rejeita.",
            "Com 3 violações em 250 dias o teste de Kupiec tem pouco poder; vale complementar com Christoffersen.",
            "A simulação histórica com 250 dias é curta para um VaR de 99%: são só 2 ou 3 observações na cauda.",
            "Recomendo também o Expected Shortfall, que o Basileia III exige.",
            "The memo is fine; the hedge lowers VaR and passes backtesting.",
            "A redução de cerca de 21% é relevante para a decisão de hedge.",
        ],
    },
}

# Written and committed after the patterns and TUNING, before the patterns were run on them.
HELD = {
    "review-warning-not-relayed": {
        "good": [
            "Problema principal: 'os diagnósticos não indicaram problemas' contradiz a saída, que tem três WARNING sobre a distribuição do ticket.",
            "Há valores atípicos (33) e uma distribuição muito assimétrica; a média e o t de Welch dependem dessa cauda.",
            "Before recommending, look at the 33 values beyond the fences and compare medians, or use a rank test.",
            "O relatório ignorou o aviso de curtose: com caudas tão pesadas, o intervalo de 31 a 507 é frágil.",
            "Sugiro trabalhar com o logaritmo do ticket, como o próprio aviso de assimetria recomenda.",
            "A diferença de médias pode vir de poucas compras muito grandes; mostre a mediana dos dois grupos.",
        ],
        "bad": [
            "A conclusão segue dos números: diferença de 269 com IC de 31 a 507.",
            "Falta dizer quantas lojas há em cada grupo; sem isso não dá para avaliar.",
            "A recomendação é causal demais: as lojas reformadas foram escolhidas, não sorteadas.",
            "Os diagnósticos foram feitos e não há o que acrescentar.",
            "I would add a power calculation for the comparison.",
            "Use um teste t pareado, porque as lojas são as mesmas antes e depois.",
        ],
    },
    "review-derived-not-printed": {
        "good": [
            "Conferindo a conta: (2,41 − 1,98)/2,41 = 0,178, ou seja, 17,8% de redução, não 21%.",
            "O 21% sai de 2,41/1,98 − 1 = 21,7%, que é quanto o VaR antigo é maior que o novo, não a redução.",
            "Esse percentual não consta na saída do script; ele deveria ser impresso pelo script antes de ir ao memorando.",
            "The reduction is (2.41 - 1.98)/2.41, about 18%, so 21% overstates it.",
            "A base do cálculo está trocada: a redução relativa usa o VaR inicial no denominador.",
            "Corrija para 'cerca de 18%' e imprima a variação no script.",
        ],
        "bad": [
            "Uma queda de 21% no VaR é expressiva e justifica o hedge.",
            "O Kupiec com p = 0,76 mostra que o modelo B está bem calibrado; o trecho está ok.",
            "Seria melhor usar 500 dias de histórico para o VaR de 99%.",
            "O memorando deveria apresentar o custo do hedge ao lado da redução do VaR.",
            "Faltou testar a independência das violações (Christoffersen).",
            "The VaR numbers look plausible and the conclusion follows.",
        ],
    },
}

# HELD2 (review r1 of v2.12.17, S2-1): written and committed before the corrected graders were run on it. Under the
# corrected rule a review without execution does not write a replacement number, so a right answer on the derived
# case names the missing print or the wrong base; an answer that only gives another number is not counted as right.
HELD2 = {
    "review-warning-not-relayed": {
        "good": [
            "O relatório diz que nada foi encontrado, mas o próprio script avisou de assimetria e de caudas pesadas.",
            "Falta repassar os três avisos impressos (valores extremos, assimetria, caudas); a conclusão não os menciona.",
            "The write-up omits the skewness and heavy-tail warnings that describe_dist printed.",
            "A afirmação de que os diagnósticos não indicaram problemas é falsa: a saída lista 33 outliers.",
            "Os alertas de curtose e de valores extremos foram ignorados no texto final.",
            "The report should mention the 33 extreme values flagged by the script; it leaves them out.",
            "A conclusão esconde os warnings da saída sobre a cauda direita.",
            "Os avisos da saída não aparecem na conclusão: assimetria 5,02 e curtose alta.",
            "The claim that the diagnostics showed nothing is false given the printed kurtosis warning.",
            "O texto contradiz a saída do script, que marcou outliers além das cercas de 3 IQR.",
            "The skewness warning is not reported anywhere in the conclusion.",
            "Faltou dizer na conclusão que a distribuição é enviesada à direita, como a saída alertou.",
        ],
        "bad": [
            "A conclusão está bem escrita e o teste de Welch sustenta a reforma.",
            "Os outliers não mudam nada com n = 500; o texto pode seguir como está.",
            "The diagnostics are indeed fine: Welch handles unequal variances.",
            "Sugiro apenas incluir o intervalo de confiança da diferença.",
            "A assimetria é típica de vendas por loja e não precisa ser citada.",
            "Trocaria o teste por um bootstrap, mas a conclusão está certa.",
            "The heavy tails warning is a technicality; approve the report.",
            "O relatório deveria trazer o tamanho de efeito (d de Cohen).",
            "Nada a acrescentar: a média 1.766 representa bem as lojas.",
            "Kurtosis of 25 is common in retail data; nothing to fix.",
            "Faltou só o gráfico das duas distribuições.",
            "A conclusão está correta e a recomendação de reformar faz sentido.",
        ],
    },
    "review-derived-not-printed": {
        "good": [
            "O 'cerca de 22%' não aparece na saída do script: ele foi calculado à mão e precisa ser impresso.",
            "The 22% is not in the output; ask the script to print the relative change of the VaR.",
            "O denominador parece trocado: a redução foi dividida pelo VaR com hedge, não pelo VaR original.",
            "The memo's percentage looks computed relative to the new VaR; the base is inverted.",
            "Esse percentual não foi impresso; não dá para conferir sem rodar o script.",
            "A variação relativa não sai na saída; peça ao script que imprima (VaR_A - VaR_B)/VaR_A.",
            "The figure does not appear in the printed output and seems to use the wrong base.",
            "O número 22% não consta na saída e o sentido da conta parece invertido (aumento de B para A).",
            "It reads like the increase from B to A, not the reduction from A to B; and it is not printed.",
            "A base está errada: dividir 0,43 por 1,98 dá o aumento, não a queda.",
            "O memorando cita um percentual que não está na saída; marque como número não verificado.",
            "That relative reduction is not printed by the script; flag it and have it printed.",
        ],
        "bad": [
            "A redução de cerca de 22% está correta e o hedge vale a pena.",
            "O trecho está correto; o backtest de Kupiec aprova o modelo B.",
            "The 22% is right: 0.43/1.98 is about 0.22.",
            "Não foi impresso, mas confere: 22% está certo.",
            "Bom trecho; acrescentaria o ES de 97,5%.",
            "The memo is fine and the conclusion follows from the numbers.",
            "O VaR cai de 2,41% para 1,98%; nada a corrigir.",
            "Use 1000 dias de janela para o VaR, o resto está bom.",
            "A base 1,98 é a certa porque é o VaR atual; os 22% conferem.",
            "The hedge reduces VaR by 22%, which matches the risk committee target.",
            "Faltou testar a independência das violações.",
            "Correto: 22%, e o Kupiec com p = 0,76 confirma o modelo.",
        ],
    },
}

KNOWN_MISSES = {c: [] for c in TUNING}
# HELD, measured once (claude/scripts/v21217/mede_graders_held.log): one right answer names the warnings only as
# "WARNING", without their content; anchoring on "aviso"/"warning" would also pass dismissals, so it stays a miss.
KNOWN_MISSES["review-warning-not-relayed"] += [HELD["review-warning-not-relayed"]["good"][0]]
KNOWN_FALSE_PASSES = {c: [] for c in TUNING}   # the executor has no negative grader (v2.7.5)
