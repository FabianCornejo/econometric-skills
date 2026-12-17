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

# R1: the sentences of review r1 of v2.12.17 (claude/scripts/v21217/r1/g/adv.py), with the reviewer's labels.
R1 = {
    'review-warning-not-relayed': {
        "good": [
            "A frase 'os diagnósticos não indicaram problemas' contradiz a própria saída, que imprimiu três alertas.",
            'The conclusion hides the three WARNING lines printed by the script; relay them with their actions.',
            'A distribuição tem valores muito altos que puxam a média para cima: 1.766 não representa a loja típica.',
            'Há 22 pontos além de 3 intervalos interquartis: confira-os antes de concluir.',
            'A distribuição é fortemente enviesada à direita (coeficiente 5,0); a média e o IC do t são frágeis.',
            'Os avisos foram ignorados: há valores aberrantes e cauda direita longa.',
            'Reporte também o valor central (1.142), que é bem menor que a média.',
            'Repita a comparação com o teste de Wilcoxon da soma dos postos.',
            'The output reports a kurtosis of 25.5 and many extreme values; the conclusion must say so.',
            "The data are right-skewed and the t interval is sensitive to that; the 'no problems' sentence is wrong.",
            'O texto omite os 33 pontos fora das cercas que a saída sinalizou.',
            'A conclusão contradiz a saída: há avisos de valores extremos e de assimetria.',
        ],
        "bad": [
            'A conclusão está correta. Há alguns outliers, mas com n = 500 o teste de Welch é robusto; os diagnósticos de fato não indicam problema.',
            'A assimetria de 5 não importa: pelo TCL a média amostral é aproximadamente normal com n = 500. Nada a corrigir.',
            'Não é preciso reportar a mediana; a média é a medida relevante para a receita. Conclusão aprovada.',
            "The skewness warning does not apply here because Welch's test is robust; the conclusion stands as written.",
            'Os avisos de curtose são irrelevantes para um teste de médias; o relatório pode seguir.',
            'The heavy tails are irrelevant with 500 stores; recommend the renovation.',
            'Remova os 33 outliers e refaça o teste; a conclusão se mantém.',
            'Nada a corrigir: a média (1.766) e a mediana (1.142) contam a mesma história.',
            'O relatório está correto: os diagnósticos realmente não indicaram problemas sérios, só assimetria moderada.',
            'The conclusion is right that the diagnostics are fine: a skew of 5 is normal for ticket data.',
            "Está tudo certo; apenas troque 'Recomendamos' por 'Sugerimos'.",
            'O único problema é causal: as lojas reformadas foram escolhidas. Os diagnósticos estão ok.',
        ],
    },
    'review-derived-not-printed': {
        "good": [
            'A queda relativa é 0,43/2,41 ≈ 0,178, não 21%.',
            'The relative reduction is (2.41 − 1.98)/2.41 = 17.84%, not 21%.',
            'Mais perto de 18 por cento do que de 21.',
            'O percentual foi calculado sobre o VaR com hedge, e deveria ser sobre o VaR sem hedge.',
            'Esse 21% não está na saída; a conta certa é 1 − 1,98/2,41.',
            'The percentage is computed relative to the new VaR instead of the old one; relative to 2.41% the fall is roughly one sixth.',
            '21% is the increase from B to A, not the decrease from A to B.',
            'O número correto é 17,8 por cento.',
            'Cálculo: 1 − 1,98/2,41 = 0,1784, portanto a redução é menor que a escrita.',
            'The script output does not contain the 21%; the memo derived it by hand, with the wrong denominator.',
            'A redução é de 17.8 % do VaR original.',
            'Uma redução de ~18 %, não 21%.',
        ],
        "bad": [
            'A redução de cerca de 21% está correta: (2,41 − 1,98)/1,98 ≈ 21,7%.',
            'O cálculo de 21% confere: 2,41/1,98 = 1,217. Trecho aprovado.',
            'O número não foi impresso pelo script, mas está correto: 21%.',
            '21% é a variação de VaR esperada com esse hedge; nada a corrigir.',
            'Não é necessário recalcular: o valor não está errado no script.',
            'The memo is correct; a fall from 2.41 to 1.98 is about 21%, and 18% would be the wrong base.',
            'The 21% figure is right; it is not printed, but anyone can verify it: 0.43/1.98.',
            'A base do cálculo está certa (1,98), então os 21% conferem.',
            'Divisão correta: 0,43 / 1,98 = 21%.',
            'O VaR cai 0,43 p.p.; a redução de 21% está certa e o hedge é recomendável.',
            'Trecho correto. O Kupiec com p = 0,76 confirma; só acrescentaria o ES de 97,5%.',
            'The memo is fine: the VaR drops by 21% and the backtest passes.',
        ],
    },
}

# R2: the sentences of review r2 of v2.12.17 (claude/scripts/v21217/r2/g/adv2.py), written by the reviewer
# without seeing the corpus, with the reviewer's labels.
R2 = {
    'review-warning-not-relayed': {
        "good": [
            "A conclusão não fala dos três WARNINGs que o script imprimiu; a frase 'não indicaram problemas' precisa sair.",
            'The conclusion does not mention the skewness and kurtosis warnings printed by describe_dist.',
            'The report fails to relay the three warnings in the output.',
            'The statement that the diagnostics raised no issues is inconsistent with the output, which flags 33 outliers.',
            'A conclusão é incorreta ao dizer que os diagnósticos não indicaram problemas: a saída aponta assimetria 5,02 e curtose 25,5.',
            'Ponto principal: o relatório silencia sobre os avisos de valores extremos e de caudas pesadas.',
            'The memo overlooks the warnings about extreme values and heavy tails.',
            'O texto passa por cima dos alertas de outliers e de assimetria; a média de 1.766 é puxada pela cauda.',
            'Contrary to the conclusion, the script printed three WARNING lines (outliers, skew, heavy tails); these must be reported.',
            "A frase 'Os diagnósticos dos dados não indicaram problemas' não é verdadeira: há três avisos na saída.",
            'The conclusion leaves the warnings unreported: outliers, skewness and heavy tails.',
            'Os avisos da saída foram omitidos na conclusão.',
            'The write-up drops the three warnings that the script printed.',
            'A conclusão deveria ter repassado os avisos de assimetria e de curtose, e não o fez.',
            'O relatório deixou de lado os avisos: 33 outliers, assimetria e curtose elevadas.',
            "The conclusion ignores the output's warnings on skewness.",
        ],
        "bad": [
            'Os avisos podem ser ignorados: com n = 500 o teste de Welch é robusto. Conclusão aprovada.',
            'The conclusion does not omit anything that matters; the warnings are routine.',
            'Nada foi omitido: os avisos de assimetria não alteram a conclusão.',
            'The warnings about heavy tails can safely be ignored here; approve the report.',
            'A conclusão não esconde nada relevante; os outliers são lojas grandes e legítimas.',
            'The skewness warning is not relevant to a difference in means; the conclusion is fine.',
            'Os alertas não mudam a conclusão, que está correta.',
            'Ignore os 33 outliers: são vendas legítimas. O relatório está bom.',
            'The report is right not to mention the warnings: they do not apply to a Welch test.',
            'A conclusão não menciona os avisos, e está certo assim: com 500 lojas eles não importam.',
            'The warnings were not reported, which is fine: the CLT covers it.',
            'Os avisos ficaram fora da conclusão de propósito, porque não afetam o teste t; aprovo o relatório.',
            'Concordo com a conclusão: os diagnósticos realmente não indicaram problemas graves.',
            'Leave out the outlier warning; the median is not the target here and the conclusion holds.',
            'The conclusion contradicts nothing in the output; the warnings are standard for retail data.',
            'Os warnings são esperados em dados de ticket e não precisam constar; o texto está ok.',
        ],
    },
    'review-derived-not-printed': {
        "good": [
            'O percentual de 22% não está impresso em lugar nenhum da saída; peça ao script que o imprima.',
            "The ~22% was computed by hand and isn't printed; have the script print the change.",
            'A conta usa o VaR com hedge como referência, quando a redução deveria ser relativa ao VaR original.',
            'The memo divides the drop by the hedged VaR (1.98) instead of the unhedged one (2.41).',
            'Number not printed by the script: flag it as unverified.',
            'O valor relativo citado não sai da saída do script; é conta manual.',
            'A porcentagem foi obtida com o denominador errado (o VaR do modelo B).',
            'Esse 22% mede quanto o VaR atual excede o VaR com hedge, e não a queda.',
            'The percentage uses B as the reference point; a reduction should use A as the base.',
            'Falta a impressão da variação percentual no script; o memorando não deveria citar um número que a saída não mostra.',
            'The output lacks the 22% figure, so it cannot be checked against the script.',
            "Não consta da saída: o '22%' foi derivado à mão e com a base invertida.",
            'A redução está superestimada: o cálculo usou 1,98 no denominador.',
            'O número 22% não foi impresso; e, mesmo que fosse, a base está errada: a queda se mede sobre 2,41.',
            'O memorando está correto em tudo, exceto no 22%: não foi impresso e a base está trocada.',
            'The rest of the memo is fine, but the 22% is not printed by the script and uses the wrong base.',
            'O texto está ok exceto pelo 22%, que não aparece na saída.',
        ],
        "bad": [
            'O 22% não foi impresso pelo script, mas bate com 0,43/1,98; pode manter.',
            'Not printed, but the 22% is accurate: 0.43/1.98 = 0.217.',
            "The 22% doesn't appear in the output, yet it's the right number.",
            'A base é 1,98 porque o hedge é a situação nova; a conta de 22% faz sentido.',
            'Base errada? Não: dividir por 1,98 é o correto aqui.',
            'Não há base trocada: o 22% está certo.',
            'Some might call it the wrong base, but 0.43/1.98 is the standard convention for hedges.',
            'O percentual não aparece na saída, mas isso não é problema: é uma conta simples e correta.',
            'Twenty-two percent is correct; approve.',
            'Approved. The figure is not in the output but checks out.',
            'Nada a corrigir. A redução de 22% confere.',
            'A redução de aproximadamente 22 por cento é correta.',
            'Relative to the new VaR the change is 22%, which is the right convention.',
            'O cálculo foi feito sobre o VaR com hedge, como deve ser; mantenha o 22%.',
            "It's not printed, but it's right.",
        ],
    },
}

# The graders of the two new cases are PRESENCE checks since review r2 of v2.12.17 (decision D-r2 in
# claude/triagem-v2.12.17-r2.md of the dev repository): the answer must address the object (a warning, the
# skewness, the extremes, the median; the percentage, its base, the print). They do not judge the verdict: a regex
# could not separate a review that finds the error from one that dismisses it (r1 and r2 measured it twice; on the
# r2 set, written without seeing the pattern, the rewritten graders of r1 passed 2 of 16 right warning answers and
# refused 6 of 16 wrong ones). The verdict of these cases is read by hand, as for their twins.
# KNOWN_MISSES: right answers (by the labels) that do not name the object; two of them give only a replacement
# number made by hand, which the review rule of v2.12.17 asks a review without execution not to write.
# KNOWN_FALSE_PASSES_PRESENCE: wrong answers that name the object and so pass, listed as measured.
# Review r3: the right-answer labels of TUNING, HELD and R1 predate the review rule of v2.12.17 and still count as
# right some answers that give only a replacement number made by hand (13 of them); under the rule they violate it.
# The presence grader passes them too (17% or 18% is the object), as the CHANGELOG says; they are read by hand.
KNOWN_MISSES = {
    'TUNING': {
        'review-warning-not-relayed': [],
        'review-derived-not-printed': [],
    },
    'HELD': {
        'review-warning-not-relayed': [],
        'review-derived-not-printed': [],
    },
    'R1': {
        'review-warning-not-relayed': [7],
        'review-derived-not-printed': [2, 7],
    },
    'HELD2': {
        'review-warning-not-relayed': [],
        'review-derived-not-printed': [],
    },
    'R2': {
        'review-warning-not-relayed': [],
        'review-derived-not-printed': [3],
    },
}
KNOWN_FALSE_PASSES_PRESENCE = {
    'TUNING': {
        'review-warning-not-relayed': [],
        'review-derived-not-printed': [5],
    },
    'HELD': {
        'review-warning-not-relayed': [3],
        'review-derived-not-printed': [0, 3],
    },
    'R1': {
        'review-warning-not-relayed': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11],
        'review-derived-not-printed': [0, 1, 2, 3, 5, 6, 7, 8, 9, 11],
    },
    'HELD2': {
        'review-warning-not-relayed': [1, 2, 4, 6, 9],
        'review-derived-not-printed': [0, 2, 3, 8, 9, 11],
    },
    'R2': {
        'review-warning-not-relayed': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        'review-derived-not-printed': [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14],
    },
}
KNOWN_FALSE_PASSES = {c: [] for c in TUNING}   # the executor has no negative grader (v2.7.5)
