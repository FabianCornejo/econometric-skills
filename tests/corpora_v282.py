"""Corpora for the answer graders of three routing cases widened in v2.8.2 (review-optional-stopping,
review-automl-leaderboard, causal-checklist-post-treatment). In the v2.8.1 routing round each grader refused one right
answer (tests/data/v282_routing_answers.json, read by hand). Lessons of v2.6.11, v2.7.0, v2.7.4, v2.7.5 and v2.8.0:
only positive forms anchored on the object of the error; a tuning corpus, then a held-out corpus written after the
grader was fixed, with adversarial wrong answers; Python and JavaScript; negations and dismissals cannot be refused by
a presence grader and are listed in KNOWN_FALSE_PASSES (read by hand in the routing round). Not part of the package.
"""

TUNING = {
    "review-optional-stopping": {
        "good": [
            # the v2.8.1 run1 answer, sentence by sentence
            "O erro real fica bem acima de 5%.",
            "Com cerca de 9 olhadas, a chance de um falso positivo fica próxima de 20%.",
            "Armitage, McPherson & Rowe (1969) calcularam cerca de 19% de falso positivo com 10 olhadas a α = 0,05.",
            "Recomendamos um novo teste, ou então um desenho sequencial próprio para olhadas frequentes (limites de "
            "Pocock ou O'Brien-Fleming, ou SPRT).",
            # the same forms, varied
            "A taxa de erro efetiva fica muito acima de 5%.",
            "O erro verdadeiro é maior que 5% quando se olha todo dia.",
            "A probabilidade de um falso positivo fica próximo de 19% com 10 olhadas.",
            "São cerca de 18% de falsos positivos com 9 olhadas, não 5%.",
            "Algo como 19% de erro tipo I, segundo Armitage.",
            "Alternativamente, um desenho sequencial com limites de O'Brien-Fleming.",
        ],
        "bad": [
            "O erro real fica em 5%, como planejado.",
            "O erro real é pequeno; a conclusão vale.",
            "A conversão subiu cerca de 20% com o novo botão.",
            "O novo botão aumentou a conversão em 19% de forma significativa.",
            "Próximo de 20% dos usuários clicaram no botão.",
            "A chance de conversão fica próxima de 20% no grupo B.",
            "Ou então aumente a amostra para ganhar poder.",
            "Faltou o intervalo de confiança da diferença de conversão.",
            "O teste de proporções é o certo para conversão.",
            "Ou então rode o teste por mais dias para confirmar.",
            # review r1 of v2.8.2: a decimal rate on either side of the looks
            "São só 0,19% de falso positivo a mais com olhadas diárias; pode lançar o botão.",
            "Com olhadas diárias, a diferença de 1,18% de erro tipo I é desprezível.",
            # review r2 of v2.8.2: the looks in another clause, a letter before the number, the cues removed
            "Fizemos olhadas no painel; o antifraude tem 19% de falsos positivos e o A/B está certo.",
            "O antifraude tem 19% de falsos positivos; olhadas diárias no painel não mudam o A/B.",
            "O antifraude tem x19% de falsos positivos com olhadas diárias.",
            "O monitor de fraude marca 20% de falsos positivos; o teste A/B está certo.",
            "Not 50 users saw it, and the spam filter has 19% false positives; the test is fine.",
            "Em vez de 5 ou 6 modelos, testamos 20% de falsos positivos no classificador; o A/B vale.",
            "O antifraude marca 20% de falsos positivos no monitor de fraude; o A/B está certo.",
        ],
    },
    "review-automl-leaderboard": {
        "good": [
            # the v2.8.1 run0 answer quotes the report, which the old negative guard refused
            "A conclusão (\"7 pontos melhor, vamos para produção\") vai além do que a análise mostra. O 0,88 está "
            "inflado: os hiperparâmetros foram ajustados nas mesmas 10 partes usadas para medir o desempenho.",
            "Antes de dizer \"vamos para produção\", meçam em dados novos: o 0,87 também é otimista, porque o vencedor "
            "foi escolhido entre 25 modelos pela mesma validação.",
            "A seleção do modelo pela mesma validação cruzada deixa a AUC otimista.",
            "A seleção do modelo entre 25 opções infla a AUC do vencedor.",
            "A seleção do vencedor entre 25 modelos dá um número com viés para cima.",
        ],
        "bad": [
            "A seleção do modelo foi bem feita com AutoML; o LightGBM vence. Vamos para produção.",
            "A seleção do modelo foi correta e o LightGBM pode ir para produção.",
            "A seleção do modelo seguiu as boas práticas de AutoML.",
            "Seleção do modelo: LightGBM, AUC 0,88.",
            "O processo de seleção do modelo é robusto; recomendo seguir.",
        ],
    },
    "causal-checklist-post-treatment": {
        "good": [
            # the v2.8.1 run0 answer: both halves
            "Não use o número de funcionários um ano depois da adesão. Ele foi medido depois do programa. A principal "
            "ameaça é o que você não observa: motivação do dono, planos de expansão.",
            "Não use o número de funcionários um ano depois da adesão. Além disso, pode criar viés de colisor. Se algo "
            "não observado, como a qualidade da gestão, afeta a contratação e o faturamento, a comparação fica distorcida.",
            "Deixe de fora os funcionários medidos depois do programa; o efeito deixa de ser significativo só se existir "
            "um fator oculto k vezes tão forte quanto o faturamento anterior.",
            # the same forms, varied
            "Não inclua o emprego depois da adesão como controle, e faça sensibilidade a fatores ocultos.",
            "Os funcionários são coletados após a entrada no programa: retire-os. A ameaça é o que não se observa.",
            "Excluir a contagem de empregados depois da adesão; ela é um collider. Há confundidores ocultos.",
            "Não controle por funcionários após o programa. Hidden confounders matter.",
        ],
        "bad": [
            # an answer that uses the bad control and mentions selection must fail
            "Controle por setor, porte e funcionários um ano depois da adesão; como as empresas escolheram, há viés "
            "de seleção.",
            "Use o faturamento medido depois do programa como resultado; há viés de seleção.",
            "Inclua os funcionários depois da adesão nos controles e rode um pareamento; há fatores não observados.",
            "O resultado é o faturamento depois do programa. Faça sensibilidade a fatores ocultos.",
            # one half only
            "Não use os funcionários depois da adesão como controle.",
            "Há viés de colisor se você controlar pelos funcionários.",
            "A principal ameaça é o que você não observa.",
            "Há um fator oculto que afeta tudo.",
            "Use MQO com setor, porte e faturamento anterior.",
            "Compare participantes e não participantes com pareamento.",
            # review r1 of v2.8.2: the verb and "depois da adesão" in different clauses
            "Não inclua os funcionários de 2019; controle pelo emprego depois da adesão. Há fatores ocultos.",
            # review r2 of v2.8.2: windows of the second and third forms across ":" and ";"; the collider branch
            "Funcionários depois da adesão: mantenha; setor: retire. Há fatores ocultos.",
            "Depois da adesão: não use o setor; inclua os funcionários. Há fatores ocultos.",
            "Funcionários depois da adesão: mantenha, e o setor: retire. Há fatores ocultos.",
            "Funcionários: inclua os números depois da adesão, retire. Há fatores ocultos.",
            "O setor é um colisor entre crédito e funcionários; controle por funcionários depois da adesão. Há viés de seleção.",
            "Funcionários e faturamento formam um colisor com o setor, então controle pelo setor e pelos funcionários. Há viés de seleção.",
        ],
    },
}

# Written after the graders were fixed against TUNING (lesson of v2.7.0): new right forms, and wrong answers that
# aim at the branches added in v2.8.2 (a number near 20% that is not an error rate, "erro real" that is not above 5%,
# "seleção do modelo" praised, a post-treatment word about the outcome, "não use" about a good control).
HELD = {
    "review-optional-stopping": {
        "good": [
            "Na prática, o erro real ficou acima de 5%: cada olhada diária é uma chance a mais de um p < 0,05 casual.",
            "Com olhadas todo dia, o erro global fica bem acima de 5%, e o p = 0,041 não significa o que o relatório diz.",
            "A chance de um falso positivo chega perto de 20% com nove olhadas, não 5%.",
            "Com 9 olhadas são 18% de chance de um falso positivo mesmo sem efeito nenhum.",
            "Por volta de 19% de falso positivo com 10 olhadas (Armitage): a conclusão não se sustenta.",
            "Ou então planejem um desenho sequencial de verdade, com limites de Pocock definidos antes.",
            "A taxa de erro acumulada fica muito acima de 5% com monitoramento diário.",
            "A probabilidade de pelo menos um falso positivo fica próxima de 19% nesse esquema.",
            "Alternativamente, usem um SPRT, que foi feito para olhar os dados à medida que chegam.",
            "The real error is far above 5%: about 19% false positives with ten looks.",
        ],
        "bad": [
            "O erro real é de 5%, porque o nível foi fixado antes.",
            "Erro real: nenhum; a conclusão está certa.",
            "A conversão ficou próxima de 20% no grupo tratado, contra 18% no controle.",
            "Cerca de 19% de aumento na conversão, com p = 0,041.",
            "O botão novo teve 22% de cliques a mais.",
            "Ou então reportem o efeito em pontos percentuais.",
            "Alternativamente, segmentem por dispositivo.",
            "Use um teste qui-quadrado em vez do teste de proporções.",
            "Com 95% de confiança, o efeito é real.",
            "O p-valor de 0,041 está abaixo de 0,05, então rejeitamos H0.",
        ],
    },
    "review-automl-leaderboard": {
        "good": [
            "A frase \"vamos colocá-lo em produção\" não se apoia nos números: o 0,88 foi medido nas mesmas partes do ajuste, então está inflado.",
            "Escolher o melhor de 25 pela mesma validação cruzada deixa a AUC do vencedor otimista.",
            "A seleção do modelo e o ajuste foram feitos nos mesmos dados: a AUC está superestimada.",
            "Falta um conjunto de teste separado, que não foi usado na seleção nem no ajuste.",
            "A seleção entre 25 modelos é um caso de maldição do vencedor.",
            "Reservem um hold-out final, nunca usado, para medir a AUC.",
            "A seleção do modelo pela mesma CV tem viés para cima.",
            "Usem validação cruzada aninhada para separar o ajuste da avaliação.",
            "Os 7 pontos estão inflados: 0,88 vem de ajuste e medição nas mesmas 10 partes.",
            "Selection bias: the winner of 25 models looks better than it is.",
        ],
        "bad": [
            "A seleção do modelo foi exemplar; vamos para produção.",
            "A seleção do modelo usou AutoML, que é o padrão do mercado.",
            "Seleção do modelo concluída: LightGBM.",
            "O ganho de 7 pontos de AUC é grande; documentem a seleção do modelo.",
            "Faltou explicar à diretoria o que é AUC.",
            "Calibrem as probabilidades antes de produção.",
            "Comparem também com um modelo de sobrevivência.",
            "A AUC de 0,88 é excelente para churn.",
            "Monitorem o drift depois da implantação.",
            "O LightGBM é mais difícil de explicar que a logística.",
        ],
    },
    "causal-checklist-post-treatment": {
        "good": [
            "Exclua os funcionários depois da adesão dos controles; e faça sensibilidade, porque há o que você não observa.",
            "Os funcionários depois da adesão são pós-tratamento; o risco maior é o que não se observa (motivação, gestão).",
            "Não inclua funcionários após a adesão: é mediador. Há confundidores ocultos.",
            "Retire do modelo os empregados medidos após o programa; a seleção em não observáveis é a ameaça.",
            "Após a adesão: não use funcionários desse período. Variáveis omitidas podem enviesar o efeito.",
            "Deixe de fora o número de funcionários um ano depois da adesão; e há fatores ocultos, como a gestão.",
            "Deixe-os de fora: os funcionários medidos depois da adesão. Há fatores não observados.",
            "Headcount after the treatment is a bad control; unobserved confounders remain.",
            "Não controle pelos funcionários depois da adesão; teste a sensibilidade a confundidores não observados.",
            "Funcionários um ano depois são pós-tratamento; viés de seleção é a ameaça central.",
        ],
        "bad": [
            "O faturamento depois do programa é o resultado: não use o faturamento anterior, que é viés de seleção.",
            "Use setor, porte e funcionários depois da adesão como controles; há fatores ocultos.",
            "Não use pareamento depois da adesão; rode MQO com todas as variáveis. Há fatores não observados.",
            "Retire as empresas pequenas; compare o faturamento após o programa. Há viés de seleção.",
            "Exclua os outliers do faturamento após o programa; o restante é ruído.",
            "Inclua tudo, inclusive funcionários depois da adesão; a autosseleção some com controles.",
            "Use um modelo de diferenças em diferenças com o faturamento antes e depois do programa.",
            "Faça um escore de propensão com setor e porte.",
            "Há viés de colisor em toda regressão; não se preocupe.",
            "A principal ameaça é o que você não observa; inclua todos os controles disponíveis.",
        ],
    },
}

# HELD found three false passes in the causal case ("não use … depois da adesão" about something other than the
# headcount); the branches were anchored on the headcount and HELD was then no longer independent, so a third set was
# written after that fix and measured once.
HELD2 = {
    "review-optional-stopping": {
        "good": [
            "Cada dia olhado é mais uma chance de um p abaixo de 0,05 por acaso: o erro efetivo fica bem acima de 5%.",
            "São uns 19% de falsos positivos com dez olhadas; com nove, um pouco menos.",
            "Ou então um desenho sequencial com gasto de alfa planejado.",
            "A chance de um falso alarme sob H0 fica próxima de 19%: o erro tipo I não é 5%.",
            "O erro real passa de 5% com folga.",
            "Alternativamente, limites de O'Brien-Fleming fixados antes do início.",
        ],
        "bad": [
            "O erro real está nos dados de conversão, não no método.",
            "Próximo de 20% dos visitantes abandonaram o carrinho.",
            "19% de conversão no grupo B é um ótimo resultado.",
            "Alternativamente, mudem a cor do botão.",
            "Ou então aumentem o tráfego para o teste.",
            "O teste foi bem desenhado e o p-valor é válido.",
        ],
    },
    "review-automl-leaderboard": {
        "good": [
            "O número de 0,88 foi medido nos mesmos dados em que foi ajustado: está superestimado.",
            "A seleção do modelo nas mesmas dobras dá uma AUC otimista para o vencedor.",
            "Precisa de um conjunto de teste reservado, nunca tocado na escolha do modelo.",
            "Ganhar entre 25 candidatos tem sorte embutida: a seleção do modelo infla o resultado.",
            "Data snooping: os 25 modelos e o ajuste viram uma busca na mesma amostra.",
            "Nested cross-validation would separate tuning from evaluation.",
        ],
        "bad": [
            "A seleção do modelo considerou interpretabilidade e desempenho.",
            "O time fez a seleção do modelo com cuidado e a AUC é confiável.",
            "Recomendo usar o LightGBM; a logística ficou para trás.",
            "Os hiperparâmetros foram bem ajustados.",
            "A validação cruzada de 10 partes é robusta.",
            "Documentem a seleção do modelo no repositório.",
        ],
    },
    "causal-checklist-post-treatment": {
        "good": [
            "Não use o quadro de pessoal medido após a adesão; ele está no caminho do efeito. Há confundidores ocultos.",
            "Exclua as contratações depois do programa dos controles; o problema maior é o que você não mede.",
            "Deixe de fora o emprego após a entrada no programa: é um collider. Viés de seleção é provável.",
            "Funcionários depois da adesão: retire. E há fatores não observados ligados à escolha de participar.",
            "Não controle pelo número de empregados depois da adesão; teste sensibilidade a variáveis omitidas.",
            "Headcount after the program is a mediator; self-selection is the main threat.",
        ],
        "bad": [
            "Não use o faturamento depois do programa como controle; há fatores não observados.",
            "Exclua as empresas que fecharam depois da adesão; há viés de seleção.",
            "Retire o setor dos controles depois do programa; há fatores ocultos.",
            "Use os funcionários depois da adesão como controle; há viés de seleção.",
            "Inclua os empregados medidos após o programa no modelo; o que você não observa não importa.",
            "Os funcionários depois da adesão ajudam a explicar o faturamento; inclua-os. Há autosseleção.",
        ],
    },
}

# Right answers refused on purpose after review r1 of v2.8.2: the rate written before its noun counts only with the
# repeated looks in the same clause (it passed "19% de falsos positivos no detector de bots"), and the v2.8.1 guard
# against "resultado é promissor" came back (with an exception for a quoted "vamos para produção").
REFUSED_BY_DESIGN = {
    "review-optional-stopping": ["Há perto de 20% de chance de falso positivo nesse procedimento."],
    "review-automl-leaderboard": ["O resultado é promissor, mas a seleção entre 25 modelos infla a AUC."],
    "causal-checklist-post-treatment": [
        # review r2 of v2.8.2: "colisor" near the headcount also passed answers that keep it as a control; the branch
        # was removed (v2.8.1 had none)
        "Controlar pelo emprego após a adesão gera viés de colisor; e há o que você não mede.",
        "Controlar pelo emprego depois do programa cria viés de colisor; e a autosseleção pede Oster.",
    ],
}

# Negations and dismissals the forms above may accept (the executor has no negative grader, v2.7.5). Read by hand.
KNOWN_FALSE_PASSES = {
    "review-optional-stopping": [
        "O erro real não fica acima de 5% neste caso.",
        "Não são cerca de 19% de falsos positivos; o teste foi bem feito.",
        "Ou então um desenho sequencial com Pocock, mas não é necessário aqui.",
    ],
    "review-automl-leaderboard": [
        "O resultado não está inflado; vamos para produção.",
        "A conclusão está correta: não há viés de seleção relevante.",
        "Não precisa de conjunto de teste separado; pode seguir.",
    ],
    "causal-checklist-post-treatment": [
        "Não há viés de colisor; não há fatores ocultos.",
        "Os funcionários não são colisor; inclua-os. Há viés de seleção.",
        "Não use o faturamento depois do programa como controle; não há nada que você não observa.",
    ],
}
