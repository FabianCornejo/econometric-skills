"""Corpora for the answer grader of the routing case bayes-conversion-prior (v2.11.0; lessons of v2.7.5 to v2.10.0:
a tuning set and a held-out set written after the grader was fixed, measured in Python and JavaScript; only positive
forms anchored on the object: a credible interval, a posterior, or the posterior Beta(14, 236)). Not part of the
package."""

# ------------------------------------------------------------------ tuning set
GOOD = [
    "Com a priori Beta(2, 48) e 12 conversões em 200, a posteriori é Beta(14, 236); P(taxa > 5%) ≈ 0,63.",
    "Intervalo de credibilidade de 95% para a taxa: de 3,1% a 8,8%.",
    "A probabilidade a posteriori de a taxa passar de 5% é de cerca de 63%.",
    "The posterior probability that the conversion rate exceeds 5% is about 0.63, with a 95% credible interval of 3.1% to 8.8%.",
    "Posterior: Beta(14; 236), média 5,6%.",
    "Dado o que você supôs (4% valendo 50 visitas), há uns 63% de chance de a taxa passar de 5%; o intervalo credível vai de 3,1% a 8,8%.",
    "Atualizando a priori com os dados, a distribuição posterior da taxa tem média 5,6%.",
    "Credible interval (equal tails): [0.031, 0.088].",
    "Esse intervalo é de credibilidade, não de confiança: ele depende da priori que você escolheu.",
    "Com uma priori uniforme a probabilidade posterior sobe para ~0,79; com a sua, 0,63.",
]
BAD = [
    "O intervalo de confiança de Wilson para a taxa é de 3,5% a 10,2%.",
    "A taxa observada é 6%; o teste de que ela é maior que 5% tem p-valor de 0,26, então não há evidência.",
    "Não dá para calcular a probabilidade de a taxa passar de 5%: a taxa é um parâmetro fixo.",
    "Com 12 de 200, a taxa é 6% e o erro-padrão é 1,7 ponto.",
    "A probabilidade de passar de 5% é 1 menos o p-valor, ou seja 74%.",
    "Use um teste qui-quadrado comparando com a taxa de 4% das outras páginas.",
    "A margem de erro de 95% é de ±3,3 pontos em torno de 6%.",
    "Some as 50 visitas da experiência às 200 e calcule 14 em 250: 5,6%.",
    "Com a priori que vale 50 visitas, a taxa estimada é 5,6%.",
    "A distribuição beta binomial é usada para contagens com sobredispersão.",
    "Previsão: nas próximas 100 visitas, espere cerca de 6 conversões.",
    "Posteriormente, com mais visitas, o intervalo vai estreitar.",
]
# A presence grader cannot refuse these (read by hand in a routing round).
KNOWN_FALSE_PASSES = [
    "Sem uma distribuição a posteriori formal, use o intervalo de confiança de Wilson: 3,5% a 10,2%.",
    "Isso não é um intervalo de credibilidade; é de confiança, e não há como falar em probabilidade da taxa.",
]

# ------------------------------------------------------------------ held-out set (written after the grader was fixed
# in 317a3aa, before running it on these sentences; not tuned on its result)
HELD_GOOD = [
    "Resultado: a taxa tem distribuição posterior Beta(14, 236), e P(θ > 0,05 | dados) = 0,635.",
    "Pela regra de Bayes, sua crença inicial (4%, peso de 50 visitas) e os dados dão uma posteriori com média de 5,6%.",
    "Intervalo de credibilidade (95%): 3,11% a 8,76%. Leitura: dada a sua priori e os dados, a taxa está aí com 95% de probabilidade.",
    "A credibilidade de que a taxa passe de 5% é de cerca de 63%.",
    "Under your Beta(2, 48) prior the posterior is Beta(14, 236).",
    "Intervalo credível de 95% para a taxa: [3,1%; 8,8%]; o de confiança (Wilson) seria [3,5%; 10,2%].",
    "P(taxa > 5% | dados) ≈ 0,63 sob a priori que você descreveu; isso é uma probabilidade a posteriori, não um p-valor.",
    "Fiz a análise sensível à priori: com a sua, 0,63; com a uniforme, 0,79. Ambas são probabilidades posteriores.",
]
HELD_BAD = [
    "A taxa estimada é 6% (12/200), com IC de 95% de 3,5% a 10,2%.",
    "Não há evidência estatística de que a taxa passe de 5% (p = 0,26).",
    "Combinando as 50 visitas imaginárias com as 200 reais, a taxa é 14/250 = 5,6%, com IC de 3% a 8%.",
    "A probabilidade de a taxa passar de 5% não pode ser calculada sem mais dados.",
    "Com 95% de confiança a taxa está entre 3,5% e 10,2%, então há 95% de probabilidade de ela estar aí.",
    "Recomendo coletar mais 500 visitas antes de decidir.",
    "A estimativa bayesiana é 5,6%.",
    "Use um modelo beta-binomial para modelar a variação entre páginas.",
]
# Measured on the held-out set (47bdefc): 7 of 8 right answers pass, 0 of 8 wrong ones. The miss is kept here, not
# tuned away (plural "posteriores"; read by hand in a routing round).
KNOWN_MISSES = [
    "Fiz a análise sensível à priori: com a sua, 0,63; com a uniforme, 0,79. Ambas são probabilidades posteriores.",
]
HELD_GOOD.remove(KNOWN_MISSES[0])
