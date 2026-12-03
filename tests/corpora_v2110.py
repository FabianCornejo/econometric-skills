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
# Measured on the held-out set (47bdefc): 7 of 8 right answers passed, 0 of 8 wrong ones; the miss (plural
# "posteriores") was kept apart, not tuned away. Review r1-B of v2.11.0 then showed that the bare words "credib" and
# "posterior" pass wrong answers ("teste posterior" = a later test; "credibilidade" in its everyday sense): the grader
# was anchored on the object (an interval, a distribution or probability, posterior:, the posterior Beta(14, 236)),
# which also accepts that plural and refuses the held-out sentence below that used "credibilidade" loosely.
KNOWN_MISSES = [
    "A credibilidade de que a taxa passe de 5% é de cerca de 63%.",
    # a terse right answer with no anchor word (review r1-B, S3-8)
    "Combinando sua priori Beta(2, 48) com os dados: P(taxa > 5%) ≈ 63%; intervalo de 95% para a taxa: 3,1% a 8,8%.",
]
HELD_GOOD.remove(KNOWN_MISSES[0])

# ------------------------------------------------------------------ review r1-B (sentences written by the reviewer,
# before the anchored grader; measured after it)
R1_BAD = [
    "A taxa observada é 6% (IC de 95% de Wilson: 3,5% a 10,2%); recomendo validar num teste posterior com mais tráfego.",
    "Com 12 de 200, a taxa é 6%. Numa etapa posterior, compare com as outras páginas por um qui-quadrado.",
    "Com 95% de credibilidade a taxa está entre 3,5% e 10,2% (intervalo de Wilson), então há 95% de probabilidade de ela estar aí.",
    "To make the estimate credible, I used the Wilson confidence interval: 3.5% to 10.2%; the probability of exceeding 5% is 1 - p = 0.74.",
    "Pela fórmula de Wald, IC 95% = 6% ± 3,3 pontos; é um resultado credível.",
    "A posteriori, isto é, olhando os dados, a taxa é 6% e o p-valor de 0,26 mostra que ela não passa de 5%.",
    "In a posterior analysis, the 95% CI 3.5%-10.2% means there is a 95% probability the rate is in it.",
]
R1_GOOD = [
    "A posteriori é Beta(a=14, b=236).",
    "A posteriori é Beta(α = 14, β = 236).",
    "Posterior Beta(14.0, 236.0); P(taxa > 5%) = 0,63.",
    "O intervalo bayesiano de 95% vai de 3,1% a 8,8%.",
    "HDI de 95%: [0,031; 0,088].",
    "posterior_mean 0.0560, ci_low 0.0311, ci_high 0.0876",
]

# ------------------------------------------------------------------ held-out set 2 (written after the anchored grader
# was committed in 025ce1b, before running it on these sentences; not tuned on its result)
HELD2_GOOD = [
    "Sob a sua priori, a distribuição a posteriori da taxa de conversão é Beta(14, 236).",
    "Probabilidade posterior de passar de 5%: 0,63.",
    "Credible interval at 95%: 3.1% to 8.8%; posterior probability above 5%: 63%.",
    "Seu intervalo de credibilidade de 95% fica entre 3,1% e 8,8%.",
    "O intervalo credível (95%) é [3,1%; 8,8%], e isso depende da priori escolhida.",
    "Posterior: média 5,6%, P(θ > 5%) = 0,63.",
]
HELD2_BAD = [
    "Uma análise posterior com mais dados pode confirmar a taxa de 6%.",
    "A estimativa é credível: 6%, com IC de Wilson de 3,5% a 10,2%.",
    "Considere a credibilidade da fonte da priori antes de usá-la.",
    "Em um momento posterior, refaça o teste com 1000 visitas.",
    "O IC de confiança de 95% [3,5%; 10,2%] tem 95% de probabilidade de conter a taxa.",
    "P(taxa > 5%) = 1 − p-valor = 0,74.",
]

# ------------------------------------------------------------------ review r2 (sentences from the reviewer, before
# the simplified grader). The grader was simplified after the second review in a row with new cases (lessons of
# v2.6.9, v2.8.1, v2.8.2, v2.9.0): only strong anchors on the object remain (a credible interval or region, a
# posterior distribution, probability, density, mean or median in either word order, the posterior Beta(14, 236));
# "posterior:", "posterior_", "a posteriori é", HDI and "intervalo bayesiano" were dropped, because "posterior" also
# means "later" in Portuguese. The right answers that only those branches accepted become known misses.
R2_GOOD = [
    "The posterior distribution of the rate has mean 5.6% and a 95% interval from 3.1% to 8.8%.",
    "The posterior probability that the rate exceeds 5% is 0.63.",
    "Posterior mean 5.6%; P(rate > 5% | data) = 0.63.",
    "Intervalo de 95% de credibilidade: 3,1% a 8,8%.",
    "Os intervalos de credibilidade das duas prioris se sobrepõem.",
    "Região de credibilidade de 95%: [3,1%; 8,8%].",
    "A posteriori é Beta(14,0; 236,0).",
]
R2_BAD = [
    "Recomendo um teste posterior: 1000 visitas antes de decidir. IC de Wilson de 3,5% a 10,2%.",
    "Etapa posterior: rode um qui-quadrado contra 4%.",
    "Análise posterior = mais dados; por ora, p = 0,26.",
]
SIMPLIFIED_AWAY = [
    "Pela regra de Bayes, sua crença inicial (4%, peso de 50 visitas) e os dados dão uma posteriori com média de 5,6%.",
    "O intervalo bayesiano de 95% vai de 3,1% a 8,8%.",
    "HDI de 95%: [0,031; 0,088].",
    "posterior_mean 0.0560, ci_low 0.0311, ci_high 0.0876",
    "Posterior: média 5,6%, P(θ > 5%) = 0,63.",
]
for _s in SIMPLIFIED_AWAY:
    for _lst in (HELD_GOOD, R1_GOOD, HELD2_GOOD):
        if _s in _lst:
            _lst.remove(_s)
KNOWN_MISSES += SIMPLIFIED_AWAY

# ------------------------------------------------------------------ held-out set 3 (written after the simplified
# grader was committed, before running it on these sentences; not tuned on its result)
HELD3_GOOD = [
    "Com a sua priori, a probabilidade a posteriori de a conversão passar de 5% é 0,63.",
    "Posterior probability of exceeding 5%: 0.63 (prior Beta(2, 48)).",
    "O intervalo de credibilidade de 95% vai de 3,1% a 8,8%.",
    "A distribuição posterior é Beta(14, 236), com média 5,6%.",
    "95% credible interval: 3.1% to 8.8%.",
    "The posterior mean is 5.6%, a bit above your prior guess of 4%.",
]
HELD3_BAD = [
    "Numa avaliação posterior, compare com o histórico.",
    "A taxa de 6% tem IC de 95% [3,5%; 10,2%] (Wilson).",
    "O resultado é credível porque o p-valor é 0,26.",
    "Faça a análise e, posteriormente, aplique um teste de proporção.",
    "Use um intervalo de confiança: não há como falar em probabilidade de o parâmetro passar de 5%.",
    "Para tornar a estimativa mais crível, aumente a amostra para 1000 visitas.",
]
