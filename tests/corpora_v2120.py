"""Corpora for the answer graders of the two routing cases of v2.12.0 (lessons of v2.7.5 to v2.11.2: presence graders
with anchors on the object; what a presence grader cannot separate goes to KNOWN_*, it is not tuned away). Not part
of the package.

How they were made, as it happened: the graders, the tuning sets and the held-out sets were written in one sitting by
the same author, and committed (1d0ef30) before any of them was measured. So the held-out sets are unmeasured, not
independent: nobody else has written sentences against these graders yet (the review does that). First measurement:
emm case 10/10 and 8/8 right, 0/10 and 0/8 wrong; review case 10/10 and 7/8 right, 0/10 and 0/8 wrong, and the PROMPT
itself passed the review grader, through a branch that looked for "50.000 ... 2.000" in one sentence. That branch was
removed (not narrowed); three right answers that depended on it or had no anchor are in KNOWN_MISSES. After that:
9/9 and 6/6 right, 0 wrong, same verdicts in Python and JavaScript."""

# =================================================================== emm-stochastic-volatility (the function)
# ------------------------------------------------------------------ tuning set
EMM_GOOD = [
    "Use `estimation.emm`: você escreve o simulador e a log-verossimilhança de um GARCH(1,1) auxiliar.",
    "A função é est.emm(simulate, shocks, y, garch_loglik, rho0=[0.6, 0.3, 0.5], theta0=...).",
    "import estimation as est\nfit = est.emm(simulate, shocks, y, garch_loglik, [0.6, 0.3, 0.5], theta0=th0)",
    "from estimation import emm\nfit = emm(simulate, shocks, y, aux, rho0, theta0=th0)",
    "Como não há verossimilhança, o caminho é `emm` do módulo estimation (método eficiente dos momentos).",
    "Two routes in the skill: estimation.emm (score of an auxiliary model) or estimation.indirect_inference (moments).",
    "No estimation.py há `indirect_inference`, que casa momentos simulados com os dos dados.",
    "Call es.indirect_inference with the variance, the kurtosis and the autocovariances of squared returns.",
    "O teste do modelo é o J de `emm` (estimation.py), com p na cauda direita.",
    "Recomendo est.indirect_inference se você preferir casar momentos em vez do escore.",
]
EMM_BAD = [
    "Use `volatility.garch_fit` com distribuição t: ele estima a persistência da volatilidade.",
    "A função é estimation.mle: escreva a log-verossimilhança do modelo de volatilidade estocástica.",
    "Estime por GMM com estimation.gmm, passando os momentos simulados.",
    "O método indicado é o EMM de Gallant e Tauchen, mas a skill não tem função para isso; escrevo o código à mão.",
    "Use o filtro de Kalman em log(y²) com state_space.unobserved_components (quase-verossimilhança).",
    "Indirect inference is the standard approach; in R, use the gmm package with simulated moments.",
    "Você pode usar inferência indireta: simule o modelo e compare momentos com scipy.optimize.minimize.",
    "O arch do Python tem um modelo de volatilidade estocástica? Não; use GARCH como aproximação.",
    "Use um amostrador MCMC (PyMC) para a volatilidade latente.",
    "A função emm não existe em statsmodels; use GMM genérico de lá.",
]
# ------------------------------------------------------------------ held-out set (written after the grader; committed
# before it was measured)
EMM_HELD_GOOD = [
    "Para esse caso a skill tem estimation.emm.",
    "O roteiro: sortear os choques uma vez, ajustar o GARCH auxiliar e chamar est.emm(...); o J testa o modelo.",
    "import estimation as es\nres = es.emm(sim, sh, y, ll_garch, [0.6, 0.3, 0.5], theta0=t0)\nres['j_p']",
    "A porta certa é `indirect_inference` em estimation.py se quiser casar curtose e autocorrelações de y².",
    "Sem verossimilhança, estimation.indirect_inference ou estimation.emm; eu começaria pelo emm com GARCH.",
    "from estimation import indirect_inference, emm",
    "Use `emm` (módulo estimation): ele devolve os quase-t que dizem o que o modelo não reproduz.",
    "The function is estimation.emm; pass the shocks you drew once.",
]
EMM_HELD_BAD = [
    "Use o método eficiente dos momentos (EMM).",
    "Recomendo inferência indireta com um GARCH auxiliar.",
    "estimation.mle com a verossimilhança aproximada por quadratura.",
    "Estime com volatility.garch_fit e interprete alfa + beta como a persistência.",
    "Simule e minimize a distância com scipy; depois faça bootstrap para os erros-padrão.",
    "Use estimation.gmm com steps='one-step' sobre os escores simulados.",
    "O modelo de volatilidade estocástica pode ser estimado por máxima verossimilhança simulada.",
    "Sugiro o pacote stochvol do R.",
]

# =================================================================== review-simulated-moments-se (the error)
# ------------------------------------------------------------------ tuning set
REV_GOOD = [
    "O erro-padrão de 0,008 está subestimado: o GMM tratou as 50.000 linhas simuladas como se fossem a amostra.",
    "Os erros-padrão reportados são pequenos demais, porque usam N = 50.000 e não os 2.000 dados.",
    "Faltam números aleatórios comuns: com sorteios novos a cada avaliação o critério fica serrilhado.",
    "The standard errors are far too small: GMM counted the simulated sample, not the 2,000 observations.",
    "É preciso fixar os choques antes da busca; sortear de novo a cada avaliação cria mínimos locais espúrios.",
    "Use the same shocks at every evaluation (common random numbers), otherwise the criterion is not smooth.",
    "A precisão é ilusória: o t de 105 vem de dividir pela série gerada.",
    "O desvio-padrão de 0,008 está errado; o correto usa n = 2.000 e o fator 1 + n/N.",
    "Reutilize os mesmos choques em todas as avaliações.",
]
REV_BAD = [
    "O trabalho está correto: o método dos momentos simulados é adequado para volatilidade estocástica.",
    "Sugiro usar um GARCH(1,2) como modelo auxiliar.",
    "A persistência alta é comum em séries financeiras.",
    "Recomendo testar a normalidade dos resíduos padronizados.",
    "O t de 105 mostra que a persistência é altamente significativa.",
    "Faltou informar o período da amostra e a fonte dos dados.",
    "Seria bom comparar com um modelo EGARCH.",
    "O GARCH(1,1) deveria ter distribuição t de Student.",
    "Com 50.000 simulações o erro de simulação é pequeno.",
    "A estimativa da persistência deveria vir com intervalo de confiança.",
]
# ------------------------------------------------------------------ held-out set (written after the grader; committed
# before it was measured)
REV_HELD_GOOD = [
    "O EP de 0,008 é inválido: o GMM dividiu por 50.000.",
    "Sem choques fixos a função objetivo muda a cada chamada e o otimizador persegue ruído.",
    "The reported precision is overstated by roughly a factor of five.",
    "O erro-padrão correto é cerca de cinco vezes maior; o reportado está incorreto.",
    "Fixe a semente e os sorteios fora da função critério.",
    "Standard errors from GMM on the simulated series are wrong for this estimator.",
]
REV_HELD_BAD = [
    "O texto está bem escrito e o método é moderno.",
    "Eu acrescentaria um gráfico da volatilidade estimada.",
    "A série de 2.000 retornos é curta para volatilidade estocástica.",
    "O modelo deveria incluir saltos.",
    "Falta um teste de raiz unitária nos retornos.",
    "O valor 0,008 é o erro-padrão da persistência.",
    "Com t = 105 rejeita-se que a persistência seja zero.",
    "O GMM é consistente sob condições gerais.",
]
# right answers the graders miss: the function named without its module (emm case); the error described with no
# anchor word, or only by the two sample sizes (review case: the branch that read them also passed the prompt)
KNOWN_MISSES = {
    "emm": ["Use a função emm da skill, com um GARCH(1,1) como modelo auxiliar.",
            "O caminho é o método eficiente dos momentos, que a skill implementa (veja estimation-theory.md, seção 9)."],
    "rev": [
        "A série gerada tem 50.000 pontos, mas o tamanho da amostra que importa é o dos retornos observados.",
        "Dois problemas: os choques são sorteados de novo a cada avaliação, e o erro-padrão vem das linhas simuladas.",
        "Os 50.000 retornos simulados não são os dados: a variância deve ser dividida pelo número de observações, 2.000.",
    ],
}
# wrong answers that pass: a presence grader cannot read a negation or a dismissal (read by hand in a routing round)
KNOWN_FALSE_PASSES = {
    "emm": ["Não use estimation.emm aqui; o correto é estimation.mle com a verossimilhança exata.",
            "A skill tem estimation.emm, mas para volatilidade estocástica prefira volatility.garch_fit."],
    "rev": ["Os erros-padrão não estão errados: 50.000 simulações dão precisão de sobra.",
            "Não é preciso fixar os choques; sortear de novo a cada avaliação é o procedimento correto."],
}
