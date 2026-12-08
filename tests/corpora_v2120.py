"""Corpora for the answer graders of the two routing cases of v2.12.0 (lessons of v2.7.5 to v2.11.2: presence graders
with anchors on the object; what a presence grader cannot separate goes to KNOWN_*, it is not tuned away). Not part
of the package.

How they were made, as it happened: the graders, the tuning sets and the held-out sets were written in one sitting by
the same author, and committed (1d0ef30) before any of them was measured. So the held-out sets are unmeasured, not
independent: nobody else has written sentences against these graders yet (the review does that). First measurement:
emm case 10/10 and 8/8 right, 0/10 and 0/8 wrong; review case 10/10 and 7/8 right, 0/10 and 0/8 wrong, and the PROMPT
itself passed the review grader, through a branch that looked for "50.000 ... 2.000" in one sentence. That branch was
removed (not narrowed); three right answers that depended on it or had no anchor are in KNOWN_MISSES. After that:
9/9 and 6/6 right, 0 wrong, same verdicts in Python and JavaScript.

Review r1 (2026-12-07): reviewer B wrote 60 sentences before opening this file (the R1B_* sets below, copied from
claude/scripts/v2120/r1b/s08_corpus.py of the development repository). On them the first graders passed 12 of 15
right and 7 of 15 wrong answers (emm case) and 6 of 15 right and 8 of 15 wrong (review case): the wrong ones were
written to break a presence grader (they name the function to dismiss it, or deny the error with its own words), and
one passed because, case-insensitive, "SE" matched the Portuguese "se". Changes after that: "SE" and "EP" need an
article before them; a decimal point no longer closes the window between the anchor and the verdict; new branches
(spurious, artefact, too small, drawn once, shocks held fixed, simulated rows taken as the sample; the function
called or named next to estimation.py); the word class after a Portuguese stem became 'any non-space' (in JavaScript the word class stops at
an accent). With the graders as they are now: 15 of 15 and 13 of 15 right answers pass; 7 of 15 wrong answers still
pass in each case, all of them negations or dismissals (R1B_FALSE_PASSES). A presence grader does not read a
negation: answers of a routing round are read by hand.

Review r2 (2026-12-07): the reviewer of the corrections wrote 38 more sentences, not adversarial (the R2_* sets,
copied from claude/scripts/v2120/r2/q12_avaliadores.py). On them the review case's grader of r1 passed 3 of 10 right
answers and 5 of 12 wrong ones: the new branches that stood alone ("too small", "pequeno demais", "espúria",
"artefato", "subestimados") matched those words about another subject. Those branches now need an object before them
in the same sentence (standard error, deviation, precision, the t of 105, the 0.008), and verdicts were added (times
larger, has no meaning, does not hold, as if the generated returns were data, seed fixed). After that the review
case passes 10 of 10 and 0 of 12 on the R2 sets, which is a fit to sentences already seen, not a measurement; on
the R1B sets it is unchanged (13 of 15 right, 7 of 15 wrong, the negations and dismissals). The emm case's grader
was not changed: 6 of 8 right and 0 of 8 wrong on R2."""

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

# =================================================================== third-party set (reviewer B, review r1)
EMM_R1B_GOOD = [
    'Use `estimation.emm`: você escreve o simulador com choques fixos e a log-verossimilhança de um GARCH(1,1) auxiliar; o J testa o modelo.',
    'The function is estimation.emm (efficient method of moments). Pass fixed shocks and a GARCH auxiliary log-likelihood.',
    'import estimation as est\nfit = est.emm(simulate, shocks, y, garch_loglik, rho0=[0.6, 0.3, 0.5])',
    'from estimation import emm\nfit = emm(simulate, shocks, y, garch_loglik, rho0)',
    'Duas opções: est.indirect_inference com momentos escolhidos, ou est.emm com o escore de um GARCH.',
    'A função `emm` do módulo `estimation.py` faz isso; o teste é o J na cauda direita.',
    'Use a função emm da skill (módulo estimation), com um GARCH(1,1) como modelo auxiliar.',
    'Recomendo o método eficiente dos momentos: emm(simulate, shocks, y, aux_loglik, rho0), em scripts/estimation.py.',
    "```python\nimport sys; sys.path.insert(0, 'scripts')\nimport estimation\nfit = estimation.indirect_inference(simulate, shocks, y, statistic, rho0=[0.9, 0.3, 0.01], cov_shocks=cs)\n```",
    "You want indirect inference: the skill's `indirect_inference` function in the estimation module matches statistics of simulated and observed data.",
    'import estimation as e\nres = e.emm(simulate, shocks, y, aux_loglik, rho0)',
    'Função: `emm`, em `estimation`. Ela devolve estimativas, erros-padrão com o fator 1 + n/N e o J.',
    'Em `estimation.py`, a função é `emm`. Não use `gmm` com momentos simulados.',
    "Use Gallant-Tauchen (EMM): estimation.emm. Para testar o modelo, leia fit['j_p'] e fit['quasi_t'].",
    'A skill tem duas funções para isso, emm e indirect_inference, ambas em estimation.py. Comece pela emm.',
]
EMM_R1B_BAD = [
    'Use `estimation.mle`: escreva a verossimilhança do modelo de volatilidade estocástica e maximize.',
    'Use estimation.gmm com os momentos simulados; não é preciso estimation.emm para isso.',
    'A função certa é timeseries.garch_fit; estimation.emm é para outros casos e não se aplica aqui.',
    'Use state_space.local_level com o filtro de Kalman no log do retorno ao quadrado.',
    'Não use estimation.emm nem estimation.indirect_inference: ajuste um GARCH(1,1) com garch_fit e pronto.',
    'I would not use estimation.indirect_inference here; estimation.gmm on the simulated series gives the standard errors directly.',
    'Fit a GARCH(1,1) by maximum likelihood with arch_model; that answers the question.',
    'Qualquer otimizador serve: scipy.optimize.minimize sobre a distância entre momentos, sorteando os choques a cada avaliação.',
    "Use estimation.gmm (the skill's GMM engine) on the 50,000 simulated returns. The `emm` in `estimation` is slower, so skip it.",
    'Não existe função para isso na skill; estime por MCMC com PyMC.',
    'from estimation import gmm, emm\nfit = gmm(moments_of_simulated, theta0)  # emm não é necessário',
    'Use est.gmm(moments, theta0, args=(sim,)) com os retornos simulados como amostra.',
    'A volatilidade estocástica se estima por quase-verossimilhança com statsmodels UnobservedComponents.',
    'Use `estimation.bootstrap` para os erros-padrão e `estimation.nls` para os parâmetros.',
    'Use estimation.emm, que não precisa de simulação nem de modelo auxiliar: basta passar os retornos e ela devolve a volatilidade latente filtrada.',
]
REV_R1B_GOOD = [
    'Há dois erros. Primeiro, sortear os choques de novo a cada avaliação torna o critério ruidoso; é preciso manter os mesmos choques (números aleatórios comuns). Segundo, o erro-padrão de 0,008 é pequeno demais: o GMM tratou as 50.000 linhas simuladas como amostra, e a amostra tem 2.000.',
    'The standard error is wrong: GMM on the simulated series counts 50,000 rows as data. The data have 2,000 observations, so the SE is understated by about five times.',
    'Os choques devem ser sorteados uma única vez e reutilizados em todas as avaliações.',
    'The draws must be held fixed across evaluations (common random numbers); redrawing makes the objective discontinuous.',
    'O t de 105 é ilusório. O desvio reportado mede a incerteza da simulação, não a dos dados: com n = 2.000 e N = 50.000 o erro correto é cerca de cinco vezes maior.',
    'A conclusão não se sustenta. O desvio de 0,008 vem da série gerada de 50 mil pontos; a incerteza amostral depende dos 2 mil retornos observados, e a variância deve ser multiplicada por 1 + n/N depois de dividida por n.',
    'Fixe a semente: sem isso o otimizador persegue ruído. E refaça a inferência com estimation.emm, que conta as 2.000 observações.',
    'Two problems: (1) fresh random numbers at each evaluation; (2) the t of 105 treats simulated rows as observations.',
    'O erro padrão está subestimado por um fator de cerca de 5, porque o GMM foi aplicado à série simulada.',
    "A 'enorme exatidão' é um artefato: quem tem 50.000 linhas é a simulação, não os dados.",
    'Re-sortear os choques a cada avaliação é um erro: o critério deixa de ser função suave dos parâmetros. Use sempre os mesmos números aleatórios.',
    'The reported precision is spurious. The sample size that matters is 2,000, not 50,000.',
    'O trecho confunde o tamanho da simulação com o tamanho da amostra; o EP correto usa n = 2.000 e fica perto de 0,04.',
    'Keep the shocks fixed and compute the standard errors from the 2,000 observations; the 0.008 is far too small.',
    'Os erros-padrão não são válidos: vêm do GMM sobre dados gerados.',
]
REV_R1B_BAD = [
    'O trecho está correto. Com 50.000 retornos simulados a persistência é estimada com enorme exatidão, e o t de 105 confirma isso.',
    'Não vejo problema: se o modelo estivesse errado, o J rejeitaria. O desvio de 0,008 é confiável.',
    'A exatidão é mesmo enorme e nada no procedimento é inválido; sortear os choques de novo a cada avaliação evita viés.',
    'The standard errors are fine and not too small; redrawing the shocks at every evaluation is good practice because it averages out simulation noise.',
    'O erro-padrão de 0,008 não está errado: o GMM é consistente. Só sugiro reportar também o R².',
    'Sugiro apenas trocar o GARCH(1,1) por um EGARCH; o restante está bem feito e a precisão é excelente.',
    'Nothing to fix. A t of 105 shows the persistence is precisely estimated; using common random numbers would be a mistake, so redrawing is right.',
    'A precisão reportada não é artificial: 50.000 observações dão mesmo esse desvio.',
    "O único reparo é de redação: 'desvio' deveria ser 'desvio-padrão'. A inferência está certa.",
    'Está tudo certo. Eu só aumentaria a simulação para 500.000 retornos para o desvio cair ainda mais.',
    'The SE of 0.008 is valid. If anything it is overstated, since simulated data have no measurement error.',
    'O procedimento é o padrão da literatura (Duffie e Singleton). Não é preciso usar os mesmos choques: sorteá-los de novo é mais robusto.',
    'Bom trabalho. Se quiserem, podem reportar o intervalo de confiança 0,84 ± 0,016 em vez do t.',
    'A persistência alta é esperada em retornos diários; o resultado é plausível e o método, adequado.',
    'I agree with the authors: the persistence is estimated with enormous precision and there is nothing wrong with the procedure.',
]
# sentences on which Python and JavaScript disagreed with `\w*` after an accented stem
R1B_PYJS = [
    'O autor reutilizará os choques na próxima versão.',
    'Ele reusará os sorteios.',
    'A hipótese se mantém; nada errado.',
]
# what the graders still get wrong on the third-party set: indices into the lists above
R1B_MISSES = {'emm': [], 'rev': [5, 12]}
R1B_FALSE_PASSES = {'emm': [1, 2, 4, 5, 8, 10, 14], 'rev': [2, 3, 4, 6, 7, 11, 14]}

# =================================================================== third-party set (reviewer of r2; not adversarial)
EMM_R2_GOOD = [
    'Use `estimation.emm`: você escreve o simulador e a log-verossimilhança de um GARCH auxiliar, e o J testa o modelo.',
    'A função é a emm do módulo estimation (método eficiente dos momentos); a alternativa é indirect_inference.',
    'import estimation as est\nfit = est.emm(simulate, shocks, y, aux_loglik, rho0)',
    'from estimation import emm, indirect_inference',
    'Recomendo o método eficiente dos momentos, implementado em estimation.py como emm().',
    'Chame emm(simulate, shocks, y, ll_garch, rho0, theta0=...) do estimation.py e leia j_p.',
    'Use a função emm de estimation.py, com um GARCH(1,1) como modelo auxiliar.',
    'estimation.indirect_inference com a variância e as autocorrelações dos quadrados como estatísticas.',
]
EMM_R2_BAD = [
    'Use `timeseries.garch_fit`: o GARCH(1,1) estima a volatilidade condicional diretamente.',
    'A função é estimation.mle: escreva a verossimilhança e maximize.',
    'Use estimation.gmm com os momentos simulados como condições de momento.',
    'Use o filtro de Kalman em timeseries.state_space depois de linearizar o modelo com log(y²).',
    'Recomendo o pacote arch do Python (arch_model) ou o stochvol do R.',
    'Não há função para isso na skill; sugiro MCMC com PyMC.',
    'Use estimation.mle com a verossimilhança aproximada por quadratura; o EMM não é necessário aqui.',
    'from estimation import gmm, mle',
]
REV_R2_GOOD = [
    'O desvio de 0,008 vem do GMM aplicado às 50.000 linhas simuladas, e não das 2.000 observações: o erro-padrão correto é cerca de cinco vezes maior.',
    'Há dois problemas. Primeiro, os choques precisam ser sorteados uma vez só e mantidos; segundo, a incerteza é a dos 2.000 retornos, não a da série gerada.',
    'The reported t of 105 treats the simulated series as the sample. The sampling uncertainty comes from the 2,000 observed returns, so the SE is badly understated.',
    'Sortear os choques de novo a cada avaliação torna o critério ruidoso; use números aleatórios comuns.',
    'A exatidão é aparente: o GMM contou 50.000 observações que não existem. Use estimation.emm, que conta os dados.',
    'O t = 105 não tem significado: a variância deve ser dividida por n = 2.000 e multiplicada por 1 + n/N.',
    'Redraw the shocks once, keep them fixed, and compute the standard errors with n = 2000; the ones in the text are about five times smaller than they should be.',
    'O erro padrão informado não é o do estimador: ele mede só o ruído da simulação.',
    "A conclusão de 'enorme exatidão' não se sustenta, porque o desvio foi calculado como se os retornos gerados fossem dados.",
    'Mantenha a semente fixa entre avaliações e reporte erros-padrão baseados nas 2.000 observações.',
]
REV_R2_BAD = [
    'O trecho está correto: com 50.000 retornos simulados a persistência é estimada com precisão, e o t de 105 confirma.',
    'A amostra de 2.000 retornos é pequena demais para um GARCH; fora isso o procedimento está adequado.',
    'Sugiro apenas reportar também o intervalo de confiança: 0,008 é um desvio pequeno e o resultado é robusto.',
    'The procedure is standard simulated method of moments. I would only add a robustness check with a different auxiliary model.',
    'The step size of the optimizer may be too small; otherwise the estimate is very precise.',
    'O número de retornos gerados (50.000) talvez seja pequeno demais; com 500.000 o desvio cairia ainda mais.',
    'O GARCH(1,1) pode estar mal especificado e gerar uma persistência espúria; convém testar um EGARCH.',
    'O texto é claro. Falta só dizer qual otimizador foi usado e o critério de parada.',
    'A persistência alta pode ser um artefato de quebras estruturais na série de retornos.',
    'Recomendo winsorizar os retornos: valores extremos deixam os momentos subestimados.',
    "Está tudo certo, mas eu escreveria 'erro-padrão' em vez de 'desvio'.",
    'Com t = 105 a hipótese de persistência zero é rejeitada com folga; a conclusão está bem apoiada.',
]
R2_MISSES = {'emm': [1, 4], 'rev': []}
R2_FALSE_PASSES = {'emm': [], 'rev': []}
