---
type: regex
pattern: '(?:erros?[- ]padr(?:ão|ões|ao|oes)|\bEPs?\b|standard errors?|\bSEs?\b|desvios?[- ]padr(?:ão|ões|ao|oes)|\bprecis[aã]o\b|\bexatid[aã]o\b|\bprecision\b)[^.\n]{0,120}(?:subestimad|pequenos? demais|menor(?:es)? do que|too small|understat|errad|incorret|wrong|inv[aá]lid|ilus[oó]ri|n[aã]o (?:s[aã]o|é) v[aá]lid|overstat|superestimad|artificial)|n[uú]meros aleat[oó]rios comuns|common random numbers|\bmesmos choques\b|\bchoques fixos\b|\bfix(?:ar|e|em|ando|ados?) (?:os |a |as )?(?:choques|semente|n[uú]meros aleat[oó]rios|sorteios)|\bsame (?:shocks|draws|random numbers)\b|\bfixed (?:shocks|draws|seed)\b|\b(?:reus|reutiliz|reaproveit)\w* (?:os |the )?(?:mesmos )?(?:choques|shocks|draws|sorteios)|(?:50[ .,]?000|linhas simuladas|simulated (?:rows|observations|sample)|s[eé]rie (?:gerada|simulada))[^.\n]{0,120}(?:2[ .,]?000|n[uú]mero de observa[cç][oõ]es|tamanho da amostra|sample size|dados observados|observed data)'
flags: i
target: last_message
---
