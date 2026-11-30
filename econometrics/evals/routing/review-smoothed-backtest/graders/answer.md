---
type: regex
pattern: '((suaviza|smooth|bilateral|dois lados|two.sided)[^.;]{0,120}(futur|look.?ahead|olha[a-z]* (para )?(a )?frente|vazamento|amostra (inteira|toda|completa)|toda a amostra|dados posteriores|observa[cç][oõ]es posteriores|informa[cç][aã]o posterior|ainda n[aã]o (estava|estavam|existia|existiam|era|eram) (dispon|conhecid)|s[oó] (seria|seriam|era|eram|foi|foram|seja|sejam) conhecid|conhecid[oa]s? (s[oó] )?depois)|(futur|look.?ahead|vazamento de informa|dados posteriores|amostra (inteira|toda|completa)|toda a amostra)[^.;]{0,120}(suaviza|smooth|bilateral|two.sided)|(troque|trocar|substitua|substituir|use|usar|refa[cç]a|refazer|recalcule|recalcular)[^.;]{0,60}(filtrad|filtered|unilateral|one.sided|em tempo real|real.time))'
flags: i
target: last_message
---
