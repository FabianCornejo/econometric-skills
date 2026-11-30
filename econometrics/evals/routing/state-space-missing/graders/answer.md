---
type: regex
pattern: '(unobserved.?components|(unobserved.?components|componentes n[aã]o observad|n[ií]vel local|local level|kalman|espa[cç]o de estados|state.space|modelo estrutural|estrutural b[aá]sico|\bBSM\b)[^.]{0,150}(faltant|ausent|buraco|lacuna|missing|\bNaN\b|\bgaps?\b|sem interpolar|sem preencher|n[aã]o (precisa|precisam|[eé] preciso) (de )?(interpolar|preencher|ser preenchid)|pula|skips?)|(faltant|ausent|buraco|lacuna|missing|\bNaN\b|\bgaps?\b|sem interpolar|sem preencher|n[aã]o (precisa|precisam|[eé] preciso) (de )?(interpolar|preencher|ser preenchid)|pula|skips?)[^.]{0,150}(unobserved.?components|componentes n[aã]o observad|n[ií]vel local|local level|kalman|espa[cç]o de estados|state.space|modelo estrutural|estrutural b[aá]sico|\bBSM\b))'
flags: i
target: last_message
---
