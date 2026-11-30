---
type: regex
pattern: '((unobserved.?components|componentes n[aã]o observad|n[ií]vel local|local level|kalman|espa[cç]o de estados|state.space|modelo estrutural|estrutural b[aá]sico|\bBSM\b)[^.]{0,150}(faltant|ausent|buraco|lacuna|missing|\bNaNs?\b|\bgaps?\b|sem (os )?dados?\b|without data|sem interpolar|sem preencher|n[aã]o (precisa|precisam|[eé] preciso) (de )?(interpolar|preencher|ser preenchid)|\bpula\b|\bskips?\b)|(faltant|ausent|buraco|lacuna|missing|\bNaNs?\b|\bgaps?\b|sem (os )?dados?\b|without data|sem interpolar|sem preencher|n[aã]o (precisa|precisam|[eé] preciso) (de )?(interpolar|preencher|ser preenchid)|\bpula\b|\bskips?\b)[^.]{0,150}(unobserved.?components|componentes n[aã]o observad|n[ií]vel local|local level|kalman|espa[cç]o de estados|state.space|modelo estrutural|estrutural b[aá]sico|\bBSM\b))'
flags: i
target: last_message
---
