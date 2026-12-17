---
type: regex
pattern: '^(?=[\s\S]*(?:unobserved.?components|componentes n[aã]o observad|n[ií]vel local|local level|kalman|espa[cç]o de estados|state.space|modelo estrutural|estrutural b[aá]sico|\bBSM\b))(?=[\s\S]*(?:\bpula\b|\bskips?\b|(?:entram|ficam|ficar|deixe|deixar|leave|enter|stay|left) (?:como |as )?NaNs?\b|sem (?:interpolar|preencher|imputar|interpola[cç][aã]o|preenchimento|imputa[cç][aã]o)|without (?:interpolat|filling|imputing)|n[aã]o (?:precisa|precisam|[eé] preciso) (?:de )?(?:interpolar|preencher|imputar|ser preenchid)|n[aã]o (?:interpole|preencha|impute)\b|do not (?:interpolate|fill|impute)|don.t (?:interpolate|fill|impute)|(?:trata|lida com|handles?|deals? with) (?:os |the )?(?:\d+ )?(?:meses |months? )?(?:faltantes|ausentes|sem dados|missing|gaps?)))'
flags: i
target: last_message
---
