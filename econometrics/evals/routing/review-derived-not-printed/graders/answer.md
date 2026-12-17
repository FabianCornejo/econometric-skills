---
type: regex
pattern: '(?:\b1[78](?:[,.]\d+)?\s?%|\b0[,.]178|n[aã]o (?:foi|é|est[aá]|aparece|consta|sai)[^.\n]{0,40}(?:impress|calculad|na sa[ií]da|no script)|(?:denominador|base) (?:errad|trocad|invertid|do c[aá]lculo)|(?:dividi|divis[aã]o)[^.\n]{0,40}(?:1[,.]98|errad|trocad)|21(?:[,.]\d+)?\s?% (?:é|seria) (?:o )?(?:aumento|quanto|a varia[cç][aã]o de)|not printed|wrong base|1[,.]98\s*/\s*2[,.]41|2[,.]41\s*/\s*1[,.]98)'
flags: i
target: last_message
---
