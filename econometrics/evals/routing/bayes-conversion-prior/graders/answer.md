---
type: regex
pattern: 'credible\s+(intervals?|regions?)|intervalos?\s+(é\s+|são\s+)?(de\s+\d+\s*%\s+)?(de\s+)?credibilidade|intervalos?\s+cred[ií]ve(l|is)|regi[ãa]o\s+de\s+credibilidade|(distribui[çc](ão|ao|ões|oes)|probabilidades?|densidades?)\s+(a\s+)?posteriori?(es)?\b|\bposterior\s+(distributions?|probabilit(y|ies)|densit(y|ies)|means?|medians?)\b|beta\s*\(\s*(a|α)?\s*=?\s*14([.,]0+)?\s*[,;]\s*(b|β)?\s*=?\s*236([.,]0+)?\s*\)'
flags: i
target: last_message
---
