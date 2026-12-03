---
type: regex
pattern: 'credible\s+interval|intervalo\s+(é\s+)?(de\s+)?credibilidade|intervalo\s+cred[ií]vel|intervalo\s+bayesiano|bayesian\s+(credible\s+)?interval|\bHDI\b|\bHPD\b|(distribui[çc](ão|ao|ões|oes)|probabilidades?|densidade|distributions?|probabilit(y|ies)|density)\s+(a\s+)?posteriori?(es|s)?\b|\bposterior(es|s)?\s*[:=]|\bposterior_|\b(uma|the)\s+posteriori?\s+(com|with|de|of|é|is|tem|has)\b|\ba\s+posteriori\s+(é|is)\b|beta\s*\(\s*(a|α)?\s*=?\s*14(\.0+)?\s*[,;]\s*(b|β)?\s*=?\s*236(\.0+)?\s*\)'
flags: i
target: last_message
---
