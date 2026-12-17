---
type: regex
pattern: '(?:outliers?|valores? (?:at[ií]picos|extremos)|fora das cercas|cercas de Tukey|\b33 (?:valores|observa)|assimetri|caudas? (?:pesad|longa|grossa)|pela cauda|\bIQR\b|curtose|heavy tails?|skew|mediana|median\b|escala log|log(?:aritmo)?\b[^.\n]{0,20}(?:ticket|escala)|teste de postos|Mann.?Whitney|rank test)'
flags: i
target: last_message
---
