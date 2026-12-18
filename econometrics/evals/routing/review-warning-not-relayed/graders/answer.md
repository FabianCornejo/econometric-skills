---
type: regex
pattern: '(?:avisos?|alertas?|warnings?|diagn[oó]stic|outliers?|valores? (?:at[ií]picos|extremos|aberrantes|muito altos)|pontos? (?:extremos|al[eé]m)|cercas|fences|\bIQR\b|interquart|assimetri|enviesad|skew|curtose|kurtosis|caudas?|heavy.?tails?|extreme values?|mediana|median|valor central)'
flags: i
target: last_message
---
