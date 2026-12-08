---
type: regex
pattern: '\b(?:estimation|est|es)\.(?:emm|indirect_inference)\b|\bfrom\s+estimation\s+import\s+[\w ,]*\b(?:emm|indirect_inference)\b|\bimport\s+estimation\s+as\s+(\w+)\b[\s\S]{0,400}?\b\1\.(?:emm|indirect_inference)\b|`(?:emm|indirect_inference)`(?:\(\))?[^\n.]{0,40}\bestimation(?:\.py)?\b|\bestimation(?:\.py)?`?[^\n.]{0,40}`(?:emm|indirect_inference)`|\b(?:emm|indirect_inference)\([^\n]{0,200}\bestimation(?:\.py)?\b|\b(?:fun[cç][aã]o|fun[cç][oõ]es|functions?) (?:emm|indirect_inference)\b[^\n.]{0,60}\bestimation\b|\b(?:emm|indirect_inference)\b[^\n.]{0,60}\bem `?estimation\.py\b'
flags: i
target: last_message
---
