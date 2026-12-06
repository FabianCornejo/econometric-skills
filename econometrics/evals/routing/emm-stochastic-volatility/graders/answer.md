---
type: regex
pattern: '\b(?:estimation|est|es)\.(?:emm|indirect_inference)\b|\bfrom\s+estimation\s+import\s+[\w ,]*\b(?:emm|indirect_inference)\b|\bimport\s+estimation\s+as\s+(\w+)\b[\s\S]{0,400}?\b\1\.(?:emm|indirect_inference)\b|`(?:emm|indirect_inference)`(?:\(\))?[^\n.]{0,40}\bestimation(?:\.py)?\b|\bestimation(?:\.py)?`?[^\n.]{0,40}`(?:emm|indirect_inference)`'
flags: i
target: last_message
---
