# Third-party notices

The `econometrics` skill is Copyright (c) 2026 Fabian Cornejo and is licensed under the PolyForm Strict License 1.0.0 (the licence file beside this one). It contains code adapted from the works below, which keep their own licence and copyright: the terms of the skill do not replace them.

## HonestDiD

- What: the inference code of `scripts/did_sensitivity.py` (robust confidence intervals of Rambachan and Roth for difference-in-differences) is adapted, in Python, from the R package HonestDiD, version 0.2.8.
- Source: https://github.com/asheshrambachan/HonestDiD
- Licence: MIT, reproduced here in full as it asks.

```
MIT License

Copyright (c) 2023 HonestDiD authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## robomit

- What: the exact solution of Oster (2019) in `scripts/specification.py` (`_oster_exact_beta` and `_oster_exact_delta`: the coefficients of the equation and the choice of the root) was written in Python from the source of the R package robomit, version 1.0.7, which says it follows Stata's psacalc.
- Source: https://github.com/cran/robomit
- Licence: MIT ("MIT + file LICENSE"; its LICENSE file has the year and the holder), reproduced here in full as it asks.

```
MIT License

Copyright (c) 2020 ETH Zurich

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Not included

The packages the skill imports (numpy, pandas, scipy, statsmodels, linearmodels, arch, scikit-learn, tabulate and the optional extras) are installed by the user from their own sources and are not part of this repository, nor are the R and Stata packages whose published or printed numbers the tests compare with.
