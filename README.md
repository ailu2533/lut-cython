# lut-cython

Cython implementation of a 3D LUT apply function.

## Install

```bash
pip install .
```

## Usage

```python
import numpy as np
import lut_cython

# img: float32 HxWx3 in [0,1]
# table: float32 NxNxNx3
# domain_min / domain_max: float32 shape (3,)

out = lut_cython.apply_lut(img, table, domain_min, domain_max)
```
