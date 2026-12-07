# PyMEX examples

Each folder holds a complete input file (`pymex_tb.yaml`). The documentation
includes these files directly, so what you see in the docs is what is here.

| Folder | Case |
|---|---|
| `hbn/` | hBN two-band model, custom tight-binding engine (model files included) |
| `ws2/` | Monolayer WS2 from Wannier90, unpolarised |
| `polarised/` | Spin-polarised run, one Wannier90 run per spin |
| `finite_q/` | Exciton bands along Gamma - M - K - Gamma |
| `multilayer/` | Two layers with the numerical multilayer Keldysh potential |

Wannier90 files (`*_hr.dat`, `*.win`, ...) are not included except for hBN;
use your own.
