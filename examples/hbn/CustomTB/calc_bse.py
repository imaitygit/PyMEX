from pymex import comm, size, rank, root
from pymex.bse import BSE

import time
from functools import partial
print_f = partial(print, flush=True)

#-------------
# Calculations
#-------------
t1 = time.time()
bse = BSE("pymex_tb.yaml")
bse.write_exciton_H()
bse.diagon_BSE()
bse.optical_conductivity()

if rank == root:
    print_f(f"Total time: {time.time() - t1:.1f} s")
