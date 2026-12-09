import numpy as np
import matplotlib.pyplot as plt

a = np.loadtxt("sigma_polarized_flip_tb.txt")
b = np.loadtxt("sigma_polarized_tb.txt")

plt.plot(a[:, 0], a[:, 1], "-",  lw=2, label="Spin-flip included")
plt.plot(b[:, 0], b[:, 1], "--", lw=2, label="up and down summed")
plt.xlabel("Photon energy (eV)")
plt.ylabel(r"$\mathrm{Re}\,\sigma_{xx}$ (arb. units)")
plt.legend()
plt.show()
