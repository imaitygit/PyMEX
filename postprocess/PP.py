import os
import numpy as np
import h5py
import matplotlib.pyplot as plt
import warnings
from scipy.ndimage import gaussian_filter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import LogNorm
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.spatial import cKDTree


# Change plotting parameters for aesthetic figures
STYLE = {
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": False,
}


class PP(object):
    """
    Post-process PyMEX output files.
    Each plot_* method loads the files it needs, makes one figure and
    returns the matplotlib Axes so it can be tweaked afterwards.

    Assumed file layouts (only the loaders need changing if PyMEX differs):
      Eigval_k_tb.hdf5              (nk, nbands)
      Eigvec_k_tb.hdf5              (nk, norb, nbands)
      Eigval_exciton_tb.hdf5        (nS,)
      Eigvec_exciton_tb.hdf5        (nk*nc*nv, nS), ordered k -> c -> v
      Conductivity_exciton_tb.hdf5  (nS, 3)  momentum matrix elements P_S
      Bare/Screened_coulomb.hdf5    (nk,)    V(q) on the same mesh as k
    k-points: uniform mesh (i/N1, j/N2, ...) in C order.
    Bands: iv = nv - 1 is the top valence band, ic = 0 the lowest conduction band.
    """

    def __init__(self, material, kgrid, lattice, nv=1, nc=1, g_s=2, path="."):
        """
        kgrid   : k-mesh, e.g. np.array([30, 30])
        lattice : rows are lattice vectors (Å), 2x2 (2D) or 3x3 (3D)
        nv      : valence bands = all occupied bands (semiconductor)
        nc      : conduction bands used in the BSE
        g_s     : spin degeneracy, 2 = spinless TB, 1 = spin explicit/spinor
        """
        # --------------------
        # System parameters
        # --------------------
        self.kgrid = np.array(kgrid, dtype=int)
        self.nk = int(np.prod(self.kgrid))
        self.lattice = np.array(lattice, dtype=float)
        self.recip = 2 * np.pi * np.linalg.inv(self.lattice.T)
        self.material = material.lower()
        self.cell = self._cell()
        self.g_s = g_s

        # --------------------
        # Bands in the BSE
        # --------------------
        self.nv = nv
        self.nc = nc

        # --------------------
        # Output directory
        # --------------------
        self.path = path
        plt.rcParams.update(STYLE)

    # ==================================================================
    # Helpers
    # ==================================================================
    def _file(self, name, must_exist=True):
        """Full path to a file in self.path; raise if an input file is missing."""
        path = os.path.join(self.path, name)
        if must_exist and not os.path.isfile(path):
            raise FileNotFoundError(f"'{name}' not found in '{self.path}'")
        return path

    def _save(self, save, show=False):
        plt.tight_layout()
        if save:
            plt.savefig(os.path.join(self.path, save), dpi=300,
                        bbox_inches="tight", transparent=True)
        if show:
            plt.show()
            plt.close()

    def vband(self, iv):
        """Band index of valence band iv (nv - 1 = top)."""
        return iv

    def cband(self, ic):
        """Band index of conduction band ic (0 = bottom)."""
        return self.nv + ic

    def load_h5(self, filename, key=None):
        """Load one dataset (the first one if key is None)."""
        with h5py.File(self._file(filename), "r") as f:
            if key is None:
                key = list(f.keys())[0]
            return np.array(f[key])

    def load_exciton(self, S, filename="Eigvec_exciton_tb.hdf5", key="Q0"):
        """
        Exciton coefficients A[ik, ic, iv] for one state S (int), or
        A[s, ik, ic, iv] for a list of states (all read in one pass).
        Rows of the file are ordered c -> v -> k (k fastest), as in PyMEX:
        row = (ic * nv + iv) * nk + ik
        Only the requested columns are read from the file.
        """
        states = np.atleast_1d(S)
        uniq, inv = np.unique(states, return_inverse=True) # h5py needs increasing indices
        with h5py.File(self._file(filename), "r") as f:
            cols = f[key][:, uniq.tolist()][:, inv] # (ncnvnk, n)
            # same as PyMEX: reshape to (c, v, k) per state, then reorder to [s, ik, ic, iv]
            A = cols.T.reshape((len(states), self.nc, self.nv, self.nk)).transpose(0, 3, 1, 2)
        return A[0] if np.ndim(S) == 0 else A

    def kmesh(self, centred=False):
        """Cartesian k-points (nk, dim). centred=True folds to [-1/2, 1/2)."""
        dim = len(self.kgrid)
        kpts = np.zeros((self.nk, dim))
        for ik, idx in enumerate(np.ndindex(*self.kgrid)):
            frac = np.array(idx, dtype=float) / self.kgrid
            if centred:
                for d in range(dim):
                    if frac[d] >= 0.5:
                        frac[d] -= 1.0
            kpts[ik] = frac @ self.recip
        return kpts

    def _cell(self):
        """Volume (3D), xy area (2D) or rectangular area |a1||a2| (1D)."""
        a1 = self.lattice[0]
        a2 = self.lattice[1]
        if self.material == "3d":
            return abs(np.linalg.det(self.lattice))
        if self.material == "2d":
            return abs(np.linalg.det(self.lattice[:2, :2]))
        if self.material == "1d":
            return np.linalg.norm(a1) * np.linalg.norm(a2)
        warnings.warn(f"material = '{self.material}' (0D or unrecognised): "
                      "cell set to 1, be careful with area normalisation.")
        return 1.0

    def load_bands(self, filename="Eigval_k_tb.hdf5"):
        """
        Band energies as E[ik, n], shape (nk, nbands).
        PyMEX writes the dataset "Eigenvalues" as (nbands, nk).
        """
        E = self.load_h5(filename, key="Eigenvalues")
        if E.ndim != 2 or E.shape[1] != self.nk:
            raise ValueError(f"{filename} has shape {E.shape}, expected "
                             f"(nbands, nk) with nk = {self.nk}")
        return E.T

    # ==================================================================
    # Find exciton indices and use these indices to plot exciton wavefunctions
    # ==================================================================
    def plot_exciton_sticks(self, filename="sigma_unpolarized_tb.txt",
                            eta=0.025, component="x", n_label=5, shift=0.0,
                            emin=None, emax=None, color="tab:brown",
                            figsize=(3.9, 3.9), save=None,
                            show=False,
                            eig_file="Eigval_exciton_tb.hdf5", eig_key="Q0",
                            p_file="Conductivity_exciton_tb.hdf5",
                            p_key="optical_conductivity"):
        """
        Gaussian-smeared spectrum from `filename` vs one stick per exciton S.
        Both are divided by energy; no sigma_0 prefactor (arb. units).
          curve : smeared(E) / E
          stick : |P_S|^2 / E_S * 1 / (sqrt(2 pi) eta)
        An isolated peak just touches its stick; overlapping peaks rise above.
        eta     : Gaussian std. dev. PyMEX used for `filename` (eV)
        n_label : label the n_label tallest sticks with their index S
        shift   : rigid shift of the energy axis (eV)
        """
        column = {"x": 0, "y": 1, "z": 2}
        gauss_peak = 1 / (np.sqrt(2 * np.pi) * eta)

        # Smeared spectrum, already broadened by PyMEX
        data = np.loadtxt(self._file(filename))
        energy = data[:, 0]
        smeared = data[:, column[component] + 1] / energy

        # Sticks from the unbroadened exciton data
        P = self.load_h5(p_file, key=p_key)                 # (nS, 3)
        nS = P.shape[0]
        E_S = self.load_h5(eig_file, key=eig_key)[:nS]
        height = np.zeros(nS)
        for S in range(nS):
            height[S] = gauss_peak * abs(P[S, column[component]]) ** 2 / E_S[S]

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(energy + shift, smeared, color=color, lw=2.5)
        ax.vlines(E_S + shift, 0, height, color="tab:blue", lw=1.5)

        for S in np.argsort(-height)[:n_label]:
            ax.annotate(str(S), (E_S[S] + shift, height[S]),
                        textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=8)

        ax.set_xlim(emin, emax)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Photon energy (eV)")
        ax.set_ylabel("Intensity (arb. units)")
        ax.set_title(rf"{component}, $\eta$ = {eta} eV")
        self._save(save, show=show)
        return ax

    # ==================================================================
    # Optical conductivity
    # ==================================================================
    def plot_conductivity(self, filename, 
                          components=("x", "y"),
                          cmap="viridis", 
                          figsize=(6, 4), 
                          save=None,
                          show=False):
        """
        Re sigma/sigma_0 vs photon energy for a 2D system.
        File columns: energy (eV), x, y, z -> Gaussian-smeared |P_S|^2 (eV·Å).
          Re sigma/sigma_0 = 4 pi g_s / (N_k A_cell) * smeared / (hbar omega)
        To DO: Convert to Absorbance units.
        """
        data = np.loadtxt(self._file(filename))
        energy = data[:, 0]
        norm = 4 * np.pi * self.g_s / (self.nk * self.cell)

        column = {"x": 1, "y": 2, "z": 3}
        style = {"x": "-", "y": "--", "z": ":"}
        colors = plt.get_cmap(cmap)(np.linspace(0, 0.85, len(components)))

        fig, ax = plt.subplots(figsize=figsize)
        for c, color in zip(components, colors):
            ax.plot(energy, norm * data[:, column[c]] / energy,
                    color=color, ls=style[c], label=c)
        ax.set_xlabel("Photon energy (eV)")
        ax.set_ylabel(r"Re $\sigma/\sigma_0$ (arb. units)")
        ax.legend()
        self._save(save, show=show)
        # self.max_absorbance(filename, n_sub=1.0, components=("x", "y"))
        return ax

    # ==================================================================
    # Band energies vs k index on the mesh
    # ==================================================================
    def plot_electronic_bands_k(self, nocc, filename="Eigval_k_tb.hdf5", kmin=None,
                     kmax=None, emin=None, emax=None, figsize=(6, 4),
                     save=None, show=False):
        """
        E_nk vs k index; bands in the BSE highlighted.
        nocc       : occupied bands in the file (top valence = nocc - 1)
        kmin, kmax : k-index window to plot and save, [kmin, kmax)
        BSE bands  : v -> nocc - nv ... nocc - 1,  c -> nocc ... nocc + nc - 1
        """
        E = self.load_bands(filename)            # (nk, nbands)

        # k-index window (None = full mesh)
        win = slice(kmin, kmax)
        kidx = np.arange(self.nk)[win]
        E = E[win]

        fig, ax = plt.subplots(figsize=figsize)
        for n in range(E.shape[1]):
            if nocc - self.nv <= n < nocc:
                color = "tab:blue"               # BSE valence
            elif nocc <= n < nocc + self.nc:
                color = "tab:red"                # BSE conduction
            else:
                color = "0.7"                    # not in the BSE
            ax.plot(kidx, E[:, n], "-", lw=1, color=color)

        ax.set_xlim(kidx[0], kidx[-1])
        ax.set_ylim(emin, emax)
        ax.set_xlabel("k index")
        ax.set_ylabel("Energy (eV)")
        self._save(save, show)
        return ax

    # ==================================================================
    # 7. Coulomb potential
    # ==================================================================
    def plot_coulomb(self, which=("Bare", "Screened"), logy=False,
                     figsize=(5, 4), save=None):
        """V(q) vs |q| for the bare and/or screened potential (q = 0 skipped)."""
        q = self.kmesh(centred=True)
        qnorm = np.zeros(self.nk)
        for iq in range(self.nk):
            qnorm[iq] = np.linalg.norm(q[iq])
        order = np.argsort(qnorm)[1:]  # sorted by |q|, q = 0 dropped

        fig, ax = plt.subplots(figsize=figsize)
        for name in which:
            V = self.load_h5(f"{name}_coulomb.hdf5").real
            ax.plot(qnorm[order], V[order], "o-", ms=3, lw=1, label=name)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel(r"$|q|$ (Å$^{-1}$)")
        ax.set_ylabel(r"$V(q)$")
        ax.legend()
        self._save(save)
        return ax


    def plot_exciton_kmap(self, S, ic=None, iv=None, axes=("kx", "ky"),
                          cmap="copper", size=20, figsize=(5, 4.5), save="exciton_kmap.png"):
        """
        sum_S |A^S_cvk|^2 for one (c, v) pair on the k-mesh folded to the
        first BZ.
        S    : exciton index, or several, e.g. [0, 1] for a degenerate pair
        ic   : conduction band (0 = lowest)
        iv   : valence band (nv - 1 = top, the default)
        axes : the two Cartesian k-directions to plot, e.g. ("kx", "ky")
        """
        states = np.atleast_1d(S)

        kpts = self.kmesh(centred=True)
        column = {"kx": 0, "ky": 1, "kz": 2}
        i, j = column[axes[0]], column[axes[1]]

        w = np.zeros(self.nk)
        for s in states:
            A = self.load_exciton(s)
            for ik in range(self.nk):
                w[ik] += abs(A[ik, ic, iv]) ** 2

        fig, ax = plt.subplots(figsize=figsize)
        sc = ax.scatter(kpts[:, i], kpts[:, j], c=w / w.max(), s=size,
                        cmap=cmap, marker="o", edgecolors="none")
        fig.colorbar(sc, ax=ax, aspect=40, pad=0.02,
                     label=r"$\sum_S|A^S_{cvk}|^2$ (norm.)")
        ax.set_aspect("equal")
        ax.set_xlabel(rf"$k_{axes[0][1]}$ (Å$^{{-1}}$)")
        ax.set_ylabel(rf"$k_{axes[1][1]}$ (Å$^{{-1}}$)")
        self._save(save)
        return ax


    def max_absorbance(self, filename, n_sub=1.0, components=("x", "y")):
        """
        Print and return the maximum absorbance (%) of a 2D sheet,
        normal incidence from vacuum:
          A = 4 pi alpha s / (1 + n_sub + pi alpha s)^2,  s = Re sigma/sigma_0
        n_sub = 1 is freestanding. Im sigma is neglected.
        """
        print(f"----- Simpler absorbance numbers ------")
        print(f"WARNING: Not tested")
        print(f"Experimenting so far")
        print("-----------------------------------------")
        alpha = 1 / 137.035999
        data = np.loadtxt(self._file(filename))
        energy = data[:, 0]
        norm = 4 * np.pi * self.g_s / (self.nk * self.cell)
        column = {"x": 1, "y": 2, "z": 3}

        A_max = np.zeros(len(components))
        for i, c in enumerate(components):
            s = norm * data[:, column[c]] / energy
            A = 4 * np.pi * alpha * s / (1 + n_sub + np.pi * alpha * s) ** 2

            imax = np.argmax(A)
            A_max[i] = 100 * A[imax]
            print(f"{c}: max absorbance = {A_max[i]:.2f} % "
                  f"at {energy[imax]:.3f} eV (Re sigma/sigma_0 = {s[imax]:.1f})")
        return A_max


    def plot_exciton_weights(self, S, nocc, ic=None, iv=None, kmin=None,
                             kmax=None, scale=200, emin=None, emax=None,
                             figsize=(6, 4), save=None):
        """
        All E_nk vs k index, with circles of size sum_S |A^S_cvk|^2.
        Give exactly one of:
          ic : fix conduction band c -> circles on every valence band v
          iv : fix valence band v    -> circles on every conduction band c
        S          : exciton index, or several (a degenerate set)
        nocc       : occupied bands in Eigval_k_tb.hdf5 (top valence = nocc - 1)
        kmin, kmax : k-index window to plot and save, [kmin, kmax)
        BSE -> band index:  v -> nocc - nv + iv,  c -> nocc + ic
        """
        if (ic is None) == (iv is None):
            raise ValueError("Give exactly one of ic or iv.")
        fix_c = ic is not None
        states = np.atleast_1d(S)
        E = self.load_bands()                     # (nk, nbands)

        # Bands that get circles: all v (fixed c) or all c (fixed v)
        n = self.nv if fix_c else self.nc
        bands = np.zeros(n, dtype=int)
        for m in range(n):
            bands[m] = nocc - self.nv + m if fix_c else nocc + m
        fixed_band = nocc + ic if fix_c else nocc - self.nv + iv

        # Weights w[ik, m], one column per circled band
        w = np.zeros((self.nk, n))
        for s in states:
            A = self.load_exciton(s)
            for ik in range(self.nk):
                for m in range(n):
                    amp = A[ik, ic, m] if fix_c else A[ik, m, iv]
                    w[ik, m] += abs(amp) ** 2
        size = scale * w / w.max()   # one scale for all bands

        # k-index window (None = full mesh)
        win = slice(kmin, kmax)
        kidx = np.arange(self.nk)[win]
        E = E[win]
        size = size[win]

        fig, ax = plt.subplots(figsize=figsize)
        for nb in range(E.shape[1]):
            ax.plot(kidx, E[:, nb], ".", ms=1.5, color="0.75")

        fixed_color = "tab:red" if fix_c else "tab:blue"
        circle_color = "tab:blue" if fix_c else "tab:red"
        fixed_label = f"c = {ic}" if fix_c else f"v = {iv}"
        ax.plot(kidx, E[:, fixed_band], ".", ms=2, color=fixed_color)
        for m in range(n):
            ax.scatter(kidx, E[:, bands[m]], s=size[:, m], color=circle_color,
                       alpha=0.6, edgecolors="none", zorder=3)

        ax.set_xlim(kidx[0], kidx[-1])
        ax.set_ylim(emin, emax)
        ax.set_xlabel("k index")
        ax.set_ylabel("Energy (eV)")
        ax.set_title(f"S = {', '.join(str(s) for s in states)};  "
                     f"{fixed_label} (band {fixed_band}) fixed")
        self._save(save)
        return ax

    # ==================================================================
    # Exciton wavefunction in real space (3D, layer by layer)
    # ==================================================================
    def load_atoms(self, pos_file="pos_wf.txt"):
        """pos_file rows: id, first orbital, end orbital, x, y, z (Å)."""
        data = np.loadtxt(self._file(pos_file), ndmin=2)
        first = np.round(data[:, 1]).astype(int)
        norb = np.round(data[:, 2] - data[:, 1]).astype(int)
        return data[:, 3:6], first, norb

    def load_rvec(self, rvec_file="Rvec.txt", tol=1e-3):
        """Lattice vectors R (nR, 3) in Cartesian Å; checks each is a lattice vector."""
        R = np.loadtxt(self._file(rvec_file), ndmin=2)
        dim = self.lattice.shape[0]
        inv = np.linalg.inv(self.lattice)
        for iR in range(len(R)):
            n = R[iR, :dim] @ inv
            if np.max(np.abs(n - np.round(n))) > tol:
                raise ValueError(f"R[{iR}] = {R[iR]} is not a lattice vector")
        return R

    def _layers(self, z, gap=2.0):
        """Mean z of each layer; layers are separated by gaps > gap (Å)."""
        zs = np.unique(np.round(z, 3))
        nlayer = 1 + int(np.sum(np.diff(zs) > gap))
        total = np.zeros(nlayer)
        count = np.zeros(nlayer)
        il = 0
        for i in range(len(zs)):
            if i > 0 and zs[i] - zs[i - 1] > gap:
                il += 1
            total[il] += zs[i]
            count[il] += 1
        return total / count

    def plot_exciton_wfn(self, S, fixed="hole", filename=None, fixed_pos=None,
                         norb=None, orbitals=None, layers=None, vmax=None,
                         smear=1.5, grid=300, center=None, half=None,
                         color="#FF4000", alpha_gamma=0.5, alpha_max=0.9,
                         atom_size=0.5, show_cell=True, view=(45, -81),
                         z_scale=0.75, layer_gap=2.0, figsize=(5, 5),
                         save=None, show=True, key="exciton_wfn",
                         pos_file="pos_wf.txt", rvec_file="Rvec.txt"):
        """
        3D plot of |Psi_S|^2 of the free particle, one plane per layer,
        with the other particle fixed (as computed by PyMEX).

        S         : exciton index, or several (averaged), e.g. [6, 7]
        fixed     : "electron" or "hole"
        filename  : default Exciton_rh_tb.hdf5 (hole) / Exciton_re_tb.hdf5
        fixed_pos : (x, y, z) of the fixed particle (Å), drawn as a dot
        norb      : keep only atoms with this many orbitals (default all)
        orbitals  : local orbital indices per atom, e.g. [0] (default all)
        layers    : layer indices to draw, 0 = lowest z (default all)
        vmax      : site weight at full colour (printed max = default)
        smear     : Gaussian spread of each site (Å)
        center, half : window centre (x, y) and half-width (Å)
        filename[key] has shape (nS, n, nR), n = atoms or orbitals.
        """
        free = "hole" if fixed == "electron" else "electron"
        states = np.atleast_1d(S)
        if filename is None:
            filename = f"Exciton_{'rh' if fixed == 'hole' else 're'}_tb.hdf5"

        tau, first, norb_atom = self.load_atoms(pos_file)
        Rvec = self.load_rvec(rvec_file)
        psi = self.load_h5(filename, key=key)          # (nS, n, nR)
        natom, nR = len(tau), len(Rvec)
        per_orbital = psi.shape[1] == np.max(first + norb_atom)
        if not per_orbital and psi.shape[1] != natom:
            raise ValueError(f"{filename} shape {psi.shape} does not match "
                             f"{pos_file}")

        # Selected atoms: all, or those with norb orbitals
        sel = np.arange(natom)
        if norb is not None:
            sel = np.where(norb_atom == norb)[0]

        # Site positions and weights, averaged over S
        npts = len(sel) * nR
        pos = np.zeros((npts, 3))
        w = np.zeros(npts)
        for i in range(len(sel)):
            ia = sel[i]
            block = slice(i * nR, (i + 1) * nR)
            pos[block] = Rvec + tau[ia]
            if not per_orbital:
                rows = np.atleast_1d(ia)
            elif orbitals is None:
                rows = first[ia] + np.arange(norb_atom[ia])
            else:
                rows = first[ia] + np.atleast_1d(orbitals)
            for s in states:
                for row in rows:
                    w[block] += abs(psi[s, row, :]) ** 2
        w /= len(states)

        # Layers
        layer_z = self._layers(pos[:, 2], layer_gap)
        layer_of = np.zeros(npts, dtype=int)
        for i in range(npts):
            layer_of[i] = np.argmin(np.abs(layer_z - pos[i, 2]))
        if layers is None:
            layers = np.arange(len(layer_z))
        layers = np.sort(np.atleast_1d(layers))
        wmax = w[np.isin(layer_of, layers)].max()
        print(f"Layers at z = {np.round(layer_z, 2)} Å; max site weight = "
              f"{wmax:.4e}")
        if vmax is None:
            vmax = wmax

        # Square grid; one site of weight vmax smears to a peak of d_vmax
        if center is None:
            center = 0.5 * (pos[:, :2].min(axis=0) + pos[:, :2].max(axis=0))
        if half is None:
            half = 0.5 * np.max(np.ptp(pos[:, :2], axis=0)) + 3 * smear
        xs = np.linspace(center[0] - half, center[0] + half, grid)
        ys = np.linspace(center[1] - half, center[1] + half, grid)
        X, Y = np.meshgrid(xs, ys)
        sigma_px = smear / (xs[1] - xs[0])
        d_vmax = vmax / (2 * np.pi * sigma_px ** 2)

        # Unit-cell outline
        cell = np.zeros((5, 2))
        cell[1] = self.lattice[0, :2]
        cell[2] = self.lattice[0, :2] + self.lattice[1, :2]
        cell[3] = self.lattice[1, :2]

        cmap = LinearSegmentedColormap.from_list("c", ["white", color], N=512)
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")
        ax.set_axis_off()
        ax.computed_zorder = False          # lower layers drawn first

        for il in layers:
            z = layer_z[il]
            m = layer_of == il
            density, _, _ = np.histogram2d(
                pos[m, 0], pos[m, 1], bins=[grid, grid], weights=w[m],
                range=[[xs[0], xs[-1]], [ys[0], ys[-1]]])
            density = gaussian_filter(density.T, sigma=sigma_px)
            d_norm = np.clip(density / d_vmax, 0.0, 1.0)
            rgba = cmap(d_norm)
            rgba[..., 3] = np.clip(d_norm ** alpha_gamma, 0.0, alpha_max)
            ax.plot_surface(X, Y, np.full_like(X, z), facecolors=rgba,
                            shade=False, antialiased=False, rcount=grid,
                            ccount=grid, linewidth=0)

            inside = (m & (np.abs(pos[:, 0] - center[0]) <= half)
                        & (np.abs(pos[:, 1] - center[1]) <= half))
            ax.scatter(pos[inside, 0], pos[inside, 1], zs=z, zdir="z", c="k",
                       s=atom_size, alpha=0.5, edgecolors="none",
                       depthshade=False, rasterized=True)
            if show_cell:
                ax.plot(cell[:, 0], cell[:, 1], zs=z, zdir="z", color="grey",
                        alpha=0.7, lw=1.5)

        if fixed_pos is not None:
            ax.scatter(*fixed_pos, s=35, depthshade=False, zorder=10,
                       color="tab:blue" if fixed == "hole" else "tab:red")

        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_box_aspect((1, 1, z_scale))
        ax.view_init(elev=view[0], azim=view[1])
        ax.set_title(f"S = {', '.join(str(s) for s in states)}:  "
                     f"{free} density, {fixed} fixed")
        self._save(save, show=show)
        return ax


    def _site_map(self, ax, xyz, c, cmap, norm, size, view=(30, -60), edge="none"):
        """
        Sites xyz coloured by c (strongest drawn on top) on a 2D or 3D Axes.
        3D: true proportions (a flat set gets a small height), view angle,
        z axis hidden for a single flat layer. Used by plot_electron_density
        and plot_potential. Returns the scatter, for a colour bar.
        """
        order = np.argsort(c)
        style = dict(c=c[order], s=size, cmap=cmap, norm=norm, edgecolors=edge,
                     linewidths=0.3, zorder=2)
        if ax.name == "3d":
            ax.computed_zorder = False           # draw in zorder: bonds, sites, markers
            sc = ax.scatter(xyz[order, 0], xyz[order, 1], xyz[order, 2],
                            depthshade=False, **style)
            extent = np.ptp(xyz, axis=0)
            ax.set_box_aspect(np.maximum(extent, 0.1 * extent.max()))
            ax.view_init(elev=view[0], azim=view[1])
            ax.set_zlabel("z (Å)")
            if extent[2] < 1e-6:                 # single flat layer: hide the z axis
                ax.set_zticks([])
                ax.set_zlabel("")
        else:
            sc = ax.scatter(xyz[order, 0], xyz[order, 1], **style)
            ax.set_aspect("equal")
        ax.set_xlabel("x (Å)")
        ax.set_ylabel("y (Å)")
        return sc

    # ==================================================================
    # Electron and hole densities of single bands in real space
    # ==================================================================
    def load_band_vectors(self, filename="Eigvec_k_tb.hdf5"):
        """
        Band coefficients as C[ik, orbital, n], shape (nk, norb, nbands).
        PyMEX writes the dataset "Eigenvectors" as (norb, nbands, nk).
        """
        C = self.load_h5(filename, key="Eigenvectors")
        if C.ndim != 3 or C.shape[-1] != self.nk:
            raise ValueError(f"{filename} has shape {C.shape}, expected "
                             f"(norb, nbands, nk) with nk = {self.nk}")
        return np.transpose(C, (2, 0, 1))

    def band_density(self, nocc, ic=None, iv=None, k=None,
                     filename="Eigvec_k_tb.hdf5", pos_file="pos_wf.txt"):
        """
        Weight of BSE band(s) on each atom of the cell, averaged over k and bands:
          w[atom] = mean_{k, n} sum_{orb in atom} |C[k, orb, n]|^2   (sums to 1)
        Give exactly one of:
          ic : conduction band(s), 0 = lowest   -> electron density
          iv : valence band(s), nv - 1 = top    -> hole density
        k    : k index, or several (default all)
        nocc : occupied bands in the file (top valence = nocc - 1)
        Returns tau (natom, 3) in Å and w (natom,).
        """
        if (ic is None) == (iv is None):
            raise ValueError("Give exactly one of ic or iv.")
        if ic is not None:
            bands = nocc + np.atleast_1d(ic)
        else:
            bands = nocc - self.nv + np.atleast_1d(iv)
        kidx = np.arange(self.nk) if k is None else np.atleast_1d(k)

        C = self.load_band_vectors(filename)                 # (nk, norb, nbands)
        tau, first, norb_atom = self.load_atoms(pos_file)
        if C.shape[1] != np.max(first + norb_atom):
            raise ValueError(f"{filename} has {C.shape[1]} orbitals, "
                             f"{pos_file} has {np.max(first + norb_atom)}")

        # |C|^2 per orbital, averaged over the chosen k-points and bands
        prob = np.mean(np.abs(C[kidx][:, :, bands]) ** 2, axis=(0, 2))   # (norb,)
        w = np.zeros(len(tau))
        for ia in range(len(tau)):
            w[ia] = np.sum(prob[first[ia]:first[ia] + norb_atom[ia]])
        return tau, w

    def plot_electron_density(self, nocc, ic=None, iv=None, k=None, reps=1,
                          norb=None, vmax=None, color=None, size=20,
                          bond=2.0, bond_color="0.6", bond_width=0.8,
                          view=(30, -60), figsize=(5, 5), save=None, show=True,
                          filename="Eigvec_k_tb.hdf5", pos_file="pos_wf.txt"):
        """
        3D plot of the electron (ic) or hole (iv) density of BSE band(s):
        one dot per atom at its position, coloured by its weight (no smearing).
        ic, iv, k, nocc : as in band_density
        reps  : repeat the cell reps times each way, in-plane for 2D and along
                all three vectors for 3D (1 -> 3 x 3 cells, 0 -> home cell)
        norb  : keep only atoms with this many orbitals (default all)
        vmax  : weight at full colour (default the largest)
        color : default red for electrons, blue for holes
        size  : dot size
        bond  : draw a bond between atoms closer than this (Å); None or 0 = no bonds
        bond_color, bond_width : bond style
        view  : (elevation, azimuth)
        """
        tau, w_atom = self.band_density(nocc, ic=ic, iv=iv, k=k,
                                        filename=filename, pos_file=pos_file)
        _, _, norb_atom = self.load_atoms(pos_file)

        # Selected atoms: all, or those with norb orbitals
        sel = np.arange(len(tau))
        if norb is not None:
            sel = np.where(norb_atom == norb)[0]

        # Repeat the cell
        dims = 3 if self.material == "3d" else 2
        a = np.zeros((3, 3))
        a[:self.lattice.shape[0], :self.lattice.shape[1]] = self.lattice
        n = np.arange(-reps, reps + 1)
        cells = np.array(np.meshgrid(*[n] * dims, indexing="ij")).reshape(dims, -1).T
        shifts = cells @ a[:dims]
        pos = (shifts[:, None, :] + tau[sel][None, :, :]).reshape(-1, 3)
        w = np.tile(w_atom[sel], len(shifts))

        electron = ic is not None
        if color is None:
            color = "#FF4000" if electron else "#0060FF"
        bands = np.atleast_1d(ic if electron else iv)
        label = f"electron density, c = {', '.join(str(b) for b in bands)}" if electron \
            else f"hole density, v = {', '.join(str(b) for b in bands)}"
        if vmax is None:
            vmax = w.max()
        cmap = LinearSegmentedColormap.from_list("c", ["white", color], N=256)

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")

        # Bonds between atoms closer than `bond`
        if bond:
            pairs = np.array(sorted(cKDTree(pos).query_pairs(bond)), dtype=int)
            if len(pairs):
                ax.add_collection3d(Line3DCollection(pos[pairs], colors=bond_color,
                                                     linewidths=bond_width, zorder=1))

        sc = self._site_map(ax, pos, w, cmap, plt.Normalize(0, vmax), size,
                            view=view, edge="0.6")
        fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.15, label="weight")
        ax.set_title(label)
        self._save(save, show=show)
        return ax


    # ==================================================================
    # Screened and bare Coulomb potentials in real space
    # ==================================================================
    def load_potential(self, which="Screened"):
        """
        Real-space potential as written by PyMEX, shape (nR, nsite, nsite):
          Screened_coulomb.hdf5  dataset "W"
          Bare_coulomb.hdf5      dataset "V"
        Element [iR, I, J] couples site I in the home cell to site J in cell R,
        at separation R + t_J - t_I (R from Rvec_ws.txt, t from pos_wf.txt).
        """
        key = {"Screened": "W", "Bare": "V"}[which]
        return self.load_h5(f"{which}_coulomb.hdf5", key=key)

    def plot_potential(self, which="Screened", site=0, inplane=True,
                       logy=False, rmax=None, lw=1.2, cmap="viridis",
                       map_size=12, view=(30, -60), figsize=(10, 4),
                       save=None, show=True,
                       pos_file="pos_wf.txt", rvec_file="Rvec_ws.txt"):
        """
        One potential from site I to every site J in every cell R.
          left  : |potential| on each site in real space, at R + t_J
                  (top view for a 2D material, 3D scatter for a 3D material)
          right : potential against distance |R + t_J - t_I|, as lines
                  (one line per layer separation dz for in-plane distance)
        which   : "Screened" (W) or "Bare" (V)
        site    : reference site I (row of pos_wf.txt), marked with a star
        inplane : in-plane distance (True, as used by the layered potentials)
                  or full 3D distance (False)
        logy    : log scale for |potential| on the right panel (the map
                  always uses a log colour scale)
        rmax    : largest distance shown (Å), on both panels
        view    : (elevation, azimuth) of the 3D map
        PyMEX stores the attractive potentials with a negative sign.
        """
        key = {"Screened": "W", "Bare": "V"}[which]

        tau, _, _ = self.load_atoms(pos_file)
        R = self.load_rvec(rvec_file)[:, :3]                             # (nR, 3)
        V = self.load_potential(which).real
        if V.shape != (len(R), len(tau), len(tau)):
            raise ValueError(f"{which}_coulomb.hdf5 has shape {V.shape}, expected "
                             f"(nR, nsite, nsite) = ({len(R)}, {len(tau)}, {len(tau)})")

        xyz = (R[:, None, :] + tau[None, :, :]).reshape(-1, 3)           # site J in cell R
        d = xyz - tau[site]                                              # R + t_J - t_I
        # PyMEX evaluates each pair at its minimum-image distance in the
        # supercell (N1 a1, N2 a2, ...); use the same distance here
        dims = 3 if self.material == "3d" else 2
        a = np.zeros((3, 3))
        a[:self.lattice.shape[0], :self.lattice.shape[1]] = self.lattice
        N = np.ones(3)
        N[:len(self.kgrid)] = self.kgrid
        n = np.arange(-1, 2)
        images = np.array(np.meshgrid(*[n] * dims, indexing="ij")).reshape(dims, -1).T
        shifts = images @ (N[:dims, None] * a[:dims])
        r = np.full(len(d), np.inf)
        for sh in shifts:
            ds = d + sh
            r = np.minimum(r, np.linalg.norm(ds[:, :2] if inplane else ds, axis=-1))
        v = V[:, site, :].ravel()                                        # same order as xyz
        keep = np.ones(len(r), bool) if rmax is None else r <= rmax
        xyz, d, r, v = xyz[keep], d[keep], r[keep], v[keep]

        fig = plt.figure(figsize=figsize)
        three_d = self.material == "3d"

        # Left: real-space map of |potential|
        ax1 = fig.add_subplot(1, 2, 1, projection="3d" if three_d else None)
        c = np.abs(v)
        norm = LogNorm(vmin=c[c > 0].min(), vmax=c.max())               # 1/r decay: log colour
        sc = self._site_map(ax1, xyz, c, cmap, norm, map_size, view=view)
        star = tau[site] if three_d else tau[site, :2]                   # reference site
        ax1.scatter(*star, marker="*", s=120, color="tab:red", zorder=3,
                    **({"depthshade": False} if three_d else {}))
        fig.colorbar(sc, ax=ax1, shrink=0.8, pad=0.12 if three_d else 0.05,
                     label=f"|{key}| (eV)")

        # Right: potential against radial distance
        ax2 = fig.add_subplot(1, 2, 2)
        y = np.abs(v) if logy else v
        dz = np.abs(np.round(d[:, 2], 2)) if inplane else np.zeros(len(r))
        groups = np.unique(dz)
        for z in groups:
            m = np.where(dz == z)[0]
            m = m[np.argsort(r[m])]
            ax2.plot(r[m], y[m], "-", lw=lw,
                     label=f"$\\Delta z$ = {z:.2f} Å" if len(groups) > 1 else None)
        if len(groups) > 1:
            ax2.legend()
        if logy:
            ax2.set_yscale("log")
        else:
            ax2.axhline(0, color="0.7", lw=0.8)
        ax2.set_xlim(-0.5, rmax)                 # keep the on-site point visible
        ax2.set_xlabel(f"{'In-plane distance' if inplane else 'Distance'} (Å)")
        ax2.set_ylabel(f"|{key}| (eV)" if logy else f"{key} (eV)")

        fig.suptitle(f"{which} potential ({key}) from site {site}")
        self._save(save, show=show)
        return ax1, ax2


if __name__ == "__main__":
    # Taken from Wannier input files
    material = "2D"
    lattice =  np.array([[2.5120000, 0.000000, 0.0000000],  
                            [-1.256000, 2.175456, 0.0000000], 
                            [0.0000000, 0.000000, 10.0000000]]) 
    kgrid = np.array([18, 18, 1])
    pp = PP(material=material, kgrid=kgrid, lattice=lattice, nv=1, nc=1)

    # # Electronic structure
    # pp.plot_electronic_bands_k(nocc=1, save="pymex_bands_k.png", show=True)
    # pp.plot_electron_density(nocc=1, ic=0, k=0, save="pymex_electron_density.png", show=True)
    # pp.plot_electron_density(nocc=1, iv=0, k=0, save="pymex_hole_density.png", show=True)


    # Electron-hole potentials
    # pp.plot_potential(which="Screened", save="pymex_W.png")
    # pp.plot_potential(which="Bare", save="pymex_V.png")


    # Optical conductivities and bright excitons
    # For example, you want to plot the exciton wavefunctions, then you need 
    # all the degenerate exciton indices. 
    pp.plot_conductivity("sigma_unpolarized_tb.txt", save="sigma.png", show=True)
    # pp.plot_exciton_sticks(eta= 0.025, emax=6, save="exciton_sticks.png", show=True)


    # # Exciton wavefunctions (real space)
    # pp.plot_exciton_wfn([0, 1], fixed="hole", filename="Exciton_rh_tb.hdf5", save="exwfn_rh_hBN.png") 
    # pp.plot_exciton_wfn([0, 1], fixed="electron", filename="Exciton_re_tb.hdf5", save="exwfn_re_hBN.png") 

    # # pp.plot_exciton_kmap(S=[0, 1], ic=0, iv=0, axes=("kx", "ky"), save="exciton_kmap.png")
    # # pp.plot_exciton_weights([0, 1], nocc=1, ic=0, save="exciton_weights.png")
    # # pp.plot_exciton_weights([0, 1], nocc=1, ic=0, kmin=100, kmax=150,
    # #                         save="exciton_weights_k100-150_fixed_ic0.png")
    # # pp.plot_exciton_weights([0, 1], nocc=1, iv=0, kmin=100, kmax=150,
    # #                         save="exciton_weights_k100-150_fixed_iv0.png")
