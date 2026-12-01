import os
from collections import deque, defaultdict
import numpy as np

def is_natorb_wf(mf):
    """
    Checks if the given mean-field or post-HF object contains natural orbitals.
    For PySCF objects, it checks the class name. For FCHK objects, it checks
    if it was already processed as a natural orbital object during reading.
    """
    from pyscf import mp, cc, ci, mcscf
    
    try:
        if isinstance(mf, (mp.mp2.MP2, cc.ccsd.CCSD, ci.cisd.CISD)):
            return True
        if hasattr(mcscf, 'casci') and hasattr(mcscf.casci, 'CASCI'):
            if isinstance(mf, mcscf.casci.CASCI):
                return True
        if hasattr(mcscf, 'mc1step') and hasattr(mcscf.mc1step, 'CASSCF'):
            if isinstance(mf, mcscf.mc1step.CASSCF):
                return True
    except TypeError:
        pass
        
    if getattr(mf, 'is_natorb', False):
        return True
        
    # 2. Check for ESIpy FCHK flags
    if getattr(mf, 'is_fchk', False):
        # In our readfchk, we already converted correlated densities to NOs
        # and we set __name__ to UHF/RHF. We can check occupations.
        occ = np.asarray(mf.mo_occ)
        if occ.ndim == 2: # list-like or alpha/beta
            return np.any((occ > 1e-6) & (np.abs(occ - 1.0) > 1e-6))
        return np.any((occ > 1e-6) & (np.abs(occ - 1.0) > 1e-6) & (np.abs(occ - 2.0) > 1e-6))
        
    return False

from pyscf.scf import hf
from pyscf.scf import uhf

class RefRHF(hf.RHF):
    def __init__(self, mol, mo_coeff, mo_occ):
        super().__init__(mol)
        self.mo_coeff = mo_coeff
        self.mo_occ = mo_occ
    def make_rdm1(self, *args, **kwargs):
        return self.mo_coeff @ np.diag(self.mo_occ) @ self.mo_coeff.T

class RefUHF(uhf.UHF):
    def __init__(self, mol, mo_coeff, mo_occ):
        super().__init__(mol)
        self.mo_coeff = mo_coeff
        self.mo_occ = mo_occ
    def make_rdm1(self, *args, **kwargs):
        dm_a = self.mo_coeff[0] @ np.diag(self.mo_occ[0]) @ self.mo_coeff[0].T
        dm_b = self.mo_coeff[1] @ np.diag(self.mo_occ[1]) @ self.mo_coeff[1].T
        return np.array([dm_a, dm_b])

def wf_type(aom):
    """
    Checks the topology of the AOMs to obtain the type of wavefunction.
    """
    # NOs return format [list, array] or (list, array)
    if isinstance(aom, (list, tuple)) and len(aom) == 2 and isinstance(aom[1], np.ndarray) and aom[1].ndim == 1:
        return "no"
    # Restricted: list of matrices
    if isinstance(aom, list) and isinstance(aom[0], np.ndarray) and aom[0].ndim == 2:
        return "rest"
    # Unrestricted: [list, list]
    if isinstance(aom, list) and len(aom) == 2 and isinstance(aom[0], list):
        return "unrest"
            
    raise NameError("Could not find the type of wave function from the AOMs")


def find_multiplicity(aom):
    """
    Checks the topology of the AOMs to get the difference between alpha and beta electrons.

    :param aom: The Atomic Overlap Matrices (AOMs) in the MO basis.
    :type aom: list of matrices
    :returns: A string with the multiplicity of the calculations.
    :rtype: str
    """

    if len(aom[0][0]) == len(aom[1][0]):
        return "singlet"
    elif len(aom[0][0]) == (len(aom[1][0]) + 1):
        return "doublet"
    elif len(aom[0][0]) == (len(aom[1][0]) + 2):
        return "triplet"
    elif len(aom[0][0]) == (len(aom[1][0]) + 3):
        return "quadruplet"
    elif len(aom[0][0]) == (len(aom[1][0]) + 4):
        return "quintuplet"
    else:
        return None


def load_file(file):
    """
    Loads a variable from a file.

    :param file: Contains the name or the path containing the variable.
    :type file: str
    :returns: The file loaded.
    :rtype: object
    """

    from pickle import load
    with open(file, "rb") as f:
        file = load(f)
    return file


def save_file(file, save):
    """
    Saves a variable to a file.

    :param file: The variable to be stored.
    :type file: object
    :param save: The name or the path where the variable will be saved.
    :type save: str
    :returns: None
    """
    from pickle import dump
    with open(save, "wb") as f:
        dump(file, f)


def find_distances(arr, geom):
    """
    Collects the distance between the atoms in ring connectivity.

    :param arr: Indices of the atoms in ring connectivity.
    :type arr: list of int
    :param geom: Geometry of the molecule as in mol.atom_coords().
    :type geom: numpy.ndarray
    :returns: List containing the distances of the members of the ring in Bohrs.
    :rtype: list of float
    """

    distances = []
    for i in range(len(arr)):
        coord1 = geom[arr[i] - 1]
        coord2 = geom[arr[(i + 1) % len(arr)] - 1]
        distances.append(np.linalg.norm(coord1 - coord2) * 0.529177249)
    return distances


def find_dis(arr, aom):
    wf = wf_type(aom)
    if wf == "no":
        return [2 * find_di(aom, arr[j], arr[(j + 1) % len(arr)]) for j in range(len(arr))]
    return [4 * np.einsum('ij,ji->', aom[arr[j] - 1], aom[arr[(j + 1) % len(arr)] - 1]) for j in range(len(arr))]


def find_di(aom, i, j):
    wf = wf_type(aom)
    if wf == "no":
        aom_list, occ = aom
        if occ.ndim == 2: occ = np.diag(occ)
        sq = np.sqrt(occ)
        return np.einsum('i,ij,j,ji->', sq, aom_list[i-1], sq, aom_list[j-1])
    return 2 * np.einsum('ij,ji->', aom[i - 1], aom[j - 1])


def find_di_no(aom, i, j):
    """
    Collects the DI between two atoms for correlated wavefunctions.

    :param aom: The Atomic Overlap Matrices (AOMs) in the MO basis.
    :type aom: list of matrices
    :param i: Index of the first atom.
    :type i: int
    :param j: Index of the second atom.
    :type j: int
    :returns: DI between the atoms i and j.
    :rtype: float
    """
    occ = aom[1]
    if occ.ndim == 2:
        occ = np.diag(occ)
    sq = np.sqrt(occ)
    return 2 * np.einsum('k,j,kj,jk->', sq, sq, aom[0][i - 1], aom[0][j - 1])


def find_lis(arr, aom):
    wf = wf_type(aom)
    if wf == "no":
        aom_list, occ = aom
        if occ.ndim == 2: occ = np.diag(occ)
        sq = np.sqrt(occ)
        res = []
        for j in range(len(arr)):
            res.append(np.einsum('i,ij,j,ji->', sq, aom_list[arr[j]-1], sq, aom_list[arr[j]-1]))
        return res
    return [2 * np.einsum('ij,ji->', aom[arr[j] - 1], aom[arr[j] - 1]) for j in range(len(arr))]


def find_ns(arr, aom):
    wf = wf_type(aom)
    if wf == "no":
        aom_list, occ = aom
        if occ.ndim == 2: occ = np.diag(occ)
        return [np.sum(occ * np.diag(aom_list[arr[j] - 1])) for j in range(len(arr))]
    return [2 * np.trace(aom[arr[j] - 1]) for j in range(len(arr))]


def av1245_pairs(arr):
    """
    Collects the series of atoms that fulfill the 1-2-4-5 relationship for the AV1245 calculation.

    :param arr: Indices of the atoms in ring connectivity.
    :type arr: list of int
    :returns: List containing the series of atoms that fulfill the 1-2-4-5 relationship.
    :rtype: list of tuple
    """

    return [(arr[i % len(arr)], arr[(i + 1) % len(arr)], arr[(i + 3) % len(arr)], arr[(i + 4) % len(arr)])
            for i in range(len(arr))]


def mol_info(mol=None, mf=None, save=None, partition=None, connec=None):
    """
    Obtains information from the molecule and the calculation to complement the main code function without requiring the 'mol' and 'mf' objects.

    :param mol: PySCF Mole object.
    :type mol: pyscf.gto.Mole
    :param mf: PySCF SCF object.
    :type mf: pyscf.scf.hf.SCF
    :param save: String with the name of the file to save the information.
    :type save: str
    :param partition: String with the name of the partition.
    :type partition: str
    :returns: Dictionary with the information of the molecule and the calculation.
    :rtype: dict
    """

    info = {}
    info.update({"partition": partition})
    if mol:
        info.update({
            "symbols": [mol.atom_symbol(i) for i in range(mol.natm)],
            "atom_numbers": [i + 1 for i in range(mol.natm)],
            "basisset": mol.basis,
            "geom": mol.atom_coords()
        })

    if mf:
        info.update({
            "calctype": mf.__class__.__name__,
            "energy": mf.e_tot,
            "method": mf.__module__
        })

        if "dft" in mf.__module__ and mf.xc is not None:
            info.update({"xc": mf.xc})
        else:
            info.update({"xc": "None"})

    # Include connectivity if a value was passed
    if connec is not None:
        info.update({"connec": connec})

    if save:
        save_file(info, save)

    return info


def build_connectivity(mat=None, threshold=0.25):
    """
    Build the connectivity dictionary based on the given atomic overlap matrices.

    Parameters:
        mat: Atomic overlap matrices. If None, uses self.aom or builds meta-lowdin AOMs
        threshold: Threshold for connectivity determination. Default is 0.25.

    Returns:
        Dictionary representing atomic connectivity
    """
    if threshold is None: threshold = 0.25
    wf = wf_type(mat)

    if wf == "rest":
        graph = build_connec_rest(mat, threshold)
    elif wf == "unrest":
        graph = build_connec_unrest(mat, threshold)
    elif wf == "no":
        graph = build_connec_no(mat, threshold)
    else:
        graph = None

    return graph

def process_fragments(aom, rings, done=False):
    """
    Processes fragments by combining AOMs and updating rings.

    :param aom: List of AOMs.
    :param rings: List of rings (can include sets for fragments).
    :returns: Updated AOMs, rings, and fragment AOMs.
    :rtype: tuple (list, list, list)
    """
    import numpy as np

    fragaom = []
    fragmap = {}
    nfrags = 0
    for ring in rings:
        for r in ring:
            if isinstance(r, set):
                t_r = tuple(sorted(list(r)))
                if t_r not in fragmap:
                    nfrags += 1
                    fragmap[t_r] = nfrags + len(aom)
                    if not done:
                        print(f" | Fragment FF{len(aom) + nfrags}: {r}")
                    combined_aom = np.zeros_like(aom[0])
                    for atm in r:
                        combined_aom += aom[atm - 1]
                    fragaom.append(combined_aom)
            else:
                continue
    return fragaom, fragmap



def format_partition(partition, iaoref='minao', iaopol=None, iaomix=None, heavy_only=True):
    import re
    if not partition:
        return ""
    orig = partition
    p_method = partition.split()[0].lower()
    p_split = partition.split(None, 1)
    p_method = p_split[0].lower()
    p_suffix = p_split[1] if len(p_split) > 1 else ""

    # 1. Standardize method name
    if p_method in ["m", "mul", "mull", "mulliken"]: base = "mulliken"
    elif p_method in ["l", "low", "lowdin"]: base = "lowdin"
    elif p_method in ["ml", "mlow", "m-low", "meta-low", "metalow", "mlowdin", "m-lowdin", "metalowdin", "meta_lowdin", "meta-lowdin"]: base = "meta-lowdin"
    elif p_method in ["n", "nao", "natural", "nat"]: base = "nao"
    elif p_method in ["i", "iao", "intrinsic", "intr"]: base = "iao"
    elif p_method in ["q", "qt", "qtaim", "quant", "quantum"]: base = "qtaim"
    elif p_method in ["iao-autosad", "iaoauto", "iaoa", "iaa", "ia", "a", "autosad", "iaosad", "autos"]: base = "iao-autosad"
    elif p_method in ["iao-effao-gross", "iao-eg", "iaoeg", "iaog", "ig", "gross", "iag", "g"]: base = "iao-effao-gross"
    elif p_method in ["iao-effao-net", "iao-en", "iaoen", "iaon", "in", "net", "ian", "ne"]: base = "iao-effao-net"
    elif p_method in ["iao-effao-lowdin", "iaoel", "iaol", "il", "iel", "iae"]: base = "iao-effao-lowdin"
    elif p_method in ["iao-effao-metalowdin", "iao-effao-meta-lowdin", "iaom", "im"]: base = "iao-effao-meta-lowdin"
    elif p_method in ["iao-effao-nao", "iaonao"]: base = "iao-effao-nao"
    elif p_method in ["iao-prenao", "prenao", "iaoprenao"]: base = "iao-prenao"
    elif p_method in ["iao-prenao-ow", "prenao-ow"]: base = "iao-prenao-ow"
    elif p_method in ["sym", "ias", "is", "iao-effao-symmetric"]: base = "iao-effao-symmetric"
    elif p_method in ["sps", "iao-effao-sps"]: base = "iao-effao-sps"
    elif p_method in ["spsa", "iao-effao-spsa"]: base = "iao-effao-spsa"
    elif p_method == "iao_basis": base = "iao-basis"
    elif p_method == "fpiao": base = "fpiao"
    elif p_method == "dfpiao": base = "dfpiao"
    elif p_method == "peiao": base = "peiao"
    elif p_method == "dpeiao": base = "dpeiao"
    elif p_method == "xiao_dfpiao": base = "xiao_dfpiao"
    else: base = p_method.lower()

    # 2. Extract weight if present
    match_w = re.search(r"\(+(.*?)\)+", partition)
    if match_w:
        try:
            weight = float(match_w.group(1))
            base = re.sub(r"\(.*?\)", "", base).strip()
        except: weight = None
    else: weight = None

    if weight is None:
        if iaomix is not None:
            weight = iaomix if isinstance(iaomix, (float, int)) else (iaomix[0] if iaomix else 0.5)
        else:
            if "fpiao" in p_method or "peiao" in p_method: weight = 1.0
            elif "dfpiao" in p_method or "dpeiao" in p_method: weight = 0.5
            else: weight = 0.5

    # 3. Extract basis
    res_basis = p_suffix.strip()
    if not res_basis: res_basis = iaoref if iaoref else ""

    if "/" in res_basis:
        res_basis = res_basis.split("/")[-1].replace("_ref_basis.dat", "").replace("_polar_basis.dat", "").lower()
    elif res_basis.lower() == "minao": res_basis = ""
    else: res_basis = res_basis.lower()

    # 4. Construct final label
    if any(x in base for x in ["fpiao", "dfpiao", "dpeiao", "xiao"]):
        w_str = f"{weight:g}" if weight != int(weight) else f"{weight:.1f}"
        if "(" not in base: base += f"({w_str})"
        else: base = re.sub(r"\(.*?\)", f"({w_str})", base)

    label = base
    is_iao = "iao" in base or "piao" in base or "xiao" in base
    if is_iao and res_basis: label += f" {res_basis}"

    return label.lower()
def format_short_partition(partition):
    p_method = partition.lower()

    if p_method == "mulliken":
        return "mul"
    elif p_method == "lowdin":
        return "low"
    elif p_method == "meta-lowdin":
        return "metalow"
    elif p_method in ("nao", "iao"):

        return p_method
    else:
        return p_method



def mapping(arr, perm):
    """
    Maps the elements of a list according to a permutation.

    :param arr: List of elements.
    :type arr: list
    :param perm: Permutation of the elements.
    :type perm: list of int
    :returns: List of elements corresponding to a given permutation.
    :rtype: list
    """

    return [arr[i] for i in range(len(perm))]


def get_natorbs(mf, S):
    """
    Obtains the natural orbitals from the SCF calculation.

    :param mf: PySCF SCF object.
    :type mf: pyscf.scf.hf.SCF
    :param S: Overlap matrix in an AO basis.
    :type S: numpy.ndarray
    :returns: List containing the occupancies and the Natural Orbitals.
    :rtype: tuple of (numpy.ndarray, numpy.ndarray)
    """

    from scipy.linalg import eigh
    import numpy as np
    print(" | Obtaining Natural Orbitals from the 1-RDM...")

    try:
        rdm1 = mf.make_rdm1(ao_repr=True)
    except ValueError:
        # Fallback for environments with broken PySCF einsum (e.g. Anaconda/PySCF 2.4.0)
        # We manually transform the MO-basis RDM to AO-basis.
        dm_mo = mf.make_rdm1(ao_repr=False)
        mo_coeff = mf.mo_coeff
        
        if isinstance(dm_mo, (list, tuple)) or (isinstance(dm_mo, np.ndarray) and dm_mo.ndim == 3):
            # Unrestricted or Spin-separated
            rdm1 = []
            for i in range(len(dm_mo)):
                c = mo_coeff[i]
                d = dm_mo[i]
                rdm1.append(c @ d @ c.T.conj())
        else:
            # Restricted
            rdm1 = mo_coeff @ dm_mo @ mo_coeff.T.conj()

    rdm1_arr = np.asarray(rdm1)

    if rdm1_arr.ndim == 3:
        D = np.sum(rdm1_arr, axis=0)
    elif rdm1_arr.ndim == 2:
        D = rdm1_arr
    else:
        raise ValueError(" | Could not find dimensions for the 1-RDM")

    # Ensure S is symmetric, which by default should be
    S = np.asarray(S, dtype=float)
    S = 0.5 * (S + S.T)

    # Solve generalized eigenproblem to obtain NOs and occupancies
    occ, coeff = eigh(np.linalg.multi_dot((S, D, S)), b=S)

    # Order descending
    coeff = coeff[:, ::-1]
    occ = occ[::-1]
    occ[occ < 1e-12] = 0.0 # Small values set to zero
    return occ, coeff


def make_dm2(mf):
    """
    Builds the spin-traced two-particle reduced density matrix (DM2) of a correlated PySCF calculation in the basis of
    its molecular orbitals (mf.mo_coeff), with PySCF's convention dm2[p,q,r,s] = <p+ r+ s q>. For CASCI and CASSCF,
    only the core and active orbitals are included.

    :param mf: PySCF post-HF object (CASCI, CASSCF, CISD, CCSD or MP2).
    :type mf: pyscf object
    :returns: The DM2 in the MO basis.
    :rtype: numpy.ndarray
    """
    from pyscf import mcscf

    if isinstance(mf, mcscf.casci.CASBase):
        dm1a, dm2a = mf.fcisolver.make_rdm12(mf.ci, mf.ncas, mf.nelecas)
        nc = mf.ncore
        dm2 = np.zeros((nc + mf.ncas,) * 4)
        dm2[nc:, nc:, nc:, nc:] = dm2a
        for i in range(nc):
            for j in range(nc):
                dm2[i, i, j, j] += 4
                dm2[i, j, j, i] -= 2
            dm2[i, i, nc:, nc:] += 2 * dm1a
            dm2[nc:, nc:, i, i] += 2 * dm1a
            dm2[i, nc:, nc:, i] -= dm1a.T
            dm2[nc:, i, i, nc:] -= dm1a
        return dm2
    if hasattr(mf, 'make_rdm2'):
        return mf.make_rdm2()
    raise ValueError(" | Could not build the DM2 from 'mf'. Please provide it as an array")


def dm2_energy(mol, mo_coeff, dm2, dm1=None):
    """
    Total energy from the DM2 in the basis of the first orbitals of mo_coeff:
    E = E_nuc + sum_pq h_pq D_pq + 1/2 sum_pqrs (pq|rs) DM2_pqrs.
    The DM1 is the partial trace of the DM2 if not provided (not valid for MP2, whose DM2 does not trace to the DM1).

    :param mol: PySCF Mole object.
    :type mol: pyscf.gto.Mole
    :param mo_coeff: Molecular orbital coefficients in which the DM2 is expressed.
    :type mo_coeff: numpy.ndarray
    :param dm2: DM2 in the MO basis.
    :type dm2: numpy.ndarray
    :param dm1: DM1 in the same basis, optional.
    :type dm1: numpy.ndarray
    :returns: The total energy.
    :rtype: float
    """
    from pyscf import ao2mo

    n = dm2.shape[0]
    mo = mo_coeff[:, :n]
    if dm1 is None:
        dm1 = np.einsum('pqrr->pq', dm2) / (mol.nelectron - 1)
    h1 = mo.T @ (mol.intor('int1e_kin') + mol.intor('int1e_nuc')) @ mo
    eri = ao2mo.restore(1, ao2mo.kernel(mol, mo), n)
    return mol.energy_nuc() + np.einsum('pq,pq->', h1, dm1) + 0.5 * np.einsum('pqrs,pqrs->', eri, dm2)


def rotate_dm2(dm2, U):
    """
    Changes the basis of the DM2: dm2'[a,b,c,d] = sum_pqrs dm2[p,q,r,s] U[p,a] U[q,b] U[r,c] U[s,d].
    """
    for _ in range(4):
        dm2 = np.tensordot(dm2, U, axes=([0], [0]))
    return dm2


def build_di_matrix(aom, dm2=None):
    """
    Matrix with the localization indices in the diagonal and the delocalization indices off the diagonal. For
    natural orbitals, the exact indices are obtained from the DM2 in the basis of the AOMs if provided,
    LI_A = N_A^2 - sum DM2_pqrs S^A_pq S^A_rs and DI_AB = 2 (N_A N_B - sum DM2_pqrs S^A_pq S^B_rs),
    and from the Fermi approximation (sqrt(n_p n_q)) otherwise.

    :param aom: Atomic Overlap Matrices (AOMs) in the MO basis.
    :type aom: list of matrices
    :param dm2: DM2 in the basis of the AOMs (natural orbitals).
    :type dm2: numpy.ndarray, optional
    :returns: The LI and DI matrix.
    :rtype: numpy.ndarray
    """
    wf = wf_type(aom)
    if wf == "rest":
        mat = 4 * np.einsum('aij,bji->ab', aom, aom)
    elif wf == "unrest":
        mat = 2 * np.einsum('aij,bji->ab', aom[0], aom[0]) + 2 * np.einsum('aij,bji->ab', aom[1], aom[1])
    elif dm2 is None:
        aom, occ = aom
        mat = 2 * np.einsum('pq,apq,bqp->ab', np.sqrt(np.outer(occ, occ)), aom, aom)
    else:
        aom, occ = aom
        n = len(occ)
        N = np.einsum('p,app->a', occ, aom)
        X = np.einsum('apq,pqrs,brs->ab', aom, dm2[:n, :n, :n, :n], aom, optimize=True)
        mat = 2 * (np.outer(N, N) - X)
        np.fill_diagonal(mat, N ** 2 - np.diag(X))
        return mat
    np.fill_diagonal(mat, np.diag(mat) / 2)
    return mat


def build_eta(mol):
    """
    Builds the eta matrices for the partitioning. They consist of a block-truncated matrix with all elements being
    zero except for the diagonal elements corresponding to the basis functions of a given atom, which are set to one.

    :param mol: PySCF Mole object.
    :type mol: pyscf.gto.Mole
    :returns: List containing the eta matrices for each atom.
    :rtype: list of numpy.ndarray
    """
    import numpy as np
    eta = [np.zeros((mol.nao, mol.nao)) for _ in range(mol.natm)]
    for i in range(mol.natm):
        start = mol.aoslice_by_atom()[i, -2]
        end = mol.aoslice_by_atom()[i, -1]
        eta[i][start:end, start:end] = np.eye(end - start)
    return eta

def build_iao_aoms(mol, coeffs, partition, mf=None, S=None, w_override=None, c_full=None):
    import re
    from esipy.iao import reference_mol, _do_iao
    import esipy.iao as iao_mod
    if S is None:
        S = mol.intor_symmetric('int1e_ovlp')

    p_type = partition.lower()
    if p_type.startswith("iao_"):
        p_type = "iao " + p_type[4:]

    m_w = re.search(r"\(+([\d\.]+)\)+", p_type)
    if m_w:
        string_w = float(m_w.group(1))
        p_type_clean = re.sub(r"\(+[\d\.]+\)+", "", p_type).replace("  ", " ").strip()
    else:
        string_w = None
        p_type_clean = p_type.strip()

    local_heavy_only = True
    if "$hpol" in p_type_clean:
        local_heavy_only = False
        p_type_clean = p_type_clean.replace("$hpol", "").strip()

    p_parts = p_type_clean.split()
    p_base = p_parts[0]
    if p_base == "iao-basis":
        p_base = "iao"

    if p_base in ["iao", "iao-autosad", "fpiao", "dfpiao", "wiao"]:
        iaoref = 'minao'
    elif p_base in ["iao2", "iao-effao", "iao-autosad2", "peiao", "dpeiao", "fpiao2", "dfpiao2"] or p_base.startswith("iao-effao"):
        iaoref = 'valence'
    else:
        iaoref = 'minao'

    ref_bas = p_parts[1] if len(p_parts) > 1 else iaoref
    local_w = w_override if w_override is not None else (string_w if string_w is not None else 0.5)

    if p_base == "dfpiao":
        aom_iao = build_iao_aoms(mol, coeffs, f"iao {ref_bas}", mf=mf, S=S, c_full=c_full)
        aom_fpiao = build_iao_aoms(mol, coeffs, f"fpiao {ref_bas}", mf=mf, S=S, w_override=1.0, c_full=c_full)
        return [local_w * aom_iao[i] + (1.0 - local_w) * aom_fpiao[i] for i in range(len(aom_iao))]
    elif p_base == "dfpiao2":
        aom_iao = build_iao_aoms(mol, coeffs, f"iao2 {ref_bas}", mf=mf, S=S, c_full=c_full)
        aom_fpiao = build_iao_aoms(mol, coeffs, f"fpiao2 {ref_bas}", mf=mf, S=S, w_override=1.0, c_full=c_full)
        return [local_w * aom_iao[i] + (1.0 - local_w) * aom_fpiao[i] for i in range(len(aom_iao))]
    elif p_base == "dpeiao":
        actual_mode = 'nao' if ref_bas in ['minao', 'valence'] else ref_bas
        aom_iao = build_iao_aoms(mol, coeffs, f"iao-effao-{actual_mode}", mf=mf, S=S, c_full=c_full)
        aom_peiao = build_iao_aoms(mol, coeffs, f"peiao {ref_bas}", mf=mf, S=S, c_full=c_full)
        return [local_w * aom_iao[i] + (1.0 - local_w) * aom_peiao[i] for i in range(len(aom_iao))]

    if p_base in ["fpiao", "fpiao2"]:
        if ref_bas == "nao" and hasattr(iao_mod, 'fpiao_effao'):
            C_iao, pmol = iao_mod.fpiao_effao(mol, coeffs, x=local_w, mode='nao', pol_basis='ano', heavy_only=local_heavy_only, mf=mf)
        else:
            C_iao, pmol = iao_mod.fpiao(mol, coeffs, x=local_w, source_basis=ref_bas, pol_basis='ano', heavy_only=local_heavy_only)
    elif p_base == "peiao":
        actual_mode = 'nao' if ref_bas in ['minao', 'valence'] else ref_bas
        C_iao, pmol = iao_mod.peiao(mol, coeffs, mode=actual_mode, heavy_only=local_heavy_only, mf=mf, x=local_w)
    elif p_base in ["iao", "iao2"]:
        if ref_bas == "nao":
            C_iao, pmol = iao_mod.effao(mol, coeffs, mode='nao', polarized=False, heavy_only=local_heavy_only, mf=mf)
        else:
            C_iao, pmol = iao_mod.iao(mol, coeffs, source_basis=ref_bas, heavy_only=local_heavy_only)
    elif p_base in ["iao-autosad", "iao-autosad2"]:
        C_iao, pmol = iao_mod.autosad(mol, coeffs, polarized=False, heavy_only=local_heavy_only, mf=mf, source_basis=ref_bas)
    elif p_base in ("iao-prenao", "iao-prenao-ow"):
        C_iao, pmol = iao_mod.effao(mol, coeffs, mode=p_base[4:], polarized=False, heavy_only=local_heavy_only, mf=mf)
    elif p_base.startswith("iao-effao"):
        mode = p_base.replace("iao-effao-", "").replace("iao-effao", "net")
        if mode == "symmetric": mode = "sym"
        C_iao, pmol = iao_mod.effao(mol, coeffs, mode=mode, polarized=False, heavy_only=local_heavy_only, mf=mf)
    elif p_base == "wiao":
        C_iao, pmol = iao_mod.wiao(mol, coeffs, heavy_only=local_heavy_only)
    elif p_base == "iao-pyscf":
        from pyscf.lo import iao as pyscf_iao
        from pyscf.lo import orth
        pmol = reference_mol(mol)
        C_iao_nonorth = pyscf_iao.iao(mol, coeffs)
        C_iao = orth.vec_lowdin(C_iao_nonorth, S)
    else:
        raise NameError(f"Unknown IAO type: {p_base}")

    U = np.dot(S, C_iao)
    eta = build_eta(pmol)
    proj_c = c_full if c_full is not None else coeffs
    return [proj_c.T @ U @ eta[i] @ U.T @ proj_c for i in range(len(eta))]

def build_connec_rest(Smo, thres=0.25):
    natoms = len(Smo)
    connec_dict = {i: [] for i in range(1, natoms + 1)}

    for i in range(1, natoms):
        for j in range(i + 1, natoms + 1):
            if 2 * find_di(Smo, i, j) >= thres:
                connec_dict[i].append(j)
                connec_dict[j].append(i)
    return filter_connec({k: v for k, v in connec_dict.items() if v})

def build_connec_unrest(Smo, thres=0.25):
    natoms = len(Smo[0])
    connec_dict = {i: [] for i in range(1, natoms + 1)}

    for i in range(1, natoms):
        for j in range(i + 1, natoms + 1):
            di_alpha = find_di(Smo[0], i, j)
            di_beta = find_di(Smo[1], i, j)
            di = di_alpha + di_beta
            if di >= thres:
                connec_dict[i].append(j)
                connec_dict[j].append(i)
    return filter_connec({k: v for k, v in connec_dict.items() if v})

def build_connec_no(Smo, thres=0.25):
    natoms = len(Smo[0])
    connec_dict = {i: [] for i in range(1, natoms + 1)}

    for i in range(1, natoms):
        for j in range(i + 1, natoms + 1):
            if find_di_no(Smo, i, j) >= thres:
                connec_dict[i].append(j)
                connec_dict[j].append(i)
    return filter_connec({k: v for k, v in connec_dict.items() if v})

def find_rings(connec, minlen=6, maxlen=6, exclude=None):
    exclude = set(exclude) if exclude else set()
    def dfs(connec, minlen, maxlen, start):
        if start in exclude:
            return

        stack = [(start, [start])]
        while stack:
            (v, path) = stack.pop()
            if len(path) > maxlen:
                continue
            if len(path) >= minlen and start in connec[path[-1]] and path[1] < path[-1] and path[0] == start:
                yield path
            for next in connec.get(v, []):
                if next not in path and next not in exclude:
                    stack.append((next, path.copy() + [next]))

    def unique(path, all):
        for shift in range(len(path)):
            rot = np.roll(path.copy(), shift).tolist()
            if rot in all or rot[::-1] in all:
                return False
        return True

    all_paths = []
    # Branching atoms first; in a bare monocycle every atom has two neighbours
    starts = find_middle_nodes(connec) or [k for k, v in connec.items() if len(v) >= 2]
    for start in starts:
        for path in dfs(connec, minlen, maxlen, start):
            if unique(path, all_paths):
                all_paths.append(path)
    return all_paths

def filter_connec(connec):
    if len(connec) < 2: # With two elements we can not filter
        return connec
    filtered_connec = {}
    for key, values in connec.items():
        if len(values) > 1:
            filtered_vals = [v for v in values if len(connec[v]) > 1]
            if filtered_vals:
                filtered_connec[key] = filtered_vals
    return filtered_connec

def is_fused(arr, connec):
    for i in range(len(arr) - 1):
        if len([x for x in connec[arr[i]] if x in arr]) >= 3:
            return True
    return False

def find_middle_nodes(connec2):
    return [key for key, vals in connec2.items() if len(vals) > 2]


def permute_aos_rows(mat, mole2):
    """
    Reorders FCHK AO rows to match PySCF's internal layout AND applies
    normalization scaling for Cartesian basis sets.
    """
    mol = mole2.pyscf_mol
    is_cart = bool(getattr(mol, 'cart', False))

    # Scalings for Cartesian basis functions
    pi = np.pi
    p1 = 2.0 * np.sqrt(pi / 15.0)
    p2 = 2.0 * np.sqrt(pi / 5.0)
    p3 = 2.0 * np.sqrt(pi / 7.0)
    p4 = 2.0 * np.sqrt(pi / 35.0)
    p5 = 2.0 * np.sqrt(pi / 105.0)
    p6 = (2.0 / 3.0) * np.sqrt(pi)
    p7 = (2.0 / 3.0) * np.sqrt(pi / 7.0)
    p8 = (2.0 / 3.0) * np.sqrt(pi / 35.0)
    p9 = 2.0 * np.sqrt(pi / 11.0)
    p10 = (2.0 / 3.0) * np.sqrt(pi / 11.0)
    p11 = 2.0 * np.sqrt(pi / 231.0)
    p12 = (2.0 / 3.0) * np.sqrt(pi / 77.0)
    p13 = 2.0 * np.sqrt(pi / 1155.0)

    SDIAG = {
        # 6D: XX, XY, XZ, YY, YZ, ZZ
        2: [p2, p1, p1, p2, p1, p2],

        # 10F: XXX, XXY, XXZ, XYY, XYZ, XZZ, YYY, YYZ, YZZ, ZZZ
        3: [p3, p4, p4, p4, p5, p4, p3, p4, p4, p3],

        # 15G: XXXX ... ZZZZ
        4: [p6, p7, p7, p5, p8, p5, p7, p8, p8, p7, p6, p7, p5, p7, p6],

        # 21H
        5: [p9, p10, p10, p11, p12, p11, p11, p13, p13, p11, p10, p12,
            p13, p12, p10, p9, p10, p11, p11, p10, p9]
    }

    # Mapping from FCHK to PySCF ordering
    MAPS = {
        # Cartesian
        2: [0, 3, 4, 1, 5, 2],
        3: [0, 4, 5, 3, 9, 6, 1, 8, 7, 2],
        4: [0, 4, 5, 3, 14, 6, 11, 13, 12, 9, 1, 8, 7, 10, 2],
        5: [0, 5, 6, 4, 20, 7, 15, 19, 18, 11, 10, 14, 13, 17, 16, 1, 9, 8, 12, 11, 2],
        6: [0, 6, 7, 5, 27, 8, 19, 26, 25, 13, 15, 22, 21, 24, 23, 10, 18, 17, 20, 19, 16, 1, 10, 9, 14, 13, 11, 2],

        # Spherical
        -2: [4, 2, 0, 1, 3],
        -3: [6, 4, 2, 0, 1, 3, 5],
        -4: [8, 6, 4, 2, 0, 1, 3, 5, 7],
        -5: [10, 8, 6, 4, 2, 0, 1, 3, 5, 7, 9],
        -6: [12, 10, 8, 6, 4, 2, 0, 1, 3, 5, 7, 9, 11]
    }

    atom_map = np.asarray(mole2.fchk_basis_arrays['iatsh']) - 1
    shell_types = np.asarray(mole2.fchk_basis_arrays['mssh'])

    registry = {}
    cursor = 0
    for iat, st in zip(atom_map, shell_types):
        if st == -1:
            subs = [(0, 1), (1, 3)]
        elif st >= 0:
            subs = [(st, (st + 1) * (st + 2) // 2 if st > 1 else (3 if st == 1 else 1))]
        else:
            l = abs(st)
            subs = [(l, 2 * l + 1)]

        for l, n in subs:
            key = (iat, l)
            if key not in registry: registry[key] = []
            registry[key].append({'start': cursor, 'count': n})
            cursor += n

    idx_list = []
    scale_list = []  # Stores 1.0 or 1.0/Sdiag for every AO
    usage = {}

    for b in range(mol.nbas):
        iat, l = int(mol.bas_atom(b)), int(mol.bas_angular(b))
        key = (iat, l)
        count = usage.get(key, 0)
        target = registry[key][count]
        usage[key] = count + 1

        if l <= 1:
            # S and P: Identity map, Scale = 1.0
            indices = [target['start'] + i for i in range(target['count'])]
            scales = [1.0] * target['count']
        else:
            # High-L
            lookup = l if is_cart else -l
            order = MAPS.get(lookup, list(range(target['count'])))
            indices = [target['start'] + i for i in order]

            # Apply Mokit Scaling if Cartesian and we have constants for it
            if is_cart and l in SDIAG:
                # Mokit: coeff = coeff / Sdiag
                # We implement multiplication by (1.0 / Sdiag)
                scales = [1.0 / s for s in SDIAG[l]]
            else:
                scales = [1.0] * target['count']

        idx_list.extend(indices)
        scale_list.extend(scales)

    p = np.array(idx_list)
    s = np.array(scale_list)

    if mat.ndim == 2:
        if mat.shape[0] == len(p):  # (NAO, NMO) - Permute rows
            return mat[p] * s[:, None]
        else:  # (NMO, NAO) - Permute cols
            return mat[:, p] * s[None, :]

    if mat.ndim == 3:  # (Spin, NAO, NMO) or similar
        if mat.shape[1] == len(p):
            return mat[:, p, :] * s[None, :, None]
        else:
            return mat[:, :, p] * s[None, None, :]

    return mat
