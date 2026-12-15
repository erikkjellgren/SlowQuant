import numba as nb
import numpy as np

from slowquant.unitary_coupled_cluster.ci_spaces import CI_Info
from slowquant.unitary_coupled_cluster.spin_factorized_algebra import (
    get_spin_arena,
    get_spin_sub_string_slice,
)


@nb.jit(nopython=True)
def RDM1(p: int, q: int, num_inactive_orbs: int, num_active_orbs: int, rdm1: np.ndarray) -> float:
    r"""Get full space one-electron reduced density matrix element.

    The only non-zero elements are:

    .. math::
        \Gamma^{[1]}_{pq} = \left\{\begin{array}{ll}
                            2\delta_{ij} & pq = ij\\
                            \left<0\left|\hat{E}_{vw}\right|0\right> & pq = vw\\
                            0 & \text{otherwise} \\
                            \end{array} \right.

    and the symmetry :math:`\Gamma^{[1]}_{pq}=\Gamma^{[1]}_{qp}`.

    #. 10.48550/arXiv.2404.16586, Eq. 51 and S1 (v1)

    Args:
        p: Spatial orbital index.
        q: Spatial orbital index.
        num_inactive_orbs: Number of spatial inactive orbitals.
        num_active_orbs: Number of spatial active orbitals.
        rdm1: Active part of 1-RDM.

    Returns:
        One-electron reduced density matrix element.
    """
    virt_start = num_inactive_orbs + num_active_orbs
    if p >= virt_start or q >= virt_start:
        # Zero if any virtual index
        return 0
    elif p >= num_inactive_orbs and q >= num_inactive_orbs:
        # All active index
        return rdm1[p - num_inactive_orbs, q - num_inactive_orbs]
    elif p < num_inactive_orbs and q < num_inactive_orbs:
        # All inactive index
        if p == q:
            return 2
        return 0
    # One inactive and one active index
    return 0


@nb.jit(nopython=True)
def RDM2(
    p: int,
    q: int,
    r: int,
    s: int,
    num_inactive_orbs: int,
    num_active_orbs: int,
    rdm1: np.ndarray,
    rdm2: np.ndarray,
) -> float:
    r"""Get full space two-electron reduced density matrix element.

    .. math::
        \Gamma^{[2]}_{pqrs} = \left\{\begin{array}{ll}
                              4\delta_{ij}\delta_{kl} - 2\delta_{jk}\delta_{il} & pqrs = ijkl\\
                              2\delta_{ij} \Gamma^{[1]}_{vw} & pqrs = vwij\\
                              - \delta_{ij}\Gamma^{[1]}_{vw} & pqrs = ivwj\\
                              \left<0\left|\hat{e}_{vwxy}\right|0\right> & pqrs = vwxy\\
                              0 & \text{otherwise} \\
                              \end{array} \right.

    and the symmetry :math:`\Gamma^{[2]}_{pqrs}=\Gamma^{[2]}_{rspq}=\Gamma^{[2]}_{qpsr}=\Gamma^{[2]}_{srqp}`.

    #. 10.48550/arXiv.2404.16586, Eq. 52 and S2 (v1)

    Args:
        p: Spatial orbital index.
        q: Spatial orbital index.
        r: Spatial orbital index.
        s: Spatial orbital index.
        num_inactive_orbs: Number of spatial inactive orbitals.
        num_active_orbs: Number of spatial active orbitals.
        rdm1: Active part of 1-RDM.
        rdm2: Active part of 2-RDM.

    Returns:
        Two-electron reduced density matrix element.
    """
    virt_start = num_inactive_orbs + num_active_orbs
    if p >= virt_start or q >= virt_start or r >= virt_start or s >= virt_start:
        # Zero if any virtual index
        return 0
    elif (
        p >= num_inactive_orbs
        and q >= num_inactive_orbs
        and r >= num_inactive_orbs
        and s >= num_inactive_orbs
    ):
        return rdm2[
            p - num_inactive_orbs,
            q - num_inactive_orbs,
            r - num_inactive_orbs,
            s - num_inactive_orbs,
        ]
    elif (
        p < num_inactive_orbs and q >= num_inactive_orbs and r >= num_inactive_orbs and s < num_inactive_orbs
    ):
        # iuvj type index
        if p == s:
            return -rdm1[q - num_inactive_orbs, r - num_inactive_orbs]
        return 0
    elif (
        p >= num_inactive_orbs and q < num_inactive_orbs and r < num_inactive_orbs and s >= num_inactive_orbs
    ):
        # uijv type index
        if q == r:
            return -rdm1[p - num_inactive_orbs, s - num_inactive_orbs]
        return 0
    elif (
        p >= num_inactive_orbs and q >= num_inactive_orbs and r < num_inactive_orbs and s < num_inactive_orbs
    ):
        # uvij type index
        if r == s:
            return 2 * rdm1[p - num_inactive_orbs, q - num_inactive_orbs]
        return 0
    elif (
        p < num_inactive_orbs and q < num_inactive_orbs and r >= num_inactive_orbs and s >= num_inactive_orbs
    ):
        # ijuv type index
        if p == q:
            return 2 * rdm1[r - num_inactive_orbs, s - num_inactive_orbs]
        return 0
    elif p < num_inactive_orbs and q < num_inactive_orbs and r < num_inactive_orbs and s < num_inactive_orbs:
        # All inactive index
        val = 0
        if p == q and r == s:
            val += 4
        if q == r and p == s:
            val -= 2
        return val
    # Everything else
    return 0


def build_single_excitation_layout(
    ci_info: CI_Info,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Lay out the one-electron excitations of each spin over the string spaces.

    Everything here concerns the singlet excitation operator

    .. math::
        \hat{E}_{pq} = \hat{E}^\alpha_{pq} + \hat{E}^\beta_{pq}
                     = \hat{a}^\dagger_{p\alpha}\hat{a}_{q\alpha}
                     + \hat{a}^\dagger_{p\beta}\hat{a}_{q\beta}

    acting on the string spaces. Over a spin product each half is a signed one-to-one map of the
    strings of its own spin, so the whole set of :math:`N^2` operators is described by two
    string excitation lists and nothing that grows with the number of determinants. They are
    taken from the shared per-spin arenas, so an operator applied earlier over the same CI space
    has already paid for them, see spin_factorized_algebra.get_spin_sub_string_slice.

    The density matrices are accumulated one output alpha string at a time, so the alpha
    excitations are grouped by the string they produce and padded to a common width with a zero
    phase, which contributes nothing. The beta excitations leave the alpha string alone and so
    act within a row, and are grouped by orbital pair instead.

    #. 10.1016/0009-2614(84)85513-X (string excitation lists)
    #. 10.1063/1.455063 (the same alpha and beta split as the sigma vector)

    Args:
        ci_info: Information about the CI space.

    Returns:
        Alpha orbital pair, source string and phase per target string, then the beta offsets,
        sources, targets and phases per orbital pair.
    """
    num_active_orbs = ci_info.num_active_orbs
    num_alpha_strings = ci_info.num_alpha_strings
    pair_of_entry = []
    entry_index = []
    beta_offsets = np.zeros(num_active_orbs**2 + 1, dtype=np.int64)
    beta_entries = []
    for p in range(num_active_orbs):
        for q in range(num_active_orbs):
            pair = p * num_active_orbs + q
            sub_string = ((p,), (q,))
            lo, hi = get_spin_sub_string_slice(ci_info, sub_string, True)
            pair_of_entry.append(np.full(hi - lo, pair, dtype=np.int64))
            entry_index.append(np.arange(lo, hi, dtype=np.int64))
            lo, hi = get_spin_sub_string_slice(ci_info, sub_string, False)
            beta_entries.append(np.arange(lo, hi, dtype=np.int64))
            beta_offsets[pair + 1] = beta_offsets[pair] + (hi - lo)
    # The arenas grow as sub-strings are requested, so they are read once all of them exist.
    alpha_src_arena, alpha_dst_arena, alpha_sign_arena = get_spin_arena(ci_info, True)
    beta_src_arena, beta_dst_arena, beta_sign_arena = get_spin_arena(ci_info, False)
    # Alpha excitations are needed by the string they produce, so they are sorted on the target.
    owner = np.concatenate(pair_of_entry)
    entries = np.concatenate(entry_index)
    target = alpha_dst_arena[entries]
    order = np.argsort(target, kind="stable")
    target = target[order]
    counts = np.bincount(target, minlength=num_alpha_strings)
    width = int(counts.max()) if len(counts) > 0 else 0
    group_start = np.zeros(num_alpha_strings + 1, dtype=np.int64)
    group_start[1:] = np.cumsum(counts)
    slot = np.arange(len(target), dtype=np.int64) - np.repeat(group_start[:-1], counts)
    alpha_pair = np.zeros((num_alpha_strings, max(width, 1)), dtype=np.int64)
    alpha_source = np.zeros((num_alpha_strings, max(width, 1)), dtype=np.int64)
    alpha_sign = np.zeros((num_alpha_strings, max(width, 1)))
    alpha_pair[target, slot] = owner[order]
    alpha_source[target, slot] = alpha_src_arena[entries][order]
    alpha_sign[target, slot] = alpha_sign_arena[entries][order]

    beta_index = np.concatenate(beta_entries)
    return (
        alpha_pair,
        alpha_source,
        alpha_sign,
        beta_offsets,
        beta_src_arena[beta_index],
        beta_dst_arena[beta_index],
        beta_sign_arena[beta_index],
    )


@nb.jit(nopython=True)
def accumulate_rdm12(
    state_matrix: np.ndarray,
    weight: float,
    alpha_pair: np.ndarray,
    alpha_source: np.ndarray,
    alpha_sign: np.ndarray,
    beta_offsets: np.ndarray,
    beta_src: np.ndarray,
    beta_dst: np.ndarray,
    beta_sign: np.ndarray,
    rdm1: np.ndarray,
    gram: np.ndarray,
) -> None:
    r"""Add one state's contribution to the density matrices, one alpha string at a time.

    The singlet excitation operator is self-adjoint under exchange of its indices,
    :math:`\hat{E}_{pq}^\dagger = \hat{E}_{qp}`, so every two-electron element is an inner
    product of two states that have each had one such operator applied,

    .. math::
        \left<0\left|\hat{E}_{pq}\hat{E}_{rs}\right|0\right>
        = \left<\hat{E}_{qp}0\right.\left|\hat{E}_{rs}0\right>

    Writing :math:`\left|pq\right> = \hat{E}_{pq}\left|0\right>`, the whole two-electron density
    matrix is therefore the Gram matrix of the :math:`N^2` singly excited states, and the
    one-electron one is their overlap with the state itself,

    .. math::
        G_{\left(pq\right)\left(rs\right)}
            = \left<pq\right.\left|rs\right>
            = \left<0\left|\hat{E}_{qp}\hat{E}_{rs}\right|0\right>,\qquad
        \left<pq\right.\left|0\right> = \Gamma^{[1]}_{qp} = \Gamma^{[1]}_{pq}

    the last because the state is real, which makes :math:`\Gamma^{[1]}` symmetric. Note the
    swapped first pair of indices in :math:`G`, which build_rdm12 undoes.

    Holding all :math:`N^2` of those states at once costs :math:`N^2` times the CI vector, which
    is where this used to run out of memory. The inner product runs over determinants though, so
    it splits over the output alpha string,

    .. math::
        \left<pq\right.\left|rs\right> = \sum_{I_\alpha}\sum_{I_\beta}
            \left(pq\right)_{I_\alpha I_\beta}\left(rs\right)_{I_\alpha I_\beta}

    and for a single :math:`I_\alpha` it is enough to hold the excited states restricted to that
    row, an :math:`N^2` by :math:`N_\beta` buffer rather than :math:`N^2` by the whole
    expansion. The alpha excitations gather the rows that feed this one, the beta excitations act
    inside it, and the two inner products are then a matrix product each.

    #. 10.1063/1.455063 (the same alpha and beta split as the sigma vector)

    Args:
        state_matrix: State, as a matrix over the alpha and beta string spaces.
        weight: Weight of this state in the average.
        alpha_pair: Orbital pair of each alpha excitation into a target string.
        alpha_source: Alpha string each excitation into a target string comes from.
        alpha_sign: Phase of each alpha excitation into a target string.
        beta_offsets: Start of each orbital pair's beta excitations.
        beta_src: Beta string indices a beta excitation maps from.
        beta_dst: Beta string indices a beta excitation maps to.
        beta_sign: Phase of each beta excitation.
        rdm1: One-electron density matrix, flattened over orbital pairs, accumulated into.
        gram: Inner products over orbital pairs, accumulated into.
    """
    num_alpha_strings, width = alpha_pair.shape
    num_pairs = len(beta_offsets) - 1
    num_beta_strings = state_matrix.shape[1]
    excited = np.zeros((num_pairs, num_beta_strings))
    for dst_alpha in range(num_alpha_strings):
        excited[:, :] = 0.0
        for slot in range(width):
            sign = alpha_sign[dst_alpha, slot]
            if sign == 0.0:
                continue
            pair = alpha_pair[dst_alpha, slot]
            source = alpha_source[dst_alpha, slot]
            for i in range(num_beta_strings):
                excited[pair, i] += sign * state_matrix[source, i]
        for pair in range(num_pairs):
            for k in range(beta_offsets[pair], beta_offsets[pair + 1]):
                excited[pair, beta_dst[k]] += beta_sign[k] * state_matrix[dst_alpha, beta_src[k]]
        gram += weight * np.dot(excited, excited.T)
        rdm1 += weight * np.dot(excited, state_matrix[dst_alpha])


def build_rdm12(ci_coeffs: np.ndarray, ci_info: CI_Info) -> tuple[np.ndarray, np.ndarray]:
    r"""Calculate both reduced density matrices from the CI expansion.

    These are the active space density matrices an orbital optimization needs,

    .. math::
        \Gamma^{[1]}_{pq} = \left<0\left|\hat{E}_{pq}\right|0\right>,\qquad
        \Gamma^{[2]}_{pqrs} = \left<0\left|\hat{E}_{pq}\hat{E}_{rs}\right|0\right>
                              - \delta_{qr}\Gamma^{[1]}_{ps}

    The two-electron element comes out of accumulate_rdm12 as a Gram matrix over orbital pairs,

    .. math::
        G_{\left(pq\right)\left(rs\right)}
            = \left<\hat{E}_{pq}0\right.\left|\hat{E}_{rs}0\right>
            = \left<0\left|\hat{E}_{qp}\hat{E}_{rs}\right|0\right>
            \quad\Rightarrow\quad
        \left<0\left|\hat{E}_{pq}\hat{E}_{rs}\right|0\right> = G_{\left(qp\right)\left(rs\right)}

    so the first two indices are swapped when it is reshaped and the
    :math:`\delta_{qr}\Gamma^{[1]}_{ps}` term is then subtracted.

    Several states are averaged over with equal weight, matching expectation_value_SA. They are
    processed one at a time, so the memory needed grows with neither the number of states nor
    the size of the expansion, see accumulate_rdm12.

    #. 10.48550/arXiv.2404.16586, Eq. 47 and 48 (v1)

    Args:
        ci_coeffs: State, or one state per row for a state-averaged wave function.
        ci_info: Information about the CI space.

    Returns:
        One- and two-electron reduced density matrices.
    """
    num_active_orbs = ci_info.num_active_orbs
    num_alpha_strings = ci_info.num_alpha_strings
    num_beta_strings = ci_info.num_beta_strings
    states = np.atleast_2d(ci_coeffs)
    weight = 1.0 / len(states)
    layout = build_single_excitation_layout(ci_info)
    rdm1 = np.zeros(num_active_orbs**2)
    gram = np.zeros((num_active_orbs**2, num_active_orbs**2))
    for state in states:
        state_matrix = np.ascontiguousarray(state).reshape(num_alpha_strings, num_beta_strings)
        accumulate_rdm12(state_matrix, weight, *layout, rdm1, gram)
    rdm1 = rdm1.reshape(num_active_orbs, num_active_orbs)
    # gram is indexed by the two orbital pairs, and <0|E_pq E_rs|0> is the entry for (q,p), (r,s).
    rdm2 = gram.reshape((num_active_orbs,) * 4).transpose(1, 0, 2, 3).copy()
    for q in range(num_active_orbs):
        rdm2[:, q, q, :] -= rdm1
    return rdm1, rdm2


@nb.jit(nopython=True)
def get_electronic_energy(
    h_int: np.ndarray,
    g_int: np.ndarray,
    num_inactive_orbs: int,
    num_active_orbs: int,
    rdm1: np.ndarray,
    rdm2: np.ndarray,
) -> float:
    r"""Calculate electronic energy.

    .. math::
        E = \sum_{pq}h_{pq}\Gamma^{[1]}_{pq} + \frac{1}{2}\sum_{pqrs}g_{pqrs}\Gamma^{[2]}_{pqrs}

    Args:
        h_int: One-electron integrals in MO.
        g_int: Two-electron integrals in MO.
        num_inactive_orbs: Number of inactive orbitals.
        num_active_orbs: Number of active orbitals.
        rdm1: Active part of 1-RDM.
        rdm2: Active part of 2-RDM.

    Returns:
        Electronic energy.
    """
    energy = 0
    for p in range(num_inactive_orbs + num_active_orbs):
        for q in range(num_inactive_orbs + num_active_orbs):
            energy += h_int[p, q] * RDM1(p, q, num_inactive_orbs, num_active_orbs, rdm1)
    for p in range(num_inactive_orbs + num_active_orbs):
        for q in range(num_inactive_orbs + num_active_orbs):
            for r in range(num_inactive_orbs + num_active_orbs):
                for s in range(num_inactive_orbs + num_active_orbs):
                    energy += (
                        1
                        / 2
                        * g_int[p, q, r, s]
                        * RDM2(p, q, r, s, num_inactive_orbs, num_active_orbs, rdm1, rdm2)
                    )
    return energy


@nb.jit(nopython=True)
def get_orbital_gradient(
    h_int: np.ndarray,
    g_int: np.ndarray,
    kappa_idx: np.ndarray,
    num_inactive_orbs: int,
    num_active_orbs: int,
    rdm1: np.ndarray,
    rdm2: np.ndarray,
) -> np.ndarray:
    r"""Calculate the orbital gradient.

    .. math::
        g_{pq}^{\hat{\kappa}} = \left<0\left|\left[\hat{\kappa}_{pq},\hat{H}\right]\right|0\right>

    With :math:`\hat{\kappa}_{mn} = \hat{E}_{mn} - \hat{E}_{nm}` the working equation is,

    .. math::
        \begin{align}
        g_{mn}^{\hat{\kappa}} &= 2\sum_p\left(h_{np}\Gamma^{[1]}_{mp} - h_{pm}\Gamma^{[1]}_{pn}\right)\\
        &\quad + \sum_{pqr}\left(g_{npqr}\Gamma^{[2]}_{mpqr} - g_{pmqr}\Gamma^{[2]}_{pnqr}
                 - g_{mpqr}\Gamma^{[2]}_{npqr} + g_{pnqr}\Gamma^{[2]}_{pmqr}\right)
        \end{align}

    #. 10.48550/arXiv.2404.16586, Eq. S5 and S6 (v1)

    Args:
        h_int: One-electron integrals in MO in Hamiltonian.
        g_int: Two-electron integrals in MO in Hamiltonian.
        kappa_idx: Orbital parameter indices in spatial basis.
        num_inactive_orbs: Number of inactive orbitals in spatial basis.
        num_active_orbs: Number of active orbitals in spatial basis.
        rdm1: Active part of 1-RDM.
        rdm2: Active part of 2-RDM.

    Returns:
        Orbital gradient.
    """
    gradient = np.zeros(len(kappa_idx))
    for idx, (m, n) in enumerate(kappa_idx):
        # 1e contribution
        for p in range(num_inactive_orbs + num_active_orbs):
            gradient[idx] += 2 * h_int[n, p] * RDM1(m, p, num_inactive_orbs, num_active_orbs, rdm1)
            gradient[idx] -= 2 * h_int[p, m] * RDM1(p, n, num_inactive_orbs, num_active_orbs, rdm1)
        # 2e contribution
        for p in range(num_inactive_orbs + num_active_orbs):
            for q in range(num_inactive_orbs + num_active_orbs):
                for r in range(num_inactive_orbs + num_active_orbs):
                    gradient[idx] += g_int[n, p, q, r] * RDM2(
                        m, p, q, r, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
                    gradient[idx] -= g_int[p, m, q, r] * RDM2(
                        p, n, q, r, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
                    gradient[idx] -= g_int[m, p, q, r] * RDM2(
                        n, p, q, r, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
                    gradient[idx] += g_int[p, n, q, r] * RDM2(
                        p, m, q, r, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
    return gradient


@nb.jit(nopython=True)
def get_orbital_gradient_response(
    h_int: np.ndarray,
    g_int: np.ndarray,
    kappa_idx: np.ndarray,
    num_inactive_orbs: int,
    num_active_orbs: int,
    rdm1: np.ndarray,
    rdm2: np.ndarray,
) -> np.ndarray:
    r"""Calculate the response orbital parameter gradient.

    .. math::
        g_{pq}^{\hat{q}} = \left<0\left|\left[\hat{q}_{pq},\hat{H}\right]\right|0\right>

    With :math:`\hat{q}_{mn} = \frac{1}{\sqrt{2}}\hat{E}_{mn}` the working equation is,

    .. math::
        \begin{align}
        g_{mn}^{\hat{q}} &= \frac{1}{\sqrt{2}}\sum_p\left(h_{np}\Gamma^{[1]}_{mp} - h_{pm}\Gamma^{[1]}_{pn}\right)\\
        &\quad + \frac{1}{2\sqrt{2}}\sum_{pqr}\left(g_{npqr}\Gamma^{[2]}_{mpqr} - g_{pmqr}\Gamma^{[2]}_{pnqr}
                 - g_{mpqr}\Gamma^{[2]}_{npqr} + g_{pnqr}\Gamma^{[2]}_{pmqr}\right)
        \end{align}

    The first half of the gradient is :math:`g_{mn}^{\hat{q}}`, and the second half is :math:`g_{nm}^{\hat{q}}`.

    #. 10.48550/arXiv.2404.16586, Eq. S5 and S6 (v1)

    Args:
        h_int: One-electron integrals in MO in Hamiltonian.
        g_int: Two-electron integrals in MO in Hamiltonian.
        kappa_idx: Orbital parameter indices in spatial basis.
        num_inactive_orbs: Number of inactive orbitals in spatial basis.
        num_active_orbs: Number of active orbitals in spatial basis.
        rdm1: Active part of 1-RDM.
        rdm2: Active part of 2-RDM.

    Returns:
        Orbital response parameter gradient.
    """
    gradient = np.zeros(2 * len(kappa_idx))
    for idx, (m, n) in enumerate(kappa_idx):
        # 1e contribution
        for p in range(num_inactive_orbs + num_active_orbs):
            gradient[idx] += h_int[n, p] * RDM1(m, p, num_inactive_orbs, num_active_orbs, rdm1)
            gradient[idx] -= h_int[p, m] * RDM1(p, n, num_inactive_orbs, num_active_orbs, rdm1)
        # 2e contribution
        for p in range(num_inactive_orbs + num_active_orbs):
            for q in range(num_inactive_orbs + num_active_orbs):
                for r in range(num_inactive_orbs + num_active_orbs):
                    gradient[idx] += (
                        1
                        / 2
                        * g_int[n, p, q, r]
                        * RDM2(m, p, q, r, num_inactive_orbs, num_active_orbs, rdm1, rdm2)
                    )
                    gradient[idx] -= (
                        1
                        / 2
                        * g_int[p, m, q, r]
                        * RDM2(p, n, q, r, num_inactive_orbs, num_active_orbs, rdm1, rdm2)
                    )
                    gradient[idx] -= (
                        1
                        / 2
                        * g_int[m, p, q, r]
                        * RDM2(n, p, q, r, num_inactive_orbs, num_active_orbs, rdm1, rdm2)
                    )
                    gradient[idx] += (
                        1
                        / 2
                        * g_int[p, n, q, r]
                        * RDM2(p, m, q, r, num_inactive_orbs, num_active_orbs, rdm1, rdm2)
                    )
    shift = len(kappa_idx)
    for idx, (n, m) in enumerate(kappa_idx):
        # 1e contribution
        for p in range(num_inactive_orbs + num_active_orbs):
            gradient[idx + shift] += h_int[n, p] * RDM1(m, p, num_inactive_orbs, num_active_orbs, rdm1)
            gradient[idx + shift] -= h_int[p, m] * RDM1(p, n, num_inactive_orbs, num_active_orbs, rdm1)
        # 2e contribution
        for p in range(num_inactive_orbs + num_active_orbs):
            for q in range(num_inactive_orbs + num_active_orbs):
                for r in range(num_inactive_orbs + num_active_orbs):
                    gradient[idx + shift] += (
                        1
                        / 2
                        * g_int[n, p, q, r]
                        * RDM2(m, p, q, r, num_inactive_orbs, num_active_orbs, rdm1, rdm2)
                    )
                    gradient[idx + shift] -= (
                        1
                        / 2
                        * g_int[p, m, q, r]
                        * RDM2(p, n, q, r, num_inactive_orbs, num_active_orbs, rdm1, rdm2)
                    )
                    gradient[idx + shift] -= (
                        1
                        / 2
                        * g_int[m, p, q, r]
                        * RDM2(n, p, q, r, num_inactive_orbs, num_active_orbs, rdm1, rdm2)
                    )
                    gradient[idx + shift] += (
                        1
                        / 2
                        * g_int[p, n, q, r]
                        * RDM2(p, m, q, r, num_inactive_orbs, num_active_orbs, rdm1, rdm2)
                    )
    return 2 ** (-1 / 2) * gradient


@nb.jit(nopython=True)
def get_orbital_response_metric_sigma(
    kappa_idx: np.ndarray,
    num_inactive_orbs: int,
    num_active_orbs: int,
    rdm1: np.ndarray,
) -> np.ndarray:
    r"""Calculate the Sigma matrix orbital-orbital block.

    .. math::
        \begin{align}
        \Sigma_{nm,pq}^{\hat{q},\hat{q}} &= \left<0\left|\left[\hat{q}_{nm}^\dagger,\hat{q}_{pq}\right]\right|0\right>\\
        &= \frac{1}{2}\left(\delta_{mq}\Gamma^{[1]}_{pn} - \delta_{pn}\Gamma^{[1]}_{mq}\right)
        \end{align}

    With :math:`\hat{q}_{pq} = \frac{1}{\sqrt{2}}\hat{E}_{qp}`.

    #. 10.48550/arXiv.2404.16586, Eq. S26 (v1)

    Args:
        kappa_idx: Orbital parameter indices in spatial basis.
        num_inactive_orbs: Number of inactive orbitals in spatial basis.
        num_active_orbs: Number of active orbitals in spatial basis.
        rdm1: Active part of 1-RDM.

    Returns:
        Sigma matrix orbital-orbital block.
    """
    sigma = np.zeros((len(kappa_idx), len(kappa_idx)))
    for idx1, (n, m) in enumerate(kappa_idx):
        for idx2, (p, q) in enumerate(kappa_idx):
            if p == n:
                sigma[idx1, idx2] += RDM1(m, q, num_inactive_orbs, num_active_orbs, rdm1)
            if m == q:
                sigma[idx1, idx2] -= RDM1(p, n, num_inactive_orbs, num_active_orbs, rdm1)
    return -1 / 2 * sigma


@nb.jit(nopython=True)
def get_orbital_response_vector_norm(
    kappa_idx: np.ndarray,
    num_inactive_orbs: int,
    num_active_orbs: int,
    rdm1: np.ndarray,
    response_vectors: np.ndarray,
    state_number: int,
    number_excitations: int,
) -> float:
    r"""Calculate the orbital part of excited state norm.

    .. math::
        \begin{align}
        N_k^{\hat{q}} &= \left<0\left|\left[\hat{O}_k^{\hat{q}},\left(\hat{O}_k^{\hat{q}}\right)^\dagger\right]\right|0\right>\\
        &= \frac{1}{2}\sum_{mn,tu}\left(Z_{mn,k}Z_{tu,k} - Y_{mn,k}Y_{tu,k}\right)
           \left(\delta_{nu}\Gamma^{[1]}_{mt} - \delta_{mt}\Gamma^{[1]}_{nu}\right)
        \end{align}

    With,

    .. math::
        \hat{O}_k^{\hat{q}} = \sum_{mn}\left(Z_{mn,k}\hat{q}_{mn}^\dagger + Y_{mn,k}\hat{q}_{mn}\right),\qquad
        \hat{q}_{mn} = \frac{1}{\sqrt{2}}\hat{E}_{nm}

    #. 10.48550/arXiv.2404.16586, Eq. 33, 34, and, S26 (v1)

    Args:
        kappa_idx: Orbital parameter indices in spatial basis.
        num_inactive_orbs: Number of inactive orbitals in spatial basis.
        num_active_orbs: Number of active orbitals in spatial basis.
        rdm1: Active part of 1-RDM.
        response_vectors: Response vectors.
        state_number: State number counting from zero.
        number_excitations: Total number of excitations.

    Returns:
        Orbital part of excited state norm.
    """
    norm = 0
    for i, (m, n) in enumerate(kappa_idx):
        for j, (t, u) in enumerate(kappa_idx):
            if n == u:
                norm += (
                    response_vectors[i, state_number]
                    * response_vectors[j, state_number]
                    * RDM1(m, t, num_inactive_orbs, num_active_orbs, rdm1)
                )
            if m == t:
                norm -= (
                    response_vectors[i, state_number]
                    * response_vectors[j, state_number]
                    * RDM1(n, u, num_inactive_orbs, num_active_orbs, rdm1)
                )
            if m == t:
                norm += (
                    response_vectors[i + number_excitations, state_number]
                    * response_vectors[j + number_excitations, state_number]
                    * RDM1(n, u, num_inactive_orbs, num_active_orbs, rdm1)
                )
            if n == u:
                norm -= (
                    response_vectors[i + number_excitations, state_number]
                    * response_vectors[j + number_excitations, state_number]
                    * RDM1(m, t, num_inactive_orbs, num_active_orbs, rdm1)
                )
    return 1 / 2 * norm


@nb.jit(nopython=True)
def get_orbital_response_property_gradient(
    x_mo: np.ndarray,
    kappa_idx: np.ndarray,
    num_inactive_orbs: int,
    num_active_orbs: int,
    rdm1: np.ndarray,
    response_vectors: np.ndarray,
    state_number: int,
    number_excitations: int,
) -> float:
    r"""Calculate the orbital part of property gradient.

    .. math::
        \begin{align}
        P_k^{\hat{q}} &= \left<0\left|\left[\hat{X},\hat{O}_k^{\hat{q}}\right]\right|0\right>\\
        &= \frac{1}{\sqrt{2}}\sum_{mn}\sum_p\left(Y_{mn,k} - Z_{mn,k}\right)
           \left(x_{np}\Gamma^{[1]}_{mp} - x_{mp}\Gamma^{[1]}_{np}\right)
        \end{align}

    With,

    .. math::
        \hat{O}_k^{\hat{q}} = \sum_{mn}\left(Z_{mn,k}\hat{q}_{mn}^\dagger + Y_{mn,k}\hat{q}_{mn}\right),\qquad
        \hat{q}_{mn} = \frac{1}{\sqrt{2}}\hat{E}_{nm}

    #. 10.48550/arXiv.2404.16586, Eq. 34, 37, and, S5 (v1)

    Args:
        x_mo: Property integral in MO basis.
        kappa_idx: Orbital parameter indices in spatial basis.
        num_inactive_orbs: Number of inactive orbitals in spatial basis.
        num_active_orbs: Number of active orbitals in spatial basis.
        rdm1: Active part of 1-RDM.
        response_vectors: Response vectors.
        state_number: State number counting from zero.
        number_excitations: Total number of excitations.

    Returns:
        Orbital part of property gradient.
    """
    prop_grad = 0
    for i, (m, n) in enumerate(kappa_idx):
        for p in range(num_inactive_orbs + num_active_orbs):
            prop_grad += (
                (response_vectors[i + number_excitations, state_number] - response_vectors[i, state_number])
                * x_mo[n, p]
                * RDM1(m, p, num_inactive_orbs, num_active_orbs, rdm1)
            )
            prop_grad += (
                (response_vectors[i, state_number] - response_vectors[i + number_excitations, state_number])
                * x_mo[m, p]
                * RDM1(n, p, num_inactive_orbs, num_active_orbs, rdm1)
            )
    return 2 ** (-1 / 2) * prop_grad


@nb.jit(nopython=True)
def get_orbital_response_hessian_block(
    h: np.ndarray,
    g: np.ndarray,
    kappa_idx1: np.ndarray,
    kappa_idx2: np.ndarray,
    num_inactive_orbs: int,
    num_active_orbs: int,
    rdm1: np.ndarray,
    rdm2: np.ndarray,
) -> np.ndarray:
    r"""Calculate Hessian-like orbital-orbital block.

    .. math::
        H^{\hat{q},\hat{q}}_{tu,mn} = \left<0\left|\left[\hat{q}_{tu},\left[\hat{H},\hat{q}_{mn}\right]\right]\right|0\right>

    With :math:`\hat{q}_{mn} = \frac{1}{\sqrt{2}}\hat{E}_{mn}` the working equation is,

    .. math::
        \begin{align}
        H^{\hat{q},\hat{q}}_{tu,mn} &= \frac{1}{2}\left(h_{nt}\Gamma^{[1]}_{mu} + h_{um}\Gamma^{[1]}_{tn}\right)
           - \frac{1}{2}\sum_p\left(\delta_{mu}h_{np}\Gamma^{[1]}_{tp} + \delta_{tn}h_{pm}\Gamma^{[1]}_{pu}\right)\\
        &\quad + \frac{1}{2}\sum_{pq}\left(g_{ntpq}\Gamma^{[2]}_{mupq} - g_{npuq}\Gamma^{[2]}_{mptq} + g_{npqt}\Gamma^{[2]}_{mpqu}\right)\\
        &\quad + \frac{1}{2}\sum_{pq}\left(g_{umpq}\Gamma^{[2]}_{tnpq} + g_{pmuq}\Gamma^{[2]}_{pntq} - g_{pmqt}\Gamma^{[2]}_{pnqu}\right)\\
        &\quad - \frac{1}{2}\sum_{pqr}\left(\delta_{mu}g_{npqr}\Gamma^{[2]}_{tpqr} + \delta_{tn}g_{pmqr}\Gamma^{[2]}_{puqr}\right)
        \end{align}

    #. 10.48550/arXiv.2404.16586, Eq. S10 and S11 (v1)

    Args:
        h: Hamiltonian one-electron integrals in MO basis.
        g: Hamiltonian two-electron integrals in MO basis.
        kappa_idx1: Orbital parameter indices in spatial basis.
        kappa_idx2: Orbital parameter indices in spatial basis.
        num_inactive_orbs: Number of inactive orbitals in spatial basis.
        num_active_orbs: Number of active orbitals in spatial basis.
        rdm1: Active part of 1-RDM.
        rdm2: Active part of 2-RDM.

    Returns:
        Hessian-like orbital-orbital block.
    """
    A1e = np.zeros((len(kappa_idx1), len(kappa_idx1)))
    A2e = np.zeros((len(kappa_idx1), len(kappa_idx1)))
    for idx1, (t, u) in enumerate(kappa_idx1):
        for idx2, (m, n) in enumerate(kappa_idx2):
            # 1e contribution
            A1e[idx1, idx2] += h[n, t] * RDM1(m, u, num_inactive_orbs, num_active_orbs, rdm1)
            A1e[idx1, idx2] += h[u, m] * RDM1(t, n, num_inactive_orbs, num_active_orbs, rdm1)
            for p in range(num_inactive_orbs + num_active_orbs):
                if m == u:
                    A1e[idx1, idx2] -= h[n, p] * RDM1(t, p, num_inactive_orbs, num_active_orbs, rdm1)
                if t == n:
                    A1e[idx1, idx2] -= h[p, m] * RDM1(p, u, num_inactive_orbs, num_active_orbs, rdm1)
            # 2e contribution
            for p in range(num_inactive_orbs + num_active_orbs):
                for q in range(num_inactive_orbs + num_active_orbs):
                    A2e[idx1, idx2] += g[n, t, p, q] * RDM2(
                        m, u, p, q, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
                    A2e[idx1, idx2] -= g[n, p, u, q] * RDM2(
                        m, p, t, q, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
                    A2e[idx1, idx2] += g[n, p, q, t] * RDM2(
                        m, p, q, u, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
                    A2e[idx1, idx2] += g[u, m, p, q] * RDM2(
                        t, n, p, q, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
                    A2e[idx1, idx2] += g[p, m, u, q] * RDM2(
                        p, n, t, q, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
                    A2e[idx1, idx2] -= g[p, m, q, t] * RDM2(
                        p, n, q, u, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
                    A2e[idx1, idx2] -= g[u, p, n, q] * RDM2(
                        t, p, m, q, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
                    A2e[idx1, idx2] += g[p, t, n, q] * RDM2(
                        p, u, m, q, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
                    A2e[idx1, idx2] += g[p, q, n, t] * RDM2(
                        p, q, m, u, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
                    A2e[idx1, idx2] += g[u, p, q, m] * RDM2(
                        t, p, q, n, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
                    A2e[idx1, idx2] -= g[p, t, q, m] * RDM2(
                        p, u, q, n, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
                    A2e[idx1, idx2] += g[p, q, u, m] * RDM2(
                        p, q, t, n, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                    )
            for p in range(num_inactive_orbs + num_active_orbs):
                for q in range(num_inactive_orbs + num_active_orbs):
                    for r in range(num_inactive_orbs + num_active_orbs):
                        if m == u:
                            A2e[idx1, idx2] -= g[n, p, q, r] * RDM2(
                                t, p, q, r, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                            )
                        if t == n:
                            A2e[idx1, idx2] -= g[p, m, q, r] * RDM2(
                                p, u, q, r, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                            )
                        if m == u:
                            A2e[idx1, idx2] -= g[p, q, n, r] * RDM2(
                                p, q, t, r, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                            )
                        if t == n:
                            A2e[idx1, idx2] -= g[p, q, r, m] * RDM2(
                                p, q, r, u, num_inactive_orbs, num_active_orbs, rdm1, rdm2
                            )
    return 1 / 2 * A1e + 1 / 4 * A2e
