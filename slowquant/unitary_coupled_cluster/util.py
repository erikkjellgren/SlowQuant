from collections.abc import Generator, Sequence
from typing import Any

from slowquant.unitary_coupled_cluster.spin_ordering import (
    alpha_idx,
    beta_idx,
    is_alpha,
    spatial_idx,
)


def iterate_t1_sa(
    active_occ_idx: Sequence[int],
    active_unocc_idx: Sequence[int],
) -> Generator[tuple[int, int, float], None, None]:
    r"""Iterate over T1 spin-adapted operators.

    The operators, with the yielded normalization factor, are,

    .. math::
        \hat{T}_{ai} = \frac{1}{\sqrt{2}}\hat{E}_{ai}

    Args:
        active_occ_idx: Indices of strongly occupied orbitals.
        active_unocc_idx: Indices of weakly occupied orbitals.

    Returns:
        Spin-adapted T1 operator iteration.
    """
    for i in active_occ_idx:
        for a in active_unocc_idx:
            fac = 2 ** (-1 / 2)
            yield a, i, fac


def iterate_t2_sa(
    active_occ_idx: Sequence[int],
    active_unocc_idx: Sequence[int],
) -> Generator[tuple[int, int, int, int, float, int], None, None]:
    r"""Iterate over T2 spin-adapted operators.

    The operators are, for the first four operator types,

    .. math::
        \hat{T}_{aibj} = \frac{1}{2\sqrt{\left(1+\delta_{ab}\right)\left(1+\delta_{ij}\right)}}\left(\hat{E}_{ai}\hat{E}_{bj} + \hat{E}_{aj}\hat{E}_{bi}\right)

    and for the fifth operator type,

    .. math::
        \hat{T}^{'}_{aibj} = \frac{1}{2\sqrt{3}}\left(\hat{E}_{ai}\hat{E}_{bj} - \hat{E}_{aj}\hat{E}_{bi}\right)

    #. 10.1063/1.472430, Eq. (15) and Eq. (16)

    Args:
        active_occ_idx: Indices of strongly occupied orbitals.
        active_unocc_idx: Indices of weakly occupied orbitals.

    Returns:
        Spin-adapted T2 operator iteration.
    """
    for idx_i, i in enumerate(active_occ_idx):
        for j in active_occ_idx[idx_i:]:
            for idx_a, a in enumerate(active_unocc_idx):
                for b in active_unocc_idx[idx_a:]:
                    fac = 1.0
                    if a == b:
                        fac *= 2.0
                    if i == j:
                        fac *= 2.0
                    fac = 1 / 2 * (fac) ** (-1 / 2)
                    if i == j and a == b:
                        yield a, i, b, j, fac, 1
                    elif i == j:
                        yield a, i, b, j, fac, 2
                    elif a == b:
                        yield a, i, b, j, fac, 3
                    else:
                        yield a, i, b, j, fac, 4
                    if i == j or a == b:
                        continue
                    fac = 1 / (2 * 3 ** (1 / 2))
                    yield a, i, b, j, fac, 5


def iterate_t1_sa_generalized(
    num_orbs: int,
) -> Generator[tuple[int, int, float], None, None]:
    r"""Iterate over T1 spin-adapted operators.

    The operators, with the yielded normalization factor, are,

    .. math::
        \hat{T}_{ai} = \frac{1}{\sqrt{2}}\hat{E}_{ai}

    Args:
        num_orbs: Number of active spatial orbitals.

    Returns:
        Generalized spin-adapted T1 operator iteration.
    """
    for i in range(num_orbs):
        for a in range(i + 1, num_orbs):
            fac = 2 ** (-1 / 2)
            yield a, i, fac


def iterate_t2_sa_generalized(
    num_orbs: int,
) -> Generator[tuple[int, int, int, int, float, int], None, None]:
    r"""Iterate over T2 spin-adapted operators.

    The operators are, for the first four operator types,

    .. math::
        \hat{T}_{aibj} = \frac{1}{2\sqrt{\left(1+\delta_{ab}\right)\left(1+\delta_{ij}\right)}}\left(\hat{E}_{ai}\hat{E}_{bj} + \hat{E}_{aj}\hat{E}_{bi}\right)

    and for the fifth operator type,

    .. math::
        \hat{T}^{'}_{aibj} = \frac{1}{2\sqrt{3}}\left(\hat{E}_{ai}\hat{E}_{bj} - \hat{E}_{aj}\hat{E}_{bi}\right)

    #. 10.1063/1.472430, Eq. (15) and Eq. (16)

    Args:
        num_orbs: Number of active spatial orbitals.

    Returns:
        Spin-adapted T2 operator iteration.
    """
    for i in range(num_orbs):
        for j in range(i, num_orbs):
            for a in range(max(i, j) + 1, num_orbs):
                for b in range(a, num_orbs):
                    fac = 1.0
                    if a == b:
                        fac *= 2.0
                    if i == j:
                        fac *= 2.0
                    fac = 1 / 2 * (fac) ** (-1 / 2)
                    if i == j and a == b:
                        yield a, i, b, j, fac, 1
                    elif i == j:
                        yield a, i, b, j, fac, 2
                    elif a == b:
                        yield a, i, b, j, fac, 3
                    else:
                        yield a, i, b, j, fac, 4
                    if i == j or a == b:
                        continue
                    fac = 1 / (2 * 3 ** (1 / 2))
                    yield a, i, b, j, fac, 5


def iterate_t1(
    active_occ_spin_idx: Sequence[int],
    active_unocc_spin_idx: Sequence[int],
    num_orbs: int,
) -> Generator[tuple[int, int], None, None]:
    r"""Iterate over T1 spin-conserving operators.

    Takes the creation index from active_unocc_spin_idx and the annihilation index from
    active_occ_spin_idx, and keeps an excitation only when it moves as many alpha electrons in
    as out,

    .. math::
        \#\left\{p \in \text{creation} : p < N\right\}
            = \#\left\{p \in \text{annihilation} : p < N\right\}

    since a blocked spin-orbital index below :math:`N`, num_orbs, is alpha. The beta count then
    matches too. The order the excitations are yielded in, unoccupied indices outermost, is the
    order of the factors of a factorized ansatz, so it is part of the ansatz rather than a detail.
    It follows the spin-orbital ordering and changed with the move to the blocked one.

    Args:
        active_occ_spin_idx: Spin indices of strongly occupied orbitals.
        active_unocc_spin_idx: Spin indices of weakly occupied orbitals.
        num_orbs: Number of spatial orbitals in the space the indices live in.

    Returns:
        T1 operator iteration.
    """
    for a in active_unocc_spin_idx:
        for i in active_occ_spin_idx:
            num_alpha = 0
            num_beta = 0
            if a < num_orbs:
                num_alpha += 1
            else:
                num_beta += 1
            if i < num_orbs:
                num_alpha -= 1
            else:
                num_beta -= 1
            if num_alpha != 0 or num_beta != 0:
                continue
            yield a, i


def iterate_t1_generalized(
    num_spin_orbs: int,
) -> Generator[tuple[int, int], None, None]:
    """Iterate over T1 spin-conserving operators.

    Args:
        num_spin_orbs: Number of spin orbitals.

    Returns:
        T1 operator iteration.
    """
    num_orbs = num_spin_orbs // 2
    for i in range(num_spin_orbs):
        for a in range(i + 1, num_spin_orbs):
            num_alpha = 0
            num_beta = 0
            if a < num_orbs:
                num_alpha += 1
            else:
                num_beta += 1
            if i < num_orbs:
                num_alpha -= 1
            else:
                num_beta -= 1
            if num_alpha != 0 or num_beta != 0:
                continue
            yield a, i


def iterate_t2(
    active_occ_spin_idx: Sequence[int],
    active_unocc_spin_idx: Sequence[int],
    num_orbs: int,
) -> Generator[tuple[int, int, int, int], None, None]:
    r"""Iterate over T2 spin-conserving operators.

    Takes 2 creation indices from active_unocc_spin_idx and 2 annihilation indices from
    active_occ_spin_idx, each set in increasing list position, and keeps an excitation only
    when it moves as many alpha electrons in as out,

    .. math::
        \#\left\{p \in \text{creation} : p < N\right\}
            = \#\left\{p \in \text{annihilation} : p < N\right\}

    since a blocked spin-orbital index below :math:`N`, num_orbs, is alpha. The beta count then
    matches too. The order the excitations are yielded in, unoccupied indices outermost, is the
    order of the factors of a factorized ansatz, so it is part of the ansatz rather than a detail.
    It follows the spin-orbital ordering and changed with the move to the blocked one.

    Args:
        active_occ_spin_idx: Spin indices of strongly occupied orbitals.
        active_unocc_spin_idx: Spin indices of weakly occupied orbitals.
        num_orbs: Number of spatial orbitals in the space the indices live in.

    Returns:
        T2 operator iteration.
    """
    for idx_a, a in enumerate(active_unocc_spin_idx):
        for b in active_unocc_spin_idx[idx_a + 1 :]:
            for idx_i, i in enumerate(active_occ_spin_idx):
                for j in active_occ_spin_idx[idx_i + 1 :]:
                    num_alpha = 0
                    num_beta = 0
                    if a < num_orbs:
                        num_alpha += 1
                    else:
                        num_beta += 1
                    if b < num_orbs:
                        num_alpha += 1
                    else:
                        num_beta += 1
                    if i < num_orbs:
                        num_alpha -= 1
                    else:
                        num_beta -= 1
                    if j < num_orbs:
                        num_alpha -= 1
                    else:
                        num_beta -= 1
                    if num_alpha != 0 or num_beta != 0:
                        continue
                    yield a, i, b, j


def iterate_t2_generalized(
    num_spin_orbs: int,
) -> Generator[tuple[int, int, int, int], None, None]:
    """Iterate over T2 spin-conserving operators.

    Args:
        num_spin_orbs: Number of spin orbitals.

    Returns:
        T2 operator iteration.
    """
    num_orbs = num_spin_orbs // 2
    for i in range(num_spin_orbs):
        for j in range(i, num_spin_orbs):
            for a in range(max(i, j) + 1, num_spin_orbs):
                for b in range(a, num_spin_orbs):
                    num_alpha = 0
                    num_beta = 0
                    if a < num_orbs:
                        num_alpha += 1
                    else:
                        num_beta += 1
                    if b < num_orbs:
                        num_alpha += 1
                    else:
                        num_beta += 1
                    if i < num_orbs:
                        num_alpha -= 1
                    else:
                        num_beta -= 1
                    if j < num_orbs:
                        num_alpha -= 1
                    else:
                        num_beta -= 1
                    if num_alpha != 0 or num_beta != 0:
                        continue
                    yield a, i, b, j


def iterate_t3(
    active_occ_spin_idx: Sequence[int],
    active_unocc_spin_idx: Sequence[int],
    num_orbs: int,
) -> Generator[tuple[int, int, int, int, int, int], None, None]:
    r"""Iterate over T3 spin-conserving operators.

    Takes 3 creation indices from active_unocc_spin_idx and 3 annihilation indices from
    active_occ_spin_idx, each set in increasing list position, and keeps an excitation only
    when it moves as many alpha electrons in as out,

    .. math::
        \#\left\{p \in \text{creation} : p < N\right\}
            = \#\left\{p \in \text{annihilation} : p < N\right\}

    since a blocked spin-orbital index below :math:`N`, num_orbs, is alpha. The beta count then
    matches too. The order the excitations are yielded in, unoccupied indices outermost, is the
    order of the factors of a factorized ansatz, so it is part of the ansatz rather than a detail.
    It follows the spin-orbital ordering and changed with the move to the blocked one.

    Args:
        active_occ_spin_idx: Spin indices of strongly occupied orbitals.
        active_unocc_spin_idx: Spin indices of weakly occupied orbitals.
        num_orbs: Number of spatial orbitals in the space the indices live in.

    Returns:
        T3 operator iteration.
    """
    for idx_a, a in enumerate(active_unocc_spin_idx):
        for idx_b, b in enumerate(active_unocc_spin_idx[idx_a + 1 :], idx_a + 1):
            for c in active_unocc_spin_idx[idx_b + 1 :]:
                for idx_i, i in enumerate(active_occ_spin_idx):
                    for idx_j, j in enumerate(active_occ_spin_idx[idx_i + 1 :], idx_i + 1):
                        for k in active_occ_spin_idx[idx_j + 1 :]:
                            num_alpha = 0
                            num_beta = 0
                            if a < num_orbs:
                                num_alpha += 1
                            else:
                                num_beta += 1
                            if b < num_orbs:
                                num_alpha += 1
                            else:
                                num_beta += 1
                            if c < num_orbs:
                                num_alpha += 1
                            else:
                                num_beta += 1
                            if i < num_orbs:
                                num_alpha -= 1
                            else:
                                num_beta -= 1
                            if j < num_orbs:
                                num_alpha -= 1
                            else:
                                num_beta -= 1
                            if k < num_orbs:
                                num_alpha -= 1
                            else:
                                num_beta -= 1
                            if num_alpha != 0 or num_beta != 0:
                                continue
                            yield a, i, b, j, c, k


def iterate_t4(
    active_occ_spin_idx: Sequence[int],
    active_unocc_spin_idx: Sequence[int],
    num_orbs: int,
) -> Generator[tuple[int, int, int, int, int, int, int, int], None, None]:
    r"""Iterate over T4 spin-conserving operators.

    Takes 4 creation indices from active_unocc_spin_idx and 4 annihilation indices from
    active_occ_spin_idx, each set in increasing list position, and keeps an excitation only
    when it moves as many alpha electrons in as out,

    .. math::
        \#\left\{p \in \text{creation} : p < N\right\}
            = \#\left\{p \in \text{annihilation} : p < N\right\}

    since a blocked spin-orbital index below :math:`N`, num_orbs, is alpha. The beta count then
    matches too. The order the excitations are yielded in, unoccupied indices outermost, is the
    order of the factors of a factorized ansatz, so it is part of the ansatz rather than a detail.
    It follows the spin-orbital ordering and changed with the move to the blocked one.

    Args:
        active_occ_spin_idx: Spin indices of strongly occupied orbitals.
        active_unocc_spin_idx: Spin indices of weakly occupied orbitals.
        num_orbs: Number of spatial orbitals in the space the indices live in.

    Returns:
        T4 operator iteration.
    """
    for idx_a, a in enumerate(active_unocc_spin_idx):
        for idx_b, b in enumerate(active_unocc_spin_idx[idx_a + 1 :], idx_a + 1):
            for idx_c, c in enumerate(active_unocc_spin_idx[idx_b + 1 :], idx_b + 1):
                for d in active_unocc_spin_idx[idx_c + 1 :]:
                    for idx_i, i in enumerate(active_occ_spin_idx):
                        for idx_j, j in enumerate(active_occ_spin_idx[idx_i + 1 :], idx_i + 1):
                            for idx_k, k in enumerate(active_occ_spin_idx[idx_j + 1 :], idx_j + 1):
                                for l in active_occ_spin_idx[idx_k + 1 :]:
                                    num_alpha = 0
                                    num_beta = 0
                                    if a < num_orbs:
                                        num_alpha += 1
                                    else:
                                        num_beta += 1
                                    if b < num_orbs:
                                        num_alpha += 1
                                    else:
                                        num_beta += 1
                                    if c < num_orbs:
                                        num_alpha += 1
                                    else:
                                        num_beta += 1
                                    if d < num_orbs:
                                        num_alpha += 1
                                    else:
                                        num_beta += 1
                                    if i < num_orbs:
                                        num_alpha -= 1
                                    else:
                                        num_beta -= 1
                                    if j < num_orbs:
                                        num_alpha -= 1
                                    else:
                                        num_beta -= 1
                                    if k < num_orbs:
                                        num_alpha -= 1
                                    else:
                                        num_beta -= 1
                                    if l < num_orbs:
                                        num_alpha -= 1
                                    else:
                                        num_beta -= 1
                                    if num_alpha != 0 or num_beta != 0:
                                        continue
                                    yield a, i, b, j, c, k, d, l


def iterate_t5(
    active_occ_spin_idx: Sequence[int],
    active_unocc_spin_idx: Sequence[int],
    num_orbs: int,
) -> Generator[tuple[int, int, int, int, int, int, int, int, int, int], None, None]:
    r"""Iterate over T5 spin-conserving operators.

    Takes 5 creation indices from active_unocc_spin_idx and 5 annihilation indices from
    active_occ_spin_idx, each set in increasing list position, and keeps an excitation only
    when it moves as many alpha electrons in as out,

    .. math::
        \#\left\{p \in \text{creation} : p < N\right\}
            = \#\left\{p \in \text{annihilation} : p < N\right\}

    since a blocked spin-orbital index below :math:`N`, num_orbs, is alpha. The beta count then
    matches too. The order the excitations are yielded in, unoccupied indices outermost, is the
    order of the factors of a factorized ansatz, so it is part of the ansatz rather than a detail.
    It follows the spin-orbital ordering and changed with the move to the blocked one.

    Args:
        active_occ_spin_idx: Spin indices of strongly occupied orbitals.
        active_unocc_spin_idx: Spin indices of weakly occupied orbitals.
        num_orbs: Number of spatial orbitals in the space the indices live in.

    Returns:
        T5 operator iteration.
    """
    for idx_a, a in enumerate(active_unocc_spin_idx):
        for idx_b, b in enumerate(active_unocc_spin_idx[idx_a + 1 :], idx_a + 1):
            for idx_c, c in enumerate(active_unocc_spin_idx[idx_b + 1 :], idx_b + 1):
                for idx_d, d in enumerate(active_unocc_spin_idx[idx_c + 1 :], idx_c + 1):
                    for e in active_unocc_spin_idx[idx_d + 1 :]:
                        for idx_i, i in enumerate(active_occ_spin_idx):
                            for idx_j, j in enumerate(active_occ_spin_idx[idx_i + 1 :], idx_i + 1):
                                for idx_k, k in enumerate(active_occ_spin_idx[idx_j + 1 :], idx_j + 1):
                                    for idx_l, l in enumerate(active_occ_spin_idx[idx_k + 1 :], idx_k + 1):
                                        for m in active_occ_spin_idx[idx_l + 1 :]:
                                            num_alpha = 0
                                            num_beta = 0
                                            if a < num_orbs:
                                                num_alpha += 1
                                            else:
                                                num_beta += 1
                                            if b < num_orbs:
                                                num_alpha += 1
                                            else:
                                                num_beta += 1
                                            if c < num_orbs:
                                                num_alpha += 1
                                            else:
                                                num_beta += 1
                                            if d < num_orbs:
                                                num_alpha += 1
                                            else:
                                                num_beta += 1
                                            if e < num_orbs:
                                                num_alpha += 1
                                            else:
                                                num_beta += 1
                                            if i < num_orbs:
                                                num_alpha -= 1
                                            else:
                                                num_beta -= 1
                                            if j < num_orbs:
                                                num_alpha -= 1
                                            else:
                                                num_beta -= 1
                                            if k < num_orbs:
                                                num_alpha -= 1
                                            else:
                                                num_beta -= 1
                                            if l < num_orbs:
                                                num_alpha -= 1
                                            else:
                                                num_beta -= 1
                                            if m < num_orbs:
                                                num_alpha -= 1
                                            else:
                                                num_beta -= 1
                                            if num_alpha != 0 or num_beta != 0:
                                                continue
                                            yield a, i, b, j, c, k, d, l, e, m


def iterate_t6(
    active_occ_spin_idx: Sequence[int],
    active_unocc_spin_idx: Sequence[int],
    num_orbs: int,
) -> Generator[tuple[int, int, int, int, int, int, int, int, int, int, int, int], None, None]:
    r"""Iterate over T6 spin-conserving operators.

    Takes 6 creation indices from active_unocc_spin_idx and 6 annihilation indices from
    active_occ_spin_idx, each set in increasing list position, and keeps an excitation only
    when it moves as many alpha electrons in as out,

    .. math::
        \#\left\{p \in \text{creation} : p < N\right\}
            = \#\left\{p \in \text{annihilation} : p < N\right\}

    since a blocked spin-orbital index below :math:`N`, num_orbs, is alpha. The beta count then
    matches too. The order the excitations are yielded in, unoccupied indices outermost, is the
    order of the factors of a factorized ansatz, so it is part of the ansatz rather than a detail.
    It follows the spin-orbital ordering and changed with the move to the blocked one.

    Args:
        active_occ_spin_idx: Spin indices of strongly occupied orbitals.
        active_unocc_spin_idx: Spin indices of weakly occupied orbitals.
        num_orbs: Number of spatial orbitals in the space the indices live in.

    Returns:
        T6 operator iteration.
    """
    for idx_a, a in enumerate(active_unocc_spin_idx):
        for idx_b, b in enumerate(active_unocc_spin_idx[idx_a + 1 :], idx_a + 1):
            for idx_c, c in enumerate(active_unocc_spin_idx[idx_b + 1 :], idx_b + 1):
                for idx_d, d in enumerate(active_unocc_spin_idx[idx_c + 1 :], idx_c + 1):
                    for idx_e, e in enumerate(active_unocc_spin_idx[idx_d + 1 :], idx_d + 1):
                        for f in active_unocc_spin_idx[idx_e + 1 :]:
                            for idx_i, i in enumerate(active_occ_spin_idx):
                                for idx_j, j in enumerate(active_occ_spin_idx[idx_i + 1 :], idx_i + 1):
                                    for idx_k, k in enumerate(active_occ_spin_idx[idx_j + 1 :], idx_j + 1):
                                        for idx_l, l in enumerate(
                                            active_occ_spin_idx[idx_k + 1 :], idx_k + 1
                                        ):
                                            for idx_m, m in enumerate(
                                                active_occ_spin_idx[idx_l + 1 :], idx_l + 1
                                            ):
                                                for n in active_occ_spin_idx[idx_m + 1 :]:
                                                    num_alpha = 0
                                                    num_beta = 0
                                                    if a < num_orbs:
                                                        num_alpha += 1
                                                    else:
                                                        num_beta += 1
                                                    if b < num_orbs:
                                                        num_alpha += 1
                                                    else:
                                                        num_beta += 1
                                                    if c < num_orbs:
                                                        num_alpha += 1
                                                    else:
                                                        num_beta += 1
                                                    if d < num_orbs:
                                                        num_alpha += 1
                                                    else:
                                                        num_beta += 1
                                                    if e < num_orbs:
                                                        num_alpha += 1
                                                    else:
                                                        num_beta += 1
                                                    if f < num_orbs:
                                                        num_alpha += 1
                                                    else:
                                                        num_beta += 1
                                                    if i < num_orbs:
                                                        num_alpha -= 1
                                                    else:
                                                        num_beta -= 1
                                                    if j < num_orbs:
                                                        num_alpha -= 1
                                                    else:
                                                        num_beta -= 1
                                                    if k < num_orbs:
                                                        num_alpha -= 1
                                                    else:
                                                        num_beta -= 1
                                                    if l < num_orbs:
                                                        num_alpha -= 1
                                                    else:
                                                        num_beta -= 1
                                                    if m < num_orbs:
                                                        num_alpha -= 1
                                                    else:
                                                        num_beta -= 1
                                                    if n < num_orbs:
                                                        num_alpha -= 1
                                                    else:
                                                        num_beta -= 1
                                                    if num_alpha != 0 or num_beta != 0:
                                                        continue
                                                    yield a, i, b, j, c, k, d, l, e, m, f, n


def iterate_pair_t2(
    active_occ_idx: Sequence[int],
    active_unocc_idx: Sequence[int],
    num_orbs: int,
) -> Generator[tuple[int, int, int, int], None, None]:
    r"""Iterate over pair T2 operators.

    Each pair excitation moves both electrons of spatial orbital i into spatial orbital a, and is
    yielded as the blocked spin-orbital indices (a_alpha, i_alpha, a_beta, i_beta), with the
    occupied orbitals outermost. That order is the factor order of the ansatz, as for
    iterate_t2.

    .. math::
        \hat{T}_{ai} = \hat{a}^\dagger_{a,\alpha}\hat{a}^\dagger_{a,\beta}\hat{a}_{i,\beta}\hat{a}_{i,\alpha}

    Args:
        active_occ_idx: Indices of strongly occupied orbitals.
        active_unocc_idx: Indices of weakly occupied orbitals.
        num_orbs: Number of spatial orbitals in the space the indices live in.

    Returns:
        Pair T2 operator iteration.
    """
    for i in active_occ_idx:
        for a in active_unocc_idx:
            yield (
                alpha_idx(a, num_orbs),
                alpha_idx(i, num_orbs),
                beta_idx(a, num_orbs),
                beta_idx(i, num_orbs),
            )


def iterate_pair_t2_generalized(
    num_orbs: int,
) -> Generator[tuple[int, int, int, int], None, None]:
    r"""Iterate over generalized pair T2 operators.

    .. math::
        \hat{T}_{ai} = \hat{a}^\dagger_{a,\alpha}\hat{a}^\dagger_{a,\beta}\hat{a}_{i,\beta}\hat{a}_{i,\alpha}

    Args:
        num_orbs: Number of active spatial orbitals.

    Returns:
        Generalized pair T2 operator iteration.
    """
    for i in range(num_orbs):
        for a in range(i + 1, num_orbs):
            yield (
                alpha_idx(a, num_orbs),
                alpha_idx(i, num_orbs),
                beta_idx(a, num_orbs),
                beta_idx(i, num_orbs),
            )


class UccStructure:
    __slots__ = ("excitation_indices", "excitation_operator_type", "n_params", "num_active_orbs")

    def __init__(self) -> None:
        """Initialize the unitary coupled cluster ansatz structure."""
        self.excitation_indices: list[tuple[int, ...]] = []
        self.excitation_operator_type: list[str] = []
        self.n_params = 0
        # Set by the builder, the excitation indices are only meaningful with it.
        self.num_active_orbs: int = 0

    def add_excitations(
        self,
        excitations: list[str],
        occ_idx: list[int],
        unocc_idx: list[int],
        occ_spin_idx: list[int],
        unocc_spin_idx: list[int],
        num_orbs: int,
    ) -> None:
        """Add fermionic excitations.

        Args:
            excitations: List of fermionic excitations to include.
            occ_idx: Strongly occupied spatial orbital indices.
            unocc_idx: Weakly occupied spatial orbital indices.
            occ_spin_idx: Strongly occupied spin orbital indices.
            unocc_spin_idx: Weakly occupied spin orbital indices.
            num_orbs: Number of spatial orbitals.
        """
        excitations = [x.lower() for x in excitations]
        self.num_active_orbs = num_orbs
        valid_excitations = (
            "s",
            "gs",
            "sas",
            "sags",
            "d",
            "gd",
            "pd",
            "gpd",
            "t",
            "q",
            "5",
            "6",
            "sad",
            "sagd",
        )
        for excitation in excitations:
            if excitation not in valid_excitations:
                raise ValueError(
                    f"Got unknown excitation, {excitation}. Valid excitations are: {valid_excitations}"
                )
        if "s" in excitations:
            for a, i in iterate_t1(occ_spin_idx, unocc_spin_idx, num_orbs):
                self.excitation_operator_type.append("single")
                self.excitation_indices.append((i, a))
                self.n_params += 1
        if "gs" in excitations:
            for a, i in iterate_t1_generalized(2 * num_orbs):
                self.excitation_operator_type.append("single")
                self.excitation_indices.append((i, a))
                self.n_params += 1
        if "sas" in excitations:
            for a, i, _ in iterate_t1_sa(occ_idx, unocc_idx):
                self.excitation_operator_type.append("sa_single")
                self.excitation_indices.append((i, a))
                self.n_params += 1
        if "sags" in excitations:
            for a, i, _ in iterate_t1_sa_generalized(num_orbs):
                self.excitation_operator_type.append("sa_single")
                self.excitation_indices.append((i, a))
                self.n_params += 1
        if "d" in excitations:
            for a, i, b, j in iterate_t2(occ_spin_idx, unocc_spin_idx, num_orbs):
                self.excitation_operator_type.append("double")
                self.excitation_indices.append((i, j, a, b))
                self.n_params += 1
        if "gd" in excitations:
            for a, i, b, j in iterate_t2_generalized(2 * num_orbs):
                self.excitation_operator_type.append("double")
                self.excitation_indices.append((i, j, a, b))
                self.n_params += 1
        if "pd" in excitations:
            for a, i, b, j in iterate_pair_t2(occ_idx, unocc_idx, num_orbs):
                self.excitation_operator_type.append("double")
                self.excitation_indices.append((i, j, a, b))
                self.n_params += 1
        if "gpd" in excitations:
            for a, i, b, j in iterate_pair_t2_generalized(num_orbs):
                self.excitation_operator_type.append("double")
                self.excitation_indices.append((i, j, a, b))
                self.n_params += 1
        if "t" in excitations:
            for a, i, b, j, c, k in iterate_t3(occ_spin_idx, unocc_spin_idx, num_orbs):
                self.excitation_operator_type.append("triple")
                self.excitation_indices.append((i, j, k, a, b, c))
                self.n_params += 1
        if "q" in excitations:
            for a, i, b, j, c, k, d, l in iterate_t4(occ_spin_idx, unocc_spin_idx, num_orbs):
                self.excitation_operator_type.append("quadruple")
                self.excitation_indices.append((i, j, k, l, a, b, c, d))
                self.n_params += 1
        if "5" in excitations:
            for a, i, b, j, c, k, d, l, e, m in iterate_t5(occ_spin_idx, unocc_spin_idx, num_orbs):
                self.excitation_operator_type.append("quintuple")
                self.excitation_indices.append((i, j, k, l, m, a, b, c, d, e))
                self.n_params += 1
        if "6" in excitations:
            for a, i, b, j, c, k, d, l, e, m, f, n in iterate_t6(occ_spin_idx, unocc_spin_idx, num_orbs):
                self.excitation_operator_type.append("sextuple")
                self.excitation_indices.append((i, j, k, l, m, n, a, b, c, d, e, f))
                self.n_params += 1
        if "sad" in excitations:
            for a, i, b, j, _, op_case in iterate_t2_sa(occ_idx, unocc_idx):
                self.excitation_operator_type.append(f"sa_double_{op_case}")
                self.excitation_indices.append((i, j, a, b))
                self.n_params += 1
        if "sagd" in excitations:
            for a, i, b, j, _, op_case in iterate_t2_sa_generalized(num_orbs):
                self.excitation_operator_type.append(f"sa_double_{op_case}")
                self.excitation_indices.append((i, j, a, b))
                self.n_params += 1


class UpsStructure:
    __slots__ = (
        "excitation_indices",
        "excitation_operator_type",
        "grad_param_R",
        "n_params",
        "num_active_orbs",
        "param_names",
    )

    def __init__(self) -> None:
        """Initialize the unitary product state ansatz structure."""
        self.excitation_indices: list[tuple[int, ...]] = []
        self.excitation_operator_type: list[str] = []
        self.n_params: int = 0
        # Set by the builder, the excitation indices are only meaningful with it.
        self.num_active_orbs: int = 0
        self.grad_param_R: dict[str, int] = {}
        self.param_names: list[str] = []

    def create_tiled(self, num_active_orbs: int, ansatz_options: dict[str, Any]) -> None:
        r"""Create tUPS ansatz.

        For tUPS every block of the brick-wall, acting on the neighboring orbitals :math:`p` and :math:`p+1`, is,

        .. math::
            \boldsymbol{U}_p = \exp\left(\theta_{p,3}\hat{\kappa}^{(1)}_p\right)\exp\left(\theta_{p,2}\hat{\kappa}^{(2)}_p\right)\exp\left(\theta_{p,1}\hat{\kappa}^{(1)}_p\right)

        With :math:`\hat{\kappa}^{(1)}_p` being the spin-adapted single and :math:`\hat{\kappa}^{(2)}_p` the pair double excitation generator.
        The QNP block does not have the first single excitation.

        #. 10.1103/PhysRevResearch.6.023300, Eq. 2, 3, and, 4 (tUPS)
        #. 10.1088/1367-2630/ac2cb3 (QNP)

        Ansatz Options:
            * n_layers [int]: Number of layers.
            * do_tups [bool]: Do tUPS tiling.
                             (default: False)
            * do_qnp [bool]: Do QNP tiling.
                             (default: False)
            * skip_last_singles [bool]: Skip last layer of singles operators.
                                        (default: False)

        Args:
            num_active_orbs: Number of spatial active orbitals.
            ansatz_options: Ansatz options.

        Returns:
            tUPS ansatz.
        """
        self.num_active_orbs = num_active_orbs
        # Options
        valid_options = ("n_layers", "do_qnp", "skip_last_singles", "do_tups")
        for option in ansatz_options:
            if option not in valid_options:
                raise ValueError(f"Got unknown option for tUPS, {option}. Valid options are: {valid_options}")
        if "n_layers" not in ansatz_options.keys():
            raise ValueError("tUPS requires the option 'n_layers'")
        n_layers = ansatz_options["n_layers"]
        do_tups = False
        do_qnp = False
        if "do_tups" in ansatz_options.keys():
            do_tups = ansatz_options["do_tups"]
        if "do_qnp" in ansatz_options.keys():
            do_qnp = ansatz_options["do_qnp"]
        if sum((do_tups, do_qnp)) == 0:
            raise ValueError("No tiled ansatz specified.")
        elif sum((do_tups, do_qnp)) > 1:
            raise ValueError("More than one tiled ansatz specified.")
        if "skip_last_singles" in ansatz_options.keys():
            skip_last_singles = ansatz_options["skip_last_singles"]
        else:
            skip_last_singles = False
        # Layer loop
        for n in range(n_layers):
            for p in range(0, num_active_orbs - 1, 2):  # first column of brick-wall
                # QNP does not have this single
                if do_tups:
                    # First single
                    self.excitation_operator_type.append("sa_single")
                    self.excitation_indices.append((p, p + 1))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 4
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
                # Double
                self.excitation_operator_type.append("double")
                self.excitation_indices.append(
                    (
                        alpha_idx(p, num_active_orbs),
                        beta_idx(p, num_active_orbs),
                        alpha_idx(p + 1, num_active_orbs),
                        beta_idx(p + 1, num_active_orbs),
                    )
                )
                self.grad_param_R[f"p{self.n_params:09d}"] = 2
                self.param_names.append(f"p{self.n_params:09d}")
                self.n_params += 1
                # Second single
                if n + 1 == n_layers and skip_last_singles and num_active_orbs == 2:
                    # Special case for two orbitals.
                    # Here the layer is only one block, thus,
                    # the last single excitation is earlier than expected.
                    continue
                if do_tups or do_qnp:
                    self.excitation_operator_type.append("sa_single")
                    self.excitation_indices.append((p, p + 1))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 4
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            for p in range(1, num_active_orbs - 1, 2):  # second column of brick-wall
                # QNP does not have this single
                if do_tups:
                    # First single
                    self.excitation_operator_type.append("sa_single")
                    self.excitation_indices.append((p, p + 1))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 4
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
                # Double
                self.excitation_operator_type.append("double")
                self.excitation_indices.append(
                    (
                        alpha_idx(p, num_active_orbs),
                        beta_idx(p, num_active_orbs),
                        alpha_idx(p + 1, num_active_orbs),
                        beta_idx(p + 1, num_active_orbs),
                    )
                )
                self.grad_param_R[f"p{self.n_params:09d}"] = 2
                self.param_names.append(f"p{self.n_params:09d}")
                self.n_params += 1
                # Second single
                if n + 1 == n_layers and skip_last_singles:
                    continue
                if do_tups or do_qnp:
                    self.excitation_operator_type.append("sa_single")
                    self.excitation_indices.append((p, p + 1))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 4
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1

    def create_fUCC(
        self,
        occ_idx: list[int],
        unocc_idx: list[int],
        occ_spin_idx: list[int],
        unocc_spin_idx: list[int],
        num_orbs: int,
        ansatz_options: dict[str, Any],
    ) -> None:
        """Create factorized UCC ansatz.

        #. 10.1021/acs.jctc.8b01004 (k-UpCCGSD)

        Ansatz Options:
            * excitations [list[str]]: List of fermionic excitations to include.
            * n_layers [int]: Number of layers.

        Possible excitations:
            * S: Add single excitations.
            * GS: Add generalized single excitations.
            * SAS: Add spin-adapted single excitations.
            * SAGS: Add generalized spin-adapted single excitations.
            * D: Add double excitations.
            * GD: Add generalized double excitations.
            * pD: Add pair double excitations.
            * GpD: Add generalized pair double excitations.
            * SAD: Add spin-adapted doubles.
            * SAGD: Add generalized spin-adapted doubles.

        Args:
            occ_idx: Strongly occupied spatial orbital indices.
            unocc_idx: Weakly occupied spatial orbital indices.
            occ_spin_idx: Strongly occupied spin orbital indices.
            unocc_spin_idx: Weakly occupied spin orbital indices.
            num_orbs: Number of spatial orbitals.
            ansatz_options: Ansatz options.

        Returns:
            Factorized UCC ansatz.
        """
        self.num_active_orbs = num_orbs
        # Options
        valid_options = ("n_layers", "excitations")
        for option in ansatz_options:
            if option not in valid_options:
                raise ValueError(f"Got unknown option for fUCC, {option}. Valid options are: {valid_options}")
        if "n_layers" not in ansatz_options.keys():
            raise ValueError("fUCC requires the option 'n_layers'")
        if len(ansatz_options["excitations"]) == 0:
            raise ValueError("fUCC requires some excitations, got none.")
        excitations = [x.lower() for x in ansatz_options["excitations"]]
        valid_excitations = (
            "s",
            "gs",
            "sas",
            "sags",
            "d",
            "gd",
            "pd",
            "gpd",
            "t",
            "q",
            "5",
            "6",
            "sad",
            "sagd",
        )
        for excitation in excitations:
            if excitation not in valid_excitations:
                raise ValueError(
                    f"Got unknown excitation, {excitation}. Valid excitations are: {valid_excitations}"
                )
        n_layers = ansatz_options["n_layers"]
        # Layer loop
        for _ in range(n_layers):
            if "s" in excitations:
                for a, i in iterate_t1(occ_spin_idx, unocc_spin_idx, num_orbs):
                    self.excitation_operator_type.append("single")
                    self.excitation_indices.append((i, a))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 2
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            if "gs" in excitations:
                for a, i in iterate_t1_generalized(2 * num_orbs):
                    self.excitation_operator_type.append("single")
                    self.excitation_indices.append((i, a))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 2
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            if "sas" in excitations:
                for a, i, _ in iterate_t1_sa(occ_idx, unocc_idx):
                    self.excitation_operator_type.append("sa_single")
                    self.excitation_indices.append((i, a))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 4
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            if "sags" in excitations:
                for a, i, _ in iterate_t1_sa_generalized(num_orbs):
                    self.excitation_operator_type.append("sa_single")
                    self.excitation_indices.append((i, a))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 4
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            if "d" in excitations:
                for a, i, b, j in iterate_t2(occ_spin_idx, unocc_spin_idx, num_orbs):
                    self.excitation_operator_type.append("double")
                    self.excitation_indices.append((i, j, a, b))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 2
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            if "gd" in excitations:
                for a, i, b, j in iterate_t2_generalized(2 * num_orbs):
                    self.excitation_operator_type.append("double")
                    self.excitation_indices.append((i, j, a, b))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 2
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            if "pd" in excitations:
                for a, i, b, j in iterate_pair_t2(occ_idx, unocc_idx, num_orbs):
                    self.excitation_operator_type.append("double")
                    self.excitation_indices.append((i, j, a, b))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 2
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            if "gpd" in excitations:
                for a, i, b, j in iterate_pair_t2_generalized(num_orbs):
                    self.excitation_operator_type.append("double")
                    self.excitation_indices.append((i, j, a, b))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 2
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            if "t" in excitations:
                for a, i, b, j, c, k in iterate_t3(occ_spin_idx, unocc_spin_idx, num_orbs):
                    self.excitation_operator_type.append("triple")
                    self.excitation_indices.append((i, j, k, a, b, c))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 2
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            if "q" in excitations:
                for a, i, b, j, c, k, d, l in iterate_t4(occ_spin_idx, unocc_spin_idx, num_orbs):
                    self.excitation_operator_type.append("quadruple")
                    self.excitation_indices.append((i, j, k, l, a, b, c, d))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 2
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            if "5" in excitations:
                for a, i, b, j, c, k, d, l, e, m in iterate_t5(occ_spin_idx, unocc_spin_idx, num_orbs):
                    self.excitation_operator_type.append("quintuple")
                    self.excitation_indices.append((i, j, k, l, m, a, b, c, d, e))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 2
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            if "6" in excitations:
                for a, i, b, j, c, k, d, l, e, m, f, n in iterate_t6(occ_spin_idx, unocc_spin_idx, num_orbs):
                    self.excitation_operator_type.append("sextuple")
                    self.excitation_indices.append((i, j, k, l, m, n, a, b, c, d, e, f))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 2
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            if "sad" in excitations:
                for a, i, b, j, _, op_case in iterate_t2_sa(occ_idx, unocc_idx):
                    self.excitation_operator_type.append(f"sa_double_{op_case}")
                    self.excitation_indices.append((i, j, a, b))
                    # Rotosolve not implemented for SA doubles
                    # self.grad_param_R[f"p{self.n_params:09d}"] = None
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            if "sagd" in excitations:
                for a, i, b, j, _, op_case in iterate_t2_sa_generalized(num_orbs):
                    self.excitation_operator_type.append(f"sa_double_{op_case}")
                    self.excitation_indices.append((i, j, a, b))
                    # Rotosolve not implemented for SA doubles
                    # self.grad_param_R[f"p{self.n_params:09d}"] = None
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1

    def create_SDSfUCC(
        self,
        occ_idx: list[int],
        unocc_idx: list[int],
        occ_spin_idx: list[int],
        unocc_spin_idx: list[int],
        num_orbs: int,
        ansatz_options: dict[str, Any],
    ) -> None:
        r"""Create SDS ordered factorized UCC.

        The operator ordering of this implementation is,

        .. math::
            \boldsymbol{U}\left|\text{CSF}\right> = \prod_{ijab}\exp\left(\theta_{jb}\left(\hat{T}_{jb}-\hat{T}_{jb}^\dagger\right)\right)
            \exp\left(\theta_{ijab}\left(\hat{T}_{ijab}-\hat{T}_{ijab}^\dagger\right)\right)
            \exp\left(\theta_{ia}\left(\hat{T}_{ia}-\hat{T}_{ia}^\dagger\right)\right)\left|\text{CSF}\right>

        #. 10.1063/1.5133059, Eq. 25, Eq. 35 (SDS)
        #. 10.1021/acs.jctc.8b01004 (k-UpCCGSD)

        Ansatz Options:
            * excitations [list[str]]: List of fermionic excitations to include.
            * n_layers [int]: Number of layers.

        Possible excitations:
            * D: Add double excitations.
            * pD: Add pair double excitations.
            * GpD: Add generalized pair double excitations.

        Args:
            occ_idx: Strongly occupied spatial orbital indices.
            unocc_idx: Weakly occupied spatial orbital indices.
            occ_spin_idx: Strongly occupied spin orbital indices.
            unocc_spin_idx: Weakly occupied spin orbital indices.
            num_orbs: Number of spatial orbitals.
            ansatz_options: Ansatz options.

        Returns:
            SDS ordered fUCC ansatz.
        """
        self.num_active_orbs = num_orbs
        # Options
        valid_options = ("n_layers", "excitations")
        for option in ansatz_options:
            if option not in valid_options:
                raise ValueError(
                    f"Got unknown option for SDSfUCC, {option}. Valid options are: {valid_options}"
                )
        if "n_layers" not in ansatz_options.keys():
            raise ValueError("SDSfUCC requires the option 'n_layers'")
        if len(ansatz_options["excitations"]) == 0:
            raise ValueError("SDSfUCC requires some excitations, got none.")
        excitations = [x.lower() for x in ansatz_options["excitations"]]
        valid_excitations = ("d", "pd", "gpd")
        for excitation in excitations:
            if excitation not in valid_excitations:
                raise ValueError(
                    f"Got unknown excitation, {excitation}. Valid excitations are: {valid_excitations}"
                )
        n_layers = ansatz_options["n_layers"]
        # Layer loop
        for _ in range(n_layers):
            # Kind of D excitation determines indices for complete SDS block
            if "d" in excitations:
                for a, i, b, j in iterate_t2(occ_spin_idx, unocc_spin_idx, num_orbs):
                    if is_alpha(i, num_orbs) == is_alpha(a, num_orbs):
                        self.excitation_indices.append((i, a))
                    else:
                        self.excitation_indices.append((i, b))
                    self.excitation_operator_type.append("single")
                    self.grad_param_R[f"p{self.n_params:09d}"] = 2
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
                    self.excitation_operator_type.append("double")
                    self.excitation_indices.append((i, j, a, b))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 2
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
                    if is_alpha(i, num_orbs) == is_alpha(a, num_orbs):
                        self.excitation_indices.append((j, b))
                    else:
                        self.excitation_indices.append((j, a))
                    self.excitation_operator_type.append("single")
                    self.grad_param_R[f"p{self.n_params:09d}"] = 2
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            if "pd" in excitations:
                for a, i, b, j in iterate_pair_t2(occ_idx, unocc_idx, num_orbs):
                    self.excitation_operator_type.append("double")
                    self.excitation_indices.append((spatial_idx(i, num_orbs), spatial_idx(a, num_orbs)))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 4
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
                    self.excitation_operator_type.append("double")
                    self.excitation_indices.append((i, j, a, b))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 2
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
                    self.excitation_operator_type.append("sa_single")
                    self.excitation_indices.append((spatial_idx(i, num_orbs), spatial_idx(a, num_orbs)))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 4
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
            if "gpd" in excitations:
                for a, i, b, j in iterate_pair_t2_generalized(num_orbs):
                    self.excitation_operator_type.append("sa_single")
                    self.excitation_indices.append((spatial_idx(i, num_orbs), spatial_idx(a, num_orbs)))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 4
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
                    self.excitation_operator_type.append("double")
                    self.excitation_indices.append((i, j, a, b))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 2
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
                    self.excitation_operator_type.append("sa_single")
                    self.excitation_indices.append((spatial_idx(i, num_orbs), spatial_idx(a, num_orbs)))
                    self.grad_param_R[f"p{self.n_params:09d}"] = 4
                    self.param_names.append(f"p{self.n_params:09d}")
                    self.n_params += 1
