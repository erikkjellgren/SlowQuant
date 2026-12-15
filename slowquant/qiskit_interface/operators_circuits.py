import numpy as np
from qiskit.circuit import Parameter, ParameterExpression, QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import Pauli
from qiskit_nature.second_q.circuit.library import HartreeFock
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.mappers.fermionic_mapper import FermionicMapper
from qiskit_nature.second_q.operators import FermionicOp

from slowquant.unitary_coupled_cluster.operators import a_op_spin
from slowquant.unitary_coupled_cluster.spin_ordering import alpha_idx, beta_idx
from slowquant.unitary_coupled_cluster.util import UpsStructure


def single_excitation(
    i: int,
    a: int,
    num_orbs: int,
    qc: QuantumCircuit,
    theta: Parameter | ParameterExpression,
    mapper: FermionicMapper,
) -> QuantumCircuit:
    r"""Get single excitation circuit.

    .. math::
        \boldsymbol{U} = \exp\left(\theta\left(\hat{a}^\dagger_a\hat{a}_i - \hat{a}^\dagger_i\hat{a}_a\right)\right)

    Args:
        i: Strongly occupied spin orbital index.
        a: Weakly occupied spin orbital index.
        num_orbs: Number of spatial orbitals.
        qc: Quantum circuit.
        theta: Circuit parameter.
        mapper: Fermionic to qubit mapper.

    Returns:
        Single excitation circuit.
    """
    if isinstance(mapper, JordanWignerMapper):
        qc = _single_excitation_efficient(a, i, qc, theta)
    else:
        qc = _single_excitation_trotter(i, a, num_orbs, qc, theta, mapper)
    return qc


def double_excitation(
    i: int,
    j: int,
    a: int,
    b: int,
    num_orbs: int,
    qc: QuantumCircuit,
    theta: Parameter | ParameterExpression,
    mapper: FermionicMapper,
) -> QuantumCircuit:
    r"""Get double excitation circuit.

    .. math::
        \boldsymbol{U} = \exp\left(\theta\left(\hat{a}^\dagger_a\hat{a}^\dagger_b\hat{a}_j\hat{a}_i - \hat{a}^\dagger_i\hat{a}^\dagger_j\hat{a}_b\hat{a}_a\right)\right)

    Args:
        i: Strongly occupied spin orbital index.
        j: Strongly occupied spin orbital index.
        a: Weakly occupied spin orbital index.
        b: Weakly occupied spin orbital index.
        num_orbs: Number of spatial orbitals.
        qc: Quantum circuit.
        theta: Circuit parameter.
        mapper: Fermionic to qubit mapper.

    Returns:
        Single excitation circuit.
    """
    if isinstance(mapper, JordanWignerMapper):
        qc = _double_excitation_efficient(a, b, i, j, num_orbs, qc, theta)
    else:
        qc = _double_excitation_trotter(i, j, a, b, num_orbs, qc, theta, mapper)
    return qc


def sa_single_excitation(
    i: int,
    a: int,
    num_orbs: int,
    qc: QuantumCircuit,
    theta: Parameter | ParameterExpression,
    mapper: FermionicMapper,
) -> QuantumCircuit:
    r"""Get spin-adapted single singlet excitation circuit.

    .. math::
        \boldsymbol{U} = \exp\left(\theta\left(\hat{E}_{ai} - \hat{E}_{ia}\right)\right)

    The factor :math:`1/\sqrt{2}` of the normalized spin-adapted operator is absorbed in :math:`\theta`.

    Args:
        i: Strongly occupied spatial orbital index.
        a: Weakly occupied spatial orbital index.
        num_orbs: Number of spatial orbitals.
        qc: Quantum circuit.
        theta: Circuit parameter.
        mapper: Fermionic to qubit mapper.

    Returns:
        Spin-adapted singlet single excitation circuit.
    """
    if isinstance(mapper, JordanWignerMapper):
        qc = _sa_single_excitation_efficient(a, i, num_orbs, qc, theta)
    else:
        qc = _sa_single_excitation_trotter(i, a, num_orbs, qc, theta, mapper)
    return qc


def _single_excitation_efficient(
    k: int, i: int, qc: QuantumCircuit, theta: Parameter | ParameterExpression
) -> QuantumCircuit:
    r"""Exact circuit for single excitation.

    Implementation of the following operator,

    .. math::
       \boldsymbol{U} = \exp\left(\theta\left(\hat{a}^\dagger_k\hat{a}_i - \hat{a}^\dagger_i\hat{a}_k\right)\right)

    #. 10.1103/PhysRevA.102.062612, Fig. 3 and Fig. 8
    #. 10.1038/s42005-021-00730-0, Fig. 1

    Args:
        k: Weakly occupied spin orbital index.
        i: Strongly occupied spin orbital index.
        qc: Quantum circuit.
        theta: Circuit parameter.

    Returns:
        Single excitation circuit.
    """
    if k <= i:
        raise ValueError(f"k={k}, must be larger than i={i}")
    if k - 1 == i:
        qc.rz(np.pi / 2, i)
        qc.rx(np.pi / 2, i)
        qc.rx(np.pi / 2, k)
        qc.cx(i, k)
        qc.rx(theta, i)
        qc.rz(theta, k)
        qc.cx(i, k)
        qc.rx(-np.pi / 2, k)
        qc.rx(-np.pi / 2, i)
        qc.rz(-np.pi / 2, i)
    else:
        qc.cx(k, i)
        for t in range(k - 2, i, -1):
            qc.cx(t + 1, t)
        qc.cz(i + 1, k)
        qc.ry(theta, k)
        qc.cx(i, k)
        qc.ry(-theta, k)
        qc.cx(i, k)
        qc.cz(i + 1, k)
        for t in range(i + 1, k - 1):
            qc.cx(t + 1, t)
        qc.cx(k, i)
    return qc


def _double_excitation_efficient(
    k: int, l: int, i: int, j: int, num_orbs: int, qc: QuantumCircuit, theta: Parameter | ParameterExpression
) -> QuantumCircuit:
    r"""Exact circuit for double excitation.

    Implementation of the following operator,

    .. math::
       \boldsymbol{U} = \exp\left(\theta\left(\hat{a}^\dagger_k\hat{a}^\dagger_l\hat{a}_j\hat{a}_i - \hat{a}^\dagger_i\hat{a}^\dagger_j\hat{a}_l\hat{a}_k\right)\right)

    #. 10.1103/PhysRevA.102.062612, Fig. 6, Fig. 7, and, Fig. 9
    #. 10.1038/s42005-021-00730-0, Fig. 2

    Args:
        k: Weakly occupied spin orbital index.
        l: Weakly occupied spin orbital index.
        i: Strongly occupied spin orbital index.
        j: Strongly occupied spin orbital index.
        num_orbs: Number of spatial orbitals.
        qc: Quantum circuit.
        theta: Circuit parameter.

    Returns:
        Double excitation circuit.
    """
    if len({k, l, i, j}) != 4:
        raise ValueError(f"Operator needs four distinct spin orbitals, got k={k}, l={l}, i={i}, j={j}")
    # The circuit is only valid for certain interleavings of the creation and annihilation
    # indices, because the Jordan-Wigner strings run between them in sorted order. Writing the
    # sorted indices as c for creation and a for annihilation, "aacc" is a same-spin double and
    # "acac" a double whose two spins share a pair of spatial orbitals; "ccaa" is "aacc" with the
    # excitation reversed, which the swaps below normalize. The nested and crossed orderings
    # "acca", "caac" and "caca" are not implemented. Under interleaved spin-orbital ordering only
    # "aacc" ever occurred, which is why this used to be a simple comparison.
    sorted_kinds = "".join(kind for _, kind in sorted(((k, "c"), (l, "c"), (i, "a"), (j, "a"))))
    if sorted_kinds not in ("aacc", "acac", "ccaa"):
        raise ValueError(
            f"Operator not implemented for this ordering of creation and annihilation indices, "
            f"got {sorted_kinds} for k={k}, l={l}, i={i}, j={j}"
        )
    n_alpha = 0
    n_beta = 0
    if i < num_orbs:
        n_alpha += 1
    else:
        n_beta += 1
    if j < num_orbs:
        n_alpha += 1
    else:
        n_beta += 1
    if k < num_orbs:
        n_alpha += 1
    else:
        n_beta += 1
    if l < num_orbs:
        n_alpha += 1
    else:
        n_beta += 1
    if n_alpha % 2 != 0 or n_beta % 2 != 0:
        raise ValueError("Operator only implemented for spin conserving operators.")
    fac = 1
    if (k < num_orbs) == (l < num_orbs) and k < num_orbs and i >= num_orbs:
        fac *= -1
    if k > l:
        l, k = k, l
        fac *= -1
    if i > j:
        j, i = i, j
        fac *= -1
    if l < j:
        l, j = j, l
        fac *= -1
    if k < i:
        k, i = i, k
        fac *= -1
    # cnot ladder is easier to implement if the indices are sorted.
    i_z, k_z, j_z, l_z = np.sort((k, l, i, j))
    theta = 2 * theta * fac

    qc.cx(l, k)
    qc.cx(j, i)
    qc.cx(l, j)

    if l_z != j_z + 1:
        for t in range(i_z + 1, k_z - 1):
            qc.cx(t, t + 1)
        if i_z + 1 != k_z:  # and j+1 != k and k-1 != j+1:
            qc.cx(k_z - 1, j_z + 1)
        # if j+1 != k:
        for t in range(j_z + 1, l_z - 1):
            qc.cx(t, t + 1)
        qc.cz(l_z, l_z - 1)
    elif i_z != k_z - 1:
        for t in range(i_z + 1, k_z - 1):
            qc.cx(t, t + 1)
        qc.cz(l_z, k_z - 1)
    qc.x(k)
    qc.x(i)

    qc.ry(theta / 8, l)
    qc.h(k)
    qc.cx(l, k)
    qc.ry(-theta / 8, l)
    qc.h(i)
    qc.cx(l, i)
    qc.ry(theta / 8, l)
    qc.cx(l, k)
    qc.ry(-theta / 8, l)
    qc.h(j)
    qc.cx(l, j)
    qc.ry(theta / 8, l)
    qc.cx(l, k)
    qc.ry(-theta / 8, l)
    qc.cx(l, i)
    qc.ry(theta / 8, l)
    qc.h(i)
    qc.cx(l, k)
    qc.ry(-theta / 8, l)
    qc.h(k)
    qc.cx(l, j)
    qc.h(j)

    qc.x(k)
    qc.x(i)
    if l_z != j_z + 1:
        qc.cz(l_z, l_z - 1)
        for t in range(l_z - 1, j_z + 1, -1):
            qc.cx(t - 1, t)
        if i_z + 1 != k_z:
            qc.cx(k_z - 1, j_z + 1)
        for t in range(k_z - 1, i_z + 1, -1):
            qc.cx(t - 1, t)
    elif i_z != k_z - 1:
        qc.cz(l_z, k_z - 1)
        for t in range(k_z - 1, i_z + 1, -1):
            qc.cx(t - 1, t)
    qc.cx(l, j)
    qc.cx(l, k)
    qc.cx(j, i)
    return qc


def _sa_single_excitation_efficient(
    k: int, i: int, num_orbs: int, qc: QuantumCircuit, theta: Parameter | ParameterExpression
) -> QuantumCircuit:
    r"""Exact circuit for spin-adapted singlet single excitation.

    Implementation of the following operator,

    .. math::
       \boldsymbol{U} = \exp\left(\theta\left(\hat{E}_{ki} - \hat{E}_{ik}\right)\right)

    Implemented as,

    .. math::
       \boldsymbol{U} = \exp\left(\theta\left(\hat{a}^\dagger_{k,\alpha}\hat{a}_{i,\alpha} - \hat{a}^\dagger_{i,\alpha}\hat{a}_{k,\alpha}\right)\right)
                        \exp\left(\theta\left(\hat{a}^\dagger_{k,\beta}\hat{a}_{i,\beta} - \hat{a}^\dagger_{i,\beta}\hat{a}_{k,\beta}\right)\right)

    The factor :math:`1/\sqrt{2}` of the normalized spin-adapted operator is absorbed in :math:`\theta`.

    Args:
        k: Weakly occupied spatial orbital index.
        i: Strongly occupied spatial orbital index.
        num_orbs: Number of spatial orbitals.
        qc: Quantum circuit.
        theta: Circuit parameter.

    Returns:
        Single singlet spin-adapted excitation circuit.
    """
    qc = _single_excitation_efficient(alpha_idx(k, num_orbs), alpha_idx(i, num_orbs), qc, theta)
    qc = _single_excitation_efficient(beta_idx(k, num_orbs), beta_idx(i, num_orbs), qc, theta)
    return qc


def _single_excitation_trotter(
    i: int,
    a: int,
    num_orbs: int,
    qc: QuantumCircuit,
    theta: Parameter | ParameterExpression,
    mapper: FermionicMapper,
) -> QuantumCircuit:
    r"""Get single excitation as a trotterized fermionic operator.

    The Pauli strings from the mapped fermionic operator are sorted
    lexicographically to make the circuit shorter from gate cancellation.

    .. math::
        \boldsymbol{U} = \exp\left(\theta\left(\hat{a}^\dagger_a\hat{a}_i - \hat{a}^\dagger_i\hat{a}_a\right)\right)

    The exponential is approximated by a first-order Trotter expansion over the mapped Pauli strings,

    .. math::
        \boldsymbol{U} \approx \prod_k\exp\left(-\text{i}\theta f_k P_k\right),\qquad
        \hat{T} - \hat{T}^\dagger \rightarrow -\text{i}\sum_k f_k P_k

    Args:
        i: Strongly occupied spin orbital index.
        a: Weakly occupied spin orbital index.
        num_orbs: Number of spatial orbitals.
        qc: Quantum circuit.
        theta: Circuit parameter.
        mapper: Fermionic to qubit mapper.

    Returns:
        Trotterized fermionic single excitation circuit.
    """
    num_spin_orbs = 2 * num_orbs
    op = a_op_spin(a, True) * a_op_spin(i, False)
    T = op - op.dagger
    op_mapped = mapper.map(FermionicOp(T.get_qiskit_form(), num_spin_orbs))
    ops = np.array([str(pauli) for pauli in op_mapped.paulis])
    factors = np.array([(1.0j * x).real for x in op_mapped.coeffs])
    sort_idx = np.argsort(ops)
    ops = ops[sort_idx]
    factors = factors[sort_idx]
    num_qubits = qc.num_qubits
    for pauli, fac in zip(ops, factors):
        qc.append(
            PauliEvolutionGate(Pauli(pauli), fac * theta),
            np.linspace(0, num_qubits - 1, num_qubits, dtype=int).tolist(),
        )
    return qc


def _double_excitation_trotter(
    i: int,
    j: int,
    a: int,
    b: int,
    num_orbs: int,
    qc: QuantumCircuit,
    theta: Parameter | ParameterExpression,
    mapper: FermionicMapper,
) -> QuantumCircuit:
    r"""Get double excitation as a trotterized fermionic operator.

    The Pauli strings from the mapped fermionic operator are sorted
    lexicographically to make the circuit shorter from gate cancellation.

    .. math::
        \boldsymbol{U} = \exp\left(\theta\left(\hat{a}^\dagger_a\hat{a}^\dagger_b\hat{a}_j\hat{a}_i - \hat{a}^\dagger_i\hat{a}^\dagger_j\hat{a}_b\hat{a}_a\right)\right)

    The exponential is approximated by a first-order Trotter expansion over the mapped Pauli strings,

    .. math::
        \boldsymbol{U} \approx \prod_k\exp\left(-\text{i}\theta f_k P_k\right),\qquad
        \hat{T} - \hat{T}^\dagger \rightarrow -\text{i}\sum_k f_k P_k

    Args:
        i: Strongly occupied spin orbital index.
        j: Strongly occupied spin orbital index.
        a: Weakly occupied spin orbital index.
        b: Weakly occupied spin orbital index.
        num_orbs: Number of spatial orbitals.
        qc: Quantum circuit.
        theta: Circuit parameter.
        mapper: Fermionic to qubit mapper.

    Returns:
        Trotterized fermionic double excitation circuit.
    """
    num_spin_orbs = 2 * num_orbs
    ops = []
    factors = []
    op = a_op_spin(a, True) * a_op_spin(b, True) * a_op_spin(j, False) * a_op_spin(i, False)
    T = op - op.dagger
    op_mapped = mapper.map(FermionicOp(T.get_qiskit_form(), num_spin_orbs))
    ops = np.array([str(pauli) for pauli in op_mapped.paulis])
    factors = np.array([(1.0j * x).real for x in op_mapped.coeffs])
    sort_idx = np.argsort(ops)
    ops = ops[sort_idx]
    factors = factors[sort_idx]
    num_qubits = qc.num_qubits
    for pauli, fac in zip(ops, factors):
        qc.append(
            PauliEvolutionGate(Pauli(pauli), fac * theta),
            np.linspace(0, num_qubits - 1, num_qubits, dtype=int).tolist(),
        )
    return qc


def _sa_single_excitation_trotter(
    i: int,
    a: int,
    num_orbs: int,
    qc: QuantumCircuit,
    theta: Parameter | ParameterExpression,
    mapper: FermionicMapper,
) -> QuantumCircuit:
    r"""Get spin-adapted singlet single excitation as a trotterized fermionic operator.

    .. math::
        \boldsymbol{U} = \exp\left(\theta\left(\hat{E}_{ai} - \hat{E}_{ia}\right)\right)

    The alpha and beta parts are applied one after the other, see _single_excitation_trotter.

    Args:
        i: Strongly occupied spatial orbital index.
        a: Weakly occupied spatial orbital index.
        num_orbs: Number of spatial orbitals.
        qc: Quantum circuit.
        theta: Circuit parameter.
        mapper: Fermionic to qubit mapper.

    Returns:
        Trotterized fermionic spin-adapted singlet single excitation circuit.
    """
    qc = _single_excitation_trotter(
        alpha_idx(i, num_orbs), alpha_idx(a, num_orbs), num_orbs, qc, theta, mapper
    )
    qc = _single_excitation_trotter(beta_idx(i, num_orbs), beta_idx(a, num_orbs), num_orbs, qc, theta, mapper)
    return qc


def upslayout2circuit(
    upslayout: UpsStructure, num_orbs: int, mapper: FermionicMapper
) -> tuple[QuantumCircuit, dict[str, int]]:
    r"""Convert a unitary product state wavefunction to a circuit representation.

    .. math::
        \boldsymbol{U} = \prod_{i=N}^{1}\exp\left(\theta_i\left(\hat{T}_i - \hat{T}_i^\dagger\right)\right)

    Args:
        upslayout: Unitary product state layout.
        num_orbs: Number of spatial orbitals.
        mapper: Fermionic to qubit mapper.

    Returns:
        Qiskit circuit representation of wavefunction.
    """
    grad_param_R = {}
    idx = 0
    qc = HartreeFock(num_orbs, (0, 0), mapper)  # empty circuit with qubit number based on mapper
    for exc_type, exc_indices in zip(upslayout.excitation_operator_type, upslayout.excitation_indices):
        if exc_type == "single":
            (i, a) = exc_indices
            qc = single_excitation(i, a, num_orbs, qc, Parameter(f"p{idx:09d}"), mapper)
            grad_param_R[f"p{idx:09d}"] = 2
            idx += 1
        elif exc_type == "double":
            (i, j, a, b) = exc_indices
            qc = double_excitation(i, j, a, b, num_orbs, qc, Parameter(f"p{idx:09d}"), mapper)
            grad_param_R[f"p{idx:09d}"] = 2
            idx += 1
        elif exc_type == "sa_single":
            (i, a) = exc_indices
            qc = sa_single_excitation(i, a, num_orbs, qc, Parameter(f"p{idx:09d}"), mapper)
            grad_param_R[f"p{idx:09d}"] = 4
            idx += 1
        else:
            raise ValueError(f"Got unknown excitation type: {exc_type}")
    return qc, grad_param_R
