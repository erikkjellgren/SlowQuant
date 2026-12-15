r"""Fermionic operators as sums of normal-ordered strings.

An operator is held as a dictionary of normal-ordered strings and their factors, see
FermionicOperator. Products are taken by Wick's theorem, which is what keeps that form closed
under multiplication, and the two places where the representation is subtle are:

#. **Normal ordering and sorting.** Each half of a key is sorted descending and lists its
   operators in written order, left to right, so the key ((5, 1), (4, 0)) is the string
   :math:`\hat{a}^\dagger_5\hat{a}^\dagger_1\hat{a}_4\hat{a}_0`. Anything building a key by
   hand has to sort it the same way, with the sign of the permutation, or the dictionary
   silently gains terms.

#. **Folding.** The inactive orbitals are doubly occupied and the virtual ones empty in both bra
   and ket, so an expectation value only needs the active part of the operator,

   .. math::
       \left<0\left|\hat{O}\right|0\right>
           = \left<I\left|\hat{O}_I\right|I\right>
             \left<A\left|\hat{O}_A\right|A\right>
             \left<V\left|\hat{O}_V\right|V\right>

   up to the phase from moving the active operators past the occupied inactive ones. Folding
   evaluates the inactive and virtual parts to that phase or to zero and remaps the active
   indices to start at zero, so a folded operator is valid only as the last step: build the
   product first, fold last. See fold_fermionic_string and FermionicOperator.get_folded_operator.

Spin-orbital indices are in the alpha/beta-blocked ordering, see spin_ordering.
"""

from __future__ import annotations

import copy
import itertools
import re
from collections import defaultdict
from collections.abc import Generator

from slowquant.unitary_coupled_cluster.spin_ordering import alpha_idx, beta_idx


def operator_to_qiskit_key(operator_string: tuple[tuple[int, ...], tuple[int, ...]]) -> str:
    """Make key string to index a fermionic operator in a dict structure.

    SlowQuant and Qiskit Nature use the same alpha/beta-blocked ordering of the spin orbitals,
    so the indices carry over unchanged.

    Args:
        operator_string: Fermionic operators.

    Returns:
        Dictionary key.
    """
    op_key = ""
    for a in operator_string[0]:
        op_key += f" +_{a}"
    for a in operator_string[1]:
        op_key += f" -_{a}"
    return op_key[1:]


def structured_sort(
    left_list: tuple[int, ...] | list[int], right_list: tuple[int, ...] | list[int]
) -> tuple[list[int], int]:
    """Merge two lists into one new sorted list, and count number of phase changes.

    It is assumed that both lists are already sorted.

    Args:
        left_list: Left-side list, sorted descending.
        right_list: Right-side list, sorted descending.

    Returns:
        New merged and sorted list, and number of phase changes.
    """
    sorted_list: list[int] = []
    left_len = len(left_list)
    right_len = len(right_list)
    left = 0
    right = 0
    phase_changes = 0
    # Linear-time merge using local variables and a bound-checked loop
    if left_len == 0:
        sorted_list.extend(right_list[right:])
    elif right_len == 0:
        sorted_list.extend(left_list[left:])
    else:
        while True:
            if left_list[left] > right_list[right]:
                sorted_list.append(left_list[left])
                left += 1
                if left == left_len:
                    sorted_list.extend(right_list[right:])
                    break
            else:
                sorted_list.append(right_list[right])
                phase_changes += left_len - left
                right += 1
                if right == right_len:
                    sorted_list.extend(left_list[left:])
                    break
    return sorted_list, phase_changes


def do_product_extended_normal_ordering(
    fermistring1: tuple[tuple[int, ...], tuple[int, ...]],
    fermistring2: tuple[tuple[int, ...], tuple[int, ...]],
    dagger1_set: set[int],
    dagger2_set: set[int],
    nondagger1_set: set[int],
    nondagger2_set: set[int],
) -> Generator[tuple[tuple[tuple[int, ...], tuple[int, ...]], int], None, None]:
    r"""Generate all fermistrings from the product of two fermistrings.

    In the following text by contraction it is meant that,

    .. math::
        \left\{\hat{a}^\dagger_p,\hat{a}_q\right\} = \delta_{pq}

    The contraction term is the extra term that comes when :math:`p=q`.
    aX, cX denote the annihilation and creation part of fermistringX.

    Takes as input two fermistrings that are already assumed to be sorted.
    If a1 has no index overlap with c2, then strings are sorted as follows,

    a) Screen out strings that give zero, if there is index overlap in a1 and a2, or, c1 and c2.

    b) Switch around a1 and c2, as there are no overlapping indices, a contraction cannot occur.
       The phase multiplier is 1 if a1 or c2 is of even length, and, is -1 if both are of odd length.

    c) The new fermistring now has the form, ((c1 * c2, a1 * a2)).
       The strings 'c1 * c2' and 'a1 * a2' are now sorted using insertion sort.

    If the annihilation part of fermistring1 has index overlap with the creation part of fermistring2,
    then strings are sorted as follows,

    x) Apply Wick's theorem to generate all possible contractions giving cK and aK, originating from a1 * c2.

    y) Screen out strings that give zero, if there is index overlap in a2 and aK, or, c1 and cK.

    z) Create new strings of the form, ((c1 * cK, aK * a2)).
       The strings 'c1 * cK' and 'aK * a2' are now sorted using insertion sort.

    Args:
        fermistring1: Left-side fermistring, tuple of creation string and annihilation string.
        fermistring2: Right-side fermistring, tuple of creation string and annihilation string.
        dagger1_set: Left-side dagger idx set.
        dagger2_set: Right-side dagger idx set.
        nondagger1_set: Left-side non-dagger idx set.
        nondagger2_set: Right-side non-dagger idx set.

    Returns:
        Creation string, annihilation string, and phase.
    """
    if nondagger1_set.isdisjoint(dagger2_set):
        # No index overlap between non-dagger left-side and dagger right-side.
        if not dagger1_set.isdisjoint(dagger2_set):
            # Same index creation operator.
            return
        elif not nondagger1_set.isdisjoint(nondagger2_set):
            # Same index annihilation operator.
            return
        phase_changes = 0
        if len(fermistring1[1]) % 2 != 0 and len(fermistring2[0]) % 2 != 0:
            # Only phase change if both are an odd length.
            phase_changes += 1
        # Sort the dagger part
        dagger_list, pc = structured_sort(fermistring1[0], fermistring2[0])
        phase_changes += pc
        # Sort non-dagger part
        nondagger_list, pc = structured_sort(fermistring1[1], fermistring2[1])
        phase_changes += pc
        phase = 1 - 2 * (phase_changes & 1)
        yield (tuple(dagger_list), tuple(nondagger_list)), phase
    else:
        overlap_idxs = nondagger1_set.intersection(dagger2_set)
        for k in range(0, len(overlap_idxs) + 1):
            # Wick's theorem, can loop over all possible contractions.
            for contract_idxs in itertools.combinations(overlap_idxs, k):
                nondagger_tmp = list(fermistring1[1])
                dagger_tmp = list(fermistring2[0])
                phase_changes = 0
                for contract_idx in contract_idxs:
                    nondagger_loc = nondagger_tmp.index(contract_idx)
                    dagger_loc = dagger_tmp.index(contract_idx)
                    # Get phase from moving nondagger to the right, and dagger to the left.
                    phase_changes += len(nondagger_tmp) - 1 - nondagger_loc + dagger_loc
                    # Remove index (contraction)
                    nondagger_tmp.pop(nondagger_loc)
                    dagger_tmp.pop(dagger_loc)
                if len(nondagger_tmp) % 2 == 1 and len(dagger_tmp) % 2 == 1:
                    # Get phase from changing order of nondagger and dagger block.
                    phase_changes += 1
                dagger_tmp_set = set(dagger_tmp)
                nondagger_tmp_set = set(nondagger_tmp)
                if not dagger1_set.isdisjoint(dagger_tmp_set):
                    # Same index creation operator.
                    continue
                elif not nondagger_tmp_set.isdisjoint(nondagger2_set):
                    # Same index annihilation operator.
                    continue
                # Sort the dagger part
                dagger_list, pc = structured_sort(fermistring1[0], dagger_tmp)
                phase_changes += pc
                # Sort non-dagger part
                nondagger_list, pc = structured_sort(nondagger_tmp, fermistring2[1])
                phase_changes += pc
                phase = 1 - 2 * (phase_changes & 1)
                yield (tuple(dagger_list), tuple(nondagger_list)), phase


def do_product_extended_normal_ordering_rankreduction(
    fermistring1: tuple[tuple[int, ...], tuple[int, ...]],
    fermistring2: tuple[tuple[int, ...], tuple[int, ...]],
    dagger1_set: set[int],
    dagger2_set: set[int],
    nondagger1_set: set[int],
    nondagger2_set: set[int],
) -> Generator[tuple[tuple[tuple[int, ...], tuple[int, ...]], int], None, None]:
    """Generate all fermistrings from the product of two fermistrings with the assumption of rank reduction, e.g. a fermistring product from a commutator.

    Takes as input two fermistrings that are already assumed to be sorted.
    If a1 has no index overlap with c2, then rank reduction cannot happen and the term is skipped

    If the annihilation part of fermistring1 has index overlap with the creation part of fermistring2,
    then strings are sorted as follows,

    x) Apply Wick's theorem to generate all possible contractions giving cK and aK, originating from a1 * c2.

    y) Screen out strings that have not been rank reduced.
       Screen out strings that give zero, if there is index overlap in a2 and aK, or, c1 and cK.

    z) Create new strings of the form, ((c1 * cK, aK * a2)).
       The strings 'c1 * cK' and 'aK * a2' are now sorted using insertion sort.

    Args:
        fermistring1: Left-side fermistring, tuple of creation string and annihilation string.
        fermistring2: Right-side fermistring, tuple of creation string and annihilation string.
        dagger1_set: Left-side dagger idx set.
        dagger2_set: Right-side dagger idx set.
        nondagger1_set: Left-side non-dagger idx set.
        nondagger2_set: Right-side non-dagger idx set.

    Returns:
        Creation string, annihilation string, and phase.
    """
    if nondagger1_set.isdisjoint(dagger2_set):
        # If there is no overlap in indices, then there can be no rank reduction.
        # The term can be skipped.
        return
    overlap_idxs = nondagger1_set.intersection(dagger2_set)
    # k = 0, is the case without rank-reduction, this case does not contribute.
    for k in range(1, len(overlap_idxs) + 1):
        # Wick's theorem, can loop over all possible contractions.
        for contract_idxs in itertools.combinations(overlap_idxs, k):
            nondagger_tmp = list(fermistring1[1])
            dagger_tmp = list(fermistring2[0])
            phase_changes = 0
            for contract_idx in contract_idxs:
                nondagger_loc = nondagger_tmp.index(contract_idx)
                dagger_loc = dagger_tmp.index(contract_idx)
                # Get phase from moving nondagger to the right, and dagger to the left.
                phase_changes += len(nondagger_tmp) - 1 - nondagger_loc + dagger_loc
                # Remove index (contraction)
                nondagger_tmp.pop(nondagger_loc)
                dagger_tmp.pop(dagger_loc)
            if len(nondagger_tmp) % 2 == 1 and len(dagger_tmp) % 2 == 1:
                # Get phase from changing order of nondagger and dagger block.
                phase_changes += 1
            dagger_tmp_set = set(dagger_tmp)
            nondagger_tmp_set = set(nondagger_tmp)
            if not dagger1_set.isdisjoint(dagger_tmp_set):
                # Same index creation operator.
                continue
            elif not nondagger_tmp_set.isdisjoint(nondagger2_set):
                # Same index annihilation operator.
                continue
            # Sort the dagger part
            dagger_list, pc = structured_sort(fermistring1[0], dagger_tmp)
            phase_changes += pc
            # Sort non-dagger part
            nondagger_list, pc = structured_sort(nondagger_tmp, fermistring2[1])
            phase_changes += pc
            phase = 1 - 2 * (phase_changes & 1)
            yield (tuple(dagger_list), tuple(nondagger_list)), phase


def fold_fermionic_string(
    op_key: tuple[tuple[int, ...], tuple[int, ...]],
    num_inactive_orbs: int,
    num_active_orbs: int,
    num_virtual_orbs: int,
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], int] | None:
    r"""Fold one fermionic string into the active space.

    The inactive orbitals are doubly occupied and the virtual ones empty in both bra and ket, so
    of the three spaces in

    .. math::
        \hat{O} = \hat{O}_I\otimes\hat{O}_A\otimes\hat{O}_V

    only the active part survives as an operator. Any virtual index kills the string, an
    inactive index must be put back where it was found, and what is left is the active string
    with the phase from moving its operators past the occupied inactive ones. The active indices
    are remapped so that the first active orbital is index zero.

    See FermionicOperator.get_folded_operator for the expectation value this makes possible.

    Args:
        op_key: Fermionic string, tuple of creation and annihilation spin-orbital indices.
        num_inactive_orbs: Number of spatial inactive orbitals.
        num_active_orbs: Number of spatial active orbitals.
        num_virtual_orbs: Number of spatial virtual orbitals.

    Returns:
        Active string and its phase, or None if the string folds to zero.
    """
    dagger_string, nondagger_string = op_key
    num_orbs = num_inactive_orbs + num_active_orbs + num_virtual_orbs
    # Occupation mask of the inactive spin orbitals, which are filled in both bra and ket.
    # Spin-orbital index i is bit i here, this mask is local to the folding.
    inactive_filled = 0
    for p in range(num_inactive_orbs):
        inactive_filled |= 1 << alpha_idx(p, num_orbs)
        inactive_filled |= 1 << beta_idx(p, num_orbs)
    phase_changes = 0
    inactive_occ = inactive_filled
    # Net number of active alpha electrons added so far by the operators applied.
    active_alpha_change = 0
    active_dagger: list[int] = []
    active_nondagger: list[int] = []
    is_zero = False
    # Apply the operators right to left, as they act on the ket. The string is normal
    # ordered, so the non-dagger block goes first and the dagger block after it. Within
    # a block the indices are sorted descending, so reversed() is application order.
    for dagger, block, active_block in (
        (False, nondagger_string, active_nondagger),
        (True, dagger_string, active_dagger),
    ):
        for orb_idx in reversed(block):
            spatial_idx = orb_idx % num_orbs
            if spatial_idx >= num_inactive_orbs + num_active_orbs:
                # Any virtual index makes the operator evaluate to zero, the virtual
                # orbitals are empty in both bra and ket.
                is_zero = True
                break
            # Phase from the inactive orbitals the operator has to be moved past. The
            # active orbitals below it are left to the folded operator itself, which
            # sees them in the active-space determinant and counts the same number.
            phase_changes += (inactive_occ & ((1 << orb_idx) - 1)).bit_count()
            if spatial_idx < num_inactive_orbs:
                if orb_idx >= num_orbs:
                    # Every alpha orbital lies below an inactive beta one, so this
                    # operator also has to be moved past the active alpha electrons.
                    # Their number at the start of the string is a constant of the CI
                    # space and drops out, the inactive operators pair up so an even
                    # number of them are beta. What is left is how the operators
                    # applied so far changed that number.
                    phase_changes += active_alpha_change
                orb_bit = 1 << orb_idx
                if dagger == bool(inactive_occ & orb_bit):
                    # Creating an occupied or annihilating an empty inactive orbital.
                    is_zero = True
                    break
                inactive_occ ^= orb_bit
            elif orb_idx < num_orbs:
                # Active alpha, remapped to the first block of the active space.
                active_block.append(spatial_idx - num_inactive_orbs)
                active_alpha_change += 1 if dagger else -1
            else:
                # Active beta, remapped to the second block of the active space.
                active_block.append(num_active_orbs + spatial_idx - num_inactive_orbs)
        if is_zero:
            break
    # The inactive orbitals must be left as they were found.
    if is_zero or inactive_occ != inactive_filled:
        return None
    sign = 1 - 2 * (phase_changes & 1)
    # Back to written order. The active remapping is monotonic, so each block keeps the
    # descending order the unfolded string had.
    return (tuple(active_dagger[::-1]), tuple(active_nondagger[::-1])), sign


def commutator_multiply(A: FermionicOperator, B: FermionicOperator) -> FermionicOperator:
    r"""Calculates the commutator between two fermionic operators.

    .. math::
        \hat{O} = \left[\hat{A}, \hat{B}\right]

    This function exploits that if either :math:`\hat{A}` or :math:`\hat{B}` has an even number of operators,
    then rank reduction will happen.
    All terms where len(O) = len(A) + len(B) can be screened out early.

    Args:
        A: Fermionic operator.
        B: Fermionic operator.

    Returns:
        Resulting fermionic operator.
    """
    operators: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = defaultdict(float)
    # Iterate over all strings in both FermionicOperators
    for op_key1, fac1 in B.operators.items():
        dagger1_set, nondagger1_set = B.operator_sets(op_key1)
        for op_key2, fac2 in A.operators.items():
            fac = fac1 * fac2
            if abs(fac) < 10**-14:
                continue
            dagger2_set, nondagger2_set = A.operator_sets(op_key2)
            if (len(dagger1_set) + len(nondagger1_set)) % 2 == 0 or (
                len(dagger2_set) + len(nondagger2_set)
            ) % 2 == 0:
                # If number of operators is even, then there is rank reduction.
                for op_key, phase in do_product_extended_normal_ordering_rankreduction(
                    op_key2, op_key1, dagger2_set, dagger1_set, nondagger2_set, nondagger1_set
                ):
                    operators[op_key] += fac * phase
                for op_key, phase in do_product_extended_normal_ordering_rankreduction(
                    op_key1, op_key2, dagger1_set, dagger2_set, nondagger1_set, nondagger2_set
                ):
                    operators[op_key] -= fac * phase
            else:
                # Default to normal multiplication.
                for op_key, phase in do_product_extended_normal_ordering(
                    op_key2, op_key1, dagger2_set, dagger1_set, nondagger2_set, nondagger1_set
                ):
                    operators[op_key] += fac * phase
                for op_key, phase in do_product_extended_normal_ordering(
                    op_key1, op_key2, dagger1_set, dagger2_set, nondagger1_set, nondagger2_set
                ):
                    operators[op_key] -= fac * phase
    operators = {op: fac for op, fac in operators.items() if abs(fac) >= 1e-14}
    return FermionicOperator(operators)


class FermionicOperator:
    r"""Fermionic operator as a sum of normal-ordered strings with a factor each.

    .. math::
        \hat{O} = \sum_t c_t\,\hat{a}^\dagger_{p_1}\cdots\hat{a}^\dagger_{p_m}
                          \hat{a}_{q_1}\cdots\hat{a}_{q_n},\qquad
        p_1 > \dots > p_m,\quad q_1 > \dots > q_n

    Each string is a key of operators, the tuple
    :math:`\left(\left(p_1,\dots,p_m\right),\left(q_1,\dots,q_n\right)\right)`, and its factor
    is the value. The indices are spin-orbital indices in the alpha/beta-blocked ordering, see
    spin_ordering.

    Two invariants make the dictionary well defined, and breaking either of them adds terms
    silently rather than raising:

    #. Each half of a key is sorted **descending**, with the sign of the permutation taken into
       the factor. Two spellings of the same string must produce the same key, or they stop
       combining in the dictionary.
    #. The tuple order is the written order, left to right. Acting on a ket the operators
       apply right to left, which is how fold_fermionic_string walks them. The state-vector
       kernels apply each block in stored order instead, which reverses both blocks and so
       gives the same phase for any string with as many creation as annihilation operators,
       see spin_factorized_algebra.build_spin_excitation_map.

    Products are taken by Wick's theorem and the result is put back in this form, see
    do_product_extended_normal_ordering, so the class is closed under multiplication. Folding
    into the active space is not: a folded operator is only valid as the last step, see
    get_folded_operator.
    """

    __slots__ = ("_operator_sets", "operators")

    def __init__(
        self,
        annihilation_operator: dict[tuple[tuple[int, ...], tuple[int, ...]], float],
    ) -> None:
        """Initialize fermionic operator class.

        Fermionic operators are defined via an annihilation_operator dictionary where each entry is one of the annihilation operators.
        Each entry is a tuple (key) of an integer (spin orbital index) and a bool (dagger/not dagger)
        which defines the keys and a float (value) that is the factor in front of the annihilation string.

        Args:
            annihilation_operator: Annihilation operator.
        """
        if isinstance(annihilation_operator, dict):
            self.operators = annihilation_operator
            self._operator_sets: (
                dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[set[int], set[int]]] | None
            ) = None
        else:
            raise ValueError(f"Could not assign operator of {type(annihilation_operator)}.")

    def operator_sets(self, key: tuple[tuple[int, ...], tuple[int, ...]]) -> tuple[set[int], set[int]]:
        """Get set representation of fermionic string.

        Args:
            key: Fermionic string.

        Returns:
            Set of creation operators and set of annihilation operators.
        """
        if self._operator_sets is None:
            self._operator_sets = {}
            for op_key in self.operators:
                self._operator_sets[op_key] = (set(op_key[0]), set(op_key[1]))
        return self._operator_sets[key]

    def __add__(self, fermistring: FermionicOperator) -> FermionicOperator:
        """Addition of two fermionic operators.

        Args:
            fermistring: Fermionic operator.

        Returns:
            New fermionic operator.
        """
        # Combine annihilation string entries of two FermionicOperators.
        operators = copy.copy(self.operators)
        for op_key, fac in fermistring.operators.items():
            if op_key in operators.keys():
                operators[op_key] += fac
                if abs(operators[op_key]) < 10**-14:
                    del operators[op_key]
            else:
                operators[op_key] = fac
        return FermionicOperator(operators)

    def __iadd__(self, fermistring: FermionicOperator) -> FermionicOperator:
        """In-place addition of two fermionic operators.

        Args:
            fermistring: Fermionic operator.

        Returns:
            Updated fermionic operator.
        """
        for op_key, fac in fermistring.operators.items():
            if op_key in self.operators.keys():
                self.operators[op_key] += fac
                if abs(self.operators[op_key]) < 10**-14:
                    del self.operators[op_key]
            else:
                self.operators[op_key] = fac
                self._operator_sets = None
        return self

    def __sub__(self, fermistring: FermionicOperator) -> FermionicOperator:
        """Subtraction of two fermionic operators.

        Args:
            fermistring: Fermionic operator.

        Returns:
            New fermionic operator.
        """
        # Combine annihilation string entries of two FermionicOperators with relevant sign flip.
        operators = copy.copy(self.operators)
        for op_key, fac in fermistring.operators.items():
            if op_key in operators.keys():
                operators[op_key] -= fac
                if abs(operators[op_key]) < 10**-14:
                    del operators[op_key]
            else:
                operators[op_key] = -fac
        return FermionicOperator(operators)

    def __isub__(self, fermistring: FermionicOperator) -> FermionicOperator:
        """In-place subtraction of two fermionic operators.

        Args:
            fermistring: Fermionic operator.

        Returns:
            Updated fermionic operator.
        """
        # Combine annihilation string entries of two FermionicOperators with relevant sign flip.
        for op_key, fac in fermistring.operators.items():
            if op_key in self.operators.keys():
                self.operators[op_key] -= fac
                if abs(self.operators[op_key]) < 10**-14:
                    del self.operators[op_key]
            else:
                self.operators[op_key] = -fac
                self._operator_sets = None
        return self

    def __mul__(self, fermistring: FermionicOperator | float | int) -> FermionicOperator:
        """Multiplication of two fermionic operators.

        Args:
            fermistring: Fermionic operator.

        Returns:
            New fermionic operator.
        """
        if type(fermistring) in (float, int):
            operators = copy.copy(self.operators)
            for op_key in self.operators.keys():
                # The name fermistring is misleading here.
                operators[op_key] *= fermistring  # type: ignore
        elif type(fermistring) is FermionicOperator:
            operators = defaultdict(float)
            # Iterate over all strings in both FermionicOperators
            for op_key1, fac1 in fermistring.operators.items():
                dagger1_set, nondagger1_set = fermistring.operator_sets(op_key1)
                for op_key2, fac2 in self.operators.items():
                    fac = fac1 * fac2
                    if abs(fac) < 10**-14:
                        continue
                    dagger2_set, nondagger2_set = self.operator_sets(op_key2)
                    # Build new strings and factors via normal ordering of product of two strings
                    for op_key, phase in do_product_extended_normal_ordering(
                        op_key2, op_key1, dagger2_set, dagger1_set, nondagger2_set, nondagger1_set
                    ):
                        operators[op_key] += fac * phase
        else:
            raise TypeError(f"Got unknown type of fermistring: {type(fermistring)}")
        operators = {op: fac for op, fac in operators.items() if abs(fac) >= 1e-14}
        return FermionicOperator(operators)

    def __imul__(self, fermistring: FermionicOperator | float | int) -> FermionicOperator:
        """In-place multiplication of two fermionic operators.

        Args:
            fermistring: Fermionic operator.

        Returns:
            Updated fermionic operator.
        """
        if type(fermistring) in (float, int):
            for op_key in self.operators.keys():
                # The name fermistring is misleading here.
                self.operators[op_key] *= fermistring  # type: ignore
            self.operators = {op: fac for op, fac in self.operators.items() if abs(fac) >= 1e-14}
        elif type(fermistring) is FermionicOperator:
            operators: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = defaultdict(float)
            # Iterate over all strings in both FermionicOperators
            for op_key1, fac1 in fermistring.operators.items():
                dagger1_set, nondagger1_set = fermistring.operator_sets(op_key1)
                for op_key2, fac2 in self.operators.items():
                    fac = fac1 * fac2
                    if abs(fac) < 10**-14:
                        continue
                    dagger2_set, nondagger2_set = self.operator_sets(op_key2)
                    # Build new strings and factors via normal ordering of product of two strings
                    for op_key, phase in do_product_extended_normal_ordering(
                        op_key2, op_key1, dagger2_set, dagger1_set, nondagger2_set, nondagger1_set
                    ):
                        operators[op_key] += fac * phase
            self.operators = {op: fac for op, fac in operators.items() if abs(fac) >= 1e-14}
            self._operator_sets = None
        else:
            raise TypeError(f"Got unknown type of fermistring: {type(fermistring)}")
        return self

    def __rmul__(self, number: float) -> FermionicOperator:
        """Multiplication of number with fermionic operator.

        Args:
            number: Number.

        Returns:
            New fermionic operator.
        """
        operators = {op: fac * number for op, fac in self.operators.items() if abs(fac * number) >= 1e-14}
        return FermionicOperator(operators)

    def __neg__(self) -> FermionicOperator:
        """Negate the factors in a fermionic operator.

        Returns:
            New fermionic operator.
        """
        operators = {op: -fac for op, fac in self.operators.items()}
        return FermionicOperator(operators)

    @property
    def dagger(self) -> FermionicOperator:
        r"""Complex conjugation of fermionic operator.

        After daggering, the operator blocks need to be reversed.
        This gives a number of phase changes that follows a shifted triangular number sequence,

        .. math::
            \Gamma = (-1)^{k(k-1)/2 + l(l-1)/2}

        with :math:`k` being the number of creation operators and :math:`l` the number of annihilation operators.

        Returns:
            New fermionic operator.
        """
        operators = {}
        for op_key, fac in self.operators.items():
            k = len(op_key[1])
            l = len(op_key[0])
            phase_changes = (k * k - k + l * l - l) // 2
            sign = 1 - 2 * (phase_changes & 1)
            operators[(op_key[1], op_key[0])] = fac * sign
        return FermionicOperator(operators)

    @property
    def operator_count(self) -> dict[int, int]:
        """Count number of operators of different lengths.

        Returns:
            Number of operators of every length.
        """
        op_count = {}
        for op_key in self.operators.keys():
            op_length = len(op_key[0]) + len(op_key[1])
            if op_length not in op_count:
                op_count[op_length] = 1
            else:
                op_count[op_length] += 1
        return op_count

    @property
    def operators_readable(self) -> dict[str, float]:
        """Get the operator in human-readable format.

        Returns:
            Operator in human-readable format.
        """
        operator = {}
        for (dagger_string, nondagger_string), fac in self.operators.items():
            op_key = ""
            for a in dagger_string:
                op_key += f"c{a}"
            for a in nondagger_string:
                op_key += f"a{a}"
            operator[op_key] = fac
        return operator

    def get_qiskit_form(self) -> dict[str, float]:
        """Get fermionic operator in Qiskit form.

        Both use alpha/beta-blocked spin-orbital ordering, so only the key format changes.

        Returns:
            Fermionic operators in Qiskit form.
        """
        qiskit_form = {}
        for op_key in self.operators.keys():
            qiskit_form[operator_to_qiskit_key(op_key)] = self.operators[op_key]
        return qiskit_form

    def get_folded_operator(
        self, num_inactive_orbs: int, num_active_orbs: int, num_virtual_orbs: int
    ) -> FermionicOperator:
        r"""Get folded operator.

        Operator is split into spaces

        .. math::
            \hat{O} = \hat{O}_I\otimes \hat{O}_A\otimes \hat{O}_V

        giving the expectation values as

        .. math::
            \left<0\left(\boldsymbol{\theta}\right)\left|\hat{O}\right|0\left(\boldsymbol{\theta}\right)\right>
            = \left<I\left|\hat{O}_{I}\right|I\right>\otimes \left<A\left(\boldsymbol{\theta}\right)\left|\hat{O}_{A}\right|A\left(\boldsymbol{\theta}\right)\right>
                \otimes\left<V\left|\hat{O}_{V}\right|V\right>

        where the inactive and virtual parts follow simple annihilation operator arguments, leaving just the active part.

        Warning, multiplication of folded operators might give wrong operators.
        (I have not quite figured out a good programming structure that will not allow multiplication after folding)

        Note that the indices of the folded operator are remapped, such that idx=0 is the first index in the active space.

        Args:
            num_inactive_orbs: Number of spatial inactive orbitals.
            num_active_orbs: Number of spatial active orbitals.
            num_virtual_orbs: Number of spatial virtual orbitals.

        Returns:
           Folded fermionic operator.
        """
        operators: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
        for op_key, coeff in self.operators.items():
            folded = fold_fermionic_string(op_key, num_inactive_orbs, num_active_orbs, num_virtual_orbs)
            if folded is None:
                continue
            active_op, sign = folded
            if active_op in operators:
                operators[active_op] += sign * coeff
            else:
                operators[active_op] = sign * coeff
        return FermionicOperator(operators)

    def get_info(self) -> tuple[list[list[int]], list[list[int]], list[float]]:
        """Return operator excitation in ordered strings with coefficient.

        Returns:
            Annihilation indices, creation indices, and coefficient of every string.
        """
        operator = self.operators_readable
        excitations = list(operator.keys())
        coefficients = list(operator.values())
        creation = []
        annihilation = []
        for op_string in excitations:
            numbers = re.findall(r"\d+", op_string)
            numbers = [int(num) for num in numbers]
            midpoint = len(numbers) // 2
            c = numbers[:midpoint]
            a = numbers[midpoint:]
            creation.append(c)
            annihilation.append(a)
        return annihilation, creation, coefficients
