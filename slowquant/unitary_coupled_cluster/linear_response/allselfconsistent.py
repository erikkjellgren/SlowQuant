import numpy as np

from slowquant.molecularintegrals.integralfunctions import (
    one_electron_integral_transform,
)
from slowquant.unitary_coupled_cluster.ci_spaces import (
    CI_Info,
    get_indexing_extended,
)
from slowquant.unitary_coupled_cluster.fermionic_operator import FermionicOperator
from slowquant.unitary_coupled_cluster.linear_response.lr_baseclass import (
    LinearResponseBaseClass,
)
from slowquant.unitary_coupled_cluster.operator_state_algebra import (
    expectation_value,
    propagate_state,
)
from slowquant.unitary_coupled_cluster.operators import (
    Epq,
    hamiltonian_2i_2a,
    one_elec_op_0i_0a,
    one_elec_op_1i_1a,
)
from slowquant.unitary_coupled_cluster.spin_ordering import det_interleaved_to_blocked
from slowquant.unitary_coupled_cluster.ucc_wavefunction import WaveFunctionUCC
from slowquant.unitary_coupled_cluster.ups_wavefunction import WaveFunctionUPS
from slowquant.unitary_coupled_cluster.util import UccStructure, UpsStructure


class LinearResponse(LinearResponseBaseClass):
    index_info_extended: tuple[CI_Info, list[float], UpsStructure] | tuple[CI_Info, list[float], UccStructure]

    def __init__(
        self,
        wave_function: WaveFunctionUCC | WaveFunctionUPS,
        excitations: str,
    ) -> None:
        r"""Initialize linear response by calculating the needed matrices.

        The working equations of the matrix elements are,

        .. math::
            \begin{align}
            A_{IJ}^{qq} &= \left<\text{CSF}\left|\hat{q}_I^\dagger \boldsymbol{U}^\dagger \hat{H} \boldsymbol{U} \hat{q}_J\right|\text{CSF}\right>\\
            &\quad - \frac{1}{2}\left<\text{CSF}\left|\hat{q}_I^\dagger \hat{q}_J \boldsymbol{U}^\dagger \hat{H}\right|0\right>\\
            &\quad - \frac{1}{2}\left<0\left|\hat{H} \boldsymbol{U} \hat{q}_I^\dagger \hat{q}_J\right|\text{CSF}\right>\\
            B_{IJ}^{qq} &= -\left<\text{CSF}\left|\hat{q}_I^\dagger \hat{q}_J^\dagger \boldsymbol{U}^\dagger \hat{H}\right|0\right>\\
            \Sigma_{IJ}^{qq} &= \delta_{IJ}\\
            A_{IJ}^{Gq} &= \left<\text{CSF}\left|\hat{G}_I^\dagger \boldsymbol{U}^\dagger \hat{H} \boldsymbol{U} \hat{q}_J\right|\text{CSF}\right>\\
            B_{IJ}^{Gq} &= -\frac{1}{2}\left<\text{CSF}\left|\hat{G}_I^\dagger \hat{q}_J^\dagger \boldsymbol{U}^\dagger \hat{H}\right|0\right>\\
            &\quad - \frac{1}{2}\left<\text{CSF}\left|\hat{q}_J^\dagger \hat{G}_I^\dagger \boldsymbol{U}^\dagger \hat{H}\right|0\right>\\
            A_{IJ}^{GG} &= \left<\text{CSF}\left|\hat{G}_I^\dagger \boldsymbol{U}^\dagger \hat{H} \boldsymbol{U} \hat{G}_J\right|\text{CSF}\right>\\
            &\quad - \frac{1}{2}\left<\text{CSF}\left|\hat{G}_I^\dagger \hat{G}_J \boldsymbol{U}^\dagger \hat{H}\right|0\right>\\
            &\quad - \frac{1}{2}\left<0\left|\hat{H} \boldsymbol{U} \hat{G}_I^\dagger \hat{G}_J\right|\text{CSF}\right>\\
            B_{IJ}^{GG} &= -\left<\text{CSF}\left|\hat{G}_I^\dagger \hat{G}_J^\dagger \boldsymbol{U}^\dagger \hat{H}\right|0\right>\\
            \Sigma_{IJ}^{GG} &= \delta_{IJ}
            \end{align}

        #. 10.48550/arXiv.2312.13937, Eq. 67-69 (v1)

        Args:
            wave_function: Wave function object.
            excitations: Which excitation orders to include in response.
        """
        super().__init__(wave_function, excitations)
        # Overwrite Superclass
        ci_info = get_indexing_extended(
            self.wf.num_inactive_orbs,
            self.wf.num_active_orbs,
            self.wf.num_virtual_orbs,
            self.wf.num_active_elec_alpha,
            self.wf.num_active_elec_beta,
            2,
        )
        if isinstance(self.wf, WaveFunctionUCC):
            self.index_info_extended = (
                ci_info,
                self.wf.thetas,
                self.wf.ucc_layout,
            )
        elif isinstance(self.wf, WaveFunctionUPS):
            self.index_info_extended = (
                ci_info,
                self.wf.thetas,
                self.wf.ups_layout,
            )
        else:
            raise ValueError(f"Got incompatible wave function type, {type(self.wf)}")
        num_det = ci_info.num_dets
        self.ref_coeffs = np.zeros(num_det)
        # Assembled in the human-readable interleaved ordering, where the three spaces are
        # contiguous, then converted to the blocked ordering the CI space uses.
        ref_det = (
            "1" * self.wf.num_inactive_spin_orbs + self.wf._ref_det + "0" * self.wf.num_virtual_spin_orbs
        )
        self.ref_coeffs[ci_info.index_of_determinant(int(det_interleaved_to_blocked(ref_det), 2))] = 1
        self.ci_coeffs = propagate_state(["U"], self.ref_coeffs, *self.index_info_extended)
        self.q_ops: list[FermionicOperator] = []
        for i, a in self.wf.kappa_hf_like_idx:
            op = 2 ** (-1 / 2) * Epq(a, i, self.wf.num_orbs)
            self.q_ops.append(op)

        num_parameters = len(self.G_ops) + len(self.q_ops)
        self.A = np.zeros((num_parameters, num_parameters))
        self.B = np.zeros((num_parameters, num_parameters))
        self.Sigma = np.zeros((num_parameters, num_parameters))
        self.Delta = np.zeros((num_parameters, num_parameters))

        H_2i_2a = hamiltonian_2i_2a(
            self.wf.h_mo,
            self.wf.g_mo,
            self.wf.num_inactive_orbs,
            self.wf.num_active_orbs,
            self.wf.num_virtual_orbs,
        )

        idx_shift = len(self.q_ops)
        print("Gs", len(self.G_ops))
        print("qs", len(self.q_ops))
        grad = np.zeros(2 * len(self.q_ops))
        print("WARNING!")
        print("Gradient working equations not implemented for state transfer q operators")
        if len(grad) != 0:
            print("idx, max(abs(grad orb)):", np.argmax(np.abs(grad)), np.max(np.abs(grad)))
            if np.max(np.abs(grad)) > 10**-3:
                raise ValueError("Large Gradient detected in q of ", np.max(np.abs(grad)))
        grad = np.zeros(2 * len(self.G_ops))
        UdH00_ket = propagate_state(["Ud", self.H_0i_0a], self.ci_coeffs, *self.index_info_extended)
        for i, op in enumerate(self.G_ops):
            G_ket = propagate_state([op], self.ref_coeffs, *self.index_info_extended)
            # - <0| H U G |CSF>
            grad[i] = -expectation_value(
                UdH00_ket,
                [],
                G_ket,
                *self.index_info_extended,
            )
            # <CSF| Gd Ud H |0>
            grad[i + len(self.G_ops)] = expectation_value(
                G_ket,
                [],
                UdH00_ket,
                *self.index_info_extended,
            )
        if len(grad) != 0:
            print("idx, max(abs(grad active)):", np.argmax(np.abs(grad)), np.max(np.abs(grad)))
            if np.max(np.abs(grad)) > 10**-3:
                raise ValueError("Large Gradient detected in G of ", np.max(np.abs(grad)))
        H_ket = propagate_state([H_2i_2a], self.ci_coeffs, *self.index_info_extended, do_unsafe=True)  # type: ignore
        UdH_ket = propagate_state(["Ud"], H_ket, *self.index_info_extended, do_unsafe=True)  # type: ignore
        for j, qJ in enumerate(self.q_ops):
            UdHUqJ_ket = propagate_state(
                ["Ud", H_2i_2a, "U", qJ],
                self.ref_coeffs,
                *self.index_info_extended,
                do_unsafe=True,  # type: ignore
            )
            qJUdH_ket = propagate_state([qJ], UdH_ket, *self.index_info_extended, do_unsafe=True)  # type: ignore
            qJdUdH_ket = propagate_state([qJ.dagger], UdH_ket, *self.index_info_extended, do_unsafe=True)  # type: ignore
            for i, qI in enumerate(self.q_ops[j:], j):
                qI_ket = propagate_state([qI], self.ref_coeffs, *self.index_info_extended, do_unsafe=True)  # type: ignore
                # Make A
                # <CSF| qId Ud H U qJ |CSF>
                val = expectation_value(
                    qI_ket,
                    [],
                    UdHUqJ_ket,
                    *self.index_info_extended,
                )
                # - 1/2<CSF| qId qJ Ud H |0>
                val -= (
                    1
                    / 2
                    * expectation_value(
                        qI_ket,
                        [],
                        qJUdH_ket,
                        *self.index_info_extended,
                    )
                )
                # - 1/2<0| H U qId qJ |CSF>
                val -= (
                    1
                    / 2
                    * expectation_value(
                        UdH_ket,
                        [qI.dagger, qJ],
                        self.ref_coeffs,
                        *self.index_info_extended,
                    )
                )
                self.A[i, j] = self.A[j, i] = val
                # Make B
                # -<CSF| qId qJd Ud H |0>
                val = -expectation_value(
                    qI_ket,
                    [],
                    qJdUdH_ket,
                    *self.index_info_extended,
                )
                self.B[i, j] = self.B[j, i] = val
                # Make Sigma
                if i == j:
                    self.Sigma[i, j] = self.Sigma[j, i] = 1
        for j, qJ in enumerate(self.q_ops):
            UdHUq_ket = propagate_state(
                ["Ud", self.H_1i_1a, "U", qJ],
                self.ref_coeffs,
                *self.index_info_extended,
                do_unsafe=True,  # type: ignore
            )
            qdUdH_ket = propagate_state(
                [qJ.dagger, "Ud", self.H_1i_1a],
                self.ci_coeffs,
                *self.index_info_extended,
                do_unsafe=True,  # type: ignore
            )
            for i, GI in enumerate(self.G_ops):
                G_ket = propagate_state([GI], self.ref_coeffs, *self.index_info_extended)
                # Make A
                # <CSF| Gd Ud H U q |CSF>
                val = expectation_value(
                    G_ket,
                    [],
                    UdHUq_ket,
                    *self.index_info_extended,
                )
                self.A[i + idx_shift, j] = self.A[j, i + idx_shift] = val
                # Make B
                # - 1/2*<CSF| Gd qd Ud H |0>
                val = (
                    -1
                    / 2
                    * expectation_value(
                        G_ket,
                        [],
                        qdUdH_ket,
                        *self.index_info_extended,
                    )
                )
                # - 1/2<CSF| qd Gd Ud H |0>
                val -= (
                    1
                    / 2
                    * expectation_value(
                        self.ref_coeffs,
                        [qJ.dagger, GI.dagger],
                        UdH_ket,
                        *self.index_info_extended,
                    )
                )
                self.B[i + idx_shift, j] = self.B[j, i + idx_shift] = val
        for j, GJ in enumerate(self.G_ops):
            UdHUGJ_ket = propagate_state(
                ["Ud", self.H_0i_0a, "U", GJ], self.ref_coeffs, *self.index_info_extended
            )
            GJUdH_ket = propagate_state([GJ], UdH00_ket, *self.index_info_extended)
            GJdUdH_ket = propagate_state([GJ.dagger], UdH00_ket, *self.index_info_extended)
            for i, GI in enumerate(self.G_ops[j:], j):
                GI_ket = propagate_state([GI], self.ref_coeffs, *self.index_info_extended)
                # Make A
                # <CSF| GId Ud H U GJ |CSF>
                val = expectation_value(
                    GI_ket,
                    [],
                    UdHUGJ_ket,
                    *self.index_info_extended,
                )
                # - 1/2<CSF| GId GJ Ud H |0>
                val -= (
                    1
                    / 2
                    * expectation_value(
                        GI_ket,
                        [],
                        GJUdH_ket,
                        *self.index_info_extended,
                    )
                )
                # - 1/2<0| H U GId GJ |CSF>
                val -= (
                    1
                    / 2
                    * expectation_value(
                        UdH00_ket,
                        [GI.dagger, GJ],
                        self.ref_coeffs,
                        *self.index_info_extended,
                    )
                )
                self.A[i + idx_shift, j + idx_shift] = self.A[j + idx_shift, i + idx_shift] = val
                # Make B
                # - <CSF| GId GJd Ud H |0>
                val = -expectation_value(
                    GI_ket,
                    [],
                    GJdUdH_ket,
                    *self.index_info_extended,
                )
                self.B[i + idx_shift, j + idx_shift] = self.B[j + idx_shift, i + idx_shift] = val
                # Make Sigma
                if i == j:
                    self.Sigma[i + idx_shift, j + idx_shift] = 1

    def get_transition_dipole(self) -> np.ndarray:
        r"""Calculate transition dipole moment.

        The transition dipole moment is the sum of an orbital part and an active-space part,

        .. math::
            \begin{align}
            t_{\gamma k} &= t_{\gamma k}^{q} + t_{\gamma k}^{G}\\
            t_{\gamma k}^{q} &= \sum_I\left(Y_{Ik}^{q}\left<\text{CSF}\left|\hat{q}_I^\dagger \boldsymbol{U}^\dagger \hat{\mu}_\gamma\right|0\right> - Z_{Ik}^{q}\left<0\left|\hat{\mu}_\gamma \boldsymbol{U} \hat{q}_I\right|\text{CSF}\right>\right)\\
            t_{\gamma k}^{G} &= \sum_I\left(Y_{Ik}^{G}\left<\text{CSF}\left|\hat{G}_I^\dagger \boldsymbol{U}^\dagger \hat{\mu}_\gamma\right|0\right> - Z_{Ik}^{G}\left<0\left|\hat{\mu}_\gamma \boldsymbol{U} \hat{G}_I\right|\text{CSF}\right>\right)
            \end{align}

        #. 10.48550/arXiv.2312.13937, Eq. 83 (v1)

        Returns:
            Transition dipole moment.
        """
        dipole_integrals = self.wf.int_gen.electric_dipole
        mux = one_electron_integral_transform(self.wf.c_mo, dipole_integrals[0])
        muy = one_electron_integral_transform(self.wf.c_mo, dipole_integrals[1])
        muz = one_electron_integral_transform(self.wf.c_mo, dipole_integrals[2])
        mux_op_G = one_elec_op_0i_0a(
            mux,
            self.wf.num_inactive_orbs,
            self.wf.num_active_orbs,
            self.wf.num_virtual_orbs,
        )
        muy_op_G = one_elec_op_0i_0a(
            muy,
            self.wf.num_inactive_orbs,
            self.wf.num_active_orbs,
            self.wf.num_virtual_orbs,
        )
        muz_op_G = one_elec_op_0i_0a(
            muz,
            self.wf.num_inactive_orbs,
            self.wf.num_active_orbs,
            self.wf.num_virtual_orbs,
        )
        mux_op_q = one_elec_op_1i_1a(
            mux, self.wf.num_inactive_orbs, self.wf.num_active_orbs, self.wf.num_virtual_orbs
        )
        muy_op_q = one_elec_op_1i_1a(
            muy, self.wf.num_inactive_orbs, self.wf.num_active_orbs, self.wf.num_virtual_orbs
        )
        muz_op_q = one_elec_op_1i_1a(
            muz, self.wf.num_inactive_orbs, self.wf.num_active_orbs, self.wf.num_virtual_orbs
        )
        transition_dipoles = np.zeros((len(self.normed_response_vectors[0]), 3))
        for state_number in range(len(self.normed_response_vectors[0])):
            q_part_x = 0.0
            q_part_y = 0.0
            q_part_z = 0.0
            for i, q in enumerate(self.q_ops):
                q_part_x -= self.Z_q_normed[i, state_number] * expectation_value(
                    self.ci_coeffs,
                    [mux_op_q, "U", q],
                    self.ref_coeffs,
                    *self.index_info_extended,
                    do_unsafe=True,  # type: ignore
                )
                q_part_x += self.Y_q_normed[i, state_number] * expectation_value(
                    self.ref_coeffs,
                    [q.dagger, "Ud", mux_op_q],
                    self.ci_coeffs,
                    *self.index_info_extended,
                    do_unsafe=True,  # type: ignore
                )
                q_part_y -= self.Z_q_normed[i, state_number] * expectation_value(
                    self.ci_coeffs,
                    [muy_op_q, "U", q],
                    self.ref_coeffs,
                    *self.index_info_extended,
                    do_unsafe=True,  # type: ignore
                )
                q_part_y += self.Y_q_normed[i, state_number] * expectation_value(
                    self.ref_coeffs,
                    [q.dagger, "Ud", muy_op_q],
                    self.ci_coeffs,
                    *self.index_info_extended,
                    do_unsafe=True,  # type: ignore
                )
                q_part_z -= self.Z_q_normed[i, state_number] * expectation_value(
                    self.ci_coeffs,
                    [muz_op_q, "U", q],
                    self.ref_coeffs,
                    *self.index_info_extended,
                    do_unsafe=True,  # type: ignore
                )
                q_part_z += self.Y_q_normed[i, state_number] * expectation_value(
                    self.ref_coeffs,
                    [q.dagger, "Ud", muz_op_q],
                    self.ci_coeffs,
                    *self.index_info_extended,
                    do_unsafe=True,  # type: ignore
                )
            g_part_x = 0.0
            g_part_y = 0.0
            g_part_z = 0.0
            for i, G in enumerate(self.G_ops):
                g_part_x -= self.Z_G_normed[i, state_number] * expectation_value(
                    self.ci_coeffs,
                    [mux_op_G, "U", G],
                    self.ref_coeffs,
                    *self.index_info_extended,
                )
                g_part_x += self.Y_G_normed[i, state_number] * expectation_value(
                    self.ref_coeffs,
                    [G.dagger, "Ud", mux_op_G],
                    self.ci_coeffs,
                    *self.index_info_extended,
                )
                g_part_y -= self.Z_G_normed[i, state_number] * expectation_value(
                    self.ci_coeffs,
                    [muy_op_G, "U", G],
                    self.ref_coeffs,
                    *self.index_info_extended,
                )
                g_part_y += self.Y_G_normed[i, state_number] * expectation_value(
                    self.ref_coeffs,
                    [G.dagger, "Ud", muy_op_G],
                    self.ci_coeffs,
                    *self.index_info_extended,
                )
                g_part_z -= self.Z_G_normed[i, state_number] * expectation_value(
                    self.ci_coeffs,
                    [muz_op_G, "U", G],
                    self.ref_coeffs,
                    *self.index_info_extended,
                )
                g_part_z += self.Y_G_normed[i, state_number] * expectation_value(
                    self.ref_coeffs,
                    [G.dagger, "Ud", muz_op_G],
                    self.ci_coeffs,
                    *self.index_info_extended,
                )
            transition_dipoles[state_number, 0] = q_part_x + g_part_x
            transition_dipoles[state_number, 1] = q_part_y + g_part_y
            transition_dipoles[state_number, 2] = q_part_z + g_part_z
        return transition_dipoles
