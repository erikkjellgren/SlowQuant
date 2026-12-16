# type: ignore
import numba as nb
import numpy as np

import slowquant.SlowQuant as sq
import slowquant.unitary_coupled_cluster.linear_response.allstatetransfer as allstlr
import slowquant.unitary_coupled_cluster.linear_response.naive as naivelr
import slowquant.unitary_coupled_cluster.linear_response.projected_statetransfer as projstlr
import slowquant.unitary_coupled_cluster.linear_response.statetransfer as stlr
from slowquant.unitary_coupled_cluster.operator_state_algebra import CasRotation, propagate_state
from slowquant.unitary_coupled_cluster.sa_ups_wavefunction import WaveFunctionSAUPS
from slowquant.unitary_coupled_cluster.ucc_wavefunction import WaveFunctionUCC
from slowquant.unitary_coupled_cluster.ups_wavefunction import WaveFunctionUPS


def test_cas_rotation() -> None:
    """Test the reference map and adjoint for either CI vector sign."""
    reference = np.array([1.0, 0.0, 0.0])
    state = np.array([0.3, -0.5, 0.2])
    for ground_state in (reference, np.array([-0.6, 0.8, 0.0]), np.array([0.0, 1.0, 0.0])):
        rotation = CasRotation(reference, ground_state)
        np.testing.assert_allclose(rotation.apply(reference), ground_state, atol=1e-14)
        rotated = rotation.apply(state)
        reversed_phase = CasRotation(reference, -ground_state)
        np.testing.assert_allclose(reversed_phase.apply(state), -rotated, atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(rotated), np.linalg.norm(state), atol=1e-14)
        np.testing.assert_allclose(rotation.apply(rotated, dagger=True), state, atol=1e-14)


def test_ups_cas() -> None:
    """Test that CAS stores the active-space ground state."""
    SQobj = sq.SlowQuant()
    SQobj.set_molecule("H 0.0 0.0 0.0; H 0.0 0.0 1.8;", distance_unit="angstrom")
    SQobj.set_basis_set("STO-3G")
    SQobj.init_hartree_fock()
    SQobj.hartree_fock.run_restricted_hartree_fock()

    WF = WaveFunctionUPS((2, 2), SQobj.hartree_fock.mo_coeff, SQobj, ansatz="CAS")
    H = WF._get_hamiltonian_matrix()

    assert np.isclose(np.linalg.norm(WF.ci_coeffs), 1.0)
    assert np.allclose(H @ WF.ci_coeffs, WF.energy_elec * WF.ci_coeffs)
    assert np.isclose(WF.energy_elec, np.linalg.eigvalsh(H)[0])

    LR = naivelr.LinearResponse(WF, excitations="SD")
    LR.calc_excitation_energies()
    assert np.allclose(LR.excitation_energies, [0.54127603, 0.59557680], atol=10**-7)

    for lr in (stlr, projstlr):
        response = lr.LinearResponse(WF, excitations="SD")
        response.calc_excitation_energies()
        np.testing.assert_allclose(response.excitation_energies, LR.excitation_energies, atol=1e-10)
        np.testing.assert_allclose(
            response.get_oscillator_strength(), LR.get_oscillator_strength(), atol=1e-10
        )


def test_ups_cas_orbital_optimization() -> None:
    """Test that orbital optimization turns CAS into CASSCF."""
    SQobj = sq.SlowQuant()
    SQobj.set_molecule("Li 0.0 0.0 0.0; H 0.0 0.0 1.67;", distance_unit="angstrom")
    SQobj.set_basis_set("STO-3G")
    SQobj.init_hartree_fock()
    SQobj.hartree_fock.run_restricted_hartree_fock()

    WF = WaveFunctionUPS((2, 2), SQobj.hartree_fock.mo_coeff, SQobj, ansatz="CAS")
    cas_energy = WF.energy_elec
    WF.run_orbital_optimization(tol=1e-10, maxiter=100, is_silent_subiterations=True)
    H = WF._get_hamiltonian_matrix()

    assert WF.energy_elec < cas_energy
    assert np.allclose(H @ WF.ci_coeffs, WF.energy_elec * WF.ci_coeffs)
    assert abs(WF.energy_elec - (-8.82994417)) < 10**-7

    LR = naivelr.LinearResponse(WF, excitations="SD")
    LR.calc_excitation_energies()
    assert np.allclose(
        LR.excitation_energies,
        [
            0.12957585,
            0.17886098,
            0.17886098,
            0.60514687,
            0.64716118,
            0.74104287,
            0.74104287,
            1.00397219,
            2.07479339,
            2.13715608,
            2.13715608,
            2.45576005,
            2.95518159,
        ],
        atol=10**-6,
    )

    for lr, first_excitation in ((stlr, 0.12957639), (projstlr, 0.12973322)):
        response = lr.LinearResponse(WF, excitations="SD")
        response.calc_excitation_energies()
        np.testing.assert_allclose(
            propagate_state(["U"], WF.csf_coeffs, *response.index_info), WF.ci_coeffs, atol=1e-14
        )
        assert len(response.excitation_energies) == 13
        assert np.isfinite(response.excitation_energies).all()
        assert abs(response.excitation_energies[0] - first_excitation) < 1e-6
        assert np.isfinite(response.get_transition_dipole()).all()


def test_ups_naivelr() -> None:
    """Test LiH UCCSD(2,2) LR."""
    SQobj = sq.SlowQuant()
    SQobj.set_molecule(
        """Li 0.0           0.0  0.0;
           H  1.6717072740  0.0  0.0;""",
        distance_unit="angstrom",
    )
    SQobj.set_basis_set("STO-3G")
    SQobj.init_hartree_fock()
    SQobj.hartree_fock.run_restricted_hartree_fock()
    WF = WaveFunctionUPS(
        (2, 2),
        SQobj.hartree_fock.mo_coeff,
        SQobj,
        "tUPS",
        ansatz_options={"n_layers": 1, "skip_last_singles": True},
        include_active_kappa=True,
    )
    WF.run_wf_optimization_1step("BFGS", True)
    LR = naivelr.LinearResponse(WF, excitations="SD")
    LR.calc_excitation_energies()
    assert abs(LR.excitation_energies[0] - 0.129476) < 10**-4
    assert abs(LR.excitation_energies[1] - 0.178749) < 10**-4
    assert abs(LR.excitation_energies[2] - 0.178749) < 10**-4
    assert abs(LR.excitation_energies[3] - 0.604681) < 10**-4
    assert abs(LR.excitation_energies[4] - 0.646707) < 10**-4
    assert abs(LR.excitation_energies[5] - 0.740632) < 10**-4
    assert abs(LR.excitation_energies[6] - 0.740632) < 10**-4
    assert abs(LR.excitation_energies[7] - 1.002914) < 10**-4
    assert abs(LR.excitation_energies[8] - 2.074822) < 10**-4
    assert abs(LR.excitation_energies[9] - 2.137193) < 10**-4
    assert abs(LR.excitation_energies[10] - 2.137193) < 10**-4
    assert abs(LR.excitation_energies[11] - 2.455191) < 10**-4
    assert abs(LR.excitation_energies[12] - 2.954372) < 10**-4
    osc_strengths = LR.get_oscillator_strength()
    assert abs(osc_strengths[0] - 0.049920) < 10**-3
    assert abs(osc_strengths[1] - 0.241184) < 10**-3
    assert abs(osc_strengths[2] - 0.241184) < 10**-3
    assert abs(osc_strengths[3] - 0.158045) < 10**-3
    assert abs(osc_strengths[4] - 0.166539) < 10**-3
    assert abs(osc_strengths[5] - 0.010379) < 10**-3
    assert abs(osc_strengths[6] - 0.010379) < 10**-3
    assert abs(osc_strengths[7] - 0.006256) < 10**-3
    assert abs(osc_strengths[8] - 0.062386) < 10**-3
    assert abs(osc_strengths[9] - 0.128862) < 10**-3
    assert abs(osc_strengths[10] - 0.128862) < 10**-3
    assert abs(osc_strengths[11] - 0.046007) < 10**-3
    assert abs(osc_strengths[12] - 0.003904) < 10**-3


def test_LiH_sto3g_allST():
    """Test LiH STO-3G all-statetransfer LR oscialltor strength."""
    # Slowquant Object with parameters and setup
    SQobj = sq.SlowQuant()
    SQobj.set_molecule(
        """Li  0.0  0.0  0.0;
            H 1.67 0.0 0.0;""",
        distance_unit="angstrom",
    )
    SQobj.set_basis_set("sto-3g")
    # HF
    SQobj.init_hartree_fock()
    SQobj.hartree_fock.run_restricted_hartree_fock()
    WF = WaveFunctionUCC(
        (2, 2),
        SQobj.hartree_fock.mo_coeff,
        SQobj,
        "SD",
    )
    WF.run_wf_optimization_1step("BFGS", True)
    WF2 = WaveFunctionUPS(
        (2, 2),
        WF.c_mo,
        SQobj,
        "tUPS",
        ansatz_options={"n_layers": 1},
    )
    WF2.run_wf_optimization_1step("BFGS", False)
    # Linear Response
    LR = allstlr.LinearResponse(
        WF2,
        excitations="SD",
    )
    LR.calc_excitation_energies()

    thresh = 10**-3

    # Check excitation energies
    solutions = np.array(
        [
            0.1851181,
            0.24715136,
            0.24715136,
            0.6230648,
            0.85960395,
            2.07752209,
            2.13720198,
            2.13720198,
            2.55113802,
        ]
    )

    assert np.allclose(LR.excitation_energies, solutions, atol=thresh)

    # Get oscillator strength for each excited state
    osc_strengths = LR.get_oscillator_strength()
    assert abs(osc_strengths[0] - 0.06668878) < thresh
    assert abs(osc_strengths[1] - 0.33360367) < thresh
    assert abs(osc_strengths[2] - 0.33360367) < thresh
    assert abs(osc_strengths[3] - 0.30588158) < thresh
    assert abs(osc_strengths[4] - 0.02569977) < thresh
    assert abs(osc_strengths[5] - 0.06690658) < thresh
    assert abs(osc_strengths[6] - 0.13411942) < thresh
    assert abs(osc_strengths[7] - 0.13411942) < thresh
    assert abs(osc_strengths[8] - 0.04689274) < thresh


def test_ups_water_44() -> None:
    """Test a larger active space."""
    SQobj = sq.SlowQuant()
    SQobj.set_molecule(
        """O   0.0  0.0           0.1035174918;
    H   0.0  0.7955612117 -0.4640237459;
    H   0.0 -0.7955612117 -0.4640237459;""",
        distance_unit="angstrom",
    )
    SQobj.set_basis_set("STO-3G")
    SQobj.init_hartree_fock()
    SQobj.hartree_fock.run_restricted_hartree_fock()
    WF = WaveFunctionUPS(
        (4, 4),
        SQobj.hartree_fock.mo_coeff,
        SQobj,
        "fUCCSD",
        include_active_kappa=True,
    )
    WF.run_wf_optimization_1step("bfgs", True)
    # Changed threshold from 10-8 to 10-6, due to loss of precision in optimizer.
    # Change back again when optimization code has been made more stable.
    assert abs(WF.energy_elec - -84.00619955119978) < 10**-6


def test_saups_h2_3states() -> None:
    """This should give exactly the same as FCI.

    Since all states, are includes in the subspace expansion.
    """
    SQobj = sq.SlowQuant()
    SQobj.set_molecule(
        """H   0.0  0.0  0.0;
           H   0.0  0.0  0.735;""",
        distance_unit="angstrom",
    )
    SQobj.set_basis_set("STO-3G")
    SQobj.init_hartree_fock()
    SQobj.hartree_fock.run_restricted_hartree_fock()

    WF = WaveFunctionSAUPS(
        (2, 2),
        SQobj.hartree_fock.mo_coeff,
        SQobj,
        (
            [
                [1],
                [2 ** (-1 / 2), -(2 ** (-1 / 2))],
                [1],
            ],
            [
                ["1100"],
                ["1001", "0110"],
                ["0011"],
            ],
        ),
        "tUPS",
        ansatz_options={"n_layers": 1, "skip_last_singles": True},
        include_active_kappa=True,
    )

    WF.run_wf_optimization_1step("BFGS", True)

    assert abs(WF.excitation_energies[0] - 0.974553) < 10**-6
    assert abs(WF.excitation_energies[1] - 1.632364) < 10**-6
    osc = WF.get_oscillator_strenghts()
    assert abs(osc[0] - 0.8706) < 10**-3
    assert abs(osc[1] - 0.0) < 10**-3


def test_saups_h3_3states() -> None:
    """Test a system where the subspace is not everything."""
    SQobj = sq.SlowQuant()
    SQobj.set_molecule(
        """H   -0.45  -0.3897114317  0.0;
           H   0.45  -0.3897114317  0.0;
           H   0.0  0.3897114317  0.0;""",
        distance_unit="angstrom",
        molecular_charge=1,
    )
    SQobj.set_basis_set("STO-3G")
    SQobj.init_hartree_fock()
    SQobj.hartree_fock.run_restricted_hartree_fock()

    WF = WaveFunctionSAUPS(
        (2, 3),
        SQobj.hartree_fock.mo_coeff,
        SQobj,
        (
            [
                [1],
                [2 ** (-1 / 2), -(2 ** (-1 / 2))],
                [2 ** (-1 / 2), -(2 ** (-1 / 2))],
            ],
            [
                ["110000"],
                ["100100", "011000"],
                ["100001", "010010"],
            ],
        ),
        "tUPS",
        ansatz_options={"n_layers": 2, "skip_last_singles": True},
        include_active_kappa=True,
    )

    WF.run_wf_optimization_2step("BFGS", True)

    assert abs(WF.excitation_energies[0] - 0.838466) < 10**-6
    assert abs(WF.excitation_energies[1] - 0.838466) < 10**-6
    osc = WF.get_oscillator_strenghts()
    assert abs(osc[0] - 0.7569) < 10**-3
    assert abs(osc[1] - 0.7569) < 10**-3


def test_sa_doubles() -> None:
    """Test spin-adapted double excitations."""
    SQobj = sq.SlowQuant()
    SQobj.set_molecule(
        """Li 0 0 0;
        H 1.6 0 0""",
        distance_unit="angstrom",
    )
    SQobj.set_basis_set("STO-3G")
    SQobj.init_hartree_fock()
    SQobj.hartree_fock.run_restricted_hartree_fock()
    WF = WaveFunctionUPS(
        (4, 6),
        SQobj.hartree_fock.mo_coeff,
        SQobj,
        ansatz="fUCC",
        ansatz_options={"n_layers": 1, "SAS": True, "SAD": True},
    )
    WF.run_wf_optimization_1step("BFGS")
    assert abs(WF.energy_elec - -8.874521029611891) < 10**-8


def test_SA_sa_doubles() -> None:
    """Test spin-adapted double excitations."""
    SQobj = sq.SlowQuant()
    SQobj.set_molecule(
        """Li 0 0 0;
        H 1.6 0 0""",
        distance_unit="angstrom",
    )
    SQobj.set_basis_set("STO-3G")
    SQobj.init_hartree_fock()
    SQobj.hartree_fock.run_restricted_hartree_fock()
    WF = WaveFunctionSAUPS(
        (4, 6),
        SQobj.hartree_fock.mo_coeff,
        SQobj,
        ([[1]], [["111100000000"]]),
        ansatz="SAfUCCSD",
        ansatz_options={"n_layers": 1, "SAS": True, "SAD": True},
    )
    WF.run_wf_optimization_1step("BFGS")
    assert abs(WF.energy_states[0] - -8.874521029611891) < 10**-8


def test_ups_water_44_threaded() -> None:
    """Test a larger active space."""
    SQobj = sq.SlowQuant()
    SQobj.set_molecule(
        """O   0.0  0.0           0.1035174918;
    H   0.0  0.7955612117 -0.4640237459;
    H   0.0 -0.7955612117 -0.4640237459;""",
        distance_unit="angstrom",
    )
    SQobj.set_basis_set("STO-3G")
    SQobj.init_hartree_fock()
    SQobj.hartree_fock.run_restricted_hartree_fock()
    nb.set_num_threads(2)
    WF = WaveFunctionUPS(
        (4, 4),
        SQobj.hartree_fock.mo_coeff,
        SQobj,
        "fUCCSD",
        ansatz_options={},
        include_active_kappa=True,
    )
    WF.run_wf_optimization_1step("SLSQP", True)
    assert abs(WF.energy_elec - -83.97256228053688) < 10**-8
    nb.set_num_threads(1)


def test_saups_h3_3states_threaded() -> None:
    """Test a system where the subspace is not everything."""
    SQobj = sq.SlowQuant()
    SQobj.set_molecule(
        """H   -0.45  -0.3897114317  0.0;
           H   0.45  -0.3897114317  0.0;
           H   0.0  0.3897114317  0.0;""",
        distance_unit="angstrom",
        molecular_charge=1,
    )
    SQobj.set_basis_set("STO-3G")
    SQobj.init_hartree_fock()
    SQobj.hartree_fock.run_restricted_hartree_fock()

    nb.set_num_threads(2)
    WF = WaveFunctionSAUPS(
        (2, 3),
        SQobj.hartree_fock.mo_coeff,
        SQobj,
        (
            [
                [1],
                [2 ** (-1 / 2), -(2 ** (-1 / 2))],
                [2 ** (-1 / 2), -(2 ** (-1 / 2))],
            ],
            [
                ["110000"],
                ["100100", "011000"],
                ["100001", "010010"],
            ],
        ),
        "tUPS",
        ansatz_options={"n_layers": 2, "skip_last_singles": True},
        include_active_kappa=True,
    )

    WF.run_wf_optimization_2step("BFGS", True)

    assert abs(WF.excitation_energies[0] - 0.838466) < 10**-6
    assert abs(WF.excitation_energies[1] - 0.838466) < 10**-6
    osc = WF.get_oscillator_strenghts()
    assert abs(osc[0] - 0.7569) < 10**-3
    assert abs(osc[1] - 0.7569) < 10**-3
    nb.set_num_threads(1)


def test_pptUPS_h2o() -> None:
    """Test pptUPS on H2O(4,4)."""
    # Define molecule: H2O
    atom = """O   0.0  0.0           0.1035174918;
        H   0.0  0.7955612117 -0.4640237459;
        H   0.0 -0.7955612117 -0.4640237459;"""
    basis = "sto-3g"

    # HF
    SQobj = sq.SlowQuant()
    SQobj.set_molecule(
        atom,
        distance_unit="angstrom",
    )
    SQobj.set_basis_set(basis)
    SQobj.init_hartree_fock()
    SQobj.hartree_fock.run_restricted_hartree_fock()

    mo_coeff = SQobj.hartree_fock.mo_coeff
    integral_generator = SQobj

    # pp-tUPS
    WF = WaveFunctionUPS(
        (4, 4),  # active space
        mo_coeff,
        integral_generator,
        "tUPS",  # our circuit Ansatz
        ansatz_options={"n_layers": 1, "do_pp": True},  # we use 1 layer
    )

    WF.run_wf_optimization_1step("bfgs", orbital_optimization=False)

    assert abs(WF.energy_elec + 83.96387402720552) < 10**-6


def test_ups_n2_fuccsdtq56() -> None:
    """Test high excitation order.

    Test added after bug was discovered that didnt allow for,
    T, Q, 5, and 6 excitation orders to run.
    """
    SQobj = sq.SlowQuant()
    SQobj.set_molecule(
        """N 0.0 0.0 0.0; N 0.0 0.0 1.1;""",
        distance_unit="angstrom",
    )
    SQobj.set_basis_set("STO-3G")
    SQobj.init_hartree_fock()
    SQobj.hartree_fock.run_restricted_hartree_fock()
    WF = WaveFunctionUPS(
        (6, 6),
        SQobj.hartree_fock.mo_coeff,
        SQobj,
        "fUCC",
        ansatz_options={"S": True, "D": True, "T": True, "Q": True, "5": True, "6": True},
    )
    WF.run_wf_optimization_1step("bfgs", False)
    assert abs(WF.energy_elec - -131.1965135680604533) < 10**-6
