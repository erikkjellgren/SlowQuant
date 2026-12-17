import numpy as np
import pyscf
import scipy.sparse.linalg as sla
from pyscf import scf
from qiskit_aer.primitives import Sampler
from qiskit_nature.second_q.mappers import JordanWignerMapper

from slowquant.qiskit_interface.fast_pauli import FermionSimulator
from slowquant.qiskit_interface.generalized_circuit_wavefunction_DHF import GeneralizedWaveFunctionCircuitDHF
from slowquant.qiskit_interface.generalized_interface import QuantumInterface
from slowquant.unitary_coupled_cluster.generalized_ups_wavefunction_DHF import GeneralizedWaveFunctionUPS
from slowquant.unitary_coupled_cluster.util import UpsStructure


def dhf(atom, basis="sto-3g"):
    mol = pyscf.M(atom=atom, basis=basis, unit="angstrom", nucmod="gaussian", verbose=0)
    mf = scf.dhf.DHF(mol)
    mf.conv_tol = 1e-11
    mf.kernel()
    return mol, mf, np.array(mf.mo_coeff, dtype=complex)


def wf(mol, C, cas, ansatz, opt, seed=1):
    w = GeneralizedWaveFunctionUPS(cas, C, mol, [], False, ansatz, dict(opt), include_active_kappa=True)
    n = len(w.thetas)
    rng = np.random.default_rng(seed)
    w.set_thetas(rng.uniform(-0.05, 0.05, n), rng.uniform(-0.05, 0.05, n))
    return w


def test_gtups_layout():
    for sc, n_single in ((False, 4), (True, 2)):
        u = UpsStructure()
        u.create_tiled(3, {"n_layers": 1, "do_gtups": True, "is_spin_conserving": sc})
        assert u.excitation_operator_type.count("double") == 2
        assert u.excitation_operator_type.count("single") == 2 * 2 * n_single
        assert u.excitation_indices[:2] == [(0, 2), (1, 3)]
        assert u.excitation_indices[n_single] == (0, 1, 2, 3)


def test_gtups_oo_equals_fuccsd_for_two_kramers_pairs():
    mol, mf, C = dhf("H 0 0 0; H 0 0 0.74", "6-31g")
    e = []
    for ans, opt in (("fUCCSD", {"n_layers": 1, "is_spin_conserving": False}), ("gtups", {"n_layers": 1})):
        w = wf(mol, C, ((1, 1), 4), ans, opt)
        w.run_wf_optimization_onestep_direct_DHF(tol=1e-8, maxiter=200, theta_gtol=1e-10)
        e.append(w.energy_elec)
    assert abs(e[0] - e[1]) < 1e-9
    assert e[1] + mol.energy_nuc() < mf.e_tot - 1e-3


def test_gtups_pp_reference_and_variational_bound():
    mol, mf, C = dhf("H 0 0 0; H 0 0 0.9; H 0 0 1.8; H 0 0 2.7")
    w = GeneralizedWaveFunctionUPS(((2, 2), 8), C, mol, [], False, "gtups", {"n_layers": 2, "do_pp": True})
    assert abs(w.energy_elec + mol.energy_nuc() - mf.e_tot) < 1e-8
    H = w.ci_engine.hamiltonian(*w.ds.active_integrals())
    e_casci = sla.eigsh(H, k=1, which="SA")[0][0].real
    e = []
    for L in (2, 3):
        w = wf(mol, C, ((2, 2), 8), "gtups", {"n_layers": L, "do_pp": True})
        e.append(w._optimize_thetas(1e-10, 5000))
    assert e_casci - 1e-10 < e[1] < e[0] < mf.e_tot - mol.energy_nuc()


def test_gtups_circuit_matches_qiskit_and_classical():
    for opt in ({"n_layers": 2}, {"n_layers": 1, "is_spin_conserving": True}):
        QI = QuantumInterface(Sampler(), "gtups", JordanWignerMapper(), ansatz_options=dict(opt))
        QI.construct_circuit([0, 1, 2, 3], [4, 5, 6, 7], 8, (2, 2))
        FermionSimulator(QI)
    mol, _, C = dhf("Li 0 0 0; H 0.1 0.2 1.5")
    ref = GeneralizedWaveFunctionUPS(((1, 1), 4), C, mol, [], False, "gtups", {"n_layers": 1}, include_active_kappa=True)
    ref.run_wf_optimization_direct_DHF(tol=1e-9)
    QI = QuantumInterface(Sampler(), "gtups", JordanWignerMapper(), ansatz_options={"n_layers": 1})
    w = GeneralizedWaveFunctionCircuitDHF(((1, 1), 4), C, mol, QI, include_active_kappa=True)
    w.run_wf_optimization_2step_DHF(tol=1e-7)
    assert w.estimator._fermion() is not None
    assert abs(w.energy_elec - ref.energy_elec) < 1e-10


def test_pp_gtups_circuit_matches_classical():
    mol, mf, C = dhf("H 0 0 0; H 0 0 0.9; H 0 0 1.8; H 0 0 2.7")
    opt = {"n_layers": 1, "do_pp": True}
    ref = GeneralizedWaveFunctionUPS(((2, 2), 8), C, mol, [], False, "gtups", dict(opt))
    QI = QuantumInterface(Sampler(), "gtups", JordanWignerMapper(), ansatz_options=dict(opt))
    w = GeneralizedWaveFunctionCircuitDHF(((2, 2), 8), C, mol, QI)
    assert abs(w.energy_elec + mol.energy_nuc() - mf.e_tot) < 1e-10
    rng = np.random.default_rng(3)
    tr, ti = rng.uniform(-0.3, 0.3, len(ref.thetas)), rng.uniform(-0.3, 0.3, len(ref.thetas))
    ref.set_thetas(list(tr), list(ti))
    w.set_thetas_initial(tr, ti)
    assert abs(w.energy_elec - ref.energy_elec) < 1e-12
    opt["n_layers"] = 2
    ref = GeneralizedWaveFunctionUPS(((2, 2), 6), C, mol, [], False, "gtups", dict(opt), include_active_kappa=True)
    ref.run_wf_optimization_direct_DHF(tol=1e-8)
    QI = QuantumInterface(Sampler(), "gtups", JordanWignerMapper(), ansatz_options=dict(opt))
    w = GeneralizedWaveFunctionCircuitDHF(((2, 2), 6), C, mol, QI, include_active_kappa=True)
    w.run_wf_optimization_2step_DHF(tol=1e-7)
    assert w.estimator._fermion() is not None
    assert abs(w.energy_elec - ref.energy_elec) < 1e-9
