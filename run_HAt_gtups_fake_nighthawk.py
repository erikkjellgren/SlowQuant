# HAt, 4c gtUPS, step 2a (simulated device): shieldings from HAt_gtups_classical.npz on fake_nighthawk
# (local Aer simulation with the fake ibm_phoenix noise model, no IBM account). No optimization on the device:
# 1 job with all RDM + LR Paulis (364 circuits, "qwc") + 1 M0 job (64 circuits), 15000 shots each.
# "circuit_fake_noise": False gives a fast noiseless check of the hardware path (same gates and layout).
# Run:  python run_HAt_gtups_fake_nighthawk.py

import ast
import json
import resource
import sys
import time
from contextlib import contextmanager

import basis_set_exchange as bse
import numpy as np
import pyscf
from pyscf import gto, scf, tdscf
from pyscf.data import nist
from pyscf.prop import nmr, ssc
from pyscf.scf import hf

from slowquant.unitary_coupled_cluster.DHF_integral_direct import DHFCholesky, DHFDensityFit, DHFDirect, DHFHybrid
from slowquant.unitary_coupled_cluster.generalized_ups_wavefunction_DHF import GeneralizedWaveFunctionUPS
from slowquant.unitary_coupled_cluster.linear_response.generalized_direct_DHF import LinearResponseDirect
from slowquant.unitary_coupled_cluster.printing import info_block, key_value, roots_table, value_table

settings = {
    "atom": "At 0 0 0; H 0 0 1.718",
    "unit": "angstrom",
    "basis": {"At": "dyall-cv3z", "H": "unc-cc-pvtz"},  # one name, or per element {"At": "dyall-cv3z", "H": "unc-cc-pvtz"}; "unc-" = uncontracted
    "charge": 0,
    "spin": 0,
    "nucmod": "gaussian",
    "max_memory_MB": 32000,
    "scf_conv_tol": 1e-9,
    "scf_direct_scf_tol": 1e-13,
    "scf_max_cycle": 500,
    "pyscf_shieldings": True,
    "pyscf_sscc": False,
    "pyscf_td": None,
    "pyscf_td_max_cycle": 100,
    "lr_n_roots": 0,
    "mode": "circuit",
    "cas": ((2, 2), 6),
    "ansatz": "gtups",  # "fUCCSD", "fUCCD", "gtups" (generalized tUPS), "gqnp"
    "ansatz_options": {"n_layers": 1, "do_pp": True},  # gtups: n_layers, is_spin_conserving, do_pp, skip_last_singles
    "include_active_kappa": True,
    "restart_npz": "HAt_gtups_classical.npz",
    "kramers_pair_order": None,  # e.g. [0, 3, 4, 1, 2, 5]: reorder electronic DHF Kramers pairs (0-based) before the WF (= DIRAC .POST SCF REORDER MO minus 1); ignored on restart
    "initial_theta_amplitude": 0.0,
    "seed": 42,
    "backend": "cd_pivots",  # "cholesky" (stored vectors), "cd_pivots" (pivots only), "df", "direct" (exact)
    "screen_tol": 1e-13,
    "cd_tol": 1e-5,
    "cd_span": 1e-2,
    "cd_jk": False,
    "cd_blocks": "LS",  # "LS": all blocks decomposed/fitted, "S": only (SS|SS), rest exact
    "df_auxbasis": None,  # PySCF basis spec; None: even-tempered aug_etb(df_beta)
    "df_beta": 2.0,
    "df_jk": False,
    "jk_backend": "exact",  # "exact" or "df_ssss": J/K with density-fitted (SS|SS) (df_auxbasis/df_beta), MO integrals from "backend"
    "ssss": "full",
    "oo_method": "1step",
    "oo_tol": 1e-5,
    "oo_maxiter": 100,
    "theta_gtol": 1e-5,
    "theta_maxiter": 1000,
    "circuit_shots": 15000,
    "circuit_exact": None,
    "circuit_backend": "fake_nighthawk",  # None: local Aer; "ibm_phoenix"/"least_busy": IBM; "fake_nighthawk" etc.: local
    "circuit_channel": "ibm_quantum_platform",
    "circuit_token": None,  # None: saved account (QiskitRuntimeService.save_account)
    "circuit_instance": None,  # IBM instance (CRN or name); None: default of the saved account
    "circuit_fake_noise": True,  # fake backends; False: noiseless, same gates and layout as the device
    "circuit_M0": True,  # M0 read-out mitigation (ansatz at theta = 0, 2**n_qubits calibration circuits, one job)
    "circuit_postselection": True,  # particle-number post-selection of Z-only measurements
    "circuit_grouping": "qwc",  # "qwc": qubit-wise cliques; "gc": general-commuting sets + Clifford basis change (5x fewer circuits, ~20 more CZ each)
    "circuit_lr_only": True,  # True: no OO on the device; c_mo + parameters from restart_npz, RDMs and LR quantities in one job
    "circuit_theta_method": "l-bfgs-b",
    "circuit_orbital_maxiter": 50,
    "lr_excitations": "SD",
    "lr_symmetrize_qG": False,
    "lr_tol": 1e-5,
    "lr_max_iter": 100,
    "shieldings": True,
    "sscc": False,
    "nuclei": None,  # 0-based atom indices (or element symbols, e.g. ["O"]) given the second-order treatment
    "lr_b_only": False,  # True: solve only the 3 B components (tol/100, linear expression)
    "lr_two_level": 0,  # > 0: LR preconditioner with exact blocks for the active space and this many lowest-gap orbital rotations
    "output_npz": "HAt_gtups_fake_nighthawk.npz",
}

if len(sys.argv) > 1:
    with open(sys.argv[1]) as f:
        settings.update(ast.literal_eval(f.read()))

timings = {}


@contextmanager
def timed(label):
    t0 = time.time()
    yield
    timings[label] = time.time() - t0
    print(key_value(f"Done: {label}", f"{timings[label]:20.1f} s"), flush=True)


s = settings
info_block("Settings", [(k, str(v)) for k, v in s.items()])
hf.remove_overlap_zero_eigenvalue = False
elements = sorted({a.split()[0] for a in s["atom"].split(";") if a.strip()})


def basis_for(el, name):
    unc = name.startswith("unc-")
    b = gto.load(bse.get_basis(name[4:] if unc else name, elements=[el], fmt="nwchem"), el)
    return gto.uncontract(b) if unc else b


with timed("molecule"):
    mol = pyscf.M(
        atom=s["atom"],
        basis={el: basis_for(el, s["basis"][el] if isinstance(s["basis"], dict) else s["basis"]) for el in elements},
        unit=s["unit"],
        charge=s["charge"],
        spin=s["spin"],
        nucmod=s["nucmod"],
        max_memory=s["max_memory_MB"],
        verbose=0,
    )
info_block(
    "Molecule",
    [
        ("Basis set", s["basis"]),
        ("Basis functions", f"{mol.nao} spherical AOs, {mol.nao_2c()} large-component spinors, {2 * mol.nao_2c()} 4c functions"),
        ("Electrons / charge / spin", f"{mol.nelectron} / {mol.charge} / {mol.spin}"),
        ("Nuclear repulsion [Eh]", f"{mol.energy_nuc():20.10f}"),
    ],
)

with timed("PySCF DHF"):
    mf = scf.dhf.DHF(mol)
    mf.conv_tol = s["scf_conv_tol"]
    mf.direct_scf_tol = s["scf_direct_scf_tol"]
    mf.max_cycle = s["scf_max_cycle"]
    mf.kernel()
print(key_value("PySCF DHF energy [Eh]", f"{mf.e_tot:20.10f}  (converged: {mf.converged})"))
if not mf.converged:
    print(" WARNING: PySCF DHF did not converge; increase scf_max_cycle or loosen scf_conv_tol (e.g. 1e-9).")
if s["pyscf_shieldings"]:
    with timed("PySCF DHF shieldings"):
        sig = nmr.dhf.NMR(mf).kernel()

if s["pyscf_sscc"]:
    with timed("PySCF DHF spin-spin couplings"):
        so = ssc.dhf.SSC(mf)
        so.mb = "RKB"
        so.nuc_pair = [(i, j) for i in range(mol.natm) for j in range(i)]
        e11 = so.kernel()
        k_dhf = np.zeros((mol.natm, mol.natm))
        au = nist.HARTREE2J / nist.PLANCK * (0.5 * nist.E_MASS / nist.PROTON_MASS) ** 2
        for (i, j), t in zip(so.nuc_pair, e11):
            k_dhf[i, j] = k_dhf[j, i] = au * np.trace(t) / 3

if s["pyscf_td"] and s["lr_n_roots"] > 0:
    with timed(f"PySCF DHF {s['pyscf_td']}"):
        td = getattr(tdscf.dhf, s["pyscf_td"])(mf)
        td.nstates = s["lr_n_roots"]
        td.max_cycle = s["pyscf_td_max_cycle"]
        td.kernel()
    roots_table(f"PySCF DHF {s['pyscf_td']} excitation energies", td.e)
    if not np.all(td.converged):
        print(f" WARNING: PySCF {s['pyscf_td']} not converged for roots {np.where(~np.asarray(td.converged))[0]}")

C = np.array(mf.mo_coeff, dtype=complex)
restart = np.load(s["restart_npz"]) if s["restart_npz"] else None
if restart is not None:
    C = np.array(restart["c_mo"], dtype=complex)
elif s["kramers_pair_order"]:
    n2, order = mol.nao_2c(), s["kramers_pair_order"]
    C[:, n2 : n2 + 2 * len(order)] = C[:, [n2 + 2 * p + q for p in order for q in (0, 1)]]

with timed("integral backend"):
    if s["backend"] in ("cholesky", "cd_pivots"):
        direct = DHFCholesky(
            mol, tol=s["cd_tol"], span=s["cd_span"], cd_jk=s["cd_jk"], blocks=s["cd_blocks"], store=s["backend"] == "cholesky",
            screen_tol=s["screen_tol"], ssss=s["ssss"],
        )
        if direct.V is not None:
            print(key_value("Cholesky vectors", f"{len(direct.V)} ({direct.V.nbytes / 1e9:.2f} GB)"))
        else:
            print(key_value("Cholesky pivots", f"{len(direct.piv)} (vectors not stored)"))
    elif s["backend"] == "df":
        direct = DHFDensityFit(
            mol, auxbasis=s["df_auxbasis"], beta=s["df_beta"], blocks=s["cd_blocks"], df_jk=s["df_jk"],
            screen_tol=s["screen_tol"], ssss=s["ssss"],
        )
        print(key_value("Auxiliary functions", f"{direct.naux}" + (f" ({direct.V.nbytes / 1e9:.2f} GB stored)" if direct.V is not None else "")))
    else:
        direct = DHFDirect(mol, screen_tol=s["screen_tol"], ssss=s["ssss"])
    if s["jk_backend"] == "df_ssss":
        jk = DHFDensityFit(mol, auxbasis=s["df_auxbasis"], beta=s["df_beta"], blocks="S", df_jk=True, screen_tol=s["screen_tol"], ssss=s["ssss"])
        direct = DHFHybrid(jk, direct)
        print(key_value("J/K", f"(SS|SS) density-fitted, {jk.naux} aux functions ({jk.V.nbytes / 1e9:.2f} GB)"))

rng = np.random.default_rng(s["seed"])
with timed("wave function setup"):
    if s["mode"] == "circuit":
        from qiskit_nature.second_q.mappers import JordanWignerMapper

        from slowquant.qiskit_interface.generalized_circuit_wavefunction_DHF import GeneralizedWaveFunctionCircuitDHF
        from slowquant.qiskit_interface.generalized_interface import QuantumInterface
        from slowquant.qiskit_interface.linear_response.generalized_direct_DHF_circuit import (
            LinearResponseCircuitDirect,
        )

        backend = s["circuit_backend"]
        if backend is None:
            from qiskit_aer.primitives import Sampler  # V1: counts only (V2 stores every shot)

            sampler = Sampler()
        else:
            from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

            if backend.startswith("fake_"):
                from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2

                device = FakeProviderForBackendV2().backend(backend)
                if not s["circuit_fake_noise"]:
                    from qiskit_aer import AerSimulator

                    device = AerSimulator.from_backend(device, noise_model=None)
            else:
                service = QiskitRuntimeService(
                    channel=s["circuit_channel"], token=s["circuit_token"], instance=s["circuit_instance"]
                )
                device = (
                    service.least_busy(operational=True, simulator=False)
                    if backend == "least_busy"
                    else service.backend(backend)
                )
            print(key_value("Quantum device", device.name))
            sampler = SamplerV2(mode=device)
        QI = QuantumInterface(
            sampler, s["ansatz"], JordanWignerMapper(), ansatz_options=dict(s["ansatz_options"]), shots=s["circuit_shots"],
            do_M_ansatz0=s["circuit_M0"], do_postselection=s["circuit_postselection"],
        )
        WF = GeneralizedWaveFunctionCircuitDHF(
            s["cas"], C, mol, QI, include_active_kappa=s["include_active_kappa"], direct=direct, exact=s["circuit_exact"],
            grouping=s["circuit_grouping"],
        )
        n = len(WF.thetas) // 2
        if restart is not None and "circuit_parameters" in restart:
            WF.set_thetas(restart["circuit_parameters"][:n], restart["circuit_parameters"][n:])
        elif restart is not None:
            WF.set_thetas_initial(restart["thetas_real"], restart["thetas_imag"])
        elif s["initial_theta_amplitude"] > 0:
            a = s["initial_theta_amplitude"]
            WF.set_thetas_initial(rng.uniform(-a, a, n), rng.uniform(-a, a, n))
    else:
        WF = GeneralizedWaveFunctionUPS(
            s["cas"], C, mol, [], False, s["ansatz"], dict(s["ansatz_options"]),
            include_active_kappa=s["include_active_kappa"],
        )
        WF.set_integral_backend(direct)
        n = len(WF.thetas)
        if restart is not None:
            WF.set_thetas(list(restart["thetas_real"]), list(restart["thetas_imag"]))
        elif s["initial_theta_amplitude"] > 0:
            a = s["initial_theta_amplitude"]
            WF.set_thetas(list(rng.uniform(-a, a, n)), list(rng.uniform(-a, a, n)))

if restart is not None:
    WF._set_orbitals(np.array(restart["c_mo"], dtype=complex))  # saved orbitals are already in perfect-pairing order

LR = None
lr_only = s["mode"] == "circuit" and s["circuit_lr_only"]
if lr_only:
    if restart is None:
        raise ValueError("circuit_lr_only needs restart_npz with c_mo and circuit_parameters or thetas_real/thetas_imag")
    with timed("linear response setup"):
        LR = LinearResponseCircuitDirect(WF, s["lr_excitations"], symmetrize_qG=s["lr_symmetrize_qG"])
    print(key_value("Device calls / circuits / shots", f"{QI.total_device_calls} / {QI.total_paulis_evaluated} / {QI.total_shots_used}"))
with timed("wave function optimization"):
    if lr_only:
        pass
    elif s["mode"] == "circuit":
        WF.run_wf_optimization_2step_DHF(
            tol=s["oo_tol"],
            maxiter=s["oo_maxiter"],
            theta_method=s["circuit_theta_method"],
            theta_gtol=s["theta_gtol"],
            theta_maxiter=s["theta_maxiter"],
            orbital_maxiter=s["circuit_orbital_maxiter"],
            e_scf=mf.e_tot,
        )
    else:
        oo = WF.run_wf_optimization_onestep_direct_DHF if s["oo_method"] == "1step" else WF.run_wf_optimization_direct_DHF
        oo(tol=s["oo_tol"], maxiter=s["oo_maxiter"], theta_gtol=s["theta_gtol"], theta_maxiter=s["theta_maxiter"], e_scf=mf.e_tot)
e_tot = WF.energy_elec + mol.energy_nuc()
print(key_value("E(WF) [Eh]", f"{e_tot:20.10f}"))
print(key_value("E(WF) - E(DHF) [Eh]", f"{e_tot - mf.e_tot:20.10f}"))
out = {"c_mo": WF.c_mo, "energy": e_tot, "settings": json.dumps(s, default=str)}
if s["mode"] == "circuit":
    out["circuit_parameters"] = np.array(WF.thetas)
else:
    out["thetas_real"] = np.array(WF.thetas_real)
    out["thetas_imag"] = np.array(WF.thetas_imag)
np.savez(s["output_npz"], **out)
print(key_value("MO coefficients and thetas saved", s["output_npz"]))

if s["shieldings"] or s["sscc"] or s["lr_n_roots"] > 0:
    if LR is None:
        with timed("linear response setup"):
            if s["mode"] == "circuit":
                LR = LinearResponseCircuitDirect(WF, s["lr_excitations"], symmetrize_qG=s["lr_symmetrize_qG"])
            else:
                LR = LinearResponseDirect(WF, s["lr_excitations"], symmetrize_qG=s["lr_symmetrize_qG"], two_level=s["lr_two_level"])
    if s["backend"] == "cholesky":
        if s["shieldings"] and not direct.cd_jk:
            print(key_value("Cholesky vectors", "kept for the CD-GIAO step (overwritten and released there)"))
        else:
            direct.release()
            print(key_value("Cholesky vectors", "released (only needed for the OO and the LR setup)"))
    if s["lr_n_roots"] > 0:
        with timed("excitation energies"):
            w = LR.calc_excitation_energies(s["lr_n_roots"], tol=s["lr_tol"], max_iter=s["lr_max_iter"])
    nuclei = None if s["nuclei"] is None else sorted({i for x in s["nuclei"] for i in range(mol.natm) if x == i or x == mol.atom_symbol(i)})
    if s["shieldings"] or s["sscc"]:
        with timed("properties"):
            res = LR.get_properties(
                shieldings=s["shieldings"], sscc=s["sscc"], tol=s["lr_tol"], max_iter=s["lr_max_iter"], nuclei=nuclei, b_only=s["lr_b_only"]
            )

if s["lr_n_roots"] > 0:
    value_table(
        f"Comparison: excitation energies (first {s['lr_n_roots']})",
        [("Root", 4, "d"), (f"PySCF DHF {s['pyscf_td']} [Eh]", 20, ".8f"), ("This WF, LR [Eh]", 18, ".8f"), ("Difference [Eh]", 16, ".8f")],
        [
            (i + 1, a, b, b - a)
            for i in range(s["lr_n_roots"])
            for a, b in [(td.e[i] if s["pyscf_td"] and i < len(td.e) else np.nan, w[i] if i < len(w) else np.nan)]
        ],
    )
labels = [f"{mol.atom_symbol(i)}{i + 1}" for i in range(mol.natm)]
if s["shieldings"] or s["pyscf_shieldings"]:
    value_table(
        "Comparison: isotropic shieldings (RMB-GIAO)",
        [("Nucleus", 8, ""), ("PySCF DHF [ppm]", 18, ".6f"), ("This WF [ppm]", 18, ".6f"), ("Difference [ppm]", 17, ".6f")],
        [
            (lab, a, b, b - a)
            for i, lab in enumerate(labels)
            for a, b in [(np.trace(sig[i]).real / 3 if s["pyscf_shieldings"] else np.nan, res["shieldings"][i] if s["shieldings"] else np.nan)]
        ],
    )
if s["sscc"] or s["pyscf_sscc"]:
    value_table(
        "Comparison: isotropic reduced spin-spin couplings (RKB)",
        [("Pair", 12, ""), ("PySCF DHF [Hz]", 18, ".6f"), ("This WF [Hz]", 18, ".6f"), ("Difference [Hz]", 16, ".6f")],
        [
            (f"{labels[i]}-{labels[j]}", a, b, b - a)
            for i in range(mol.natm)
            for j in range(i + 1, mol.natm)
            for a, b in [(k_dhf[i, j] if s["pyscf_sscc"] else np.nan, res["sscc"][i, j] if s["sscc"] else np.nan)]
        ],
    )

total = sum(timings.values())
value_table(
    "Timings",
    [("Step", 34, ""), ("Time [s]", 12, ".1f"), ("Share [%]", 10, ".1f")],
    [(k, v, 100 * v / total) for k, v in timings.items()] + [("total", total, 100.0)],
    f"Peak memory: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB (max_memory {s['max_memory_MB']} MB)",
)
