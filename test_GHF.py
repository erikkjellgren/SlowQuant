import numpy as np
import pyscf
from pyscf import mcscf, scf, gto, x2c
from scipy.stats import unitary_group
from scipy.linalg import solve
from pyscf.x2c import sfx2c1e
from pyscf import cc
import scipy.linalg
from scipy.linalg import expm


# from pyscf.x2c.x2c import dip_moment

# from slowquant.unitary_coupled_cluster.unrestricted_ups_wavefunction import UnrestrictedWaveFunctionUPS
from slowquant.unitary_coupled_cluster.ups_wavefunction import WaveFunctionUPS
from slowquant.unitary_coupled_cluster.generalized_ups_wavefunction import GeneralizedWaveFunctionUPS
from slowquant.unitary_coupled_cluster.linear_response import generalized_naive, naive
from slowquant.unitary_coupled_cluster.generalized_operator_state_algebra import generalized_expectation_value, generalized_propagate_state
from slowquant.unitary_coupled_cluster.generalized_operators import generalized_hamiltonian_full_space, generalized_hamiltonian_0i_0a, generalized_hamiltonian_1i_1a, generalized_one_elec_op_0i_0a, generalized_hamiltonian_2i_2a
from slowquant.unitary_coupled_cluster.operators import a_op_spin
from slowquant.molecularintegrals.integralfunctions import generalized_one_electron_transform

def rene_orbitaler(WF, mol):
    S, na = mol.intor("int1e_ovlp"), WF.num_active_spin_orbs
    C, rdm = WF.c_mo.real, WF.rdm1.real
    Sx = C.T @ np.kron([[0, 1], [1, 0]], S) @ C
    Sz = C.T @ np.kron([[1, 0], [0, -1]], S) @ C

    # Retningen, spinnet peger i
    x, z = np.trace(rdm @ Sx[:na, :na]), np.trace(rdm @ Sz[:na, :na])
    spin_op = (x * Sx + z * Sz) / np.hypot(x, z)

    # Diagonalisér aktive og virtuelle hver for sig
    Qa = np.linalg.eigh(10 * spin_op[:na, :na] + rdm)[1]
    Qv = np.linalg.eigh(spin_op[na:, na:])[1]
    Qa = Qa[:, np.argsort(-np.diag(Qa.T @ rdm @ Qa))]   # mest besatte først
    Q = scipy.linalg.block_diag(Qa, Qv)
    return (C @ Q).astype(complex), np.diag(Q.T @ spin_op @ Q)


def NR(geometry, basis, active_space, unit="bohr", charge=0, spin=0, c=137.036):
    """.........."""
    print("active space:", {active_space})
    # PySCF
    # mol = pyscf.M(atom=geometry, basis=basis, unit=unit, charge=charge, spin=spin, nucmod=1)
    mol = pyscf.M(atom=geometry, basis=basis, unit=unit, charge=charge, spin=spin)
    mol.build()

    # mf = scf.GHF(mol).sfx2c1e() #spinfree
    # mf = scf.GHF(mol).x2c1e()
    # mf = scf.GHF(mol).x2c()

    # mf = scf.GHF(mol)
        
    # mf.kernel()
    # print("PySCF SCF energy:", mf.e_tot)
    # print("PySCF electronic:", mf.e_tot - mf.energy_nuc())
    # coeff=np.array(mf.mo_coeff, dtype=complex)
    # e_nuc=mf.energy_nuc()



    mf = scf.UHF(mol)

    mf.conv_tol_grad = 1e-8 #gradient tolerance form PYSCF
    mf.conv_tol =1e-10
    mf.max_cycle = 50000

    # mf.scf()
    mf.kernel()
    # C_a, C_b = mf.mo_coeff               # hver (nao, nmo)


    C_a = np.load("h3_mo_a.npy")
    C_b = np.load("h3_mo_b.npy")
    theta = np.load("h3_thetas.npy")

    # 2) UHF -> spinor-format: α i lige kolonner (øverste AO-blok), β i ulige kolonner (nederste AO-blok)
    nao, nmo = C_a.shape
    C_spinor = np.zeros((2 * nao, 2 * nmo), dtype=complex)
    C_spinor[:nao, 0::2] = C_a
    C_spinor[nao:, 1::2] = C_b




    # print("PySCF SCF energy:", mf.e_tot)
    # print("PySCF electronic:", mf.e_tot - mf.energy_nuc())
    # coeff=np.array(mf.mo_coeff, dtype=complex)
    # # print(np.round(np.array(mf.mo_coeff),3))

    # e_nuc=mf.energy_nuc()
    # print(e_nuc)
    
    # Small step
    # eps = 0.07
    # X_anti = np.random.randn(coeff.shape[0],coeff.shape[0]) + 1j*np.random.randn(coeff.shape[0],coeff.shape[0])
    # A_mat = eps * (X_anti - X_anti.conj().T)/2  # make anti-Hermitian

    # # Small real step
    # # X = np.random.randn(c_mo.shape[0], c_mo.shape[0])
    # # A_mat = eps * (X - X.T) / 2   # real antisymmetric

    # step = expm(A_mat)            # orthogonal (= unitary for real matrices)
    # c_u = coeff @ step

    # print(c_u)
    # # Slowquant
    # data = np.load("H3_no_spinflip_LR.npz")
    # c_mo, thetas_real, thetas_imag = data["c_mo"], data["thetas_real"], data["thetas_imag"]
    # coeff=np.array(c_mo, dtype=complex)

    
    WF =GeneralizedWaveFunctionUPS(
        # mol.nelectron,
        active_space,
        C_spinor,
        # coeff,
        mol,
        "fUCCSD",
        False, #Do x2c
        {"n_layers": 1, "is_spin_conserving" : True},
        include_active_kappa=True,
    )
    np.random.seed(1)
    # ny_theta_real = np.random.uniform(-0.05, 0.05, len(WF.thetas))
    ny_theta_imag = [0.0] * len(WF.thetas)

    # # ingen spin-flip i optimeringen 
    keep = [p % 2 == q % 2 for (p, q) in WF.kappa_spin_idx]       # kun spin-bevarende rotationer
    sel = lambda lst: [x for x, k in zip(lst, keep) if k]
    WF.kappa_spin_idx  = sel(WF.kappa_spin_idx)
    WF._kappa_real     = sel(WF._kappa_real)
    WF._kappa_imag     = sel(WF._kappa_imag)
    WF._kappa_real_old = sel(WF._kappa_real_old)
    WF._kappa_imag_old = sel(WF._kappa_imag_old)
    print("kappaer i optimering:", len(WF.kappa_spin_idx),
    "  q'er i LR:", len(WF.kappa_no_activeactive_spin_idx))   # LR-listen er uændret


    WF.set_thetas(theta, ny_theta_imag)

    WF.run_wf_optimization_2step("l-bfgs-b", orbital_optimization=True, tol=1e-10, maxiter = 2000)

    # print(WF.c_mo)
    # E_før = WF.energy_elec
    # C_ren, spin = rene_orbitaler(WF, mol)
    # print(np.round(spin, 3))            # skal kun være +1 og -1

    # WF = GeneralizedWaveFunctionUPS(active_space, C_ren, mol, "fUCCSD", False,
    #         {"n_layers": 1, "is_spin_conserving": False}, include_active_kappa=True)
    # WF.set_thetas([0.01] * len(WF.thetas), [0.0] * len(WF.thetas))
    # WF.run_wf_optimization_2step("l-bfgs-b", orbital_optimization=False, tol=1e-12, maxiter=2000)
    # print(E_før, WF.energy_elec)        # skal være ens

    # print("c_mo is real?", np.allclose(WF.c_mo.imag, 0))

    # print(WF.c_mo)
    print(WF.kappa_spin_idx)
    # WF.run_wf_optimization_2step("bfgs", orbital_optimization=True, tol=1e-10, maxiter = 2000)
    np.savez(
        "H3_no_spinflip_opt.npz",
        c_mo=WF.c_mo,
        thetas_real=WF.thetas_real,
        thetas_imag=WF.thetas_imag
        )

    # print("E_opt:", WF._energy_elec)
    # print("E_opt: (+nuc!)", WF._energy_elec + e_nuc)
    
    # print(WF.ci_coeffs)


    # keep = [round(spin[p]) == round(spin[q]) for (p, q) in WF.kappa_no_activeactive_spin_idx]

    # dip_ao = build_x2c_pc_operator(mf, mol, "int1e_r", 'int1e_sprsp', c, x2c=False, picture_change=True)

    # Ingen spin-flip i LR-delen husk også at ændre i baseclass
    # keep = [p % 2 == q % 2 for (p, q) in WF.kappa_no_activeactive_spin_idx]
    # WF.kappa_no_activeactive_spin_idx = [pq for pq, k in zip(WF.kappa_no_activeactive_spin_idx, keep) if k]
    # WF.kappa_no_activeactive_spin_idx_dagger = [pq for pq, k in zip(WF.kappa_no_activeactive_spin_idx_dagger, keep) if k]
    # print("q'er tilbage:", len(WF.kappa_no_activeactive_spin_idx))

    "Calculate Excitation energies"
    LR = generalized_naive.LinearResponse(WF, excitations="sd")
    LR.calc_excitation_energies()
    print(LR.excitation_energies)
    print(LR.get_oscillator_strength(mol.intor("int1e_r")))


    # print(dip_ao.shape)
    # # "Calculate polarizability"
    # prop_grad = LR.get_property_gradient(dip_ao) #Computes property gradient V
    # response = solve(LR.hessian, prop_grad) # solve (E-h_bar omega S)X=V (the solution/responsevector) with omega =0 response = solve(LR.hessian- omega LR.metric, prop_grad) for non-static?
    # alpha = np.einsum('ix,ix->x', prop_grad.conj(), response)


    # print(f'Polarizabilities:\n \t xx: {alpha[0]:.4f} \t yy: {alpha[1]:.4f} \t zz: {alpha[2]:.4f}')

    # "Calculate dipole moments"
    # mux = generalized_one_electron_transform(WF.c_mo, dip_ao[0], x2c=False) #false for sfx2c...
    # muy = generalized_one_electron_transform(WF.c_mo, dip_ao[1], x2c=False)
    # muz = generalized_one_electron_transform(WF.c_mo, dip_ao[2], x2c=False)
    # mu_op_x = generalized_one_elec_op_0i_0a(mux, WF.num_inactive_spin_orbs,WF.num_active_spin_orbs,)
    # mu_op_y = generalized_one_elec_op_0i_0a(muy, WF.num_inactive_spin_orbs,WF.num_active_spin_orbs,)
    # mu_op_z = generalized_one_elec_op_0i_0a(muz, WF.num_inactive_spin_orbs,WF.num_active_spin_orbs,)
    # dip_x=generalized_expectation_value(WF.ci_coeffs, [mu_op_x], WF.ci_coeffs, WF.ci_info)
    # dip_y=generalized_expectation_value(WF.ci_coeffs, [mu_op_y], WF.ci_coeffs, WF.ci_info)
    # dip_z=generalized_expectation_value(WF.ci_coeffs, [mu_op_z], WF.ci_coeffs, WF.ci_info)


    # print(f'Electric Dipolemoments:\n \t xx: {dip_x:.4f} \t yy: {dip_y:.4f} \t zz: {dip_z:.4f}')


    # charges = mol.atom_charges()
    # coords = mol.atom_coords()
    # nuclear_dipole = np.einsum('i,ij->j', charges, coords)


    # print('Nuclear dipole moments',nuclear_dipole)

    # print(f'Total Dipolemoments:\n \t xx: {-dip_x+nuclear_dipole[0]:.4f} \t yy: {-dip_y+nuclear_dipole[1]:.4f} \t zz: {-dip_z+nuclear_dipole[2]:.4f}')



    # "Electric field gradients"
    # coords = mol.atom_coords()
    # charges = mol.atom_charges()

    # for A in range(mol.natm):
    #     int_pc = build_x2c_pc_operator_efg(mf, mol, A, c, x2c=False, picture_change=True)  # (3, 3, 2*nao_c, 2*nao_c)

    #     efg_elec = np.zeros((3, 3)) #create the EFG matrix
    #     for alpha in range(3):
    #         for beta in range(3):
    #             mo = generalized_one_electron_transform(WF.c_mo, int_pc[alpha, beta], x2c=False)
    #             op = generalized_one_elec_op_0i_0a(mo, WF.num_inactive_spin_orbs, WF.num_active_spin_orbs)
    #             efg_elec[alpha, beta] = generalized_expectation_value(
    #                 WF.ci_coeffs, [op], WF.ci_coeffs, WF.ci_info
    #             ) #har fjernet .real
    #             # print('GFG real?', np.isreal(efg_elec[alpha, beta]))

    #     # Make traceless
    #     trace = np.trace(efg_elec) / 3
    #     for alpha in range(3):
    #         efg_elec[alpha, alpha] -= trace

    #     efg_elec *= -1  # electrons charge -1

    #     #Nuclear part
    #     efg_nuc = np.zeros((3, 3))
    #     for B in range(mol.natm):
    #         if B == A:
    #             continue
    #         R_AB = coords[B] - coords[A] #A os expansion point
    #         r = np.linalg.norm(R_AB)
    #         # efg_nuc += charges[B] * (3 * np.outer(R_AB, R_AB) - np.eye(3) * r**2) / r**5
    #         for alpha in range(3):
    #             for beta in range(3):
    #                 efg_nuc[alpha, beta] += charges[B] * (3 * R_AB[alpha] * R_AB[beta]/r**5 - (alpha == beta) / r**3) 


    #     #Total EFG
    #     efg_total = efg_elec + efg_nuc
    #     print('Electric part of', efg_elec)
    #     print('Nuclear part of', efg_nuc)
    #     print(f"EFG at atom {A} ({mol.atom_symbol(A)}):")
    #     print(f"  xx={efg_total[0,0]:.4f}  xy={efg_total[0,1]:.4f}  xz={efg_total[0,2]:.4f}")
    #     print(f"  yy={efg_total[1,1]:.4f}  yz={efg_total[1,2]:.4f}")
    #     print(f"  zz={efg_total[2,2]:.4f}")
    #     print(f"  Trace: {np.trace(efg_total):.2e}")
    #     print(f"  Symmetric: {np.allclose(efg_total, efg_total.T)}")


    



    # #call MO integrals
    # g_eri_mo = WF.g_mo
    # h_eri_mo=WF.h_mo
    
    # num_active_spin_orbs=WF.num_active_spin_orbs
    # num_inactive_spin_orbs=WF.num_inactive_spin_orbs
    # num_virtual_spin_orbs=WF.num_virtual_spin_orbs
    # num_spin_orbs = WF.num_spin_orbs
    
    # ci_coeff = WF.ci_coeffs
    # mo_coeff = WF.c_mo

    # ci_info = WF.ci_info
    # # print('coeff',ci_coeff)
    # # print('info',ci_coeff)
    # wf_struct = WF.ups_layout
    
    # # print('heyheyhey',WF.c_mo)
        
    # thetas = np.array([0, 0, 0, 0, -0.11284015184], dtype=float).tolist()
    
     
    # 'Test of Hamiltonians'
    # H=generalized_hamiltonian_full_space(WF.h_mo, WF.g_mo, coeff.shape[0])
    # H_test=generalized_hamiltonian_0i_0a(WF.h_mo, WF.g_mo, WF.num_inactive_spin_orbs,WF.num_active_spin_orbs)
    # test=generalized_expectation_value(WF.ci_coeffs, [H], WF.ci_coeffs, WF.ci_info)
    # print(test, test+e_nuc)
    # test2=generalized_expectation_value(WF.ci_coeffs, [H_test], WF.ci_coeffs, WF.ci_info)
    # print(test2, test2+e_nuc)
    # H_1iai=generalized_hamiltonian_1i_1a(WF.h_mo, WF.g_mo,WF.num_inactive_spin_orbs,WF.num_active_spin_orbs, WF.num_virtual_spin_orbs)
    # test3=generalized_expectation_value(WF.ci_coeffs, [H_1iai], WF.ci_coeffs, WF.ci_info)
    # print(test3, test3+e_nuc)
    # H_2i2a=generalized_hamiltonian_2i_2a(WF.h_mo, WF.g_mo,WF.num_inactive_spin_orbs,WF.num_active_spin_orbs, WF.num_virtual_spin_orbs)
    # test4=generalized_expectation_value(WF.ci_coeffs, [H_2i2a], WF.ci_coeffs, WF.ci_info)
    # print(test4, test4+e_nuc)

    
    # # 'Test of gradients'
    # print('Expectation Value',np.round(WF.get_orbital_gradient_generalized_expvalue_real_imag,10))
    # print('From RDMs',np.round(WF.get_orbital_gradient_generalized_real_imag,10))





"Calculate Properties"
def block_diagonal_matrix(mat):
    # print(scipy.linalg.block_diag(mat, mat))
    return scipy.linalg.block_diag(mat, mat)


def _sigma_dot(prp4: np.ndarray) -> np.ndarray:
    "Mapping the 4 Pauli coefficients to correct positions of the spin-orbital block matrix"
    qx, qy, qz, q0 = prp4
    return np.block([
        [q0 + 1j * qz,     qy + 1j * qx],
        [-qy + 1j * qx,   q0 - 1j * qz     ]
    ])
def build_x2c_pc_operator(mf, mol, int_LL, int_SS, c, x2c=True, picture_change=True): 
        if x2c==False:
            return mol.intor_symmetric(int_LL)    
        else:
            if picture_change:
                print('picture change true')
                xmol = mf.with_x2c.get_xmol()[0]
                nao = xmol.nao
                r = xmol.intor_symmetric(int_LL)                          # (3, nao_x, nao_x)
                r_so = np.array([block_diagonal_matrix(x) for x in r])   # (3, 2*nao_x, 2*nao_x)
                c1 = 0.5 / c
                sprsp = xmol.intor_symmetric(int_SS).reshape(3, 4, nao, nao)
                sprsp_so = np.array([_sigma_dot(x * c1**2) for x in sprsp])
                print("int1e_ipsprinvspip shape:", xmol.intor("int1e_ipsprinvspip").shape)
                print(r_so.shape)
                return mf.with_x2c.picture_change((r_so, sprsp_so))       # (3, 2*nao_c, 2*nao_c) 
            
            else:
                print('picture change false')
                nao_c = mol.nao
                r = mol.intor_symmetric(int_LL)                           # (3, nao_c, nao_c)
                r_so = np.array([block_diagonal_matrix(x) for x in r])   # (3, 2*nao_c, 2*nao_c) 
            return r_so


def build_x2c_pc_operator_efg(mf, mol, atom_idx, c, x2c=False, picture_change=False):
    with mol.with_rinv_origin(mol.atom_coord(atom_idx)):
        nao_c = mol.nao

        if x2c==False:
            print('NO X2C')
            return  (mol.intor("int1e_ipiprinv") + mol.intor("int1e_ipiprinv").transpose(0, 2, 1)+ 2 * mol.intor("int1e_iprinvip")).reshape(3, 3, nao_c, nao_c)
        else:   
            xmol = mf.with_x2c.get_xmol()[0]
            nao_x = xmol.nao
            c1 = 0.5 / c 
            if picture_change:
                print("Picture change is True for EFG")
                efg_ao = (
                    xmol.intor("int1e_ipiprinv")
                    + xmol.intor("int1e_ipiprinv").transpose(0, 2, 1)
                    + 2 * xmol.intor("int1e_iprinvip")
                )  # (9, nao_x, nao_x)
                f2_LL_spinor = np.array([block_diagonal_matrix(x) for x in efg_ao])  # (9, 2*nao_x, 2*nao_x)
                # f2_SS = xmol.intor("int1e_ipsprinvspip").reshape(9, 4, nao_x, nao_x)

                efg_ao_ss = (
                    xmol.intor("int1e_ipipsprinvsp")
                    + xmol.intor("int1e_ipipsprinvsp").transpose(0, 2, 1)
                    + 2 * xmol.intor("int1e_ipsprinvspip")).reshape(9, 4, nao_x, nao_x)
                    
                # f2_SS_spinor = np.array([_sigma_dot(x * c1**2) for x in efg_ao_ss])

                f2_SS_spinor = np.array([_sigma_dot(x) * (0.5/c)**2 for x in efg_ao_ss])
                
                print(xmol.intor("int1e_ipipsprinvsp").shape)
                print(xmol.intor("int1e_ipsprinvspip").shape)

                # f2_SS_spinor = np.array([_sigma_dot(x) * c1**2 for x in efg_ao_ss])
                ao_efg = mf.with_x2c.picture_change((f2_LL_spinor, f2_SS_spinor))  #det er her den går galt
                nao_out = nao_c
            else:
                print('Picture change False for EFG')
                efg_ao = (
                    mol.intor("int1e_ipiprinv")                       
                    + mol.intor("int1e_ipiprinv").transpose(0, 2, 1)
                    + 2 * mol.intor("int1e_iprinvip")
                )  # (9, nao_c, nao_c)
                ao_efg = np.array([block_diagonal_matrix(x) for x in efg_ao])  # (9, 2*nao_c, 2*nao_c)
                nao_out = nao_c  

            ao_efg = 0.5 * (ao_efg + ao_efg.conj().transpose(0, 2, 1)) #enforcing hermicity
            ao_efg = ao_efg.reshape(3, 3, 2 * nao_out, 2 * nao_out) #x2c not sf
            ao_efg = 0.5 * (ao_efg + ao_efg.transpose(1, 0, 2, 3)) #makes tensor symmetric

    return ao_efg


def h2():
    geometry = """H  0.0   0.0  0.0;
        H  0.0  0.0  0.74"""
    basis = "631-g"
    active_space = ((1, 1), 4) #spin orbitaler or spinor basis
    # active_space = (2, 4)
    charge = 0
    spin = 0

    # restricted(
    #     geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom"
    # )
    NR(
        geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom"
    )
    # unrestricted(
    #     geometry=geometry, basis=basis, active_space=active_space_u, charge=charge, spin=spin, unit="angstrom"
    # )

# def O2():
#     geometry = """O  0.0   0.0  0.0;
#         O  0.0  0.0  3"""
#     basis = "STO-3G"
#     active_space_u = ((1, 1), 4)
#     active_space = (2, 4)
#     charge = 0
#     spin = 0

#     # restricted(
#     #     geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom"
#     # )
#     NR(
#         geometry=geometry, basis=basis, active_space=active_space_u, charge=charge, spin=spin, unit="angstrom"
#     )
#     # unrestricted(
#     #     geometry=geometry, basis=basis, active_space=active_space_u, charge=charge, spin=spin, unit="angstrom"
#     # )


def h2o():
    geometry = """
    O  0.0   0.0  0.11779 
    H  0.0   0.75545  -0.47116;
    H  0.0  -0.75545  -0.47116"""
    basis = "sto-6g"
    active_space_u = ((2, 2), 8)
    # active_space = (2, 4)
    charge = 0
    spin = 0

    # restricted(
    #     geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom"
    # )
    NR(
        geometry=geometry, basis=basis, active_space=active_space_u, charge=charge, spin=spin, unit="angstrom"
    )
    # unrestricted(
    #     geometry=geometry, basis=basis, active_space=active_space_u, charge=charge, spin=spin, unit="angstrom"
    # )

def HI():
    geometry = """H  0.0   0.0  0.0;
        I  0.0  0.0  1.60916 """
    # basis = "sto-3g"
    basis = {'H':'sto-3g','I': 'dyall_dz'}
    # active_space = (4, 6)
    active_space = ((2,2), 6)
    charge = 0
    spin = 0

    # print("Restricted HI")
    # restricted(
    #     geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom"
    # )
    NR(
        geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom"
    )
from pyscf.gto.basis import load
import pyscf.gto as gto
def HBr():
    geometry = """H  0.0   0.0  0.0;
        Br  0.0  0.0  1.41443 """
    # basis = {'H':'sto-3g','Br': 'dyalldz'}
    # basis = {'H':'sto-3g','Br': 'x2c-SVPall.nw'}
    basis = {'H': gto.uncontract(load('x2c-SVPall.nw', 'H')),
            'Br': gto.uncontract(load('x2c-SVPall.nw', 'Br'))}
    # basis = ''
    # active_space = ((2,2), 6)
    active_space = ((1,1), 2) #spin orbitaler or spinor basis
    charge = 0
    spin = 0
    NR(
        geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom"
    )

def HCl():
    geometry = """H  0.0   0.0  1.27455;
        Cl  0.0  0.0  0.0 """
    # basis = {'H':'sto-3g','Cl': 'x2c-SVPall.nw'}
    basis = {'H': gto.uncontract(load('x2c-SVPall.nw', 'H')),
                'Cl': gto.uncontract(load('x2c-SVPall.nw', 'Cl'))}
    # active_space = ((2,2), 6) #spin orbitaler or spinor basis
    active_space = ((1,1), 2) #spin orbitaler or spinor basis
    # active_space = (2, 4)
    charge = 0
    spin = 0
    NR(
        geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom"
    )
    
    
def h3():
    geometry = """H  0.000000   0.000000       0.000000;
                  H  1.000000   0.000000       0.000000;
                  H  0.500000   0.8660254038   0.000000"""
    basis = "def2SVP"
    # basis = "sto-3g"
    #active_space = ((2, 1), 6)
    active_space = ((2,1), 6)
    #active_space = (2, 4)
    charge = 0
    spin = 1
    NR(
        geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom"
    )

def h4_rektangle():
    geometry = """H 0.0 0.0 0.0;
                  H 0.0 0.0 0.74;
                  H 0.0 1.11 0.74;
                  H 0.0 1.11 0.0;"""
    basis = "STO-3g"
    active_space = ((2,2), 8)
    charge = 0
    spin = 0
    NR(geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom")


def oh_radical(): 
    geometry = """O  0.0   0.0  0.0;
        H  0.0  0.0  0.9697;"""
    basis = 'sto-3g'
    active_space = ((5,4),12)
    charge = 0
    spin=1
    NR(geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom")

def BeH(): 
    geometry = """Be  0.0   0.0  0.0;
        H  0.0  0.0  1.3426;"""
    basis = 'sto-3g'
    active_space = ((3,2),12)
    charge = 0
    spin=1
    NR(geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom")

def LiH():
    geometry = """H  0.0   0.0  0.0;
                Li  0.8  0.0   0.0;"""
    basis = 'sto-3g'
    active_space = ((2,2),12)
    charge = 0
    spin=0
    NR(geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom")

def HF():
    geometry = """F  0.0   0.0  0.0;
        H  0.0  0.0  0.91680 """
    # basis = 'sto-3g'
    # basis = {'H':'sto-3g','Cl': 'x2c-SVPall.nw'}
    basis = {'H': gto.uncontract(load('x2c-SVPall.nw', 'H')),
                'F': gto.uncontract(load('x2c-SVPall.nw', 'F'))}
    active_space = ((4,4), 12) #spin orbitaler or spinor basis
    # active_space = ((2,2), 6) #spin orbitaler or spinor basis
    # active_space = (2, 4)
    charge = 0
    spin = 0
    NR(
        geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom"
    )
    
    
def h5():
    geometry = """H   0.000000   0.850651   0.000000;
                  H   0.809017   0.262866   0.000000;
                  H   0.500000  -0.688191   0.000000;
                  H  -0.500000  -0.688191   0.000000;
                  H  -0.809017   0.262866   0.000000"""
    basis = "STO-3g"
    active_space = ((3, 2), 10)
    charge = 0
    spin = 1
    NR(
        geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom"
    )
def O2():
    geometry = """O    1.20752 0.0 0.0;
                O  0.0 0.0 0.0"""
    basis = "631-g"
    active_space = ((3, 1), 8)
    charge = 0
    spin = 2 
    NR(
        geometry=geometry, basis=basis, active_space=active_space, charge=charge, spin=spin, unit="angstrom"
    )

# O2() 
h3()
# h2()
# h4_rektangle()
# HI()
# HBr()
# oh_radical()
# BeH()
# h2o()
# LiH()
# HCl()
# HF()
# h5()


##1step mere sensitiv i faldt landscape