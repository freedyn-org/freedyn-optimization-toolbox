import numpy as np
from scipy.sparse.linalg import spsolve

class CoreBC():
    
    @classmethod
    def create(cls, FreeDyn, num_xF):
        if FreeDyn.MBS_modeMAT_sparse:
            return SparseBC(FreeDyn, num_xF)
        else:
            return DenseBC(FreeDyn, num_xF)

    def __init__(self, FreeDyn, num_xF):
        
        """ BC for Phi - if necessary """
        if num_xF > 0:
            dim = FreeDyn.nDof + FreeDyn.nConstr
            self.BC_dq_tr = np.zeros((dim, num_xF))   # (dPhi / dq)^T
            self.BC_dv_tr = np.zeros((dim, num_xF))   # (dPhi / dv)^T
            
# -----------------------------------------------------------------------------
    def get_consistent_BC_J(self, BDF, FreeDyn):
        
        FreeDyn.update_sys_mat_for_consistent_BC_J()
        
        # As cost fct J has no mayer-term, the BC become zero values
        adjP = np.zeros(FreeDyn.nDof)
        adjW = np.zeros(FreeDyn.nDof)
        
        # Transfer adjoint variables to BDF class
        BDF.set_adj_BC_J(adjP, adjW) 
# -----------------------------------------------------------------------------

    def get_consistent_BC_Phi(self, BDF, UserFcts, FreeDyn):
        FreeDyn.update_sys_mat_for_consistent_BC_Phi()
        
        # Build solution vector
        UserFcts.get_Phi_dq(FreeDyn)    # (dPhi / dq)^T
        UserFcts.get_Phi_dv(FreeDyn)    # (dPhi / dv)^T
        self.BC_dq_tr[:FreeDyn.nDof,:] = UserFcts.dPhidq.T    # (dPhi / dq)^T
        self.BC_dv_tr[:FreeDyn.nDof,:] = UserFcts.dPhidv.T    # (dPhi / dv)^T        
        
        # Memory dependent
        W_tF, P_tF = self.compute_consistent_BC_Phi(FreeDyn)
        
        # Transfer adjoint variables to BDF class
        BDF.set_adj_BC_Phi(P_tF, W_tF)

# =============================================================================
# System - Matrix layout dense
# =============================================================================
    
class DenseBC(CoreBC):
    
    def compute_consistent_BC_Phi(self, FreeDyn):        
        PU_tF = np.linalg.solve(FreeDyn.SysMat.coeff_mat_BC_adjP, self.BC_dv_tr)
        self.BC_dq_tr[:FreeDyn.nDof, :] -= (FreeDyn.SysMat.CqvDq.T @ PU_tF[FreeDyn.nDof:, :])
        WL_tF = np.linalg.solve(FreeDyn.SysMat.coeff_mat_BC_adjW, self.BC_dq_tr)

        return WL_tF[:FreeDyn.nDof, :], PU_tF[:FreeDyn.nDof, :]

# =============================================================================
# System - Matrix layout sparse
# =============================================================================

class SparseBC(CoreBC): 

    def compute_consistent_BC_Phi(self, FreeDyn):        
        PU_tF = spsolve(FreeDyn.SysMat.coeff_mat_BC_adjP,self.BC_dv_tr)
        self.BC_dq_tr[:FreeDyn.nDof, :] -= (FreeDyn.SysMat.CqvDq.T @ PU_tF[FreeDyn.nDof:, :])
        WL_tF = spsolve(FreeDyn.SysMat.coeff_mat_BC_adjW,self.BC_dq_tr)

        return WL_tF[:FreeDyn.nDof, :], PU_tF[:FreeDyn.nDof, :]
