import numpy as np

from .bdf_routine_core import BDF
from .consistent_boundary_conditions import CoreBC


class adjGrads_Param:
    
    def __init__(self, FreeDyn, num_xF, num_FD_pars):
        
        self.BC_FDOP = CoreBC.create(FreeDyn, num_xF)
        self.BDF = BDF.create(FreeDyn, num_xF)

        self.grad_J_buff = np.zeros((2, num_FD_pars))
        self.grad_J_buff_view0 = self.grad_J_buff[0]
        self.grad_J_buff_view1 = self.grad_J_buff[1]
        
        if num_xF > 0:
            self.grad_Phi_buff = np.zeros((2, num_xF, num_FD_pars))
            self.grad_Phi_buff_view0 = self.grad_Phi_buff[0]
            self.grad_Phi_buff_view1 = self.grad_Phi_buff[1]

# =============================================================================
# Adjoint gradients
# =============================================================================       

    def adjGrad_J(self, dataOpt, UserFcts, FreeDyn, Ctrl):
        
        """ Gradient of the cost functioncal J w.r.t. FreeDyn parameters 
            Numerical integration by the trapezoidal rule: use t_i , t_i+1 """
        
        """ t = t_f / init BDF routine """
        idx_buff = 0
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps-1)
        tRight = FreeDyn.API.t
        self.BC_FDOP.get_consistent_BC_J(self.BDF, FreeDyn) 
        UserFcts.get_lagrangian_dForceVars(dataOpt, FreeDyn, Ctrl)
        self.grad_J_buff[idx_buff] = UserFcts.dLdFvars + self.BDF.adjP_J.T @ FreeDyn.SysMat.dForce_dFDparam
        
        """ BDF order 1 """
        idx_buff = 1 - idx_buff
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps-2)
        tLeft = FreeDyn.API.t
        deltaT = tRight - tLeft
        self.BDF.order1_single_step_J(UserFcts, FreeDyn, deltaT)        
        UserFcts.get_lagrangian_dForceVars(dataOpt, FreeDyn, Ctrl)
        self.grad_J_buff[idx_buff] = UserFcts.dLdFvars + self.BDF.adjP_J.T @ FreeDyn.SysMat.dForce_dFDparam
        dJdpars = deltaT * (self.grad_J_buff_view0 + self.grad_J_buff_view1)
                
        """ BDF order 2 """        
        for i in range(FreeDyn.num_time_steps-3, -1, -1):
            idx_buff = 1 - idx_buff
            tRight = tLeft
            FreeDyn.update_next_step_adj_grad(i)
            tLeft = FreeDyn.API.t
            deltaT = tRight - tLeft
            self.BDF.order2_single_step_J(UserFcts, FreeDyn, deltaT)
            UserFcts.get_lagrangian_dForceVars(dataOpt, FreeDyn, Ctrl)
            self.grad_J_buff[idx_buff] = UserFcts.dLdFvars + self.BDF.adjP_J.T @ FreeDyn.SysMat.dForce_dFDparam
            dJdpars += deltaT * (self.grad_J_buff_view0 + self.grad_J_buff_view1)
            
        dJdpars *= 0.5 
                
        return dJdpars
# -----------------------------------------------------------------------------    
    
    def adjGrad_Phi(self, dataOpt, UserFcts, FreeDyn, Ctrl):
        
        """ Gradient of the final constraints Phi w.r.t. FreeDyn parameters  
            Numerical integration by the trapezoidal rule: use t_i , t_i+1 """
        
        """ t = t_f / init BDF routine """
        idx_buff = 0
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps-1)
        tRight = FreeDyn.API.t
        self.BC_FDOP.get_consistent_BC_Phi(self.BDF, UserFcts, FreeDyn) 
        self.grad_Phi_buff[idx_buff] = self.BDF.adjP_Phi.T @ FreeDyn.SysMat.dForce_dFDparam
        
        """ BDF order 1 """ 
        idx_buff = 1 - idx_buff
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps-2)
        tLeft = FreeDyn.API.t
        deltaT = tRight - tLeft
        self.BDF.order1_single_step_Phi(FreeDyn, deltaT)
        self.grad_Phi_buff[idx_buff] = self.BDF.adjP_Phi.T @ FreeDyn.SysMat.dForce_dFDparam
        dPhidpars = deltaT * (self.grad_Phi_buff_view0 + self.grad_Phi_buff_view1)
        
        """ BDF order 2 """      
        for i in range(FreeDyn.num_time_steps-3, -1, -1):
            idx_buff = 1 - idx_buff
            tRight = tLeft
            FreeDyn.update_next_step_adj_grad(i)
            tLeft = FreeDyn.API.t
            deltaT = tRight - tLeft
            self.BDF.order2_single_step_Phi(FreeDyn, deltaT)
            self.grad_Phi_buff[idx_buff] = self.BDF.adjP_Phi.T @ FreeDyn.SysMat.dForce_dFDparam
            dPhidpars += deltaT * (self.grad_Phi_buff_view0 + self.grad_Phi_buff_view1)
            
        dPhidpars *= 0.5
                
        return dPhidpars
# ----------------------------------------------------------------------------- 
