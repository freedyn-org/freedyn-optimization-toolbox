import numpy as np
import math


class UserFcts():
    
    def __init__(self, fds_meas_name, num_q, num_xF, num_Fvars):
        
        self.r_P2_init = np.array([0.0, -2.0])
        
        # FreeDyn Measures evaluated in user functions
        self.fds_meas = fds_meas_name
        
        # Allocate matrices for derivatives of lagrangian: L_q , L_v , L_Fvars
        self.dLdq = np.zeros(num_q)                                            # do not change 
        self.dLdv = np.zeros(num_q)                                            # do not change 
        self.dLdFvars = np.zeros(num_Fvars)                                    # do not change
        
        # Allocate matrices for derivatives of final constraints: Phi_q , Phi_v
        if num_xF > 0:
            self.dPhidq = np.zeros((num_xF, num_q))                            # do not change 
            self.dPhidv = np.zeros((num_xF, num_q))                            # do not change
        
        print("User functions loaded")
# -----------------------------------------------------------------------------

    def get_lagrangian(self, dataOpt, FreeDyn, Ctrl):
        
        # lagrangian of the optimization problem: J = \int_{t_0}^{t_f} L dt
        
        r_P2 = np.zeros(2)
        
        for i, meas in enumerate(self.fds_meas):
            r_P2[i] = FreeDyn.API.get_measure_value(meas)

        delta = r_P2 - self.r_P2_init
        
        return 0.5 * np.dot(delta, delta)
# -----------------------------------------------------------------------------

    def get_lagrangian_dq(self, FreeDyn):
        
        # Allocate in __init__ as self.dLdq = np.zeros(FreeDyn.nDof)
        # If you want to zero all entries, use self.dLdq.fill(0.0)
        # If you want to access an element, use self.dLdq[i] = ...
        # If dLdq = 0, then only use "return None"
        
        self.dLdq.fill(0.0)
        
        for i, meas in enumerate(self.fds_meas):
            delta_i = FreeDyn.API.get_measure_value(meas) - self.r_P2_init[i]
            meas_dq = FreeDyn.API.get_measure_derivative(meas, 'q')
            self.dLdq[:] += delta_i * meas_dq[0]

        return None
# -----------------------------------------------------------------------------

    def get_lagrangian_dv(self, FreeDyn):
        
        # Allocate in __init__ as self.dLdv = np.zeros(FreeDyn.nDof)
        # If you want to zero all entries, use self.dLdv.fill(0.0)
        # If you want to access an element, use self.dLdv[i] = ...
        # If dLdv = 0, then only use "return None"
        
        return None
# -----------------------------------------------------------------------------

    def get_lagrangian_dForceVars(self, dataOpt, FreeDyn, Ctrl):
        
        # Allocate in __init__ as self.dLdFvars = np.zeros(num_Fvars)
        # If you want to zero all entries, use self.dLdFvars.fill(0.0)
        # If you want to access an element, use self.dLdFvars[i] = ...
        # If dLdFvars = 0, then only use "return None"
        
        return None
# -----------------------------------------------------------------------------

    def get_Phi(self, dataOpt, FreeDyn):
        
        # Final constraints: Phi(t_f) = 0
        # If no final constraints are imposed, then only use "return None"
        
        return None
# -----------------------------------------------------------------------------

    def get_Phi_dq(self, FreeDyn):
        
        # Allocate in __init__ as self.dPhidq = np.zeros(FreeDyn.nDof)
        # If you want to zero all entries, use self.dPhidq.fill(0.0)
        # If you want to access an element, use self.dPhidq[i,j] = ...
        # If dPhidq = 0, then only use "return None"
        
        return None
# -----------------------------------------------------------------------------

    def get_Phi_dv(self, FreeDyn):
        
        # Allocate in __init__ as self.dPhidv = np.zeros(FreeDyn.nDof)
        # If you want to zero all entries, use self.dPhidv.fill(0.0)
        # If you want to access an element, use self.dPhidv[i,j] = ...
        # If dPhidv = 0, then only use "return None"
        
        return None
# -----------------------------------------------------------------------------
#
        """        Define here your own functions        """
#
# -----------------------------------------------------------------------------