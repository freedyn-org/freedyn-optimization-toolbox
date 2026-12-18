import math
import numpy as np


class UserFcts:
    
    def __init__(self, fds_meas_name, num_q, num_xF, num_Fvars):
        
        # Define your own variables
        # ... = ...
        
        # FreeDyn Measures evaluated in user functions
        self.fds_meas = fds_meas_name
        
        # Allocate matrices for derivatives
        self._init_buffs_user_fcts(num_q, num_xF, num_Fvars)

        print("User functions loaded")

    # =========================================================================
    # Define here your own functions
    # =========================================================================
    
    def get_target_path(self, t):
        return math.sin(t) + 0.7 * math.sin(math.pi*t) + 0.5 * math.sin(math.sqrt(2)*t)

    def get_target_path_dt(self, t):
        return math.cos(t) + 0.7 * math.pi* math.cos(math.pi*t) + 0.5 * math.sqrt(2)* math.cos(math.sqrt(2)*t)
    
    # =========================================================================
    # Required functions for class OptimTask in optimization_task.py
    # =========================================================================

    def _init_buffs_user_fcts(self, num_q, num_xF, num_Fvars):
        
        """ Allocate matrices for derivatives """
        
        # Allocate matrices for derivatives of lagrangian: L_q , L_v , L_Fvars
        self.dLdq = np.zeros(num_q)                           # must not change 
        self.dLdv = np.zeros(num_q)                           # must not change 
        self.dLdFvars = np.zeros(num_Fvars)                   # must not change
        
        # Allocate matrices for derivatives of final constraints: Phi_q , Phi_v
        if num_xF > 0:
            self.dPhidq = np.zeros((num_xF, num_q))           # must not change 
            self.dPhidv = np.zeros((num_xF, num_q))           # must not change
    # -------------------------------------------------------------------------

    def get_lagrangian(self, dataOpt, FreeDyn, Ctrl):
        
        """ Lagrangian of the optimization problem: J = \int_{t_0}^{t_f} L dt """
        
        ybar = self.get_target_path(FreeDyn.API.t)
        y = FreeDyn.API.Q[7,0] - FreeDyn.API.Q[0,0]   # x2(t) - x1(t)
        delta = y - ybar

        return 0.5 * delta * delta
    # -------------------------------------------------------------------------

    def get_lagrangian_dq(self, FreeDyn):
        
        """ Derivative of Lagrangian w.r.t. redundant generalized coordinates
            Allocated in __init__ as self.dLdq | access by self.dLdq[i]
            If you want to zero all entries, use self.dLdq.fill(0.0)
            If dLdq = 0, then only use "return None"
        """
        
        ybar = self.get_target_path(FreeDyn.API.t)
        y = FreeDyn.API.Q[7,0] - FreeDyn.API.Q[0,0]   # x2(t) - x1(t)
        delta = y - ybar
           
        self.dLdq[0] = - delta
        self.dLdq[7] = delta
        
        return None
    # -------------------------------------------------------------------------

    def get_lagrangian_dv(self, FreeDyn):
        
        """ Derivative of Lagrangian w.r.t. redundant generalized velocities
            Allocated in __init__ as self.dLdv | access by self.dLdv[i]
            If you want to zero all entries, use self.dLdv.fill(0.0)
            If dLdv = 0, then only use "return None"
        """
        
        return None
    # -------------------------------------------------------------------------

    def get_lagrangian_dForceVars(self, dataOpt, FreeDyn, Ctrl):
        
        """ Derivative of Lagrangian w.r.t. force-related variables (control, pars)
            Allocated in __init__ as self.dLdFvars | access by self.dLdFvars[i]
            If you want to zero all entries, use self.dLdFvars.fill(0.0)
            If dLdFvars = 0, then only use "return None"
        """
        
        return None
    # -------------------------------------------------------------------------

    def get_Phi(self, dataOpt, FreeDyn):
        
        """ Final constraints of the optimization problem: Phi(t_f) = 0 
            If no final constraints are imposed, then only use "return None"
        """
        
        return None
    # -------------------------------------------------------------------------

    def get_Phi_dq(self, FreeDyn):
        
        """ Derivative of Phi w.r.t. redundant generalized coordinates
            Allocated in __init__ as self.dPhidq | access by self.dPhidq[i,j]
            If you want to zero all entries, use self.dPhidq.fill(0.0)
            If dPhidq = 0, then only use "return None"
        """
        
        return None
    # -------------------------------------------------------------------------

    def get_Phi_dv(self, FreeDyn):
        
        """ Derivative of Phi w.r.t. redundant generalized velocities
            Allocated in __init__ as self.dPhidv | access by self.dPhidv[i,j]
            If you want to zero all entries, use self.dPhidv.fill(0.0)
            If dPhidv = 0, then only use "return None"
        """
        
        return None
    # -------------------------------------------------------------------------