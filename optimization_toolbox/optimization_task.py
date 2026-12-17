import numpy as np


class OptimTask:
    def __init__(
        self,
        UpdateOptimVars,
        UserFunctions,
        AdjGrad,
        num_opt_vars,
        num_xF,
        tF,
        xF,
        FD_pars_name,
        FD_ctrl_name,
    ):

        self.UpdateOptimVars = UpdateOptimVars()
        self.adjGrads = AdjGrad
        self.UserFcts = UserFunctions

        self.num_opt_vars = num_opt_vars
        self.num_xF = num_xF
        self.xF = xF
        
        self.reuse_adj_grads = False
        self.adj_gradJ = None
        self.adj_gradPhi = None

        # Final time: If optimized, then initial value = NONE
        self.final_time = tF

        # FreeDyn parameters: If not optimized, then FD_pars_name = NONE
        self.FD_pars_name = FD_pars_name
        self.FD_pars = None

        # FreeDyn ctrls: If not optimized, then FD_ctrl_name = NONE
        self.FD_ctrl_name = FD_ctrl_name
        self.FD_ctrl_grid_nodes = None

    # =============================================================================
    #  Cost functional J
    # =============================================================================

    def cost_fct_J(self, FreeDyn, Ctrl, z):
        """Cost functional J of the optimization problem
        J = int_{t_0}^{t_f} L dt
        """

        self.UpdateOptimVars.compute_or_reuse(self, FreeDyn, Ctrl, z)

        """ Numerical integration by the trapezoidal rule: use t_i , t_i+1 """
        J = 0

        # compute t = t_f as t_i+1
        FreeDyn.fetch_and_update_states_at_index(FreeDyn.num_time_steps - 1)
        t_right = FreeDyn.API.t
        integrand_right = self.UserFcts.get_lagrangian(self, FreeDyn, Ctrl)

        # t_i are computed, t_i+1 are the old values of t_i
        for i in range(FreeDyn.num_time_steps - 2, -1, -1):
            FreeDyn.fetch_and_update_states_at_index(i)
            t_left = FreeDyn.API.t
            integrand_left = self.UserFcts.get_lagrangian(self, FreeDyn, Ctrl)
            J += (t_right - t_left) * (integrand_left + integrand_right)

            # t_i+1 are the old values of t_i
            t_right = t_left
            integrand_right = integrand_left

        J *= 0.5

        return J

    # -----------------------------------------------------------------------------

    def adj_grad_J(self, FreeDyn, Ctrl, z):
        """Gradient of the cost functioncal J by the adjoint method"""
        self.UpdateOptimVars.compute_or_reuse(self, FreeDyn, Ctrl, z)
        
        if not self.reuse_adj_grads:
            self.adj_gradJ, self.adj_gradPhi = self.adjGrads.shared_comp_adj_grads(self, self.UserFcts, FreeDyn, Ctrl)
            self.reuse_adj_grads = True
        
        return self.adj_gradJ

    # -----------------------------------------------------------------------------

    def num_grad_J(self, FreeDyn, Ctrl, z):
        """Gradient of the cost functioncal J via numerical differentiation"""

        grad_J = np.zeros(self.num_opt_vars)
        J = self.cost_fct_J(FreeDyn, Ctrl, z)

        num_diff_step_size = 1e-6

        for j in range(self.num_opt_vars):
            z[j] = z[j] + num_diff_step_size
            deltaJ = self.cost_fct_J(FreeDyn, Ctrl, z)
            grad_J[j] = (1 / num_diff_step_size) * (deltaJ - J)
            z[j] = z[j] - num_diff_step_size

        return grad_J

    # -----------------------------------------------------------------------------

    def check_grad_J(self, FreeDyn, Ctrl, z):
        """Verification of the adjoint gradient via numerical differentiation"""
        adjGrad = self.adj_grad_J(FreeDyn, Ctrl, z)
        numGrad = self.num_grad_J(FreeDyn, Ctrl, z)
        error = numGrad - adjGrad

        return error

    # =============================================================================
    #  Final constraints Phi
    # =============================================================================

    def final_constr_eq_Phi(self, FreeDyn, Ctrl, z):
        """Final constraints Phi of the optimization problem
        Phi (t_f) = 0"""

        self.UpdateOptimVars.compute_or_reuse(self, FreeDyn, Ctrl, z)

        # set t = t_f
        FreeDyn.fetch_and_update_states_at_index(FreeDyn.num_time_steps - 1)

        # Phi is evaluted in UserFcts.py
        return self.UserFcts.get_Phi(self, FreeDyn)

    # -----------------------------------------------------------------------------

    def adj_grad_Phi(self, FreeDyn, Ctrl, z):
        """Gradient of the final constraints Phi by the adjoint method"""
        self.UpdateOptimVars.compute_or_reuse(self, FreeDyn, Ctrl, z)

        if not self.reuse_adj_grads:
            self.adj_gradJ, self.adj_gradPhi = self.adjGrads.shared_comp_adj_grads(self, self.UserFcts, FreeDyn, Ctrl)
            self.reuse_adj_grads = True

        return self.adj_gradPhi

    # -----------------------------------------------------------------------------

    def num_grad_Phi(self, FreeDyn, Ctrl, z):
        """Gradient of the final constraints Phi via numerical differentiation"""
        grad_Phi = np.zeros([self.num_xF, self.num_opt_vars])
        Phi = self.final_constr_eq_Phi(FreeDyn, Ctrl, z)

        num_diff_step_size = 1e-6

        for j in range(self.num_opt_vars):
            z[j] = z[j] + num_diff_step_size
            deltaPhi = self.final_constr_eq_Phi(FreeDyn, Ctrl, z)
            grad_Phi[:, j] = (1 / num_diff_step_size) * (deltaPhi - Phi)
            z[j] = z[j] - num_diff_step_size

        return grad_Phi

    # -----------------------------------------------------------------------------

    def check_grad_Phi(self, FreeDyn, Ctrl, z):
        """Verification of the adjoint gradient via numerical differentiation"""
        adjGrad = self.adj_grad_Phi(FreeDyn, Ctrl, z)
        numGrad = self.num_grad_Phi(FreeDyn, Ctrl, z)
        error = numGrad - adjGrad

        return error


# -----------------------------------------------------------------------------
