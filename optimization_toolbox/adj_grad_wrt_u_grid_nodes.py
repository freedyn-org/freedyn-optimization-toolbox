import numpy as np

from .bdf_routine_core import BDF
from .consistent_boundary_conditions import CoreBC


class adjGrads_OCP:
    def __init__(self, FreeDyn, num_ctrls, num_grid_nodes, num_xF):

        self.BC_FDOP = CoreBC.create(FreeDyn, num_xF)
        self.BDF = BDF.create(FreeDyn, num_xF)
        
        # if num_xF == 0:
        #     self.grad_J_buff = np.zeros((2, num_ctrls, num_grid_nodes))
        #     self.grad_J_buff_view0 = self.grad_J_buff[0].reshape(-1)
        #     self.grad_J_buff_view1 = self.grad_J_buff[1].reshape(-1)

        # else:
        #     ctrl_all = num_ctrls * num_grid_nodes
        #     self.grad_Phi_buff = np.zeros((2, 1+num_xF, num_ctrls, num_grid_nodes))
        #     self.grad_Phi_buff_view0 = self.grad_Phi_buff[0].reshape(num_xF, ctrl_all)
        #     self.grad_Phi_buff_view1 = self.grad_Phi_buff[1].reshape(num_xF, ctrl_all)


        self.grad_J_buff = np.zeros((2, num_ctrls, num_grid_nodes))
        self.grad_J_buff_view0 = self.grad_J_buff[0].reshape(-1)
        self.grad_J_buff_view1 = self.grad_J_buff[1].reshape(-1)

        if num_xF > 0:
            ctrl_all = num_ctrls * num_grid_nodes
            self.grad_Phi_buff = np.zeros((2, num_xF, num_ctrls, num_grid_nodes))
            self.grad_Phi_buff_view0 = self.grad_Phi_buff[0].reshape(num_xF, ctrl_all)
            self.grad_Phi_buff_view1 = self.grad_Phi_buff[1].reshape(num_xF, ctrl_all)

    # =============================================================================
    # Adjoint gradients
    # =============================================================================

    def shared_comp_adj_grads(self, dataOpt, UserFcts, FreeDyn, Ctrl):
        """Gradient of the cost functioncal J w.r.t. uDach
        Numerical integration by the trapezoidal rule: use t_i , t_i+1"""

        """ t = t_f / init BDF routine """
        idx_buff = 0
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps - 1)
        tRight = FreeDyn.API.t
        self.BC_FDOP.get_consistent_BC_J(self.BDF, FreeDyn)
        self.BC_FDOP.get_consistent_BC_Phi(self.BDF, UserFcts, FreeDyn)
        UserFcts.get_lagrangian_dForceVars(dataOpt, FreeDyn, Ctrl)
        Ldu_adjP_fdu = (
            UserFcts.dLdFvars + self.BDF.adjP_J.T @ FreeDyn.SysMat.dForce_dFDparam
        )
        adjP_fdu = self.BDF.adjP_Phi.T @ FreeDyn.SysMat.dForce_dFDparam
        Ctrl.update_interp_vec_c(tRight / dataOpt.final_time)
        np.outer(Ldu_adjP_fdu, Ctrl.buff_vec_c, out=self.grad_J_buff[idx_buff])
        np.multiply.outer(adjP_fdu, Ctrl.buff_vec_c, out=self.grad_Phi_buff[idx_buff])

        """ BDF order 1 """
        idx_buff = 1 - idx_buff
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps - 2)
        tLeft = FreeDyn.API.t
        deltaT = tRight - tLeft
        self.BDF.order1_single_step_shared_comp(UserFcts, FreeDyn, deltaT)
        UserFcts.get_lagrangian_dForceVars(dataOpt, FreeDyn, Ctrl)
        Ldu_adjP_fdu = (
            UserFcts.dLdFvars + self.BDF.adjP_J.T @ FreeDyn.SysMat.dForce_dFDparam
        )
        adjP_fdu = self.BDF.adjP_Phi.T @ FreeDyn.SysMat.dForce_dFDparam
        Ctrl.update_interp_vec_c(tLeft / dataOpt.final_time)
        np.outer(Ldu_adjP_fdu, Ctrl.buff_vec_c, out=self.grad_J_buff[idx_buff])
        np.multiply.outer(adjP_fdu, Ctrl.buff_vec_c, out=self.grad_Phi_buff[idx_buff])
        dJdu = deltaT * (self.grad_J_buff_view0 + self.grad_J_buff_view1)
        dPhidu = deltaT * (self.grad_Phi_buff_view0 + self.grad_Phi_buff_view1)

        """ BDF order 2 """
        for i in range(FreeDyn.num_time_steps - 3, -1, -1):
            idx_buff = 1 - idx_buff
            tRight = tLeft
            FreeDyn.update_next_step_adj_grad(i)
            tLeft = FreeDyn.API.t
            deltaT = tRight - tLeft
            self.BDF.order2_single_step_shared_comp(UserFcts, FreeDyn, deltaT)
            UserFcts.get_lagrangian_dForceVars(dataOpt, FreeDyn, Ctrl)
            Ldu_adjP_fdu = (
                UserFcts.dLdFvars + self.BDF.adjP_J.T @ FreeDyn.SysMat.dForce_dFDparam
            )
            adjP_fdu = self.BDF.adjP_Phi.T @ FreeDyn.SysMat.dForce_dFDparam
            Ctrl.update_interp_vec_c(tLeft / dataOpt.final_time)
            np.outer(Ldu_adjP_fdu, Ctrl.buff_vec_c, out=self.grad_J_buff[idx_buff])
            np.multiply.outer(
                adjP_fdu, Ctrl.buff_vec_c, out=self.grad_Phi_buff[idx_buff]
            )
            dJdu += deltaT * (self.grad_J_buff_view0 + self.grad_J_buff_view1)
            dPhidu += deltaT * (self.grad_Phi_buff_view0 + self.grad_Phi_buff_view1)

        dJdu *= 0.5
        dPhidu *= 0.5

        return dJdu, dPhidu
        

    # -----------------------------------------------------------------------------

    def adjGrad_J(self, dataOpt, UserFcts, FreeDyn, Ctrl):
        """Gradient of the cost functioncal J w.r.t. uDach
        Numerical integration by the trapezoidal rule: use t_i , t_i+1"""

        """ t = t_f / init BDF routine """
        idx_buff = 0
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps - 1)
        tRight = FreeDyn.API.t
        self.BC_FDOP.get_consistent_BC_J(self.BDF, FreeDyn)
        UserFcts.get_lagrangian_dForceVars(dataOpt, FreeDyn, Ctrl)
        Ldu_adjP_fdu = (
            UserFcts.dLdFvars + self.BDF.adjP_J.T @ FreeDyn.SysMat.dForce_dFDparam
        )
        Ctrl.update_interp_vec_c(tRight / dataOpt.final_time)
        np.outer(Ldu_adjP_fdu, Ctrl.buff_vec_c, out=self.grad_J_buff[idx_buff])

        """ BDF order 1 """
        idx_buff = 1 - idx_buff
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps - 2)
        tLeft = FreeDyn.API.t
        deltaT = tRight - tLeft
        self.BDF.order1_single_step_J(UserFcts, FreeDyn, deltaT)
        UserFcts.get_lagrangian_dForceVars(dataOpt, FreeDyn, Ctrl)
        Ldu_adjP_fdu = (
            UserFcts.dLdFvars + self.BDF.adjP_J.T @ FreeDyn.SysMat.dForce_dFDparam
        )
        Ctrl.update_interp_vec_c(tLeft / dataOpt.final_time)
        np.outer(Ldu_adjP_fdu, Ctrl.buff_vec_c, out=self.grad_J_buff[idx_buff])
        dJdu = deltaT * (self.grad_J_buff_view0 + self.grad_J_buff_view1)

        """ BDF order 2 """
        for i in range(FreeDyn.num_time_steps - 3, -1, -1):
            idx_buff = 1 - idx_buff
            tRight = tLeft
            FreeDyn.update_next_step_adj_grad(i)
            tLeft = FreeDyn.API.t
            deltaT = tRight - tLeft
            self.BDF.order2_single_step_J(UserFcts, FreeDyn, deltaT)
            UserFcts.get_lagrangian_dForceVars(dataOpt, FreeDyn, Ctrl)
            Ldu_adjP_fdu = (
                UserFcts.dLdFvars + self.BDF.adjP_J.T @ FreeDyn.SysMat.dForce_dFDparam
            )
            Ctrl.update_interp_vec_c(tLeft / dataOpt.final_time)
            np.outer(Ldu_adjP_fdu, Ctrl.buff_vec_c, out=self.grad_J_buff[idx_buff])
            dJdu += deltaT * (self.grad_J_buff_view0 + self.grad_J_buff_view1)

        dJdu *= 0.5

        return dJdu

    # -----------------------------------------------------------------------------

    def adjGrad_Phi(self, dataOpt, UserFcts, FreeDyn, Ctrl):
        """Gradient of the final constraints Phi w.r.t. uDach
        Numerical integration by the trapezoidal rule: use t_i , t_i+1"""

        """ t = t_f / init BDF routine """
        idx_buff = 0
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps - 1)
        tRight = FreeDyn.API.t
        self.BC_FDOP.get_consistent_BC_Phi(self.BDF, UserFcts, FreeDyn)
        Ctrl.update_interp_vec_c(tRight / dataOpt.final_time)
        adjP_fdu = self.BDF.adjP_Phi.T @ FreeDyn.SysMat.dForce_dFDparam
        np.multiply.outer(adjP_fdu, Ctrl.buff_vec_c, out=self.grad_Phi_buff[idx_buff])

        """ BDF order 1 """
        idx_buff = 1 - idx_buff
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps - 2)
        tLeft = FreeDyn.API.t
        deltaT = tRight - tLeft
        self.BDF.order1_single_step_Phi(FreeDyn, deltaT)
        Ctrl.update_interp_vec_c(tLeft / dataOpt.final_time)
        adjP_fdu = self.BDF.adjP_Phi.T @ FreeDyn.SysMat.dForce_dFDparam
        np.multiply.outer(adjP_fdu, Ctrl.buff_vec_c, out=self.grad_Phi_buff[idx_buff])
        dPhidu = deltaT * (self.grad_Phi_buff_view0 + self.grad_Phi_buff_view1)

        """ BDF order 2 """
        for i in range(FreeDyn.num_time_steps - 3, -1, -1):
            idx_buff = 1 - idx_buff
            tRight = tLeft
            FreeDyn.update_next_step_adj_grad(i)
            tLeft = FreeDyn.API.t
            deltaT = tRight - tLeft
            self.BDF.order2_single_step_Phi(FreeDyn, deltaT)
            Ctrl.update_interp_vec_c(tLeft / dataOpt.final_time)
            adjP_fdu = self.BDF.adjP_Phi.T @ FreeDyn.SysMat.dForce_dFDparam
            np.multiply.outer(
                adjP_fdu, Ctrl.buff_vec_c, out=self.grad_Phi_buff[idx_buff]
            )
            dPhidu += deltaT * (self.grad_Phi_buff_view0 + self.grad_Phi_buff_view1)

        dPhidu *= 0.5

        return dPhidu

    # =============================================================================
    # Stand alone Adjoint gradients
    # =============================================================================

    def stand_alone_adjGrad_J(self, dataOpt, UserFcts, FreeDyn, Ctrl):
        """Gradient of the cost functioncal J w.r.t. uDach
        Numerical integration by the trapezoidal rule: use t_i , t_i+1"""

        """ t = t_f / init BDF routine """
        idx_buff = 0
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps - 1)
        tRight = FreeDyn.API.t
        self.BC_FDOP.get_consistent_BC_J(self.BDF, FreeDyn)
        UserFcts.get_lagrangian_dForceVars(dataOpt, FreeDyn, Ctrl)
        Ldu_adjP_fdu = (
            UserFcts.dLdFvars + self.BDF.adjP_J.T @ FreeDyn.SysMat.dForce_dFDparam
        )
        Ctrl.update_interp_vec_c(tRight / dataOpt.final_time)
        np.outer(Ldu_adjP_fdu, Ctrl.buff_vec_c, out=self.grad_J_buff[idx_buff])

        """ BDF order 1 """
        idx_buff = 1 - idx_buff
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps - 2)
        tLeft = FreeDyn.API.t
        deltaT = tRight - tLeft
        self.BDF.order1_single_step_J(UserFcts, FreeDyn, deltaT)
        UserFcts.get_lagrangian_dForceVars(dataOpt, FreeDyn, Ctrl)
        Ldu_adjP_fdu = (
            UserFcts.dLdFvars + self.BDF.adjP_J.T @ FreeDyn.SysMat.dForce_dFDparam
        )
        Ctrl.update_interp_vec_c(tLeft / dataOpt.final_time)
        np.outer(Ldu_adjP_fdu, Ctrl.buff_vec_c, out=self.grad_J_buff[idx_buff])
        dJdu = deltaT * (self.grad_J_buff_view0 + self.grad_J_buff_view1)

        """ BDF order 2 """
        for i in range(FreeDyn.num_time_steps - 3, -1, -1):
            idx_buff = 1 - idx_buff
            tRight = tLeft
            FreeDyn.update_next_step_adj_grad(i)
            tLeft = FreeDyn.API.t
            deltaT = tRight - tLeft
            self.BDF.order2_single_step_J(UserFcts, FreeDyn, deltaT)
            UserFcts.get_lagrangian_dForceVars(dataOpt, FreeDyn, Ctrl)
            Ldu_adjP_fdu = (
                UserFcts.dLdFvars + self.BDF.adjP_J.T @ FreeDyn.SysMat.dForce_dFDparam
            )
            Ctrl.update_interp_vec_c(tLeft / dataOpt.final_time)
            np.outer(Ldu_adjP_fdu, Ctrl.buff_vec_c, out=self.grad_J_buff[idx_buff])
            dJdu += deltaT * (self.grad_J_buff_view0 + self.grad_J_buff_view1)

        dJdu *= 0.5

        return dJdu

    # -----------------------------------------------------------------------------

    def stand_alone_adjGrad_Phi(self, dataOpt, UserFcts, FreeDyn, Ctrl):
        """Gradient of the final constraints Phi w.r.t. uDach
        Numerical integration by the trapezoidal rule: use t_i , t_i+1"""

        """ t = t_f / init BDF routine """
        idx_buff = 0
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps - 1)
        tRight = FreeDyn.API.t
        self.BC_FDOP.get_consistent_BC_Phi(self.BDF, UserFcts, FreeDyn)
        Ctrl.update_interp_vec_c(tRight / dataOpt.final_time)
        adjP_fdu = self.BDF.adjP_Phi.T @ FreeDyn.SysMat.dForce_dFDparam
        np.multiply.outer(adjP_fdu, Ctrl.buff_vec_c, out=self.grad_Phi_buff[idx_buff])

        """ BDF order 1 """
        idx_buff = 1 - idx_buff
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps - 2)
        tLeft = FreeDyn.API.t
        deltaT = tRight - tLeft
        self.BDF.order1_single_step_Phi(FreeDyn, deltaT)
        Ctrl.update_interp_vec_c(tLeft / dataOpt.final_time)
        adjP_fdu = self.BDF.adjP_Phi.T @ FreeDyn.SysMat.dForce_dFDparam
        np.multiply.outer(adjP_fdu, Ctrl.buff_vec_c, out=self.grad_Phi_buff[idx_buff])
        dPhidu = deltaT * (self.grad_Phi_buff_view0 + self.grad_Phi_buff_view1)

        """ BDF order 2 """
        for i in range(FreeDyn.num_time_steps - 3, -1, -1):
            idx_buff = 1 - idx_buff
            tRight = tLeft
            FreeDyn.update_next_step_adj_grad(i)
            tLeft = FreeDyn.API.t
            deltaT = tRight - tLeft
            self.BDF.order2_single_step_Phi(FreeDyn, deltaT)
            Ctrl.update_interp_vec_c(tLeft / dataOpt.final_time)
            adjP_fdu = self.BDF.adjP_Phi.T @ FreeDyn.SysMat.dForce_dFDparam
            np.multiply.outer(
                adjP_fdu, Ctrl.buff_vec_c, out=self.grad_Phi_buff[idx_buff]
            )
            dPhidu += deltaT * (self.grad_Phi_buff_view0 + self.grad_Phi_buff_view1)

        dPhidu *= 0.5

        return dPhidu

# -----------------------------------------------------------------------------
