import numpy as np

from .bdf_routine_core import BDF
from .consistent_boundary_conditions import CoreBC


class adjGrads_TOCP:
    def __init__(self, FreeDyn, num_ctrls, num_grid_nodes, num_xF):

        self.BC_FDOP = CoreBC.create(FreeDyn, num_xF)
        self.BDF = BDF.create(FreeDyn, num_xF)

        self.grad_J_uDach_buff = np.zeros((2, num_ctrls, num_grid_nodes))
        self.grad_J_uDach_buff_view0 = self.grad_J_uDach_buff[0].reshape(-1)
        self.grad_J_uDach_buff_view1 = self.grad_J_uDach_buff[1].reshape(-1)

        if num_xF > 0:
            ctrl_all = num_ctrls * num_grid_nodes
            self.grad_Phi_uDach_buff = np.zeros((2, num_xF, num_ctrls, num_grid_nodes))
            self.grad_Phi_uDach_buff_view0 = self.grad_Phi_uDach_buff[0].reshape(
                num_xF, ctrl_all
            )
            self.grad_Phi_uDach_buff_view1 = self.grad_Phi_uDach_buff[1].reshape(
                num_xF, ctrl_all
            )

    # =============================================================================
    # Adjoint gradients
    # =============================================================================

    def adjGrad_J(self, dataOpt, UserFcts, FreeDyn, Ctrl):
        """Gradient of the cost functioncal J w.r.t. uDach + final time t_f
        Numerical integration by the trapezoidal rule: use t_i , t_i+1"""
        gradJ = np.zeros(dataOpt.num_opt_vars)
        Ctrl.dcdtau_invar_iter_times_grid_nodes(
            dataOpt.final_time, dataOpt.FD_ctrl_grid_nodes
        )

        """ t = t_f / init BDF routine """
        idx_buff = 0
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps - 1)
        tRight = FreeDyn.API.t
        self.BC_FDOP.get_consistent_BC_J(self.BDF, FreeDyn)
        UserFcts.get_lagrangian_dForceVars(dataOpt, FreeDyn, Ctrl)
        Ldu_adjP_fdu = (
            UserFcts.dLdFvars + self.BDF.adjP_J.T @ FreeDyn.SysMat.dForce_dFDparam
        )
        Ctrl.update_interp_vec_and_dcdtau_times_grid_nodes(tRight / dataOpt.final_time)
        np.outer(Ldu_adjP_fdu, Ctrl.buff_vec_c, out=self.grad_J_uDach_buff[idx_buff])
        integrand_tF_Right = tRight * (Ldu_adjP_fdu @ Ctrl.buff_dcdtau_times_grid_nodes)
        L_tF = UserFcts.get_lagrangian(
            dataOpt, FreeDyn, Ctrl
        )  # is added at the end, otherwise multiplied by 0.5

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
        Ctrl.update_interp_vec_and_dcdtau_times_grid_nodes(tLeft / dataOpt.final_time)
        np.outer(Ldu_adjP_fdu, Ctrl.buff_vec_c, out=self.grad_J_uDach_buff[idx_buff])
        integrand_tF_Left = tLeft * (Ldu_adjP_fdu @ Ctrl.buff_dcdtau_times_grid_nodes)
        gradJ[0] -= deltaT * (integrand_tF_Left + integrand_tF_Right)
        gradJ[1:] += deltaT * (
            self.grad_J_uDach_buff_view0 + self.grad_J_uDach_buff_view1
        )

        """ BDF order 2 """
        for i in range(FreeDyn.num_time_steps - 3, -1, -1):
            idx_buff = 1 - idx_buff
            integrand_tF_Right = integrand_tF_Left
            tRight = tLeft
            FreeDyn.update_next_step_adj_grad(i)
            tLeft = FreeDyn.API.t
            deltaT = tRight - tLeft
            self.BDF.order2_single_step_J(UserFcts, FreeDyn, deltaT)
            UserFcts.get_lagrangian_dForceVars(dataOpt, FreeDyn, Ctrl)
            Ldu_adjP_fdu = (
                UserFcts.dLdFvars + self.BDF.adjP_J.T @ FreeDyn.SysMat.dForce_dFDparam
            )
            Ctrl.update_interp_vec_and_dcdtau_times_grid_nodes(
                tLeft / dataOpt.final_time
            )
            np.outer(
                Ldu_adjP_fdu, Ctrl.buff_vec_c, out=self.grad_J_uDach_buff[idx_buff]
            )
            integrand_tF_Left = tLeft * (
                Ldu_adjP_fdu @ Ctrl.buff_dcdtau_times_grid_nodes
            )
            gradJ[0] -= deltaT * (integrand_tF_Left + integrand_tF_Right)
            gradJ[1:] += deltaT * (
                self.grad_J_uDach_buff_view0 + self.grad_J_uDach_buff_view1
            )

        gradJ *= 0.5
        gradJ[0] += L_tF  # is added here, otherwise multiplied by 0.5

        return gradJ

    # -----------------------------------------------------------------------------

    def adjGrad_Phi(self, dataOpt, UserFcts, FreeDyn, Ctrl):
        """Gradient of the final constraints Phi w.r.t. uDach + final time t_f
        Numerical integration by the trapezoidal rule: use t_i , t_i+1"""
        gradPhi = np.zeros([dataOpt.num_xF, dataOpt.num_opt_vars])
        Ctrl.dcdtau_invar_iter_times_grid_nodes(
            dataOpt.final_time, dataOpt.FD_ctrl_grid_nodes
        )

        """ t = t_f / init BDF routine """
        idx_buff = 0
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps - 1)
        tRight = FreeDyn.API.t
        self.BC_FDOP.get_consistent_BC_Phi(
            self.BDF, UserFcts, FreeDyn
        )  # this updates dPhidq and dPhidv
        dPhidt_tF = (
            UserFcts.dPhidq @ FreeDyn.API.Qd[:, 0]
            + UserFcts.dPhidv @ FreeDyn.API.Qdd[:, 0]
        )  # is added at the end, otherwise multiplied by 0.5y()
        adjP_fdu = self.BDF.adjP_Phi.T @ FreeDyn.SysMat.dForce_dFDparam
        Ctrl.update_interp_vec_and_dcdtau_times_grid_nodes(tRight / dataOpt.final_time)
        np.multiply.outer(
            adjP_fdu, Ctrl.buff_vec_c, out=self.grad_Phi_uDach_buff[idx_buff]
        )
        integrand_tF_Right = tRight * (adjP_fdu @ Ctrl.buff_dcdtau_times_grid_nodes)

        """ BDF order 1 """
        idx_buff = 1 - idx_buff
        FreeDyn.update_next_step_adj_grad(FreeDyn.num_time_steps - 2)
        tLeft = FreeDyn.API.t
        deltaT = tRight - tLeft
        self.BDF.order1_single_step_Phi(FreeDyn, deltaT)
        adjP_fdu = self.BDF.adjP_Phi.T @ FreeDyn.SysMat.dForce_dFDparam
        Ctrl.update_interp_vec_and_dcdtau_times_grid_nodes(tLeft / dataOpt.final_time)
        np.multiply.outer(
            adjP_fdu, Ctrl.buff_vec_c, out=self.grad_Phi_uDach_buff[idx_buff]
        )
        integrand_tF_Left = tLeft * (adjP_fdu @ Ctrl.buff_dcdtau_times_grid_nodes)
        gradPhi[:, 0] -= deltaT * (integrand_tF_Left + integrand_tF_Right)
        gradPhi[:, 1:] += deltaT * (
            self.grad_Phi_uDach_buff_view0 + self.grad_Phi_uDach_buff_view1
        )

        """ BDF order 2 """
        for i in range(FreeDyn.num_time_steps - 3, -1, -1):
            idx_buff = 1 - idx_buff
            integrand_tF_Right = integrand_tF_Left
            tRight = tLeft
            FreeDyn.update_next_step_adj_grad(i)
            tLeft = FreeDyn.API.t
            deltaT = tRight - tLeft
            self.BDF.order2_single_step_Phi(FreeDyn, deltaT)
            adjP_fdu = self.BDF.adjP_Phi.T @ FreeDyn.SysMat.dForce_dFDparam
            Ctrl.update_interp_vec_and_dcdtau_times_grid_nodes(
                tLeft / dataOpt.final_time
            )
            np.multiply.outer(
                adjP_fdu, Ctrl.buff_vec_c, out=self.grad_Phi_uDach_buff[idx_buff]
            )
            integrand_tF_Left = tLeft * (adjP_fdu @ Ctrl.buff_dcdtau_times_grid_nodes)
            gradPhi[:, 0] -= deltaT * (integrand_tF_Left + integrand_tF_Right)
            gradPhi[:, 1:] += deltaT * (
                self.grad_Phi_uDach_buff_view0 + self.grad_Phi_uDach_buff_view1
            )

        gradPhi *= 0.5
        gradPhi[:, 0] += dPhidt_tF  # is added here, otherwise multiplied by 0.5

        return gradPhi


# -----------------------------------------------------------------------------
