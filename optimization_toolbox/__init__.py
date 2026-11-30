from __future__ import annotations
from typing import Sequence, Union
import numpy as np


from .toolbox import OptimTB

from .update_optim_vars_if_changed import UpdateOCP, UpdateTOCP, UpdateParamIdent
from .optimization_task import OptimTask
from .FreeDyn_management import FreeDyn
from .control_cubSPL_zeroClamped import Control

from .adjGrad_wrt_u_FDOP import adjGrads_OCP
from .adjGrad_wrt_u_and_tF_FDOP import adjGrads_TOCP
from .adjGrad_wrt_FD_param import adjGrads_Param

# =============================================================================
# Optimal control problem with fixed final time
# =============================================================================
def _setup_optim_ctrl(user_fcts,
                      path_FDdll: None | str,
                      fds_path: str, 
                      fds_name: str,
                      fds_dForce_dparam_name: Sequence[str],
                      fds_meas_name: Sequence[str] | None,
                      fds_ctrl_name: Sequence[str],
                      num_ctrls: int, 
                      num_ctrl_grid_nodes: int, 
                      final_time: float, 
                      final_state: Union[np.ndarray, None]) -> OptimTB:
    
    num_optVars = num_ctrls * num_ctrl_grid_nodes
    num_xF = 0 if final_state is None else len(final_state)

    freedyn = FreeDyn(path_FDdll, fds_path, fds_name, fds_dForce_dparam_name)
    ctrl = Control(num_ctrls, num_ctrl_grid_nodes, fds_ctrl_name)
    userFcts = user_fcts(fds_meas_name, freedyn.nDof, num_xF, num_ctrls)
    adjGrads = adjGrads_OCP(freedyn, ctrl, num_xF)
    optim_task = OptimTask(UpdateOCP, userFcts, adjGrads, freedyn, ctrl, 
                          num_optVars, num_xF, final_time, final_state,
                          None)
    
    
    return OptimTB(freedyn, ctrl, optim_task)

# =============================================================================
# Optimal control problem with free final time
# =============================================================================
def _setup_time_optim_ctrl(user_fcts,
                           path_FDdll: None | str,
                           fds_path: str,
                           fds_name: str,
                           fds_dForce_dparam_name: Sequence[str],
                           fds_meas_name: Sequence[str] | None,
                           fds_ctrl_name: Sequence[str],
                           num_ctrls: int, 
                           num_ctrl_grid_nodes: int, 
                           final_time: float, 
                           final_state: Union[np.ndarray, None]) -> OptimTB:
    
    num_optVars = 1 + num_ctrls * num_ctrl_grid_nodes
    num_xF = 0 if final_state is None else len(final_state)
    
    freedyn = FreeDyn(path_FDdll, fds_path, fds_name, fds_dForce_dparam_name)
    ctrl = Control(num_ctrls, num_ctrl_grid_nodes, fds_ctrl_name)
    userFcts = user_fcts(fds_meas_name, freedyn.nDof, num_xF, num_ctrls)
    adjGrads = adjGrads_TOCP(freedyn, ctrl, num_xF)
    optim_task = OptimTask(UpdateTOCP, userFcts, adjGrads, freedyn, ctrl, 
                          num_optVars, num_xF, final_time, final_state, 
                          None)
    
    return OptimTB(freedyn, ctrl, optim_task)

# =============================================================================
# Parameter Identification with fixed final time
# =============================================================================
def _setup_param_ident(user_fcts,
                       path_FDdll: None | str,
                       fds_path: str,
                       fds_name: str,
                       fds_dForce_dparam_name: Sequence[str],
                       fds_meas_name: Sequence[str] | None,
                       final_time: float, 
                       final_state: Union[np.ndarray, None]) -> OptimTB:
    
    num_optVars = len(fds_dForce_dparam_name)
    num_xF = 0 if final_state is None else len(final_state)

    freedyn = FreeDyn(path_FDdll, fds_path, fds_name, fds_dForce_dparam_name)
    ctrl = None
    userFcts = user_fcts(fds_meas_name, freedyn.nDof, num_xF, num_optVars)
    adjGrads = adjGrads_Param(freedyn, num_xF, num_optVars)
    optim_task = OptimTask(UpdateParamIdent, userFcts, adjGrads, freedyn, ctrl, 
                          num_optVars, num_xF, final_time, final_state,
                          fds_dForce_dparam_name)
    
    
    return OptimTB(freedyn, ctrl, optim_task)


# =============================================================================
# Attach tasks to OptimTB
# =============================================================================

OptimTB.OptimCtrl = staticmethod(_setup_optim_ctrl)
OptimTB.TimeOptimCtrl = staticmethod(_setup_time_optim_ctrl)
OptimTB.ParamIdent = staticmethod(_setup_param_ident)


__all__ = ["OptimTB"]