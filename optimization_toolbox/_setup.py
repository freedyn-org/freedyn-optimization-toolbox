from __future__ import annotations
from typing import Sequence, Union
import numpy as np


from user_fcts import UserFunctions


from .toolbox import Toolbox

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
def OptimCtrl(
    fds_path: str, fds_name: str,
    fds_dForce_dparam_name: Sequence[str],
    fds_meas_name: Sequence[str] | None,
    fds_ctrl_name: Sequence[str] | None,
    num_ctrls: int, 
    num_ctrl_grid_nodes: int, 
    final_time: float, 
    final_state: Union[np.ndarray, None],
    path_FDdll: None | str) -> Toolbox:
    
    num_FD_pars = 0
    num_optVars = num_ctrls * num_ctrl_grid_nodes
    
    if final_state is None:
        num_xF = 0
    else:
        num_xF = len(final_state)

    freedyn = FreeDyn(path_FDdll, fds_path, fds_name, 
                      fds_ctrl_name, fds_meas_name, fds_dForce_dparam_name,
                      num_FD_pars)
    ctrl = Control(num_ctrls, num_ctrl_grid_nodes)
    userFcts = UserFunctions(freedyn.nDof, num_xF, num_ctrls)
    adjGrads = adjGrads_OCP(freedyn, ctrl, num_xF)
    optim_task = OptimTask(UpdateOCP, userFcts, adjGrads, freedyn, ctrl, 
                          num_optVars, num_xF, final_time, final_state)
    
    
    return Toolbox(freedyn, ctrl, optim_task)

# =============================================================================
# Optimal control problem with free final time
# =============================================================================
def TimeOptimCtrl(
    fds_path: str, fds_name: str,
    fds_dForce_dparam_name: Sequence[str],
    fds_meas_name: Sequence[str] | None,
    fds_ctrl_name: Sequence[str] | None,
    num_ctrls: int, 
    num_ctrl_grid_nodes: int, 
    final_time: float, 
    final_state: Union[np.ndarray, None],
    path_FDdll: None | str) -> Toolbox:
    
    num_FD_pars = 0
    num_optVars = 1 + num_ctrls * num_ctrl_grid_nodes
    
    if final_state is None:
        num_xF = 0
    else:
        num_xF = len(final_state)
    
    freedyn = FreeDyn(path_FDdll, fds_path, fds_name, 
                      fds_ctrl_name, fds_meas_name, fds_dForce_dparam_name,
                      num_FD_pars)
    ctrl = Control(num_ctrls, num_ctrl_grid_nodes)
    userFcts = UserFunctions(freedyn.nDof, num_xF, num_ctrls)
    adjGrads = adjGrads_TOCP(freedyn, ctrl, num_xF)
    optim_task = OptimTask(UpdateTOCP, userFcts, adjGrads, freedyn, ctrl, 
                          num_optVars, num_xF, final_time, final_state)
    
    return Toolbox(freedyn, ctrl, optim_task)

# =============================================================================
# Parameter Identification with fixed final time
# =============================================================================
def ParamIdent(
    fds_path: str, fds_name: str,
    fds_dForce_dparam_name: Sequence[str],
    fds_meas_name: Sequence[str] | None,
    fds_ctrl_name: Sequence[str] | None,
    num_ctrls: int, 
    num_ctrl_grid_nodes: int, 
    final_time: float, 
    final_state: Union[np.ndarray, None],
    path_FDdll: None | str) -> Toolbox:
    
    num_FD_pars = len(fds_dForce_dparam_name)
    num_optVars = num_FD_pars
    
    if final_state is None:
        num_xF = 0
    else:
        num_xF = len(final_state)

    freedyn = FreeDyn(path_FDdll, fds_path, fds_name, 
                      fds_ctrl_name, fds_meas_name, fds_dForce_dparam_name,
                      num_FD_pars)
    ctrl = Control(num_ctrls, num_ctrl_grid_nodes)
    userFcts = UserFunctions(freedyn.nDof, num_xF, num_FD_pars)
    adjGrads = adjGrads_Param(freedyn, num_xF)
    optim_task = OptimTask(UpdateParamIdent, userFcts, adjGrads, freedyn, ctrl, 
                          num_optVars, num_xF, final_time, final_state)
    
    
    return Toolbox(freedyn, ctrl, optim_task)