import sys
from pathlib import Path
import numpy as np
import scipy as sp
import matplotlib
import matplotlib.pyplot as plt
#
# -----------------------------------------------------------------------------
#
# Path of main file
path_main = Path(__file__).resolve().parent

# Load user fcts
from user_fcts import UserFcts
#
# -----------------------------------------------------------------------------
#
""" FreeDyn dll and Python bindings paths  """
# Path to FreeDyn dll
# Use None: if pip install freedyn
# Define path when Python bindings are download from GitHub without installing
path_FDdll = None

# Path to FreeDyn API 
# Use None: if pip install freedyn
# Define path when Python bindings are download from GitHub without installing
path_FDApi = None

if path_FDApi is not None:
    sys.path.insert(0, path_FDApi)
#
# -----------------------------------------------------------------------------
#
""" Freedyn Optimization Toolbox """
# Path to optimization_toolbox
path_folder_optim_toolbox = str(path_main.parent.parent)
sys.path.insert(0, path_folder_optim_toolbox)
from optimization_toolbox import OptimTB
#
# -----------------------------------------------------------------------------
#
""" FDS - File """
fds_path = path_main                                        # Path of *.fds
fds_name = 'OptCtrl_NonlinearSpringPendulum'                # Name of *.fds (without file typ)
fds_dForce_dparam_name = ["fdu_x", "fdu_y", "fdu_z"]        # FreeDyn param for df / dparam
fds_meas_name = None                                        # FreeDyn measures
fds_ctrl_name = ["uDach_x", "uDach_y", "uDach_z"]           # FreeDyn control splines
#
# -----------------------------------------------------------------------------
#
""" Define controls """
num_ctrls = 3              # number of controls
num_ctrl_grid_nodes = 10   # number of grid nodes per control

uDachInit = np.zeros(num_ctrls * num_ctrl_grid_nodes)
#
# -----------------------------------------------------------------------------
#
""" Define final state of the MBS system """
final_time = 5                             # final time
final_state = np.array([2,-10,-4,0,0,0])   # final constraints | if no, set: None
#
# -----------------------------------------------------------------------------
#
""" Define initial values for optimization variables zInit"""
zInit = uDachInit
#
# -----------------------------------------------------------------------------
#
"""  Choose Optimization with/without final constraints Phi """
# Use "OptimCtrl" for Optimal Control Problems with fixed final time
# Use "TimeOptimCtrl" for Optimal Control Problems with free final time
# Use "ParamIdent" for Parameter-Identification with fixed final time
#
TB = OptimTB.OptimCtrl(UserFcts, path_FDdll, fds_path, fds_name,
                       fds_dForce_dparam_name, fds_meas_name, fds_ctrl_name,
                       num_ctrls, num_ctrl_grid_nodes,
                       final_time, final_state)
#
# -----------------------------------------------------------------------------
#
"""  Set up of the optimization-toolbox """
# Add or comment out – according to the optimization problem
res = sp.optimize.minimize(method      = 'SLSQP',                              # optimization method
                           x0          = zInit,                                # initial values
                           # bounds      = sp.optimize.Bounds(lb, ub),           # lower/upper bounds of z
                           fun         = TB.cost_fct_J,                        # cost function
                           jac         = TB.grad_cost_fct_J,                   # gradient of cost function
                           constraints = {'type':'eq',                         # non-linear constraints
                                          'fun':TB.final_constr_eq_Phi, 
                                          'jac':TB.grad_final_constr_eq_Phi},
                           options     = {'disp': True, 
                                          'iprint': 2, 
                                          'ftol': 1e-8, 
                                          'eps':1e-8, 
                                          'maxiter': 50}                       # optimization options
                           )
#
# -----------------------------------------------------------------------------
#
""" Update optimization variables in class and rerun simulation """
TB.new_opt_vars(res.x)
# TB.FreeDyn.write_ctrl_dataSPL()
#
# -----------------------------------------------------------------------------
#
""" Get data for plots """
t = np.zeros(TB.FreeDyn.num_time_steps)                    # physical time t
tau = np.zeros(TB.FreeDyn.num_time_steps)                  # normalized time scale [0;1]
uInit = np.zeros((num_ctrls, TB.FreeDyn.num_time_steps))   # initial control
u = np.zeros((num_ctrls, TB.FreeDyn.num_time_steps))       # optimal control
q = np.zeros((TB.FreeDyn.nDof, TB.FreeDyn.num_time_steps))      # gen. red. coordinates
qD = np.zeros((TB.FreeDyn.nDof, TB.FreeDyn.num_time_steps))     # gen. red. velocities
spring_l = np.zeros(TB.FreeDyn.num_time_steps)             # length of the spring

for i in range(TB.FreeDyn.num_time_steps-1, -1, -1): 
   TB.FreeDyn.fetch_and_update_states_at_index(i)
   t[i] = TB.FreeDyn.API.t
   tau[i] = t[i]/TB.OptimTask.final_time
   uInit[:,i] = TB.Ctrl.get_u(t[i], TB.OptimTask.final_time, uDachInit)
   u[:,i] = TB.Ctrl.get_u(t[i], TB.OptimTask.final_time, TB.OptimTask.FD_ctrl_grid_nodes)  
   q[:,i] = TB.FreeDyn.API.Q[:, 0]
   qD[:,i] = TB.FreeDyn.API.Qd[:, 0]
   spring_l[i] = TB.FreeDyn.API.get_measure_value("l") 
#
# -----------------------------------------------------------------------------
#
""" Plots """
matplotlib.rcParams.update({'font.size': 12})
f = plt.figure(figsize=(12,8))

# plot relative motion
ax1 = f.add_subplot(2,2,1)
ax1.plot(t, q[0,:], c = 'blue', linewidth = 2, label = "x")
ax1.plot(t, q[1,:], c = 'green', linewidth = 2, label = "y")
ax1.plot(t, q[2,:], c = 'darkorange', linewidth = 2, label = "z")
ax1.scatter(np.array([final_time,final_time,final_time]), final_state[0:3], c = 'r', marker = 'x', label = "xf")
ax1.set_xlabel('Time in s')
ax1.set_ylabel('Position in m')
ax1.legend(loc='upper left',ncols = 2)
ax1.grid()

# plot relative veloctiy
ax2 = f.add_subplot(2,2,2)
ax2.plot(t, qD[0,:], c = 'blue', linewidth = 2, label = "vx")
ax2.plot(t, qD[1,:], c = 'green', linewidth = 2, label = "vy")
ax2.plot(t, qD[2,:], c = 'darkorange', linewidth = 2, label = "vz")
ax2.scatter(np.array([final_time,final_time,final_time]), final_state[3:6], c = 'r', marker = 'x', label = "vf")
ax2.set_xlabel('Time in s')
ax2.set_ylabel('Velocity in m/s')
ax2.legend(loc='lower left',ncols = 4)
ax2.grid()

# plot control
ax3 = f.add_subplot(2,2,3)
ax3.plot(tau, u[0,:], c = 'blue', linewidth = 2, label = "ux")
ax3.plot(tau, u[1,:], c = 'green', linewidth = 2, label = "uy")
ax3.plot(tau, u[2,:], c = 'darkorange', linewidth = 2, label = "uz")
ax3.set_ylabel('control in Nm')
ax3.set_xlabel('normalized time')
ax3.grid()
ax3.legend(loc='upper center',ncols = 3)
ax3.set_xlim([0, 1])

# Plot Spring length
ax4 = f.add_subplot(2,2,4)
ax4.plot(t, spring_l, c = 'blue', linewidth = 2)
ax4.set_ylabel('Spring length in m')
ax4.set_xlabel('Time in s')
ax4.grid()

plt.show()
#
# -----------------------------------------------------------------------------
#
TB.FreeDyn.delete_model()