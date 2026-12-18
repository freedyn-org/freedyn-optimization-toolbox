### Example-Dependent Files

| File name `*.py`               | Tasks                                                                           |
|--------------------------------|---------------------------------------------------------------------------------|
| `main_*`                       | Provides the FreeDyn Optimization Toolbox the necessary parameters              |
| `user_fcts`                    | Definition of cost functional and final constraints including their derivatives |
| `templates/template_user_fcts` | Template of `user_fcts.py` for a custom optimization                            |

### Files of FreeDyn Optimization Toolbox

| File name `*.py`                           | Tasks                                                                 |
|--------------------------------------------|-----------------------------------------------------------------------|
| `__init__`                                 | Integration of methods based on the optimization task                 |
| `adj_grad_wrt_freedyn_param`               | Computes adjoint gradients - Parameter-Identification                 |
| `adj_grad_wrt_u_grid_nodes`                | Computes adjoint gradients - Optimal Control Problem                  |
| `adj_grad_wrt_u_grid_nodes_and_final_time` | Computes adjoint gradients - Time-Optimal Control Problem             |
| `bdf_routine_core`                         | Backward Differentiation Formula - common functions and memory buffer |
| `bdf_routine_dense_physical_time`          | BDF order 1 and 2 for dense system matrices                           |
| `bdf_routine_sparse_physical_time`         | BDF order 1 and 2 for sparse system matrices                          |
| `consistent_boundary_conditions`           | Provides consistent boundary conditions for the adjoint systems       |
| `ctrl_cubic_spline_zero_clamped`           | Provides cubic spline interpolation for control                       |
| `freedyn_management`                       | Interface to FreeDyn & its API                                        |
| `freedyn_optim_buffers`                    | Memory buffers for FreeDyn system matrices and derivatives            |
| `optimization_task`                        | Defines the optimization problem                                      |
| `toolbox`                                  | Interface to third-party optimization toolbox                         |
| `update_optim_vars_if_changed`             | Reuse or compute solution in FreeDyn                                  |
