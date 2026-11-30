### Example-Dependent Files

| File name    | Tasks                                                                           |
|--------------|---------------------------------------------------------------------------------|
| main_*.py    | Provides the FreeDyn Optimization Toolbox the necessary parameters              |
| user_fcts.py | Definition of cost functional and final constraints including their derivatives |

### Files of FreeDyn Optimization Toolbox

| File name                         | Tasks                                                                 |
|-----------------------------------|-----------------------------------------------------------------------|
| __init__.py                       | Integration of methods based on the optimization task                 |
| adjGrad_wrt_FD_param.py           | Computes adjoint gradients - Parameter-Identification                 |
| adjGrad_wrt_u_and_tF_FDOP.py      | Computes adjoint gradients - Time-Optimal Control Problem             |
| adjGrad_wrt_u_FDOP.py             | Computes adjoint gradients - Optimal Control Problem                  |
| BDF_core.py                       | Backward Differentiation Formula - common functions and memory buffer |
| BDF_dense_physical_time.py        | BDF order 1 and 2 for dense system matrices                           |
| BDF_sparse_physical_time.py       | BDF order 1 and 2 for sparse system matrices                          |
| consistent_boundary_conditions.py | Provides consistent boundary conditions for the adjoint systems       |
| control_cubSPL_zeroClamped.py     | Provides cubic spline interpolation for control                       |
| FreeDyn_management.py             | Interface to FreeDyn & its API                                        |
| FreeDyn_optim_buffers.py          | Memory buffers for FreeDyn system matrices and derivatives            |
| optimization_task.py              | Defines the optimization problem                                      |
| toolbox.py                        | Interface to third-party optimization toolbox                         |
| update_optim_vars_if_changed.py   | Reuse or compute solution in FreeDyn                                  |
