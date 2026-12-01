import numpy as np

class Control:
    
    def __init__(self, num_ctrls, num_grid_nodes):
        
        # Number of controls, control grid nodes and normalized time scale of grid nodes
        self.num_ctrls = num_ctrls
        self.num_grid_nodes = num_grid_nodes
        self.grid_tau = np.linspace(0, 1, num_grid_nodes)
        
        # Pre-compute invariant part of interpolation vector/matrix ONCE
        self.spline_invar()
        
        # Buffers for optim loops
        self.buff_vec_c = np.zeros(num_grid_nodes)
        self.buff_dcdtau_times_grid_nodes = np.zeros(num_ctrls)

# -----------------------------------------------------------------------------

    def get_u(self, time_point_in_sec, final_time, ctrl_grid_nodes):
        
        """ Returns the control for time_point t = [t_0 , t_f] """
        
        if ctrl_grid_nodes.ndim == 1:
            matC = self.get_interp_mat_c(time_point_in_sec / final_time)
            return matC @ ctrl_grid_nodes
        else:
            self.update_interp_vec_c(time_point_in_sec / final_time)
            return np.dot(self.buff_vec_c, ctrl_grid_nodes)
        
# =============================================================================
# Spline invariant / partial invariant
# =============================================================================
    def spline_invar(self):
        
        """ Invariant part of interpolation vector/matrix: inv(A) times K """
        
        s = self.num_grid_nodes - 1   # number of Splines
        dim_coeffs = 3*s
    
        matA = np.zeros((dim_coeffs, dim_coeffs))
        matK = np.zeros((dim_coeffs, self.num_grid_nodes))
        
        # vecs with idx from 0 to s-1 | s-2
        vec_dim_s = np.arange(s)
        vec_dim_s1 = np.arange(s-1)
        
        # row idx of Eq. 72 I) II) III)
        rows_I = 1 + 3 * vec_dim_s
        rows_II = 2 + 3 * vec_dim_s1
        rows_III = 3 + 3 * vec_dim_s1
        
        # precompute time diffs
        h = np.diff(self.grid_tau)
        h_pow_2 = h * h
        h_pow_3 = h * h_pow_2
                 
        # Build matrix A and matrix K
        # Note: coeffSPL is NOT like in Eq. 71: b_{0} ... b_{s-1}, c_{0} ... c_{s-1}, d_{0} ... d_{s-1}
        #       coeffSPL is collected - b_{0}, c_{0}, d_{0}, ... b_{s-1}, c_{s-1}, d_{s-1}
        
        # Eq 72
        matA[0,0] = 1                                       # BC - Coeffs b_{0}

        # Eq 70 - I
        matA[rows_I, 3 * vec_dim_s] = h                        # Coeffs b_{i}
        matA[rows_I, 3 * vec_dim_s + 1] = h_pow_2              # Coeffs c_{i}
        matA[rows_I, 3 * vec_dim_s + 2] = h_pow_3              # Coeffs d_{i}
        matK[rows_I, vec_dim_s] = 1                            # Coeffs u_{i}
        matK[rows_I, vec_dim_s + 1] = -1                       # Coeffs u_{i+1}
            
        # Eq 70 - II
        matA[rows_II, 3 * vec_dim_s1] = 1                      # Coeffs b_{i}
        matA[rows_II, 3 * vec_dim_s1 + 1] = 2 * h[:-1]         # Coeffs c_{i}
        matA[rows_II, 3 * vec_dim_s1 + 2] = 3 * h_pow_2[:-1]   # Coeffs d_{i}
        matA[rows_II, 3 * vec_dim_s1 + 3] = -1                 # Coeffs b_{i+1}
            
        # Eq 70 - III
        matA[rows_III, 3 * vec_dim_s1 + 1] = 2                 # Coeffs c_{i}
        matA[rows_III, 3 * vec_dim_s1 + 2] = 6 * h[:-1]        # Coeffs d_{i}
        matA[rows_III, 3 * vec_dim_s1 + 4] = -2                # Coeffs c_{i+1}
        
        # Eq 73
        matA[-1, 3 * s - 3] = 1                           # BC - Coeffs b_{s-1}
        matA[-1, 3 * s - 2] = 2 * h[-1]                   # BC - Coeffs c_{s-1}
        matA[-1, 3 * s - 1] = 3 * h_pow_2[-1]             # BC - Coeffs d_{s-1}
        
        # Minus for the c-vector
        self.ctrl_invA_times_K = - np.linalg.solve(matA,matK)  
# -----------------------------------------------------------------------------

    def dcdtau_invar_iter_times_grid_nodes(self, final_time, ctrl_grid_nodes):
        
        """ Quasi-Invariant part of dc / dtau times control grid nodes
            Invariant for 1 optim iteration """

        inv_tF_squared = 1 / (final_time * final_time)
        self.dcdtau_invar_times_grid_nodes = self.ctrl_invA_times_K @ ctrl_grid_nodes
        self.dcdtau_invar_times_grid_nodes *= inv_tF_squared
        self.dcdtau_invar_times_grid_nodes[1::3] *= 2
        self.dcdtau_invar_times_grid_nodes[2::3] *= 3 
        
# =============================================================================
# Spline intervals
# =============================================================================

    def spline_interval_and_idx_mat(self, tau):
        
        """ Spline interval, in which tau belongs 
            idx_mat: rows of invariant matrices for this spline interval """
        
        idx = np.searchsorted(self.grid_tau, tau)
        spline_interval = min(max(0, idx - 1), self.num_grid_nodes-2)
        idx_mat = 3*spline_interval
        
        return spline_interval, idx_mat

# =============================================================================
# Interpolation vector and matrix
# =============================================================================

    def core_interp_vec_c(self, spline_interval, idx_mat, delta_tau):
        
        """ Compute spline interpolation vector c(tau) """
        
        # Note: ctrl_invA_times_K includes already the minus
        self.buff_vec_c[:] = self.ctrl_invA_times_K[idx_mat + 2, :]
        self.buff_vec_c *= delta_tau
        self.buff_vec_c += self.ctrl_invA_times_K[idx_mat + 1, :]
        self.buff_vec_c *= delta_tau
        self.buff_vec_c += self.ctrl_invA_times_K[idx_mat, :] 
        self.buff_vec_c *= delta_tau
            
        self.buff_vec_c[spline_interval] += 1.0
# -----------------------------------------------------------------------------

    def update_interp_vec_c(self, tau):
        
        """ Interface to adjoint gradient computation - spline interpolation vector c(tau) """
        
        spl_intvl, idx_mat = self.spline_interval_and_idx_mat(tau)
        delta_tau = tau - self.grid_tau[spl_intvl]
        self.core_interp_vec_c(spl_intvl, idx_mat, delta_tau)
# -----------------------------------------------------------------------------

    def get_interp_mat_c(self, time_point):
        
        """ Compute spline interpolation matrix C(tau) """
        
        self.update_interp_vec_c(time_point)
        matC = np.zeros([self.num_ctrls, self.num_ctrls*self.num_grid_nodes])
        
        for i in range(0, self.num_ctrls):
             matC[i,i*self.num_grid_nodes:(i+1)*self.num_grid_nodes] = self.buff_vec_c
          
        return matC

# =============================================================================
# Derivative of interpolation vector/matrix w.r.t. normalized time scale
# =============================================================================

    def core_dcdtau_times_grid_nodes(self, idx_mat, delta_tau):
        
        """ Compute derivative of interp vec w.r.t. normalized time scale times grid_nodes"""
        
        # Note: SPL_coeffs_bcd includes already the minus
        self.buff_dcdtau_times_grid_nodes[:] = self.dcdtau_invar_times_grid_nodes[idx_mat + 2]
        self.buff_dcdtau_times_grid_nodes *= delta_tau
        self.buff_dcdtau_times_grid_nodes += self.dcdtau_invar_times_grid_nodes[idx_mat + 1]
        self.buff_dcdtau_times_grid_nodes *= delta_tau
        self.buff_dcdtau_times_grid_nodes += self.dcdtau_invar_times_grid_nodes[idx_mat]  
        
# =============================================================================
# Interpolation vector/matrix + Derivative w.r.t. normalized time scale
# =============================================================================

    def update_interp_vec_and_dcdtau_times_grid_nodes(self, tau):
        
        """ Interface to adjoint gradient computation
        Spline interpolation vector c(tau), dc/dtau times grid nodes"""
        
        spl_intvl, idx_mat = self.spline_interval_and_idx_mat(tau)
        delta_tau = tau - self.grid_tau[spl_intvl]
        self.core_interp_vec_c(spl_intvl, idx_mat, delta_tau)
        self.core_dcdtau_times_grid_nodes(idx_mat, delta_tau)
# -----------------------------------------------------------------------------