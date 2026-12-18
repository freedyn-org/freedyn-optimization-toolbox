from ctypes import c_int

import freedyn as fd
import numpy as np


class FreeDynBuffers:
    @classmethod
    def create(cls, memory_layout, name_dForce_dparam):
        if memory_layout:
            return FreeDynBuffersSparse(memory_layout, name_dForce_dparam)
        else:
            return FreeDynBuffersDense(memory_layout, name_dForce_dparam)

    # -----------------------------------------------------------------------------

    def __init__(self, memory_layout, name_dForce_dparam):
        self.init_dForce_dFDparam(name_dForce_dparam)
        self.init_sys_mat_slots()
        self.init_sys_mat_slots_for_adj_BC(memory_layout)

    # -----------------------------------------------------------------------------

    def init_dForce_dFDparam(self, name_dForce_dparam):
        self.buffer_dForce_dFDparam = fd.ForceParameterDerivativeMatrixBuffer(
            name_dForce_dparam
        )
        self.dForce_dFDparam = self.buffer_dForce_dFDparam.data

    # -----------------------------------------------------------------------------

    def init_sys_mat_slots_for_adj_BC(self, memory_layout):
        attr_name = "sp_mat" if memory_layout else "dense_mat"
        scale = np.array([1.0, 1.0, 1.0])
        row_pos = np.array([0, 0, 1], dtype=c_int)
        col_pos = np.array([0, 1, 0], dtype=c_int)

        # coeff. matrix for adj var W:   I | Cq^Tr  \\  Cq | 0
        id_adj_w = np.array([112, 201, 301], dtype=c_int)
        coeff_mat_BC_adjW_idx = fd.analysis.create_matrix(
            id_adj_w, row_pos, col_pos, scale
        )
        self.slot_coeff_mat_BC_adjW = fd.ModelRelatedMatrixBuffer(
            coeff_mat_BC_adjW_idx, memory_layout
        )
        self.coeff_mat_BC_adjW = getattr(self.slot_coeff_mat_BC_adjW, attr_name)

        # coeff. matrix for adj var P:   M | Cq^Tr  \\  Cq | 0
        id_adj_p = np.array([101, 201, 301], dtype=c_int)
        coeff_mat_BC_adjP_idx = fd.analysis.create_matrix(
            id_adj_p, row_pos, col_pos, scale
        )
        self.slot_coeff_mat_BC_adjP = fd.ModelRelatedMatrixBuffer(
            coeff_mat_BC_adjP_idx, memory_layout
        )
        self.coeff_mat_BC_adjP = getattr(self.slot_coeff_mat_BC_adjP, attr_name)

    # -----------------------------------------------------------------------------

    def update_dForce_dFDparam(self):
        self.buffer_dForce_dFDparam.update_from_dll()

    # -----------------------------------------------------------------------------

    def update_sys_mat_for_consistent_BC_J(self, API):
        API.update_jacobian()
        self.slot_M.update_from_dll()
        self.slot_M.apply_to_cached_matrix()

    # -----------------------------------------------------------------------------

    def update_sys_mat_for_consistent_BC_Phi(self, API):
        API.update_jacobian()
        self.slot_M.update_from_dll()
        self.slot_M.apply_to_cached_matrix()
        self.slot_CqvDq.update_from_dll()
        self.slot_CqvDq.apply_to_cached_matrix()

        self.slot_coeff_mat_BC_adjW.update_from_dll()
        self.slot_coeff_mat_BC_adjW.apply_to_cached_matrix()
        self.slot_coeff_mat_BC_adjP.update_from_dll()
        self.slot_coeff_mat_BC_adjP.apply_to_cached_matrix()


# =============================================================================
# System - Matrix layout dense
# =============================================================================


class FreeDynBuffersDense(FreeDynBuffers):
    def init_sys_mat_slots(self):

        # Row/Column position and scaling value of single matrix
        pos_mat = np.array([0], dtype=c_int)
        scale_mat = np.array([1.0])

        # Mass matrix M
        id_M = np.array([101], dtype=c_int)
        M_idx = fd.analysis.create_matrix(id_M, pos_mat, pos_mat, scale_mat)
        self.slot_M = fd.ModelRelatedMatrixBuffer(M_idx, False)
        self.M = self.slot_M.dense_mat

        # Constraint Jacobian Cq
        id_Cq = np.array([301], dtype=c_int)
        Cq_idx = fd.analysis.create_matrix(id_Cq, pos_mat, pos_mat, scale_mat)
        self.slot_Cq = fd.ModelRelatedMatrixBuffer(Cq_idx, False)
        self.Cq = self.slot_Cq.dense_mat
        
        

        # CQDT
        id_CqvDq = np.array([302], dtype=c_int)
        CqvDq_idx = fd.analysis.create_matrix(id_CqvDq, pos_mat, pos_mat, scale_mat)
        self.slot_CqvDq = fd.ModelRelatedMatrixBuffer(CqvDq_idx, False)
        self.CqvDq = self.slot_CqvDq.dense_mat

        # fv
        id_fv_tr = np.array([129], dtype=c_int)
        fv_tr_idx = fd.analysis.create_matrix(id_fv_tr, pos_mat, pos_mat, scale_mat)
        self.slot_fv_tr = fd.ModelRelatedMatrixBuffer(fv_tr_idx, False)
        self.fv_tr = self.slot_fv_tr.dense_mat

        # mat G = fq^T - CqTxlaDq_e^T - CqTxlaDq_i^T - MxqddDq^T
        id_matG = np.array([128, 130, 125, 122], dtype=c_int)
        pos_matG = np.array([0, 0, 0, 0], dtype=c_int)
        scale_matG = np.array([1.0, -1.0, -1.0, -1.0])
        G_idx = fd.analysis.create_matrix(id_matG, pos_matG, pos_matG, scale_matG)
        self.slot_G = fd.ModelRelatedMatrixBuffer(G_idx, False)
        self.G = self.slot_G.dense_mat
        
        # G_CqvDqTr_CqTr
        id_mats = np.array([128, 130, 125, 122,
                                           202,
                                           201], dtype=c_int)
        row_mats = np.array([0, 0, 0, 0, 0, 0], dtype=c_int)
        col_mats = np.array([0, 0, 0, 0, 1, 2], dtype=c_int)
        scale_mats = np.array([1.0, -1.0, -1.0, -1.0, 1.0, 1.0])
        G_CqvDqTr_CqTr_idx = fd.analysis.create_matrix(
            id_mats, row_mats, col_mats, scale_mats
        )
        self.slot_G_CqvDqTr_CqTr = fd.ModelRelatedMatrixBuffer(G_CqvDqTr_CqTr_idx, False)
        self.G_CqvDqTr_CqTr = self.slot_G_CqvDqTr_CqTr.dense_mat

    # -----------------------------------------------------------------------------

    def update_sys_mat_for_BDF(self, API):
        API.update_jacobian()
        self.slot_M.update_from_dll()
        self.slot_M.apply_to_cached_matrix()
        self.slot_Cq.update_from_dll()
        self.slot_Cq.apply_to_cached_matrix()
        self.slot_CqvDq.update_from_dll()
        self.slot_CqvDq.apply_to_cached_matrix()
        self.slot_fv_tr.update_from_dll()
        self.slot_fv_tr.apply_to_cached_matrix()
        self.slot_G.update_from_dll()
        self.slot_G.apply_to_cached_matrix()
        
        self.slot_G_CqvDqTr_CqTr.update_from_dll()
        self.slot_G_CqvDqTr_CqTr.apply_to_cached_matrix()


# =============================================================================
# System - Matrix layout sparse
# =============================================================================


class FreeDynBuffersSparse(FreeDynBuffers):
    def init_sys_mat_slots(self):

        # Row/Column position and scaling value of single matrix
        pos_mat = np.array([0], dtype=c_int)
        scale_mat = np.array([1.0])

        # Mass matrix M
        id_M = np.array([101], dtype=c_int)
        M_idx = fd.analysis.create_matrix(id_M, pos_mat, pos_mat, scale_mat)
        self.slot_M = fd.ModelRelatedMatrixBuffer(M_idx, True)
        self.M = self.slot_M.sp_mat

        # CQDT
        id_CqvDq = np.array([302], dtype=c_int)
        CqvDq_idx = fd.analysis.create_matrix(id_CqvDq, pos_mat, pos_mat, scale_mat)
        self.slot_CqvDq = fd.ModelRelatedMatrixBuffer(CqvDq_idx, True)
        self.CqvDq = self.slot_CqvDq.sp_mat

        # Coeff. matrix of adjoint system
        self.BDF_mat_eta_pos = np.array([0, 8])
        self.BDF_mat_eta = np.array([1.0, 1.0])  # dummy values - are replaced

        id_BDF_mat = np.array(
            [
                # Row 1: eta0*I | -G | -(Cq v)_q^Tr | Cq^Tr
                112,
                128,
                130,
                125,
                122,
                202,
                201,
                # Row 2: -I | eta0*M - fv^Tr | -Cq^Tr | 0
                112,
                101,
                129,
                201,
                # Row 3: 0 | Cq | 0 | 0
                301,
                # Row 4: Cq | 0 | 0 | 0
                301,
            ],
            dtype=c_int,
        )
        row_BDF_mat = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 3], dtype=c_int)
        col_BDF_mat = np.array([0, 1, 1, 1, 1, 2, 3, 0, 1, 1, 2, 1, 0], dtype=c_int)
        BDF_mat_scale = np.array(
            [
                self.BDF_mat_eta[0],
                -1.0,
                1.0,
                1.0,
                1.0,
                -1.0,
                -1.0,
                -1.0,
                self.BDF_mat_eta[1],
                -1.0,
                -1.0,
                1.0,
                1.0,
            ]
        )
        BDF_mat_idx = fd.analysis.create_matrix(
            id_BDF_mat, row_BDF_mat, col_BDF_mat, BDF_mat_scale
        )
        self.slot_BDF_mat = fd.ModelRelatedMatrixBuffer(BDF_mat_idx, True)
        self.BDF_mat = self.slot_BDF_mat.sp_mat
        self.slot_BDF_mat.create_internal_scaling_values(BDF_mat_scale)

    # -----------------------------------------------------------------------------

    def update_BDF_mat_eta(self, eta0):
        self.BDF_mat_eta.fill(eta0)
        self.slot_BDF_mat.set_scaling_from_internal_values(
            self.BDF_mat_eta_pos, self.BDF_mat_eta
        )

    # -----------------------------------------------------------------------------

    def update_sys_mat_for_BDF(self, API):
        API.update_jacobian()
        self.slot_BDF_mat.update_from_dll()
        self.slot_M.update_from_dll()

        self.slot_M.apply_to_cached_matrix()


# -----------------------------------------------------------------------------
