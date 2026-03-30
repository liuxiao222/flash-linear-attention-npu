/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file chunk_gated_delta_rule_fwd_h.cpp
 * \brief
 */

// #include "chunk_gated_delta_rule_fwd_h.h"
#include "catlass/gemm/kernel/gdn_fwd_h_kernel.hpp"
#include "lib/matmul_intf.h"
// 调试使用
#include "kernel_operator.h"

using namespace Catlass;

extern "C" __global__ __aicore__ void chunk_gated_delta_rule_fwd_h(GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g,
                                                         GM_ADDR inital_state, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
                                                         GM_ADDR h, GM_ADDR v_new, GM_ADDR final_state,
                                                         GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    GM_ADDR user = AscendC::GetUserWorkspace(workspace);
    
    __gm__ ChunkGatedDeltaRuleFwdHTilingData *__restrict gdnFwdHTilingData = reinterpret_cast<__gm__ ChunkGatedDeltaRuleFwdHTilingData *__restrict>(tiling);

    using ArchTag = Catlass::Arch::AtlasA2;
    using CubeScheduler = typename Catlass::Gemm::Block::BlockSchedulerGdnFwdHCube;
    using VecScheduler = typename Catlass::Gemm::Block::BlockSchedulerGdnFwdHVec;
    
    using DispatchPolicyTla = Gemm::MmadPingpongTlaMulti<ArchTag, true>;
    using L1TileShapeTla = Shape<_128, _128, _128>;
    using L0TileShapeTla = L1TileShapeTla;

    using WORKSPACE_TYPE = half;
    using INPUT_TYPE = DTYPE_K;
    
    using WType = Gemm::GemmType<DTYPE_W, layout::RowMajor>;
    using HType = Gemm::GemmType<DTYPE_K, layout::RowMajor>;
    using Vworkype = Gemm::GemmType<WORKSPACE_TYPE, layout::RowMajor>;
    using KType = Gemm::GemmType<DTYPE_K, layout::ColumnMajor>;
    using HworkType = Gemm::GemmType<WORKSPACE_TYPE, layout::RowMajor>;
    using VType = Gemm::GemmType<DTYPE_K, layout::RowMajor>;
    using GType = Gemm::GemmType<DTYPE_G, layout::RowMajor>;
    using UType = Gemm::GemmType<DTYPE_U, layout::RowMajor>;
    

    // cube 1
    using TileCopyWH = Catlass::Gemm::Tile::PackedTileCopyTla<ArchTag, INPUT_TYPE, layout::RowMajor, INPUT_TYPE, layout::RowMajor, WORKSPACE_TYPE, layout::RowMajor>;
    using BlockMmadWH = Gemm::Block::BlockMmadTla<DispatchPolicyTla, L1TileShapeTla, L0TileShapeTla, INPUT_TYPE, INPUT_TYPE, WORKSPACE_TYPE, void, TileCopyWH>;

    // cube 2
    using TileCopyKV = Catlass::Gemm::Tile::PackedTileCopyTla<ArchTag, INPUT_TYPE, layout::ColumnMajor, INPUT_TYPE, layout::RowMajor, WORKSPACE_TYPE, layout::RowMajor>;
    using BlockMmadKV = Gemm::Block::BlockMmadTla<DispatchPolicyTla, L1TileShapeTla, L0TileShapeTla, INPUT_TYPE, INPUT_TYPE, WORKSPACE_TYPE, void, TileCopyKV>;

    // vec 1
    using DispatchPolicyGDNFwdHVnew = Epilogue::EpilogueAtlasA2GDNFwdHVnew;
    using EpilogueGDNFwdHVnew = Epilogue::Block::BlockEpilogue<DispatchPolicyGDNFwdHVnew, VType, GType, UType, Vworkype>;

    // vec 2
    using DispatchPolicyGDNFwdHUpdate = Epilogue::EpilogueAtlasA2GDNFwdHUpdate;

    // stateTypeMode == 0 ===> initState.dtype == float
    // stateTypeMode == 1 ===> initState.dtype == bfloat16_t
    if (gdnFwdHTilingData->stateTypeMode == 0) {
        using DTYPE_STATE = float;
        using FinalStateType = Gemm::GemmType<DTYPE_STATE, layout::RowMajor>;
        // vec 2
        using EpilogueGDNFwdHUpdate = Epilogue::Block::BlockEpilogue<DispatchPolicyGDNFwdHUpdate, HType, GType, HType, HworkType, FinalStateType>;
        using GDNFwdHKernel = Catlass::Gemm::Kernel::GDNFwdHKernel<DTYPE_STATE, DTYPE_G, CubeScheduler, VecScheduler, BlockMmadWH, BlockMmadKV, EpilogueGDNFwdHVnew, EpilogueGDNFwdHUpdate>;
        GDNFwdHKernel gdnFwdH;
        gdnFwdH.Init(k, w, u, g, inital_state, cu_seqlens, chunk_indices, h, v_new, final_state, tiling, user);
        gdnFwdH.Process();
    } else {
        using DTYPE_STATE = bfloat16_t;
        using FinalStateType = Gemm::GemmType<DTYPE_STATE, layout::RowMajor>;
        // vec 2
        using EpilogueGDNFwdHUpdate = Epilogue::Block::BlockEpilogue<DispatchPolicyGDNFwdHUpdate, HType, GType, HType, HworkType, FinalStateType>;
        using GDNFwdHKernel = Catlass::Gemm::Kernel::GDNFwdHKernel<DTYPE_STATE, DTYPE_G, CubeScheduler, VecScheduler, BlockMmadWH, BlockMmadKV, EpilogueGDNFwdHVnew, EpilogueGDNFwdHUpdate>;
        GDNFwdHKernel gdnFwdH;
        gdnFwdH.Init(k, w, u, g, inital_state, cu_seqlens, chunk_indices, h, v_new, final_state, tiling, user);
        gdnFwdH.Process();
    }
}
