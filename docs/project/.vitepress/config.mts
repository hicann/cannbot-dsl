/*
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
  */
import { defineConfig } from 'vitepress'
import path from 'node:path'
import { existsSync, readdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const apiSidebar = [
  { text: "API 文档", link: "/zh/api/", collapsed: false, items: [
    { text: "SIMD API", link: "/zh/api/simd/", collapsed: true, items: [
      { text: "数据结构", link: "/zh/api/simd/data-structures/", collapsed: true, items: [
        { text: "dtypes", link: "/zh/api/simd/data-structures/data-types" },
        { text: "RoundingMode", link: "/zh/api/simd/data-structures/rounding-mode" },
        { text: "PIPE", link: "/zh/api/simd/data-structures/pipeline" },
        { text: "张量", link: "/zh/api/simd/data-structures/tensor-types/", collapsed: true, items: [
          { text: "Tensor", link: "/zh/api/simd/data-structures/tensor-types/tensor/", collapsed: true, items: [
            { text: "概述", link: "/zh/api/simd/data-structures/tensor-types/tensor/overview" },
            { text: "make_layout", link: "/zh/api/simd/data-structures/tensor-types/tensor/make_layout" },
            { text: "make_tensor", link: "/zh/api/simd/data-structures/tensor-types/tensor/make_tensor" },
            { text: "from_tensor", link: "/zh/api/simd/data-structures/tensor-types/tensor/from_tensor" },
            { text: "view", link: "/zh/api/simd/data-structures/tensor-types/tensor/view" },
            { text: "reshape", link: "/zh/api/simd/data-structures/tensor-types/tensor/reshape" },
            { text: "cat", link: "/zh/api/simd/data-structures/tensor-types/tensor/cat" },
            { text: "flatten", link: "/zh/api/simd/data-structures/tensor-types/tensor/flatten" },
            { text: "unflatten", link: "/zh/api/simd/data-structures/tensor-types/tensor/unflatten" },
            { text: "permute", link: "/zh/api/simd/data-structures/tensor-types/tensor/permute" },
            { text: "expand", link: "/zh/api/simd/data-structures/tensor-types/tensor/expand" },
            { text: "pad", link: "/zh/api/simd/data-structures/tensor-types/tensor/pad" },
            { text: "ptr", link: "/zh/api/simd/data-structures/tensor-types/tensor/ptr" },
            { text: "make_pointer", link: "/zh/api/simd/data-structures/tensor-types/tensor/make-pointer" },
            { text: "partition", link: "/zh/api/simd/data-structures/tensor-types/tensor/partition" },
            { text: "relu", link: "/zh/api/simd/data-structures/tensor-types/tensor/relu" },
            { text: "convert", link: "/zh/api/simd/data-structures/tensor-types/tensor/convert" },
            { text: "storage_bits", link: "/zh/api/simd/data-structures/tensor-types/tensor/storage-bits" },
          ] },
          { text: "TensorList", link: "/zh/api/simd/data-structures/tensor-types/tensor-list" },
          { text: "Buffer", link: "/zh/api/simd/data-structures/tensor-types/buffer/", collapsed: true, items: [
            { text: "Buffer", link: "/zh/api/simd/data-structures/tensor-types/buffer/Buffer" },
            { text: "make_buffer", link: "/zh/api/simd/data-structures/tensor-types/buffer/make_buffer" },
          ] },
          { text: "RingBuffer", link: "/zh/api/simd/data-structures/tensor-types/ring-buffer/", collapsed: true, items: [
            { text: "RingBuffer", link: "/zh/api/simd/data-structures/tensor-types/ring-buffer/RingBuffer" },
            { text: "make_ring_buffer", link: "/zh/api/simd/data-structures/tensor-types/ring-buffer/make_ring_buffer" },
            { text: "next_read", link: "/zh/api/simd/data-structures/tensor-types/ring-buffer/next_read" },
            { text: "next_write", link: "/zh/api/simd/data-structures/tensor-types/ring-buffer/next_write" },
          ] },
          { text: "view（片上存储空间）", link: "/zh/api/simd/data-structures/tensor-types/space-view" },
          { text: "Tiler", link: "/zh/api/simd/data-structures/tensor-types/tiler/", collapsed: true, items: [
            { text: "概述", link: "/zh/api/simd/data-structures/tensor-types/tiler/overview" },
            { text: "make_tiler", link: "/zh/api/simd/data-structures/tensor-types/tiler/make_tiler" },
          ] },
          { text: "张量计算", link: "/zh/api/simd/data-structures/tensor-types/tensor-compute/", collapsed: true, items: [
            { text: "ceil_div", link: "/zh/api/simd/data-structures/tensor-types/tensor-compute/ceil_div" },
            { text: "idx2crd", link: "/zh/api/simd/data-structures/tensor-types/tensor-compute/idx2crd" },
            { text: "tile_slice", link: "/zh/api/simd/data-structures/tensor-types/tensor-compute/tile-slice" },
            { text: "tile_slice_multi", link: "/zh/api/simd/data-structures/tensor-types/tensor-compute/tile-slice-multi" },
            { text: "cv_valid_extent", link: "/zh/api/simd/data-structures/tensor-types/tensor-compute/cv-valid-extent" },
            { text: "vnchwconv", link: "/zh/api/simd/data-structures/tensor-types/tensor-compute/vnchwconv" },
          ] },
        ] },
        { text: "Array", link: "/zh/api/simd/data-structures/Array" },
      ] },
      { text: "数据搬运", link: "/zh/api/simd/data-movement/", collapsed: true, items: [
        { text: "数据搬运总体说明", link: "/zh/api/simd/data-movement/overview" },
        { text: "数据搬运通用约束", link: "/zh/api/simd/data-movement/constraints" },
        { text: "基本数据搬运", link: "/zh/api/simd/data-movement/basic/", collapsed: true, items: [
          { text: "mem_copy", link: "/zh/api/simd/data-movement/basic/mem-copy" },
          { text: "copy_options", link: "/zh/api/simd/data-movement/basic/copy-options" },
        ] },
        { text: "矢量数据搬运", link: "/zh/api/simd/data-movement/vector/", collapsed: true, items: [
          { text: "GM→UB", link: "/zh/api/simd/data-movement/vector/gm-to-ub" },
          { text: "UB→GM", link: "/zh/api/simd/data-movement/vector/ub-to-gm" },
          { text: "UB→UB", link: "/zh/api/simd/data-movement/vector/ub-to-ub" },
          { text: "UB→L1 Buffer", link: "/zh/api/simd/data-movement/vector/ub-to-l1" },
          { text: "L1 Buffer→UB", link: "/zh/api/simd/data-movement/vector/l1-to-ub" },
        ] },
        { text: "矩阵数据搬运", link: "/zh/api/simd/data-movement/matrix/", collapsed: true, items: [
          { text: "矩阵数据搬入", link: "/zh/api/simd/data-movement/matrix/load/", collapsed: true, items: [
            { text: "GM→L1 Buffer", link: "/zh/api/simd/data-movement/matrix/load/gm-to-l1" },
            { text: "L1 Buffer→L0A Buffer/L0B Buffer", link: "/zh/api/simd/data-movement/matrix/load/l1-to-l0a-l0b" },
            { text: "L1 Buffer→BIAS", link: "/zh/api/simd/data-movement/matrix/load/l1-to-bias" },
            { text: "cube_fill_l1", link: "/zh/api/simd/data-movement/matrix/load/cube-fill-l1" },
            { text: "cube_fill_l1_zero", link: "/zh/api/simd/data-movement/matrix/load/cube-fill-l1-zero" },
          ] },
          { text: "矩阵结果搬出", link: "/zh/api/simd/data-movement/matrix/store/", collapsed: true, items: [
            { text: "L0C Buffer→GM", link: "/zh/api/simd/data-movement/matrix/store/l0c-to-gm" },
            { text: "L0C Buffer→UB", link: "/zh/api/simd/data-movement/matrix/store/l0c-to-ub" },
            { text: "L0C Buffer→L1 Buffer", link: "/zh/api/simd/data-movement/matrix/store/l0c-to-l1" },
          ] },
          { text: "矩阵搬出关键特性", link: "/zh/api/simd/data-movement/matrix/store-features/", collapsed: true, items: [
            { text: "NZ2ND", link: "/zh/api/simd/data-movement/matrix/store-features/feature-nz2nd" },
            { text: "NZ2DN", link: "/zh/api/simd/data-movement/matrix/store-features/feature-nz2dn" },
            { text: "NZ2NZ", link: "/zh/api/simd/data-movement/matrix/store-features/feature-nz2nz" },
            { text: "Int8 Channel Merge", link: "/zh/api/simd/data-movement/matrix/store-features/feature-low-bit-channel-merge" },
            { text: "FP32 Channel Split", link: "/zh/api/simd/data-movement/matrix/store-features/feature-fp32-channel-split" },
            { text: "随路量化", link: "/zh/api/simd/data-movement/matrix/store-features/feature-quantization" },
            { text: "随路ReLU", link: "/zh/api/simd/data-movement/matrix/store-features/feature-relu" },
            { text: "随路量化与随路ReLU场景组合", link: "/zh/api/simd/data-movement/matrix/store-features/feature-quantization-relu" },
            { text: "L0C Buffer到UB双目标模式", link: "/zh/api/simd/data-movement/matrix/store-features/feature-dual-destination" },
          ] },
        ] },
        { text: "卷积数据搬运", link: "/zh/api/simd/data-movement/convolution/", collapsed: true, items: [
          { text: "卷积搬运流程", link: "/zh/api/simd/data-movement/convolution/flow" },
          { text: "load3d", link: "/zh/api/simd/data-movement/convolution/load3d" },
          { text: "Load3DFeatureMap", link: "/zh/api/simd/data-movement/convolution/load3d-feature-map" },
          { text: "Load3DWindow", link: "/zh/api/simd/data-movement/convolution/load3d-window" },
          { text: "Load3DRepeat", link: "/zh/api/simd/data-movement/convolution/load3d-repeat" },
          { text: "Load3DDestination", link: "/zh/api/simd/data-movement/convolution/load3d-destination" },
          { text: "Load3DPadding", link: "/zh/api/simd/data-movement/convolution/load3d-padding" },
        ] },
      ] },
      { text: "计算", link: "/zh/api/simd/compute/", collapsed: true, items: [
        { text: "饱和模式", link: "/zh/api/simd/compute/saturation-mode" },
        { text: "标量计算", link: "/zh/api/simd/compute/scalar/", collapsed: true, items: [
          { text: "clear_nthbit", link: "/zh/api/simd/compute/scalar/clear-nthbit" },
          { text: "clz", link: "/zh/api/simd/compute/scalar/clz" },
          { text: "ffs", link: "/zh/api/simd/compute/scalar/ffs" },
          { text: "ffz", link: "/zh/api/simd/compute/scalar/ffz" },
          { text: "popc", link: "/zh/api/simd/compute/scalar/scalar-popc" },
          { text: "set_nthbit", link: "/zh/api/simd/compute/scalar/set-nthbit" },
          { text: "sflbits", link: "/zh/api/simd/compute/scalar/sflbits" },
          { text: "zero_bits_cnt", link: "/zh/api/simd/compute/scalar/zero-bits-cnt" },
          { text: "cast", link: "/zh/api/simd/compute/scalar/cast" },
          { text: "load_bypass", link: "/zh/api/simd/compute/scalar/load-bypass" },
          { text: "cube_store_bypass", link: "/zh/api/simd/compute/scalar/cube-store-bypass" },
          { text: "vec_store_bypass", link: "/zh/api/simd/compute/scalar/vec-store-bypass" },
        ] },
        { text: "Reg矢量计算", link: "/zh/api/simd/compute/vector/", collapsed: true, items: [
          { text: "概述", link: "/zh/api/simd/compute/vector/overview" },
          { text: "关键特性说明", link: "/zh/api/simd/compute/vector/key-features" },
          { text: "Reg数据搬入", link: "/zh/api/simd/compute/vector/load/", collapsed: true, items: [
            { text: "概述", link: "/zh/api/simd/compute/vector/load/overview" },
            { text: "vload_broadcast", link: "/zh/api/simd/compute/vector/load/vload-broadcast" },
            { text: "vload_deinterleave", link: "/zh/api/simd/compute/vector/load/vload-deinterleave" },
            { text: "vload_downsample", link: "/zh/api/simd/compute/vector/load/vload-downsample" },
            { text: "vload_strided", link: "/zh/api/simd/compute/vector/load/vload-strided" },
            { text: "vload_unalign_init", link: "/zh/api/simd/compute/vector/load/vload-unalign-init" },
            { text: "vload_unalign", link: "/zh/api/simd/compute/vector/load/vload-unalign" },
            { text: "vload_unpack", link: "/zh/api/simd/compute/vector/load/vload-unpack" },
            { text: "vload_upsample", link: "/zh/api/simd/compute/vector/load/vload-upsample" },
            { text: "vload", link: "/zh/api/simd/compute/vector/load/vload" },
            { text: "vmask_load", link: "/zh/api/simd/compute/vector/load/vmask-load" },
          ] },
          { text: "Reg聚合搬入", link: "/zh/api/simd/compute/vector/ub-gather/", collapsed: true, items: [
            { text: "vgather_datablock", link: "/zh/api/simd/compute/vector/ub-gather/vgather-datablock" },
            { text: "vgather", link: "/zh/api/simd/compute/vector/ub-gather/vgather" },
          ] },
          { text: "Reg数据搬出", link: "/zh/api/simd/compute/vector/store/", collapsed: true, items: [
            { text: "概述", link: "/zh/api/simd/compute/vector/store/overview" },
            { text: "vmask_store", link: "/zh/api/simd/compute/vector/store/vmask-store" },
            { text: "vstore_first", link: "/zh/api/simd/compute/vector/store/vstore-first" },
            { text: "vstore_interleave", link: "/zh/api/simd/compute/vector/store/vstore-interleave" },
            { text: "vstore_mask", link: "/zh/api/simd/compute/vector/store/vstore-mask" },
            { text: "vstore_pack", link: "/zh/api/simd/compute/vector/store/vstore-pack" },
            { text: "vstore_strided", link: "/zh/api/simd/compute/vector/store/vstore-strided" },
            { text: "vstore_unalign_post", link: "/zh/api/simd/compute/vector/store/vstore-unalign-post" },
            { text: "vstore", link: "/zh/api/simd/compute/vector/store/vstore" },
            { text: "vstorealign_squeeze_status", link: "/zh/api/simd/compute/vector/store/vstorealign-squeeze-status" },
          ] },
          { text: "Reg离散搬出", link: "/zh/api/simd/compute/vector/scatter/", collapsed: true, items: [
            { text: "vscatter", link: "/zh/api/simd/compute/vector/scatter/vscatter" },
          ] },
          { text: "基础算术", link: "/zh/api/simd/compute/vector/arithmetic/", collapsed: true, items: [
            { text: "vabs", link: "/zh/api/simd/compute/vector/arithmetic/vabs" },
            { text: "vadd", link: "/zh/api/simd/compute/vector/arithmetic/vadd" },
            { text: "vaddc", link: "/zh/api/simd/compute/vector/arithmetic/vaddc" },
            { text: "vaddco", link: "/zh/api/simd/compute/vector/arithmetic/vaddco" },
            { text: "vadds", link: "/zh/api/simd/compute/vector/arithmetic/vadds" },
            { text: "vdiv", link: "/zh/api/simd/compute/vector/arithmetic/vdiv" },
            { text: "vexp", link: "/zh/api/simd/compute/vector/arithmetic/vexp" },
            { text: "vlog", link: "/zh/api/simd/compute/vector/arithmetic/vlog" },
            { text: "vmax", link: "/zh/api/simd/compute/vector/arithmetic/vmax" },
            { text: "vmaxs", link: "/zh/api/simd/compute/vector/arithmetic/vmaxs" },
            { text: "vmin", link: "/zh/api/simd/compute/vector/arithmetic/vmin" },
            { text: "vmins", link: "/zh/api/simd/compute/vector/arithmetic/vmins" },
            { text: "vmul", link: "/zh/api/simd/compute/vector/arithmetic/vmul" },
            { text: "vmull", link: "/zh/api/simd/compute/vector/arithmetic/vmull" },
            { text: "vmuls", link: "/zh/api/simd/compute/vector/arithmetic/vmuls" },
            { text: "vneg", link: "/zh/api/simd/compute/vector/arithmetic/vneg" },
            { text: "vsqrt", link: "/zh/api/simd/compute/vector/arithmetic/vsqrt" },
            { text: "vsub", link: "/zh/api/simd/compute/vector/arithmetic/vsub" },
            { text: "vsubbo", link: "/zh/api/simd/compute/vector/arithmetic/vsubbo" },
            { text: "vsubc", link: "/zh/api/simd/compute/vector/arithmetic/vsubc" },
          ] },
          { text: "逻辑计算", link: "/zh/api/simd/compute/vector/logic/", collapsed: true, items: [
            { text: "mask_and", link: "/zh/api/simd/compute/vector/logic/mask-and" },
            { text: "mask_not", link: "/zh/api/simd/compute/vector/logic/mask-not" },
            { text: "mask_or", link: "/zh/api/simd/compute/vector/logic/mask-or" },
            { text: "mask_xor", link: "/zh/api/simd/compute/vector/logic/mask-xor" },
            { text: "vbitwise_and", link: "/zh/api/simd/compute/vector/logic/vbitwise-and" },
            { text: "vbitwise_or", link: "/zh/api/simd/compute/vector/logic/vbitwise-or" },
            { text: "vbitwise_xor", link: "/zh/api/simd/compute/vector/logic/vbitwise-xor" },
            { text: "vmask", link: "/zh/api/simd/compute/vector/logic/vmask" },
            { text: "vnot", link: "/zh/api/simd/compute/vector/logic/vnot" },
            { text: "vshl", link: "/zh/api/simd/compute/vector/logic/vshl" },
            { text: "vshr", link: "/zh/api/simd/compute/vector/logic/vshr" },
          ] },
          { text: "归约计算", link: "/zh/api/simd/compute/vector/reduce/", collapsed: true, items: [
            { text: "vpair_reduce_sum", link: "/zh/api/simd/compute/vector/reduce/vpair-reduce-sum" },
            { text: "vreduce_max_datablock", link: "/zh/api/simd/compute/vector/reduce/vreduce-max-datablock" },
            { text: "vreduce_max", link: "/zh/api/simd/compute/vector/reduce/vreduce-max" },
            { text: "vreduce_min_datablock", link: "/zh/api/simd/compute/vector/reduce/vreduce-min-datablock" },
            { text: "vreduce_min", link: "/zh/api/simd/compute/vector/reduce/vreduce-min" },
            { text: "vreduce_sum_datablock", link: "/zh/api/simd/compute/vector/reduce/vreduce-sum-datablock" },
            { text: "vreduce_sum", link: "/zh/api/simd/compute/vector/reduce/vreduce-sum" },
          ] },
          { text: "聚合操作", link: "/zh/api/simd/compute/vector/gather/", collapsed: true, items: [
            { text: "vgather_reg", link: "/zh/api/simd/compute/vector/gather/vgather-reg" },
          ] },
          { text: "广播操作", link: "/zh/api/simd/compute/vector/broadcast/", collapsed: true, items: [
            { text: "vdup", link: "/zh/api/simd/compute/vector/broadcast/vdup" },
            { text: "vdups", link: "/zh/api/simd/compute/vector/broadcast/vdups" },
          ] },
          { text: "复合计算", link: "/zh/api/simd/compute/vector/fused/", collapsed: true, items: [
            { text: "vabs_sub", link: "/zh/api/simd/compute/vector/fused/vabs-sub" },
            { text: "vaxpy", link: "/zh/api/simd/compute/vector/fused/vaxpy" },
            { text: "vcast_exp_sub", link: "/zh/api/simd/compute/vector/fused/vcast-exp-sub" },
            { text: "vexp_sub", link: "/zh/api/simd/compute/vector/fused/vexp-sub" },
            { text: "vleakyrelu", link: "/zh/api/simd/compute/vector/fused/vleakyrelu" },
            { text: "vmadd", link: "/zh/api/simd/compute/vector/fused/vmadd" },
            { text: "vmula", link: "/zh/api/simd/compute/vector/fused/vmula" },
            { text: "vprelu", link: "/zh/api/simd/compute/vector/fused/vprelu" },
            { text: "vrelu", link: "/zh/api/simd/compute/vector/fused/vrelu" },
          ] },
          { text: "比较计算", link: "/zh/api/simd/compute/vector/compare/", collapsed: true, items: [
            { text: "veq", link: "/zh/api/simd/compute/vector/compare/veq" },
            { text: "veqs", link: "/zh/api/simd/compute/vector/compare/veqs" },
            { text: "vge", link: "/zh/api/simd/compute/vector/compare/vge" },
            { text: "vges", link: "/zh/api/simd/compute/vector/compare/vges" },
            { text: "vgt", link: "/zh/api/simd/compute/vector/compare/vgt" },
            { text: "vgts", link: "/zh/api/simd/compute/vector/compare/vgts" },
            { text: "vle", link: "/zh/api/simd/compute/vector/compare/vle" },
            { text: "vles", link: "/zh/api/simd/compute/vector/compare/vles" },
            { text: "vlt", link: "/zh/api/simd/compute/vector/compare/vlt" },
            { text: "vlts", link: "/zh/api/simd/compute/vector/compare/vlts" },
            { text: "vne", link: "/zh/api/simd/compute/vector/compare/vne" },
            { text: "vnes", link: "/zh/api/simd/compute/vector/compare/vnes" },
          ] },
          { text: "排布变换", link: "/zh/api/simd/compute/vector/permute-select/", collapsed: true, items: [
            { text: "vbitsort", link: "/zh/api/simd/compute/vector/permute-select/vbitsort" },
            { text: "vmrgsort4", link: "/zh/api/simd/compute/vector/permute-select/vmrgsort4" },
            { text: "vsqueeze", link: "/zh/api/simd/compute/vector/permute-select/vsqueeze" },
            { text: "vtranspose", link: "/zh/api/simd/compute/vector/permute-select/vtranspose" },
            { text: "vdeinterleave", link: "/zh/api/simd/compute/vector/permute-select/vdeinterleave" },
            { text: "vinterleave", link: "/zh/api/simd/compute/vector/permute-select/vinterleave" },
            { text: "vpack", link: "/zh/api/simd/compute/vector/permute-select/vpack" },
            { text: "vselect", link: "/zh/api/simd/compute/vector/permute-select/vselect" },
            { text: "vsqueeze_and_storeunalign_finalize", link: "/zh/api/simd/compute/vector/permute-select/vsqueeze-and-storeunalign-finalize" },
            { text: "vsqueeze_and_storeunalign_init", link: "/zh/api/simd/compute/vector/permute-select/vsqueeze-and-storeunalign-init" },
            { text: "vsqueeze_and_storeunalign", link: "/zh/api/simd/compute/vector/permute-select/vsqueeze-and-storeunalign" },
            { text: "vunsqueeze", link: "/zh/api/simd/compute/vector/permute-select/vunsqueeze" },
            { text: "create_ustore_reg", link: "/zh/api/simd/compute/vector/permute-select/create-ustore-reg" },
            { text: "vstore_unalign", link: "/zh/api/simd/compute/vector/permute-select/vstore-unalign" },
            { text: "vunpack", link: "/zh/api/simd/compute/vector/permute-select/vunpack" },
          ] },
          { text: "索引操作", link: "/zh/api/simd/compute/vector/indexing/", collapsed: true, items: [
            { text: "varange", link: "/zh/api/simd/compute/vector/indexing/varange" },
          ] },
          { text: "直方图", link: "/zh/api/simd/compute/vector/histogram/", collapsed: true, items: [
            { text: "vhistogram_accumulate", link: "/zh/api/simd/compute/vector/histogram/vhistogram-accumulate" },
            { text: "vhistogram_frequency", link: "/zh/api/simd/compute/vector/histogram/vhistogram-frequency" },
          ] },
          { text: "掩码操作", link: "/zh/api/simd/compute/vector/mask/", collapsed: true, items: [
            { text: "create_mask", link: "/zh/api/simd/compute/vector/mask/create-mask" },
            { text: "full_mask", link: "/zh/api/simd/compute/vector/mask/full-mask" },
            { text: "mask_counter", link: "/zh/api/simd/compute/vector/mask/mask-counter" },
            { text: "update_mask", link: "/zh/api/simd/compute/vector/mask/update-mask" },
          ] },
          { text: "类型转换", link: "/zh/api/simd/compute/vector/conversion/", collapsed: true, items: [
            { text: "vcast", link: "/zh/api/simd/compute/vector/conversion/vcast" },
            { text: "vceil", link: "/zh/api/simd/compute/vector/conversion/vceil" },
            { text: "vfloor", link: "/zh/api/simd/compute/vector/conversion/vfloor" },
            { text: "vreinterpret_lanes", link: "/zh/api/simd/compute/vector/conversion/vreinterpret-lanes" },
            { text: "vreinterpret", link: "/zh/api/simd/compute/vector/conversion/vreinterpret" },
            { text: "vrint", link: "/zh/api/simd/compute/vector/conversion/vrint" },
            { text: "vround", link: "/zh/api/simd/compute/vector/conversion/vround" },
            { text: "vtrunc", link: "/zh/api/simd/compute/vector/conversion/vtrunc" },
          ] },
          { text: "同步控制", link: "/zh/api/simd/compute/vector/synchronization/", collapsed: true, items: [
            { text: "vmem_bar", link: "/zh/api/simd/compute/vector/synchronization/vmem-bar" },
          ] },
        ] },
        { text: "矩阵计算", link: "/zh/api/simd/compute/matrix/", collapsed: true, items: [
          { text: "概述", link: "/zh/api/simd/compute/matrix/overview/", collapsed: true, items: [
            { text: "矩阵计算单元", link: "/zh/api/simd/compute/matrix/overview/unit" },
            { text: "普通矩阵计算流程", link: "/zh/api/simd/compute/matrix/overview/flow" },
          ] },
          { text: "矩阵计算分形介绍", link: "/zh/api/simd/compute/matrix/fractal-formats/", collapsed: true, items: [
            { text: "背景与核心概念", link: "/zh/api/simd/compute/matrix/fractal-formats/fractal-intro" },
            { text: "关键分形格式详解", link: "/zh/api/simd/compute/matrix/fractal-formats/fractal-formats" },
            { text: "辅助矩阵分形格式详解", link: "/zh/api/simd/compute/matrix/fractal-formats/aux-fractal-formats" },
          ] },
          { text: "Mmad计算", link: "/zh/api/simd/compute/matrix/mmad/", collapsed: true, items: [
            { text: "matmul（普通模式）", link: "/zh/api/simd/compute/matrix/mmad/matmul" },
            { text: "matmul（MX模式）", link: "/zh/api/simd/compute/matrix/mmad/matmul-mx" },
          ] },
          { text: "Mmad计算关键特性说明", link: "/zh/api/simd/compute/matrix/mmad-features/", collapsed: true, items: [
            { text: "GEMV", link: "/zh/api/simd/compute/matrix/mmad-features/key-features-gemv" },
            { text: "HF32", link: "/zh/api/simd/compute/matrix/mmad-features/key-features-hf32" },
            { text: "UnitFlag", link: "/zh/api/simd/compute/matrix/mmad-features/key-features-unit-flag" },
          ] },
          { text: "Mmad计算辅助配置接口", link: "/zh/api/simd/compute/matrix/mmad-configuration/", collapsed: true, items: [
            { text: "set_fp32_mode", link: "/zh/api/simd/compute/matrix/mmad-configuration/set-fp32-mode" },
            { text: "enable_fp8", link: "/zh/api/simd/compute/matrix/mmad-configuration/enable-fp8" },
            { text: "enable_hf32", link: "/zh/api/simd/compute/matrix/mmad-configuration/enable-hf32" },
            { text: "enable_hif8", link: "/zh/api/simd/compute/matrix/mmad-configuration/enable-hif8" },
            { text: "set_hf32_round_mode", link: "/zh/api/simd/compute/matrix/mmad-configuration/set-hf32-round-mode" },
            { text: "set_mmad_direction", link: "/zh/api/simd/compute/matrix/mmad-configuration/set-mmad-direction" },
          ] },
        ] },
        { text: "原子计算", link: "/zh/api/simd/compute/atomic/", collapsed: true, items: [
          { text: "概述", link: "/zh/api/simd/compute/atomic/overview" },
          { text: "关键特性说明", link: "/zh/api/simd/compute/atomic/key-features" },
          { text: "标量原子操作", link: "/zh/api/simd/compute/atomic/scalar/", collapsed: true, items: [
            { text: "atomic_add", link: "/zh/api/simd/compute/atomic/scalar/atomic-add" },
            { text: "atomic_and", link: "/zh/api/simd/compute/atomic/scalar/atomic-and" },
            { text: "atomic_cas", link: "/zh/api/simd/compute/atomic/scalar/atomic-cas" },
            { text: "atomic_dec", link: "/zh/api/simd/compute/atomic/scalar/atomic-dec" },
            { text: "atomic_exch", link: "/zh/api/simd/compute/atomic/scalar/atomic-exch" },
            { text: "atomic_inc", link: "/zh/api/simd/compute/atomic/scalar/atomic-inc" },
            { text: "atomic_max", link: "/zh/api/simd/compute/atomic/scalar/atomic-max" },
            { text: "atomic_min", link: "/zh/api/simd/compute/atomic/scalar/atomic-min" },
            { text: "atomic_or", link: "/zh/api/simd/compute/atomic/scalar/atomic-or" },
            { text: "atomic_sub", link: "/zh/api/simd/compute/atomic/scalar/atomic-sub" },
            { text: "atomic_xor", link: "/zh/api/simd/compute/atomic/scalar/atomic-xor" },
          ] },
        ] },
      ] },
      { text: "设备执行", link: "/zh/api/simd/execution/", collapsed: true, items: [
        { text: "系统变量", link: "/zh/api/simd/execution/system-variables/", collapsed: true, items: [
          { text: "get_block_idx", link: "/zh/api/simd/execution/system-variables/get-block-idx" },
          { text: "get_block_num", link: "/zh/api/simd/execution/system-variables/get-block-num" },
          { text: "get_core_id", link: "/zh/api/simd/execution/system-variables/get-core-id" },
          { text: "get_subblock_id", link: "/zh/api/simd/execution/system-variables/get-subblock-id" },
          { text: "get_subblock_dim", link: "/zh/api/simd/execution/system-variables/get-subblock-dim" },
          { text: "is_aic", link: "/zh/api/simd/execution/system-variables/is-aic" },
          { text: "is_aiv", link: "/zh/api/simd/execution/system-variables/is-aiv" },
          { text: "get_status", link: "/zh/api/simd/execution/system-variables/get-status" },
          { text: "get_system_cycle", link: "/zh/api/simd/execution/system-variables/get-system-cycle" },
          { text: "get_vf_len", link: "/zh/api/simd/execution/system-variables/get-vf-len" },
        ] },
        { text: "特殊寄存器访问", link: "/zh/api/simd/execution/special-registers/", collapsed: true, items: [
          { text: "get_ctrl", link: "/zh/api/simd/execution/special-registers/get-ctrl" },
          { text: "set_ctrl", link: "/zh/api/simd/execution/special-registers/set-ctrl" },
          { text: "get_saturation_flag", link: "/zh/api/simd/execution/special-registers/get-saturation-flag" },
          { text: "set_saturation_flag", link: "/zh/api/simd/execution/special-registers/set-saturation-flag" },
          { text: "get_saturation_strategy", link: "/zh/api/simd/execution/special-registers/get-saturation-strategy" },
          { text: "set_saturation_strategy", link: "/zh/api/simd/execution/special-registers/set-saturation-strategy" },
          { text: "get_squeeze_status", link: "/zh/api/simd/execution/special-registers/get-squeeze-status" },
        ] },
        { text: "同步控制", link: "/zh/api/simd/execution/synchronization/", collapsed: true, items: [
          { text: "概述", link: "/zh/api/simd/execution/synchronization/system-sync-overview" },
          { text: "核内同步", link: "/zh/api/simd/execution/synchronization/intra-core/", collapsed: true, items: [
            { text: "概述", link: "/zh/api/simd/execution/synchronization/intra-core/overview" },
            { text: "vec_pipe_barrier", link: "/zh/api/simd/execution/synchronization/vec-pipe-barrier" },
            { text: "cube_pipe_barrier", link: "/zh/api/simd/execution/synchronization/cube-pipe-barrier" },
            { text: "vec_sync_notify", link: "/zh/api/simd/execution/synchronization/vec-sync-notify" },
            { text: "vec_sync_wait", link: "/zh/api/simd/execution/synchronization/vec-sync-wait" },
            { text: "cube_sync_notify", link: "/zh/api/simd/execution/synchronization/cube-sync-notify" },
            { text: "cube_sync_wait", link: "/zh/api/simd/execution/synchronization/cube-sync-wait" },
            { text: "data_barrier", link: "/zh/api/simd/execution/synchronization/data-barrier" },
          ] },
          { text: "核间同步", link: "/zh/api/simd/execution/synchronization/resource-management/", collapsed: true, items: [
            { text: "核间同步能力概述", link: "/zh/api/simd/execution/synchronization/inter-core-sync-overview" },
            { text: "关键特性说明", link: "/zh/api/simd/execution/synchronization/key-features" },
            { text: "BlockSync", link: "/zh/api/simd/execution/synchronization/block-sync" },
            { text: "BlockSync.arrive", link: "/zh/api/simd/execution/synchronization/block-sync-arrive" },
            { text: "BlockSync.wait", link: "/zh/api/simd/execution/synchronization/block-sync-wait" },
            { text: "GroupSync（试验）", link: "/zh/api/simd/execution/synchronization/group-sync" },
            { text: "GroupSync.acquire（试验）", link: "/zh/api/simd/execution/synchronization/acquire" },
            { text: "GroupSync.commit（试验）", link: "/zh/api/simd/execution/synchronization/commit" },
            { text: "GroupSync.wait（试验）", link: "/zh/api/simd/execution/synchronization/wait" },
            { text: "GroupSync.release（试验）", link: "/zh/api/simd/execution/synchronization/release" },
            { text: "vec_busy_wait", link: "/zh/api/simd/execution/synchronization/vec-busy-wait" },
            { text: "stage_boundary_reset", link: "/zh/api/simd/execution/synchronization/stage-boundary-reset" },
          ] },
          { text: "其他同步接口", link: "/zh/api/simd/execution/synchronization/other/", collapsed: true, items: [
            { text: "概述", link: "/zh/api/simd/execution/synchronization/other/overview" },
            { text: "cube_sync_pipe（废弃）", link: "/zh/api/simd/execution/synchronization/cube-sync-pipe" },
            { text: "cube_sync_all（废弃）", link: "/zh/api/simd/execution/synchronization/cube-sync-all" },
            { text: "vec_sync_pipe（废弃）", link: "/zh/api/simd/execution/synchronization/vec-sync-pipe" },
            { text: "vec_sync_all（废弃）", link: "/zh/api/simd/execution/synchronization/vec-sync-all" },
            { text: "cube_sync_block_arrive（废弃）", link: "/zh/api/simd/execution/synchronization/cube-sync-block-arrive" },
            { text: "cube_sync_block_wait（废弃）", link: "/zh/api/simd/execution/synchronization/cube-sync-block-wait" },
            { text: "cube_sync_intra_arrive（废弃）", link: "/zh/api/simd/execution/synchronization/cube-sync-intra-arrive" },
            { text: "cube_sync_intra_wait（废弃）", link: "/zh/api/simd/execution/synchronization/cube-sync-intra-wait" },
            { text: "vec_sync_block_arrive（废弃）", link: "/zh/api/simd/execution/synchronization/vec-sync-block-arrive" },
            { text: "vec_sync_block_wait（废弃）", link: "/zh/api/simd/execution/synchronization/vec-sync-block-wait" },
            { text: "vec_sync_intra_arrive（废弃）", link: "/zh/api/simd/execution/synchronization/vec-sync-intra-arrive" },
            { text: "vec_sync_intra_wait（废弃）", link: "/zh/api/simd/execution/synchronization/vec-sync-intra-wait" },
            { text: "global_sync_all（废弃）", link: "/zh/api/simd/execution/synchronization/global-sync-all" },
          ] },
        ] },
        { text: "缓存控制", link: "/zh/api/simd/execution/cache/", collapsed: true, items: [
          { text: "概述", link: "/zh/api/simd/execution/cache/overview" },
          { text: "dcci_single", link: "/zh/api/simd/execution/cache/dcci-single" },
          { text: "dcci_entire_out", link: "/zh/api/simd/execution/cache/dcci-entire-out" },
          { text: "dcci_entire_atomic", link: "/zh/api/simd/execution/cache/dcci-entire-atomic" },
          { text: "dci", link: "/zh/api/simd/execution/cache/dci" },
        ] },
        { text: "onchip_rewind", link: "/zh/api/simd/execution/onchip_rewind" },
      ] },
    ] },
    { text: "SIMT API", link: "/zh/api/simt/", collapsed: true, items: [
      { text: "短向量数据类型", link: "/zh/api/simt/data-types" },
      { text: "线程信息", link: "/zh/api/simt/thread/", collapsed: true, items: [
        { text: "simt.thread_idx", link: "/zh/api/simt/thread/thread-idx" },
        { text: "simt.thread_dim", link: "/zh/api/simt/thread/thread-dim" },
        { text: "simt.block_idx", link: "/zh/api/simt/thread/block-idx" },
        { text: "simt.grid_dim", link: "/zh/api/simt/thread/grid-dim" },
        { text: "dim3", link: "/zh/api/simt/thread/dim3" },
      ] },
      { text: "同步与内存栅栏", link: "/zh/api/simt/synchronization/", collapsed: true, items: [
        { text: "simt.syncthreads", link: "/zh/api/simt/synchronization/syncthreads" },
        { text: "simt.threadfence", link: "/zh/api/simt/synchronization/threadfence" },
        { text: "simt.threadfence_block", link: "/zh/api/simt/synchronization/threadfence-block" },
      ] },
      { text: "原子计算", link: "/zh/api/simt/atomic/", collapsed: true, items: [
        { text: "simt.atomic_add", link: "/zh/api/simt/atomic/atomic-add" },
        { text: "simt.vatomic_add", link: "/zh/api/simt/atomic/vatomic-add" },
        { text: "simt.atomic_sub", link: "/zh/api/simt/atomic/atomic-sub" },
        { text: "simt.vatomic_sub", link: "/zh/api/simt/atomic/vatomic-sub" },
        { text: "simt.atomic_exch", link: "/zh/api/simt/atomic/atomic-exch" },
        { text: "simt.vatomic_exch", link: "/zh/api/simt/atomic/vatomic-exch" },
        { text: "simt.atomic_max", link: "/zh/api/simt/atomic/atomic-max" },
        { text: "simt.vatomic_max", link: "/zh/api/simt/atomic/vatomic-max" },
        { text: "simt.atomic_min", link: "/zh/api/simt/atomic/atomic-min" },
        { text: "simt.vatomic_min", link: "/zh/api/simt/atomic/vatomic-min" },
        { text: "simt.atomic_cas", link: "/zh/api/simt/atomic/atomic-cas" },
        { text: "simt.vatomic_cas", link: "/zh/api/simt/atomic/vatomic-cas" },
        { text: "simt.atomic_and", link: "/zh/api/simt/atomic/atomic-and" },
        { text: "simt.atomic_or", link: "/zh/api/simt/atomic/atomic-or" },
        { text: "simt.atomic_xor", link: "/zh/api/simt/atomic/atomic-xor" },
        { text: "simt.atomic_inc", link: "/zh/api/simt/atomic/atomic-inc" },
        { text: "simt.atomic_dec", link: "/zh/api/simt/atomic/atomic-dec" },
      ] },
      { text: "Warp函数", link: "/zh/api/simt/warp/", collapsed: true, items: [
        { text: "Warp Vote类函数", link: "/zh/api/simt/warp/vote/", collapsed: true, items: [
          { text: "simt.all", link: "/zh/api/simt/warp/vote/all" },
          { text: "simt.any", link: "/zh/api/simt/warp/vote/any" },
          { text: "simt.ballot", link: "/zh/api/simt/warp/vote/ballot" },
          { text: "simt.activemask", link: "/zh/api/simt/warp/vote/activemask" },
        ] },
        { text: "Warp Shfl类函数", link: "/zh/api/simt/warp/shuffle/", collapsed: true, items: [
          { text: "simt.shfl", link: "/zh/api/simt/warp/shuffle/shfl" },
          { text: "simt.shfl_up", link: "/zh/api/simt/warp/shuffle/shfl-up" },
          { text: "simt.shfl_down", link: "/zh/api/simt/warp/shuffle/shfl-down" },
          { text: "simt.shfl_xor", link: "/zh/api/simt/warp/shuffle/shfl-xor" },
        ] },
        { text: "Warp Reduce类函数", link: "/zh/api/simt/warp/reduce/", collapsed: true, items: [
          { text: "simt.reduce_add", link: "/zh/api/simt/warp/reduce/reduce-add" },
          { text: "simt.reduce_max", link: "/zh/api/simt/warp/reduce/reduce-max" },
          { text: "simt.reduce_min", link: "/zh/api/simt/warp/reduce/reduce-min" },
        ] },
        { text: "Lane ID类函数", link: "/zh/api/simt/warp/lane-id/", collapsed: true, items: [
          { text: "simt.lane_idx", link: "/zh/api/simt/warp/lane-id/lane-idx" },
          { text: "simt.lanemask_eq", link: "/zh/api/simt/warp/lane-id/lanemask-eq" },
          { text: "simt.lanemask_le", link: "/zh/api/simt/warp/lane-id/lanemask-le" },
          { text: "simt.lanemask_lt", link: "/zh/api/simt/warp/lane-id/lanemask-lt" },
          { text: "simt.lanemask_ge", link: "/zh/api/simt/warp/lane-id/lanemask-ge" },
          { text: "simt.lanemask_gt", link: "/zh/api/simt/warp/lane-id/lanemask-gt" },
        ] },
        { text: "simt.warp_size", link: "/zh/api/simt/warp/warp-size" },
      ] },
      { text: "数学函数", link: "/zh/api/simt/math/", collapsed: true, items: [
        { text: "基础算术", link: "/zh/api/simt/math/arithmetic/", collapsed: true, items: [
          { text: "simt.add", link: "/zh/api/simt/math/arithmetic/add" },
          { text: "simt.vadd", link: "/zh/api/simt/math/arithmetic/vadd" },
          { text: "simt.sub", link: "/zh/api/simt/math/arithmetic/sub" },
          { text: "simt.vsub", link: "/zh/api/simt/math/arithmetic/vsub" },
          { text: "simt.mul", link: "/zh/api/simt/math/arithmetic/mul" },
          { text: "simt.vmul", link: "/zh/api/simt/math/arithmetic/vmul" },
          { text: "simt.div", link: "/zh/api/simt/math/arithmetic/div" },
          { text: "simt.vdiv", link: "/zh/api/simt/math/arithmetic/vdiv" },
          { text: "simt.neg", link: "/zh/api/simt/math/arithmetic/neg" },
          { text: "simt.vneg", link: "/zh/api/simt/math/arithmetic/vneg" },
          { text: "simt.abs", link: "/zh/api/simt/math/arithmetic/abs" },
          { text: "simt.vabs", link: "/zh/api/simt/math/arithmetic/vabs" },
          { text: "simt.fma", link: "/zh/api/simt/math/arithmetic/fma" },
          { text: "simt.vfma", link: "/zh/api/simt/math/arithmetic/vfma" },
          { text: "simt.fma_relu", link: "/zh/api/simt/math/arithmetic/fma-relu" },
          { text: "simt.vfma_relu", link: "/zh/api/simt/math/arithmetic/vfma-relu" },
          { text: "simt.fdivide", link: "/zh/api/simt/math/arithmetic/fdivide" },
          { text: "simt.min", link: "/zh/api/simt/math/arithmetic/min" },
          { text: "simt.max", link: "/zh/api/simt/math/arithmetic/max" },
          { text: "simt.vmax", link: "/zh/api/simt/math/arithmetic/vmax" },
          { text: "simt.fmin", link: "/zh/api/simt/math/arithmetic/fmin" },
          { text: "simt.vfmin", link: "/zh/api/simt/math/arithmetic/vfmin" },
          { text: "simt.fmax", link: "/zh/api/simt/math/arithmetic/fmax" },
          { text: "simt.vmax_nan", link: "/zh/api/simt/math/arithmetic/vmax-nan" },
          { text: "simt.vmin_nan", link: "/zh/api/simt/math/arithmetic/vmin-nan" },
          { text: "simt.vcmadd", link: "/zh/api/simt/math/arithmetic/vcmadd" },
          { text: "simt.fdim", link: "/zh/api/simt/math/arithmetic/fdim" },
        ] },
        { text: "比较与判断", link: "/zh/api/simt/math/comparison/", collapsed: true, items: [
          { text: "概述", link: "/zh/api/simt/math/comparison/overview" },
          { text: "simt.eq", link: "/zh/api/simt/math/comparison/eq" },
          { text: "simt.veq", link: "/zh/api/simt/math/comparison/veq" },
          { text: "simt.veq_mask", link: "/zh/api/simt/math/comparison/veq-mask" },
          { text: "simt.vequ", link: "/zh/api/simt/math/comparison/vequ" },
          { text: "simt.vequ_mask", link: "/zh/api/simt/math/comparison/vequ-mask" },
          { text: "simt.vbeq", link: "/zh/api/simt/math/comparison/vbeq" },
          { text: "simt.ne", link: "/zh/api/simt/math/comparison/ne" },
          { text: "simt.vne", link: "/zh/api/simt/math/comparison/vne" },
          { text: "simt.vne_mask", link: "/zh/api/simt/math/comparison/vne-mask" },
          { text: "simt.vneu", link: "/zh/api/simt/math/comparison/vneu" },
          { text: "simt.vneu_mask", link: "/zh/api/simt/math/comparison/vneu-mask" },
          { text: "simt.vbne", link: "/zh/api/simt/math/comparison/vbne" },
          { text: "simt.le", link: "/zh/api/simt/math/comparison/le" },
          { text: "simt.vle", link: "/zh/api/simt/math/comparison/vle" },
          { text: "simt.vle_mask", link: "/zh/api/simt/math/comparison/vle-mask" },
          { text: "simt.vleu", link: "/zh/api/simt/math/comparison/vleu" },
          { text: "simt.vleu_mask", link: "/zh/api/simt/math/comparison/vleu-mask" },
          { text: "simt.vble", link: "/zh/api/simt/math/comparison/vble" },
          { text: "simt.ge", link: "/zh/api/simt/math/comparison/ge" },
          { text: "simt.vge", link: "/zh/api/simt/math/comparison/vge" },
          { text: "simt.vge_mask", link: "/zh/api/simt/math/comparison/vge-mask" },
          { text: "simt.vgeu", link: "/zh/api/simt/math/comparison/vgeu" },
          { text: "simt.vgeu_mask", link: "/zh/api/simt/math/comparison/vgeu-mask" },
          { text: "simt.vbge", link: "/zh/api/simt/math/comparison/vbge" },
          { text: "simt.lt", link: "/zh/api/simt/math/comparison/lt" },
          { text: "simt.vlt", link: "/zh/api/simt/math/comparison/vlt" },
          { text: "simt.vlt_mask", link: "/zh/api/simt/math/comparison/vlt-mask" },
          { text: "simt.vltu", link: "/zh/api/simt/math/comparison/vltu" },
          { text: "simt.vltu_mask", link: "/zh/api/simt/math/comparison/vltu-mask" },
          { text: "simt.vblt", link: "/zh/api/simt/math/comparison/vblt" },
          { text: "simt.gt", link: "/zh/api/simt/math/comparison/gt" },
          { text: "simt.vgt", link: "/zh/api/simt/math/comparison/vgt" },
          { text: "simt.vgt_mask", link: "/zh/api/simt/math/comparison/vgt-mask" },
          { text: "simt.vgtu", link: "/zh/api/simt/math/comparison/vgtu" },
          { text: "simt.vgtu_mask", link: "/zh/api/simt/math/comparison/vgtu-mask" },
          { text: "simt.vbgt", link: "/zh/api/simt/math/comparison/vbgt" },
          { text: "simt.isfinite", link: "/zh/api/simt/math/comparison/isfinite" },
          { text: "simt.isnan", link: "/zh/api/simt/math/comparison/isnan" },
          { text: "simt.visnan", link: "/zh/api/simt/math/comparison/visnan" },
          { text: "simt.isinf", link: "/zh/api/simt/math/comparison/isinf" },
        ] },
        { text: "指数、对数与幂", link: "/zh/api/simt/math/exponential/", collapsed: true, items: [
          { text: "simt.sqrt", link: "/zh/api/simt/math/exponential/sqrt" },
          { text: "simt.vsqrt", link: "/zh/api/simt/math/exponential/vsqrt" },
          { text: "simt.rsqrt", link: "/zh/api/simt/math/exponential/rsqrt" },
          { text: "simt.vrsqrt", link: "/zh/api/simt/math/exponential/vrsqrt" },
          { text: "simt.cbrt", link: "/zh/api/simt/math/exponential/cbrt" },
          { text: "simt.rcbrt", link: "/zh/api/simt/math/exponential/rcbrt" },
          { text: "simt.rcp", link: "/zh/api/simt/math/exponential/rcp" },
          { text: "simt.vrcp", link: "/zh/api/simt/math/exponential/vrcp" },
          { text: "simt.exp", link: "/zh/api/simt/math/exponential/exp" },
          { text: "simt.vexp", link: "/zh/api/simt/math/exponential/vexp" },
          { text: "simt.exp2", link: "/zh/api/simt/math/exponential/exp2" },
          { text: "simt.vexp2", link: "/zh/api/simt/math/exponential/vexp2" },
          { text: "simt.exp10", link: "/zh/api/simt/math/exponential/exp10" },
          { text: "simt.vexp10", link: "/zh/api/simt/math/exponential/vexp10" },
          { text: "simt.expm1", link: "/zh/api/simt/math/exponential/expm1" },
          { text: "simt.log", link: "/zh/api/simt/math/exponential/log" },
          { text: "simt.vlog", link: "/zh/api/simt/math/exponential/vlog" },
          { text: "simt.log2", link: "/zh/api/simt/math/exponential/log2" },
          { text: "simt.vlog2", link: "/zh/api/simt/math/exponential/vlog2" },
          { text: "simt.log10", link: "/zh/api/simt/math/exponential/log10" },
          { text: "simt.vlog10", link: "/zh/api/simt/math/exponential/vlog10" },
          { text: "simt.log1p", link: "/zh/api/simt/math/exponential/log1p" },
          { text: "simt.pow", link: "/zh/api/simt/math/exponential/pow" },
        ] },
        { text: "三角与双曲函数", link: "/zh/api/simt/math/trigonometric/", collapsed: true, items: [
          { text: "simt.sin", link: "/zh/api/simt/math/trigonometric/sin" },
          { text: "simt.vsin", link: "/zh/api/simt/math/trigonometric/vsin" },
          { text: "simt.cos", link: "/zh/api/simt/math/trigonometric/cos" },
          { text: "simt.vcos", link: "/zh/api/simt/math/trigonometric/vcos" },
          { text: "simt.tan", link: "/zh/api/simt/math/trigonometric/tan" },
          { text: "simt.asin", link: "/zh/api/simt/math/trigonometric/asin" },
          { text: "simt.acos", link: "/zh/api/simt/math/trigonometric/acos" },
          { text: "simt.atan", link: "/zh/api/simt/math/trigonometric/atan" },
          { text: "simt.atan2", link: "/zh/api/simt/math/trigonometric/atan2" },
          { text: "simt.sinh", link: "/zh/api/simt/math/trigonometric/sinh" },
          { text: "simt.cosh", link: "/zh/api/simt/math/trigonometric/cosh" },
          { text: "simt.tanh", link: "/zh/api/simt/math/trigonometric/tanh" },
          { text: "simt.vtanh", link: "/zh/api/simt/math/trigonometric/vtanh" },
          { text: "simt.asinh", link: "/zh/api/simt/math/trigonometric/asinh" },
          { text: "simt.acosh", link: "/zh/api/simt/math/trigonometric/acosh" },
          { text: "simt.atanh", link: "/zh/api/simt/math/trigonometric/atanh" },
          { text: "simt.sinpi", link: "/zh/api/simt/math/trigonometric/sinpi" },
          { text: "simt.cospi", link: "/zh/api/simt/math/trigonometric/cospi" },
          { text: "simt.tanpi", link: "/zh/api/simt/math/trigonometric/tanpi" },
          { text: "simt.sincos", link: "/zh/api/simt/math/trigonometric/sincos" },
          { text: "simt.sincospi", link: "/zh/api/simt/math/trigonometric/sincospi" },
        ] },
        { text: "取整函数", link: "/zh/api/simt/math/rounding/", collapsed: true, items: [
          { text: "simt.floor", link: "/zh/api/simt/math/rounding/floor" },
          { text: "simt.vfloor", link: "/zh/api/simt/math/rounding/vfloor" },
          { text: "simt.ceil", link: "/zh/api/simt/math/rounding/ceil" },
          { text: "simt.vceil", link: "/zh/api/simt/math/rounding/vceil" },
          { text: "simt.trunc", link: "/zh/api/simt/math/rounding/trunc" },
          { text: "simt.vtrunc", link: "/zh/api/simt/math/rounding/vtrunc" },
          { text: "simt.round", link: "/zh/api/simt/math/rounding/round" },
          { text: "simt.rint", link: "/zh/api/simt/math/rounding/rint" },
          { text: "simt.vrint", link: "/zh/api/simt/math/rounding/vrint" },
          { text: "simt.nearbyint", link: "/zh/api/simt/math/rounding/nearbyint" },
          { text: "simt.lround", link: "/zh/api/simt/math/rounding/lround" },
          { text: "simt.llround", link: "/zh/api/simt/math/rounding/llround" },
          { text: "simt.lrint", link: "/zh/api/simt/math/rounding/lrint" },
          { text: "simt.llrint", link: "/zh/api/simt/math/rounding/llrint" },
        ] },
        { text: "浮点数操作", link: "/zh/api/simt/math/decomposition/", collapsed: true, items: [
          { text: "simt.modf", link: "/zh/api/simt/math/decomposition/modf" },
          { text: "simt.frexp", link: "/zh/api/simt/math/decomposition/frexp" },
          { text: "simt.ldexp", link: "/zh/api/simt/math/decomposition/ldexp" },
          { text: "simt.logb", link: "/zh/api/simt/math/decomposition/logb" },
          { text: "simt.ilogb", link: "/zh/api/simt/math/decomposition/ilogb" },
          { text: "simt.scalbn", link: "/zh/api/simt/math/decomposition/scalbn" },
          { text: "simt.scalbln", link: "/zh/api/simt/math/decomposition/scalbln" },
          { text: "simt.nan", link: "/zh/api/simt/math/decomposition/nan" },
          { text: "simt.copysign", link: "/zh/api/simt/math/decomposition/copysign" },
          { text: "simt.nextafter", link: "/zh/api/simt/math/decomposition/nextafter" },
        ] },
        { text: "余数计算", link: "/zh/api/simt/math/remainder/", collapsed: true, items: [
          { text: "simt.fmod", link: "/zh/api/simt/math/remainder/fmod" },
          { text: "simt.remainder", link: "/zh/api/simt/math/remainder/remainder" },
          { text: "simt.remquo", link: "/zh/api/simt/math/remainder/remquo" },
        ] },
        { text: "特殊数学函数", link: "/zh/api/simt/math/special/", collapsed: true, items: [
          { text: "simt.hypot", link: "/zh/api/simt/math/special/hypot" },
          { text: "simt.rhypot", link: "/zh/api/simt/math/special/rhypot" },
          { text: "simt.norm", link: "/zh/api/simt/math/special/norm" },
          { text: "simt.rnorm", link: "/zh/api/simt/math/special/rnorm" },
          { text: "simt.norm3", link: "/zh/api/simt/math/special/norm3" },
          { text: "simt.rnorm3", link: "/zh/api/simt/math/special/rnorm3" },
          { text: "simt.norm4", link: "/zh/api/simt/math/special/norm4" },
          { text: "simt.rnorm4", link: "/zh/api/simt/math/special/rnorm4" },
          { text: "simt.erf", link: "/zh/api/simt/math/special/erf" },
          { text: "simt.erfc", link: "/zh/api/simt/math/special/erfc" },
          { text: "simt.erfinv", link: "/zh/api/simt/math/special/erfinv" },
          { text: "simt.erfcinv", link: "/zh/api/simt/math/special/erfcinv" },
          { text: "simt.erfcx", link: "/zh/api/simt/math/special/erfcx" },
          { text: "simt.tgamma", link: "/zh/api/simt/math/special/tgamma" },
          { text: "simt.lgamma", link: "/zh/api/simt/math/special/lgamma" },
          { text: "simt.normcdf", link: "/zh/api/simt/math/special/normcdf" },
          { text: "simt.normcdfinv", link: "/zh/api/simt/math/special/normcdfinv" },
          { text: "simt.cyl_bessel_i0", link: "/zh/api/simt/math/special/cyl-bessel-i0" },
          { text: "simt.cyl_bessel_i1", link: "/zh/api/simt/math/special/cyl-bessel-i1" },
          { text: "simt.j0", link: "/zh/api/simt/math/special/j0" },
          { text: "simt.j1", link: "/zh/api/simt/math/special/j1" },
          { text: "simt.jn", link: "/zh/api/simt/math/special/jn" },
          { text: "simt.y0", link: "/zh/api/simt/math/special/y0" },
          { text: "simt.y1", link: "/zh/api/simt/math/special/y1" },
          { text: "simt.yn", link: "/zh/api/simt/math/special/yn" },
        ] },
        { text: "整数与位操作", link: "/zh/api/simt/math/integer/", collapsed: true, items: [
          { text: "simt.hadd", link: "/zh/api/simt/math/integer/hadd" },
          { text: "simt.hradd", link: "/zh/api/simt/math/integer/hradd" },
          { text: "simt.mulhi", link: "/zh/api/simt/math/integer/mulhi" },
          { text: "simt.mul24", link: "/zh/api/simt/math/integer/mul24" },
          { text: "simt.mul_cast", link: "/zh/api/simt/math/integer/mul-cast" },
          { text: "simt.brev", link: "/zh/api/simt/math/integer/brev" },
          { text: "simt.clz", link: "/zh/api/simt/math/integer/clz" },
          { text: "simt.ffs", link: "/zh/api/simt/math/integer/ffs" },
          { text: "simt.popc", link: "/zh/api/simt/math/integer/popc" },
          { text: "simt.byte_perm", link: "/zh/api/simt/math/integer/byte-perm" },
          { text: "simt.sad", link: "/zh/api/simt/math/integer/sad" },
        ] },
      ] },
      { text: "类型转换", link: "/zh/api/simt/conversion/", collapsed: true, items: [
        { text: "simt.cast", link: "/zh/api/simt/conversion/cast" },
        { text: "simt.vcast", link: "/zh/api/simt/conversion/vcast" },
        { text: "simt.bitcast", link: "/zh/api/simt/conversion/bitcast" },
        { text: "simt.vbitcast", link: "/zh/api/simt/conversion/vbitcast" },
        { text: "simt.make_short_vector", link: "/zh/api/simt/conversion/make-short-vector" },
        { text: "simt.vpack_high", link: "/zh/api/simt/conversion/vpack-high" },
        { text: "simt.vpack_low", link: "/zh/api/simt/conversion/vpack-low" },
      ] },
      { text: "访存与缓存控制", link: "/zh/api/simt/memory/", collapsed: true, items: [
        { text: "simt.l2cache_load", link: "/zh/api/simt/memory/l2cache-load" },
        { text: "simt.l2cache_store", link: "/zh/api/simt/memory/l2cache-store" },
        { text: "simt.l2cache_vload", link: "/zh/api/simt/memory/l2cache-vload" },
        { text: "simt.l2cache_vstore", link: "/zh/api/simt/memory/l2cache-vstore" },
        { text: "simt.dcci_single", link: "/zh/api/simt/memory/dcci-single" },
        { text: "simt.dcci_entire_out", link: "/zh/api/simt/memory/dcci-entire-out" },
        { text: "simt.nop", link: "/zh/api/simt/memory/nop" },
      ] },
    ] },
    { text: "Utils API", link: "/zh/api/utils/", collapsed: true, items: [
      { text: "函数声明与装饰器", link: "/zh/api/utils/decorators/", collapsed: true, items: [
        { text: "@kernel", link: "/zh/api/utils/decorators/kernel" },
        { text: "vf", link: "/zh/api/utils/decorators/vf" },
        { text: "@aicpu_kernel", link: "/zh/api/utils/decorators/aicpu-kernel" },
        { text: "@jit", link: "/zh/api/utils/decorators/jit" },
        { text: "@host", link: "/zh/api/utils/decorators/host" },
        { text: "@datastruct", link: "/zh/api/utils/decorators/datastruct" },
        { text: "@aot.compile_cache", link: "/zh/api/utils/decorators/cache" },
        { text: "@aot.export", link: "/zh/api/utils/decorators/export" },
        { text: "@opkit.aclnn", link: "/zh/api/utils/decorators/aclnn" },
      ] },
      { text: "语法糖", link: "/zh/api/utils/syntax-sugar/", collapsed: true, items: [
        { text: "range", link: "/zh/api/utils/syntax-sugar/range" },
        { text: "range_constexpr", link: "/zh/api/utils/syntax-sugar/range-constexpr" },
        { text: "const_expr", link: "/zh/api/utils/syntax-sugar/const-expr" },
      ] },
      { text: "平台信息查询", link: "/zh/api/utils/platform/", collapsed: true, items: [
        { text: "get_mem_size", link: "/zh/api/utils/platform/get-mem-size" },
        { text: "get_platform_info", link: "/zh/api/utils/platform/get-platform-info" },
      ] },
      { text: "编译与发布", link: "/zh/api/utils/compilation/", collapsed: true, items: [
        { text: "参数与数据描述", link: "/zh/api/utils/compilation/specs/", collapsed: true, items: [
          { text: "TensorSpec", link: "/zh/api/utils/compilation/specs/tensor_spec" },
          { text: "TensorListSpec", link: "/zh/api/utils/compilation/specs/tensor_list_spec" },
          { text: "Dim", link: "/zh/api/utils/compilation/specs/dim" },
          { text: "StructSpec", link: "/zh/api/utils/compilation/specs/struct_spec" },
          { text: "StructSchema", link: "/zh/api/utils/compilation/specs/struct_schema" },
          { text: "Constexpr", link: "/zh/api/utils/compilation/specs/constexpr" },
        ] },
        { text: "Host入口编译", link: "/zh/api/utils/compilation/host/", collapsed: true, items: [
          { text: "aot.compile", link: "/zh/api/utils/compilation/opkit/compile" },
          { text: "Host.setOpConfig", link: "/zh/api/utils/compilation/host/set-op-config" },
          { text: "program.save", link: "/zh/api/utils/compilation/host/program-save" },
          { text: "load", link: "/zh/api/utils/compilation/host/load" },
          { text: "clear_compile_cache", link: "/zh/api/utils/compilation/host/clear-compile-cache" },
        ] },
        { text: "工程构建", link: "/zh/api/utils/compilation/opkit/", collapsed: true, items: [
          { text: "aot.build", link: "/zh/api/utils/compilation/opkit/publication" },
          { text: "aot.generate_entry_modules（试验）", link: "/zh/api/utils/compilation/opkit/generate-entry-modules" },
          { text: "opkit.build", link: "/zh/api/utils/compilation/opkit/aclnn-build" },
        ] },
        { text: "二进制产物部署", link: "/zh/api/utils/compilation/aot/", collapsed: true, items: [
          { text: "aot.register_directory", link: "/zh/api/utils/compilation/opkit/runtime-registration" },
        ] },
      ] },
      { text: "调试与性能分析", link: "/zh/api/utils/diagnostics/", collapsed: true, items: [
        { text: "概述", link: "/zh/api/utils/diagnostics/overview" },
        { text: "print", link: "/zh/api/utils/diagnostics/print" },
        { text: "log日志打印", link: "/zh/api/utils/diagnostics/log/", collapsed: true, items: [
          { text: "log通用日志接口", link: "/zh/api/utils/diagnostics/log/log", collapsed: true, items: [
            { text: "概述", link: "/zh/api/utils/diagnostics/log/log-overview" },
            { text: "debug", link: "/zh/api/utils/diagnostics/log/debug" },
            { text: "info", link: "/zh/api/utils/diagnostics/log/info" },
            { text: "event", link: "/zh/api/utils/diagnostics/log/event" },
            { text: "warn", link: "/zh/api/utils/diagnostics/log/warn" },
            { text: "error", link: "/zh/api/utils/diagnostics/log/error" },
            { text: "error_without_report", link: "/zh/api/utils/diagnostics/log/error_without_report" },
          ] },
          { text: "log错误码接口", link: "/zh/api/utils/diagnostics/log/error_message", collapsed: true, items: [
            { text: "概述", link: "/zh/api/utils/diagnostics/log/error-message-overview" },
            { text: "error_with_invalid_input_shape", link: "/zh/api/utils/diagnostics/log/error_with_invalid_input_shape" },
            { text: "error_with_invalid_attr", link: "/zh/api/utils/diagnostics/log/error_with_invalid_attr" },
            { text: "error_with_invalid_attr_size", link: "/zh/api/utils/diagnostics/log/error_with_invalid_attr_size" },
            { text: "error_with_invalid_input", link: "/zh/api/utils/diagnostics/log/error_with_invalid_input" },
            { text: "error_with_invalid_input_shapesize", link: "/zh/api/utils/diagnostics/log/error_with_invalid_input_shapesize" },
            { text: "error_with_invalid_input_format", link: "/zh/api/utils/diagnostics/log/error_with_invalid_input_format" },
            { text: "error_with_invalid_input_dtype", link: "/zh/api/utils/diagnostics/log/error_with_invalid_input_dtype" },
            { text: "error_for_invalid_shape", link: "/zh/api/utils/diagnostics/log/error_for_invalid_shape" },
            { text: "error_for_invalid_shape_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_shape_with_reason" },
            { text: "error_for_invalid_shapes_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_shapes_with_reason" },
            { text: "error_for_invalid_shapedim", link: "/zh/api/utils/diagnostics/log/error_for_invalid_shapedim" },
            { text: "error_for_invalid_shapedim_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_shapedim_with_reason" },
            { text: "error_for_invalid_shapedims_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_shapedims_with_reason" },
            { text: "error_for_invalid_shapesize", link: "/zh/api/utils/diagnostics/log/error_for_invalid_shapesize" },
            { text: "error_for_invalid_shapesize_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_shapesize_with_reason" },
            { text: "error_for_invalid_shapesizes_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_shapesizes_with_reason" },
            { text: "error_for_invalid_format", link: "/zh/api/utils/diagnostics/log/error_for_invalid_format" },
            { text: "error_for_invalid_format_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_format_with_reason" },
            { text: "error_for_invalid_formats_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_formats_with_reason" },
            { text: "error_for_invalid_dtype", link: "/zh/api/utils/diagnostics/log/error_for_invalid_dtype" },
            { text: "error_for_invalid_dtype_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_dtype_with_reason" },
            { text: "error_for_invalid_dtypes_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_dtypes_with_reason" },
            { text: "error_for_invalid_tensornum", link: "/zh/api/utils/diagnostics/log/error_for_invalid_tensornum" },
            { text: "error_for_invalid_tensornums_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_tensornums_with_reason" },
            { text: "error_for_invalid_value", link: "/zh/api/utils/diagnostics/log/error_for_invalid_value" },
            { text: "error_for_invalid_listsize", link: "/zh/api/utils/diagnostics/log/error_for_invalid_listsize" },
            { text: "error_for_invalid_value_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_value_with_reason" },
            { text: "error_for_invalid_values_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_values_with_reason" },
            { text: "error_for_invalid_stride", link: "/zh/api/utils/diagnostics/log/error_for_invalid_stride" },
            { text: "error_for_file_path", link: "/zh/api/utils/diagnostics/log/error_for_file_path" },
            { text: "error_for_file_open", link: "/zh/api/utils/diagnostics/log/error_for_file_open" },
            { text: "error_for_file_parse", link: "/zh/api/utils/diagnostics/log/error_for_file_parse" },
            { text: "error_for_invalid_config", link: "/zh/api/utils/diagnostics/log/error_for_invalid_config" },
            { text: "error_for_invalid_config_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_config_with_reason" },
            { text: "error_for_invalid_configs_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_configs_with_reason" },
            { text: "error_for_invalid_graph_node", link: "/zh/api/utils/diagnostics/log/error_for_invalid_graph_node" },
            { text: "error_for_invalid_argument_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_argument_with_reason" },
            { text: "error_for_invalid_listsize_with_reason", link: "/zh/api/utils/diagnostics/log/error_for_invalid_listsize_with_reason" },
          ] },
        ] },
        { text: "dump_tensor", link: "/zh/api/utils/diagnostics/dump_tensor" },
        { text: "dump_reg", link: "/zh/api/utils/diagnostics/dump_reg" },
        { text: "print_time_stamp", link: "/zh/api/utils/diagnostics/print_time_stamp" },
        { text: "profile.trace_start / profile.trace_end", link: "/zh/api/utils/diagnostics/profile_trace" },
        { text: "flush_aic_error_debug", link: "/zh/api/utils/diagnostics/flush-aic-error-debug" },
        { text: "ProfileSpec", link: "/zh/api/utils/diagnostics/profiling" },
      ] },
    ] },
    { text: "AI CPU API", link: "/zh/api/aicpu/", collapsed: true, items: [
      { text: "概述", link: "/zh/api/aicpu/overview" },
      { text: "数组操作", link: "/zh/api/aicpu/array-operations/", collapsed: true, items: [
        { text: "array", link: "/zh/api/aicpu/array" },
        { text: "zeros", link: "/zh/api/aicpu/zeros" },
        { text: "append", link: "/zh/api/aicpu/append" },
        { text: "reset", link: "/zh/api/aicpu/reset" },
      ] },
      { text: "标量计算", link: "/zh/api/aicpu/scalar-computation/", collapsed: true, items: [
        { text: "ceil_div", link: "/zh/api/aicpu/ceil-div" },
        { text: "floor_div_safe", link: "/zh/api/aicpu/floor-div-safe" },
      ] },
      { text: "编译与执行", link: "/zh/api/aicpu/compilation/", collapsed: true, items: [
        { text: "compile_aicpu_kernel", link: "/zh/api/aicpu/compile" },
        { text: "current_raw_stream", link: "/zh/api/aicpu/current-raw-stream" },
      ] },
      { text: "调试", link: "/zh/api/aicpu/debugging/", collapsed: true, items: [
        { text: "Kernel.run_host", link: "/zh/api/aicpu/run-host" },
        { text: "dbp", link: "/zh/api/aicpu/dbp" },
      ] },
    ] },
    { text: "通信API（试验）", link: "/zh/api/comm/", collapsed: true, items: [
      { text: "概述", link: "/zh/api/comm/overview" },
      { text: "通信域与拓扑", link: "/zh/api/comm/domain/", collapsed: true, items: [
        { text: "get_comm_by_name", link: "/zh/api/comm/domain/get-comm-by-name" },
        { text: "CommHandle.get_rank_id", link: "/zh/api/comm/domain/get-rank-id" },
        { text: "CommHandle.get_rank_size", link: "/zh/api/comm/domain/get-rank-size" },
        { text: "CommHandle.get_layers", link: "/zh/api/comm/domain/get-layers" },
        { text: "CommHandle.get_net_instance_ranks", link: "/zh/api/comm/domain/get-net-instance-ranks" },
        { text: "CommHandle.get_net_instance_sizes", link: "/zh/api/comm/domain/get-net-instance-sizes" },
        { text: "CommHandle.get_topo_instance_ids", link: "/zh/api/comm/domain/get-topo-instance-ids" },
        { text: "CommHandle.get_topo_instance_ranks", link: "/zh/api/comm/domain/get-topo-instance-ranks" },
        { text: "CommHandle.get_peer_protocols", link: "/zh/api/comm/domain/get-peer-protocols" },
      ] },
      { text: "连接管理", link: "/zh/api/comm/connection/", collapsed: true, items: [
        { text: "MemoryDesc", link: "/zh/api/comm/connection/memory-desc" },
        { text: "UbMem", link: "/zh/api/comm/connection/ub-mem" },
        { text: "Urma", link: "/zh/api/comm/connection/urma" },
        { text: "Roce", link: "/zh/api/comm/connection/roce" },
        { text: "CommHandle.connect", link: "/zh/api/comm/connection/connect" },
        { text: "ConnectHandle.get_peers", link: "/zh/api/comm/connection/get-peers" },
        { text: "UrmaConnection.get_jettys", link: "/zh/api/comm/connection/get-jettys" },
        { text: "ConnectHandle.disconnect", link: "/zh/api/comm/connection/disconnect" },
        { text: "ConnectHandle.closed", link: "/zh/api/comm/connection/closed" },
        { text: "ConnectHandle.get_address", link: "/zh/api/comm/connection/get-address" },
        { text: "CommError", link: "/zh/api/comm/connection/comm-error" },
      ] },
      { text: "核函数中的通信资源", link: "/zh/api/comm/device/", collapsed: true, items: [
        { text: "连接与对端查询", link: "/zh/api/comm/device/connection" },
        { text: "from_address", link: "/zh/api/comm/device/from-address" },
        { text: "UbMemPeerHandle", link: "/zh/api/comm/device/ub-mem-peer" },
        { text: "UrmaPeerHandle", link: "/zh/api/comm/device/urma-peer" },
        { text: "JettyHandle", link: "/zh/api/comm/device/jetty" },
        { text: "句柄列表", link: "/zh/api/comm/device/handle-lists" },
        { text: "RocePeerHandle", link: "/zh/api/comm/device/roce-peer" },
      ] },
      { text: "RoCE请求构造", link: "/zh/api/comm/roce/", collapsed: true, items: [
        { text: "roce.build_write_wqe", link: "/zh/api/comm/roce/build-write-wqe" },
        { text: "roce.build_read_wqe", link: "/zh/api/comm/roce/build-read-wqe" },
      ] },
    ] },
  ] },
]

// Use the guide's typography for API directory pages, including groups outside index.md.
const apiDirectoryPages = new Set<string>()
type ApiNode = { link: string, items?: ApiNode[] }
function collectApiDirectories(items: ApiNode[]) {
  for (const item of items) {
    if (!item.items) continue
    const file = item.link.endsWith('/') ? item.link + 'index' : item.link
    apiDirectoryPages.add(file.slice(1) + '.md')
    collectApiDirectories(item.items)
  }
}
collectApiDirectories(apiSidebar)

const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')

const docsVersion = process.env.DOCS_VERSION || 'next'

// Keep directory entry URLs while using README files as the source entry points.
const rewriteReadmes = (id: string) => {
  if (id === 'project/home.md') return 'index.md'
  if (id === 'project/home-en.md') return 'en/index.md'
  if (id === 'zh/guide/overview.md') return 'zh/guide/index.md'
  if (id === 'zh/guide/programming/model/data-organization/README.md') return 'zh/guide/data-organization/index.md'
  if (id.startsWith('zh/guide/') && id.endsWith('/README.md')) return id.replace(/README\.md$/, 'index.md')
  if (/^zh\/guide\/(?:getting-started|programming\/(?:model|compilation|debugging|advanced)|practice|appendix)\/[^/]+\.md$/.test(id)) {
    return `zh/guide/${path.posix.basename(id)}`
  }
  if (/^zh\/guide\/programming\/model\/(?:vector|matrix)\/[^/]+\.md$/.test(id)) {
    return `zh/guide/${path.posix.basename(id)}`
  }
  if (/^zh\/guide\/programming\/debugging\/(?:functional-debugging|exception-diagnostics|performance-tuning)\/[^/]+\.md$/.test(id)) {
    return `zh/guide/${path.posix.basename(id)}`
  }
  if (id.startsWith('zh/guide/programming/model/data-organization/')) {
    return id.replace('zh/guide/programming/model/', 'zh/guide/')
  }
  if (id === 'README.md') return 'index.md'
  if (id.endsWith('/README.md')) return `${id.slice(0, -'README.md'.length)}index.md`
  return id
}

const dataOrganizationFragments: Record<string, string> = {
  "": "/zh/guide/data-organization/tensor-and-buffers.html",
  "data-and-layout-s0": "/zh/guide/data-organization/tensor-and-buffers.html#tensor与存储位置",
  "data-and-layout-s2": "/zh/guide/data-organization/tensor-and-buffers.html#tensor与存储位置",
  "tensor与布局": "/zh/guide/data-organization/tensor-and-buffers.html#tensor与存储位置",
  "data-and-layout-s1": "/zh/guide/data-organization/tensor-and-buffers.html#形状、步长与坐标",
  "形状、跨度与坐标": "/zh/guide/data-organization/tensor-and-buffers.html#形状、步长与坐标",
  "buffer": "/zh/guide/data-organization/tensor-and-buffers.html#分配片上缓冲区",
  "数据组织与存储管理": "/zh/guide/data-organization/tensor-and-buffers.html#tensor与缓冲区",
  "tensor与存储位置": "/zh/guide/data-organization/tensor-and-buffers.html#tensor与存储位置",
  "形状、步长与坐标": "/zh/guide/data-organization/tensor-and-buffers.html#形状、步长与坐标",
  "存储位置": "/zh/guide/data-organization/tensor-and-buffers.html#存储位置",
  "分配片上缓冲区": "/zh/guide/data-organization/tensor-and-buffers.html#分配片上缓冲区",
  "data-and-layout-s4": "/zh/guide/data-organization/tile-and-copy.html#tensor切片与数据搬运",
  "选取数据块": "/zh/guide/data-organization/tile-and-copy.html#tensor切片与数据搬运",
  "tile-slice-切块的主力接口": "/zh/guide/data-organization/tile-and-copy.html#按块创建tensor切片",
  "data-and-layout-s7": "/zh/guide/staging.html#python语法与内置函数",
  "选取与搬运数据": "/zh/guide/data-organization/tile-and-copy.html#tensor切片与数据搬运",
  "按块序号选取数据": "/zh/guide/data-organization/tile-and-copy.html#按块创建tensor切片",
  "索引与元素级读写": "/zh/guide/staging.html#python语法与内置函数",
  "搬运数据": "/zh/guide/data-organization/tile-and-copy.html#tensor切片与数据搬运",
  "将有效元素搬入ub": "/zh/guide/data-organization/tile-and-copy.html#将输入搬入ub",
  "将结果写回输出": "/zh/guide/data-organization/tile-and-copy.html#将结果写回gm",
  "循环复用缓冲区": "/zh/guide/data-organization/ring-buffer.html#使用ringbuffer复用缓冲区",
  "torch-interop-s7": "/zh/guide/data-organization/ring-buffer.html#处理ringbuffer尾块",
  "非整除长度-显式绑定实际view": "/zh/guide/data-organization/ring-buffer.html#处理ringbuffer尾块",
  "使用ringbuffer复用缓冲区": "/zh/guide/data-organization/ring-buffer.html#使用ringbuffer复用缓冲区",
  "选取读写缓冲区": "/zh/guide/data-organization/ring-buffer.html#读写缓冲区",
  "处理ringbuffer尾块": "/zh/guide/data-organization/ring-buffer.html#处理ringbuffer尾块",
  "data-and-layout-s3": "/zh/api/simd/data-structures/tensor-types/tensor/overview.html#定义",
  "view-换形状或换dtype": "/zh/api/simd/data-structures/tensor-types/tensor/view.html",
  "from-tensor-改类型、布局、物理步长、起点": "/zh/api/simd/data-structures/tensor-types/tensor/from_tensor.html",
  "permute-重排轴顺序": "/zh/api/simd/data-structures/tensor-types/tensor/permute.html",
  "创建tensor视图": "/zh/api/simd/data-structures/tensor-types/tensor/overview.html#定义",
  "使用view调整形状": "/zh/api/simd/data-structures/tensor-types/tensor/view.html",
  "使用from-tensor创建视图": "/zh/api/simd/data-structures/tensor-types/tensor/from_tensor.html",
  "使用permute交换维度": "/zh/api/simd/data-structures/tensor-types/tensor/permute.html",
  "选择视图操作": "/zh/api/simd/data-structures/tensor-types/tensor/overview.html#定义",
  "多维tensor的布局": "/zh/guide/data-organization/multidimensional-layout.html#多维数据分块与搬运",
  "多维数据分块": "/zh/guide/data-organization/multidimensional-layout.html#确定二维数据块",
  "data-and-layout-s12": "/zh/guide/dynamic-shape-buffers.html#使用动态大小的数据块",
  "多维分块与存储容量": "/zh/guide/data-organization/multidimensional-layout.html#多维数据分块与搬运",
  "二维切片与尾块": "/zh/guide/data-organization/multidimensional-layout.html#处理二维尾块",
  "块大小与对齐": "/zh/guide/dynamic-shape-buffers.html#使用动态大小的数据块",
  "逻辑布局与物理布局": "/zh/guide/matrix-memory.html#片上存储与分形布局",
  "动态分块与对齐": "/zh/guide/dynamic-shape-buffers.html#使用动态大小的数据块",
  "data-and-layout-s8": "/zh/guide/dynamic-shape-buffers.html#为动态形状预留容量",
  "动态行数与缓冲区容量": "/zh/guide/dynamic-shape-buffers.html#为动态形状预留容量",
  "data-and-layout-s10": "/zh/guide/tiling-capacity.html#按存储层级组织矩阵分块",
  "动态形状与物理容量": "/zh/guide/dynamic-shape-buffers.html#为动态形状预留容量",
  "存储容量与复用": "/zh/guide/tiling-capacity.html#以矢量加法核算ub占用",
  "data-and-layout-s6": "/zh/guide/data-organization/tile-and-copy.html",
  "辅助接口": "/zh/guide/data-organization/multidimensional-layout.html#复制完整矩阵",
  "data-and-layout-s9": "/zh/api/simd/data-structures/tensor-types/tensor/overview.html#定义",
  "数据访问方式速查": "/zh/api/simd/data-structures/tensor-types/tensor/overview.html#定义"
}

const guideSidebar = [
  {
    "text": "入门教程",
    "collapsed": true,
    "items": [
      {
        "text": "概述与学习路径",
        "link": "/zh/guide/"
      },
      {
        "text": "环境准备",
        "link": "/zh/guide/environment"
      },
      {
        "text": "快速入门",
        "collapsed": true,
        "items": [
          {
            "text": "异构系统与编程模型",
            "link": "/zh/guide/heterogeneous-system-and-programming-model"
          },
          {
            "text": "矢量加法快速入门（SIMD）",
            "link": "/zh/guide/add-simd"
          },
          {
            "text": "Gather算子快速入门（SIMT）",
            "link": "/zh/guide/gather-simt"
          }
        ],
        "link": "/zh/guide/getting-started/quick-start/"
      }
    ],
    "link": "/zh/guide/getting-started/"
  },
  {
    "text": "编程指南",
    "collapsed": true,
    "items": [
      {
        "text": "编程模型",
        "collapsed": true,
        "items": [
          {
            "text": "异构系统",
            "link": "/zh/guide/hardware-model"
          },
          {
            "text": "程序组织与执行",
            "link": "/zh/guide/model-overview"
          },
          {
            "text": "控制流",
            "link": "/zh/guide/staging"
          },
          {
            "text": "数据组织与存储管理",
            "collapsed": true,
            "items": [
              {
                "text": "Tensor与缓冲区",
                "link": "/zh/guide/data-organization/tensor-and-buffers"
              },
              {
                "text": "Tensor切片与数据搬运",
                "link": "/zh/guide/data-organization/tile-and-copy"
              },
              {
                "text": "多维数据分块与搬运",
                "link": "/zh/guide/data-organization/multidimensional-layout"
              },
              {
                "text": "使用RingBuffer复用缓冲区",
                "link": "/zh/guide/data-organization/ring-buffer"
              },
              {
                "text": "动态形状与片上缓冲区",
                "link": "/zh/guide/dynamic-shape-buffers"
              }
            ],
            "link": "/zh/guide/data-organization/"
          },
          {
            "text": "缓冲区自动同步",
            "link": "/zh/guide/memory-model"
          },
          {
            "text": "AI Core SIMD编程",
            "collapsed": true,
            "items": [
              {
                "text": "抽象硬件架构",
                "link": "/zh/guide/abstract-hardware-architecture"
              },
              {
                "text": "多核并行与数据分块",
                "collapsed": true,
                "items": [
                  {
                    "text": "核间任务分配",
                    "link": "/zh/guide/tiling"
                  },
                  {
                    "text": "核内分块与存储容量",
                    "link": "/zh/guide/tiling-capacity"
                  },
                  {
                    "text": "Tiling参数计算与传递",
                    "link": "/zh/guide/tiling-parameters"
                  }
                ],
                "link": "/zh/guide/programming/model/simd/tiling/"
              },
              {
                "text": "矢量计算",
                "collapsed": true,
                "items": [
                  {
                    "text": "寄存器矢量计算编程",
                    "link": "/zh/guide/compute"
                  },
                  {
                    "text": "UB与寄存器之间的数据访问",
                    "link": "/zh/guide/vector-memory"
                  },
                  {
                    "text": "掩码与条件选择",
                    "link": "/zh/guide/vector-predication"
                  },
                  {
                    "text": "逐元素计算、归约与广播",
                    "link": "/zh/guide/vector-arithmetic"
                  },
                  {
                    "text": "数据类型转换",
                    "link": "/zh/guide/vector-conversion"
                  },
                  {
                    "text": "数据重排",
                    "link": "/zh/guide/vector-reorder"
                  },
                  {
                    "text": "矢量计算优化",
                    "link": "/zh/guide/vector-performance"
                  }
                ],
                "link": "/zh/guide/programming/model/vector/"
              },
              {
                "text": "矩阵计算",
                "collapsed": true,
                "items": [
                  {
                    "text": "Cube矩阵计算编程",
                    "link": "/zh/guide/matrix-compute"
                  },
                  {
                    "text": "片上存储与分形布局",
                    "link": "/zh/guide/matrix-memory"
                  },
                  {
                    "text": "矩阵数据搬运",
                    "link": "/zh/guide/matrix-data-movement"
                  },
                  {
                    "text": "矩阵乘加",
                    "link": "/zh/guide/matrix-multiply"
                  },
                  {
                    "text": "分块与累加",
                    "link": "/zh/guide/matrix-accumulation"
                  }
                ],
                "link": "/zh/guide/programming/model/matrix/"
              }
            ],
            "link": "/zh/guide/programming/model/simd/"
          },
          {
            "text": "AI Core SIMT编程",
            "collapsed": true,
            "items": [
              {
                "text": "概述",
                "link": "/zh/guide/simt-overview"
              },
              {
                "text": "抽象硬件架构",
                "link": "/zh/guide/simt-architecture"
              },
              {
                "text": "线程架构与核函数",
                "link": "/zh/guide/simt-programming"
              },
              {
                "text": "内存层级与数据访问",
                "link": "/zh/guide/simt-memory"
              },
              {
                "text": "线程协作与同步",
                "link": "/zh/guide/simt-cooperation"
              }
            ],
            "link": "/zh/guide/programming/model/simt/"
          },
          {
            "text": "AI CPU编程",
            "collapsed": true,
            "items": [
              {
                "text": "AI CPU编程基础",
                "link": "/zh/guide/aicpu"
              },
              {
                "text": "编译与调用",
                "link": "/zh/guide/aicpu-runtime"
              }
            ],
            "link": "/zh/guide/programming/model/aicpu/"
          }
        ],
        "link": "/zh/guide/programming/model/"
      },
      {
        "text": "编译与运行",
        "collapsed": true,
        "items": [
          {
            "text": "概述",
            "link": "/zh/guide/compilation-model"
          },
          {
            "text": "参数规格与形状",
            "link": "/zh/guide/jit-arguments"
          },
          {
            "text": "在线编译与调用",
            "link": "/zh/guide/jit-compilation"
          },
          {
            "text": "算子接口与调用",
            "link": "/zh/guide/torch-interop"
          },
          {
            "text": "离线编译与部署",
            "link": "/zh/guide/aot-packaging"
          },
          {
            "text": "编译结果复用",
            "link": "/zh/guide/compilation-cache"
          },
          {
            "text": "编译期与运行时",
            "link": "/zh/guide/type-system"
          },
          {
            "text": "编译过程",
            "link": "/zh/guide/code-generation"
          }
        ],
        "link": "/zh/guide/programming/compilation/"
      },
      {
        "text": "调试与性能优化",
        "collapsed": true,
        "items": [
          {
            "text": "调试与性能优化概述",
            "link": "/zh/guide/debugging-overview"
          },
          {
            "text": "编译与异常诊断",
            "collapsed": true,
            "link": "/zh/guide/programming/debugging/exception-diagnostics/",
            "items": [
              {
                "text": "AIC/AIV异常诊断",
                "link": "/zh/guide/aic-error-debug"
              },
              {
                "text": "异常Tensor落盘",
                "link": "/zh/guide/exception-dump"
              }
            ]
          },
          {
            "text": "功能调试",
            "collapsed": true,
            "link": "/zh/guide/programming/debugging/functional-debugging/",
            "items": [
              {
                "text": "功能调试与精度验证",
                "link": "/zh/guide/debugging"
              },
              {
                "text": "Ascend C源码归档",
                "link": "/zh/guide/ascendc-dump"
              },
              {
                "text": "输入Tensor导出",
                "link": "/zh/guide/input-tensor-dump"
              },
              {
                "text": "Tiling结果采集",
                "link": "/zh/guide/tiling-dump"
              }
            ]
          },
          {
            "text": "性能分析与调优",
            "collapsed": true,
            "link": "/zh/guide/programming/debugging/performance-tuning/",
            "items": [
              {
                "text": "性能测量与分析",
                "link": "/zh/guide/performance-measurement"
              },
              {
                "text": "硬件流水消融",
                "link": "/zh/guide/pipe-ablation"
              },
              {
                "text": "AI CPU性能分析",
                "link": "/zh/guide/aicpu-profiling"
              },
              {
                "text": "性能调优",
                "link": "/zh/guide/performance"
              }
            ]
          }
        ],
        "link": "/zh/guide/programming/debugging/"
      },
      {
        "text": "高级编程",
        "collapsed": true,
        "items": [
          {
            "text": "片上内存复用与流水",
            "link": "/zh/guide/onchip-memory"
          },
          {
            "text": "避免UB的bank冲突",
            "link": "/zh/guide/ub-bank-conflict"
          },
          {
            "text": "核间同步与数据共享",
            "link": "/zh/guide/synchronization"
          },
          {
            "text": "Cube与Vector混合计算",
            "link": "/zh/guide/cube-and-mix"
          },
          {
            "text": "SIMD与SIMT混合编程",
            "link": "/zh/guide/simd-simt-mixing"
          },
          {
            "text": "融合算子设计",
            "link": "/zh/guide/fusion-design"
          },
          {
            "text": "算子入图",
            "link": "/zh/guide/graph-integration"
          },
          {
            "text": "SuperKernel与EarlyStart",
            "link": "/zh/guide/superkernel"
          }
        ],
        "link": "/zh/guide/programming/advanced/"
      }
    ],
    "link": "/zh/guide/programming/"
  },
  {
    "text": "算子实践参考",
    "collapsed": true,
    "items": [
      {
        "text": "Attention输出投影融合算子",
        "link": "/zh/guide/attention-output-projection"
      }
    ],
    "link": "/zh/guide/practice/"
  },
  {
    "text": "技术附录",
    "collapsed": true,
    "items": [
      {
        "text": "术语表",
        "link": "/zh/guide/glossary"
      },
      {
        "text": "浮点数据类型",
        "link": "/zh/guide/data-types"
      },
      {
        "text": "环境变量参考",
        "collapsed": true,
        "items": [
          { "text": "CANNBOTDSL_NPU_ARCH", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_NPU_ARCH" },
          { "text": "CANNBOTDSL_BINARY_MODE", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_BINARY_MODE" },
          { "text": "CANNBOTDSL_DEBUG_ASC_SYNC", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_DEBUG_ASC_SYNC" },
          { "text": "CANNBOTDSL_REUSE_ASCENDC", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_REUSE_ASCENDC" },
          { "text": "CANNBOTDSL_CACHE_DIR", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_CACHE_DIR" },
          { "text": "CANNBOTDSL_CACHE_DISK_DISABLE", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_CACHE_DISK_DISABLE" },
          { "text": "CANNBOTDSL_CACHE_MEM_DISABLE", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_CACHE_MEM_DISABLE" },
          { "text": "CANNBOTDSL_CACHE_MEM_MAX", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_CACHE_MEM_MAX" },
          { "text": "CANNBOTDSL_LOG_LEVEL", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_LOG_LEVEL" },
          { "text": "CANNBOTDSL_LOG_TO_CONSOLE", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_LOG_TO_CONSOLE" },
          { "text": "CANNBOTDSL_LOG_TO_FILE", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_LOG_TO_FILE" },
          { "text": "CANNBOTDSL_LOG_FILE", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_LOG_FILE" },
          { "text": "CANNBOTDSL_AIC_ERROR_DEBUG", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_AIC_ERROR_DEBUG" },
          { "text": "CANNBOTDSL_AIC_ERROR_DEBUG_DIR", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_AIC_ERROR_DEBUG_DIR" },
          { "text": "CANNBOTDSL_DUMP_ASCENDC", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_DUMP_ASCENDC" },
          { "text": "CANNBOTDSL_DUMP_INPUTS", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_DUMP_INPUTS" },
          { "text": "CANNBOTDSL_DUMP_TILING", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_DUMP_TILING" },
          { "text": "CANNBOTDSL_DUMP_DIR", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_DUMP_DIR" },
          {
            "text": "其他环境变量",
            "link": "/zh/guide/appendix/env_vars/other/",
            "collapsed": true,
            "items": [
              { "text": "CANNBOTDSL_NATIVE_BINARY_MODE（废弃）", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_NATIVE_BINARY_MODE" },
              { "text": "CANNBOTDSL_BARALL（废弃）", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_BARALL" },
              { "text": "CANNBOTDSL_CACHE_FORMAT_TAG（废弃）", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_CACHE_FORMAT_TAG" },
              { "text": "CANNBOTDSL_BISHENG_PATH（废弃）", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_BISHENG_PATH" },
              { "text": "CANNBOTDSL_AUTO_BUFFER_SYNC（废弃）", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_AUTO_BUFFER_SYNC" },
              { "text": "CANNBOTDSL_BISHENG（废弃）", "link": "/zh/guide/appendix/env_vars/CANNBOTDSL_BISHENG" },
            ]
          },
        ],
        "link": "/zh/guide/appendix/env_vars/"
      },
      {
        "text": "错误码参考",
        "link": "/zh/guide/appendix/error_codes/",
        "collapsed": true,
        "items": [
          { "text": "算子错误码参考", "link": "/zh/guide/appendix/error_codes/operator-error-code-api" },
          { "text": "框架错误码参考", "link": "/zh/guide/appendix/error_codes/error-code-reference" },
        ]
      }
    ],
    "link": "/zh/guide/appendix/"
  }
]

const releaseVersions = readdirSync(path.resolve(projectRoot, '../zh/release-notes'))
  .filter(name => /^\d+\.\d+\.\d+\.md$/.test(name))
  .map(name => name.slice(0, -3))
  .sort((a, b) => b.localeCompare(a, 'en', { numeric: true }))


export default defineConfig({
  srcDir: '..',
  // Guide and API root READMEs are complete repository indexes, separate from the site landing pages.
  srcExclude: ['README.md', 'README_en.md', 'zh/README.md', 'en/README.md', 'zh/api/README.md', 'zh/guide/README.md'],
  lang: 'zh-CN',
  title: 'CANNBot-DSL',
  description: '使用 CANNBot-DSL 在昇腾 NPU 上开发算子。查阅编程指南、API 和算子样例。',
  appearance: 'dark',
  base: process.env.DOCS_BASE || '/',
  rewrites: rewriteReadmes,
  cleanUrls: false,
  transformPageData(pageData) {
    const page = pageData.filePath.replace(/\/README\.md$/, '/index.md')
    if (page.startsWith('zh/guide/') || apiDirectoryPages.has(page)) {
      pageData.frontmatter.pageClass = [pageData.frontmatter.pageClass, 'guide-page'].filter(Boolean).join(' ')
    }
    if (pageData.filePath === 'zh/guide/overview.md') {
      pageData.frontmatter.aside = false
    }
    if (/^(?:zh|en)\/release-notes\.md$/.test(pageData.filePath)) {
      Object.assign(pageData.frontmatter, { pageClass: 'release-index-page', outline: false })
    }
    const releasePage = /^(zh|en)\/release-notes\/(\d+\.\d+\.\d+)\.md$/.exec(pageData.filePath)
    const index = releasePage ? releaseVersions.indexOf(releasePage[2]) : -1
    if (releasePage && index >= 0) {
      const [, lang] = releasePage
      const releasePath = `/${lang}/release-notes`
      const versionLink = (value: string) => ({ text: `CANNBot-DSL ${value}`, link: `${releasePath}/${value}` })
      Object.assign(pageData.frontmatter, {
        pageClass: 'release-detail-page',
        prev: index === 0 ? { text: lang === 'en' ? 'All versions' : '全部版本', link: releasePath } : versionLink(releaseVersions[index - 1]),
        next: index === releaseVersions.length - 1 ? false : versionLink(releaseVersions[index + 1]),
      })
    }
  },
  // Repository samples and contribution guides live outside the VitePress source tree.
  ignoreDeadLinks: [/CONTRIBUTION_DOC_en/],
  lastUpdated: true,
  markdown: {
    math: true,
    config(md) {
      md.core.ruler.push('guide_learning_path', (state) => {
        const sourceFile = state.env.realPath || state.env.path
        if (!sourceFile || !sourceFile.replace(/\\/g, '/').endsWith('zh/guide/overview.md')) return
        const stages = state.tokens.flatMap((token, index) =>
          token.type === 'heading_open' && token.tag === 'h3' && token.level === 0 ? [index] : []
        )
        if (!stages.length) return

        const wrap = (content: string) => {
          const token = new state.Token('html_block', '', 0)
          token.content = content
          return token
        }
        state.tokens.push(wrap('</section></div>'))
        for (const index of stages.slice(1).reverse()) {
          state.tokens.splice(index, 0, wrap('</section><section>'))
        }
        state.tokens.splice(stages[0], 0, wrap('<div class="learning-path"><section>'))
      })

      const renderLink = md.renderer.rules.link_open!
      md.renderer.rules.link_open = (tokens, index, options, env, renderer) => {
        const sourceFile = env.realPath || env.path
        if (!sourceFile) return renderLink(tokens, index, options, env, renderer)
        const source = path.relative(path.resolve(projectRoot, '..'), sourceFile).replace(/\\/g, '/')
        const href = tokens[index].attrGet('href')
        // Homepage templates move to different routes; resolve their links from the source file first.
        if ((source === 'project/home.md' || source === 'project/home-en.md') && href?.startsWith('.')) {
          const [, file, suffix = ''] = href.match(/^([^?#]+)([?#].*)?$/)!
          const target = path.relative(path.resolve(projectRoot, '..'), path.resolve(path.dirname(sourceFile), file))
            .replace(/\\/g, '/')
          tokens[index].attrSet('href', `/${rewriteReadmes(target)}${suffix}`)
        }
        // Resolve moved guide pages and directory READMEs before VitePress adds the .html suffix.
        if (href?.startsWith('.') && /\.md(?:[?#]|$)/.test(href)) {
          const [, file, suffix = ''] = href.match(/^([^?#]+)([?#].*)?$/)!
          const target = path.relative(path.resolve(projectRoot, '..'), path.resolve(path.dirname(sourceFile), decodeURI(file)))
            .replace(/\\/g, '/')
          if (!target.startsWith('../') && (source.startsWith('zh/guide/') || target.startsWith('zh/guide/') || target.endsWith('/README.md'))) {
            tokens[index].attrSet('href', `/${rewriteReadmes(target)}${suffix}`)
          }
        }
        // Keep repository example and test links source-relative in Markdown.
        if (href?.startsWith('.') && (
          source.startsWith('zh/guide/') || source.startsWith('samples/') ||
          source.startsWith('zh/build/') || source.startsWith('en/build/')
        )) {
          const [, file, suffix = ''] = href.match(/^([^?#]+)([?#].*)?$/)!
          const targetFile = path.resolve(path.dirname(sourceFile), file)
          const target = path.relative(path.resolve(projectRoot, '../..'), targetFile).replace(/\\/g, '/')
          const isRepositoryTest = target.startsWith('test/') && existsSync(targetFile)
          if (target.startsWith('samples/') || target.startsWith('packaging/') || isRepositoryTest) {
            tokens[index].attrSet('href', `https://gitcode.com/cann/cannbot-dsl/blob/master/${encodeURI(target)}${suffix}`)
          }
        }
        return renderLink(tokens, index, options, env, renderer)
      }
    }
  },
  vite: {
    publicDir: path.join(projectRoot, 'public'),
    resolve: {
      alias: [
        { find: 'vue/server-renderer', replacement: path.join(projectRoot, 'node_modules/@vue/server-renderer') },
        { find: 'vue', replacement: path.join(projectRoot, 'node_modules/vue') }
      ]
    }
  },
  head: [
    ['meta', { name: 'theme-color', content: '#2f5bea' }],
    ['link', { rel: 'icon', href: '/logo.svg', type: 'image/svg+xml' }]
  ],
  themeConfig: {
    logo: '/logo.svg',
    siteTitle: 'CANNBot-DSL',
    nav: [
      { text: '首页', link: '/' },
      { text: '环境准备', link: '/zh/guide/environment' },
      { text: 'CANNBot-DSL算子开发', link: '/zh/guide/', activeMatch: '^/zh/guide/(?!environment(?:[.]html)?$)' },
      { text: '样例', link: 'https://gitcode.com/cann/cannbot-dsl/blob/master/samples/README.md' },
      { text: 'API', link: '/zh/api/', activeMatch: '^/zh/api/' },
      { text: '语言 / Language', items: [
        { text: '简体中文', link: '/' },
        { text: 'English', link: '/en/' }
      ] }
    ],
    sidebar: {
      '/zh/guide/': guideSidebar,
      '/zh/api/': apiSidebar,
    },
    search: {
      provider: 'local',
      options: {
        translations: {
          button: { buttonText: '搜索文档', buttonAriaLabel: '搜索文档' },
          modal: {
            noResultsText: '没有找到相关内容',
            resetButtonTitle: '清空搜索',
            footer: { selectText: '选择', navigateText: '切换', closeText: '关闭' }
          }
        }
      }
    },
    outline: { label: '本页目录', level: [2, 3] },
    docFooter: { prev: '上一页', next: '下一页' },
    sidebarMenuLabel: '目录',
    returnToTopLabel: '返回顶部',
    darkModeSwitchLabel: '切换主题',
    lightModeSwitchTitle: '切换到浅色模式',
    darkModeSwitchTitle: '切换到深色模式',
    socialLinks: [
      { icon: { svg: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" d="m8 6-6 6 6 6m8-12 6 6-6 6m-2-15-4 18"/></svg>' }, link: 'https://gitcode.com/cann/cannbot-dsl', ariaLabel: 'GitCode 源码仓库' }
    ],
    footer: {
      message: `CANNBot-DSL 开源项目文档 · ${docsVersion}`,
      copyright: '<a href="https://gitcode.com/cann/cannbot-dsl/blob/master/LICENSE">CANN Open Software License Agreement Version 2.0</a>'
    }
  },
  sitemap: {
    hostname: 'https://cannbot-dsl.gitcode.com'
  }
})
