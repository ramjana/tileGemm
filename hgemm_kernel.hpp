#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <random>
#include <iostream>
#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <numeric>

#define ASSERT_ON_FAIL

#ifndef ABS
#define ABS(x) ((x)>0?(x):-1*(x))
#endif

#ifndef MIN
#define MIN(x, y) ((x) > (y) ? (y) : (x))
#endif

#ifndef MAX
#define MAX(x, y) ((x) > (y) ? (x) : (y))
#endif

#define USE_C_ARRAY 1

#include "gemm_primitives.hpp"
#include "gemm_pipelines.hpp"

template<index_t M01_ = 8>
struct tile_scheduler{
    template<index_t M_PER_BLOCK, index_t N_PER_BLOCK>
    DEVICE_HOST constexpr auto operator()(index_t m, index_t n, number<M_PER_BLOCK>, number<N_PER_BLOCK>)
    {
        index_t m0 = (m + M_PER_BLOCK - 1) / M_PER_BLOCK;
        index_t n0 = (n + N_PER_BLOCK - 1) / N_PER_BLOCK;

        index_t idx_n0 = blockIdx.x % n0;
        index_t idx_m0 = blockIdx.x / n0;

        const auto m01_adapt = (idx_m0 < m0 - m0 % M01_) ? M01_ : m0 % M01_;

        index_t idx_m00          = idx_m0 / M01_;
        index_t idx_m01          = idx_m0 % M01_;
        index_t idx_n0_m01_local = idx_n0 + idx_m01 * n0;

        index_t i_m = (idx_n0_m01_local % m01_adapt + idx_m00 * M01_) * M_PER_BLOCK;
        index_t i_n = (idx_n0_m01_local / m01_adapt) * N_PER_BLOCK;

        return make_tuple(i_m, i_n);
    }
};

template<typename ADATA_TYPE_,typename BDATA_TYPE_,typename CDATA_TYPE_, typename BLOCK_TILE_, typename BLOCK_WAVES_, typename MFMA_TILE_>
struct epilogue_iterator {
    static constexpr index_t M_PER_BLOCK = BLOCK_TILE_::template get<0>();
    static constexpr index_t N_PER_BLOCK = BLOCK_TILE_::template get<1>();
    static constexpr index_t K_PER_BLOCK = BLOCK_TILE_::template get<2>();

    static constexpr index_t BLOCK_M_WAVES = BLOCK_WAVES_::template get<0>();
    static constexpr index_t BLOCK_N_WAVES = BLOCK_WAVES_::template get<1>();
    static constexpr index_t BLOCK_K_WAVES = BLOCK_WAVES_::template get<2>();

    static constexpr index_t M_PER_WAVE = MFMA_TILE_::template get<0>();
    static constexpr index_t N_PER_WAVE = MFMA_TILE_::template get<1>();
    static constexpr index_t K_PER_WAVE = MFMA_TILE_::template get<2>();

    static constexpr index_t WAVE_M_REPEAT = M_PER_BLOCK / (BLOCK_M_WAVES * M_PER_WAVE);
    static constexpr index_t WAVE_N_REPEAT = N_PER_BLOCK / (BLOCK_N_WAVES * N_PER_WAVE);
    static constexpr index_t WAVE_K_REPEAT = K_PER_BLOCK / (BLOCK_K_WAVES * K_PER_WAVE);

    static constexpr index_t BLOCK_SIZE = BLOCK_M_WAVES * BLOCK_N_WAVES * BLOCK_K_WAVES * 64;

    using a_type = remove_cvref_t<ADATA_TYPE_>;
    using b_type = remove_cvref_t<BDATA_TYPE_>;
    using c_type = remove_cvref_t<CDATA_TYPE_>;
    using acc_type = float;

    using mfma_inst = typename mfma_sel<a_type, b_type, acc_type, M_PER_WAVE, N_PER_WAVE, K_PER_WAVE>::type;

    struct args {}; // empty args

    DEVICE index_t sst_v_offset()
    {
        // store per repeat
        index_t lane_id = threadIdx.x % 64;
        index_t wave_id = threadIdx.x / 64;
        index_t i_m = lane_id % mfma_inst::m + (wave_id / BLOCK_N_WAVES) * M_PER_WAVE;
        index_t i_n = lane_id / mfma_inst::m * mfma_inst::c_per_group + (wave_id % BLOCK_N_WAVES) * N_PER_WAVE;
        return (i_m * (mfma_inst::c_per_group/*padding*/ + BLOCK_N_WAVES * N_PER_WAVE) + i_n) * sizeof(c_type);
    }
    DEVICE constexpr epilogue_iterator(c_type * ptr_, index_t m_dim_, index_t n_dim_, index_t stride_, char * smem_)
    {
        ptr = ptr_;
        m_dim = m_dim_;
        n_dim = n_dim_;
        stride = stride_;
        smem = smem_;
        col_id = threadIdx.x % (BLOCK_N_WAVES * N_PER_WAVE / mfma_inst::c_per_group) * mfma_inst::c_per_group;
        row_id = threadIdx.x / (BLOCK_N_WAVES * N_PER_WAVE / mfma_inst::c_per_group);
        gst_v_offset_base = (row_id * stride_ + col_id) * sizeof(c_type);
        sst_v_offset_base = sst_v_offset();
        sld_v_offset_base = (row_id * (mfma_inst::c_per_group/*padding*/ + BLOCK_N_WAVES * N_PER_WAVE) + col_id) * sizeof(c_type);
    }

    template<typename ACC_VECTOR>
    DEVICE constexpr void operator()(const ACC_VECTOR& acc_buf)
    {
        using acc_group_t = typename vector_type<acc_type, mfma_inst::c_per_group>::type;
        using c_group_t = typename vector_type<c_type, mfma_inst::c_per_group>::type;
        using shfl_sst_inst_type = ds_write<mfma_inst::c_per_group * 4 / sizeof(c_type)>;
        using shfl_sld_inst_type = ds_read<mfma_inst::c_per_group * 4 / sizeof(c_type)>;
        constexpr index_t rows_per_sld_gst = BLOCK_SIZE / (BLOCK_N_WAVES * N_PER_WAVE / mfma_inst::c_per_group);
        constexpr index_t stride_per_sld =  rows_per_sld_gst *
                                                (mfma_inst::c_per_group/*padding*/ + BLOCK_N_WAVES * N_PER_WAVE) * sizeof(c_type);

        constexpr_for<0, WAVE_M_REPEAT, 1>{}([&](auto i_m){
            constexpr_for<0, WAVE_N_REPEAT, 1>{}([&](auto i_n){
                wave_barrier();
                // store to smem
                constexpr_for<0, mfma_inst::groups, 1>{}([&](auto i_g){
                    constexpr auto v_idx = number<(i_m * WAVE_N_REPEAT + i_n) * mfma_inst::groups + i_g>{};
                    auto tmp = vector_cast<c_type>(vector_type<acc_type, mfma_inst::c_per_group>{acc_buf.template to_varray<acc_group_t>()[v_idx]});
                    shfl_sst_inst_type{}(smem, tmp, sst_v_offset_base, i_g * mfma_inst::rows_per_group * sizeof(c_type) );
                });
                local_fence(0);
                wave_barrier();
                // load from smem
                vector_type<c_type, mfma_inst::c_per_group * mfma_inst::groups> gst_buf;
                constexpr_for<0, mfma_inst::groups, 1>{}([&](auto i_g){
                    shfl_sld_inst_type{}(smem, gst_buf.template to_varray<c_group_t>()[i_g], sld_v_offset_base, i_g * stride_per_sld );
                });
                constexpr_for<0, mfma_inst::groups, 1>{}([&](auto i_g){
                    local_fence(mfma_inst::groups - i_g - 1);
                    index_t flag = ((i_m * BLOCK_M_WAVES * M_PER_WAVE + i_g * rows_per_sld_gst + row_id) < m_dim) && 
                                    ((i_n * BLOCK_N_WAVES * N_PER_WAVE + col_id) < n_dim);
                    BufferStore<sizeof(c_group_t)>{}(gst_buf.template to_varray<c_group_t>()[i_g],
                            make_buffer_resource(ptr),
                            gst_v_offset_base, /*v*/
                            ((i_m * BLOCK_M_WAVES * M_PER_WAVE + i_g * rows_per_sld_gst) * stride + i_n * BLOCK_N_WAVES * N_PER_WAVE) * sizeof(c_type), /*s*/
                            0/*i*/, flag);
                });
            });
        });
        global_fence(0);
    }

    c_type * ptr;
    index_t m_dim;
    index_t n_dim;
    index_t stride;
    char * smem;

    index_t col_id;
    index_t row_id;

    index_t gst_v_offset_base;
    index_t sst_v_offset_base;
    index_t sld_v_offset_base;
};

template<typename ADATA_TYPE_, typename BDATA_TYPE_,
	 typename CDATA_TYPE_, typename BLOCK_TILE_,
	 typename BLOCK_WAVES_, typename MFMA_TILE_,
	 typename GLD_BITWIDTH_t_, typename GST_BITWIDTH_t_,
	 typename LST_BITWIDTH_t_, typename LLD_BITWIDTH_t_, 
	 typename PREFETCH_,
	 typename TILE_SCHEDULER_,
	 typename PADDING_,
         typename EPILOGUE_>
struct gemm_kernel
{   // only support rcr layout
    static constexpr index_t M_PER_BLOCK = BLOCK_TILE_::template get<0>();
    static constexpr index_t N_PER_BLOCK = BLOCK_TILE_::template get<1>();
    static constexpr index_t K_PER_BLOCK = BLOCK_TILE_::template get<2>();

    static constexpr index_t BLOCK_M_WAVES = BLOCK_WAVES_::template get<0>();
    static constexpr index_t BLOCK_N_WAVES = BLOCK_WAVES_::template get<1>();
    static constexpr index_t BLOCK_K_WAVES = BLOCK_WAVES_::template get<2>();

    static constexpr index_t M_PER_WAVE = MFMA_TILE_::template get<0>();
    static constexpr index_t N_PER_WAVE = MFMA_TILE_::template get<1>();
    static constexpr index_t K_PER_WAVE = MFMA_TILE_::template get<2>();

    static constexpr index_t WAVE_M_REPEAT = M_PER_BLOCK / (BLOCK_M_WAVES * M_PER_WAVE);
    static constexpr index_t WAVE_N_REPEAT = N_PER_BLOCK / (BLOCK_N_WAVES * N_PER_WAVE);
    static constexpr index_t WAVE_K_REPEAT = K_PER_BLOCK / (BLOCK_K_WAVES * K_PER_WAVE);

    static constexpr index_t BLOCK_SIZE = BLOCK_M_WAVES * BLOCK_N_WAVES * BLOCK_K_WAVES * 64;


    static constexpr index_t MAX_THREADS = BLOCK_SIZE;
    static constexpr index_t MIN_BLOCKS = 1;    // TODO: need change this

    // single gld issue is one alignment vectors
    static constexpr index_t GLD_BITWIDTH_A = GLD_BITWIDTH_t_::template get<0>();
    static constexpr index_t GLD_BITWIDTH_B=  GLD_BITWIDTH_t_::template get<1>();
    static constexpr index_t GST_BITWIDTH_A = GST_BITWIDTH_t_::template get<0>();
    static constexpr index_t GST_BITWIDTH_B=  GST_BITWIDTH_t_::template get<1>();
    static constexpr index_t LST_ALIGNMENT_A = LST_BITWIDTH_t_::template get<0>();
    static constexpr index_t LST_ALIGNMENT_B = LST_BITWIDTH_t_::template get<1>();
    static constexpr index_t LLD_ALIGNMENT_A = LLD_BITWIDTH_t_::template get<0>();
    static constexpr index_t LLD_ALIGNMENT_B = LLD_BITWIDTH_t_::template get<1>();
    static constexpr index_t ALIGNMENT_A = (GLD_BITWIDTH_A / 8) / (sizeof(ADATA_TYPE_));
    static constexpr index_t ALIGNMENT_B = (GLD_BITWIDTH_B / 8) / (sizeof(BDATA_TYPE_));
    static constexpr index_t ALIGNMENT_C = (GST_BITWIDTH_B / 8) / (sizeof(CDATA_TYPE_));
    static constexpr index_t NUM_LR_PREFETCH = PREFETCH_::template get<1>();
    static constexpr index_t NUM_GR_PREFETCH = PREFETCH_::template get<0>();
    static constexpr index_t PADDING = (PADDING_{} == true) ? ((LLD_ALIGNMENT_A/8) / sizeof(ADATA_TYPE_)) : 1;
    static_assert(PADDING_{}==bool_const<true>{});

    using TILE_SCHEDULER = remove_cvref_t<TILE_SCHEDULER_>;
    using EPILOGUE = remove_cvref_t<EPILOGUE_>;

    using a_type = remove_cvref_t<ADATA_TYPE_>;
    using b_type = remove_cvref_t<BDATA_TYPE_>;
    using c_type = remove_cvref_t<CDATA_TYPE_>;
    using acc_type = float;

    using mfma_inst = typename mfma_sel<a_type, b_type, acc_type, M_PER_WAVE, N_PER_WAVE, K_PER_WAVE>::type;
    static constexpr index_t MFMAM_SHIFT_FACTOR_ = mfma_sel<a_type, b_type, acc_type, M_PER_WAVE, N_PER_WAVE, K_PER_WAVE>::MFMAM_SHIFT_FACTOR;

    static constexpr index_t coalesced_dim_lanes_a =  GLD_BITWIDTH_t_::template get<2>();
    static constexpr index_t coalesced_dim_lanes_b =  GLD_BITWIDTH_t_::template get<2>();
    static constexpr index_t KPACK_A = mfma_inst::num_elements_a;
    static constexpr index_t KPACK_B = mfma_inst::num_elements_b;


    using sst_iter_a_type = smem_store<a_type, BLOCK_SIZE, M_PER_BLOCK, K_PER_BLOCK, PADDING, LST_ALIGNMENT_A,coalesced_dim_lanes_a>;
    using sst_iter_b_type = smem_store<b_type, BLOCK_SIZE, N_PER_BLOCK, K_PER_BLOCK, PADDING, LST_ALIGNMENT_B,coalesced_dim_lanes_b>;


    using sld_iter_a_type = smem_load<a_type, BLOCK_SIZE, M_PER_BLOCK/BLOCK_M_WAVES, K_PER_BLOCK, BLOCK_M_WAVES, mfma_inst::m, mfma_inst::k, MFMAM_SHIFT_FACTOR_, PADDING, LLD_ALIGNMENT_A, NUM_LR_PREFETCH>;  
    using sld_iter_b_type = smem_load<b_type, BLOCK_SIZE, N_PER_BLOCK/BLOCK_N_WAVES, K_PER_BLOCK, BLOCK_M_WAVES, mfma_inst::n, mfma_inst::k, MFMAM_SHIFT_FACTOR_, PADDING, LLD_ALIGNMENT_B, NUM_LR_PREFETCH>;  

    using gld_iter_a_type = glmem<a_type, BLOCK_SIZE, M_PER_BLOCK, K_PER_BLOCK,BLOCK_M_WAVES,BLOCK_N_WAVES,GLD_BITWIDTH_A,coalesced_dim_lanes_a>;
    using gld_iter_b_type = glmem<b_type, BLOCK_SIZE, N_PER_BLOCK, K_PER_BLOCK,BLOCK_M_WAVES,BLOCK_N_WAVES,GLD_BITWIDTH_B,coalesced_dim_lanes_b>;

    using gld_a_t = gld_iter_a_type;
    using gld_b_t = gld_iter_b_type;
    
    using gemm_pipeline_type = gemm_pipeline_experimental<WAVE_M_REPEAT, WAVE_N_REPEAT, WAVE_K_REPEAT, K_PER_BLOCK,mfma_inst,sld_iter_a_type, sld_iter_b_type, sst_iter_a_type, sst_iter_b_type, gld_iter_a_type,gld_iter_b_type,NUM_LR_PREFETCH, NUM_GR_PREFETCH,LLD_ALIGNMENT_A,LST_ALIGNMENT_A>;
	         
    using gemm_pipeline_t = gemm_pipeline_type;

    // NOTE: use multi inheritance to pass karg to any fused operators.
    // If fused operator has zero bytes, this technique will take no extra space
    struct args : public EPILOGUE::args
    {
        void * ptr_a;
        void * ptr_b;
        void * ptr_c;
        index_t m;
        index_t n;
        index_t k;
        index_t lda_m;    // in unit of pixel
        index_t lda_k;    // in unit of pixel
        index_t ldb_n;
        index_t ldb_k;
        index_t ldc_m;
        index_t ldc_n;
	index_t tensor2dSizeA;
	index_t tensor2dSizeB;
    };
    static args make_karg(void * ptr_a,
        void * ptr_b,
        void * ptr_c,
        index_t m,
        index_t n,
        index_t k,
        index_t lda_m,    // in unit of pixel
        index_t lda_k,    // in unit of pixel
        index_t ldb_n,
        index_t ldb_k,
        index_t ldc_m,
	index_t ldc_n,
	index_t tensor2dSizeA,
	index_t tensor2dSizeB)
    {
        return args{{}, ptr_a, ptr_b, ptr_c, m, n, k, lda_m,lda_k, ldb_n, ldb_k, ldc_m, ldc_n, tensor2dSizeA,tensor2dSizeB};
    }

    static bool is_applicable(args karg)
    {
        if((karg.k % ALIGNMENT_A != 0) || (karg.k % ALIGNMENT_B != 0) || (karg.n % ALIGNMENT_C != 0))
            return false;
        return gemm_pipeline_t::is_applicable(karg);
    }

    DEVICE_HOST static constexpr auto smem_size_a()
    {
        constexpr auto s = (K_PER_BLOCK / KPACK_A) * (KPACK_A/*padding*/ + M_PER_BLOCK * KPACK_A);
        return s * sizeof(a_type);
    }

    DEVICE_HOST static constexpr auto smem_size_b()
    {
        constexpr auto s = (K_PER_BLOCK / KPACK_B) * (KPACK_B/*padding*/ + N_PER_BLOCK * KPACK_B);
        return s * sizeof(b_type);
    }

    DEVICE_HOST static constexpr auto smem_size()
    {
	constexpr index_t ss_a = smem_size_a();
	constexpr index_t ss_b = smem_size_b();
        return MAX(ss_a + ss_b, smem_size_shuffle());
    }

    DEVICE_HOST static constexpr auto smem_size_shuffle()
    {
        using shfl_type = typename vector_type<c_type, mfma_inst::c_per_group>::type;
        return BLOCK_M_WAVES * M_PER_WAVE * (BLOCK_N_WAVES * N_PER_WAVE * sizeof(c_type) + sizeof(shfl_type));
    }

    DEVICE_HOST static constexpr auto block_dims()
    {
        return dim3(BLOCK_SIZE);
    }

    DEVICE_HOST static constexpr auto grid_dims(const args & karg)
    {
        auto grids = ((karg.m + M_PER_BLOCK - 1) / M_PER_BLOCK) * ((karg.n + N_PER_BLOCK - 1) / N_PER_BLOCK);
        return dim3(grids);
    }

    DEVICE auto operator()(const args & karg, char * smem){
        auto block_dist = TILE_SCHEDULER{}(karg.m, karg.n, number<M_PER_BLOCK>{}, number<N_PER_BLOCK>{});
        index_t block_i_m = block_dist.template get<0>();
        index_t block_i_n = block_dist.template get<1>();

        a_type * ptr_a = reinterpret_cast<a_type*>(karg.ptr_a) + block_i_m * karg.lda_m;
        b_type * ptr_b = reinterpret_cast<b_type*>(karg.ptr_b) + block_i_n * karg.ldb_n;
        c_type * ptr_c = reinterpret_cast<c_type*>(karg.ptr_c) + block_i_m * karg.ldc_m + block_i_n;

        auto k_iters = (karg.k + K_PER_BLOCK - 1) / K_PER_BLOCK;
        auto gld_a = gld_a_t{ptr_a, karg.lda_m, block_i_m,karg.tensor2dSizeA,0,0};
        auto gld_b = gld_b_t{ptr_b, karg.ldb_n, block_i_n,karg.tensor2dSizeB,0,0};

        vector_type<acc_type, WAVE_M_REPEAT * WAVE_N_REPEAT * mfma_inst::num_elements_c> acc_buf;

        index_t lds_offset = [&](){return smem_size_a();}();

        auto gemm = gemm_pipeline_t{smem, lds_offset, gld_a, gld_b};
        gemm(acc_buf, k_iters);
        auto epilogue = EPILOGUE{ptr_c, karg.m - block_i_m, karg.n - block_i_n, karg.ldc_m, smem};
        // write out
        sched_barrier();  // in case mfma dest has raw harzard
        epilogue(acc_buf);
    }
};
