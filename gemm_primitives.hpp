#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdlib.h>
#include <math.h>
#include <stdio.h>

//GEMM primitives for data movement, transformations, packing... address calculations
//
//
//

#include "primitives.hpp"

template<typename T, index_t BLOCKSIZE, index_t MTILE, index_t KTILE, index_t WAVE_M, index_t WAVE_N, typename mem_layout=layout::row, index_t bitvec_width=128> 
struct glmem {

	using packed = typename packing<T>::packed;
	using unpacked = typename packing<T>::unpacked;

	using dtype = T;

	//parameters for tile load
	static constexpr index_t  numRows = MTILE;
        static constexpr index_t  numCols = KTILE;
	static_assert((KTILE & (KTILE-1)) == 0);
    
        static constexpr index_t numWaves = BLOCKSIZE / AMD::WAVESIZE; 	
	//static constexpr index_t coalesced_dim_lanes =  (mem_layout == layout::row) ? (KTILE / (bitvec_width / sizeof(T))) : (MTILE / (bitvec_width / sizeof(T)));
	static constexpr index_t coalesced_dim_lanes =  KTILE / (bitvec_width / sizeof(T));
	//static constexpr index_t log2_coalesced = std::log2(coalesced_dim_lanes);
	static constexpr index_t strided_dim_per_load = AMD::WAVESIZE / coalesced_dim_lanes;
	static constexpr index_t total_elements  = numRows * numCols;
	static constexpr index_t rowHeight = total_elements / (strided_dim_per_load * coalesced_dim_lanes * (bitvec_width/sizeof(T)) * numWaves);
	static constexpr index_t num_registers = rowHeight * (bitvec_width/(8*4));

	using memtile_type = memtile<dtype,strided_dim_per_load,KTILE,bitvec_width/(8*sizeof(T))>;

	using load_inst = BufferLoad<bitvec_width/(8*sizeof(T))>;

	memtile_type data[rowHeight];
	dtype *raw_ptr;
	index_t soffset_buf[rowHeight]; //sgprs for buffer_load
	index_t voffset_reg;
	index_t s_stride;
	dwordx4_t  res;
	index_t  cache_swizzle;
	index_t  buffer_swizzle;
	index_t  buffer_size;
	index_t r_hdim;
	index_t r_pdim;
	index_t wave_id;

	DEVICE constexpr glmem(T * ptr, index_t stride_n, index_t buf_size, index_t buffer_swizzle, index_t cache_swizzle)
	{

	     index_t log2_coalesced = log2(coalesced_dim_lanes);
	     raw_ptr = ptr;
	     r_hdim  = threadIdx.x & ((KTILE/(bitvec_width/sizeof(T)))-1);
	     r_pdim  = (threadIdx.x & (AMD::WAVESIZE-1)) >> log2_coalesced; 
	     wave_id = AMD::waveid() * strided_dim_per_load;
	     s_stride = stride_n;
	     res = make_buffer_resource(ptr, buffer_size,/*stride*/0,cache_swizzle,buffer_swizzle);
	}

	DEVICE constexpr auto voffset()
	{
             return ( ((wave_id + r_pdim)*s_stride + r_hdim) * sizeof(dtype));	
	} 

	DEVICE constexpr auto soffset(index_t s_idx)
	{
	     return (s_idx*(numWaves*strided_dim_per_load) * sizeof(dtype));
	}

	DEVICE constexpr void soffset_update()
	{
	     constexpr_for<0, rowHeight, 1>{}([&](auto i_issue){
		  soffset_buf[i_issue] = soffset(i_issue) * s_stride;
	     });
        }

	DEVICE constexpr auto tile_address_code()
	{
	    voffset_reg = voffset();
	    soffset_update();
	}

	DEVICE constexpr auto ptr_inc(index_t inc_cnt)
	{
	    //increment base address by inc_cnt (base_address is 
	    res[0] = res[0] + inc_cnt;
	    //FIXME:keep track of shadow limit and check we are out of bound
	}

	DEVICE constexpr auto load(index_t issue_cnt)
	{
	    load_inst{}(data[issue_cnt],res,voffset_reg,soffset_buf[issue_cnt],0,0);
	}
	DEVICE constexpr auto prefetch()
	{
	    constexpr_for<0,rowHeight,1>{}([&](auto issue_idx){
	        load(issue_idx);
	    });	
	}

	DEVICE memtile_type get(index_t rowId) {
		return data[rowId];
	}
};

template<typename dtype, index_t BLOCKSIZE, index_t WAVE_M,index_t MNTILE, index_t KTILE, index_t BASEADDR_, index_t MFMA_M, index_t MFMA_K, index_t prefetch_cnt, index_t padding, index_t NUM_BANKS, index_t BANK_WIDTH, typename mem_layout=layout::row, index_t bitvec_width=64>
struct smem{

	using packed = typename packing<dtype>::packed;
	using unpacked = typename packing<dtype>::unpacked;

	static constexpr int WaveTileM = MNTILE / (WAVE_M);

	static constexpr int MFMAM_MASK = MFMA_M -1;
	static constexpr int coalesced_dim_lanes = NUM_BANKS * BANK_WIDTH;
	static constexpr int log2coalesced_dim_lanes = std::log2(NUM_BANKS * BANK_WIDTH);
	static constexpr int log2_bitvecwidth = std::log2(bitvec_width/8);

	//static constexpr index_t coalesced_dim_lanes =  (mem_layout == layout::row) ? (KTILE / (bitvec_width/sizeof(T))) : (MNTILE / (bitvec_width/sizeof(T)));
	static constexpr index_t strided_dim_per_load = AMD::WAVESIZE / coalesced_dim_lanes;
	static constexpr int elements_per_inst = MFMA_M*MFMA_K;
	static constexpr index_t  numRows = MNTILE;
        static constexpr index_t  numCols = KTILE;
	static constexpr int rowHeight = WaveTileM / WAVE_M;
	static constexpr int colWidth  = prefetch_cnt * (bitvec_width/8/(2*MFMA_K));
	static constexpr int padding_shift_val = (bitvec_width == 128) ? 4 : (bitvec_width == 64) ? 3 : 2;

	static constexpr int num_registers_per_inst = elements_per_inst/(AMD::WAVESIZE * (4/sizeof(dtype))); 
	static constexpr int num_registers = num_registers_per_inst * colWidth * rowHeight;
	static constexpr index_t total_elements  = numRows * numCols;
	static constexpr index_t numWaves = BLOCKSIZE / (AMD::WAVESIZE); 
	static constexpr index_t num_writes = total_elements / (strided_dim_per_load * coalesced_dim_lanes * (bitvec_width/sizeof(dtype)) * numWaves);

	DEVICE constexpr smem(void * smem_, index_t base_addr) : smemPtr(smem_), baseAddr(base_addr) {
	    //static constexpr index_t MFMAK_SHIFT_VAL = std::log2(MFMA_M);
	    //static constexpr index_t BPE_SHIFT_VAL = std::log2(sizeof(dtype));
	}

	void *smemPtr;
	index_t voffset_r;
	index_t voffset_w;
	index_t baseAddr;
         	
	//gld_vecwidth global load bit vec width
	//ds_write vec width might be different than
	DEVICE constexpr auto write_voffset(const index_t gld_vecwidth, index_t stride_n)
	{

          /// write out 128 bytes sequentially using write_vecwidth
	  index_t coalesced_dim_lanes = threadIdx.x & ((AMD::WAVESIZE-1));
	          coalesced_dim_lanes = coalesced_dim_lanes >> log2_bitvecwidth;
          index_t padded_offset = coalesced_dim_lanes << log2coalesced_dim_lanes;
	          padded_offset = padded_offset << padding_shift_val;
		  coalesced_dim_lanes = coalesced_dim_lanes + padded_offset;
	  return coalesced_dim_lanes;
	}

	DEVICE constexpr auto LocalWriteAddr(const index_t sld_vecwidth, index_t stride_n) {}
};
template<typename dtype_, index_t BLOCK_SIZE_, index_t S_PER_BLOCK_, index_t BLOCK_S_WAVES_, index_t S_PER_WAVE_,
                    index_t R_PER_BLOCK_, index_t BLOCK_R_WAVES_, index_t R_PER_WAVE_, index_t ALIGNMENT_, typename mfma_inst_, typename TRAITS_>
struct gld_iterator_s_r_direct_to_reg {
    // TODO: use a to compute size.
    // TODO: currently only support vector load size equal to mfma num_elements_a/b. Actually it's easy to change to vector size not equal to mfma...
    using mfma_inst = mfma_inst_;
    static_assert(ALIGNMENT_ == mfma_inst::num_elements_a);
    static constexpr index_t n_issue = S_PER_BLOCK_ * R_PER_BLOCK_ / BLOCK_SIZE_ / ALIGNMENT_;   // for single prefetch
    static constexpr index_t issues_r = R_PER_BLOCK_ / mfma_inst::k;
    static constexpr index_t issues_s = S_PER_BLOCK_ / (BLOCK_S_WAVES_ * S_PER_WAVE_);
    static constexpr index_t i_stride_s = BLOCK_S_WAVES_ * S_PER_WAVE_;
    static constexpr index_t i_stride_r = mfma_inst::k;
    static_assert(n_issue == issues_r * issues_s);
    static constexpr index_t N_PREFETCH = TRAITS_::N_PREFETCH;
    static constexpr index_t n_bufs = n_issue * N_PREFETCH;
    static constexpr bool USE_GLD_IF = TRAITS_::USE_GLD_IF;

    template<bool> struct gld_inst_selector;
    template<> struct gld_inst_selector<true> { using type = BufferLoad<ALIGNMENT_ * 4 / sizeof(dtype_)>; };
    template<> struct gld_inst_selector<false> { using type = BufferLoad<ALIGNMENT_ * 4 / sizeof(dtype_)>; };
    using gld_inst_type = typename gld_inst_selector<USE_GLD_IF>::type;
    using gld_vector_type = typename vector_type<dtype_, ALIGNMENT_>::type;

    static constexpr index_t ALIGNMENT = ALIGNMENT_;

    DEVICE constexpr gld_iterator_s_r_direct_to_reg(dtype_ * base_ptr_, index_t s_dim_, index_t r_dim_, index_t s_stride_) {
        base_ptr = base_ptr_;
        base_offset = 0;
        s_dim = s_dim_;
        r_dim = r_dim_;
        s_stride = s_stride_;

        index_t lane_id = threadIdx.x % 64;
        index_t wave_id = threadIdx.x / 64;
        i_s = lane_id % mfma_inst::m + (wave_id / BLOCK_R_WAVES_) * S_PER_WAVE_;
        i_r = lane_id / mfma_inst::m * mfma_inst::num_elements_a;

        constexpr_for<0, n_issue, 1>{}([&](auto i_issue){
            constexpr auto i_issue_r = number<i_issue % issues_r>{};
            constexpr auto i_issue_s = number<i_issue / issues_r>{};
            flags[i_issue] = ((i_r + i_issue_r * i_stride_r) < r_dim) && ((i_s + i_issue_s * i_stride_s) < s_dim) ;
        });
    }
    DEVICE constexpr auto v_offset() {
        return (i_s * s_stride + i_r) * sizeof(dtype_);
    }
    DEVICE constexpr auto s_offset(index_t i_issue_s) {
        const index_t stride_per_issue = (BLOCK_S_WAVES_ * S_PER_WAVE_) * s_stride;
        return i_issue_s * stride_per_issue * sizeof(dtype_);
    }
#if !USE_C_ARRAY
    template<index_t i_prefetch = 0>
    DEVICE constexpr auto load(number<i_prefetch> = number<0>{})
    {
        static_assert(i_prefetch < N_PREFETCH);
        constexpr_for<0, n_issue, 1>{}([&](auto i_issue){
             issue(i_issue, number<i_prefetch>{});
        });
    }
    template<index_t i_issue, index_t i_prefetch = 0>
    DEVICE constexpr auto issue(number<i_issue>, number<i_prefetch> = number<0>{})
    {
        static_assert(i_prefetch < N_PREFETCH);
        static_assert(i_issue < n_issue);
        constexpr auto i_issue_r = number<i_issue % issues_r>{};
        constexpr auto i_issue_s = number<i_issue / issues_r>{};
        gld_inst_type{}(buf[number<i_prefetch>{}].template to_varray<gld_vector_type>()[number<i_issue>{}],
                        make_buffer_resource(base_ptr + base_offset), v_offset(),
                        s_offset(i_issue_s), i_issue_r * i_stride_r * sizeof(dtype_), flags[number<i_issue>{}]);
    }
#else
    DEVICE constexpr auto load(index_t i_prefetch = 0)
    {
        for(index_t i_issue = 0 ; i_issue < n_issue ; i_issue++)
            issue(i_issue, i_prefetch);
    }
    DEVICE constexpr auto issue(index_t i_issue, index_t i_prefetch = 0)
    {
        const auto i_issue_r = i_issue % issues_r;
        const auto i_issue_s = i_issue / issues_r;
        gld_inst_type{}(buf[i_prefetch].template to_varray<gld_vector_type>()[i_issue],
                        make_buffer_resource(base_ptr + base_offset), v_offset(),
                        s_offset(i_issue_s), i_issue_r * i_stride_r * sizeof(dtype_), flags[i_issue]);
    }
#endif
    template<index_t i_prefetch = 0, bool disable_inline_asm = true>
    DEVICE constexpr auto clear_single_buf(number<i_prefetch> = number<0>{}, bool_const<disable_inline_asm> = bool_const<true>{})
    {
        static_assert(i_prefetch < N_PREFETCH);
        clear(buf[number<i_prefetch>{}], bool_const<disable_inline_asm>{}); // TODO: seems better if let compiler to schedule, when not using s_setprio
    }
    template<bool disable_inline_asm = true>
    DEVICE constexpr auto clear_buf(bool_const<disable_inline_asm> = bool_const<true>{})
    {
        constexpr_for<0, N_PREFETCH, 1>{}([&](auto i_prefetch){
            clear_single_buf(i_prefetch, bool_const<disable_inline_asm>{});
        });
    }
    DEVICE constexpr auto move_slice_window(index_t r_step)
    {
        base_offset += r_step;
        // we only move along 1 dim, so only need to re-calculate flag based on 1 dim.
        constexpr_for<0, n_issue, 1>{}([&](auto i_issue){
            constexpr auto i_issue_r = number<i_issue % issues_r>{};
            // constexpr auto i_issue_s = number<i_issue / issues_r>{};
            flags[i_issue] = flags[i_issue] & ((i_r + i_issue_r * i_stride_r + base_offset) < r_dim);
        });
    }
    template<index_t i_issue, index_t i_prefetch>
    DEVICE constexpr auto & get()
    {
        static_assert(i_issue < n_issue && i_prefetch < N_PREFETCH);
        return buf[number<i_prefetch>{}].template to_varray<gld_vector_type>()[number<i_issue>{}];
    }
    template<typename v_type, index_t i_issue, index_t i_prefetch>
    DEVICE constexpr auto & getv()
    {
        return buf[number<i_prefetch>{}].template to_varray<v_type>()[number<i_issue>{}];
    }
    dtype_ * base_ptr;
    index_t base_offset;
    index_t s_dim;
    index_t r_dim;
    index_t s_stride;
    index_t i_s;
    index_t i_r;

    static_buffer<index_t, n_issue> flags;
    static_buffer<vector_type<dtype_, n_issue * ALIGNMENT_>, N_PREFETCH> buf;
};
template<bool X_IS_M_, index_t M_REPEAT_, index_t N_REPEAT_, index_t K_REPEAT_, index_t K_PER_BLOCK_, typename mfma_inst_,
            typename SLD_Y_, typename SST_Y_, typename GLD_A_, typename GLD_B_, typename GLD_BUF_CLEAR_, typename MFMA_MAPPING_FOR_SLD_,
               typename TRAITS_>
struct gemm_pipeline_oneside_lds {
    // one side of A/B use LDS, the other side just direct store data into register.
    // we use X for the side not using LDS, Y for the side using LDS.
    // k_iter_mod means n_span  k_iters

    static constexpr bool X_IS_M = X_IS_M_;

    static constexpr index_t X_REPEAT = X_IS_M ? M_REPEAT_ : N_REPEAT_;
    static constexpr index_t Y_REPEAT = X_IS_M ? N_REPEAT_ : M_REPEAT_;
    static constexpr index_t K_REPEAT = K_REPEAT_;
    static constexpr index_t K_PER_BLOCK = K_PER_BLOCK_;

    using mfma_inst = remove_cvref_t<mfma_inst_>;
    using SLD_Y = remove_cvref_t<SLD_Y_>;
    using SST_Y = remove_cvref_t<SST_Y_>;
    using GLD_X = std::conditional_t<X_IS_M, GLD_A_, GLD_B_>;
    using GLD_Y = std::conditional_t<X_IS_M, GLD_B_, GLD_A_>;

    using GLD_BUF_CLEAR = remove_cvref_t<GLD_BUF_CLEAR_>;
    using MFMA_MAPPING_FOR_SLD = remove_cvref_t<MFMA_MAPPING_FOR_SLD_>;
    using TRAITS = remove_cvref_t<TRAITS_>;
    static constexpr index_t k_iter_mod = TRAITS::k_iter_mod;

    char * smem;
    index_t lds_y_offset;
    GLD_X & gld_x;
    GLD_Y & gld_y;

    template<typename karg_>
    static constexpr bool is_applicable(const karg_ & karg)
    {
        index_t k_iters = (karg.k + K_PER_BLOCK - 1) / K_PER_BLOCK;
        return k_iter_mod == k_iters % GLD_X::N_PREFETCH;
    }

    DEVICE constexpr gemm_pipeline_oneside_lds(
                            char * smem_,   // for y use
                            index_t lds_y_offset_,
                            GLD_X & gld_iter_x_,
                            GLD_Y & gld_iter_y_) :
                    smem(smem_),
                    lds_y_offset(lds_y_offset_),
                    gld_x(gld_iter_x_),
                    gld_y(gld_iter_y_) {}

    template<typename ACC_BUF_>
    DEVICE void operator()(ACC_BUF_ & acc_buf, index_t k_iters)
    {
        if constexpr (TRAITS::gld_x_first) {
            gld_x.clear_buf();
#if !USE_C_ARRAY
            gld_x.load(number<0>{});
#else
            gld_x.load(0);
#endif
            gld_x.move_slice_window(K_PER_BLOCK_);
            gld_y.clear_buf();
            gld_y(); gld_y.move_slice_window(K_PER_BLOCK_);
        }
        else {
            gld_y.clear_buf();
            gld_y(); gld_y.move_slice_window(K_PER_BLOCK_);
            gld_x.clear_buf();
#if !USE_C_ARRAY
            gld_x.load(number<0>{});
#else
            gld_x.load(0);
#endif
            gld_x.move_slice_window(K_PER_BLOCK_);
        }

        index_t v_offset_y;
        MFMA_MAPPING_FOR_SLD{}(v_offset_y);
        auto sst_y = SST_Y{smem};
        auto sld_y = SLD_Y{smem, v_offset_y};

        clear(acc_buf);
        if constexpr (TRAITS_::gld_x_first) global_fence(0);
        else global_fence(gld_x.n_issue);
        sst_y(gld_y.buf);
        GLD_BUF_CLEAR{}(gld_x, gld_y);
#if 1
        // TODO: have to specialize 2 versions, due to compiler limitation
        if constexpr (GLD_X::N_PREFETCH == 2 && k_iter_mod == 0) {
            for(index_t i_k = 2; i_k < k_iters; i_k+= 2) {
                gemm_(acc_buf, gld_x, number<0>{}, number<1>{}, gld_y, sld_y, sst_y, bool_const<true>{});
                gemm_(acc_buf, gld_x, number<1>{}, number<0>{}, gld_y, sld_y, sst_y, bool_const<true>{});
            }
            gemm_(acc_buf, gld_x, number<0>{}, number<1>{}, gld_y, sld_y, sst_y, bool_const<true>{});
            gemm_(acc_buf, gld_x, number<1>{}, number<0>{}, gld_y, sld_y, sst_y, bool_const<false>{});
        }
        if constexpr (GLD_X::N_PREFETCH == 2 && k_iter_mod == 1) {
            for(index_t i_k = 1; i_k < k_iters; i_k+= 2) {
                gemm_(acc_buf, gld_x, number<0>{}, number<1>{}, gld_y, sld_y, sst_y, bool_const<true>{});
                gemm_(acc_buf, gld_x, number<1>{}, number<0>{}, gld_y, sld_y, sst_y, bool_const<true>{});
            }
            gemm_(acc_buf, gld_x, number<0>{}, number<1>{}, gld_y, sld_y, sst_y, bool_const<false>{});
        }
#else
        index_t i_k = 1;
        while(i_k < k_iters) {
            gemm_(acc_buf, gld_x, number<0>{}, number<1>{}, gld_y, sld_y, sst_y, bool_const<true>{});
            i_k++;
            if(i_k >= k_iters) break;
            gemm_(acc_buf, gld_x, number<1>{}, number<0>{}, gld_y, sld_y, sst_y, bool_const<true>{});
            i_k++;
        }
        // tail
        if(k_iters % 2 == 1)
             gemm_(acc_buf, gld_x, number<0>{}, number<1>{}, gld_y, sld_y, sst_y, bool_const<false>{});
        else
             gemm_(acc_buf, gld_x, number<1>{}, number<0>{}, gld_y, sld_y, sst_y, bool_const<false>{});
#endif
    }

    template<typename ACC_BUF_, index_t i_curr_x_buf, index_t i_next_x_buf, typename HOT_LOOP_ = bool_const<true>>
    DEVICE void gemm_prio_fma(ACC_BUF_ & acc_buf, GLD_X & gld_iter_x, number<i_curr_x_buf>, number<i_next_x_buf>, GLD_Y & gld_iter_y, SLD_Y & sld_iter_y, SST_Y & sst_iter_y,
                        HOT_LOOP_ is_hot_loop = bool_const<true>{})
    {
        using acc_type = typename ACC_BUF_::d1_t;
        using acc_t = typename vector_type<acc_type, mfma_inst::num_elements_c>::type;
        auto mfma = mfma_inst{};
        constexpr index_t total_repeats =  K_REPEAT * X_REPEAT * Y_REPEAT;
        constexpr_for<0, total_repeats, 1>{}([&](auto i_3d){
            constexpr auto i_k = number<i_3d / ( X_REPEAT * Y_REPEAT)>{};
            constexpr auto i_2d = number<i_3d % ( X_REPEAT * Y_REPEAT)>{};
            constexpr auto i_x = number<i_2d / Y_REPEAT>{};
            constexpr auto i_y = number<i_2d % Y_REPEAT>{};
#if !USE_C_ARRAY
            auto try_gld_x = [&]{ if constexpr (i_3d == 0 && is_hot_loop) gld_iter_x.load(number<i_next_x_buf>{}); };
#else
            auto try_gld_x = [&]{ if constexpr (i_3d == 0 && is_hot_loop) gld_iter_x.load(i_next_x_buf); };
#endif
            auto try_gld_y = [&]{ if constexpr (i_3d == 0 && is_hot_loop) gld_iter_y();};

            if constexpr (TRAITS_::gld_x_first) { try_gld_x(); try_gld_y();}
            else                                { try_gld_y(); try_gld_x();}

            if constexpr(i_3d == 0) {
                // it is good to self contains this barrier inside constexpr for
                local_fence(0); wave_barrier();
            }

            // conditionally do sld
#if !USE_C_ARRAY
            if constexpr(i_3d == 0)      sld_iter_y.template load_all<0>();
#else
            if constexpr(i_3d == 0)      sld_iter_y.load_all(0);
#endif

            if constexpr(i_3d == 0 && !TRAITS_::gld_x_first) {
                if constexpr (is_hot_loop) global_fence(gld_iter_x.n_issue + gld_iter_y.n_issue);
                else global_fence(0);
            }

            // TODO: ugly
            if constexpr(i_3d == 0) local_fence(0);

            mfma(gld_iter_x.template get<i_x * GLD_X::issues_r + i_k, i_curr_x_buf>(), sld_iter_y.template get<i_y, i_k>(),
                            acc_buf.template to_varray<acc_t>()[number<i_x * N_REPEAT_ + i_y>{}], bool_const<true>{});
            if constexpr (i_3d == 0) s_setprio(number<1>{});
            if constexpr (i_3d == total_repeats - 1) s_setprio(number<0>{});
        });
        if constexpr (is_hot_loop){
            gld_iter_x.move_slice_window(K_PER_BLOCK_);
            gld_iter_y.move_slice_window(K_PER_BLOCK_);
            wave_barrier();
            if constexpr (TRAITS_::gld_x_first) global_fence(0);
            else global_fence(gld_iter_x.n_issue);
            sst_iter_y(gld_iter_y.buf);
            GLD_BUF_CLEAR{}(gld_iter_x, gld_iter_y);
        }
    }

    template<typename ACC_BUF_, index_t i_curr_x_buf, index_t i_next_x_buf, typename HOT_LOOP_ = bool_const<true>>
    DEVICE void gemm(ACC_BUF_ & acc_buf, GLD_X & gld_iter_x, number<i_curr_x_buf>, number<i_next_x_buf>, GLD_Y & gld_iter_y, SLD_Y & sld_iter_y, SST_Y & sst_iter_y,
                        HOT_LOOP_ is_hot_loop = bool_const<true>{})
    {
        using acc_type = typename ACC_BUF_::d1_t;
        using acc_t = typename vector_type<acc_type, mfma_inst::num_elements_c>::type;
        auto mfma = mfma_inst{};

        // let everything into 1 dim, easy to control the sld/gld/sst slot
        constexpr index_t total_repeats =  K_REPEAT * X_REPEAT * Y_REPEAT;
        constexpr auto y_x_last_gld_cnt = TRAITS_::get_waitcnt_before(TRAITS_::gld_y_mask, TRAITS_::gld_x_mask, number<total_repeats - 1>{});
        // if last y_x is zero, means in y->x order, some of y issue will be later than x issue, hence y->x order is partial broken
        if constexpr (y_x_last_gld_cnt == 0) {global_fence(0);}
        constexpr_for<0, total_repeats, 1>{}([&](auto i_3d){
            constexpr auto i_k = number<i_3d / ( X_REPEAT * Y_REPEAT)>{};
            constexpr auto i_2d = number<i_3d % ( X_REPEAT * Y_REPEAT)>{};
            constexpr auto i_x = number<i_2d / Y_REPEAT>{};
            constexpr auto i_y = number<i_2d % Y_REPEAT>{};
            constexpr auto i_next_k = number<(i_3d + 1) / ( X_REPEAT * Y_REPEAT)>{};
            constexpr auto i_next_2d = number<(i_3d + 1) % ( X_REPEAT * Y_REPEAT)>{};
            constexpr auto i_next_y = number<i_next_2d % Y_REPEAT>{};

            constexpr auto need_sld_y_prefetch = bool_const<i_3d != total_repeats - 1>{};

            constexpr auto need_gld_0 = bool_const<i_k == 0 && i_x == 0 && i_y == 0 && is_hot_loop>{};
            constexpr auto need_gld_1 = bool_const<i_k == 0 && (i_x == X_REPEAT - 1 && i_y == Y_REPEAT - 1) && is_hot_loop>{};
            constexpr auto need_gld_x_default = [&](){if constexpr (TRAITS_::gld_x_first) return need_gld_0; else return need_gld_1; }();
            constexpr auto need_gld_y_default = [&](){if constexpr (TRAITS_::gld_x_first) return need_gld_1; else return need_gld_0; }();

            constexpr auto need_wait_gld_sst = bool_const<(i_3d == total_repeats - TRAITS::other_slots) && is_hot_loop>{};

            constexpr index_t gld_x_mask = [&]{ if constexpr (i_3d < TRAITS_::gld_x_mask.n_element)
                                                return TRAITS_::gld_x_mask.get(i_3d); else return 0;}();
            constexpr index_t gld_y_mask = [&]{ if constexpr (i_3d < TRAITS_::gld_y_mask.n_element)
                                                return TRAITS_::gld_y_mask.get(i_3d); else return 0;}();
            auto try_gld_x = [&]{
                if constexpr (TRAITS_::use_default) { 
		   if constexpr (need_gld_x_default) 
#if !USE_C_ARRAY
	           {
                      gld_iter_x.load(number<i_next_x_buf>{});    
		   }
#else
                   {   
		      gld_iter_x.load(i_next_x_buf);    
		   }
#endif
		}
                else 
		{ if constexpr (gld_x_mask && is_hot_loop) {
                        constexpr auto gld_x_info = TRAITS_::decode_mask(number<gld_x_mask>{});
#if !USE_C_ARRAY
                        constexpr_for<0, gld_x_info.num_issues, 1>{}([&](auto i_issue){
                            gld_iter_x.issue(number<gld_x_info.issue_id + i_issue>{}, number<i_next_x_buf>{});
                        });
#else
                        for(index_t i_issue = 0; i_issue < gld_x_info.num_issues; i_issue++)
                            gld_iter_x.issue(gld_x_info.issue_id + i_issue, i_next_x_buf);
#endif
                }}};
            auto try_gld_y = [&]{
                if constexpr (TRAITS_::use_default) { if constexpr (need_gld_y_default)
                        {   gld_iter_y();   }}
                else { if constexpr (gld_y_mask && is_hot_loop) {
                        constexpr auto gld_y_info = TRAITS_::decode_mask(number<gld_y_mask>{});
#if !USE_C_ARRAY
                        constexpr_for<0, gld_y_info.num_issues, 1>{}([&](auto i_issue){
                            gld_iter_y.issue(number<gld_y_info.issue_id + i_issue>{});
                        });
#else
                        for(index_t i_issue = 0; i_issue < gld_y_info.num_issues; i_issue++)
                            gld_iter_y.issue(gld_y_info.issue_id + i_issue);
#endif
                }}};

            if constexpr (TRAITS_::gld_x_first) { try_gld_x(); try_gld_y();}
            else                                { try_gld_y(); try_gld_x();}

            if constexpr(i_3d == 0) {
                // it is good to self contains this barrier inside constexpr for
                local_fence(0); wave_barrier();
#if !USE_C_ARRAY
                sld_iter_y.template load<0, i_k, 0>();
#else
                sld_iter_y.load(0, i_k, 0);
#endif
            }

            if constexpr(need_sld_y_prefetch)
#if !USE_C_ARRAY
                sld_iter_y.template load<i_next_y, i_next_k, (i_2d + 1) % 2>();
#else
                sld_iter_y.load(i_next_y, i_next_k, (i_2d + 1) % 2);
#endif

            if constexpr(i_3d == 0) {
                // after first y issue, then wait for previous x, before entering main loop
                if constexpr (!TRAITS_::gld_x_first && y_x_last_gld_cnt != 0) global_fence(TRAITS_::gld_y_issues_per_group);
            }

            // TODO: this may have bugs if repeat if not large (?)
            auto local_fence_cnt = [&](){
                if constexpr(need_sld_y_prefetch)
                    return sld_iter_y.n_issue;
                return index_t(0); }();
            local_fence(local_fence_cnt);

            if constexpr(need_wait_gld_sst) {
                gld_iter_y.move_slice_window(K_PER_BLOCK_);
                gld_iter_x.move_slice_window(K_PER_BLOCK_);
                wave_barrier();
                if constexpr (TRAITS_::gld_x_first) global_fence(0);
                else global_fence(y_x_last_gld_cnt);
                sst_iter_y(gld_iter_y.buf);
                GLD_BUF_CLEAR{}(gld_iter_x, gld_iter_y);
            }
            mfma(gld_iter_x.template get<i_x * GLD_X::issues_r + i_k, i_curr_x_buf>(), sld_iter_y.template get<i_2d % 2>(),
                            acc_buf.template to_varray<acc_t>()[number<i_x * Y_REPEAT + i_y>{}], bool_const<true>{});
        });
    }

    template<typename ACC_BUF_, index_t i_curr_x_buf, index_t i_next_x_buf, typename HOT_LOOP_ = bool_const<true>>
    DEVICE void gemm_(ACC_BUF_ & acc_buf, GLD_X & gld_iter_x, number<i_curr_x_buf>, number<i_next_x_buf>, GLD_Y & gld_iter_y, SLD_Y & sld_iter_y, SST_Y & sst_iter_y,
                        HOT_LOOP_ is_hot_loop = bool_const<true>{})
    {
        if constexpr(TRAITS::prio_fma) 
            gemm_prio_fma(acc_buf, gld_iter_x, number<i_curr_x_buf>{}, number<i_next_x_buf>{},  gld_iter_y, sld_iter_y, sst_iter_y, is_hot_loop);
        else
            gemm(acc_buf, gld_iter_x, number<i_curr_x_buf>{}, number<i_next_x_buf>{},  gld_iter_y, sld_iter_y, sst_iter_y, is_hot_loop);
    }
};

template<bool X_IS_M_, typename GLD_A_, typename GLD_B_, index_t M_PER_BLOCK_, index_t N_PER_BLOCK_>
struct gld_clear_oneside_lds {
    template<index_t i_prefetch = 0>
    DEVICE void operator()(GLD_A_ & gld_a, GLD_B_ & gld_b, number<i_prefetch> = number<0>{})
    {
        if constexpr (GLD_A_::USE_GLD_IF && GLD_B_::USE_GLD_IF) {
            if constexpr (M_PER_BLOCK_ > N_PER_BLOCK_){
                if constexpr (X_IS_M_) gld_b.clear_buf();
                else gld_b.clear_single_buf(number<i_prefetch>{});
            }
            else {
                if constexpr (X_IS_M_) gld_a.clear_single_buf(number<i_prefetch>{});
                else gld_a.clear_buf();
            }
        }
    }
};

