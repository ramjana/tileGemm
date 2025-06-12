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
