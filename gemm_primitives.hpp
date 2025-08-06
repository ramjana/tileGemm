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

template<typename T, index_t BLOCKSIZE, index_t MTILE, index_t KTILE, index_t WAVE_M, index_t WAVE_N, index_t bitvec_width=128, index_t coalesced_groups=3, typename mem_layout=layout::row> 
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
	static constexpr index_t elements_per_lane = ((bitvec_width/8) / sizeof(T));
	static constexpr index_t coalesced_lanes =  KTILE / elements_per_lane;
	//static constexpr index_t log2_coalesced = std::log2(coalesced_dim_lanes);
	static constexpr index_t strided_dim_per_load = AMD::WAVESIZE / coalesced_lanes;
	static constexpr index_t num_loads_per_wave = numRows / numWaves / strided_dim_per_load;
	static constexpr index_t total_elements  = numRows * numCols;
	static constexpr index_t rowHeight = total_elements / (numWaves * strided_dim_per_load * coalesced_lanes * elements_per_lane);
	static constexpr index_t num_registers = rowHeight * (bitvec_width/(8*4));
	static constexpr index_t LOAD_BITWIDTH = bitvec_width;

	using memtile_type = memtile<dtype,strided_dim_per_load,KTILE>;
	using load_inst = BufferLoad<bitvec_width/8>;
	using buf_vector_type = typename vector_type<dtype, elements_per_lane>::type;

	memtile_type data_buf[rowHeight]; //rowHeight = number of bitvec_width registers required for global prefetetch buffer
	dtype * raw_ptr;
	index_t soffset_buf[rowHeight]; //sgprs for buffer_load one less than #bufferloads
	index_t thrd_offset;
	index_t s_stride;
	index_t  wave_spatial_id;
	dwordx4_t  res;
	//index_t  cache_swizzle;
	//index_t  buffer_swizzle;
	index_t  shadowLimit;
	index_t r_hdim;
	index_t r_pdim;

        template<typename Tx>
        __host__ __device__  auto & to_varray(index_t rowId) {
            //return data_buf[rowId].buf.template as<Tx>();
            return data_buf[rowId].buf.template to_varray<Tx>();
        }
        template<typename Tx>
        __host__ __device__  const auto & to_varray(index_t rowId) const {
            return data_buf[rowId].buf.template to_varray<Tx>();
        }

	DEVICE constexpr glmem(T * ptr, index_t stride_n, index_t block_m_idx, index_t buf_size, index_t buffer_swizzle, index_t cache_swizzle)
	{

	     //index_t log2_coalesced = log2(coalesced_dim_lanes);
	     raw_ptr = ptr;
	     r_hdim  = (threadIdx.x % coalesced_lanes)  * elements_per_lane;
	     r_pdim  = ((threadIdx.x & (AMD::WAVESIZE-1)) >> coalesced_groups); 
	     s_stride = stride_n;
	     index_t shadowLimit = buf_size - (block_m_idx * stride_n);
	             shadowLimit = shadowLimit * sizeof(T);
	     //res = make_buffer_resource(ptr, shadowLimit,/*stride*/0,cache_swizzle,buffer_swizzle);
	     res = make_buffer_resource(ptr, shadowLimit);
	     wave_spatial_id = 0;
	}

	DEVICE constexpr auto numLoads()
	{
	       return num_loads_per_wave;
        }

	DEVICE constexpr auto gen_voffset()
	{
	    //index_t  threadId_  = (threadIdx.x & (AMD::WAVESIZE-1));
            //index_t  coalesced_group_id = (threadId_ >> coalesced_groups);
	    //index_t  coalesced_lane_id = (threadId_ & (coalesced_lanes-1));
	    //elements per lane
	    //         coalesced_lane_id = coalesced_lane_id <<  elm_lane;
	    //waveId spatial dimension 
	    //calculating starting row/col id non coalescing dimension
            asm volatile("v_readfirstlane_b32 %0, %1"
                         : "+s"(wave_spatial_id) : "v"(threadIdx.x));
            asm volatile("s_lshr_b32 %0, %1, %2"
                         : "+s"(wave_spatial_id) : "s"(wave_spatial_id), "n"(6));
            asm volatile("s_mul_i32 %0, %1, %2"
                         : "+s"(wave_spatial_id) : "s"(wave_spatial_id), "n"(strided_dim_per_load));
	    r_pdim = r_pdim + wave_spatial_id; 

	    //calculate final offset for first load
	    //multiply stride value to non-colaescing dimension
	    r_pdim = r_pdim * s_stride;
	    r_hdim  = r_pdim + r_hdim;
	    //add prepad pointer shift
	    //r_hdim = r_hdim + 0x08;
	    r_hdim = r_hdim * sizeof(dtype);
	    return r_hdim;
	}

	DEVICE constexpr auto gen_tileoffset()
	{
            
            index_t threadid_ = 0;
            //waveId spatial dimension
            //calculating starting row/col id non coalescing dimension
            //coalesced_group_id = coalesced_group_id + wave_spatial_id;
            //index_t temp_reg = coalesced_group_id * s_stride;
            //temp_reg = temp_reg + coalesced_lane_id;
            //temp_reg = temp_reg<<1;


            asm volatile("v_and_b32 %0, %1, %2"
                         : "+v"(threadid_) : "n"(63), "v"(threadIdx.x));
            asm volatile("v_lshrrev_b32 %0, %1, %2"
                         : "+v"(r_pdim) : "n"(2), "v"(threadid_));
            asm volatile("v_and_b32 %0, %1, %2"
                         : "+v"(r_hdim) : "n"(3), "v"(threadid_));
            asm volatile("v_lshlrev_b32 %0, %1, %2"
                         : "+v"(r_hdim) : "n"(3), "v"(r_hdim));
            asm volatile("v_readfirstlane_b32 %0, %1"
                         : "+s"(wave_spatial_id) : "v"(threadIdx.x));
            asm volatile("s_lshr_b32 %0, %1, %2"
                         : "+s"(wave_spatial_id) : "s"(wave_spatial_id), "n"(6));
            asm volatile("s_mul_i32 %0, %1, %2"
                         : "+s"(wave_spatial_id) : "s"(wave_spatial_id), "n"(strided_dim_per_load));
            asm volatile("v_add_u32 %0, %1, %2"
                         : "+v"(r_pdim) : "s"(wave_spatial_id), "v"(r_pdim));


            //calculate final offset for first load
            //multiply stride value to non-colaescing dimension
            asm volatile("v_mul_lo_u32 %0, %1, %2"
                         : "+v"(r_pdim) : "s"(s_stride), "v"(r_pdim));
            asm volatile("v_add_co_u32 %0, vcc, %1, %2"
                         : "+v"(r_hdim) : "v"(r_hdim), "v"(r_pdim));
            asm volatile("v_lshlrev_b32 %0, %1, %2"
                         : "+v"(r_hdim) : "n"(1), "v"(r_hdim));

            return r_pdim;
	}

	DEVICE constexpr auto soffset(index_t s_idx)
	{
	     return (s_idx*(numWaves*strided_dim_per_load));
	}
	DEVICE constexpr auto gen_soffset()
	{
	     constexpr_for<0, rowHeight, 1>{}([&](auto i_issue){
		  soffset_buf[i_issue] = soffset(i_issue) * s_stride;
		  soffset_buf[i_issue] = soffset_buf[i_issue] * sizeof(dtype);
	     });
        }

	DEVICE constexpr auto gld_offset()
	{
            thrd_offset = gen_voffset();
	    gen_soffset();
	}

	DEVICE constexpr auto bufPtr_inc(index_t inc_cnt)
	{
	    //increment base address by inc_cnt (base_address is 
	    res[0] = res[0] + (inc_cnt * sizeof(dtype));
	    shadowLimit = shadowLimit - (inc_cnt * sizeof(dtype));
	    res[2] = shadowLimit;
	}

	DEVICE constexpr auto firstload()
	{
	    load_inst{}(data_buf[0].template to_varray<buf_vector_type>(),res,thrd_offset,0,0,0);
	}
	DEVICE constexpr auto load(index_t issue_cnt)
	{
	    load_inst{}(data_buf[issue_cnt].template to_varray<buf_vector_type>(),res,thrd_offset,soffset_buf[issue_cnt],0,0);
	}
	DEVICE constexpr auto prefetch()
	{
	    constexpr_for<0,rowHeight,1>{}([&](auto issue_idx){
	        load(issue_idx);
	    });	
	}

	template<index_t mIdx>
	//unroll Kloop idx
	DEVICE constexpr auto & get()
	{
	   return data_buf[mIdx].template to_varray<buf_vector_type>();
	}

        template<typename buf_type, index_t mIdx, index_t  vIdx>
        DEVICE constexpr auto & as()
        {
	   return data_buf[mIdx].template to_varray<buf_type>()[vIdx];
        }
};

template<typename dtype_, index_t BLOCKSIZE, index_t MTILE, index_t KTILE,index_t padding,index_t bitvec_width=128, index_t coalesced_groups=3, typename mem_layout=layout::row, index_t NUM_LDSBANKS=32 ,index_t BANK_WIDTH=4, index_t LDS_ROWSHIFT_FACTOR=7>
struct smem_store{

	using dtype  = dtype_;
	using packed = typename packing<dtype>::packed;
	using unpacked = typename packing<dtype>::unpacked;


	//static constexpr int LDS_ROWSIZE = NUM_LDSBANKS * BANK_WIDTH;
	//static constexpr index_t coalesced_dim_mask = (2**coalesced_groups)-1;
	static constexpr index_t KPACK_LANE = (bitvec_width/(8*sizeof(dtype)));
	static constexpr index_t KPACK_LANE_HALF = ((bitvec_width/2)/(8*sizeof(dtype)));
	static constexpr index_t KPACK_LANE_QUAD =((bitvec_width/4)/(8*sizeof(dtype)));
	static constexpr index_t KTILE_LANES = KTILE/KPACK_LANE;
	static constexpr index_t MBLOCK_TILE = AMD::WAVESIZE/KTILE_LANES;
	static constexpr index_t coalesced_dim_mask =  (KTILE / KPACK_LANE)-1;

	static constexpr index_t numRows = MTILE;
        static constexpr index_t numCols = KTILE;
	static constexpr index_t total_elements  = numRows * numCols;
	static constexpr index_t numWaves = BLOCKSIZE / (AMD::WAVESIZE); 
	static constexpr index_t num_writes = total_elements / (BLOCKSIZE * (bitvec_width/(8*sizeof(dtype))));

        using memtile_type = memtile<dtype,MBLOCK_TILE,KTILE>;
        using st_tile_type = typename vector_type<dtype, KPACK_LANE>::type;
        using st2_tile_type = typename vector_type<dtype, KPACK_LANE_HALF>::type;
        using st4_tile_type = typename vector_type<dtype, KPACK_LANE_QUAD>::type;

        using st_inst_type = ds_write<bitvec_width/8>;
        using st2_inst_type = ds_write<bitvec_width/16>;
        using st4_inst_type = ds_write<bitvec_width/32>;

	/**
	static constexpr int WAVETHREAD_MASK = AMD::WAVESIZE;
	static constexpr int MFMAM_MASK = MFMA_M -1;
	static constexpr int rowHeight = WaveTileM / WAVE_M;
	static constexpr int colWidth  = prefetch_cnt * (bitvec_width/8/(2*MFMA_K));
	static constexpr int padding_shift_val = (bitvec_width == 128) ? 4 : (bitvec_width == 64) ? 3 : 2;
	static constexpr int num_registers_per_inst = elements_per_inst/(AMD::WAVESIZE * (4/sizeof(dtype))); 
	static constexpr int num_registers = num_registers_per_inst * colWidth * rowHeight;
	**/

	DEVICE constexpr smem_store(void * smem_, index_t base_addr) : smemPtr(smem_), voffset_addr(0), baseAddr(base_addr) {}

	void *smemPtr;
	index_t voffset_addr;
	index_t baseAddr;

	// generate write offset for MTILExKTILE in LDS  in assembly; 
	// compiler generates wacky code
	DEVICE constexpr auto tile_offset()
	{

          //calculate M/N element thread offset; reshape BLOCKSIZE threads
	  //into MN_GROUPSxcoalesced_dim_lanes
	  index_t m_group_ids = threadIdx.x >> coalesced_groups;
	  //calculate coalesced_dim LDS offset based on DS_STORE bitwidth
	  index_t coalesced_dim_lanes  =  threadIdx.x & coalesced_dim_mask;
	          coalesced_dim_lanes  =  coalesced_dim_lanes * (bitvec_width/(8*sizeof(dtype))); 
       
          //calculate finale offset address
	  m_group_ids = m_group_ids * KTILE;
	  m_group_ids = (m_group_ids + coalesced_dim_lanes)*sizeof(dtype);
	  //padding shift shift thread offset address by LDSROW_SIZE
	  coalesced_dim_lanes = m_group_ids >> LDS_ROWSHIFT_FACTOR;
	  coalesced_dim_lanes = coalesced_dim_lanes * (padding * sizeof(dtype));
	  m_group_ids = coalesced_dim_lanes + voffset_addr;
	  m_group_ids = m_group_ids + baseAddr;
	  return m_group_ids;
	}

         	
	// generate write offset for MTILExKTILE in LDS 
	DEVICE constexpr auto base_offset()
	{

            //calculate M/N element thread offset; reshape BLOCKSIZE threads
	    //into MN_GROUPSxcoalesced_dim_lanes
	    //index_t m_group_ids = threadIdx.x >> coalesced_groups;
	    index_t m_group_ids;
            asm volatile("v_lshrrev_b32 %0, %1, %2"
                         : "+v"(m_group_ids) : "n"(coalesced_groups), "v"(threadIdx.x));
            //calculate finale offset address
	    //m_group_ids = m_group_ids * KTILE;
            asm volatile("v_mul_lo_u32 %0, %1, %2"
                         : "+v"(m_group_ids) : "n"(KTILE), "v"(m_group_ids));
	    //calculate coalesced_dim LDS offset based on DS_STORE bitwidth
	    //index_t coalesced_dim_lanes  =  threadIdx.x & coalesced_dim_mask;
	    //      coalesced_dim_lanes  =  coalesced_dim_lanes * (bitvec_width/(8*sizeof(dtype))); 
	    index_t coalesced_dim_lanes;
            asm volatile("v_and_b32 %0, %1, %2"
                         : "+v"(coalesced_dim_lanes) : "n"(coalesced_dim_mask), "v"(threadIdx.x));
            asm volatile("v_mul_lo_u32 %0, %1, %2"
                         : "+v"(coalesced_dim_lanes) : "n"(bitvec_width/(8*sizeof(dtype))), "v"(coalesced_dim_lanes));

	    //m_group_ids = (m_group_ids + coalesced_dim_lanes)*sizeof(dtype);
            asm volatile("v_add_u32_e32  %0, %1, %2"
                         : "+v"(m_group_ids) : "v"(m_group_ids), "v"(coalesced_dim_lanes));
            asm volatile("v_mul_lo_u32 %0, %1, %2"
                         : "+v"(m_group_ids) : "n"(sizeof(dtype)), "v"(m_group_ids));
	    //padding shift shift thread offset address by LDSROW_SIZE
	    //coalesced_dim_lanes = m_group_ids >> LDS_ROWSHIFT_FACTOR;
            asm volatile("v_lshrrev_b32 %0, %1, %2"
                         : "+v"(coalesced_dim_lanes) : "n"(LDS_ROWSHIFT_FACTOR), "v"(m_group_ids));
	    //coalesced_dim_lanes = coalesced_dim_lanes * (padding * sizeof(dtype));
            asm volatile("v_mul_lo_u32 %0, %1, %2"
                         : "+v"(coalesced_dim_lanes) : "n"(padding*sizeof(dtype)), "v"(coalesced_dim_lanes));
	    //m_group_ids = coalesced_dim_lanes + m_group_ids;
            asm volatile("v_add_u32 %0, %1, %2"
                         : "+v"(m_group_ids) : "v"(coalesced_dim_lanes), "v"(m_group_ids));
	    //m_group_ids = m_group_ids + baseAddr;
            asm volatile("v_add_u32 %0, %1, %2"
                         : "+v"(m_group_ids) : "v"(baseAddr), "v"(m_group_ids));
	    return m_group_ids;
	}

	DEVICE constexpr auto i_offset(index_t i_issue, index_t write_width)
	{
	    return (i_issue * ((write_width*BLOCKSIZE) + (((write_width*BLOCKSIZE)>>LDS_ROWSHIFT_FACTOR)*(padding*sizeof(dtype)))));
	}

	DEVICE constexpr auto lwa_offset()
	{
#if !USE_INLINEASM_OFFSET_GEN
	    voffset_addr = tile_offset();
#else
	    voffset_addr = base_offset();
#endif
	}

	//writeAll stores MTILExKTILE elements into LDS
	//use in preloop case
	//template<typename T, index_t ROWTILE_M, index_t COLTILE_K >
	template<typename T, index_t write_width=128>
	DEVICE constexpr auto writeAll(const T (&buf)[num_writes])
	{
            static_assert(sizeof(T) == sizeof(memtile_type));
	    if constexpr (bitvec_width == write_width) {
                constexpr_for<0, num_writes, 1>{}([&](auto i_idx){
                    st_inst_type{}(smemPtr,
                            buf[i_idx].template to_varray<st_tile_type>(),
			    voffset_addr,
                            i_offset(i_idx,(bitvec_width/8)));
	         });
            }
            else if constexpr (write_width == (bitvec_width/2)) {
                constexpr_for<0, num_writes, 1>{}([&](auto i_idx){
                    constexpr_for<0, 2, 1>{}([&](auto j_idx){
                        st2_inst_type{}(smemPtr,
                                 buf[i_idx].template to_varray<st2_tile_type>()[j_idx],
			         voffset_addr,
                                 (i_offset(i_idx,(bitvec_width/8))+(j_idx*(write_width/8))));
	   	    });
                });
            }
            else if constexpr (write_width == (bitvec_width/4)) {
                constexpr_for<0, num_writes, 1>{}([&](auto i_idx){
                    constexpr_for<0, 4, 1>{}([&](auto j_idx){
                        st4_inst_type{}(smemPtr,
                                 buf[i_idx].template to_varray<st4_tile_type>()[j_idx],
			         voffset_addr,
                                 (i_offset(i_idx,(bitvec_width/8))+(j_idx*(write_width/8))));
	 	    });
                });
            }
        }


	template<typename T, index_t write_width=128>
	DEVICE constexpr auto store(const T &buf, index_t mIdx, index_t ioffset)
	{
	    if constexpr (write_width == 128) {
                st_inst_type{}(smemPtr,
                        buf,
			voffset_addr,
                        i_offset(mIdx,(bitvec_width/8))+ioffset);
	    }
            else if constexpr (write_width == 64) {
                st2_inst_type{}(smemPtr,
                        buf,
			voffset_addr,
                        i_offset(mIdx,(bitvec_width/8))+ioffset);
	    }
            else if constexpr (write_width == 32) {
                st4_inst_type{}(smemPtr,
                        buf,
			voffset_addr,
                        i_offset(mIdx,(bitvec_width/8))+ioffset);
            }
        }

	//FIXME:: need fix
	template<typename T, index_t write_width=128>
	DEVICE constexpr auto write(const T &buf, index_t mIdx, index_t ioffset)
	{
	    if constexpr (bitvec_width == write_width) {
                st_inst_type{}(smemPtr,
                        buf.template to_varray<st_tile_type>(),
			voffset_addr,
                        i_offset(mIdx,(bitvec_width/8))+ioffset);
	    }
            else if constexpr (write_width == (bitvec_width/2)) {
                st2_inst_type{}(smemPtr,
                        buf.template to_varray<st2_tile_type>(),
			voffset_addr,
                        i_offset(mIdx,(bitvec_width/8))+ioffset);
	    }
            else if constexpr (write_width == (bitvec_width/2)) {
                st4_inst_type{}(smemPtr,
                        buf.template to_varray<st4_tile_type>(),
			voffset_addr,
                        i_offset(mIdx,(bitvec_width/8))+ioffset);
            }
        }
	    
};

template<typename dtype, index_t BLOCKSIZE, index_t MBLOCK_TILE, index_t KTILE, index_t WAVE_M, index_t MFMA_M, index_t MFMA_K, index_t MFMAM_SHIFT_FACTOR, index_t PADDING, index_t bitvec_width, index_t NUM_PREFETCHES=2, typename mem_layout=layout::row, index_t NUM_LDSBANKS=32 ,index_t BANK_WIDTH=4, index_t LDS_ROWSHIFT_FACTOR=7>
struct smem_load{

	using packed = typename packing<dtype>::packed;
	using unpacked = typename packing<dtype>::unpacked;

	// prefetch K elements using  bitvec_width
	// bitvec_width / sizeof(dtype) >= MFMA_K
	//static constexpr int LDS_ROWSIZE = NUM_LDSBANKS * BANK_WIDTH;
	//static constexpr index_t coalesced_dim_mask = (2**coalesced_groups)-1;
	static constexpr index_t numWaves = BLOCKSIZE / (AMD::WAVESIZE); 
	static constexpr index_t elements_per_dword = 4/sizeof(dtype);
	static constexpr index_t KPACK_LANE = (bitvec_width/(8*sizeof(dtype)));
	static constexpr index_t KPACK_LANE_HALF = ((bitvec_width/2)/(8*sizeof(dtype)));
	static constexpr index_t KPACK_LANE_QUAD =((bitvec_width/4)/(8*sizeof(dtype)));
	//map Mtilex(bitvec_width / sizeof(dtype) to regtile_vec
	static constexpr index_t kblocks = AMD::WAVESIZE/MFMA_M;
	//NUM_PREFETCHES represents number of MFMA_K elements prefetched using
	//bitvec_width load
	

	static_assert((KPACK_LANE/(MFMA_K/kblocks)) % NUM_PREFETCHES == 0);

	static constexpr index_t mRows = MBLOCK_TILE;
        static constexpr index_t kCols = KPACK_LANE*kblocks;
	static constexpr index_t rowHeight_Mtile = MBLOCK_TILE/MFMA_M;
	static constexpr index_t mfmak_pack = (KPACK_LANE/(MFMA_K/kblocks));
	//total elements to fetch for WAVE_MTILExKPACK_LANEXNUM_PREFETCHES
	static constexpr index_t total_elements  = mRows*kCols*NUM_PREFETCHES/mfmak_pack;
	static constexpr index_t num_loads = total_elements /(AMD::WAVESIZE * KPACK_LANE);
	static constexpr index_t num_loads_mtile = MBLOCK_TILE/MFMA_M;
	static constexpr index_t num_loads_ktile = NUM_PREFETCHES * (MFMA_K/kblocks) / KPACK_LANE;
	static constexpr index_t regbuf_size = num_loads_ktile*num_loads_mtile;
	//+1 for one for working set
	static constexpr index_t num_buf  = 2;
	static constexpr index_t num_kbuf  = num_buf*NUM_PREFETCHES;

        using regtile_type = MFMA::mfma_regvec<dtype,MFMA_M,kCols>;
	//2 sets of register buffer one for working set and another for
	//prefetch buffer
	regtile_type reg_buf[num_buf*regbuf_size];

        using ld_tile_type = typename vector_type<dtype, KPACK_LANE>::type;
        using ld2_tile_type = typename vector_type<dtype, KPACK_LANE_HALF>::type;
        using ld4_tile_type = typename vector_type<dtype, KPACK_LANE_QUAD>::type;

	
	//FIXME convert 4 with template or derived parameter
	using mfma_src_type = typename vector_type<dtype, MFMA_K/kblocks>::type;

        using ld_inst_type = ds_read<bitvec_width/8>;
        using ld2_inst_type = ds_read<bitvec_width/16>;
        using ld4_inst_type = ds_read<bitvec_width/32>;
	
	static constexpr index_t WAVETHREAD_MASK = (AMD::WAVESIZE)-1;
	static constexpr index_t MFMAM_MASK = MFMA_M -1;
	//starting col/rowid of the Mtile
	static constexpr index_t WAVEM_TID = BLOCKSIZE/WAVE_M;
	static constexpr index_t WID_MASK = WAVE_M -1;
	/**
	static constexpr int colWidth  = prefetch_cnt * (bitvec_width/8/(2*MFMA_K));
	static constexpr int padding_shift_val = (bitvec_width == 128) ? 4 : (bitvec_width == 64) ? 3 : 2;
	static constexpr int num_registers_per_inst = elements_per_inst/(AMD::WAVESIZE * (4/sizeof(dtype))); 
	static constexpr int num_registers = num_registers_per_inst * colWidth * rowHeight;
	**/

	DEVICE constexpr smem_load(void * smem_, index_t base_addr) : smemPtr(smem_), voffset_addr(0), baseAddr(base_addr) {}

	void *smemPtr;
	index_t voffset_addr;
	index_t baseAddr;

	DEVICE constexpr auto hip_lwaoffset()
	{
	    //wave threadIdx 
	    index_t threadidx = threadIdx.x & WAVETHREAD_MASK;
	    //mapping of Midx to thread-id
	    index_t threadMidx =  threadidx & MFMAM_MASK;
	            threadMidx =  threadMidx * KTILE;  //stride by KTILe elements 
            //calculate thread-groups for MFMA_M
	    threadidx = threadidx >>MFMAM_SHIFT_FACTOR; 
	    threadidx = threadidx * KPACK_LANE;
	    threadMidx = threadMidx + threadidx;
            //Mwave tile offset generation 
	    //calculate wave_id
	    threadidx = threadIdx.x >> AMD::WAVESHIFT_FACTOR;
	    threadidx = threadidx % WAVE_M;
	    threadidx = threadidx * (MBLOCK_TILE*KTILE);
	    threadMidx = threadidx + threadMidx;
	    //padding offset adjustment
	    threadMidx = threadMidx * sizeof(dtype);
	    threadidx = threadMidx>>LDS_ROWSHIFT_FACTOR;
	    threadidx = threadidx * (PADDING * sizeof(dtype));
	    threadMidx = threadMidx + threadidx;
	    return threadMidx;
	}

	DEVICE constexpr auto hip_lwboffset()
	{
	    //wave threadIdx 
	    index_t threadidx = threadIdx.x & WAVETHREAD_MASK;
	    //mapping of Midx to thread-id
	    index_t threadMidx =  threadidx & MFMAM_MASK;
	            threadMidx =  threadMidx * KTILE;  //stride by KTILe elements 
            //calculate thread-groups for MFMA_M
	    threadidx = threadidx >>MFMAM_SHIFT_FACTOR; 
	    threadidx = threadidx * KPACK_LANE;
	    threadMidx = threadMidx + threadidx;
            //Nwave tile offset generation 
	    threadidx = threadIdx.x >> AMD::WAVESHIFT_FACTOR;
	    threadidx = threadidx / WAVE_M;
	    threadidx = threadidx * (MBLOCK_TILE*KTILE);
	    threadMidx = threadidx + threadMidx;

	    //padding offset adjustment
	    threadMidx = threadMidx * sizeof(dtype);
	    threadidx = threadMidx>>LDS_ROWSHIFT_FACTOR;
	    threadidx = threadidx * (PADDING * sizeof(dtype));
	    threadMidx = threadMidx + threadidx;
	    return threadMidx;
	}


	// generate write offset for MTILExKTILE in LDS 
	// inline assembly ; compiler is generating wacky code; 
	DEVICE constexpr auto tile_baseoffset()
	{
	    //wave threadIdx 
	    index_t threadidx;
	    //index_t threadidx = threadIdx.x & WAVETHREAD_MASK;
            asm volatile("v_and_b32 %0, %1, %2"
                         : "+v"(threadidx) : "n"(WAVETHREAD_MASK),  "v"(threadIdx.x));
	    //mapping of Midx to thread-id
	    index_t threadMidx;
	    //index_t threadMidx =  threadidx & MFMAM_MASK;
	    //        threadMidx =  threadMidx * KTILE;  //stride by KTILe elements 
            asm volatile("v_and_b32 %0, %1, %2"
                         : "+v"(threadMidx) : "n"(MFMAM_MASK), "v"(threadidx));
            asm volatile("v_mul_lo_u32 %0, %1, %2"
                         : "+v"(threadMidx) : "n"(KTILE), "v"(threadMidx));

            //calculate thread-groups for MFMA_M
	    //threadidx = threadidx >>MFMAM_SHIFT_FACTOR; 
            asm volatile("v_lshrrev_b32 %0, %1, %2"
                         : "+v"(threadidx) : "n"(MFMAM_SHIFT_FACTOR), "v"(threadidx));
	    //threadidx = threadidx * KPACK_LANE;
            asm volatile("v_mul_lo_u32 %0, %1, %2"
                         : "+v"(threadidx) : "n"(KPACK_LANE), "v"(threadidx));
	    //assign MFMA_K idx for thread-group
	    threadMidx = threadMidx + threadidx;

	    return threadMidx;
	}

	//2x2 wave_tiles split MTILE/2 and map it to wave0,wave1
	DEVICE constexpr auto blockid_Moffset(index_t threadMidx)
	{
	    static_assert(MBLOCK_TILE==64);
	    static_assert(num_loads_mtile==2);
            index_t threadidx;
	    //calculate wave_id
	    //threadidx = threadIdx.x >> AMD::WAVESHIFT_FACTOR;
            asm volatile("v_lshrrev_b32 %0, %1, %2"
                        : "+v"(threadidx) : "n"(AMD::WAVESHIFT_FACTOR), "v"(threadIdx.x));
	    //threadidx = threadidx % WAVE_M;
            asm volatile("v_and_b32 %0, %1, %2"
                         : "+v"(threadidx) : "n"(WID_MASK), "v"(threadidx));
	    //threadidx = threadidx * (MBLOCK_TILE*KTILE);
            //asm volatile("v_mul_lo_u32 %0, %1, %2"
            asm volatile("v_mul_u32_u24 %0, %1, %2"
                         : "+v"(threadidx) : "n"(MBLOCK_TILE*KTILE), "v"(threadidx));
	    //threadMidx = threadidx + threadMidx;
            asm volatile("v_add_u32 %0, %1, %2"
                         : "+v"(threadMidx) : "v"(threadidx), "v"(threadMidx));
	    return threadMidx;
	}

	template<index_t wave_m>
	DEVICE constexpr auto shift_factor()
	{
	    if constexpr (wave_m == 2)
		return 1;
	    else if constexpr (wave_m == 4)
		return 2;
	    else if constexpr (wave_m == 8)
		return 3;
	    else if constexpr (wave_m == 16)
		return 4;
	    else
		return 0;
	}

	DEVICE constexpr auto blockid_Noffset(index_t threadMidx)
	{

	    static_assert(MBLOCK_TILE==128);
	    static_assert(num_loads_mtile==4);
            index_t threadidx;
	    //threadidx = threadIdx.x >> AMD::WAVESHIFT_FACTOR;
            asm volatile("v_lshrrev_b32 %0, %1, %2"
                         : "+v"(threadidx) : "n"(AMD::WAVESHIFT_FACTOR), "v"(threadIdx.x));
	    //threadidx = threadidx.x / WAVE_M;
            asm volatile("v_lshrrev_b32 %0, %1, %2"
                         : "+v"(threadidx) : "n"(shift_factor<WAVE_M>()), "v"(threadidx));
	    //threadidx = threadidx * (MBLOCK_TILE*KTILE);
            asm volatile("v_mul_u32_u24 %0, %1, %2"
                         : "+v"(threadidx) : "n"(MBLOCK_TILE*KTILE), "v"(threadidx));
	    //threadMidx = threadidx + threadMidx;
            asm volatile("v_add_u32 %0, %1, %2"
                         : "+v"(threadMidx) : "v"(threadidx), "v"(threadMidx));
	    return threadMidx;
	}

	DEVICE constexpr auto padding_offset(index_t threadMidx)
	{
	    //threadMidx = threadMidx * sizeof(dtype);
            asm volatile("v_mul_lo_u32 %0, %1, %2"
                         : "+v"(threadMidx) : "n"(sizeof(dtype)), "v"(threadMidx));
	    index_t threadidx;
	    //threadidx = threadMidx>>LDS_ROWSHIFT_FACTOR;
            asm volatile("v_lshrrev_b32 %0, %1, %2"
                         : "+v"(threadidx) : "n"(LDS_ROWSHIFT_FACTOR), "v"(threadMidx));

	    //threadidx = threadidx * (PADDING * sizeof(dtype));
            asm volatile("v_mul_lo_u32 %0, %1, %2"
                         : "+v"(threadidx) : "n"(PADDING*sizeof(dtype)), "v"(threadidx));
	    //threadMidx = threadMidx + threadidx;
            asm volatile("v_add_u32 %0, %1, %2"
                         : "+v"(threadMidx) : "v"(threadidx), "v"(threadMidx));
	    return threadMidx;
	}


	DEVICE constexpr auto k_offset(index_t pIdx, index_t kIdx) //kIdx = gemm unroll loop iteration index
	{
	    return ((sizeof(dtype)*pIdx*mfmak_pack*MFMA_K)+(kIdx*MFMA_K*sizeof(dtype)));
	}
	DEVICE constexpr auto m_offset(index_t i_issue)
	{
	    return (i_issue * MFMA_M * KTILE * sizeof(dtype) + (((i_issue * MFMA_M * KTILE * sizeof(dtype))>>LDS_ROWSHIFT_FACTOR)*(PADDING*sizeof(dtype))));
	}

	DEVICE constexpr auto lrdm_offset()
	{
#if USE_INLINEASM_OFFSET_GEN
            __builtin_amdgcn_sched_barrier(0);
	    voffset_addr = tile_baseoffset();
	    voffset_addr = blockid_Moffset(voffset_addr);
	    voffset_addr = padding_offset(voffset_addr);
            __builtin_amdgcn_sched_barrier(0);
#else
	    voffset_addr = hip_lwaoffset();
#endif

	}
	DEVICE constexpr auto lrdn_offset()
	{
#if USE_INLINEASM_OFFSET_GEN
            __builtin_amdgcn_sched_barrier(0);
	    voffset_addr = tile_baseoffset();
	    voffset_addr = blockid_Noffset(voffset_addr);
	    voffset_addr = padding_offset(voffset_addr);
            __builtin_amdgcn_sched_barrier(0);
#else
	    voffset_addr = hip_lwboffset();
#endif
	}

	DEVICE constexpr auto bufIndex(index_t kIdx, index_t mIdx)
	{
	   return ((((kIdx%num_kbuf)/mfmak_pack)*regbuf_size) + mIdx + num_loads_mtile*(((kIdx%NUM_PREFETCHES)/mfmak_pack)%num_loads_ktile));
        }
	template<index_t read_width=128>
	DEVICE constexpr auto readAll(index_t kIdx) // kIdx =  unroll loop Kidx
	{
	    if constexpr (bitvec_width == read_width) {
                constexpr_for<0, num_loads_ktile, 1>{}([&](auto k_idx){
                    constexpr_for<0, num_loads_mtile, 1>{}([&](auto m_idx){
                        ld_inst_type{}(smemPtr,
                            reg_buf[(((kIdx%num_kbuf)/mfmak_pack)*regbuf_size)+k_idx*num_loads_mtile+m_idx].template to_varray<ld_tile_type>(0),
			    voffset_addr,
                            (m_offset(m_idx)+k_offset(k_idx,kIdx)));
	            });
	        });
            }
            else if constexpr (read_width == (bitvec_width/2)) {
                constexpr_for<0, num_loads_ktile, 1>{}([&](auto k_idx){
                    constexpr_for<0, num_loads_mtile, 1>{}([&](auto m_idx){
                        constexpr_for<0, 2, 1>{}([&](auto v_idx){
                            ld2_inst_type{}(smemPtr,
                                //reg_buf[(((kIdx%num_kbuf)/mfmak_pack)*regbuf_size)+k_idx*num_loads_mtile+m_idx].template to_varray<ld2_tile_type>(v_idx),
                                reg_buf[(((kIdx%num_kbuf)/mfmak_pack)*regbuf_size)+k_idx*num_loads_mtile+m_idx].template to_varray<ld_tile_type>(v_idx),
			        voffset_addr,
                                (m_offset(m_idx)+k_offset(k_idx,kIdx)+v_idx*(read_width/8)));
	   	        });
                    });
                });
            }
            else if constexpr (read_width == (bitvec_width/4)) { //FIXME:: review this
                constexpr_for<0, num_loads_ktile, 1>{}([&](auto k_idx){
                    constexpr_for<0, num_loads_mtile, 1>{}([&](auto m_idx){
                        constexpr_for<0, 4, 1>{}([&](auto v_idx){
                            ld4_inst_type{}(smemPtr,
                                //reg_buf[(((kIdx%num_kbuf)/mfmak_pack)*regbuf_size)+k_idx*num_loads_mtile+m_idx].template to_varray<ld4_tile_type>(v_idx),
                                reg_buf[(((kIdx%num_kbuf)/mfmak_pack)*regbuf_size)+k_idx*num_loads_mtile+m_idx].template to_varray<ld_tile_type>(v_idx),
			        voffset_addr,
                                (m_offset(m_idx)+k_offset(k_idx,kIdx)+v_idx*(read_width/8)));
	   	        });
                    });
                });
            }
        }
	template<typename T, index_t read_width=128>
        //mIdx block iteration index, kIdx = KTILE/MFMA_K iteration index (prefetch index)
	DEVICE constexpr auto read(index_t mIdx,index_t kIdx)
	{
	    if constexpr (bitvec_width == read_width) {
                ld_inst_type{}(smemPtr,
                        reg_buf[bufIndex(kIdx,mIdx)].template to_varray<T>(0),
			voffset_addr,
                        m_offset(mIdx)+kIdx*MFMA_K*sizeof(dtype));
	    }
            else if constexpr (read_width == (bitvec_width/2)) {
		//FIXME: we need index to bit_vec_width array for loading with smaller vec_width
                ld2_inst_type{}(smemPtr,
                        //reg_buf[bufIndex(kIdx)+(kIdx%mfmak_pack)*num_loads_mtile+mIdx].template to_varray<T>(kIdx%mfmak_pack),
                        reg_buf[bufIndex(kIdx,mIdx)].template to_varray<T>(kIdx%mfmak_pack),
			voffset_addr,
                        m_offset(mIdx)+(kIdx)*MFMA_K*sizeof(dtype));
	    }
            else if constexpr (read_width == (bitvec_width/2)) {
		//FIXME: we need index to bit_vec_width array for loading with smaller vec_width
                ld4_inst_type{}(smemPtr,
                        //reg_buf[bufIndex(kIdx)+(kIdx%mfmak_pack)*num_loads_mtile+mIdx].template to_varray<T>(kIdx%(mfmak_pack*2)),
                        reg_buf[bufIndex(kIdx,mIdx)].template to_varray<T>(kIdx%(mfmak_pack*2)),
			voffset_addr,
                        m_offset(mIdx)+(kIdx)*MFMA_K*sizeof(dtype));
            }
        }

	template<index_t mIdx>
	//unroll Kloop idx
	DEVICE constexpr auto & get(index_t kIdx)
	{
           //static_assert( mIdx % rowHeight_Mtile);
	   return reg_buf[bufIndex(kIdx,mIdx)].template to_varray<mfma_src_type>(kIdx%mfmak_pack);
	}

        template<typename vec_type, index_t mIdx>
        DEVICE constexpr auto & as(index_t kIdx)
        {
	   return reg_buf[bufIndex(kIdx,mIdx)].template to_varray<vec_type>(kIdx%mfmak_pack);
        }
};
