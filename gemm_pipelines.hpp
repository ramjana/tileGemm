#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdlib.h>
#include <math.h>
#include <stdio.h>

#include "primitives.hpp"

//FIXME add template parameter for hardware parameters
//      LDS_BUFFER (1,2)

template<index_t M_REPEAT_, index_t N_REPEAT_, index_t K_REPEAT_, index_t K_PER_BLOCK_,typename mfma_inst_,typename SLD_A_, typename SLD_B_, typename SST_A_, typename SST_B_, typename GLD_A_, typename GLD_B_, index_t NUM_LR_PREFETCHES_=2, index_t NUM_GR_PREFETCHES_=1,  index_t load_bitvec=128,index_t store_bitvec=128>
struct gemm_pipeline_experimental {
    using mfma_inst = remove_cvref_t<mfma_inst_>;
    using SLD_A = remove_cvref_t<SLD_A_>;
    using SLD_B = remove_cvref_t<SLD_B_>;
    using SST_A = remove_cvref_t<SST_A_>;
    using SST_B = remove_cvref_t<SST_B_>;
    using GLD_A = remove_cvref_t<GLD_A_>;
    using GLD_B = remove_cvref_t<GLD_B_>;
    static constexpr index_t  num_gloads_a = GLD_A::num_loads_per_wave;
    static constexpr index_t  num_gloads_b = GLD_B::num_loads_per_wave;
    static constexpr index_t  num_lloads_a = SLD_A::num_loads;
    static constexpr index_t  num_lloads_b = SLD_B::num_loads;
    using dtype = typename SST_A::dtype;
    //number of MFMA_K fetch/stored per instruction 
    static constexpr index_t  dsstore_kpack_lane = store_bitvec/(8*sizeof(dtype));
    static constexpr index_t  dsload_kpack_lane = SLD_A::mfmak_pack;
    static constexpr index_t  num_lstores_a = SST_A::num_writes * SST_A::KPACK_LANE / dsstore_kpack_lane;
    static constexpr index_t  num_lstores_b = SST_B::num_writes * SST_B::KPACK_LANE / dsstore_kpack_lane;
    static constexpr index_t  DSSTORE_WIDTH = store_bitvec/(8);
    static constexpr index_t  DSISSUE_LATENCY = 8;
    static constexpr index_t  GLDISSUE_LATENCY = 16;
    static constexpr index_t  VEC_LATENCY = 4;
    static constexpr index_t  SCALAR_LATENCY = 4;
    static constexpr index_t  LDS_LATENCY = 48; //approximate
    static constexpr index_t  LDS_BWIDTH = 128; //lds bandwidth
    static constexpr index_t  numLRPerMFMA  = (mfma_inst::inst_latency - mfma_inst::issue_latency) / DSISSUE_LATENCY;
    static constexpr index_t  numGRPerMFMA  = 1; //true for both 32x32 / 16x16
    static constexpr index_t  numLRGRPerMFMA  = (mfma_inst::inst_latency - mfma_inst::issue_latency) / (GLDISSUE_LATENCY+DSISSUE_LATENCY); //true for both 32x32 / 16x16
    static constexpr index_t  numScalarPerMFMA  = (mfma_inst::inst_latency - mfma_inst::issue_latency) / SCALAR_LATENCY; //true for both 32x32 / 16x16
    static constexpr index_t  numVecPerMFMA  = (mfma_inst::inst_latency - mfma_inst::issue_latency) / VEC_LATENCY; //true for both 32x32 / 16x16
    static constexpr auto LoopIters = K_PER_BLOCK_ / mfma_inst::k;
    static constexpr auto PrefetchIters = LoopIters / NUM_LR_PREFETCHES_;

    using  ds_tile_type = typename  SST_A::st2_tile_type;
    using  ld_tile_type = typename SLD_A::ld_tile_type;
    using  st_tile_type = typename SST_A::st_tile_type;
    using  dtype_a = typename SST_A::dtype;
    using  dtype_b = typename SST_B::dtype;

    static_assert(sizeof(dtype_a) == sizeof(dtype_b));

    static constexpr auto numMFMAPerIter = N_REPEAT_*M_REPEAT_;
    static constexpr auto MFMA_32_CYCLES = 32;
    static constexpr auto MFMA_16_CYCLES = 16;
    static constexpr auto BUFFERLOAD_CYCLES = 16;
    static constexpr auto DSLOAD_CYCLES = 8;
    //calculate #mfmas for next loop LR
    //based on issue latency (not optimal)
    static constexpr auto num_xdls = N_REPEAT_*M_REPEAT_;
    static constexpr auto numMFMAForLR =  ((num_lloads_a + num_lloads_b)/numLRPerMFMA);
    static constexpr auto tailLR = ((num_lloads_a + num_lloads_b) % numLRPerMFMA == 0) ? 0 : 1;
    static constexpr auto LDSLatencyMFMA = (LDS_LATENCY / mfma_inst::inst_latency);  // + 1;  add +1 for mfma_32_32
    static constexpr auto numMFMAForNextLoopLR_Issue = numMFMAForLR+tailLR+LDSLatencyMFMA;

    //using memtile_type = memtile<dtype,16,32>;

    //based on LDS BW calculation (optimal)
    //FIXME: Use NUM_PREFETCHES =1 for nextLoopPrefetch to give more cycles to global load+ds_write
    //FIXME:: 4=num_waves pass BLOCKSIZE or derived num_waves
    static constexpr auto tileA_bytes= M_REPEAT_*mfma_inst::m*NUM_LR_PREFETCHES_*mfma_inst::k*sizeof(dtype_a)*4;
    static constexpr auto tileB_bytes = N_REPEAT_*mfma_inst::m*NUM_LR_PREFETCHES_*mfma_inst::k*sizeof(dtype_b)*4;
    static constexpr auto numMFMAForNextLoopLR_BW = (tileA_bytes+tileB_bytes)/(LDS_BWIDTH * mfma_inst::inst_latency) + LDSLatencyMFMA;

    static constexpr auto numMFMAForNextLoopLR = (numMFMAForNextLoopLR_Issue > numMFMAForNextLoopLR_BW) ? numMFMAForNextLoopLR_Issue : numMFMAForNextLoopLR_BW;
    static constexpr auto numMFMAForLw = num_lstores_a + num_lstores_b;
    static constexpr auto numMFMAForGR = num_gloads_a + num_gloads_b;

    static constexpr auto numMFMAdssync_nextPR = numMFMAForNextLoopLR + numMFMAForLw + 3; //s_barrier + space between sync and ds_write
    static constexpr auto numItersRequired = (numMFMAdssync_nextPR/numMFMAPerIter);
    static constexpr auto tailAddend =  ((numMFMAdssync_nextPR%numMFMAPerIter) == 0) ? 0 : 1;

    static_assert(numItersRequired == 2);


    // work backwards fron next loop LR - s_barrier - ds_writes - current LR(if any)
    // add 1 mfma cycles between s_barrier and ds_writes  , s_barrier and next LR
    // FIXME:: calculate STORE ISSUE cycles and calculate
    static constexpr auto NextLoopLRStartIdx  = numMFMAPerIter*(numItersRequired + tailAddend) - numMFMAForNextLoopLR;
    static constexpr auto barrierMfmaIdx = NextLoopLRStartIdx - 1; //preferably 2 
    static constexpr auto spacebetweenLwEndandBarrier = 1; //make this template parameter 
    static constexpr auto lwEndMfmaIdx = barrierMfmaIdx - spacebetweenLwEndandBarrier;
    static constexpr auto lwStartMfmaIdx = (lwEndMfmaIdx - numMFMAForLw) < 0 ? 0 : (lwEndMfmaIdx - numMFMAForLw);

    static constexpr auto lwgrStartMfmaIdx = (lwEndMfmaIdx - (numMFMAForLw+numMFMAForGR)) < 0 ? 0 : (lwEndMfmaIdx - (numMFMAForLw+numMFMAForGR));

    static constexpr auto LrPrEndUidx = (PrefetchIters -2); //Next UIter is accounted in last KIter

    static constexpr auto lwgr_StartUidx = (NUM_GR_PREFETCHES_ > 1) ? lwgrStartMfmaIdx/num_xdls : lwStartMfmaIdx / num_xdls;
    
 

    char * smem;
    index_t lds_b_offset;
    GLD_A & gld_a;
    GLD_B & gld_b;

    DEVICE constexpr gemm_pipeline_experimental(
                            char * smem_,
                            index_t lds_b_offset_,
                            GLD_A_ & gld_a_,
                            GLD_B_ & gld_b_) :
                    smem(smem_),
                    lds_b_offset(lds_b_offset_),
                    gld_a(gld_a_),
                    gld_b(gld_b_){}

    template<typename karg_>
    static constexpr bool is_applicable(const karg_ & /*karg*/ ) { return true; }

    template<typename ACC_BUF_>
    DEVICE void operator()(ACC_BUF_ & acc_buf, index_t k_iters)
    {

	//global load address:: tile offset calculation
        auto sst_a = SST_A{smem, 0};
        auto sst_b = SST_B{smem, lds_b_offset};
        auto sld_a = SLD_A{smem,0};
        auto sld_b = SLD_B{smem,lds_b_offset};
	using ld_tile_type = typename SLD_A::ld_tile_type;
	using st_tile_type = typename SST_A::st_tile_type;
	
	//tile setup & offset generation for global & local mem ops
        __builtin_amdgcn_sched_barrier(0);
	sld_a.lrdm_offset();
	sld_b.lrdn_offset();
	gld_a.gld_offset();
	gld_b.gld_offset();

	sst_a.lwa_offset();
	sst_b.lwa_offset();
        __builtin_amdgcn_sched_barrier(0);

        __builtin_amdgcn_sched_barrier(0);
	gld_a.prefetch();
	gld_b.prefetch();
	gld_a.bufPtr_inc(K_PER_BLOCK_);
	gld_b.bufPtr_inc(K_PER_BLOCK_);
        clear(acc_buf);

	using dtype_a = typename GLD_A_::dtype;
	using dtype_b = typename GLD_B_::dtype;

        __builtin_amdgcn_sched_barrier(0);
        global_fence(gld_a.num_loads_per_wave);
        sst_a.writeAll(gld_a.data_buf);
        global_fence(0);
        sst_b.writeAll(gld_b.data_buf);
	local_fence(0);
	wave_barrier();
        __builtin_amdgcn_sched_barrier(0);

	sld_a.template readAll<load_bitvec>(0);
	sld_b.template readAll<load_bitvec>(0);
        __builtin_amdgcn_sched_barrier(0);

        for(auto i_k = 1; i_k < k_iters; i_k++) {
            gemm_unroll(acc_buf, gld_a, gld_b, sld_a, sld_b, sst_a, sst_b);
	}
        gemm_noloadloop(acc_buf, sld_a, sld_b);
    }
    template<typename ACC_BUF_>
    DEVICE void gemm_unroll(ACC_BUF_ & acc_buf, GLD_A & gld_iter_a, GLD_B & gld_iter_b, SLD_A & sld_iter_a, SLD_B & sld_iter_b, SST_A & sst_iter_a, SST_B & sst_iter_b)
    {
        using acc_type = typename ACC_BUF_::data_type;
        using acc_t = typename vector_type<acc_type, mfma_inst::num_elements_c>::type;
	using dtype_a = typename GLD_A::dtype;
	using dtype_b = typename GLD_B::dtype;
	//static constexpr auto num_xdls = N_REPEAT_*M_REPEAT_;
	static constexpr auto num_glds = num_gloads_a + num_gloads_b;
        static constexpr auto uInc   = (num_glds > num_xdls) ? 2 : 1;

	//number of iters per Read 
	static constexpr auto numItersPerRead = SLD_A::mfmak_pack;
	//number of iters for Local PR
	static constexpr auto numItersLocalPR = (LoopIters / numItersPerRead) - (NUM_LR_PREFETCHES_% LoopIters) + 1; 

	//unroll loop
	//single global prefetch
	constexpr_for<0, LoopIters, uInc>{}([&](auto uIdx){
	     if constexpr(uIdx == 0) {
	         if (NUM_GR_PREFETCHES_ ==1) {
	             gemm_iter_xdl_lr_gr<ACC_BUF_,0>(acc_buf, gld_iter_a, gld_iter_b, sld_iter_a, sld_iter_b);
                 }
		 else {
	             gemm_iter_xdl_lr<ACC_BUF_,0>(acc_buf, sld_iter_a, sld_iter_b);
		}
	     }
             else if constexpr (uIdx <= LrPrEndUidx){
		 gemm_iter_xdl_lr<ACC_BUF_,uIdx>(acc_buf,sld_iter_a,sld_iter_b);
	     }
	     else if constexpr (uIdx < lwgr_StartUidx) { 
		 gemm_iter_xdl<ACC_BUF_,uIdx,1>(acc_buf,sld_iter_a,sld_iter_b);
             }
	     else {
	         if (NUM_GR_PREFETCHES_ ==1) {
	             gemm_iter_lw_sync_lr_xdl<ACC_BUF_,uIdx,(LoopIters-(numItersRequired + tailAddend))>(acc_buf,gld_iter_a,gld_iter_b,sld_iter_a,sld_iter_b,sst_iter_a,sst_iter_b);
		 }
		 else {
	             gemm_iter_lw_gr_sync_lr_xdl<ACC_BUF_,uIdx,(LoopIters-(numItersRequired + tailAddend))>(acc_buf,gld_iter_a,gld_iter_b,sld_iter_a,sld_iter_b,sst_iter_a,sst_iter_b);
		 }
	     }
	});
    }

    template<typename ACC_BUF_>
    DEVICE void gemm_noloadloop(ACC_BUF_ & acc_buf, SLD_A & sld_iter_a, SLD_B & sld_iter_b)
    {
        using acc_type = typename ACC_BUF_::data_type;
        using acc_t = typename vector_type<acc_type, mfma_inst::num_elements_c>::type;
	using dtype_a = typename GLD_A::dtype;
	using dtype_b = typename GLD_B::dtype;
	//static constexpr auto num_xdls = N_REPEAT_*M_REPEAT_;
	static constexpr auto num_glds = num_gloads_a + num_gloads_b;

	//number of iters per Read 
	static constexpr auto numItersPerRead = SLD_A::mfmak_pack;
	//number of iters for Local PR
	static constexpr auto numItersLocalPR = (LoopIters / numItersPerRead) - (NUM_LR_PREFETCHES_%LoopIters) + 1; 

	//no globaload loop
	constexpr_for<0, LoopIters, 1>{}([&](auto uIdx){
             if constexpr ((uIdx+1)*NUM_LR_PREFETCHES_ < LoopIters){
		 gemm_iter_xdl_lr<ACC_BUF_,uIdx>(acc_buf,sld_iter_a,sld_iter_b);
	     }
	     else { 
		 gemm_iter_xdl<ACC_BUF_,uIdx,1>(acc_buf,sld_iter_a,sld_iter_b);
             }
	});
    }


    template<typename ACC_BUF_, index_t uIdx>
    DEVICE void gemm_iter_xdl_lr_gr_hip(ACC_BUF_ & acc_buf, GLD_A & gld_iter_a, GLD_B & gld_iter_b, SLD_A & sld_iter_a, SLD_B & sld_iter_b)
    {
        auto mfma = mfma_inst{};
 
        using acc_type = typename ACC_BUF_::data_type;
        using acc_t = typename vector_type<acc_type, mfma_inst::num_elements_c>::type;
	using ld_tile_type = typename SLD_A::ld_tile_type;
	constexpr auto max_iters = (uIdx+1) > PrefetchIters ? PrefetchIters : (uIdx+1);
	constexpr auto issued_lrd_a = ((max_iters*NUM_LR_PREFETCHES_)/dsload_kpack_lane)*num_lloads_a;
	constexpr auto issued_lrd_b = ((max_iters*NUM_LR_PREFETCHES_)/dsload_kpack_lane)*num_lloads_b;
	constexpr auto recd_lrd_a = ((uIdx/dsload_kpack_lane) + 1)*num_lloads_a;
	constexpr auto recd_lrd_b = ((uIdx/dsload_kpack_lane) + 1)*num_lloads_b;
	constexpr auto issued_lrd = issued_lrd_a+issued_lrd_b;
	constexpr auto recd_lrd = recd_lrd_a+recd_lrd_b;
	//constexpr auto num_xdls = N_REPEAT_*M_REPEAT_;
        __builtin_amdgcn_sched_barrier(0);
	local_fence(issued_lrd - recd_lrd);
	gld_a.prefetch();
	gld_b.prefetch();
	gld_a.bufPtr_inc(K_PER_BLOCK_);
	gld_b.bufPtr_inc(K_PER_BLOCK_);
	sld_iter_a.template readAll<load_bitvec>((uIdx+1)*NUM_LR_PREFETCHES_);
	sld_iter_b.template readAll<load_bitvec>((uIdx+1)*NUM_LR_PREFETCHES_);
	constexpr_for<0, num_xdls, 1>{}([&](auto Idx){
	    constexpr auto mIdx = Idx % M_REPEAT_;
	    constexpr auto nIdx = Idx / M_REPEAT_;
	    mfma(sld_iter_a.template get<mIdx>(uIdx), sld_iter_b.template get<nIdx>(uIdx), acc_buf.template to_varray<acc_t>()[nIdx*M_REPEAT_+mIdx], bool_const<true>{});
        });
    }

    //FIXME  iter0 is fixed template with globallod,ds load, xdl 
    //       support required for any transformation  ops on XDL elements 
    template<typename ACC_BUF_, index_t uIdx>
    DEVICE void gemm_iter_xdl_lr_gr(ACC_BUF_ & acc_buf, GLD_A & gld_iter_a, GLD_B & gld_iter_b, SLD_A & sld_iter_a, SLD_B & sld_iter_b)
    {
        auto mfma = mfma_inst{};
 
        using acc_type = typename ACC_BUF_::data_type;
        using acc_t = typename vector_type<acc_type, mfma_inst::num_elements_c>::type;
	using ld_tile_type = typename SLD_A::ld_tile_type;
	//constexpr auto num_xdls = N_REPEAT_*M_REPEAT_;
	constexpr auto num_glds = num_gloads_a + num_gloads_b;
	constexpr auto num_llds = num_lloads_a + num_lloads_b;
	constexpr auto numIters = (num_glds > num_xdls) ? num_glds : num_xdls;
	// number of MFMAs for Local PR
	//approximate latency model;
	//FIXME: using constexpr function tracking inst_latency  
	constexpr auto numMFMAForLRA = (num_lloads_a / numLRPerMFMA) + 1;
	constexpr auto numMFMAForLRB = (num_lloads_b / numLRPerMFMA) + 1;
	constexpr auto numMFMAForLR = ((num_lloads_a + num_lloads_b) / numLRPerMFMA) + 1;
	constexpr auto numMFMAForGRA = (num_gloads_a / numGRPerMFMA); 
	constexpr auto numMFMAForGRB = (num_gloads_b / numGRPerMFMA); 
	///2 for both 16x16, 32x32; for 16x16 there would be 12 cycles scheduling loss for every MFMA
	constexpr auto numMFMAForLR_GR_A = (num_gloads_a + num_lloads_a) / 2;  //best we can do 
	constexpr auto numMFMAForLR_GR_B = (num_gloads_b + num_lloads_b) / 2;

	//start-end index for non mfma instructions
	//FIXME:: clean up bit in terms of startIdx and endIdx`
	constexpr  auto lraStartMfmaIdx = 0;
	constexpr  auto lraEndMfmaIdx = numMFMAForLRA;
	constexpr  auto lrbStartMfmaIdx = lraEndMfmaIdx;
	constexpr  auto lrbEndMfmaIdx = lraEndMfmaIdx+numMFMAForLRB;

	constexpr  auto graStartMfmaIdx = lrbEndMfmaIdx;
	constexpr  auto graEndMfmaIdx = graStartMfmaIdx + numMFMAForGRA;
	constexpr  auto grbStartMfmaIdx = graEndMfmaIdx;
	constexpr  auto grbEndMfmaIdx = graEndMfmaIdx+numMFMAForGRB;

	constexpr  auto lr_gr_aStartMfmaIdx = 0;
	constexpr  auto lr_gr_graEndMfmaIdx = lr_gr_aStartMfmaIdx + num_gloads_a;
	constexpr  auto lr_gr_lraEndMfmaIdx = lr_gr_aStartMfmaIdx + num_lloads_a;
	constexpr  auto lr_gr_grbStartMfmaIdx = lr_gr_graEndMfmaIdx;
	constexpr  auto lr_gr_lrbStartMfmaIdx = lr_gr_lraEndMfmaIdx;
	constexpr  auto lr_gr_lrbEndMfmaIdx = lr_gr_lrbStartMfmaIdx + num_lloads_b;
	constexpr  auto lr_gr_grbEndMfmaIdx = lr_gr_grbStartMfmaIdx + num_gloads_b;

	constexpr auto max_iters = (uIdx+1) > PrefetchIters ? PrefetchIters : (uIdx+1);
	constexpr auto issued_lrd_a = ((max_iters*NUM_LR_PREFETCHES_)/dsload_kpack_lane)*num_lloads_a;
	constexpr auto issued_lrd_b = ((max_iters*NUM_LR_PREFETCHES_)/dsload_kpack_lane)*num_lloads_b;
	constexpr auto recd_lrd_a = ((uIdx/dsload_kpack_lane) + 1)*num_lloads_a;
	constexpr auto recd_lrd_b = ((uIdx/dsload_kpack_lane) + 1)*num_lloads_b;
	constexpr auto issued_lrd = issued_lrd_a+issued_lrd_b;
	constexpr auto recd_lrd = recd_lrd_a+recd_lrd_b;
        __builtin_amdgcn_sched_barrier(0);
	local_fence(issued_lrd - recd_lrd);
	constexpr_for<0, numIters, 1>{}([&](auto Idx){
	    constexpr auto mIdx = Idx % M_REPEAT_;
	    constexpr auto nIdx = Idx / M_REPEAT_;

	    if constexpr (Idx < num_xdls){
	        mfma(sld_iter_a.template get<mIdx>(uIdx), sld_iter_b.template get<nIdx>(uIdx), acc_buf.template to_varray<acc_t>()[nIdx*M_REPEAT_+mIdx], bool_const<true>{});
	    }
            auto issue_gr_lr = [&] {
	        if constexpr (numLRGRPerMFMA != 0) {
	            if constexpr (Idx >= lr_gr_aStartMfmaIdx && Idx < lr_gr_graEndMfmaIdx) {
		        gld_iter_a.load(Idx-lr_gr_aStartMfmaIdx);
		    }
		    else if constexpr (Idx >= lr_gr_grbStartMfmaIdx && Idx < lr_gr_grbEndMfmaIdx)  {
		        gld_iter_b.load(Idx-lr_gr_grbStartMfmaIdx);
		    }
	            if constexpr (Idx >= lr_gr_aStartMfmaIdx && Idx < lr_gr_lraEndMfmaIdx) {
		        sld_iter_a.template read<ld_tile_type>(Idx-lr_gr_aStartMfmaIdx,NUM_LR_PREFETCHES_%LoopIters); 
		    }
		    else if constexpr (Idx >= lr_gr_lrbStartMfmaIdx && Idx < lr_gr_lrbEndMfmaIdx) {
		        sld_iter_b.template read<ld_tile_type>(Idx-lr_gr_lrbStartMfmaIdx,NUM_LR_PREFETCHES_%LoopIters); 
		    }
	    }};
            auto issue_gr_lr_a = [&] { 
	        if constexpr (numLRGRPerMFMA != 0) {
	            if constexpr (Idx >= lr_gr_aStartMfmaIdx && Idx < lr_gr_graEndMfmaIdx) {
		        gld_iter_a.load(Idx-lr_gr_aStartMfmaIdx);
		    }
	            if constexpr (Idx >= lr_gr_aStartMfmaIdx && Idx < lr_gr_lraEndMfmaIdx) {
		        sld_iter_a.template read<ld_tile_type>(Idx-lr_gr_aStartMfmaIdx,NUM_LR_PREFETCHES_%LoopIters); 
		    }
	    }};
            auto issue_gr_lr_b = [&] { 
	        if constexpr (numLRGRPerMFMA != 0) {
		    if constexpr (Idx >= lr_gr_grbStartMfmaIdx && Idx < lr_gr_grbEndMfmaIdx)  {
		        gld_iter_b.load(Idx-lr_gr_grbStartMfmaIdx);
		    }
		    if constexpr (Idx >= lr_gr_lrbStartMfmaIdx && Idx < lr_gr_lrbEndMfmaIdx) {
		        sld_iter_b.template read<ld_tile_type>(Idx-lr_gr_lrbStartMfmaIdx,NUM_LR_PREFETCHES_%LoopIters); 
		    }
	    }};
            auto issue_gr_a = [&] { 
	        if constexpr (numLRGRPerMFMA == 0) {
	            if constexpr (Idx >= graStartMfmaIdx && Idx < (numMFMAForGRA + graStartMfmaIdx)) {
		        gld_iter_a.load(Idx-graStartMfmaIdx);
		    }
	    }};
            auto issue_gr_b = [&] { 
	        if constexpr (numLRGRPerMFMA == 0) {
		    if constexpr ( Idx >= (graStartMfmaIdx +numMFMAForGRA) && (Idx < (numMFMAForGRA+numMFMAForGRB)))  {
		        gld_iter_b.load(Idx-(lr_gr_aStartMfmaIdx + numMFMAForGRA));
		    }
	    }};
            auto issue_lr_a = [&] {
	        if constexpr (numLRGRPerMFMA == 0) {
	            if constexpr (Idx >= lraStartMfmaIdx && Idx < (numMFMAForLRA + lraStartMfmaIdx)) {
		        sld_iter_a.template read<ld_tile_type>(Idx-lraStartMfmaIdx,NUM_LR_PREFETCHES_%LoopIters); 
		    }
	    }};
            auto issue_lr_b = [&] { 
	        if constexpr (numLRGRPerMFMA == 0) {
		    if constexpr (Idx >= (lraStartMfmaIdx + numMFMAForLRA) && Idx < (lraStartMfmaIdx + numMFMAForLRA + numMFMAForLRB)) {
		        sld_iter_b.template read<ld_tile_type>(Idx-lraEndMfmaIdx,NUM_LR_PREFETCHES_%LoopIters); 
		    }
	    }};

	    issue_gr_lr_a();
	    issue_gr_lr_b();
	    issue_gr_a();
	    issue_gr_b();
	    issue_lr_a(); //fetch LR after GR when NUM_PREFETCH>1 case
	    issue_lr_b(); // reverse order based on LDS BW cycles + latency < #XDL latency
        });
	gld_a.bufPtr_inc(K_PER_BLOCK_);
	gld_b.bufPtr_inc(K_PER_BLOCK_);
        __builtin_amdgcn_sched_barrier(0);
    }

    //global prefetch=1 pairing iter0&iter1
    template<typename ACC_BUF_>
    DEVICE void gemm_iter01(ACC_BUF_ & acc_buf, GLD_A & gld_iter_a, GLD_B & gld_iter_b, SLD_A & sld_iter_a, SLD_B & sld_iter_b, SST_A & sst_iter_a, SST_B & sst_iter_b)
    {
        auto mfma = mfma_inst{};
 
        using acc_type = typename ACC_BUF_::data_type;
        using acc_t = typename vector_type<acc_type, mfma_inst::num_elements_c>::type;
	//constexpr auto num_xdls = N_REPEAT_*M_REPEAT_*2;
	constexpr auto num_glds = num_gloads_a + num_gloads_b;
	constexpr auto num_llds = num_lloads_a + num_lloads_b;

        __builtin_amdgcn_sched_barrier(0);
	constexpr_for<0, num_xdls, 1>{}([&](auto Idx){
	    constexpr auto kIdx = Idx / (M_REPEAT_*N_REPEAT_);
	    constexpr auto mnIdx = Idx % (M_REPEAT_*N_REPEAT_);
	    constexpr auto mIdx = mnIdx % M_REPEAT_;
	    constexpr auto nIdx = mnIdx / M_REPEAT_;
	    if constexpr (Idx < num_xdls){
	        mfma(sld_iter_a.template get<mIdx,kIdx>(), sld_iter_b.template get<nIdx,kIdx>(), acc_buf.template to_varray<acc_t>()[nIdx*M_REPEAT_+mIdx], bool_const<true>{});
	    }
	    if constexpr (Idx < num_gloads_a){
		gld_a.load(Idx);
	        if constexpr (Idx < num_lloads_a) {
		    sld_iter_a.read(mIdx,(kIdx+1)*NUM_LR_PREFETCHES_);
	        }
	        else if constexpr (Idx < (num_lloads_a+num_lloads_b)) {
	            sld_iter_b.read(nIdx,(kIdx+1)*NUM_LR_PREFETCHES_);
	        }
	    }
	    else if constexpr (Idx < (num_glds)) { 
		gld_b.load(Idx-num_gloads_a);
	        if constexpr (Idx < num_lloads_a) {
		    sld_iter_a.read(mIdx,(kIdx+1)*NUM_LR_PREFETCHES_);
	        }
	        else if constexpr (Idx < (num_lloads_a+num_lloads_b)) {
	            sld_iter_b.read(nIdx,(kIdx+1)*NUM_LR_PREFETCHES_);
	        }
	    }
	    else {
	        if constexpr (Idx < (num_lloads_a+num_lloads_b)) {
		    sld_iter_a.read(mIdx,(kIdx+1)*NUM_LR_PREFETCHES_);
	            sld_iter_b.read(nIdx,(kIdx+1)*NUM_LR_PREFETCHES_);
	        }
	    }
        });
        __builtin_amdgcn_sched_barrier(0);
    }

    template<typename ACC_BUF_, index_t uIdx, index_t numIters=1>
    DEVICE void gemm_iter_xdl(ACC_BUF_ & acc_buf, SLD_A & sld_iter_a, SLD_B & sld_iter_b)
    {
        auto mfma = mfma_inst{};
 
        using acc_type = typename ACC_BUF_::data_type;
        using acc_t = typename vector_type<acc_type, mfma_inst::num_elements_c>::type;
	//constexpr auto num_xdls = N_REPEAT_*M_REPEAT_;

        __builtin_amdgcn_sched_barrier(0);
	constexpr_for<0,numIters,1>{}([&](auto iterX){
	    constexpr auto max_iters = (uIdx+1) > PrefetchIters ? PrefetchIters : (uIdx+1);
	    constexpr auto issued_lrd_a = ((max_iters*NUM_LR_PREFETCHES_)/dsload_kpack_lane)*num_lloads_a;
	    constexpr auto issued_lrd_b = ((max_iters*NUM_LR_PREFETCHES_)/dsload_kpack_lane)*num_lloads_b;
	    constexpr auto recd_lrd_a = ((uIdx/dsload_kpack_lane) + 1)*num_lloads_a;
	    constexpr auto recd_lrd_b = ((uIdx/dsload_kpack_lane) + 1)*num_lloads_b;
	    constexpr auto issued_lrd = issued_lrd_a+issued_lrd_b;
	    constexpr auto recd_lrd = recd_lrd_a+recd_lrd_b;

	    local_fence(issued_lrd - recd_lrd);
	    constexpr_for<0, num_xdls, 1>{}([&](auto Idx){
	        constexpr auto mIdx = Idx % M_REPEAT_;
	        constexpr auto nIdx = Idx / M_REPEAT_;
	        if constexpr (Idx < num_xdls){
	            mfma(sld_iter_a.template get<mIdx>(iterX+uIdx), sld_iter_b.template get<nIdx>(iterX+uIdx), acc_buf.template to_varray<acc_t>()[nIdx*M_REPEAT_+mIdx], bool_const<true>{});
	        }
            });
        });
        __builtin_amdgcn_sched_barrier(0);
    }

    template<typename ACC_BUF_, index_t uIdx>
    DEVICE void gemm_iter_xdl_lr_hip(ACC_BUF_ & acc_buf, SLD_A & sld_iter_a, SLD_B & sld_iter_b)
    {
        auto mfma = mfma_inst{};
 
        using acc_type = typename ACC_BUF_::data_type;
        using acc_t = typename vector_type<acc_type, mfma_inst::num_elements_c>::type;
	//constexpr auto num_xdls = N_REPEAT_*M_REPEAT_;
	constexpr auto max_iters = (uIdx+1) > PrefetchIters ? PrefetchIters : (uIdx+1);
	constexpr auto issued_lrd_a = ((max_iters*NUM_LR_PREFETCHES_)/dsload_kpack_lane)*num_lloads_a;
	constexpr auto issued_lrd_b = ((max_iters*NUM_LR_PREFETCHES_)/dsload_kpack_lane)*num_lloads_b;
	constexpr auto recd_lrd_a = ((uIdx/dsload_kpack_lane) + 1)*num_lloads_a;
	constexpr auto recd_lrd_b = ((uIdx/dsload_kpack_lane) + 1)*num_lloads_b;
	constexpr auto issued_lrd = issued_lrd_a+issued_lrd_b;
	constexpr auto recd_lrd = recd_lrd_a+recd_lrd_b;

        __builtin_amdgcn_sched_barrier(0);
	local_fence(issued_lrd - recd_lrd);
	sld_iter_a.template readAll<load_bitvec>((uIdx+1)*NUM_LR_PREFETCHES_);
	sld_iter_b.template readAll<load_bitvec>((uIdx+1)*NUM_LR_PREFETCHES_);
	constexpr_for<0, num_xdls, 1>{}([&](auto Idx){
	    constexpr auto mIdx = Idx % M_REPEAT_;
	    constexpr auto nIdx = Idx / M_REPEAT_;
	    mfma(sld_iter_a.template get<mIdx>(uIdx), sld_iter_b.template get<nIdx>(uIdx), acc_buf.template to_varray<acc_t>()[nIdx*M_REPEAT_+mIdx], bool_const<true>{});
        });
    }

    template<typename ACC_BUF_, index_t uIdx>
    DEVICE void gemm_iter_xdl_lr(ACC_BUF_ & acc_buf, SLD_A & sld_iter_a, SLD_B & sld_iter_b)
    {
        auto mfma = mfma_inst{};
 
        using acc_type = typename ACC_BUF_::data_type;
        using acc_t = typename vector_type<acc_type, mfma_inst::num_elements_c>::type;
	//constexpr auto num_xdls = N_REPEAT_*M_REPEAT_;
	constexpr auto num_llds = num_lloads_a + num_lloads_b;
	constexpr auto numMFMAForLRA = (num_lloads_a / numLRPerMFMA) + 1;
	constexpr auto numMFMAForLRB = (num_lloads_b / numLRPerMFMA) + 1;

	//start-end index for non mfma instructions
	//FIXME:: clean up bit in terms of startIdx and endIdx`
	constexpr  auto lraStartMfmaIdx = 0;
	constexpr  auto lraEndMfmaIdx = numMFMAForLRA;
	constexpr  auto lrbStartMfmaIdx = lraEndMfmaIdx;
	constexpr  auto lrbEndMfmaIdx = lraEndMfmaIdx+numMFMAForLRB;

        __builtin_amdgcn_sched_barrier(0);

	constexpr auto max_iters = (uIdx+1) > PrefetchIters ? PrefetchIters : (uIdx+1);
	constexpr auto issued_lrd_a = ((max_iters*NUM_LR_PREFETCHES_)/dsload_kpack_lane)*num_lloads_a;
	constexpr auto issued_lrd_b = ((max_iters*NUM_LR_PREFETCHES_)/dsload_kpack_lane)*num_lloads_b;
	constexpr auto recd_lrd_a = ((uIdx/dsload_kpack_lane) + 1)*num_lloads_a;
	constexpr auto recd_lrd_b = ((uIdx/dsload_kpack_lane) + 1)*num_lloads_b;
	constexpr auto issued_lrd = issued_lrd_a+issued_lrd_b;
	constexpr auto recd_lrd = recd_lrd_a+recd_lrd_b;

	local_fence(issued_lrd - recd_lrd);
	constexpr_for<0, num_xdls, 1>{}([&](auto Idx){
	    constexpr auto mIdx = Idx % M_REPEAT_;
	    constexpr auto nIdx = Idx / M_REPEAT_;
	    constexpr auto kIdx = uIdx;
            auto issue_lr = [&] {
	         if constexpr (Idx >= lraStartMfmaIdx && Idx < (num_llds + lraStartMfmaIdx)) {
		     auto constexpr LRmIdx = (Idx - lraStartMfmaIdx)*numLRPerMFMA; 
                     constexpr_for<0,numLRPerMFMA,1>{}([&](auto lrIter){
			 if constexpr ((LRmIdx+lrIter) < num_lloads_a) {
		                sld_iter_a.template read<ld_tile_type>((LRmIdx+lrIter),0); 
			 }
			 else if constexpr ((LRmIdx+lrIter) < (num_lloads_a + num_lloads_b)) {
		                sld_iter_b.template read<ld_tile_type>((LRmIdx+lrIter)-num_lloads_a,0); 
		         }
		     });
		 }
	    };
	    if constexpr (Idx < num_xdls){
	        mfma(sld_iter_a.template get<mIdx>(kIdx), sld_iter_b.template get<nIdx>(kIdx), acc_buf.template to_varray<acc_t>()[nIdx*M_REPEAT_+mIdx], bool_const<true>{});
	    }
	    if constexpr ((kIdx+1)*NUM_LR_PREFETCHES_< LoopIters){
		    issue_lr();
	    }
	});
        __builtin_amdgcn_sched_barrier(0);
    }

    template <index_t vec_width = 16>
    DEVICE constexpr auto ds_writecycles() {
        if constexpr (vec_width == 16) {
	    return 40;
	}
	else if constexpr (vec_width == 8) {
	    return 20;
	}
	else
	    return 10;
    }

    // iter(s) for handling ds_writes and next lr prefetch
    // FIXME: can be split into ds_writes , xdl and sync

    template<typename ACC_BUF_, index_t uIdx, index_t startIdx>
    DEVICE void gemm_iter_lw_sync_lr_xdl(ACC_BUF_ & acc_buf, GLD_A & gld_iter_a, GLD_B & gld_iter_b, SLD_A & sld_iter_a, SLD_B & sld_iter_b, SST_A & sst_iter_a, SST_B & sst_iter_b)
    {
        auto mfma = mfma_inst{};
 
        using acc_type = typename ACC_BUF_::data_type;
        using acc_t = typename vector_type<acc_type, mfma_inst::num_elements_c>::type;
	//constexpr auto num_xdls = N_REPEAT_*M_REPEAT_;
	//number of stores based on pipeline store bit_vecwidth 
	//support gld == sst
	constexpr auto num_lsts = num_lstores_a + num_lstores_b;
	constexpr auto num_llds = num_lloads_a + num_lloads_b;
	constexpr auto num_glds = num_gloads_a + num_gloads_b;

	
	/*
	//calculate #mfmas for next loop LR
	//based on issue latency (not optimal)
	constexpr auto numMFMAForLR =  (num_llds/numLRPerMFMA);
	constexpr auto tailLR = (num_llds % numLRPerMFMA == 0) ? 0 : 1;
	constexpr auto LDSLatencyMFMA = (LDS_LATENCY / mfma_inst::inst_latency);  // + 1;  add +1 for mfma_32_32
	constexpr auto numMFMAForNextLoopLR_Issue = numMFMAForLR+tailLR+LDSLatencyMFMA;


	//based on LDS BW calculation (optimal)
	//FIXME: Use NUM_PREFETCHES =1 for nextLoopPrefetch to give more cycles to global load+ds_write
	//FIXME:: 4=num_waves pass BLOCKSIZE or derived num_waves
	constexpr auto tileA_bytes= M_REPEAT_*mfma_inst::m*NUM_PREFETCHES_*mfma_inst::k*sizeof(dtype_a)*4;
	constexpr auto tileB_bytes = N_REPEAT_*mfma_inst::m*NUM_PREFETCHES_*mfma_inst::k*sizeof(dtype_b)*4;
	constexpr auto numMFMAForNextLoopLR_BW = (tileA_bytes+tileB_bytes)/(LDS_BWIDTH * mfma_inst::inst_latency) + LDSLatencyMFMA;

	constexpr auto numMFMAForNextLoopLR = (numMFMAForNextLoopLR_Issue > numMFMAForNextLoopLR_BW) ? numMFMAForNextLoopLR_Issue : numMFMAForNextLoopLR_BW;

	// work backwards fron next loop LR - s_barrier - ds_writes - current LR(if any)
	// add 1 mfma cycles between s_barrier and ds_writes  , s_barrier and next LR
	// FIXME:: calculate STORE ISSUE cycles and calculate
	constexpr auto NextLoopLRStartIdx  = numMFMAPerIter - numMFMAForNextLoopLR;
	constexpr auto barrierMfmaIdx = NextLoopLRStartIdx - 1; //preferably 2 
        constexpr auto spacebetweenLwEndandBarrier = 1; //make this template parameter 
        constexpr auto lwEndMfmaIdx = barrierMfmaIdx - spacebetweenLwEndandBarrier;
	constexpr auto numMFMAForLw = num_lsts;
	constexpr auto lwStartMfmaIdx = (lwEndMfmaIdx - numMFMAForLw) < 0 ? 0 : (lwEndMfmaIdx - numMFMAForLw);
	*/
 
        __builtin_amdgcn_sched_barrier(0);

	//body of buffer_load&ds_write
	constexpr_for<0,1,1>{}([&](auto iterX){
	    constexpr auto max_iters = (uIdx+1) > PrefetchIters ? PrefetchIters : (uIdx+1);
	    constexpr auto issued_lrd_a = ((max_iters*NUM_LR_PREFETCHES_)/dsload_kpack_lane)*num_lloads_a;
	    constexpr auto issued_lrd_b = ((max_iters*NUM_LR_PREFETCHES_)/dsload_kpack_lane)*num_lloads_b;
	    constexpr auto recd_lrd_a = ((uIdx/dsload_kpack_lane) + 1)*num_lloads_a;
	    constexpr auto recd_lrd_b = ((uIdx/dsload_kpack_lane) + 1)*num_lloads_b;
	    constexpr auto issued_lrd = issued_lrd_a+issued_lrd_b;
	    constexpr auto recd_lrd = recd_lrd_a+recd_lrd_b;
	    local_fence(issued_lrd - recd_lrd);
	    constexpr_for<0, num_xdls, 1>{}([&](auto xdlIdx){
	        constexpr auto mIdx = xdlIdx % M_REPEAT_;
	        constexpr auto nIdx = xdlIdx / M_REPEAT_;
	        constexpr auto kIdx = uIdx;
		constexpr auto Idx  = xdlIdx + (uIdx - startIdx)*num_xdls;


                auto issue_lw_a = [&] { 
	            if constexpr (Idx >= lwStartMfmaIdx && Idx < (lwStartMfmaIdx + num_lstores_a)) {
		        global_fence(num_lsts - ((Idx - lwStartMfmaIdx)+1));
		        //sst_iter_a.template write<st_tile_type>(gld_a.template get<(Idx-lwStartMfmaIdx)>(),(Idx-lwStartMfmaIdx),0); //i_offset =chnages when store bit_vecwidth != gld bit_vecwidth 
		        sst_iter_a.template write<>(gld_a.data_buf[Idx-lwStartMfmaIdx],(Idx-lwStartMfmaIdx),0); //i_offset =chnages when store bit_vecwidth != gld bit_vecwidth 
		    }
	        };

                auto issue_lw_b = [&] { 
	            if constexpr (Idx >= (lwStartMfmaIdx + num_lstores_a) && Idx < (lwStartMfmaIdx + num_lstores_a + num_lstores_b)) {
		        global_fence(num_lsts - ((Idx - lwStartMfmaIdx)+1));
		        //sst_iter_b.template write<st_tile_type>(gld_b.template get<(Idx-(lwStartMfmaIdx+num_lstores_a))>(),(Idx-(lwStartMfmaIdx+num_lstores_a)),0); //i_offset =chnages when store bit_vecwidth != gld bit_vecwidth 
		        sst_iter_b.template write<>(gld_b.data_buf[Idx-(num_lstores_a+lwStartMfmaIdx)],(Idx-(lwStartMfmaIdx+num_lstores_a)),0); //i_offset =chnages when store bit_vecwidth != gld bit_vecwidth 
		    }
	        };

		auto dsstore_fence = [&] {
		    if constexpr (Idx == lwEndMfmaIdx) { local_fence(0); }
		};

		auto sync_fence = [&] {
		    if constexpr (Idx == barrierMfmaIdx) { __builtin_amdgcn_s_barrier(); }
		};

                auto issue_lr = [&] {
	            if constexpr (Idx >= NextLoopLRStartIdx && Idx < (num_llds + NextLoopLRStartIdx)) {
			auto constexpr LRmIdx = (Idx - NextLoopLRStartIdx)*numLRPerMFMA; 
                        constexpr_for<0,numLRPerMFMA,1>{}([&](auto lrIter){
			    if constexpr ((LRmIdx+lrIter) < num_lloads_a) {
		                sld_iter_a.template read<ld_tile_type>((LRmIdx+lrIter),0); 
			    }
			    else if constexpr ((LRmIdx+lrIter) < (num_lloads_a + num_lloads_b)) {
		                sld_iter_b.template read<ld_tile_type>((LRmIdx+lrIter)-num_lloads_a,0); 
		            }
		        });
		    }
	        };
	        if constexpr (xdlIdx < num_xdls){
	            mfma(sld_iter_a.template get<mIdx>(kIdx), sld_iter_b.template get<nIdx>(kIdx), acc_buf.template to_varray<acc_t>()[nIdx*M_REPEAT_+mIdx], bool_const<true>{});
	        }
			
		issue_lw_a();
		issue_lw_b();
		dsstore_fence();
		sync_fence();
		issue_lr();
            });
        });
        __builtin_amdgcn_sched_barrier(0);
    }
    template<typename ACC_BUF_, index_t uIdx, index_t startIdx>
    DEVICE void gemm_iter_lw_gr_sync_lr_xdl(ACC_BUF_ & acc_buf, GLD_A & gld_iter_a, GLD_B & gld_iter_b, SLD_A & sld_iter_a, SLD_B & sld_iter_b, SST_A & sst_iter_a, SST_B & sst_iter_b)
    {
        auto mfma = mfma_inst{};
 
        using acc_type = typename ACC_BUF_::data_type;
        using acc_t = typename vector_type<acc_type, mfma_inst::num_elements_c>::type;
	constexpr auto num_lsts = num_lstores_a + num_lstores_b;
	constexpr auto num_llds = num_lloads_a + num_lloads_b;

        __builtin_amdgcn_sched_barrier(0);

	//body of buffer_load&ds_write
	constexpr_for<0,1,1>{}([&](auto iterX){
	    constexpr auto max_iters = (uIdx+1) > PrefetchIters ? PrefetchIters : (uIdx+1);
	    constexpr auto issued_lrd_a = ((max_iters*NUM_LR_PREFETCHES_)/dsload_kpack_lane)*num_lloads_a;
	    constexpr auto issued_lrd_b = ((max_iters*NUM_LR_PREFETCHES_)/dsload_kpack_lane)*num_lloads_b;
	    constexpr auto recd_lrd_a = ((uIdx/dsload_kpack_lane) + 1)*num_lloads_a;
	    constexpr auto recd_lrd_b = ((uIdx/dsload_kpack_lane) + 1)*num_lloads_b;
	    constexpr auto issued_lrd = issued_lrd_a+issued_lrd_b;
	    constexpr auto recd_lrd = recd_lrd_a+recd_lrd_b;
	    if (startIdx == uIdx) {
	        local_fence(issued_lrd - recd_lrd);
	    }
	    else {
	        //FIXME: equation requires num_xdls-(lwStartMfmaIdx - (startIdx+1)*num_xdls)
		//calculate number of WRITES issued in every Uidx iteration
	        local_fence(num_lsts);
	    }
	    constexpr_for<0, num_xdls, 1>{}([&](auto xdlIdx){
	        constexpr auto mIdx = xdlIdx % M_REPEAT_;
	        constexpr auto nIdx = xdlIdx / M_REPEAT_;
	        constexpr auto kIdx = uIdx;
		constexpr auto Idx  = xdlIdx + (uIdx - startIdx)*num_xdls;


                auto issue_lw_gr_a = [&] { 
	            if constexpr (Idx >= lwgrStartMfmaIdx && Idx < (lwStartMfmaIdx + num_lstores_a + num_gloads_a)) {
		        if ((Idx-lwgrStartMfmaIdx)%2 == 0) {
		            global_fence((num_gloads_a + num_gloads_b) -1);
		            //sst_iter_a.template write<st_tile_type>(gld_a.template get<(Idx-lwStartMfmaIdx)>(),(Idx-lwStartMfmaIdx),0); //i_offset =chnages when store bit_vecwidth != gld bit_vecwidth 
		            sst_iter_a.template write<>(gld_a.data_buf[Idx-lwStartMfmaIdx],(Idx-lwStartMfmaIdx),0); //i_offset =chnages when store bit_vecwidth != gld bit_vecwidth 
														      }
			else {
	                   gld_iter_a.load((Idx-lwgrStartMfmaIdx)/2);
			}
		    }
	        };

                auto issue_lw_gr_b = [&] { 
	            if constexpr (Idx >= (lwStartMfmaIdx + num_lstores_a+num_gloads_a) && Idx < (lwStartMfmaIdx + num_lstores_a + num_lstores_b + num_gloads_a + num_gloads_b)) {
			if ((Idx-(lwgrStartMfmaIdx+num_lstores_a+num_gloads_a))%2 == 0) {
		            global_fence((num_gloads_a + num_gloads_b) -1);
		            sst_iter_b.template write<>(gld_b.data_buf[Idx-(num_lstores_a+num_gloads_a+lwStartMfmaIdx)],(Idx-(lwStartMfmaIdx+num_gloads_a + num_lstores_a)),0); //i_offset =chnages when store bit_vecwidth != gld bit_vecwidth 
														      }
			else {
	                   gld_iter_b.load((Idx-(lwgrStartMfmaIdx+num_lstores_a+num_gloads_a))/2);
		        }
		    }
	        };

		auto dsstore_fence = [&] {
		    if constexpr (Idx == lwEndMfmaIdx) { local_fence(0); }
		};

		auto sync_fence = [&] {
		    if constexpr (Idx == barrierMfmaIdx) { __builtin_amdgcn_s_barrier(); }
		};

                auto issue_lr = [&] {
	            if constexpr (Idx >= NextLoopLRStartIdx && Idx < (num_llds + NextLoopLRStartIdx)) {
			auto constexpr LRmIdx = (Idx - NextLoopLRStartIdx)*numLRPerMFMA; 
                        constexpr_for<0,numLRPerMFMA,1>{}([&](auto lrIter){
			    if constexpr ((LRmIdx+lrIter) < num_lloads_a) {
		                sld_iter_a.template read<ld_tile_type>((LRmIdx+lrIter),0); 
			    }
			    else if constexpr ((LRmIdx+lrIter) < (num_lloads_a + num_lloads_b)) {
		                sld_iter_b.template read<ld_tile_type>((LRmIdx+lrIter)-num_lloads_a,0); 
		            }
		        });
		    }
	        };
	        if constexpr (xdlIdx < num_xdls){
	            mfma(sld_iter_a.template get<mIdx>(kIdx), sld_iter_b.template get<nIdx>(kIdx), acc_buf.template to_varray<acc_t>()[nIdx*M_REPEAT_+mIdx], bool_const<true>{});
	        }
			
		issue_lw_gr_a();
		issue_lw_gr_b();
		dsstore_fence();
		sync_fence();
		issue_lr();
            });
        });
    }

/*
    template<typename ACC_BUF_, index_t num_iters>
    DEVICE void gemm_iter_lw_gr_sync_lr_xdl(index_t kIdx, ACC_BUF_ & acc_buf, GLD_A & gld_iter_a, GLD_B & gld_iter_b, SLD_A & sld_iter_a, SLD_B & sld_iter_b, SST_A & sst_iter_a, SST_B & sst_iter_b)
    {
        auto mfma = mfma_inst{};
 
        using acc_type = typename ACC_BUF_::data_type;
        using acc_t = typename vector_type<acc_type, mfma_inst::num_elements_c>::type;

        __builtin_amdgcn_sched_barrier(0);

	constexpr_for<0, head_xdl, 1>{}([&](auto Idx){
	    constexpr auto m_idx = Idx % M_REPEAT_;
	    constexpr auto n_idx = Idx / M_REPEAT_;
	    constexpr auto k_idx = kIdx + (Idx / (M_REPEAT_*N_REPEAT_));
	    mfma(sld_iter_a.template get<m_idx,k_idx>(), sld_iter_b.template get<n_idx,k_idx>(), acc_buf.template to_varray<acc_t>()[n_idx*M_REPEAT_+m_idx], bool_const<true>{});
	});

	//body of buffer_load&ds_write
	constexpr_for<0, body_xdl, 1>{}([&](auto Idx){
	    constexpr auto m_idx = (head_xdl + Idx) % M_REPEAT_;
	    constexpr auto n_idx = (head_xdl + Idx) / M_REPEAT_;
	    constexpr auto k_idx = kIdx + ((Idx+head_xdl) / (M_REPEAT_*N_REPEAT_));
	    //pair ds_write with buffer_load; ds_write followed by buffer_load
	    //pairing to make sure register resource dependency is maintained 
	    // both buffer_load(n+1) and ds_write(n) are always paired for each register resource
	    // gld_write_ratio => number of stores  +1 => number of buffer load  2 => 2 xdls
	    constexpr auto write_gld = ((Idx%st_gld_factor_a) / st_gld_factor_a);
	    if constexpr (write_gld == 0) {
	        //do ds_write choose _b64 (better than b128 for less scheduling loss)
		//MFMA_32 version choose _b128 loss (8 cycles) per instruction is better than 
		//not having enough mfma slots for b64 
		if constexpr (gld_write_ratio > 1) {
		    //define bool for which global load first
		    static_assert(store_bitvec == 64);  //support only ds_store_b64 for now..
		    if constexpr (Idx%st_gld_factor_a== 0) {
		        global_fence(num_glds-1); // fence for data return for previous load
		        sst_iter_a.template store<ds_tile_type, store_bitvec>(gld_a.template as<ds_tile_type,Idx/st_gld_factor_a,Idx%gld_write_ratio>(),Idx/st_gld_factor_a,0);
		    }
		    else {
		        //this case for gld bit_width > store 2*bit_width
		        sst_iter_a.template store<ds_tile_type, store_bitvec>(gld_a.template as<ds_tile_type,Idx/st_gld_factor_a,Idx%gld_write_ratio>(),Idx/st_gld_factor_a,DSSTORE_WIDTH*sizeof(dtype_a));
		    }
	        }
		else {
		    global_fence(num_glds-1);
		    sst_iter_a.template store<GLD_A::buf_vector_type, GLD_A::LOAD_BITWIDTH>(gld_iter_a.template get<Idx/st_gld_factor_a>(),Idx/st_gld_factor_a,0);
		}
	    }
	    else {
	        //buffer-load
	        if constexpr (Idx < (num_lstores_a + num_gloads_a)) {
	            gld_iter_a.load(Idx/st_gld_factor_a);
	        }
	        else if constexpr (Idx < (num_lsts + num_glds)) {
	            gld_iter_b.load(Idx/st_gld_factor_b);
	        }
            }
	    if constexpr (Idx < num_xdls) {
	        mfma(sld_iter_a.template get<m_idx,k_idx>(), sld_iter_b.template get<n_idx,k_idx>(), acc_buf.template to_varray<acc_t>()[n_idx*M_REPEAT_+m_idx], bool_const<true>{});
	    }
	    if constexpr ((kIdx+1)*NUM_PREFETCHES_ < LoopIters){
	       if constexpr (Idx<num_lloads_a) {
		    sld_iter_a.read(m_idx,NUM_PREFETCHES_);
	       }
	       if constexpr (Idx<num_lloads_b) {
	            sld_iter_b.read(n_idx,NUM_PREFETCHES_);
	       }
	    }
        });
        __builtin_amdgcn_sched_barrier(0);
    }
*/
};
