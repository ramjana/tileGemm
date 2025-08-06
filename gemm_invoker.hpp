#include "hgemm_kernel.hpp"

#ifndef USE_EXT_LAUNCH_KERNEL
#define USE_EXT_LAUNCH_KERNEL 0
#endif

#if USE_EXT_LAUNCH_KERNEL
#include "hip/hip_ext.h"
#endif

#define HIP_CALL(call) do{  \
    hipError_t err = call;  \
    if(err != hipSuccess){  \
        printf("[hiperror](%d) fail to call %s",(int)err,#call);    \
        exit(0);            \
    }                       \
} while(0)

using A_DATATYPE_t = float16;
using B_DATATYPE_t = float16;
using C_DATATYPE_t = float16;
//using WGM_t= WorkGroupMapping<36>;
using tile_sched_t = tile_scheduler<6>;
using BLOCKTILE_t = seq<256,128,32>;
using WAVES_DIM_t = seq<2,2,1>;
using mfma_tile_t = seq<32,32,8>;
using GLD_BITWIDTH_t = seq<128,128,2>;  //#0 bitwidth  #1bitwidth  #2 coalescing_dim lanes in power of 2
using GST_BITWIDTH_t = seq<128,128>;
using LST_BITWIDTH_t = seq<128,128>;
using LLD_BITWIDTH_t = seq<128,128>;
using WORKSIZE_ALIGNMENT_t = seq<128,128,64>;

using PREFETCH = seq<1,2>; //#1 Global , #2 Local

using block_tile_t =  seq<256, 128, 32>;
using block_waves_t = seq<4, 1, 1>;
using alignments_t = seq<8, 8, 8>;

using PADDING_ = bool_const<true>;

using epilogue_t = epilogue_iterator<A_DATATYPE_t,B_DATATYPE_t,C_DATATYPE_t, block_tile_t, block_waves_t, mfma_tile_t>;
using kernel_t = gemm_kernel<A_DATATYPE_t,
                             B_DATATYPE_t,
			     C_DATATYPE_t,
			     block_tile_t,
			     block_waves_t,
			     mfma_tile_t,
			     GLD_BITWIDTH_t,
			     GST_BITWIDTH_t,
			     LST_BITWIDTH_t,
			     LLD_BITWIDTH_t,
			     PREFETCH,
                             tile_sched_t,
			     PADDING_,
			     epilogue_t
			     >;

template<typename kernel_type>
struct gemm_invoker {
    template<typename... ARGS>
    static typename kernel_type::args make_karg(ARGS... args)
    {
        return kernel_type::make_karg(args...);
    }

    static bool is_applicable(typename kernel_type::args karg)
    {
        return kernel_type::is_applicable(karg);
    }

    void operator()(typename kernel_type::args karg, hipStream_t stream = nullptr) {
        kernel_entry<kernel_type><<<kernel_type::grid_dims(karg), kernel_type::block_dims(), 0/*no runtime lds*/, stream>>>(karg);
    }

    float bench(typename kernel_type::args karg, hipStream_t stream = nullptr, int warmup = 3, int loops = 10) {
        for(auto i=0 ; i < warmup ; i++)
            operator()(karg);
#if USE_EXT_LAUNCH_KERNEL
        // TODO: not working yet
        float ms = 0;
        for(auto i=0 ; i < loops ; i++)
        {
            hipEvent_t evt_00, evt_11;
            HIP_CALL(hipEventCreate(&evt_00));
            HIP_CALL(hipEventCreate(&evt_11));
            hipExtLaunchKernelGGL((kernel_entry<kernel_type>), kernel_type::grid_dims(karg), kernel_type::block_dims(),
                        0/*no runtime lds*/, stream, evt_00, evt_11, 0, karg);
            float current_ms;
            HIP_CALL(hipEventSynchronize(evt_11));
            HIP_CALL(hipEventElapsedTime(&current_ms, evt_00, evt_11));
            ms += current_ms;
            HIP_CALL(hipEventDestroy(evt_00));
            HIP_CALL(hipEventDestroy(evt_11));
        }
        return ms / loops;
#else
        hipEvent_t evt_00, evt_11;
        HIP_CALL(hipEventCreate(&evt_00));
        HIP_CALL(hipEventCreate(&evt_11));
        HIP_CALL(hipDeviceSynchronize());
        HIP_CALL(hipEventRecord(evt_00, NULL));
        for(auto i=0 ; i < loops ; i++)
            operator()(karg);
        HIP_CALL(hipEventRecord(evt_11, NULL));
        HIP_CALL(hipEventSynchronize(evt_11));
        float ms;
        HIP_CALL(hipEventElapsedTime(&ms, evt_00, evt_11));
        HIP_CALL(hipEventDestroy(evt_00));
        HIP_CALL(hipEventDestroy(evt_11));
        return ms / loops;
#endif
    }
};
