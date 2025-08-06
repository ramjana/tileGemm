#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#include "primitive_types.hpp"
#include "common_types.hpp"

#ifndef BUFFERLOAD_INLINE_ASM 
#define BUFFERLOAD_INLINE_ASM 1
#endif
#ifndef BUFFERSTORE_INLINE_ASM 
#define BUFFERSTORE_INLINE_ASM 1
#endif

#ifndef SETPRIO_USE_INLINE_ASM
#define SETPRIO_USE_INLINE_ASM 1
#endif

#ifndef MFMA_USE_INLINE_ASM
#define MFMA_USE_INLINE_ASM 1
#endif

#define VECTOR_TYPE_USE_REFERENCE 1
#define USE_C_ARRAY 1

#ifndef USE_INLINEASM_OFFSET_GEN
#define USE_INLINEASM_OFFSET_GEN 1
#endif

#ifndef USE_INLINEASM_ALGO_GEN
#define USE_INLINEASM_ALGO_GEN 1
#endif

#ifndef DSLOAD_INLINE_ASM 
#define DSLOAD_INLINE_ASM 1
#endif
#ifndef DSSTORE_INLINE_ASM 
#define DSSTORE_INLINE_ASM 1
#endif
#ifndef WAVE_BARRIER_USE_INLINE_ASM
#define WAVE_BARRIER_USE_INLINE_ASM 1
#endif

#define VECTOR_TYPE_USE_REFERENCE 1
#define USE_C_ARRAY 1


template<typename kernel_type>
GLOBAL void
__launch_bounds__(kernel_type::MAX_THREADS, kernel_type::MIN_BLOCKS)
kernel_entry(typename kernel_type::args karg)
{
    __shared__ char smem[kernel_type::smem_size()];
    //__shared__ char smem[64*1024];
    kernel_type{}(karg,smem);
}
__device__ fp32x2 llvm_amdgcn_raw_buffer_load_fp32x2(dwordx4_t srsrc, index_t voffset, index_t soffset, index_t glc_slc)
                            __asm("llvm.amdgcn.raw.buffer.load.v2f32");
__device__ fp32x4 llvm_amdgcn_raw_buffer_load_fp32x4(dwordx4_t srsrc, index_t voffset, index_t soffset, index_t glc_slc)
                            __asm("llvm.amdgcn.raw.buffer.load.v4f32");
__device__ void llvm_amdgcn_raw_buffer_store_fp32x2(fp32x2 src, dwordx4_t srsrc, index_t voffset, index_t soffset, index_t glc_slc)
                            __asm("llvm.amdgcn.raw.buffer.store.v2f32");
__device__ void llvm_amdgcn_raw_buffer_store_fp32x4(fp32x4 src, dwordx4_t srsrc, index_t voffset, index_t soffset, index_t glc_slc)
                            __asm("llvm.amdgcn.raw.buffer.store.v4f32");

template <index_t bitwidth>
struct BufferLoad;

template<>
struct BufferLoad<16>{
	template<typename T>
	__device__ void operator()(T & dst, dwordx4_t res/*buffer resource*/, index_t v_offset, index_t s_offset, index_t i_offset, index_t /*flag*/=0){
	    static_assert(sizeof(T) == 16);
#if BUFFERLOAD_INLINE_ASM
	    asm volatile("buffer_load_dwordx4  %0, %1, %2, %3 offen offset:%4"
			: "+v"(dst) : "v"(v_offset), "s"(res), "s"(s_offset), "n"(i_offset) : "memory");
#else

	    auto tmp = llvm_amdgcn_raw_buffer_load_fp32x4(res,v_offset,s_offset+i_offset,0);
	    dst = builtin_bit_cast(T,tmp);
#endif
	}
};

template<>
struct BufferLoad<8>{
	template<typename T>
	__device__ void operator()(T & dst, dwordx4_t res/*buffer resource*/, index_t v_offset, index_t s_offset, index_t i_offset, index_t/*flag*/=0){
	    static_assert(sizeof(T) == 8);
#if BUFFERLOAD_INLINE_ASM
	    asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen offset:%4"
	             : "+v"(dst) : "v"(v_offset), "s"(res), "s"(s_offset), "n"(i_offset) : "memory");		    
#else
	    auto tmp = llvm_amdgcn_raw_buffer_load_fp32x2(res,v_offset, s_offset+i_offset,0);
	    res = builtin_bit_cast(T, tmp);
#endif
	}
};

template<index_t bitwidth>
struct BufferStore;

template<>
struct BufferStore<16>{
	template<typename T>
	__device__ void operator()(T  & src, dwordx4_t res/*buffer resource*/, index_t v_offset, index_t s_offset, index_t i_offset, index_t/*flag*/ = 0){
	    static_assert(sizeof(T) == 16);
#if  BUFFERSTORE_INLINE_ASM
	    asm volatile("buffer_store_dwordx4 %0, %1, %2, %3, offen offset:%4"
			: : "v"(src), "v"(v_offset), "s"(res), "s"(s_offset), "n"(i_offset) : "memory");
#else
	    llvm_amdgcn_flat_buffer_store_fp32x4(__builtin_bit_cast(fp32x4, src),res,v_offset,s_offset+i_offset,0);
#endif
	}
};

template<>
struct BufferStore<8>{
	template<typename T>
	__device__ void operator()(T & src, dwordx4_t res/*buffer resource*/, index_t v_offset, index_t s_offset, index_t i_offset, index_t/*flag*/ = 0){
	    static_assert(sizeof(T) == 8);
#if  BUFFERSTORE_INLINE_ASM
	    asm volatile("buffer_store_dwordx2 %0, %1, %2, %3, offen offset:%4"
			: : "v"(src), "v"(v_offset), "s"(res), "s"(s_offset), "n"(i_offset) : "memory");
#else
	    llvm_amdgcn_flat_buffer_store_fp32x2(__builtin_bit_cast(fp32x2,src),res,v_offset,s_offset+i_offset,0);
#endif
	}
};

template<index_t bitwidth>
struct ds_read;

template<>
struct ds_read<16>{
	template<typename T>
	__device__ void operator()(void * smem, T & dst, index_t v_offset, index_t i_offset){
#if DSLOAD_INLINE_ASM
	        asm volatile("ds_read_b128 %0, %1 offset:%2"
			: "=v"(dst) : "v"(v_offset), "n"(i_offset), "r"(smem)  : "memory");
#else
		dst  = *reinterpret_cast<T*>(reinterpret_cast<char*>(smem) + v_offset + i_offset);
#endif
	}
};

template<>
struct ds_read<8>{
	template <typename T>
	__device__ void operator()(void *smem, T & dst, index_t v_offset, index_t i_offset){
#if DSLOAD_INLINE_ASM
		asm volatile("ds_read_b64 %0, %1, offset:%2"
			: "=v"(dst) : "v"(v_offset), "n"(i_offset), "r"(smem) : "memory");
#else
		dst = *reinterpret_cast<T*>(reinterpret_cast<char*>(smem) + v_offset + i_offset);
#endif
	}
};

template<index_t bytes>
struct ds_write;

template<>
struct ds_write<16>{
	template <typename T>
	__device__ void operator()(void *smem, T src, index_t v_offset, index_t i_offset){
#if DSSTORE_INLINE_ASM
		asm volatile("ds_write_b128 %1, %2, offset:%3"
			: "=r" (smem) : "v"(v_offset), "v"(src), "n"(i_offset) : "memory");
#else
		*reinterpret_cast<T*>(reinterpret_cast<char*>(smem) + v_offset + i_offset) = src;
#endif
	}
};

template<>
struct ds_write<8>{
	template <typename T>
	__device__ void operator()(void *smem, T src, index_t v_offset, index_t i_offset){
#if DSSTORE_INLINE_ASM
		asm volatile("ds_write_b64  %1, %2 offset:%3"
			: "=r" (smem) : "v"(v_offset) , "v"(src), "n"(i_offset));
#else
		*reinterpret_cast<T*>(reinterpret_cast<char*>(smem) + v_offset + i_offset) = src;
#endif
	}
};

template<>
struct ds_write<4>{
	template <typename T>
	__device__ void operator()(void *smem, T src, index_t v_offset, index_t i_offset){
#if DSSTORE_INLINE_ASM
		asm volatile("ds_write_b32  %1, %2 offset:%3"
			: "=r" (smem) : "v"(v_offset) , "v"(src), "n"(i_offset));
#else
		*reinterpret_cast<T*>(reinterpret_cast<char*>(smem) + v_offset + i_offset) = src;
#endif
	}
};
		
		
__device__ void global_fence(index_t cnt)
{
    asm volatile("s_waitcnt vmcnt(%0)" : : "n" (cnt) : "memory");
}

__device__ void local_fence(index_t cnt)
{
    asm volatile("s_waitcnt lgkmcnt(%0)" : : "n" (cnt) : "memory");
}

__device__ void s_setprio(index_t prio)
{
#if SETPRIO_USE_INLINE_ASM
    asm volatile("s_setprio %0" : : "n"(prio));
#else
    __builtin_amdgcn_s_setprio(prio);
#endif
}

template<index_t cnt = 0>
DEVICE void sched_barrier(number<cnt> = number<0>{})
{
    __builtin_amdgcn_sched_barrier(cnt);
}


DEVICE void wave_barrier()
{
#if WAVE_BARRIER_USE_INLINE_ASM
    asm volatile("s_barrier" : : : "memory"); // NOTE: need add extra lgkmcnt
#else
    __builtin_amdgcn_s_barrier();
#endif
}

namespace mfma_op {
// clang-format off
// here A/B/C are all ext_vector_type(...)

struct mfma_f32_32x32x8fp16{
	template <typename A, typename B, typename C>
	__device__ void operator()(A &a, B &b, C &c){
#ifdef MFMA_USE_INLINE_ASM
	      asm volatile("v_mfma_f32_32x32x8f16 %0, %1, %2, %0"
		  : "+v"(c) : "v"(a), "v"(b));
#else
	      c = __builtin_amdgcn_mfma_f32_32x32x8f16(a,b,c,0,0,0);
#endif
	}
};

struct mfma_f32_16x16x16fp16{
	template <typename A, typename B, typename C>
	__device__ void operator()(A &a, B &b, C &c){
#ifdef MFMA_USE_INLINE_ASM
	      asm volatile("v_mfma_f32_16x16x16f16 %0, %1, %2, %0"
		  : "+v"(c) : "v"(a), "v"(b));
#else
	      c = __builtin_amdgcn_mfma_f32_16x16x16f16(a,b,c,0,0,0);
#endif
	}
};


struct mfma_f32_16x16x32fp16{
	template<typename A, typename B, typename C>
	__device__ void operator()( const A &a, const B &b, C &c){
	     vector_type<float16, 8> a_pack {a}; 
	     vector_type<float16, 8> b_pack {b};
#ifdef MFMA_USE_INLINE_ASM

	     vector_type<float16, 4>::type a0 = a_pack.template to_varray<typename vector_type<float16,4>::type>()[I0];
	     vector_type<float16, 4>::type b0 = b_pack.template to_varray<typename vector_type<float16,4>::type>()[I0];
	     vector_type<float16, 4>::type a1 = a_pack.template to_varray<typename vector_type<float16,4>::type>()[I1];
	     vector_type<float16, 4>::type b1 = b_pack.template to_varray<typename vector_type<float16,4>::type>()[I1];

	     asm volatile("v_mfma_f32_16x16x16f16 %0, %1, %2, %0"
		 : "+v"(c) : "v"(a0) , "v"(b0));
	     asm volatile("v_mfma_f32_16x16x16f16 %0, %1, %2, %0"
	         : "+v"(c) : "v"(a1) , "v"(b1));
#else
	     c = __builtin_amdgcn_mfma_f32_16x16x16f16(a_pack.template to_varray<typename vector_type<float16,4>::type>()[I0],b_pack.template to_varray<typename vector_type<float16,4>::type>()[I0],c,0,0,0);
	     c = __builtin_amdgcn_mfma_f32_16x16x16f16(a_pack.template to_varray<typename vector_type<float16,4>::type>()[I1],b_pack.template to_varray<typename vector_type<float16,4>::type>()[I1],c,0,0,0);
#endif
	}
};

struct mfma_f32_32x32x16fp16{
	template<typename A, typename B, typename C>
	__device__ void operator()( const A &a, const B &b, C &c){
	     vector_type<float16, 8> a_pack {a}; 
	     vector_type<float16, 8> b_pack {b};
#ifdef MFMA_USE_INLINE_ASM
	     vector_type<float16, 4>::type a0 = a_pack.template to_varray<typename vector_type<float16,4>::type>()[I0];
	     vector_type<float16, 4>::type b0 = b_pack.template to_varray<typename vector_type<float16,4>::type>()[I0];
	     vector_type<float16, 4>::type a1 = a_pack.template to_varray<typename vector_type<float16,4>::type>()[I1];
	     vector_type<float16, 4>::type b1 = b_pack.template to_varray<typename vector_type<float16,4>::type>()[I1];

	     asm volatile("v_mfma_f32_32x32x8f16 %0, %1, %2, %0"
		 : "+v"(c) : "v"(a0) , "v"(b0));
	     asm volatile("v_mfma_f32_32x32x8f16 %0, %1, %2, %0"
	         : "+v"(c) : "v"(a1) , "v"(b1));
#else
	     c = __builtin_amdgcn_mfma_f32_32x32x8f16(a_pack.template to_varray<typename vector_type<float16,4>::type>()[I0],b_pack.template to_varray<typename vector_type<float16,4>::type>()[I0],c,0,0,0);
	     c = __builtin_amdgcn_mfma_f32_32x32x8f16(a_pack.template to_varray<typename vector_type<float16,4>::type>()[I1],b_pack.template to_varray<typename vector_type<float16,4>::type>()[I1],c,0,0,0);
#endif
	}
};
// clang-format on
}

template<
	typename atype_,
	typename btype_,
	typename ctype_,
	index_t mfma_m_,
	index_t mfma_n_,
	index_t mfma_k_,
	index_t mfma_b_,
	index_t src_a,   //num_elements
	index_t src_b,
	index_t src_c,
	index_t wavesize_,
        index_t latency_,
	typename inst_func_>
struct mfma_inst {

	using atype = atype_;
	using btype = btype_;
	using ctype = ctype_;

	static constexpr index_t m = mfma_m_;
	static constexpr index_t n = mfma_n_;
	static constexpr index_t k = mfma_k_;
	static constexpr index_t b = mfma_b_;

	static constexpr index_t num_regs_a = src_a;
	static constexpr index_t num_regs_b = src_b;
	static constexpr index_t num_regs_c = src_c;

	static constexpr index_t num_elements_a = num_regs_a * (4/sizeof(atype));
	static constexpr index_t num_elements_b = num_regs_b * (4/sizeof(btype));
	static constexpr index_t num_elements_c = num_regs_c * (4/sizeof(ctype));

	static constexpr index_t inst_latency = latency_;
	static constexpr index_t issue_latency = 4;

	static constexpr index_t c_per_group = 4;  // contiguous register for C along one dim
        static_assert(num_elements_c % c_per_group == 0);
        static constexpr index_t groups = num_elements_c / c_per_group;
        static constexpr index_t rows_per_group = (wavesize_ / n) * c_per_group;

	//FIXME define for each type
	//using packed = typename packing<atype>::packed;
	//using rega_tile = typename vector_packedtype<packed, num_elements_a/2>::type;
	//using regb_tile = typename vector_packedtype<packed, num_elements_b/2>::type;
	//using acc_tile  = typename vector_type<ctype, num_elements_c>::type;
	using rega_tile = typename vector_type<atype, num_elements_a>::type;
	using regb_tile = typename vector_type<btype, num_elements_b>::type;
	using acc_tile  = typename vector_type<ctype, num_elements_c>::type;

        using inst_func = inst_func_;
	
	template<bool transpose=false>
	__device__ void operator()(const rega_tile& srca, const regb_tile& srcb, acc_tile& srcc, bool_const<transpose> = bool_const<false>{}) {
	   if constexpr (transpose) {
		inst_func{}(srcb,srca,srcc);
	   }
	   else {
		inst_func{}(srca,srcb,srcc);
	   }
  	} 

	template<bool transpose=false>
	__device__ auto lane_rc(index_t &row_id, index_t &col_id, index_t lane_id, bool_const<transpose> = bool_const<false>{}){
            if constexpr (transpose) {
		row_id  = (lane_id / m) * c_per_group;
		col_id  = (lane_id % m);
	    }
	    else {
		row_id  = (lane_id % n);
		col_id  = (lane_id / n) * c_per_group;
	    }
        } 
};

//clang-format off
//

using mfma_f32_32x32x8_f16 = mfma_inst<float16,float16,float,32,32,8,1,2,2,16,64,32,mfma_op::mfma_f32_32x32x8fp16>;
using mfma_f32_16x16x16_f16 = mfma_inst<float16,float16,float,16,16,16,1,2,2,4,64,16,mfma_op::mfma_f32_16x16x16fp16>;
using mfma_f32_32x32x16_f16 = mfma_inst<float16,float16,float,32,32,16,1,4,4,16,64,64,mfma_op::mfma_f32_32x32x16fp16>;
using mfma_f32_16x16x32_f16 = mfma_inst<float16,float16,float,16,16,32,1,4,4,4,64,32,mfma_op::mfma_f32_16x16x32fp16>;

template<typename, typename, typename, index_t, index_t, index_t> struct mfma_sel;
template<>struct mfma_sel<float16, float16, float, 32,32,8> {
	using type = mfma_f32_32x32x8_f16; 
	static constexpr index_t MFMAM_SHIFT_FACTOR=5;
	static constexpr index_t MFMAK_SHIFT_FACTOR=2;
};
template<>struct mfma_sel<float16, float16, float, 32,32,16> {
	using type = mfma_f32_32x32x16_f16;
	static constexpr index_t MFMAM_SHIFT_FACTOR=5;
	static constexpr index_t MFMAK_SHIFT_FACTOR=3;
};
template<>struct mfma_sel<float16, float16, float, 16,16,16> {
	using type = mfma_f32_16x16x16_f16;
	static constexpr index_t MFMAM_SHIFT_FACTOR=4;
	static constexpr index_t MFMAK_SHIFT_FACTOR=2;
};
template<>struct mfma_sel<float16, float16, float, 16,16,32> {
	using type = mfma_f32_16x16x32_f16;
	static constexpr index_t MFMAM_SHIFT_FACTOR=4;
	static constexpr index_t MFMAK_SHIFT_FACTOR=3;
};

template<typename T, index_t N, bool disable_inline_asm = false>
constexpr void clear(vector_type<T, N> & vec, bool_const<disable_inline_asm> = bool_const<false>{})
{
    set_buf<T, N, disable_inline_asm>{}(vec);
}

template<typename DstType, typename SrcType, index_t N>
constexpr auto vector_cast(const vector_type<SrcType, N> & src)
{
    vector_type<DstType, N> dst;
    constexpr_for<0, N, 1>{}(
        [&](auto i){
            dst.template to_varray<DstType>()[i] = static_cast<DstType>(src.template to_varray<SrcType>()[i]);
        });
    return dst;
}
