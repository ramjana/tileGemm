#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <numeric>

#include "primitive_types.hpp"

#define BUFFER_RESOURCE_DWORD3 0x00020000

namespace layout {
	struct row { static constexpr bool row_layout = true; };
	struct col { static constexpr bool row_layout = false; };
}

struct buffer_resource {
	const void *ptr;
        //uint16_t swizzle_stride;
        uint32_t size;
        uint32_t dword2;
};

//__device__ dwordx4_t make_buffer_resource(const void *ptr, uint32_t buf_size, uint16_t stride=0, uint8_t ca_sw=0, uint8_t buf_swizzle=0)
__device__ dwordx4_t make_buffer_resource(const void *ptr, uint32_t buf_size=0xffffffff)
{
	//index_t swizzle_stride = (ca_sw&0x1 <<15) | (buf_swizzle & 0x1 <<14) | (stride&0x3fff);
	buffer_resource res { ptr,buf_size,BUFFER_RESOURCE_DWORD3 };
	return bit_cast<dwordx4_t>(res);
}


//fundamental datatype for vector resource
//


template<typename T, index_t N>
struct vector_buffer{
	using data_type = T;
	using vec_type = T __attribute__((ext_vector_type(N)));
	vec_type data;

	__inline__ __device__ auto & get(index_t i) { return data[i]; }
	__inline__ __device__ const auto & get(index_t i) const { return data[i]; }
	__inline__ __device__ auto & at(index_t i) {return data[i]; }
	__inline__ __device__ const auto at(index_t i) const { return data[i]; }

	template<typename Tx>
	__inline__ __device__ const auto & as() {
		return reinterpret_cast<const vector_buffer<T,N>&>(data);
	}

	template<typename Tx>
	__inline__ __device__ const auto  & to_varray() const {
		return as<Tx>();
        }
};
template<typename T>
struct packing{
    static __host__ __device__ constexpr T pack(const T &i, const T &j);
    static __host__ __device__ constexpr index_t num_elements() { return 1; }
};

template<>
struct packing<float16>{
	using unpacked = float16;
	using packed = float162;

	static __host__ __device__ constexpr float162 pack(float16 &i, float16 &j) { return float162 {static_cast<float16>(i), static_cast<float16>(j)}; } 
	static __host__ __device__ constexpr index_t num_elements() { return 2; }

};

template<>
struct packing<fp32>{
       using packed = fp32;
       using unpacked = fp32;

       static __host__ __device__ constexpr fp32 pack(fp32 &i) { return fp32 {static_cast<fp32>(i)}; }
       static __host__ __device__ constexpr index_t num_elements() {return 1; }

};

//register resource for storing heightxwidth (packed datatype T) of elements

template<typename T, index_t height, index_t width> 
struct regvec {

	using packed = typename packing<T>::packed;
	using unpacked = typename packing<T>::unpacked;

	static constexpr index_t numRows = height;
	static constexpr index_t numCols = width / packing<T>::num_elements();

	using regvec_type = vector_buffer<packed,width>;
	regvec_type regvec[numRows];

	__host__ __device__ auto & get(index_t rowIdx) { return regvec[rowIdx]; }
	__host__ __device__ const auto & get(index_t rowIdx) const { return regvec[rowIdx]; }
	__host__ __device__ unpacked & get(index_t rowIdx, index_t colIdx) { return {static_cast<unpacked>(regvec[rowIdx].get(colIdx))}; }
	__host__ __device__ const unpacked & get(index_t rowIdx, index_t colIdx) const { return {static_cast<unpacked>(regvec[rowIdx].get(colIdx))}; }

};

template<typename T, index_t rowHeight, index_t colWidth>
struct regtile {

	using packed  = typename packing<T>::packed;
	using unpacked = typename packing<T>::unpacked;

	static constexpr index_t numRows = rowHeight;
	static constexpr index_t numCols = colWidth / packing<T>::num_elements();

	using regvec_type = vector_buffer<packed,numCols>;
	regvec_type data[numRows];

	__host__ __device__ auto & get(index_t rowIdx)  { return data[rowIdx]; }
	__host__ __device__ const auto & get (index_t rowIdx) const { return data[rowIdx]; }

	template<typename Tx>
        __host__ __device__ auto & as(index_t rowIdx) {
		 return reinterpret_cast<const vector_buffer<packed, numCols>&>(data[rowIdx]);
	}
	template<typename Tx>
	__host__ __device__ auto & to_regvec(index_t rowIdx) {
	         return as(rowIdx);
	}
};

template <typename T/*sizeof(T)==4*/, index_t N, bool disable_inline_asm = false, bool use_dwordx2 = (sizeof(T) == 8)>
struct set_static_array_dword {
    template<index_t value = 0>
    DEVICE void operator()(static_buffer<T, N> & vec, number<value> = number<0>{}) {
#if !USE_C_ARRAY
        constexpr_for<0, N, 1>{}([&](auto i){
            vec[i] = static_cast<T>(value);
        });
#else
        for(auto i = 0; i < N; i++)
             vec[i] = static_cast<T>(value);
#endif
    }
};


template <typename T, index_t N> struct set_static_array_dword<T, N, false/*disable_inline_asm*/, true> {
    template<index_t value = 0>
    DEVICE void operator()(static_buffer<T, N> & vec, number<value> = number<0>{}) {
        static_assert(sizeof(T) == 8);
#if !USE_C_ARRAY
        constexpr_for<0, N, 1>{}([&](auto i_n){
            auto & vec_wa = vec;
            asm volatile( "v_pk_mov_b32 %0, %1, %1 op_sel:[0, 1]" : "=v"(vec_wa[i_n]) : "n"(value) );
        });
#else
        for(auto i = 0; i < N; i++)
             asm volatile( "v_pk_mov_b32 %0, %1, %1 op_sel:[0, 1]" : "=v"(vec[i]) : "n"(value) );
#endif
    }
};

template <typename T, index_t N> struct set_static_array_dword<T, N, false/*disable_inline_asm*/, false> {
    template<index_t value = 0>
    DEVICE void operator()(static_buffer<T, N> & vec, number<value> = number<0>{}) {
        static_assert(sizeof(T) == 4);
#if !USE_C_ARRAY
        constexpr_for<0, N, 1>{}([&](auto i_n){
            auto & vec_wa = vec;
            asm volatile( "v_mov_b32 %0, %1" : "=v"(vec_wa[i_n]): "n"(value) );
        });
#else
        for(auto i =0; i < N; i++)
            asm volatile( "v_mov_b32 %0, %1" : "=v"(vec[i]): "n"(value) );
#endif
    }
};


template <typename T, index_t N, bool disable_inline_asm = false, index_t SET_BY_DWORD = (sizeof(T) * N % 8 == 0 && sizeof(T) <= 8) ? 2 : ((sizeof(T) * N % 4 == 0 && sizeof(T) <= 4) ? 1 : 0)>
struct set_buf;
template <typename T, index_t N, bool disable_inline_asm>
struct set_buf<T, N, disable_inline_asm, 0> {
    template<index_t value = 0>
    DEVICE void operator()(vector_type<T, N> & vec, number<value> = number<0>{}) {
        constexpr_for<0, N, 1>{}([&](auto i){
            vec.template to_varray<T>()[i] = static_cast<T>(value);
        });
    }
};
template <typename T, index_t N, bool disable_inline_asm>
struct set_buf<T, N, disable_inline_asm, 1> {
    template<index_t value = 0>
    DEVICE void operator()(vector_type<T, N> & vec, number<value> = number<0>{}) {
        using dword_t = typename vector_type<T, 4 / sizeof(T)>::type;
        set_static_array_dword<dword_t, N * sizeof(T) / 4, disable_inline_asm>{}(vec.template to_varray<dword_t>(), number<value>{});
    }
};
template <typename T, index_t N, bool disable_inline_asm>
struct set_buf<T, N, disable_inline_asm, 2> {
    template<index_t value = 0>
    DEVICE void operator()(vector_type<T, N> & vec, number<value> = number<0>{}) {
        using dword_t = typename vector_type<T, 8 / sizeof(T)>::type;
        set_static_array_dword<dword_t, N * sizeof(T) / 8, disable_inline_asm>{}(vec.template to_varray<dword_t>(), number<value>{});
    }
};


//basic 1D tile to load/store WorkGroupSize*elements_per_lane elements (contiguous in memory) to register or LDS
           
template<typename T, index_t elements_per_lane=2>
struct basememtile {

	using packed = typename packing<T>::packed;
	using unpacked = typename packing<T>::unpacked;

        using memvec_type = packed __attribute__ ((ext_vector_type(elements_per_lane)));

	memvec_type data;

	__host__ __device__ auto  & operator [](index_t i) { return data[i]; }
	__host__ __device__ auto  & get(index_t i) { return data[i]; }
	__host__ __device__ packed & pack(index_t i) { return packed {static_cast<T>(i), static_cast<T>(i+1)};}

};

// 2d-tile in memory tied to load instruction. 2d-tile size is same as 
// [rowHeight,ColWidth/vecWidth,vecWidth] 
template <typename T, index_t rowHeight, index_t colWidth>
struct memtile{

	using packed = typename packing<T>::packed;
	using unpacked = typename packing<T>::unpacked;

	static_assert((colWidth & (colWidth-1)) == 0);

	static constexpr index_t elementsPerDword = packing<T>::num_elements();
	static constexpr index_t numberofElements = rowHeight * colWidth;
	//determines number of vec registers or rows*banks(LDS)
	static constexpr index_t numRows  = numberofElements / (AMD::WAVESIZE * elementsPerDword);
	static constexpr index_t elements_per_lane = numRows * elementsPerDword;
	using memvec_type = T __attribute__ ((ext_vec_type(elementsPerDword)));
	using memvec_packedtype = packed __attribute__ ((ext_vec_type(1)));
	using memtile_type = vector_type<T,numRows*elementsPerDword>;
	using memtile_packedtype = vector_type<packed,numRows>;
	memtile_type buf;
	//access index of vector
	__host__ __device__ memvec_packedtype & get(index_t rowIdx) { return at<memvec_packedtype>(rowIdx); }
	__host__ __device__ constexpr const memvec_packedtype & get(index_t rowIdx) const { return at<memvec_packedtype>(rowIdx); }

	template<typename Tx>
        __host__ __device__ auto & at(index_t i, index_t j){
            return as<Tx>(i).get(j);
        }
        template<typename Tx>
        __host__ __device__ const auto & at(index_t i, index_t j) const {
            return as<Tx>(i).get(j);
        }

        template <typename Tx>
        __host__ __device__ auto & as(index_t i) {
            static_assert(sizeof(T) * elements_per_lane % sizeof(Tx) == 0);
	    static_assert(sizeof(Tx) <= sizeof(T) * elements_per_lane);
            constexpr int vx = sizeof(T) * elements_per_lane / sizeof(Tx);
            return buf.template as<Tx>()[i];
        }
	
        template <typename Tx>
        __host__ __device__ const auto & as(index_t i) const {
            static_assert(sizeof(T) * elements_per_lane % sizeof(Tx) == 0);
            //return reinterpret_cast<const static_buffer<Tx, vx>&>(buf);
	    static_assert(sizeof(Tx) <= sizeof(T) * elements_per_lane);
            constexpr int vx = sizeof(T) * elements_per_lane / sizeof(Tx);
            return buf.template as<Tx>()[i];
        }
        	
        template<typename Tx>
        __host__ __device__  auto & to_varray() {
            return buf.template to_varray<Tx>()[0];
        }

        template<typename Tx>
        __host__ __device__  const auto & to_varray() const {
            return buf.template to_varray<Tx>()[0];
        }
};

namespace MFMA {



//MFMA regtiles & LDS mem tiles data structure
//mfma_regvec : source register for MFMA core computation
template<typename T, index_t MFMA_M=32, index_t MFMA_K=8, typename reg_layout=layout::row>
struct mfma_regvec {
	//FIXME support functions to get packed data structure
	using packed = typename packing<T>::packed;
	using unpacked = typename packing<T>::unpacked;

	static constexpr index_t elementsPerDword = packing<T>::num_elements();
	static constexpr index_t INST_MTILE = MFMA_M;
	static constexpr index_t INST_KTILE = MFMA_K;
	static constexpr index_t total_elements = MFMA_M*MFMA_K;

	static constexpr index_t numRows = total_elements / (AMD::WAVESIZE * elementsPerDword);
	static constexpr index_t elements_per_lane = numRows * elementsPerDword;

	static constexpr index_t col_pack = reg_layout::row_layout ? 1 : 2;
	static constexpr index_t row_pack = reg_layout::row_layout ? 2 : 1;

	using regbuf_type = vector_type<T,numRows*elementsPerDword>;

        regbuf_type data;

	template<typename Tx>
        __host__ __device__ auto & at(index_t i, index_t j){
            return as<Tx>(i).get(j);
        }
        template<typename Tx>
        __host__ __device__ const auto & at(index_t i, index_t j) const {
            return as<Tx>(i).get(j);
        }
        template <typename Tx>
        __host__ __device__ auto & as(index_t i) {
            static_assert(sizeof(T) * elements_per_lane % sizeof(Tx) == 0);
	    static_assert(sizeof(Tx) <= sizeof(T) * elements_per_lane);
            constexpr int vx = sizeof(T) * elements_per_lane / sizeof(Tx);
            return data.template as<Tx>()[i];
        }
        template <typename Tx>
        __host__ __device__ const auto & as(index_t i) const {
            static_assert(sizeof(T) * elements_per_lane % sizeof(Tx) == 0);
            //return reinterpret_cast<const static_buffer<Tx, vx>&>(buf);
	    static_assert(sizeof(Tx) <= sizeof(T) * elements_per_lane);
            constexpr int vx = sizeof(T) * elements_per_lane / sizeof(Tx);
            return data.template as<Tx>()[i];
        }
        template<typename Tx>
        __host__ __device__  auto & to_varray(index_t kIdx) {
            return data.template to_varray<Tx>()[kIdx];
        }
        template<typename Tx>
        __host__ __device__  const auto & to_varray(index_t kIdx) const {
            return data.template to_varray<Tx>()[kIdx];
        }
};

using mfma_f16_32x8_row = mfma_regvec<float16,32,8,layout::row>;
using mfma_f16_32x16_row = mfma_regvec<float16,32,16,layout::row>;
using mfma_f16_16x16_row = mfma_regvec<float16,16,16,layout::row>;
using mfma_f16_16x32_row = mfma_regvec<float16,16,32,layout::row>;

template <index_t, index_t> struct mfma_f16_rowsrc;
template<> struct mfma_f16_rowsrc<32,8> {using type = mfma_f16_32x8_row;};
template<> struct mfma_f16_rowsrc<32,16> {using type = mfma_f16_32x16_row;};
template<> struct mfma_f16_rowsrc<16,16> {using type = mfma_f16_16x16_row;};
template<> struct mfma_f16_rowsrc<16,32> {using type = mfma_f16_16x32_row;};

//data structure for Wavetile[num_prefetches,MtilexMfma_K]
template <typename T, index_t rowHeight, index_t colWidth, typename mfma_src , typename rt_layout = layout::row>
struct mfma_srctile {
	using packed = typename packing<T>::packed;
	using unpacked = typename packing<T>::unpacked;

	static constexpr int numRowTiles   = rowHeight;
	static constexpr int numColTiles   = colWidth/mfma_src::num_cols;
	static constexpr int total_elements = mfma_src::total_elements * numRowTiles * numColTiles;
	using mfmaregvec_type = mfma_src;

	mfmaregvec_type data[numRowTiles][numColTiles];
	//add functions to access RowTiles and numColTiles
	//add transform functions (col->row / row->col) 
};

//data structure for ACCumlator
//mfma_sel chooses 16x16 or 32x32 acc structure
//rowHeight, colWidth values represents how many block(s) of mfma_sel
template <typename T, index_t rowHeight, index_t colWidth, typename mfma_inst_ ,typename rt_layout = layout::col>
struct mfma_acctile {
	using packed = typename packing<T>::packed;
	using unpacked = typename packing<T>::unpacked;
	static constexpr int numRowTiles   = rowHeight;
	static constexpr int numColTiles   = colWidth;

	using acc_type = typename mfma_inst_::ctype;
	static constexpr int num_acc_ = mfma_inst_::num_elements_c; 

	using tile_t = regtile<acc_type,1,num_acc_>;

	tile_t accbuf[numColTiles][numRowTiles];
	//define functions to access mfma_acc blocks
	//define functions to access contiguos RowTiles[0,1,2,..]
	//define functions to access contiguos ColTiles[0,1,2,..]
	//define functions to convert acc_type -> dest datatype

};

}

template<typename reg_layout=layout::row> using rv_fp16_mfma32x8 = MFMA::mfma_regvec<float16,32,8,reg_layout>;
template<typename reg_layout=layout::row> using rv_fp16_mfma32x16 = MFMA::mfma_regvec<float16,32,16,reg_layout>;
template<typename reg_layout=layout::row> using rv_fp16_mfma16x16 = MFMA::mfma_regvec<float16,16,16,reg_layout>;
template<typename reg_layout=layout::row> using rv_fp16_mfma16x32 = MFMA::mfma_regvec<float16,16,32,reg_layout>;

template<index_t height, index_t width,typename rt_layout=layout::row> using rt_fp16_mfma_32x8 = MFMA::mfma_srctile<float16, height, width,MFMA::mfma_f16_32x8_row,rt_layout>;
template<index_t height, index_t width,typename rt_layout=layout::row> using rt_fp16_mfma_32x16 = MFMA::mfma_srctile<float16, height, width,MFMA::mfma_f16_32x16_row,rt_layout>;
template<index_t height, index_t width,typename rt_layout=layout::row> using rt_fp16_mfma_16x16 = MFMA::mfma_srctile<float16, height, width,MFMA::mfma_f16_16x16_row,rt_layout>;
template<index_t height, index_t width,typename rt_layout=layout::row> using rt_fp16_mfma_16x32 = MFMA::mfma_srctile<float16, height, width,MFMA::mfma_f16_16x32_row,rt_layout>;

template<index_t height=1, index_t width=1, typename rt_layout=layout::row> using rt_fp16_1x1_32x8  = rt_fp16_mfma_32x8<1,1,rt_layout>;
template<index_t height=1, index_t width=2, typename rt_layout=layout::row> using rt_fp16_1x1_32x16  = rt_fp16_mfma_32x16<1,1,rt_layout>;
template<index_t height=2, index_t width=1, typename rt_layout=layout::row> using rt_fp16_2x1_64x8  = rt_fp16_mfma_32x8<2,1,rt_layout>;
template<index_t height=2, index_t width=2, typename rt_layout=layout::row> using rt_fp16_2x2_64x16  = rt_fp16_mfma_32x16<2,1,rt_layout>;
template<index_t height=4, index_t width=1, typename rt_layout=layout::row> using rt_fp16_4x1_128x8  = rt_fp16_mfma_32x8<4,1,rt_layout>;
template<index_t height=4, index_t width=2, typename rt_layout=layout::row> using rt_fp16_4x1_128x16  = rt_fp16_mfma_32x16<4,1,rt_layout>;
