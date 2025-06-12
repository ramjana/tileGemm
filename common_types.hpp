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
    static __host__ __device__ constexpr T pack(const float16 &i, const float16 &j);
};

template<>
struct packing<float16>{
	using unpacked = float16;
	using packed = float162;

	static __host__ __device__ constexpr float162 pack(float16 &i, float16 &j) { return float162 {static_cast<float16>(i), static_cast<float16>(j)}; } 
	static __host__ __device__ constexpr index_t num_elements() { return 2; }

};
#if 0
template<typename T, index_t N>
struct static_buffer {
    T data[N];
    DEVICE_HOST auto & get(index_t i) {return data[i]; }
    DEVICE_HOST const auto & get(index_t i) const {return data[i]; }

    DEVICE_HOST auto & operator[](index_t i) {return data[i]; }
    DEVICE_HOST const auto & operator[](index_t i) const {return data[i]; }

    template<index_t I>
    DEVICE_HOST constexpr T& operator[](number<I>)
    {
        static_assert(I < N);
        return get(I);
    }

    template<index_t I>
    DEVICE_HOST constexpr const T& operator[](number<I>) const
    {
        static_assert(I < N);
        return get(I);
    }
};


template<typename T, index_t N>
struct vector_type {
    using data_type = T;
    using type = T __attribute__((ext_vector_type(N)));
    type data;

    template<typename Tx>
    DEVICE_HOST auto & as(){
        static_assert(sizeof(T) * N % sizeof(Tx) == 0);
        constexpr int vx = sizeof(T) * N / sizeof(Tx);
        return reinterpret_cast<static_buffer<Tx, vx>&>(data);
    }
    template<typename Tx>
    DEVICE_HOST const auto & as() const {
        static_assert(sizeof(T) * N % sizeof(Tx) == 0);
        constexpr int vx = sizeof(T) * N / sizeof(Tx);
        return reinterpret_cast<const static_buffer<Tx, vx>&>(data);
    }
    template<typename Tx>
    DEVICE_HOST auto & to_varray() {
        return as<Tx>();
    }

    template<typename Tx>
    DEVICE_HOST const auto & to_varray() const {
        return as<Tx>();
    }
};
#endif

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

// 2d-tile in memory 
// [rowHeight,ColWidth/vecWidth,vecWidth] 
template <typename T, index_t rowHeight, index_t colWidth, index_t vecWidth=8>
struct memtile{

	using packed = typename packing<T>::packed;
	using unpacked = typename packing<T>::unpacked;

        static_assert((colWidth % vecWidth) == 0);
	static_assert((colWidth & (colWidth-1)) == 0);

	static constexpr index_t elementsPerLane = packing<T>::num_elements();
	static constexpr index_t numberofElements = rowHeight * colWidth;
	static constexpr index_t numRows  = numberofElements / (AMD::WAVESIZE * vecWidth);
	using memvec_type = packed __attribute__ ((ext_vec_type(vecWidth/elementsPerLane)));
	memvec_type data[numRows];
	//access index of vector
	__host__ __device__ memvec_type & get(index_t rowIdx) { return data[rowIdx]; }
	__host__ __device__ constexpr const memvec_type & get(index_t rowIdx) const { return data[rowIdx]; }

};

namespace MFMA {


//MFMA regtiles & LDS mem tiles data structure
//mfma_regvec : source register for MFMA core computation
template<typename T, typename reg_layout=layout::row, index_t TILE_DIM0=32>
struct mfma_regvec {
	using packed = typename packing<T>::packed;
	using unpacked = typename packing<T>::unpacked;

	static constexpr int tilesize = TILE_DIM0;
	static constexpr int total_elements = tilesize * tilesize;
	static constexpr int num_rows = TILE_DIM0;  //inst_mfma_m
	static constexpr int num_cols = total_elements / TILE_DIM0;  //inst_mfma_k

	static constexpr int elements_per_lane = total_elements / num_rows;
	static constexpr int packed_per_thread = elements_per_lane / packing<T>::num_elements();
	static constexpr int registers_per_thread = packed_per_thread * sizeof(packed) / 4 ;

	static constexpr int col_pack = reg_layout::row_layout ? 1 : 2;
	static constexpr int row_pack = reg_layout::row_layout ? 2 : 1;

	using regvec_type = packed __attribute__ ((ext_vector_type(packed_per_thread)));

        regvec_type data;

	__host__ __device__ constexpr regvec_type & get(index_t i) { return data[i]; }
	__host__ __device__ constexpr const regvec_type & get(index_t i) const { return data[i]; }

};
//rowHeight , colHeight are multiple of MFMA instruction Tile (regvec)
template <typename T, index_t rowHeight, index_t colWidth, index_t TILE_DIM0=32, typename rt_layout = layout::row>
struct mfma_regtile {
	using packed = typename packing<T>::packed;
	using unpacked = typename packing<T>::unpacked;

	static constexpr int tilesize = TILE_DIM0;
	static constexpr int numRowTiles   = rowHeight;
	static constexpr int numColTiles   = colWidth;
	static constexpr int numRows = rowHeight * mfma_regvec<T,rt_layout,TILE_DIM0>::num_rows;
	static constexpr int numCols = colWidth * mfma_regvec<T,rt_layout,TILE_DIM0>::num_cols;

	static constexpr int total_elements = mfma_regvec<T,rt_layout,TILE_DIM0>::total_elements * numRowTiles * numColTiles;
	static constexpr int lanes_per_thread = mfma_regvec<T,rt_layout>::elements_per_thread;
	static constexpr int packed_per_thread = mfma_regvec<T,rt_layout>::packed_per_thread;
	static constexpr int registers_per_thread = mfma_regvec<T,rt_layout,TILE_DIM0>::registers_per_thread * numRowTiles * numColTiles;

	using regvec_type = packed __attribute__ ((ext_vector_type(packed_per_thread)));
	using mfmaregvec_type = mfma_regvec<T,rt_layout,TILE_DIM0>;

	mfmaregvec_type data[numRowTiles][numColTiles];
};

}

template<typename reg_layout=layout::row> using rv_fp16_mfma32x32x8 = MFMA::mfma_regvec<float16,reg_layout,32>;

template<index_t height, index_t width,typename rt_layout=layout::row> using rt_fp16_mfma_32x32x8 = MFMA::mfma_regtile<float16, height, width,32,rt_layout>;

template<index_t height=1, index_t width=1, typename rt_layout=layout::row> using rt_fp16_1x1  = rt_fp16_mfma_32x32x8<1,1,rt_layout>;
template<index_t height=1, index_t width=2, typename rt_layout=layout::row> using rt_fp16_1x2  = rt_fp16_mfma_32x32x8<1,2,rt_layout>;
template<index_t height=2, index_t width=1, typename rt_layout=layout::row> using rt_fp16_2x1  = rt_fp16_mfma_32x32x8<2,1,rt_layout>;
template<index_t height=2, index_t width=2, typename rt_layout=layout::row> using rt_fp16_2x2  = rt_fp16_mfma_32x32x8<2,2,rt_layout>;
template<index_t height=4, index_t width=1, typename rt_layout=layout::row> using rt_fp16_4x1  = rt_fp16_mfma_32x32x8<4,1,rt_layout>;
template<index_t height=4, index_t width=2, typename rt_layout=layout::row> using rt_fp16_4x2  = rt_fp16_mfma_32x32x8<4,2,rt_layout>;
