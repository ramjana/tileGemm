#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define DEVICE __device__
#define DEVICE_HOST __device__ __host__
#define GLOBAL __global__

using u32 = std::uint32_t;
using u8  = std::uint8_t;
using u16 = std::uint16_t;

typedef u32 index_t;

////////////////////////////////////////////////////
template<typename T, T v>
struct integral_constant {
    static constexpr T value = v;
    using value_type = T;
    using type = integral_constant;
    constexpr DEVICE_HOST operator value_type() const noexcept { return value; }
    constexpr DEVICE_HOST value_type operator()() const noexcept { return value; }
};

template<index_t v>
using number = integral_constant<index_t, v>;

static constexpr auto I0 = number<0>{};
static constexpr auto I1 = number<1>{};
static constexpr auto I2 = number<2>{};
static constexpr auto I3 = number<3>{};
static constexpr auto I4 = number<4>{};
static constexpr auto I5 = number<5>{};
static constexpr auto I6 = number<6>{};
static constexpr auto I7 = number<7>{};

template<bool v>
using bool_const = integral_constant<bool, v>;

namespace impl {
    // TODO: check builtin __type_pack_element
    template<index_t I, typename... Ts>
    using at_index_t = __type_pack_element<I, Ts... >;
} 

template<typename T,T... Ns>
struct sequence{
	using value_type = T;
	using type = sequence;

	static constexpr T n_element = sizeof...(Ns);

    template<index_t I>
    DEVICE_HOST static constexpr T get()
    {
        return impl::at_index_t<I, integral_constant<T, Ns>...>{};
    }
    template<index_t I>
    DEVICE_HOST static constexpr T get(number<I>)
    {
        return get<I>();
    }
    DEVICE_HOST static constexpr T back()
    {
        return get<n_element - 1>();
    }
    DEVICE_HOST static constexpr T front()
    {
        return get<0>();
    }
};

template<index_t...Ns>
using seq = sequence<index_t, Ns...>;

template<index_t N>
using make_integer_sequence = __make_integer_seq<sequence, index_t, N>;

namespace detail {

struct swallow {
    template <typename... Ts> DEVICE_HOST constexpr swallow(Ts&&...) {}
};

template <class>
struct constexpr_for_impl;

template <index_t... Is>
struct constexpr_for_impl<seq<Is...>>
{
    template <class F>
    DEVICE_HOST constexpr void operator()(F f) const
    {
        swallow{(f(number<Is>{}), 0)...};
    }
};

} // namespace detail

template <index_t begin, index_t end, index_t inc>
struct constexpr_for
{
    template <class F>
    DEVICE_HOST constexpr void operator()(F /*f*/) const
    {
        // TODO:
    }

};

template <index_t end>
struct constexpr_for<0, end, 1>
{
    template <class F>
    DEVICE_HOST constexpr void operator()(F f) const
    {
        detail::constexpr_for_impl<make_integer_sequence<end>>{}(f);
    }
};


using fp32 = float;
using float16 = _Float16;
using float162 = _Float16_2;

using fp32x1 = fp32 __attribute__ ((ext_vector_type(1)));
using fp32x2 = fp32 __attribute__ ((ext_vector_type(2)));
using fp32x3 = fp32 __attribute__ ((ext_vector_type(3)));
using fp32x4 = fp32 __attribute__ ((ext_vector_type(4)));
using fp32x8 = fp32 __attribute__ ((ext_vector_type(8)));


typedef float16 fp16x1 __attribute__ ((ext_vector_type(1)));
typedef float16 fp16x2 __attribute__ ((ext_vector_type(2)));
typedef float16 fp16x4 __attribute__ ((ext_vector_type(4)));
typedef float16 fp16x8 __attribute__ ((ext_vector_type(8)));

typedef  uint32_t u32x1 __attribute__ ((ext_vector_type(1))); 
typedef  uint32_t u32x2 __attribute__ ((ext_vector_type(2)));
typedef  uint32_t u32x4 __attribute__ ((ext_vector_type(4)));

typedef u32 dword_t;
typedef u32x2 dwordx2_t;
typedef u32x4 dwordx4_t;

template <class T>
struct remove_cvref {
  using type = std::remove_cv_t<std::remove_reference_t<T>>;
};

template <class T>
using remove_cvref_t = typename remove_cvref<T>::type;

template<typename T, index_t n_element_>
struct array {
    using type = array;
    static constexpr index_t n_element = n_element_;
    T data[n_element];

    template<index_t idx>
    DEVICE_HOST constexpr T& get() {
        static_assert(idx < n_element);
        return data[idx];
    }
    template<index_t idx>
    DEVICE_HOST constexpr const T& get() const {
        static_assert(idx < n_element);
        return data[idx];
    }
    DEVICE_HOST constexpr T& operator[](index_t i) { return data[i]; }
    DEVICE_HOST constexpr const T& operator[](index_t i) const { return data[i]; }

    template<index_t I>
    DEVICE_HOST constexpr T& operator[](number<I>) { return data[I]; }
    template<index_t I>
    DEVICE_HOST constexpr const T& operator[](number<I>) const { return data[I]; }

    DEVICE_HOST constexpr auto operator+=(const type & rhs)
    {
        #pragma unroll
        for(auto i = 0; i < n_element; i++)
        {
            data[i] += rhs[i];
        }
    }
};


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

//NEED FIX
template<typename T, index_t N>
struct vector_packedtype {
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

//#include "to_seq_predef.hpp"

namespace impl {

template<index_t idx, typename T, bool is_empty = std::is_empty_v<T>>
struct tuple_element {};

template<index_t idx, typename T>
struct tuple_element<idx, T, true> {
    DEVICE_HOST constexpr tuple_element() {}
    DEVICE_HOST constexpr tuple_element(const T&) {}
};

template<index_t idx, typename T>
struct tuple_element<idx, T, false> {
    DEVICE_HOST constexpr tuple_element() {}
    DEVICE_HOST constexpr tuple_element(const T& e) : element(e) {}
    T element;
};

template <std::size_t I, class T>
DEVICE_HOST constexpr T getv(tuple_element<I, T, true> const& x)
{ return {}; }

template <std::size_t I, class T>
DEVICE_HOST constexpr T const& getv(tuple_element<I, T, false> const& x)
{ return x.element; }

template <std::size_t I, class T>
DEVICE_HOST constexpr T& getv(tuple_element<I, T, false>& x)
{ return x.element; }


template <std::size_t I, class T>
DEVICE_HOST constexpr T&& getv(tuple_element<I, T, false>&& x)
{ return static_cast<T&&>(x.element); }

template<typename index_seq, typename... T>
struct tuple_base;

template<index_t... I, typename... T>
struct tuple_base<seq<I...>, T...> : public tuple_element<I, T>...{
    DEVICE_HOST constexpr
    tuple_base() {}

    template <class... U>
    DEVICE_HOST constexpr explicit
    tuple_base(U const&... u) : tuple_element<I,T>(u)... {}

    template <class... U>
    DEVICE_HOST constexpr
    tuple_base(tuple_base<seq<I...>, U...> const& u) : tuple_element<I,T>(getv(static_cast<tuple_element<I,U> const&>(u)))... {}
};

}

template <class... T>
struct tuple : impl::tuple_base<make_integer_sequence<sizeof...(T)>, T...>
{
    using base = impl::tuple_base<make_integer_sequence<sizeof...(T)>, T...>;
    DEVICE_HOST constexpr
    tuple() {}

    template <class... U>
    DEVICE_HOST constexpr
    tuple(U const&... u) : impl::tuple_base<make_integer_sequence<sizeof...(T)>, T...>(u...) {}

    template <class... U>
    DEVICE_HOST constexpr
    tuple(tuple<U...> const& u)
        : impl::tuple_base<make_integer_sequence<sizeof...(T)>, T...>(static_cast<impl::tuple_base<U...> const&>(u)) {}

    template<index_t I>
    DEVICE_HOST constexpr decltype(auto) get() const
    {
        return impl::getv<I>(*this);
    }

    template<index_t I>
    DEVICE_HOST constexpr decltype(auto) get()
    {
        return impl::getv<I>(*this);
    }
};

template <class... T>
DEVICE_HOST constexpr
tuple<T...>
make_tuple(T const&... t)
{
  return {t...};
}

namespace detail {
template <typename X, typename Y>
struct tuple_concat;

template <typename... Xs, typename... Ys>
struct tuple_concat<tuple<Xs...>, tuple<Ys...>>
{
    using type = tuple<Xs..., Ys...>;
};

}

template<typename Y, typename X>
__device__ constexpr Y bit_cast(X& x)
{
   return __builtin_bit_cast(Y,x);
}

namespace AMD {
	constexpr index_t WAVESIZE{64};
	constexpr index_t WAVESHIFT_FACTOR{6};
	constexpr index_t BLOCKSIZE{256};
        __device__ __inline__ int waveid() { return threadIdx.x >> 6; }
	__device__ __inline__ int laneid() { return threadIdx.x & 0x3f; }
	__device__ __inline__ int blockId() { return blockIdx.x; }
	__device__ __inline__ int blockSize() { return blockDim.x; }

	constexpr int LDSSIZE{64*1024};
}

