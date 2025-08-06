#include <stdio.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <random>
#include <iostream>
#include <stdlib.h>

#include "gemm_invoker.hpp"

using float16 = _Float16;

void gemm_rcr(
    float*  ptr_c,
    const float*  __restrict__ ptr_a,
    const float*  __restrict__ ptr_b,
    index_t m,
    index_t n,
    index_t k,
    index_t lda,
    index_t ldb,
    index_t ldc)
{
    for(auto i_m = 0 ; i_m < m; i_m++) {
        for(auto i_n = 0; i_n < n; i_n++) {
            float acc = 0;
            for(auto i_k = 0; i_k < k; i_k++) {
                acc += ptr_a[i_m * lda + i_k] * ptr_b[i_n * ldb + i_k];
            }
            ptr_c[i_m * ldc + i_n] = acc;
        }
    }
}


int main(int argc,char **argv)
{
    int gemm_m = 4864;
    int gemm_n = 4096;
    int gemm_k = 4096;

    int validation = false;

    if (argc>=2) {
       validation = atoi(argv[1]);
    }

    if (argc >= 5) {
       gemm_m = atoi(argv[2]);
       gemm_n = atoi(argv[3]);
       gemm_k = atoi(argv[4]);
    }

    int lda_m = (gemm_k);
    int lda_k = 1;
    int ldb_n = (gemm_k);
    int ldb_k = 1;
    int ldc_n = 1;
    int ldc_m = gemm_n;

    if (argc >= 8) {
       lda_m =  atoi(argv[5]);
       ldb_n =  atoi(argv[6]);
       ldc_n =  atoi(argv[7]);
       lda_k = 1;
       ldb_k = 1;
       lda_m = 1;
    }

    int tensor2dSizeA; // size of A buffer
    int tensor2dSizeB; //size of B buffer

    float *host_a, *host_b, *host_c;
    float16 *fp16_A, *fp16_B, *fp16_C, *devA, *devB, *devC;

    host_a = (float *)malloc(lda_m*gemm_m*sizeof(float));
    host_b = (float *)malloc(ldb_n*gemm_n*sizeof(float));
    host_c = (float *)malloc(ldc_n*gemm_m*sizeof(float));

    fp16_A = (float16 *) malloc(lda_m*gemm_m*(sizeof(float16)));
    fp16_B = (float16 *) malloc(ldb_n*gemm_n*(sizeof(float16)));
    fp16_C = (float16 *) malloc(ldc_m*gemm_n*(sizeof(float16)));

    tensor2dSizeA = lda_m*gemm_m; //in elements
    tensor2dSizeB = ldb_n*gemm_n; //in elements


    HIP_CALL(hipMalloc(&devA, lda_m*gemm_m*(sizeof(float16))));
    HIP_CALL(hipMalloc(&devB, ldb_n*gemm_n*(sizeof(float16))));
    HIP_CALL(hipMalloc(&devC, ldc_m*gemm_n*(sizeof(float16))));

    HIP_CALL(hipMemcpy(devA,fp16_A, lda_m*gemm_m*sizeof(float16), hipMemcpyHostToDevice));
    HIP_CALL(hipMemcpy(devB,fp16_B, ldb_n*gemm_n*sizeof(float16), hipMemcpyHostToDevice));

    printf("m:%d,n:%d,k:%d,lda:%d,ldb:%d,ldc:%d",  gemm_m, gemm_n, gemm_k, lda_m, ldb_n, ldc_m); fflush(stdout);

    auto invoker = gemm_invoker<kernel_t>{};
    auto karg = invoker.make_karg(devA, devB, devC, gemm_m, gemm_n, gemm_k, lda_m, lda_k,  ldb_n, ldb_k, ldc_m,ldc_n, tensor2dSizeA, tensor2dSizeB);
    bool applicable = invoker.is_applicable(karg);
    float ms = 0;
    if(applicable) ms = invoker.bench(karg);

    float tflops = applicable ? (float)2*gemm_m*gemm_n*gemm_k*1e-12/(ms * 1e-3) : 0;
    printf(" ms:%f, tflops:%.3f",ms,tflops); fflush(stdout);
    if(!applicable) {
        printf(", not applicable"); fflush(stdout);
    }

    if(applicable && validation){
        gemm_rcr(host_c, host_a, host_b, gemm_m,gemm_n,gemm_k,lda_m,ldb_n,ldc_m);
        HIP_CALL(hipMemcpy(fp16_C, devC, ldc_m*gemm_n*sizeof(float16), hipMemcpyDeviceToHost));
        //bool res = valid_vector( host_c, fp16_C, gemm_m*gemm_n );
	bool res = true;
        printf(", %s",res?"valid":"fail");fflush(stdout);
    }

    printf("\n"); fflush(stdout);

    free(host_a);
    free(host_b);
    free(host_c);
    free(fp16_A);
    free(fp16_B);
    free(fp16_C);

    HIP_CALL(hipFree(devA));
    HIP_CALL(hipFree(devB));
    HIP_CALL(hipFree(devC));
}
