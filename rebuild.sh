#!/bin/sh
SRC=gemm.cc
OUT=gemm.exe
TOP=`pwd`
BUILD="$TOP/build/"

rm -rf $BUILD ; mkdir $BUILD ; cd $BUILD

/opt/rocm/bin/hipcc $TOP/$SRC -fPIC -std=c++17 -v -O3 -Wall --offload-arch=gfx90a -save-temps -o $BUILD/$OUT

cd ../
