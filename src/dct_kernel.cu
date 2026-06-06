#include <cuda_runtime.h>
#include "dct_kernel.hpp"
#include <time.h>
#include <stdlib.h>
#include <stdio.h>
#include <iostream>

#define LF_SIZE 45841250
#define SIZES 2

void checkCUDAError(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s at %s:%d\n", cudaGetErrorString(code), file, line);
        exit(code);
    }
}
#define gpuErrchk(ans) { checkCUDAError((ans), __FILE__, __LINE__); }

__constant__ double BASIS13[13 * 13] = {
1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,
1.40390235323759338,1.32231265144484689,1.16387494476104925,0.93779705680103165,0.65721781265334278,0.33844345812379117,-0.00000000000000023,-0.33844345812379040,-0.65721781265334267,-0.93779705680103120,-1.16387494476104925,-1.32231265144484689,-1.40390235323759338,
1.37311908647910430,1.05855405164560357,0.50148704053933324,-0.17046460798050689,-0.80336486913323779,-1.25222392036374819,-1.41421356237309515,-1.25222392036374908,-0.80336486913323812,-0.17046460798050786,0.50148704053933324,1.05855405164560312,1.37311908647910430,
1.32231265144484689,0.65721781265334278,-0.33844345812379040,-1.16387494476104925,-1.40390235323759338,-0.93779705680103143,-0.00000000000000026,0.93779705680103143,1.40390235323759338,1.16387494476104969,0.33844345812379090,-0.65721781265334178,-1.32231265144484667,
1.25222392036374863,0.17046460798050705,-1.05855405164560379,-1.37311908647910452,-0.50148704053933368,0.80336486913323646,1.41421356237309515,0.80336486913323912,-0.50148704053933302,-1.37311908647910408,-1.05855405164560379,0.17046460798050575,1.25222392036374863,
1.16387494476104925,-0.33844345812379040,-1.40390235323759338,-0.65721781265334345,0.93779705680103143,1.32231265144484689,0.00000000000000043,-1.32231265144484667,-0.93779705680103220,0.65721781265334167,1.40390235323759316,0.33844345812379001,-1.16387494476104836,
1.05855405164560357,-0.80336486913323779,-1.25222392036374908,0.50148704053933324,1.37311908647910452,-0.17046460798050719,-1.41421356237309515,-0.17046460798050697,1.37311908647910408,0.50148704053933413,-1.25222392036374863,-0.80336486913323968,1.05855405164560268,
0.93779705680103165,-1.16387494476104925,-0.65721781265334345,1.32231265144484689,0.33844345812379090,-1.40390235323759338,-0.00000000000000061,1.40390235323759316,-0.33844345812378851,-1.32231265144484711,0.65721781265334134,1.16387494476105080,-0.93779705680102898,
0.80336486913323812,-1.37311908647910430,0.17046460798050733,1.25222392036374908,-1.05855405164560290,-0.50148704053933635,1.41421356237309515,-0.50148704053933035,-1.05855405164560379,1.25222392036374730,0.17046460798050747,-1.37311908647910497,0.80336486913323779,
0.65721781265334278,-1.40390235323759338,0.93779705680103143,0.33844345812379090,-1.32231265144484711,1.16387494476104991,0.00000000000000078,-1.16387494476105080,1.32231265144484644,-0.33844345812379062,-0.93779705680103087,1.40390235323759294,-0.65721781265334078,
0.50148704053933324,-1.25222392036374908,1.37311908647910430,-0.80336486913323635,-0.17046460798050697,1.05855405164560379,-1.41421356237309515,1.05855405164560268,-0.17046460798050525,-0.80336486913324001,1.37311908647910386,-1.25222392036374930,0.50148704053932958,
0.33844345812379117,-0.93779705680103143,1.32231265144484689,-1.40390235323759338,1.16387494476104991,-0.65721781265334367,0.00000000000000156,0.65721781265334756,-1.16387494476104814,1.40390235323759338,-1.32231265144484644,0.93779705680103242,-0.33844345812379484,
0.17046460798050705,-0.50148704053933368,0.80336486913323912,-1.05855405164560379,1.25222392036374930,-1.37311908647910430,1.41421356237309515,-1.37311908647910452,1.25222392036374708,-1.05855405164560223,0.80336486913323746,-0.50148704053932947,0.17046460798050439,
};

__constant__ double BASIS16[16 * 16] = {
1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,1.00000000000000000,
1.40740373752638259,1.35331800117435264,1.24722501298667132,1.09320186700175759,0.89716758634263638,0.66665565847774677,0.41052452752235735,0.13861716919909170,-0.13861716919909153,-0.41052452752235713,-0.66665565847774666,-0.89716758634263616,-1.09320186700175759,-1.24722501298667110,-1.35331800117435264,-1.40740373752638237,
1.38703984532214752,1.17587560241935885,0.78569495838710235,0.27589937928294311,-0.27589937928294295,-0.78569495838710190,-1.17587560241935885,-1.38703984532214752,-1.38703984532214752,-1.17587560241935907,-0.78569495838710213,-0.27589937928294361,0.27589937928294306,0.78569495838710168,1.17587560241935885,1.38703984532214730,
1.35331800117435264,0.89716758634263638,0.13861716919909170,-0.66665565847774666,-1.24722501298667110,-1.40740373752638259,-1.09320186700175781,-0.41052452752235752,0.41052452752235696,1.09320186700175714,1.40740373752638259,1.24722501298667132,0.66665565847774699,-0.13861716919909056,-0.89716758634263538,-1.35331800117435219,
1.30656296487637658,0.54119610014619712,-0.54119610014619701,-1.30656296487637658,-1.30656296487637680,-0.54119610014619779,0.54119610014619735,1.30656296487637635,1.30656296487637658,0.54119610014619801,-0.54119610014619723,-1.30656296487637613,-1.30656296487637658,-0.54119610014619812,0.54119610014619701,1.30656296487637613,
1.24722501298667132,0.13861716919909170,-1.09320186700175759,-1.35331800117435286,-0.41052452752235752,0.89716758634263649,1.40740373752638259,0.66665565847774699,-0.66665565847774633,-1.40740373752638259,-0.89716758634263616,0.41052452752235785,1.35331800117435219,1.09320186700175848,-0.13861716919909023,-1.24722501298667088,
1.17587560241935885,-0.27589937928294295,-1.38703984532214752,-0.78569495838710213,0.78569495838710168,1.38703984532214752,0.27589937928294372,-1.17587560241935862,-1.17587560241935929,0.27589937928294150,1.38703984532214752,0.78569495838710268,-0.78569495838710124,-1.38703984532214775,-0.27589937928294550,1.17587560241935707,
1.09320186700175759,-0.66665565847774666,-1.35331800117435286,0.13861716919909076,1.40740373752638259,0.41052452752235769,-1.24722501298667110,-0.89716758634263616,0.89716758634263527,1.24722501298667177,-0.41052452752235769,-1.40740373752638259,-0.13861716919909445,1.35331800117435286,0.66665565847774766,-1.09320186700175581,
1.00000000000000022,-1.00000000000000000,-1.00000000000000022,0.99999999999999978,1.00000000000000022,-0.99999999999999889,-0.99999999999999956,0.99999999999999878,0.99999999999999967,-0.99999999999999856,-0.99999999999999978,0.99999999999999845,1.00000000000000000,-0.99999999999999845,-1.00000000000000022,0.99999999999999822,
0.89716758634263638,-1.24722501298667110,-0.41052452752235752,1.40740373752638259,-0.13861716919909056,-1.35331800117435264,0.66665565847774610,1.09320186700175848,-1.09320186700175759,-0.66665565847774744,1.35331800117435286,0.13861716919909461,-1.40740373752638281,0.41052452752235719,1.24722501298667310,-0.89716758634263460,
0.78569495838710235,-1.38703984532214752,0.27589937928294306,1.17587560241935907,-1.17587560241935862,-0.27589937928294267,1.38703984532214775,-0.78569495838710124,-0.78569495838710279,1.38703984532214752,-0.27589937928294345,-1.17587560241935840,1.17587560241935685,0.27589937928294600,-1.38703984532214797,0.78569495838710057,
0.66665565847774677,-1.40740373752638259,0.89716758634263649,0.41052452752235769,-1.35331800117435264,1.09320186700175759,0.13861716919909176,-1.24722501298667288,1.24722501298667199,-0.13861716919909237,-1.09320186700175737,1.35331800117435264,-0.41052452752235702,-0.89716758634263694,1.40740373752638237,-0.66665565847774066,
0.54119610014619712,-1.30656296487637680,1.30656296487637635,-0.54119610014619723,-0.54119610014619812,1.30656296487637658,-1.30656296487637613,0.54119610014619668,0.54119610014619857,-1.30656296487637791,1.30656296487637680,-0.54119610014619624,-0.54119610014619912,1.30656296487637791,-1.30656296487637480,0.54119610014619102,
0.41052452752235735,-1.09320186700175781,1.40740373752638259,-1.24722501298667110,0.66665565847774610,0.13861716919909176,-0.89716758634263649,1.35331800117435352,-1.35331800117435286,0.89716758634263472,-0.13861716919909203,-0.66665565847774810,1.24722501298667332,-1.40740373752638237,1.09320186700175515,-0.41052452752235152,
0.27589937928294311,-0.78569495838710213,1.17587560241935907,-1.38703984532214775,1.38703984532214752,-1.17587560241935840,0.78569495838710124,-0.27589937928294345,-0.27589937928294583,0.78569495838710313,-1.17587560241935840,1.38703984532214819,-1.38703984532214641,1.17587560241935929,-0.78569495838710013,0.27589937928293734,
0.13861716919909170,-0.41052452752235752,0.66665565847774699,-0.89716758634263616,1.09320186700175848,-1.24722501298667288,1.35331800117435352,-1.40740373752638281,1.40740373752638237,-1.35331800117435264,1.24722501298667177,-1.09320186700175848,0.89716758634263416,-0.66665565847774033,0.41052452752235619,-0.13861716919908601,
};

__constant__ double BASIS7[7 * 7] = 
{
1,1,1,1,1,1,1,
1.3787562757436209,1.1056766859965506,0.61360426835320059,8.6595605623549341e-17,-0.61360426835320048,-1.1056766859965501,-1.3787562757436209,
1.2741623922635348,0.31469212271294766,-0.88174773378993476,-1.4142135623730951,-0.88174773378993498,0.31469212271294611,1.274162392263535,
1.1056766859965506,-0.61360426835320048,-1.3787562757436209,-2.5978681687064801e-16,1.3787562757436207,0.61360426835320092,-1.1056766859965501,
0.88174773378993487,-1.2741623922635346,-0.31469212271294789,1.4142135623730951,-0.31469212271294716,-1.2741623922635361,0.88174773378993632,
0.61360426835320059,-1.3787562757436209,1.1056766859965503,4.3297802811774672e-16,-1.1056766859965508,1.3787562757436207,-0.61360426835319981,
0.31469212271294766,-0.88174773378993498,1.2741623922635354,-1.4142135623730951,1.2741623922635343,-0.8817477337899341,0.31469212271294666,
};

__constant__ double BASIS8[8 * 8] = 
{
1,1,1,1,1,1,1,1,
1.3870398453221475,1.1758756024193588,0.78569495838710235,0.27589937928294311,-0.27589937928294295,-0.7856949583871019,-1.1758756024193588,-1.3870398453221475,
1.3065629648763766,0.54119610014619712,-0.54119610014619701,-1.3065629648763766,-1.3065629648763768,-0.54119610014619779,0.54119610014619735,1.3065629648763764,
1.1758756024193588,-0.27589937928294295,-1.3870398453221475,-0.78569495838710213,0.78569495838710168,1.3870398453221475,0.27589937928294372,-1.1758756024193586,
1.0000000000000002,-1,-1.0000000000000002,0.99999999999999978,1.0000000000000002,-0.99999999999999889,-0.99999999999999956,0.99999999999999878,
0.78569495838710235,-1.3870398453221475,0.27589937928294306,1.1758756024193591,-1.1758756024193586,-0.27589937928294267,1.3870398453221477,-0.78569495838710124,
0.54119610014619712,-1.3065629648763768,1.3065629648763764,-0.54119610014619723,-0.54119610014619812,1.3065629648763766,-1.3065629648763761,0.54119610014619668,
0.27589937928294311,-0.78569495838710213,1.1758756024193591,-1.3870398453221477,1.3870398453221475,-1.1758756024193584,0.78569495838710124,-0.27589937928294345,
};

/*
=================================================
KERNEL 13X13X16X16
=================================================
*/

// Paralelizar sobre as espaciais e iterar sobre as angulares

__global__ void dct4d_x_kernel_13x13x16x16(double* d_buffer,
                             int W, int Z, int Y, int X)
{
    double normalizer = 1.3919410907075054;
    int TILE_DIM = 16;

    int X_stride = 1;         
    int Y_stride = X;         
    int Z_stride = Y * X;     
    int W_stride = Z * Y * X;

    int buffer_strides[6] = {2*W*Z*Y*X, W*Z*Y*X, W_stride, Z_stride, Y_stride, X_stride};

    int macroblock_x = blockIdx.x * 31;
    int macroblock_y = blockIdx.y * 31;

    int subblock_x = macroblock_x + 15;
    int subblock_y = macroblock_y + 15;

    if (subblock_x >= X || subblock_y >= Y) return;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int global_x = subblock_x + tx;
    int global_y = subblock_y + ty;

    if (global_x >= X || global_y >= Y) return;

    for (int z = 0; z < Z; ++z) {
        for (int w = 0; w < W; ++w) {
            double sum = 0.0;

            for (int x_in_local = 0; x_in_local < TILE_DIM; ++x_in_local) {
                // int x_in_global = block_offset_x + x_in_local;
                int x_in_global = subblock_x + x_in_local;

                int input_idx = 0*buffer_strides[1] + w*W_stride + z*Z_stride + global_y*Y_stride + x_in_global*X_stride;

                int basis_idx = tx * TILE_DIM + x_in_local;

                sum += d_buffer[input_idx] * BASIS16[basis_idx];
            }

            // int x_out_global = block_offset_x + tx;
            int x_out_global = subblock_x + tx;

            int output_idx = 1*buffer_strides[1] + w*W_stride + z*Z_stride + global_y*Y_stride + x_out_global*X_stride;

            d_buffer[output_idx] = sum;
        }
    }
}

__global__ void dct4d_y_kernel_13x13x16x16(double* d_buffer,
                               int W, int Z, int Y, int X) 
{
    double normalizer = 1.3919410907075054;
    int TILE_DIM = 16;

    int X_stride = 1;
    int Y_stride = X;
    int Z_stride = Y * X;
    int W_stride = Y * X * Z;

    int buffer_strides[6] = {2*W*Z*Y*X, W*Z*Y*X, W_stride, Z_stride, Y_stride, X_stride};

    int macroblock_x = blockIdx.x * 31;
    int macroblock_y = blockIdx.y * 31;

    int subblock_x = macroblock_x + 15;
    int subblock_y = macroblock_y + 15;

    if (subblock_x >= X || subblock_y >= Y) return;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int global_x = subblock_x + tx;
    int global_y = subblock_y + ty;

    if (global_x >= X || global_y >= Y) return;


    for (int z = 0; z < Z; ++z) {
        for (int w = 0; w < W; ++w) {
            double sum = 0.0;
            for (int y_in_local = 0; y_in_local < TILE_DIM; ++y_in_local) {
                // int y_in_global = block_offset_y + y_in_local;
                int y_in_global = subblock_y + y_in_local;

                int input_idx = 1*buffer_strides[1] + w*W_stride + z*Z_stride + y_in_global*Y_stride + global_x*X_stride;
                int basis_idx = ty * TILE_DIM + y_in_local;

                sum += d_buffer[input_idx] * BASIS16[basis_idx];
            }

            // int y_out_global = block_offset_y + ty;
            int y_out_global = subblock_y + ty;
            int output_idx = 0*buffer_strides[1] + w*W_stride + z*Z_stride + y_out_global*Y_stride + global_x*X_stride;

            d_buffer[output_idx] = sum;
        }
    }
}

__global__ void dct4d_z_kernel_13x13x16x16(double* d_buffer,
    int W, int Z, int Y, int X) 
{   
    int TILE_DIM = 16;
    int ANGULAR_DIM = 13;
    double normalizer = 1.3919410907075054;
    
    int X_stride = 1;
    int Y_stride = X;
    int Z_stride = Y * X;
    int W_stride = Y * X * Z;

    int buffer_strides[6] = {2*W*Z*Y*X, W*Z*Y*X, W_stride, Z_stride, Y_stride, X_stride};

    int macroblock_x = blockIdx.x * 31;
    int macroblock_y = blockIdx.y * 31;

    int subblock_x = macroblock_x + 15;
    int subblock_y = macroblock_y + 15;

    if (subblock_x >= X || subblock_y >= Y) return;
               
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int global_x = subblock_x + tx;
    int global_y = subblock_y + ty;

    if (global_x >= X || global_y >= Y) return;

    for (int w = 0; w < W; ++w) {
        for (int z_out = 0; z_out < ANGULAR_DIM; ++z_out) {
            double sum = 0.0;

            for (int z_in = 0; z_in < ANGULAR_DIM; ++z_in) {
                int input_idx = 0*buffer_strides[1] + w*W_stride + z_in*Z_stride + global_y*Y_stride + global_x*X_stride;

                int basis_idx = z_out * ANGULAR_DIM + z_in;
                
                sum += d_buffer[input_idx] * BASIS13[basis_idx];
            }

            int output_idx = 1*buffer_strides[1] + w*W_stride + z_out*Z_stride + global_y*Y_stride + global_x*X_stride;

            d_buffer[output_idx] = sum * normalizer;
        }
    }
}

__global__ void dct4d_w_kernel_13x13x16x16(double* d_buffer,
    int W, int Z, int Y, int X) 
{
    const int TILE_DIM = 16;
    const int ANGULAR_DIM = 13;
    double normalizer = 1.3919410907075054;

    int X_stride = 1;
    int Y_stride = X;
    int Z_stride = Y * X;
    int W_stride = Y * X * Z;    

    int buffer_strides[6] = {2*W*Z*Y*X, W*Z*Y*X, W_stride, Z_stride, Y_stride, X_stride};
    /*
        Qual é a posição do macrobloco que o threadblock atual processa?
        Utilizamos o espaçamento entre o início de cada macrobloco pra x e pra y
    */

    int macroblock_x = blockIdx.x * 31;
    int macroblock_y = blockIdx.y * 31;

    /*
        Qual é a posição do subbloco que o threadblock atual processa?
        Aplicar o deslocamento necessário para encontrar a posição inicial do subbloco
    */

    int subblock_x = macroblock_x + 15;
    int subblock_y = macroblock_y + 15;

    /*
        Qual é a posição da amostra que a thread processa
    */    
    int global_x = subblock_x + threadIdx.x;
    int global_y = subblock_y + threadIdx.y;

    if (global_x >= X || global_y >= Y) return;

    /*
    ==========================================================================================
    A idéia é iterar sobre todas as vistas (óbviamente).
    A onda a ser utilizada na dimensão W dependerá da linha de vistas.
    Os elementos de d_buffer a serem pegos serão [:][z][global_y][global_x].
    O output resultante dependerá de [w_out][z][global_x][global_y], ou seja, a posição global
    do respectivo thread dependendo da iteração de vista.
    ==========================================================================================
    */

    for (int z = 0; z < Z; ++z) {
        for (int w_out = 0; w_out < ANGULAR_DIM; ++w_out) {
            double sum = 0.0;

            for (int w_in = 0; w_in < W; ++w_in) {
                int input_idx = 1*buffer_strides[1] + w_in*W_stride + z*Z_stride + global_y*Y_stride + global_x*X_stride;
                int basis_idx = w_out * ANGULAR_DIM + w_in;

                sum += d_buffer[input_idx] * BASIS13[basis_idx];
            }
            int output_idx = 0*buffer_strides[1] + w_out*W_stride + z*Z_stride + global_y*Y_stride + global_x*X_stride;

            d_buffer[output_idx] = sum * normalizer;
        }
    }
}

/*
=================================================
KERNEL 7x7x8x8 S/ SMEM
=================================================
*/

__global__ void dct4d_x_kernel_7x7x8x8(double* d_buffer,
                             int W, int Z, int Y, int X)
{
    double normalizer = 1.9685019685029528;

    int ANGULAR_DIM = 7;
    int SPATIAL_DIM = 8;

    int X_stride = 1;         
    int Y_stride = X;         
    int Z_stride = Y * X;     
    int W_stride = Z * Y * X;

    int buffer_strides[6] = {2*W*Z*Y*X, W*Z*Y*X, W_stride, Z_stride, Y_stride, X_stride};

    int macroblock_x = blockIdx.x * 31;
    int macroblock_y = blockIdx.y * 31;

    int positions[3] = {7, 15, 23};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            int subblock_x = macroblock_x + positions[i];
            int subblock_y = macroblock_y + positions[j];

            if (subblock_x >= X || subblock_y >= Y) return;

            int global_x = subblock_x + threadIdx.x;
            int global_y = subblock_y + threadIdx.y;

            if (global_x >= X || global_y >= Y) return;

            int ANGULAR_OFFSET_Z = 6;
            int ANGULAR_OFFSET_W = 6;

            for (int z = 0; z < ANGULAR_DIM; ++z) {
                int global_z = ANGULAR_OFFSET_Z + z;
                for (int w = 0; w < ANGULAR_DIM; ++w) {
                    int global_w = ANGULAR_OFFSET_W + w;

                    double sum = 0.0;
                    for (int x_in_local = 0; x_in_local < SPATIAL_DIM; ++x_in_local) {
                        // int x_in_global = block_offset_x + x_in_local;
                        int x_in_global = subblock_x + x_in_local;

                        int input_idx = 1*buffer_strides[0] + 0*buffer_strides[1] + global_w*W_stride + global_z*Z_stride + global_y*Y_stride + x_in_global*X_stride;

                        int basis_idx = threadIdx.x * SPATIAL_DIM + x_in_local;

                        sum += d_buffer[input_idx] * BASIS8[basis_idx];
                    }

                    // int x_out_global = block_offset_x + tx;
                    int x_out_global = subblock_x + threadIdx.x;

                    int output_idx = 1*buffer_strides[0] + 1*buffer_strides[1] + global_w*W_stride + global_z*Z_stride + global_y*Y_stride + x_out_global*X_stride;

                    d_buffer[output_idx] = sum * normalizer;
                }
            }
        }
    }
}

__global__ void dct4d_y_kernel_7x7x8x8(double* d_buffer,
                               int W, int Z, int Y, int X) 
{
    double normalizer = 1.9685019685029528;
    int ANGULAR_DIM = 7;
    int SPATIAL_DIM = 8;

    int X_stride = 1;
    int Y_stride = X;
    int Z_stride = Y * X;
    int W_stride = Y * X * Z;

    int buffer_strides[6] = {2*W*Z*Y*X, W*Z*Y*X, W_stride, Z_stride, Y_stride, X_stride};

    int macroblock_x = blockIdx.x * 31;
    int macroblock_y = blockIdx.y * 31;

    int positions[3] = {7, 15, 23};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            int subblock_x = macroblock_x + positions[i];
            int subblock_y = macroblock_y + positions[j];

            if (subblock_x >= X || subblock_y >= Y) return;

            int global_x = subblock_x + threadIdx.x;
            int global_y = subblock_y + threadIdx.y;

            if (global_x >= X || global_y >= Y) return;

            int ANGULAR_OFFSET_Z = 6;
            int ANGULAR_OFFSET_W = 6;

            for (int z = 0; z < ANGULAR_DIM; ++z) {
                int global_z = ANGULAR_OFFSET_Z + z;
                for (int w = 0; w < ANGULAR_DIM; ++w) {
                    int global_w = ANGULAR_OFFSET_W + w;

                    double sum = 0.0;
                    for (int y_in_local = 0; y_in_local < SPATIAL_DIM; ++y_in_local) {
                        // int y_in_global = block_offset_y + y_in_local;
                        int y_in_global = subblock_y + y_in_local;

                        int input_idx = 1*buffer_strides[0] + 1*buffer_strides[1] + global_w*W_stride + global_z*Z_stride + y_in_global*Y_stride + global_x*X_stride;
                        int basis_idx = threadIdx.y * SPATIAL_DIM + y_in_local;

                        sum += d_buffer[input_idx] * BASIS8[basis_idx];
                    }

                    // int y_out_global = block_offset_y + ty;
                    int y_out_global = subblock_y + threadIdx.y;
                    int output_idx = 1*buffer_strides[0] + 0*buffer_strides[1] + global_w*W_stride + global_z*Z_stride + y_out_global*Y_stride + global_x*X_stride;

                    d_buffer[output_idx] = sum * normalizer;
                }
            }
        }
    }
}

__global__ void dct4d_z_kernel_7x7x8x8(double* d_buffer,
    int W, int Z, int Y, int X) 
{   
    int SPATIAL_DIM = 8;
    int ANGULAR_DIM = 7;
    double normalizer = 1.3627702877384937;
    
    int X_stride = 1;
    int Y_stride = X;
    int Z_stride = Y * X;
    int W_stride = Y * X * Z;

    int buffer_strides[6] = {2*W*Z*Y*X, W*Z*Y*X, W_stride, Z_stride, Y_stride, X_stride};

    int macroblock_x = blockIdx.x * 31;
    int macroblock_y = blockIdx.y * 31;

    int positions[3] = {7, 15, 23};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            int subblock_x = macroblock_x + positions[i];
            int subblock_y = macroblock_y + positions[j];

            if (subblock_x >= X || subblock_y >= Y) return;

            int global_x = subblock_x + threadIdx.x;
            int global_y = subblock_y + threadIdx.y;

            if (global_x >= X || global_y >= Y) return;

            int ANGULAR_OFFSET_Z = 6;
            int ANGULAR_OFFSET_W = 6;

            for (int w = 0; w < ANGULAR_DIM; ++w) {
                int global_w = ANGULAR_OFFSET_W + w;
                for (int z_out = 0; z_out < ANGULAR_DIM; ++z_out) {
                    int global_z_out = ANGULAR_OFFSET_Z + z_out;
                    double sum = 0.0;

                    for (int z_in = 0; z_in < ANGULAR_DIM; ++z_in) {
                        int global_z_in = ANGULAR_OFFSET_Z + z_in;
                        int input_idx = 1*buffer_strides[0] + 0*buffer_strides[1] + global_w*W_stride + global_z_in*Z_stride + global_y*Y_stride + global_x*X_stride;

                        int basis_idx = z_out * ANGULAR_DIM + z_in;
                        
                        sum += d_buffer[input_idx] * BASIS7[basis_idx];
                    }

                    int output_idx = 1*buffer_strides[0] + 1*buffer_strides[1] + global_w*W_stride + global_z_out*Z_stride + global_y*Y_stride + global_x*X_stride;

                    d_buffer[output_idx] = sum * normalizer;
                }
            }
        }
    }
}

__global__ void dct4d_w_kernel_7x7x8x8(double* d_buffer,
    int W, int Z, int Y, int X) 
{
    const int SPATIAL_DIM = 8;
    const int ANGULAR_DIM = 7;
    const int ANGULAR_OFFSET_Z = 6;
    const int ANGULAR_OFFSET_W = 6;
    const double normalizer = 1.3627702877384937;

    const int X_stride = 1;
    const int Y_stride = X;
    const int Z_stride = Y * X;
    const int W_stride = Y * X * Z;    

    int buffer_strides[6] = {2*W*Z*Y*X, W*Z*Y*X, W_stride, Z_stride, Y_stride, X_stride};
    /*
        Qual é a posição do macrobloco que o threadblock atual processa?
        Utilizamos o espaçamento entre o início de cada macrobloco pra x e pra y
    */

    int macroblock_x = blockIdx.x * 31;
    int macroblock_y = blockIdx.y * 31;

    int positions[3] = {7, 15, 23};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            /*
            Qual é a posição do subbloco que o threadblock atual processa?
            Aplicar o deslocamento necessário para encontrar a posição inicial do subbloco
            */

            int subblock_x = macroblock_x + positions[i];
            int subblock_y = macroblock_y + positions[j];

            /*
                Qual é a posição da amostra que a thread processa
            */    
            int global_x = subblock_x + threadIdx.x;
            int global_y = subblock_y + threadIdx.y;

            if (global_x >= X || global_y >= Y) return;

            /* CARREGAR COLABORATIVEMENTE NA SMEM AQUI! */

            /*
            ==========================================================================================
            A idéia é iterar sobre todas as vistas (óbviamente).
            A onda a ser utilizada na dimensão W dependerá da linha de vistas.
            Os elementos de d_buffer a serem pegos serão [:][z][global_y][global_x].
            O output resultante dependerá de [w_out][z][global_x][global_y], ou seja, a posição global
            do respectivo thread dependendo da iteração de vista.
            ==========================================================================================
            */

            for (int z = 0; z < ANGULAR_DIM; ++z) {
                int global_z = ANGULAR_OFFSET_Z + z;
                for (int w_out = 0; w_out < ANGULAR_DIM; ++w_out) {
                    int global_w_out = ANGULAR_OFFSET_W + w_out;

                    double sum = 0.0;
                    for (int w_in = 0; w_in < ANGULAR_DIM; ++w_in) {
                        int global_w_in = ANGULAR_OFFSET_W + w_in;
                        int input_idx = 1*buffer_strides[0] + 1*buffer_strides[1] + global_w_in*W_stride + global_z*Z_stride + global_y*Y_stride + global_x*X_stride;
                        int basis_idx = w_out * ANGULAR_DIM + w_in;

                        sum += d_buffer[input_idx] * BASIS7[basis_idx];
                    }
                    int output_idx = 1*buffer_strides[0] + 0*buffer_strides[1] + global_w_out*W_stride + global_z*Z_stride + global_y*Y_stride + global_x*X_stride;

                    d_buffer[output_idx] = sum * normalizer;
                }
            }
        }
    }
}

/*
=================================================
KERNEL 7x7x8x8 C/ SMEM
=================================================
*/

__global__ void dct4d_x_kernel_7x7x8x8_SMEM(double* d_buffer,
                             int W, int Z, int Y, int X)
{
    const double normalizer = 1.9685019685029528;
    const int block_size = 3136;

    const int ANGULAR_DIM = 7;
    const int SPATIAL_DIM = 8;

    const int ANGULAR_OFFSET_Z = 6;
    const int ANGULAR_OFFSET_W = 6;

    const int X_stride = 1;         
    const int Y_stride = X;         
    const int Z_stride = Y * X;     
    const int W_stride = Z * Y * X;

    const int relative_X_stride = 1;
    const int relative_Y_stride = SPATIAL_DIM;
    const int relative_Z_stride = SPATIAL_DIM*SPATIAL_DIM;
    const int relative_W_stride = ANGULAR_DIM*SPATIAL_DIM*SPATIAL_DIM;

    int macroblock_x = blockIdx.x * 31;
    int macroblock_y = blockIdx.y * 31;

    /*
        Declarar memória compartilhada 8x8x8x8

        for das 3 posições index i
        for da 3 posições index j

        carrega na memória compartilhada

        sincroniza 1 vez


    */

    __shared__ double d_buffer_smem[8][9];

    int positions[3] = {7, 15, 23};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            int subblock_x = macroblock_x + positions[i];
            int subblock_y = macroblock_y + positions[j];

            if (subblock_x >= X || subblock_y >= Y) return;

            int global_x = subblock_x + threadIdx.x;
            int global_y = subblock_y + threadIdx.y;

            bool in_bounds = (global_x < X && global_y < Y);

            for (int z = 0; z < ANGULAR_DIM; ++z) {
                int global_z = ANGULAR_OFFSET_Z + z;
                for (int w = 0; w < ANGULAR_DIM; ++w) {
                    int global_w = ANGULAR_OFFSET_W + w;

                    if (in_bounds) {
                        int input_idx = global_w * W_stride + global_z * Z_stride + global_y*Y_stride + global_x *X_stride;
                        d_buffer_smem[threadIdx.y][threadIdx.x] = d_buffer[input_idx];
                    }

                    __syncthreads();

                    if (in_bounds) {
                        double sum = 0.0;
                        for (int x_in_local = 0; x_in_local < SPATIAL_DIM; ++x_in_local) {
                            sum += d_buffer_smem[threadIdx.y][x_in_local] * BASIS8[threadIdx.x * SPATIAL_DIM + x_in_local];
                        }

                        int output_idx = global_w*W_stride + global_z*Z_stride + global_y*Y_stride + global_x*X_stride;
                        d_buffer[output_idx] = sum * normalizer;
                    }

                    __syncthreads();
                }
            }
        }
    }
}

__global__ void dct4d_y_kernel_7x7x8x8_SMEM(double* d_buffer,
                               int W, int Z, int Y, int X) 
{
    double normalizer = 1.9685019685029528;
    int ANGULAR_DIM = 7;
    int SPATIAL_DIM = 8;

    int X_stride = 1;
    int Y_stride = X;
    int Z_stride = Y * X;
    int W_stride = Y * X * Z;

    int macroblock_x = blockIdx.x * 31;
    int macroblock_y = blockIdx.y * 31;

    __shared__ double d_buffer_smem[8][9];

    int positions[3] = {7, 15, 23};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            int subblock_x = macroblock_x + positions[i];
            int subblock_y = macroblock_y + positions[j];

            if (subblock_x >= X || subblock_y >= Y) return;

            int global_x = subblock_x + threadIdx.x;
            int global_y = subblock_y + threadIdx.y;

            if (global_x >= X || global_y >= Y) return;

            int ANGULAR_OFFSET_Z = 6;
            int ANGULAR_OFFSET_W = 6;

            bool in_bounds = (global_x < X && global_y < Y);

            for (int z = 0; z < ANGULAR_DIM; ++z) {
                int global_z = ANGULAR_OFFSET_Z + z;
                for (int w = 0; w < ANGULAR_DIM; ++w) {
                    int global_w = ANGULAR_OFFSET_W + w;

                    // Load to smem
                    if (in_bounds) {
                        int input_idx = global_z*Z_stride + global_w*W_stride + global_y*Y_stride +global_x*X_stride;
                        d_buffer_smem[threadIdx.y][threadIdx.x] = d_buffer[input_idx];
                    }

                    __syncthreads();

                    if (in_bounds) {
                        double sum = 0.0;
                        for (int y_in_local = 0; y_in_local < SPATIAL_DIM; ++y_in_local) {
                            int basis_idx = threadIdx.y * SPATIAL_DIM + y_in_local;
                            sum += d_buffer_smem[y_in_local][threadIdx.x] * BASIS8[basis_idx];
                        }
                        int output_idx = global_w*W_stride + global_z*Z_stride + global_y*Y_stride + global_x*X_stride;

                        d_buffer[output_idx] = sum * normalizer;
                    }

                    __syncthreads();
                }
            }
        }
    }
}

__global__ void dct4d_z_kernel_7x7x8x8_SMEM(double* d_buffer,
    int W, int Z, int Y, int X) 
{   
    int SPATIAL_DIM = 8;
    int ANGULAR_DIM = 7;
    double normalizer = 1.3627702877384937;
    
    int X_stride = 1;
    int Y_stride = X;
    int Z_stride = Y * X;
    int W_stride = Y * X * Z;

    int macroblock_x = blockIdx.x * 31;
    int macroblock_y = blockIdx.y * 31;

    __shared__ double d_buffer_smem[8][8][8][9];

    int positions[3] = {7, 15, 23};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            int subblock_x = macroblock_x + positions[i];
            int subblock_y = macroblock_y + positions[j];

            if (subblock_x >= X || subblock_y >= Y) return;

            int global_x = subblock_x + threadIdx.x;
            int global_y = subblock_y + threadIdx.y;

            if (global_x >= X || global_y >= Y) return;

            int ANGULAR_OFFSET_Z = 6;
            int ANGULAR_OFFSET_W = 6;

            bool in_bounds = (global_x < X && global_y < Y);

            if (in_bounds) {
                for (int k = 0; k < ANGULAR_DIM; ++k) {
                    int global_w = ANGULAR_OFFSET_W + k;

                    for (int l = 0; l <  ANGULAR_DIM; ++l) {
                        int global_z = ANGULAR_OFFSET_Z + l;
                        int input_idx = global_w*W_stride + global_z*Z_stride + global_y*Y_stride + global_x*X_stride;
                        d_buffer_smem[k][l][threadIdx.y][threadIdx.x] = d_buffer[input_idx];
                    }
                }
            }

            __syncthreads();

            for (int w = 0; w < ANGULAR_DIM; ++w) {
                int global_w = ANGULAR_OFFSET_W + w;
                for (int z_out = 0; z_out < ANGULAR_DIM; ++z_out) {
                    int global_z = ANGULAR_OFFSET_Z + z_out;

                    if (in_bounds) {
                        double sum = 0.0;

                        for (int z_in = 0; z_in < ANGULAR_DIM; ++z_in) {
                            int global_z_in = ANGULAR_OFFSET_Z + z_in;

                            int input_idx = global_w*W_stride + global_z_in*Z_stride + global_y*Y_stride + global_x*X_stride;

                            int basis_idx = z_out * ANGULAR_DIM + z_in;
                            
                            sum += d_buffer_smem[w][z_in][threadIdx.y][threadIdx.x] * BASIS7[basis_idx];
                        }

                        int output_idx = global_w*W_stride + global_z*Z_stride + global_y*Y_stride + global_x*X_stride;

                        d_buffer[output_idx] = sum * normalizer;
                    }

                    // Quem garante que as outras threads do mesmo bloco terminaram seus coeficientes entre todas as vistas 
                    // para que assim possamos começar a carregar as amostras da próxima posição relativa?
                    // Provavelmente preciso de sincronização
                    __syncthreads();
                }
            }
        }
    }
}

__global__ void dct4d_w_kernel_7x7x8x8_SMEM(double* d_buffer,
    int W, int Z, int Y, int X) 
{
    const int SPATIAL_DIM = 8;
    const int ANGULAR_DIM = 7;
    const int ANGULAR_OFFSET_Z = 6;
    const int ANGULAR_OFFSET_W = 6;
    const double normalizer = 1.3627702877384937;

    const int X_stride = 1;
    const int Y_stride = X;
    const int Z_stride = Y * X;
    const int W_stride = Y * X * Z;    
    /*
        Qual é a posição do macrobloco que o threadblock atual processa?
        Utilizamos o espaçamento entre o início de cada macrobloco pra x e pra y
    */

    int macroblock_x = blockIdx.x * 31;
    int macroblock_y = blockIdx.y * 31;

    __shared__ double d_buffer_smem[8][8][8][9];

    int positions[3] = {7, 15, 23};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            /*
            Qual é a posição do subbloco que o threadblock atual processa?
            Aplicar o deslocamento necessário para encontrar a posição inicial do subbloco
            */

            int subblock_x = macroblock_x + positions[i];
            int subblock_y = macroblock_y + positions[j];

            /*
                Qual é a posição da amostra que a thread processa
            */    
            int global_x = subblock_x + threadIdx.x;
            int global_y = subblock_y + threadIdx.y;

            if (global_x >= X || global_y >= Y) return;

            /* CARREGAR COLABORATIVEMENTE NA SMEM AQUI! */

            /*
            ==========================================================================================
            A idéia é iterar sobre todas as vistas (óbviamente).
            A onda a ser utilizada na dimensão W dependerá da linha de vistas.
            Os elementos de d_buffer a serem pegos serão [:][z][global_y][global_x].
            O output resultante dependerá de [w_out][z][global_x][global_y], ou seja, a posição global
            do respectivo thread dependendo da iteração de vista.
            ==========================================================================================
            */
            bool in_bounds = (global_x < X && global_y < Y);

            if (in_bounds) {
                for (int k = 0; k < ANGULAR_DIM; ++k) {
                    int global_w = ANGULAR_OFFSET_W + k;
                    for (int l = 0; l < ANGULAR_DIM; ++l) {
                        int global_z = ANGULAR_OFFSET_Z + l;
                        
                        int input_idx = global_w*W_stride + global_z*Z_stride + global_y*Y_stride + global_x*X_stride;
                        d_buffer_smem[k][l][threadIdx.y][threadIdx.x] = d_buffer[input_idx];
                    }
                }
            }

            __syncthreads();

            for (int z = 0; z < ANGULAR_DIM; ++z) {
                int global_z = ANGULAR_OFFSET_Z + z;
                for (int w_out = 0; w_out < ANGULAR_DIM; ++w_out) {
                    int global_w = ANGULAR_OFFSET_W + w_out;

                    if (in_bounds) {
                        double sum = 0.0;
                        for (int w_in = 0; w_in < ANGULAR_DIM; ++w_in) {
                            int basis_idx = w_out * ANGULAR_DIM + w_in;

                            sum += d_buffer_smem[w_in][z][threadIdx.y][threadIdx.x] * BASIS7[basis_idx];
                        }

                        int output_idx = global_w*W_stride + global_z*Z_stride + global_y*Y_stride + global_x*X_stride;
                        d_buffer[output_idx] = sum * normalizer;
                    }

                    __syncthreads();
                }
            }
        }
    }
}


/*
======================================
HOST
======================================
*/



void apply_dct_gpu(double *data, bool smem,
    int U, int V, int S, int T) {
    double *d_buffer;

    gpuErrchk(cudaMalloc(&d_buffer, (U*V*S*T*SIZES*2) * sizeof(double)));

    // SIZES, PINGPONG, U, V, S, T
    int strides[6] = {2*U*V*S*T, U*V*S*T, V*S*T, S*T, T, 1};

    // memcpy em [1][0][0][0][0][0] e [0][0][0][0][0][0]

    // SIZE 13x13x16x16 em [0]

    gpuErrchk(cudaMemcpy(d_buffer, data, U*V*S*T*sizeof(double), cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_buffer + 1*strides[0], data, U*V*S*T*sizeof(double), cudaMemcpyHostToDevice));
    
    // 7x7x8x8 LAYOUT
    const int TILE_DIM = 8;
    const int MACROBLOCK = 31; 
    dim3 block_dims(TILE_DIM, TILE_DIM);
    int num_blocks_x = (T + MACROBLOCK - 1) / MACROBLOCK;
    int num_blocks_y = (S + MACROBLOCK - 1) / MACROBLOCK;
    dim3 grid_dims(num_blocks_x, num_blocks_y);

    dct4d_x_kernel_7x7x8x8<<<grid_dims, block_dims>>>(d_buffer, U, V, S, T);
    dct4d_y_kernel_7x7x8x8<<<grid_dims, block_dims>>>(d_buffer, U, V, S, T); 
    dct4d_z_kernel_7x7x8x8<<<grid_dims, block_dims>>>(d_buffer, U, V, S, T);
    dct4d_w_kernel_7x7x8x8<<<grid_dims, block_dims>>>(d_buffer, U, V, S, T);


    cudaMemcpy(data, d_buffer + 1*strides[1], U*V*S*T, cudaMemcpyDeviceToHost);

    // std::cout << "Kernel 7x7x8x8 calculated and transferred." << d_buffer[1*strides[0] + 1*strides[1]] <<"\n";

    cudaFree(d_buffer);
}