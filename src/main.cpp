#include "LightFieldLoader.hpp"
#include <iostream>
#include <time.h>

int main(int argc, char *argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: ./<executable> <LightFieldName> <SharedMemory\n"
                  << "Available LFs: Danger, Bikes, Fountain, Stone_Pillars_Outside\n"
                  << "Those are part of Lenslet dataset, the dimensions are 13x13x434x625\n" 
                  << "The supported block sizes are 7x7x8x8, 7x7x8x8 with SMEM, and 13x13x16x16\n"
                  << "When sharedMemory is 1, the kernels of a block size that have implementations for SMEM will be called\n"
                  << std::endl;
        return 1;
    }

    std::string LFSelected(argv[1]);
    bool usesSMEM = (*argv[2] == '1');
    LightFieldLoader lf;

    std::cout << "LF name: "  << LFSelected << "\n";
    std::cout << "LF dims: " << lf.getAngularRows() << "x" << lf.getAngularCols() << "x" << lf.getHeight() << "x" << lf.getWidth() << "\n";

    lf.calculateDct4D(LFSelected, usesSMEM);
    std::cout << "Calculated DCT" << std::endl;

    lf.exportToCsv();
    std::cout << "Exported to CSV" << std::endl;

    return 0;
}