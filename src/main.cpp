#include "LightFieldLoader.hpp"
#include <iostream>
#include <time.h>

int main(int argc, char *argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: ./<executable> <LightFieldName>\n"
                  << "Available LFs: Danger, Bikes, Fountain, Stone_Pillars_Outside\n"
                  << "Those are part of Lenslet dataset, the standard dimensions are 13x13x434x625" << std::endl;
        return 1;
    }

    std::string LFSelected(argv[1]);
    LightFieldLoader lf;

    std::cout << "LF name: "  << LFSelected << "\n";
    std::cout << "LF dims: " << lf.getAngularRows() << "x" << lf.getAngularCols() << "x" << lf.getHeight() << "x" << lf.getWidth() << "\n";

    lf.calculateDct4D(LFSelected);
    std::cout << "Calculated DCT" << std::endl;

    lf.exportToCsv();
    std::cout << "Exported to CSV" << std::endl;

    return 0;
}