#ifndef LIGHT_FIELD_LOADER_HPP
#define LIGHT_FIELD_LOADER_HPP

#define BLOCK_SIZE 8

#include <filesystem>
#include <vector>
#include <string>
#include <fstream>
#include <ranges>
#include <algorithm>
#include <iostream>

class LightFieldLoader {
public:
    LightFieldLoader();
    ~LightFieldLoader() = default;
    
    int getHeight() const;
    int getWidth() const;
    int getAngularRows() const;
    int getAngularCols() const;

    void calculateDct4D(std::string& LFName, bool smem);
    void exportToCsv();

    std::vector<double> flattenedLf;

private:
    int U = 13, V = 13;
    int H = 434, W = 625;
    void getFlattenedLightFieldFromFile(std::string& csvFolder);
};

#endif