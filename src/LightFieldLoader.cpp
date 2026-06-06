#include "LightFieldLoader.hpp"
#include "dct_kernel.hpp"


#define SYNTH_SAMPLE 45841250
#define SIZES 2

namespace fs = std::filesystem;

LightFieldLoader::LightFieldLoader() {}

void LightFieldLoader::getFlattenedLightFieldFromFile(std::string& imageDir) {
    std::ifstream infile(imageDir);
    std::cout << "Opening file: " << imageDir << "\n";
    if (!infile.is_open()) {
        std::cerr << "Could not open LF file: " << imageDir << std::endl;
    }
    std::string line;

    std::getline(infile, line);

    this->flattenedLf.assign(SYNTH_SAMPLE, 0.0f);
    size_t offset = 0;
    
    while (std::getline(infile, line)) {
        std::stringstream ss(line);
        std::string token;
        for (int i = 0; i < 4; ++i) {
            std::getline(ss, token, ',');
        }
        std::getline(ss, token, ',');
        double value = std::stod(token);
        flattenedLf[offset++] = value;

    }

    std::cout << "Finished loading LF with size: " << flattenedLf.size() << std::endl;

    infile.close();
}

void LightFieldLoader::calculateDct4D(std::string& LFName, bool smem) {
    std::string synth_folder = "../../" + LFName + "/global_lightfield_coordinates.csv";
    getFlattenedLightFieldFromFile(synth_folder);

    for (auto& sample : flattenedLf) {
        sample -= 512;
    }

    std::cout << "Starting DCT calculation on GPU with the dimensions U: " << U << ", V: " << V << ", H: " << H << ", W: " << W << std::endl;

    apply_dct_gpu(flattenedLf.data(), smem, U, V, H, W);
}

void LightFieldLoader::exportToCsv() {
    std::cout << "About to export to csv!\n";

    std::ofstream outfile("gpu_coefficients_output.csv");
    outfile << std::setprecision(std::numeric_limits<double>::max_digits10);
    
    if (!outfile.is_open()) {
        std::cerr << "It was not possible to open the file into ofstream\n";
    }

    outfile << "i,j,k,l,value\n";

    for (int i = 0; i < U; ++i) {
        for (int j = 0; j < V; ++j) {
            for (int k = 0; k < H; ++k) {
                for (int l = 0; l < W; ++l) {
                    int ind = i * V * H * W + j * H * W + k * W + l;
                    outfile << i << ","
                           << j << ","
                           << k << ","
                           << l << ","
                           << flattenedLf[ind] << "\n";
                }
            }
        }
    }

    outfile.close();
}


int LightFieldLoader::getHeight() const { return H; }
int LightFieldLoader::getWidth() const { return W; }
int LightFieldLoader::getAngularRows() const { return U; }
int LightFieldLoader::getAngularCols() const { return V; }