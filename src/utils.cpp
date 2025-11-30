#include "utils.h"
#include <chrono>
#include <filesystem>
#include <algorithm>
#include <iostream>

namespace fs = std::filesystem;

bool parse_cmd(int argc, char** argv, CmdOptions &opts){
    if(argc < 3){
        return false;
    }
    opts.input_dir = argv[1];
    opts.output_dir = argv[2];
    // optional: sigma and radius
    if(argc >= 4) opts.sigma = std::stof(argv[3]);
    if(argc >= 5) opts.radius = std::stoi(argv[4]);
    if(opts.radius < 1) opts.radius = 1;
    return true;
}

double now_seconds(){
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

std::vector<std::string> list_images_in_dir(const std::string &dir){
    std::vector<std::string> files;
    try {
        for(auto &p : fs::directory_iterator(dir)){
            if(!p.is_regular_file()) continue;
            std::string ext = p.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if(ext==".jpg" || ext==".jpeg" || ext==".png" || ext==".bmp" || ext==".tif" || ext==".tiff"){
                files.push_back(p.path().string());
            }
        }
    } catch(const std::exception &e) {
        std::cerr << "Error listing directory " << dir << ": " << e.what() << std::endl;
    }
    std::sort(files.begin(), files.end());
    return files;
}
