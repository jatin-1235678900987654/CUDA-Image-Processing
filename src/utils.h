#ifndef UTILS_H
#define UTILS_H

#include <string>
#include <vector>

struct CmdOptions {
    std::string input_dir;
    std::string output_dir;
    float sigma = 1.0f;
    int radius = 3;
};

bool parse_cmd(int argc, char** argv, CmdOptions &opts);

// helpers
double now_seconds();
std::vector<std::string> list_images_in_dir(const std::string &dir);

#endif // UTILS_H
