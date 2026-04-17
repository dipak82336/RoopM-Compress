#include "compressor.h"
#include <iostream>
#include <string>

static void usage(const char* prog) {
    std::cerr
        << "FastCompressor v" << int(VERSION_MAJOR)
        << "." << int(VERSION_MINOR) << "\n"
        << "Streaming chunk-based: handles ANY file size\n\n"
        << "Usage:\n"
        << "  " << prog << " -c <input> <output>   Compress\n"
        << "  " << prog << " -d <input> <output>   Decompress\n";
}

int main(int argc, char* argv[]) {
    if (argc != 4) { usage(argv[0]); return 1; }

    std::string mode = argv[1];
    std::string in   = argv[2];
    std::string out  = argv[3];

    try {
        if (mode == "-c") {
            std::cerr << "=== COMPRESSING: " << in
                      << " -> " << out << " ===\n";

            // Use streaming file API (no RAM limitation)
            compress_file(in, out);

            // Report sizes
            std::ifstream fi(in,  std::ios::binary|std::ios::ate);
            std::ifstream fo(out, std::ios::binary|std::ios::ate);
            uint64_t isz = fi.is_open() ? uint64_t(fi.tellg()) : 0;
            uint64_t osz = fo.is_open() ? uint64_t(fo.tellg()) : 0;

            std::cerr << "=== DONE ===\n"
                      << "  Original:   " << isz << " bytes\n"
                      << "  Compressed: " << osz << " bytes\n";
            if (isz > 0) {
                double r = 100.0*double(osz)/double(isz);
                std::cerr << "  Ratio:      " << r << "%\n"
                          << "  Savings:    " << (100.0-r) << "%\n";
            }

        } else if (mode == "-d") {
            std::cerr << "=== DECOMPRESSING: " << in
                      << " -> " << out << " ===\n";

            decompress_file(in, out);

            std::ifstream fi(in,  std::ios::binary|std::ios::ate);
            std::ifstream fo(out, std::ios::binary|std::ios::ate);
            uint64_t isz = fi.is_open() ? uint64_t(fi.tellg()) : 0;
            uint64_t osz = fo.is_open() ? uint64_t(fo.tellg()) : 0;

            std::cerr << "=== DONE ===\n"
                      << "  Compressed:   " << isz << " bytes\n"
                      << "  Decompressed: " << osz << " bytes\n"
                      << "  Integrity: CRC32 VERIFIED\n";

        } else {
            std::cerr << "[ERROR] Unknown mode: " << mode << "\n";
            usage(argv[0]); return 1;
        }

    } catch (const std::exception& e) {
        std::cerr << "\n[FATAL] " << e.what() << "\n";
        return 2;
    } catch (...) {
        std::cerr << "\n[FATAL] Unknown exception\n";
        return 3;
    }
    return 0;
}