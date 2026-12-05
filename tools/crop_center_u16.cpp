#include <array>
#include <cstdint>

extern "C" int crop_center_u16(
    const uint16_t* raw, const float* depth, const float* meters,
    int pitch, int row0, int row1, int col0, int col1,
    float fx, float fy, float cx, float cy, float band, float* center) {
    // Integer bins give the same order statistics as the monotone
    // depth conversion. Leave millimeter-to-meter rounding to the lookup.
    std::array<uint32_t, 65536> bins{};
    int count = 0;
    uint16_t min_depth = 65535;
    uint16_t max_depth = 0;
    for (int r = row0; r < row1; ++r) {
        for (int c = col0; c < col1; ++c) {
            const uint16_t z = raw[r * pitch + c];
            if (z == 0) continue;
            ++bins[z];
            ++count;
            if (z < min_depth) min_depth = z;
            if (z > max_depth) max_depth = z;
        }
    }
    if (count < 10) return 0;
    const int lo = (count - 1) / 2;
    const int hi = count / 2;
    uint16_t left = 0;
    uint16_t right = 0;
    int walked = 0;
    for (int bin = min_depth; bin <= max_depth; ++bin) {
        walked += bins[bin];
        if (walked > lo && left == 0) left = static_cast<uint16_t>(bin);
        if (walked > hi) {
            right = static_cast<uint16_t>(bin);
            break;
        }
    }
    const float median = (meters[left] + meters[right]) * 0.5f;
    auto accumulate = [&](bool use_band) {
        float sx = 0.0f;
        float sy = 0.0f;
        float sz = 0.0f;
        int used = 0;
        for (int r = row0; r < row1; ++r) {
            const float y = static_cast<float>(r) - cy;
            for (int c = col0; c < col1; ++c) {
                const float z = depth ? depth[r * pitch + c] : meters[raw[r * pitch + c]];
                const float delta = z - median;
                if (!(z > 0.0f) || (use_band && !(-band < delta && delta < band))) continue;
                const float x = static_cast<float>(c) - cx;
                sx += x * z / fx;
                sy += y * z / fy;
                sz += z;
                ++used;
            }
        }
        if (used > 0) {
            center[0] = sx / static_cast<float>(used);
            center[1] = sy / static_cast<float>(used);
            center[2] = sz / static_cast<float>(used);
        }
        return used;
    };
    if (accumulate(true) < 5) accumulate(false);
    return 1;
}

// Arrays are contiguous and validated by the Python caller. Accumulation order
// inside each crop is the same for every thread count.
extern "C" void crop_centers_from_raw(
    const uint16_t* raw, int pitch, const float* meters, const int32_t* boxes,
    const float* camera, const float* bands, int crops, int workers,
    float* centers, uint8_t* found) {
    #ifdef _OPENMP
    #pragma omp parallel for num_threads(workers) if (workers > 1 && crops >= workers) schedule(static)
    #endif
    for (int i = 0; i < crops; ++i) {
        const int32_t* box = boxes + i * 4;
        const float* intr = camera + i * 4;
        found[i] = static_cast<uint8_t>(crop_center_u16(
            raw, nullptr, meters, pitch, box[0], box[1], box[2], box[3],
            intr[0], intr[2], intr[1], intr[3], bands[i], centers + 3 * i));
    }
}
