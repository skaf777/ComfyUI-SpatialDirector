CUDA_SOURCE = r'''
extern "C" __global__ void rasterize_tiled(
    const float* triangles, const int* bounds, const int* offsets, const int* indices,
    const float* initial_depth, float* output_depth, int* winner, int width, int height) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= width || y >= height) return;
    int pixel = y * width + x, tile = blockIdx.y * gridDim.x + blockIdx.x;
    float best = initial_depth[pixel]; int found = -1;
    for (int i = offsets[tile]; i < offsets[tile + 1]; ++i) {
        int tri = indices[i]; const int* b = bounds + tri * 4;
        if (x < b[0] || x > b[1] || y < b[2] || y > b[3]) continue;
        const float* t = triangles + tri * 10;
        float b0 = ((t[3]-x)*(t[7]-y)-(t[6]-x)*(t[4]-y))/t[9];
        float b1 = ((t[6]-x)*(t[1]-y)-(t[0]-x)*(t[7]-y))/t[9];
        float b2 = 1.0f-b0-b1;
        if (b0 < -1e-6f || b1 < -1e-6f || b2 < -1e-6f) continue;
        float z = b0*t[2] + b1*t[5] + b2*t[8];
        if (z > best) {best = z; found = tri;}
    }
    output_depth[pixel] = best; winner[pixel] = found;
}
'''
