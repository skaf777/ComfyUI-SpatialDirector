"""CUDA kernels for batched triangle ray intersections (float64)."""

RAY_SOURCE = r"""
#define RAY_INF __longlong_as_double(0x7ff0000000000000ULL)

extern "C" __global__
void intersect_triangle_jobs(
    const double* origins,
    const double* directions,
    const double* vertices0,
    const double* edge1,
    const double* edge2,
    const int* job_ray,
    const int* job_start,
    const int* job_count,
    double* output
)
{
    const int job = blockIdx.x;
    const int tid = threadIdx.x;

    const int ray = job_ray[job];

    const double* o = origins + 3 * ray;
    const double* d = directions + 3 * ray;

    const int start = job_start[job];
    const int count = job_count[job];

    double best = RAY_INF;

    for (int i = tid; i < count; i += blockDim.x)
    {
        const int tri = start + i;

        const double* v0 = vertices0 + tri * 3;
        const double* e1 = edge1 + tri * 3;
        const double* e2 = edge2 + tri * 3;

        const double hx = d[1] * e2[2] - d[2] * e2[1];
        const double hy = d[2] * e2[0] - d[0] * e2[2];
        const double hz = d[0] * e2[1] - d[1] * e2[0];

        const double det = e1[0] * hx + e1[1] * hy + e1[2] * hz;

        if (det <= 1e-10)
            continue;

        const double inv = 1.0 / det;

        const double sx = o[0] - v0[0];
        const double sy = o[1] - v0[1];
        const double sz = o[2] - v0[2];

        const double u = inv * (sx * hx + sy * hy + sz * hz);

        if (u < -1e-7)
            continue;

        const double qx = sy * e1[2] - sz * e1[1];
        const double qy = sz * e1[0] - sx * e1[2];
        const double qz = sx * e1[1] - sy * e1[0];

        const double v = inv * (qx * d[0] + qy * d[1] + qz * d[2]);

        if (v < -1e-7 || u + v > 1.0 + 1e-7)
            continue;

        const double distance = inv * (e2[0] * qx + e2[1] * qy + e2[2] * qz);

        if (distance >= 0.0 && distance < best)
            best = distance;
    }

    extern __shared__ double shared[];

    shared[tid] = best;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            shared[tid] = fmin(shared[tid], shared[tid + stride]);
        __syncthreads();
    }

    if (tid == 0)
        output[job] = shared[0];
}
"""
