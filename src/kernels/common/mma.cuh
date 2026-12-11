#pragma once

#include "kernels/common/convert.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::kernels {

__device__ __forceinline__ uint32_t smem_addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
// Each lane owns rows g and g+8, columns 2*t and 2*t+1 (g = lane/4, t = lane%4).
__device__ __forceinline__ void mma_bf16_pairs(float (&d)[4], uint32_t a0, uint32_t a1,
                                               uint32_t b) {
    uint32_t lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    const uint32_t row_lane = lane & ~3u;
    const uint32_t col_lane = (lane & 3u) * 8;
#pragma unroll
    for (uint32_t pair = 0; pair < 4; ++pair) {
        const uint32_t top = __shfl_sync(0xFFFFFFFFu, a0, row_lane + pair);
        const uint32_t bot = __shfl_sync(0xFFFFFFFFu, a1, row_lane + pair);
        const uint32_t left = __shfl_sync(0xFFFFFFFFu, b, col_lane + pair);
        const uint32_t right = __shfl_sync(0xFFFFFFFFu, b, col_lane + 4 + pair);
        d[0] = fmaf(bf16_hi_to_f32(top), bf16_hi_to_f32(left),
                    fmaf(bf16_lo_to_f32(top), bf16_lo_to_f32(left), d[0]));
        d[1] = fmaf(bf16_hi_to_f32(top), bf16_hi_to_f32(right),
                    fmaf(bf16_lo_to_f32(top), bf16_lo_to_f32(right), d[1]));
        d[2] = fmaf(bf16_hi_to_f32(bot), bf16_hi_to_f32(left),
                    fmaf(bf16_lo_to_f32(bot), bf16_lo_to_f32(left), d[2]));
        d[3] = fmaf(bf16_hi_to_f32(bot), bf16_hi_to_f32(right),
                    fmaf(bf16_lo_to_f32(bot), bf16_lo_to_f32(right), d[3]));
    }
}

// K=8 retains the FP16 operand and FP32 accumulator layout of each K=16 half.
__device__ __forceinline__ void mma_m16n8k8_f16(float (&d)[4], uint32_t a0, uint32_t a1,
                                                uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b));
}

// Each M=8, K=16 quadrant uses the same lane mapping as its M=16, K=32 parent.
__device__ __forceinline__ void mma_m8n8k16_s8(int32_t& d0, int32_t& d1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d0), "+r"(d1) : "r"(a), "r"(b));
}
#endif

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_bf16_pairs(d, a[0], a[1], b0);
    mma_bf16_pairs(d, a[2], a[3], b1);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4],
                                                  const uint32_t (&b)[2]) {
    mma_m16n8k16_bf16(d, a, b[0], b[1]);
}

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_m16n8k8_f16(d, a[0], a[1], b0);
    mma_m16n8k8_f16(d, a[2], a[3], b1);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4],
                                                 const uint32_t (&b)[2]) {
    mma_m16n8k16_f16(d, a, b[0], b[1]);
}

__device__ __forceinline__ void mma_u4_f16(float (&d)[4], const uint4& a, uint32_t b0,
                                           uint32_t b1) {
    const uint32_t r[4] = {a.x, a.y, a.z, a.w};
    mma_m16n8k16_f16(d, r, b0, b1);
}

// d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a=4x4 s8, b=2x4 s8.
__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_m8n8k16_s8(d[0], d[1], a[0], b0);
    mma_m8n8k16_s8(d[2], d[3], a[1], b0);
    mma_m8n8k16_s8(d[0], d[1], a[2], b1);
    mma_m8n8k16_s8(d[2], d[3], a[3], b1);
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                const uint32_t (&b)[2]) {
    mma_m16n8k32_s8(d, a, b[0], b[1]);
}

// Lanes 0..15 supply row addresses for two 8x8 b16 matrices; every lane receives its MMA fragment pair.
__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* smem_ptr) {
    ldmatrix_x2(r, smem_addr(smem_ptr));
}

// Lanes 0..31 supply row addresses for four 8x8 b16 matrices (matrix = lane/8, row = lane%8).
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    ldmatrix_x4(r, smem_addr(smem_ptr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
    ldmatrix_x4_trans(r, smem_addr(smem_ptr));
}

// Transposes an 8x8 b16 register tile across warp lanes (MMA accumulator layout -> B operand layout).
__device__ __forceinline__ uint32_t movmatrix_x1(uint32_t x) {
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
template <typename Vec>
__device__ __forceinline__ void copy_to_shared(void* dst, const void* src, int src_bytes = sizeof(Vec)) {
    if (src_bytes == sizeof(Vec)) {
        *static_cast<Vec*>(dst) = *static_cast<const Vec*>(src);
        return;
    }
    auto* out = static_cast<uint8_t*>(dst);
    const auto* in = static_cast<const uint8_t*>(src);
#pragma unroll
    for (int i = 0; i < static_cast<int>(sizeof(Vec)); ++i) {
        out[i] = i < src_bytes ? in[i] : uint8_t{0};
    }
}
#endif

__device__ __forceinline__ void cp_async16(uint32_t smem_dst, const void* gmem_src, int src_bytes = 16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    copy_to_shared<uint4>(reinterpret_cast<void*>(__cvta_shared_to_generic(smem_dst)), gmem_src,
                          src_bytes);
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
#endif
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, int src_bytes = 16) {
    cp_async16(smem_addr(smem_dst), gmem_src, src_bytes);
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("" ::: "memory");
#else
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_ca16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    copy_to_shared<uint4>(smem_dst, gmem_src);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
                 : "memory");
#endif
}

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    copy_to_shared<uint32_t>(smem_dst, gmem_src);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
                 : "memory");
#endif
}

__device__ __forceinline__ void cp_async4_z(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *static_cast<uint32_t*>(smem_dst) = pred ? *static_cast<const uint32_t*>(gmem_src) : 0u;
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(pred ? 4 : 0)
                 : "memory");
#endif
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    copy_to_shared<uint2>(smem_dst, gmem_src);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
                 : "memory");
#endif
}

// Synchronous copies need a compiler fence here. Warp and CTA barriers remain at their consumers.
template <int k_groups>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("" ::: "memory");
#else
    asm volatile("cp.async.wait_group %0;" :: "n"(k_groups) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("" ::: "memory");
#else
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
}

// XOR with (row & 7) spreads 8 consecutive rows across distinct 16-byte SMEM banks for conflict-free ldmatrix.
template <int k_chunks>
__device__ __forceinline__ int swizzle_chunk(int row, int chunk) {
    return row * (k_chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

}  // namespace seppia::kernels
