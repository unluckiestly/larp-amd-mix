// b1317a69b11072be, compute: 256-bucket 8-bit MSB radix histogram + exclusive prefix sum + scatter.
//
// Console program contract (from the 123-instruction RDNA2 SP3 listing, wave=32, [256, 1, 1]):
//   - Element indexing (0x1c, 0x58, 0x64, 0xa4): `idx0 = (group << 8) + tid` where `group =
//     SV_GroupID.x + ud[2].z` (base group). `count = bufCount[ud[1].z]` (table 0 +0x40). Each
//     thread strides by +256 across `[idx0, count)`.
//   - Single-group ownership & output layout (0xbc, 0x1e8, 0x250, 0x264): all histogram counts and
//     exclusive bucket base offsets live strictly inside this thread group's LDS (`hist[0..255]`,
//     no inter-group global prefix offsets). Therefore valid dispatches run a single workgroup
//     owning `[0, count)` (and any trailing group with `(group << 8) >= count` has zero elements
//     and performs zero writes to `bufOut`, matching the uniform early return below).
//   - Non-aliasing & synchronization contract: `bufIn` (table 0 +0x00, typed SRV `Buffer<float4>`)
//     and `bufOut` (table 0 +0x20, typed UAV `RWBuffer<float4>`) are distinct non-aliasing views.
//     All reads from `bufIn` and `bufCount` are read-only, and every store to `bufOut` occurs
//     strictly after the final LDS barrier (0x1f4 -> 0x264). Thus the console's 5 `s_barrier`
//     instructions order thread-group shared memory (TGSM) alone.
//
// Improvements over the translated DXIL:
//   1. Replaces the translator's 5 conservative device-scoped barriers
//      (`AllMemoryBarrierWithGroupSync`, DXIL barrier mode=11) with 4 TGSM-only
//      `GroupMemoryBarrierWithGroupSync` barriers (mode=9).
//   2. Hoists `bufIn` and `bufOut` descriptor-heap handles once outside both histogram and scatter
//      loops (the translation reloaded table_lists + createHandleFromHeap 3x per element).
//   3. Replaces the console's wave-32 DPP/permlanex16 scan + serial 7-iteration thread-0 sum with
//      a 100% wave-size-independent 16x16 two-level TGSM exclusive prefix sum (zero `Wave*` ops,
//      zero `SV_GroupIndex` wave-mapping assumptions) and removes the artificial 4096 loop cap.
//   4. Uniform early return when `(group << 8u) >= count` (0 barriers, 0 TGSM traffic).
//   5. Preserves `MAX_ELEMENT` (134,217,727) clamping and uses `view_heap_layout.hlsli` (NULL_SLOT)
//      for 1M and 2M descriptor-heap builds.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3]; // ud[1].y = table 0 (dw5), ud[1].z = count_idx (dw6), ud[2].z = base_group (dw10)
};

ByteAddressBuffer table_lists : register(t252, space1);

static const uint MAX_ELEMENT = 134217727u;

groupshared uint hist[256];
groupshared uint block_sum[16];

uint table_slot(uint table_base, uint byte_off)
{
    return min(table_lists.Load(((table_base + byte_off) >> 5u) << 2u), NULL_SLOT);
}

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint table0    = ud[1].y;
    uint count_idx = ud[1].z;
    uint group     = gid.x + ud[2].z;
    uint idx0      = (group << 8u) + tid;

    // Hoist count load; uniform early-exit if this group has no elements in [0, count).
    RWBuffer<float4> bufCount = ResourceDescriptorHeap[table_slot(table0, 64u)];
    uint count = asuint(bufCount[min(count_idx, MAX_ELEMENT)].x);
    if ((group << 8u) >= count)
        return;

    // Hoist input & output buffer handles once outside both inner loops.
    Buffer<float4>   bufIn  = ResourceDescriptorHeap[table_slot(table0, 0u)];
    RWBuffer<float4> bufOut = ResourceDescriptorHeap[table_slot(table0, 32u)];

    // Step 1: Clear 256-bucket TGSM histogram.
    hist[tid] = 0u;
    GroupMemoryBarrierWithGroupSync(); // Barrier #1 (TGSM)

    // Step 2: Build 8-bit MSB histogram across strided elements.
    for (uint i = idx0; i < count; i += 256u)
    {
        uint val = asuint(bufIn[min(i, MAX_ELEMENT)].x);
        InterlockedAdd(hist[val >> 24u], 1u);
    }
    GroupMemoryBarrierWithGroupSync(); // Barrier #2 (TGSM)

    // Step 3: Wave-independent 16x16 two-level TGSM exclusive prefix sum.
    if (tid < 16u)
    {
        uint base = tid << 4u;
        uint sum  = 0u;
        [unroll]
        for (uint j = 0u; j < 16u; ++j)
        {
            uint c = hist[base + j];
            hist[base + j] = sum;
            sum += c;
        }
        block_sum[tid] = sum;
    }
    GroupMemoryBarrierWithGroupSync(); // Barrier #3 (TGSM)

    uint blk = tid >> 4u;
    uint blk_prefix = 0u;
    [loop]
    for (uint b = 0u; b < blk; ++b)
        blk_prefix += block_sum[b];
    hist[tid] += blk_prefix;
    GroupMemoryBarrierWithGroupSync(); // Barrier #4 (TGSM)

    // Step 4: Scatter elements into sorted 8-bit MSB buckets.
    for (uint i = idx0; i < count; i += 256u)
    {
        float vf = bufIn[min(i, MAX_ELEMENT)].x;
        uint key = asuint(vf) >> 24u;
        uint pos;
        InterlockedAdd(hist[key], 1u, pos);
        bufOut[min(pos, MAX_ELEMENT)] = float4(vf, vf, vf, vf);
    }
}
