// Parameterized foliage/vegetation G-Buffer + 3D Voxel-Bitfield AO pixel shader template.
// Instantiated by twin shaders that differ only in two Table-B descriptor offsets:
//   - 64ea0f3428db6a24: OFF_B_MV_JITTER = 192u (0x0c0), OFF_B_EYE_ORIGIN = 320u (0x140)
//   - 6539386abadf88c7: OFF_B_MV_JITTER = 224u (0x0e0), OFF_B_EYE_ORIGIN = 384u (0x180)
//
// Optimizations over the translated DXIL while preserving 0-ULP numeric and quad-derivative fidelity:
//   1. Two-phase 3x3x3 voxel bitfield AO filter:
//      - Phase 1 fetches the 3x3x3 occupancy bits into a scalar 27-bit mask (`uint occ_mask`,
//        zero `alloca`), iterating `(iz, iy)` rows so 3 consecutive X bits share one 32-bit
//        dword 93.75% of the time (9.29 interior loads on 64^3 grids / ~9.56 uniform theoretical
//        vs 27, ~2.8-2.9x load reduction), with full 6-face boundary handling
//        (`0 <= cpos.x < dimX`, `cpos.x == dimX`, `cpos.x == -1`).
//      - Phase 2 accumulates `occ` and `total_w` in the exact console `(dx, dy, dz)` loop order
//        and floating-point FMA sequence for 0-ULP bit-exact AO weights and sums.
//   2. Outer 3D volume search coalesces 22 scalar raw loads + wrap guards into vectorized Load4/Load3
//      reads (matching the console's `s_buffer_load_dwordx16+x4`) and eliminates redundant
//      `WaveReadLaneFirst` + `IsHelperLane` boilerplate on uniform scalar cell sizes.
//   3. Deduplicates the two identical grazing-angle Fresnel alpha-cutout branches into a single
//      uniform-guarded path while keeping exact `QuadReadLaneAt(0/1/2)` quad-swizzle derivatives
//      (identical to RDNA2 `ds_swizzle_b32` 32768/32853/32938 across all 4 quad lanes and GPU
//      vendors) and exact double-`rsqrt` normal normalization; Specular AA likewise preserves exact
//      `QuadReadLaneAt(0/1/2)` differences and component accumulation order.
//   4. Eliminates WQM liveness scaffolding and redundant `mul_legacy` selects on provably finite
//      values while retaining `mul_legacy` on every `log2`/`rcp`/`rsqrt`/fade edge case.
//   5. Uses `view_heap_layout.hlsli` (`NULL_SLOT` / `TITLE_LIMIT` / `HEAP_VIEW_SLOT`) for both
//      1M and 2M descriptor-heap builds.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[4]; // ud[2].x=tableA(dw8), ud[2].y=tableB(dw9), ud[2].z=tableC(dw10), ud[3].z=texIdxOff(dw14)
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

static const uint MAX_BYTE     = 2147483584u;
static const uint MAX_BIAS_IDX = 2097151u;

struct RawView
{
    uint slot;
    uint shift;
};

RawView open_raw(uint table_base, uint table_byte_off)
{
    uint word = t_tables.Load(((table_base + table_byte_off) >> 5u) << 2u);
    bool in_heap = (word >> 31u) != 0u;
    RawView v;
    v.slot  = in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT);
    v.shift = in_heap ? (word << 4u) : t_shifts.Load(min(word, MAX_BIAS_IDX) << 2u);
    return v;
}

RawView open_cbv(uint table_base, uint table_byte_off)
{
    uint word = t_tables.Load(((table_base + table_byte_off) >> 5u) << 2u);
    bool in_heap = (word >> 31u) != 0u;
    RawView v;
    v.slot  = in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT);
    v.shift = in_heap ? (word << 4u) : 0u;
    return v;
}

uint raw_addr(uint shift, uint off)
{
    uint a = off + shift;
    if (a < shift) a = off;
    return min(a, MAX_BYTE);
}

uint  raw_load1(ByteAddressBuffer b, uint shift, uint off) { return b.Load(raw_addr(shift, off)); }
uint2 raw_load2(ByteAddressBuffer b, uint shift, uint off) { return b.Load2(raw_addr(shift, off)); }
uint3 raw_load3(ByteAddressBuffer b, uint shift, uint off) { return b.Load3(raw_addr(shift, off)); }
uint4 raw_load4(ByteAddressBuffer b, uint shift, uint off) { return b.Load4(raw_addr(shift, off)); }

float mul_legacy(float a, float b)
{
    return (min(abs(a), abs(b)) == 0.0f) ? 0.0f : (a * b);
}

// Exact match to RDNA2 ds_swizzle_b32 quad broadcasts:
//   offset:32768 -> lane 0, offset:32853 -> lane 1, offset:32938 -> lane 2.
void quad_dxy(float v, out float dx, out float dy)
{
    float v0 = QuadReadLaneAt(v, 0u);
    dx = QuadReadLaneAt(v, 1u) - v0;
    dy = QuadReadLaneAt(v, 2u) - v0;
}

struct PSInput
{
    float4 pos         : SV_Position;     // reg 0 .xyzw
    float4 tc0         : TEXCOORD0;       // reg 1 .xyzw (.xy = UV)
    float3 tc1         : TEXCOORD1;       // reg 2 .xyz  (vertex normal)
    float  col3        : COLOR3;          // reg 2 .w    (vertex AO)
    float3 tc11        : TEXCOORD11;      // reg 3 .xyz  (view-space pos for grazing fade)
    float3 tc2         : TEXCOORD2;       // reg 4 .xyz  (tangent)
    float3 tc3         : TEXCOORD3;       // reg 5 .xyz  (bitangent)
    float3 tc4         : TEXCOORD4;       // reg 6 .xyz  (world/rel pos for voxel AO & view dir)
    nointerpolation uint tc5 : TEXCOORD5; // reg 7 .x    (unused; keeps ISG1 reg 7 layout exact)
    bool   isFrontFace : SV_IsFrontFace;  // reg 7 .y
    float4 col1        : COLOR1;          // reg 8 .xyzw (tint RGB + mask)
    float4 tc6         : TEXCOORD6;       // reg 9 .xyzw (prev clip .xy, .w)
};

struct PSOutput
{
    float4 mrt0 : SV_Target0; // albedo.rgb, smoothness
    float4 mrt1 : SV_Target1; // oct_normal.xy, inv_ao, inv_ao
    float2 mrt2 : SV_Target2; // motion.xy
};

PSOutput main(PSInput input)
{
    uint tableA = ud[2].x;
    uint tableB = ud[2].y;
    uint tableC = ud[2].z;
    uint idxOff = ud[3].z;

    // A +0xac0 (2752 B): bindless texture index array + global 3D voxel bitfield pool
    RawView v_aac0 = open_raw(tableA, 2752u);
    ByteAddressBuffer b_aac0 = ResourceDescriptorHeap[v_aac0.slot];
    uint3 tex_words = raw_load3(b_aac0, v_aac0.shift, idxOff);

    float2 uv = input.tc0.xy;
    Texture2D<float4> tex_albedo = ResourceDescriptorHeap[min(tex_words.x & 0x07ffffffu, TITLE_LIMIT)];
    SamplerState smp82 = SamplerDescriptorHeap[82];
    float4 albedo = tex_albedo.Sample(smp82, uv);

    // Table C +0 (CBV): grazing-angle alpha thresholds (+0x9c, +0xa0, +0xa4)
    RawView v_c0 = open_cbv(tableC, 0u);
    ByteAddressBuffer b_c0 = ResourceDescriptorHeap[v_c0.slot];
    float2 c_a0a4 = asfloat(b_c0.Load2(min(v_c0.shift + 160u, MAX_BYTE))); // s10=+0xa0, s11=+0xa4
    float  c_9c   = asfloat(b_c0.Load(min(v_c0.shift + 156u, MAX_BYTE)));  // s0/s2=+0x9c

    // Kill #1: grazing-angle Fresnel alpha cutout (deduplicated from two identical uniform branches;
    // preserves exact lane0/lane1/lane2 quad differences, cross-product order, and double rsqrt).
    if (c_a0a4.x != 0.0f || c_9c != 0.0f)
    {
        float dpx_x, dpy_x, dpx_y, dpy_y, dpx_z, dpy_z;
        quad_dxy(input.tc11.x, dpx_x, dpy_x);
        quad_dxy(input.tc11.y, dpx_y, dpy_y);
        quad_dxy(input.tc11.z, dpx_z, dpy_z);

        float cy = mad(dpx_z, dpy_x, -(dpx_x * dpy_z));
        float cx = mad(dpx_y, dpy_z, -(dpx_z * dpy_y));
        float cz = mad(dpx_x, dpy_y, -(dpx_y * dpy_x));

        float n_inv1 = rsqrt(mad(cz, cz, mad(cx, cx, cy * cy)));
        float v_inv  = rsqrt(mad(input.tc11.z, input.tc11.z, mad(input.tc11.x, input.tc11.x, input.tc11.y * input.tc11.y)));

        cy = mul_legacy(cy, n_inv1);
        cx = mul_legacy(cx, n_inv1);
        cz = mul_legacy(n_inv1, cz);

        float vy = mul_legacy(input.tc11.y, v_inv);
        float vx = mul_legacy(input.tc11.x, v_inv);
        float vz = mul_legacy(input.tc11.z, v_inv);

        float n_inv2 = rsqrt(mad(cz, cz, mad(cx, cx, cy * cy)));
        cy = mul_legacy(n_inv2, cy);
        cx = mul_legacy(n_inv2, cx);
        cz = mul_legacy(n_inv2, cz);

        float dot_nv    = mad(-vz, cz, mad(-vx, cx, -mul_legacy(vy, cy)));
        float fres_pow  = exp2(mul_legacy(c_a0a4.x, log2(abs(dot_nv))));
        precise float inv_fres  = 1.0f - fres_pow;
        precise float fres_bias = c_9c + inv_fres;
        float thresh    = min(c_a0a4.y, fres_bias);
        if (thresh > saturate(albedo.w))
            discard;
    }

    // Object -> volume list lookup: B +0x60[+0x14] -> A +0xb20[obj*48+36] & 0xffff -> A +0x320[id*76]
    RawView v_b60 = open_raw(tableB, 96u);
    ByteAddressBuffer b_b60 = ResourceDescriptorHeap[v_b60.slot];
    uint obj_idx = raw_load1(b_b60, v_b60.shift, 20u);

    RawView v_ab20 = open_raw(tableA, 2848u);
    ByteAddressBuffer b_ab20 = ResourceDescriptorHeap[v_ab20.slot];
    uint vol_list_id  = raw_load1(b_ab20, v_ab20.shift, obj_idx * 48u + 36u) & 0xffffu;
    uint vol_list_off = vol_list_id * 76u;

    RawView v_a320 = open_raw(tableA, 800u);
    ByteAddressBuffer b_a320 = ResourceDescriptorHeap[v_a320.slot];
    uint vol_list_flags = raw_load1(b_a320, v_a320.shift, vol_list_off + 72u);

    RawView v_a120 = open_raw(tableA, 288u);
    ByteAddressBuffer b_a120 = ResourceDescriptorHeap[v_a120.slot];
    uint voxel_ao_cfg = raw_load1(b_a120, v_a120.shift, 40u);

    // 3D Voxel-Bitfield AO evaluation
    float voxel_ao = 1.0f;
    if (((voxel_ao_cfg & 1u) != 0u) && ((vol_list_flags & 16u) == 0u))
    {
        RawView v_beye = open_cbv(tableB, OFF_B_EYE_ORIGIN);
        ByteAddressBuffer b_beye = ResourceDescriptorHeap[v_beye.slot];
        float3 eye_origin = asfloat(b_beye.Load3(min(v_beye.shift + 192u, MAX_BYTE)));
        float3 rel_pos = input.tc4 - eye_origin;

        uint vol_count = raw_load1(b_a320, v_a320.shift, vol_list_off);
        if (vol_count > 0u)
        {
            RawView v_a8e0 = open_raw(tableA, 2272u);
            ByteAddressBuffer b_a8e0 = ResourceDescriptorHeap[v_a8e0.slot];
            float max_dist = max(asfloat(raw_load1(b_a120, v_a120.shift, 32u)), 0.0f);

            bool   found = false;
            float  hit_sdf = 0.0f;
            float3 hit_gpos = 0.0f;
            uint3  hit_dims = 0u;
            uint   hit_bit_base = 0u;

            for (uint vi = 0u; vi < vol_count; ++vi)
            {
                uint vol_id = raw_load1(b_a320, v_a320.shift, vol_list_off + 4u + (vi << 2u));
                uint vbase  = vol_id * 84u;

                // Coalesced loads of 84-byte volume descriptor (4x Load4 + 1x Load3 + 1x Load)
                uint   bit_base = raw_load1(b_a8e0, v_a8e0.shift, vbase);
                float4 r0 = asfloat(raw_load4(b_a8e0, v_a8e0.shift, vbase + 4u));  // col0.xyz, orig.x
                float4 r1 = asfloat(raw_load4(b_a8e0, v_a8e0.shift, vbase + 20u)); // col1.xyz, orig.y
                float4 r2 = asfloat(raw_load4(b_a8e0, v_a8e0.shift, vbase + 36u)); // col2.xyz, orig.z
                uint4  r3 = raw_load4(b_a8e0, v_a8e0.shift, vbase + 52u);          // packed_dims, aabb_min.xyz
                float3 aabb_max = asfloat(raw_load3(b_a8e0, v_a8e0.shift, vbase + 68u));

                uint3  dims     = uint3(r3.x & 1023u, (r3.x >> 10u) & 1023u, (r3.x >> 20u) & 1023u);
                float3 fdims    = float3(dims);
                float3 aabb_min = asfloat(r3.yzw);
                float3 span     = aabb_max - aabb_min;
                float3 cell     = float3(
                    mul_legacy(span.x, rcp(fdims.x)),
                    mul_legacy(span.y, rcp(fdims.y)),
                    mul_legacy(span.z, rcp(fdims.z)));

                float3 dp = rel_pos - float3(r0.w, r1.w, r2.w);
                float3 local_p = float3(
                    mad(r2.x, dp.z, mad(r1.x, dp.y, r0.x * dp.x)),
                    mad(r2.y, dp.z, mad(r1.y, dp.y, r0.y * dp.x)),
                    mad(r2.z, dp.z, mad(r1.z, dp.y, r0.z * dp.x)));

                float3 delta = local_p - aabb_min;
                float3 gpos  = float3(
                    mul_legacy(delta.x, rcp(cell.x)),
                    mul_legacy(delta.y, rcp(cell.y)),
                    mul_legacy(delta.z, rcp(cell.z)));

                bool inside = all(gpos >= 0.0f) && all(gpos < fdims);
                float sdf;
                if (inside)
                {
                    float3 edge_d = float3(
                        mul_legacy(cell.x, min(fdims.x - gpos.x, gpos.x)),
                        mul_legacy(cell.y, min(fdims.y - gpos.y, gpos.y)),
                        mul_legacy(cell.z, min(fdims.z - gpos.z, gpos.z)));
                    sdf = -min(edge_d.x, min(edge_d.y, edge_d.z));
                }
                else
                {
                    float3 clamped = clamp(gpos, 0.0f, fdims);
                    float3 diff    = gpos - clamped;
                    float3 out_d   = float3(
                        mul_legacy(cell.x, diff.x),
                        mul_legacy(cell.y, diff.y),
                        mul_legacy(cell.z, diff.z));
                    sdf = sqrt(mad(out_d.z, out_d.z, mad(out_d.y, out_d.y, out_d.x * out_d.x)));
                }

                if (bit_base != 0xffffffffu && sdf <= max_dist)
                {
                    found = true;
                    hit_sdf = sdf;
                    hit_gpos = gpos;
                    hit_dims = dims;
                    hit_bit_base = bit_base;
                    break;
                }
            }

            // 3x3x3 Voxel Bitfield Filter: executes when inside/on matched volume (hit_sdf <= 0).
            if (found && hit_sdf <= 0.0f)
            {
                float gamma = asfloat(raw_load1(b_a120, v_a120.shift, 12u));
                int3  cpos  = int3(floor(hit_gpos));
                uint  dimX  = hit_dims.x;
                uint  dimY  = hit_dims.y;
                uint  dimZ  = hit_dims.z;

                // Phase 1: Cache all 27 occupancy bits into scalar `occ_mask` (bit = ix*9 + iy*3 + iz).
                // Iterating (iz, iy) rows reuses `word_c` across 3 adjacent X voxels 93.75% of the time.
                uint occ_mask = 0u;
                [loop]
                for (uint iz = 0u; iz < 3u; ++iz)
                {
                    int vz = cpos.z + (int)iz - 1;
                    if ((uint)vz >= dimZ)
                        continue;
                    uint z_row = (uint)vz * dimY;

                    [loop]
                    for (uint iy = 0u; iy < 3u; ++iy)
                    {
                        int vy = cpos.y + (int)iy - 1;
                        if ((uint)vy >= dimY)
                            continue;

                        uint row_bit_base = (z_row + (uint)vy) * dimX;
                        uint yz_bit = iy * 3u + iz;

                        if ((uint)cpos.x < dimX)
                        {
                            uint bit_c    = row_bit_base + (uint)cpos.x;
                            uint lane_bit = bit_c & 31u;
                            uint word_off = ((bit_c >> 3u) & 0x1ffffffcu) + hit_bit_base;
                            uint word_c   = raw_load1(b_aac0, v_aac0.shift, word_off);

                            // ix = 1 (dx = 0)
                            if ((word_c & (1u << lane_bit)) != 0u)
                                occ_mask |= (1u << (9u + yz_bit));

                            // ix = 0 (dx = -1)
                            if (cpos.x > 0)
                            {
                                bool hit_prev;
                                if (lane_bit != 0u)
                                {
                                    hit_prev = (word_c & (1u << (lane_bit - 1u))) != 0u;
                                }
                                else
                                {
                                    uint prev_bit = bit_c - 1u;
                                    uint prev_off = ((prev_bit >> 3u) & 0x1ffffffcu) + hit_bit_base;
                                    hit_prev = (raw_load1(b_aac0, v_aac0.shift, prev_off) & 0x80000000u) != 0u;
                                }
                                if (hit_prev)
                                    occ_mask |= (1u << yz_bit);
                            }

                            // ix = 2 (dx = +1)
                            if ((uint)(cpos.x + 1) < dimX)
                            {
                                bool hit_next;
                                if (lane_bit != 31u)
                                {
                                    hit_next = (word_c & (1u << (lane_bit + 1u))) != 0u;
                                }
                                else
                                {
                                    uint next_bit = bit_c + 1u;
                                    uint next_off = ((next_bit >> 3u) & 0x1ffffffcu) + hit_bit_base;
                                    hit_next = (raw_load1(b_aac0, v_aac0.shift, next_off) & 1u) != 0u;
                                }
                                if (hit_next)
                                    occ_mask |= (1u << (18u + yz_bit));
                            }
                        }
                        else if (cpos.x == (int)dimX && dimX > 0u)
                        {
                            // Upper X-face boundary (gpos.x == dimX, sdf == 0): only ix = 0 (vx = dimX - 1) is valid.
                            uint prev_bit = row_bit_base + (dimX - 1u);
                            uint prev_off = ((prev_bit >> 3u) & 0x1ffffffcu) + hit_bit_base;
                            if ((raw_load1(b_aac0, v_aac0.shift, prev_off) & (1u << (prev_bit & 31u))) != 0u)
                                occ_mask |= (1u << yz_bit);
                        }
                        else if (cpos.x == -1 && dimX > 0u)
                        {
                            // Degenerate lower X-face boundary (sdf == 0 with cpos.x == -1): only ix = 2 (vx = 0) is valid.
                            uint next_bit = row_bit_base;
                            uint next_off = ((next_bit >> 3u) & 0x1ffffffcu) + hit_bit_base;
                            if ((raw_load1(b_aac0, v_aac0.shift, next_off) & (1u << (next_bit & 31u))) != 0u)
                                occ_mask |= (1u << (18u + yz_bit));
                        }
                    }
                }

                // Phase 2: Accumulate occ and total_w in exact console (dx, dy, dz) loop order (0-ULP).
                float3 off = 0.5f - hit_gpos;
                float occ = 0.0f;
                float total_w = 0.0f;
                uint  mask_bit = 1u;

                [loop]
                for (int dx = -1; dx <= 1; ++dx)
                {
                    float fx  = float(cpos.x + dx) + off.x;
                    float fx2 = fx * fx;

                    [loop]
                    for (int dy = -1; dy <= 1; ++dy)
                    {
                        float fy   = float(cpos.y + dy) + off.y;
                        float fxy2 = mad(fy, fy, fx2);

                        [loop]
                        for (int dz = -1; dz <= 1; ++dz)
                        {
                            float fz = float(cpos.z + dz) + off.z;
                            float d2 = mad(fz, fz, fxy2);
                            float t  = saturate(asfloat(0xbf2aaaabu) * (sqrt(d2) + asfloat(0xbfc00000u)));
                            float w  = exp2(mul_legacy(gamma, log2(t)));
                            if ((occ_mask & mask_bit) != 0u)
                                occ += w;
                            total_w += w;
                            mask_bit <<= 1u;
                        }
                    }
                }

                voxel_ao = mad(-occ, rcp(total_w), 1.0f);
            }
        }
    }

    // Normal & ORM sampling (SamplerDescriptorHeap[75] = 0x4b0/16, [67] = 0x430/16)
    Texture2D<float4> tex_orm    = ResourceDescriptorHeap[min(tex_words.y & 0x07ffffffu, TITLE_LIMIT)];
    Texture2D<float4> tex_normal = ResourceDescriptorHeap[min(tex_words.z & 0x07ffffffu, TITLE_LIMIT)];
    SamplerState smp75 = SamplerDescriptorHeap[75];
    SamplerState smp67 = SamplerDescriptorHeap[67];

    float2 norm_rg = tex_normal.Sample(smp75, uv).xy;
    float4 orm     = tex_orm.Sample(smp67, uv); // uses .x, .y, .w (dmask:0xb)

    float2 c_20 = asfloat(b_c0.Load2(min(v_c0.shift + 32u, MAX_BYTE)));  // s16=+0x20, s17=+0x24
    float3 c_84 = asfloat(b_c0.Load3(min(v_c0.shift + 132u, MAX_BYTE))); // s0=+0x84, s1=+0x88, s2=+0x8c

    float nx = mad(norm_rg.x, 2.0f, -1.0f);
    float ny = mad(norm_rg.y, 2.0f, -1.0f);
    float nz = sqrt(max(asfloat(0x38d1b717u), mad(-nx, nx, mad(-ny, ny, 1.0f))));
    if (c_84.x != 1.0f)
    {
        nx *= c_84.x;
        ny *= c_84.x;
    }

    float face_sign = input.isFrontFace ? 1.0f : -1.0f;
    float wn_y = mad(nx, input.tc2.y, mad(ny, input.tc3.y, (face_sign * input.tc1.y) * nz));
    float wn_x = mad(nx, input.tc2.x, mad(ny, input.tc3.x, (face_sign * input.tc1.x) * nz));
    float wn_z = mad(nx, input.tc2.z, mad(ny, input.tc3.z, (face_sign * input.tc1.z) * nz));
    float wn_inv = rsqrt(mad(wn_z, wn_z, mad(wn_x, wn_x, wn_y * wn_y)));
    float n_y = mul_legacy(wn_y, wn_inv);
    float n_x = mul_legacy(wn_x, wn_inv);
    float n_z = mul_legacy(wn_z, wn_inv);

    // Specular AA via exact quad-swizzle lane0/lane1/lane2 differences (0 derivative diff)
    float dny_x, dny_y, dnx_x, dnx_y, dnz_x, dnz_y;
    quad_dxy(n_y, dny_x, dny_y);
    quad_dxy(n_x, dnx_x, dnx_y);
    quad_dxy(n_z, dnz_x, dnz_y);
    float sum_y = mad(dnz_y, dnz_y, mad(dnx_y, dnx_y, dny_y * dny_y));
    float sum_x = mad(dnz_x, dnz_x, mad(dnx_x, dnx_x, dny_x * dny_x));
    float var_n = sum_y + sum_x;

    RawView v_a6e0 = open_raw(tableA, 1760u);
    ByteAddressBuffer b_a6e0 = ResourceDescriptorHeap[v_a6e0.slot];
    float spec_aa_scale = asfloat(raw_load1(b_a6e0, v_a6e0.shift, 1568u)) + 1.0f;
    float spec_aa = sqrt(min(asfloat(0x3e3851ecu), (0.15915494f * var_n) * spec_aa_scale));

    // Grazing Fresnel^10 roughness modulation
    float vd_inv  = rsqrt(mad(input.tc4.z, input.tc4.z, mad(input.tc4.x, input.tc4.x, input.tc4.y * input.tc4.y)));
    float vd_y    = mul_legacy(input.tc4.y, vd_inv);
    float vd_x    = mul_legacy(input.tc4.x, vd_inv);
    float vd_z    = mul_legacy(input.tc4.z, vd_inv);
    float ndotv_s = mad(-n_z, vd_z, mad(n_x, -vd_x, -mul_legacy(n_y, vd_y)));
    float fres    = saturate(1.0f - ndotv_s);
    float f2      = fres * fres;
    float f4      = f2 * f2;
    float f8      = f4 * f4;
    float f10     = f8 * f2;
    float rough   = mad(f10, mad(c_84.y + 1.0f, orm.y, -orm.y), orm.y);
    float smoothness = 1.0f - saturate(rough + spec_aa);

    // Motion vector
    RawView v_bmv = open_raw(tableB, OFF_B_MV_JITTER);
    ByteAddressBuffer b_bmv = ResourceDescriptorHeap[v_bmv.slot];
    float2 mv_j  = asfloat(raw_load2(b_bmv, v_bmv.shift, 68u));
    float  inv_w = rcp(input.tc6.w);
    float  mv_x  = mad(mv_j.x, 0.5f, mad(input.tc6.x, inv_w, -input.pos.x));
    float  mv_y  = mad(mv_j.y, 0.5f, mad(input.tc6.y, inv_w, -input.pos.y));

    // Distance fade & Voxel AO IGN dither Kill #2
    int   seed_i  = int(10.0f * uv.y);
    float ao_prod = mul_legacy(voxel_ao, input.col3);
    float alpha_r = c_84.z * albedo.w;

    if ((vol_list_flags & 2u) == 0u)
    {
        uint c_98 = b_c0.Load(min(v_c0.shift + 152u, MAX_BYTE));
        if (c_98 != 0u)
        {
            float2 df    = asfloat(raw_load2(b_a6e0, v_a6e0.shift, 1512u));
            float  df_t  = saturate(mul_legacy(df.y, input.pos.w - df.x));
            float  df_t2 = df_t * df_t;
            ao_prod      = mul_legacy(df_t, ao_prod);
            float  df_t3 = df_t2 * df_t;
            seed_i       = int(mul_legacy(df_t3, float(seed_i)));
            mv_x         = mul_legacy(df_t3, mv_x);
            mv_y         = mul_legacy(df_t3, mv_y);
        }
    }

    uint  frame_idx = raw_load1(b_a6e0, v_a6e0.shift, 1520u);
    uint  ign_idx   = (frame_idx + (((uint)seed_i << 4u) | 9u)) & 63u;
    float f_seed    = float(ign_idx);
    float ign_x     = mad(asfloat(0x40b2d2d8u), f_seed, input.pos.x);
    float ign_y     = mad(asfloat(0x40b2d2d8u), f_seed, input.pos.y);
    float ign       = frac(asfloat(0x4253ee82u) * frac(mad(asfloat(0x3d897143u), ign_x, asfloat(0x3bbf4590u) * ign_y)));

    RawView v_a640 = open_raw(tableA, 1600u);
    ByteAddressBuffer b_a640 = ResourceDescriptorHeap[v_a640.slot];
    float ao_str = asfloat(raw_load1(b_a640, v_a640.shift, 608u)); // +0x260
    float a_mul  = asfloat(raw_load1(b_a640, v_a640.shift, 620u)); // +0x26c

    RawView v_b20 = open_raw(tableB, 32u);
    ByteAddressBuffer b_b20 = ResourceDescriptorHeap[v_b20.slot];
    uint inv_flag = raw_load1(b_b20, v_b20.shift, 32u);

    float inv_ao = 1.0f - ao_prod;
    float ao_fac = (inv_flag != 0u) ? mul_legacy(ao_str, inv_ao) : mad(-ao_str, inv_ao, 1.0f);
    if (ign > mul_legacy(saturate(mul_legacy(alpha_r, a_mul)), ao_fac))
        discard;

    // Albedo luminance-scaled tinting (computed only for surviving pixels)
    float luma   = mad(asfloat(0x3d93a92au), albedo.b, mad(asfloat(0x3e59999au), albedo.r, asfloat(0x3f372474u) * albedo.g));
    float luma_s = c_20.y * luma;
    float tint_w = c_20.x * (orm.w * input.col1.w);
    float out_r  = mad(mad(luma_s, input.col1.r, -albedo.r), tint_w, albedo.r);
    float out_g  = mad(mad(luma_s, input.col1.g, -albedo.g), tint_w, albedo.g);
    float out_b  = mad(mad(luma_s, input.col1.b, -albedo.b), tint_w, albedo.b);

    // Octahedral normal encode
    float inv_l1 = rcp((abs(n_y) + abs(n_x)) + abs(n_z));
    float pn_x   = mul_legacy(n_x, inv_l1);
    float pn_y   = mul_legacy(n_y, inv_l1);
    float n_fold = saturate(mul_legacy(n_z, -inv_l1));
    float enc_x  = mad(mad(n_x, inv_l1, (pn_x >= 0.0f ? n_fold : -n_fold)), 0.5f, 0.5f);
    float enc_y  = mad(mad(n_y, inv_l1, (pn_y >= 0.0f ? n_fold : -n_fold)), 0.5f, 0.5f);

    float inv_orm_ao = 1.0f - orm.x;
    PSOutput o;
    o.mrt0 = float4(out_r, out_g, out_b, smoothness);
    o.mrt1 = float4(enc_x, enc_y, inv_orm_ao, inv_orm_ao);
    o.mrt2 = float2(mv_x, mv_y);
    return o;
}
