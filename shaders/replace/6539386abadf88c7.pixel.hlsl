// 6539386abadf88c7, pixel: foliage G-Buffer + 3D voxel-bitfield AO pass (twin of 64ea0f3428db6a24).
#include "view_heap_layout.hlsli"
#define OFF_B_MV_JITTER  224u
#define OFF_B_EYE_ORIGIN 384u
#include "voxel_foliage_ps.hlsli"
