// The layer's use of D3D12 Memory Allocator (D3D12MemAlloc.h, D3D12MemAlloc.cpp: AMD's, v3.3.0, as
// released; LICENSE.txt, NOTICES.txt), as C functions for `larp_gpu::texheap`.
//
// A texture is placed in a piece of a heap of one of three pools of the allocator's: by what the heap
// may hold (textures that are targets, and those that are not: as the lowest heap tier wants them),
// and the textures placed on 4 KiB apart from the others (below).
// The pools have a fixed heap size. That is what keeps the allocator's own budget rule out: in its
// default pools, and in a pool that sizes its heaps itself, an allocation made while the process is
// over the system's budget gets a heap of its own before the heaps there are looked at
// (`CalcAllocationParams`, `AllocateMemory`), so their free space is never taken again and every
// texture is a heap. A pool with a fixed heap size has no such path. Whether a pool may make a heap
// is the caller's word (`grow`).
//
// A small texture is placed on 4 KiB where the host allows it (`on_4k`): at the default alignment
// every texture takes a multiple of 64 KiB, and most streamed textures are smaller than that. The
// allocator asks for it only on its own `CreateResource` path, which would own the texture; here
// the caller's `AllocateMemory` is given the sizes the device answers. These textures have heaps of
// their own: tens of thousands of pieces of a few KiB, taken and given back among pieces of
// megabytes, leave free space in which no large texture fits, and a heap is then made for one with
// hundreds of megabytes free (a drive as a Series S: 12 heaps made so with 600 to 870 MB free).
//
// The piece is the texture's private data, so it goes back to the allocator when the host destroys
// the texture, whoever held it last.
#include "D3D12MemAlloc.h"
#include <map>
#include <tuple>

// {5C2E8E1B-93F4-4B0C-A6D1-3E7F0B2A9C44}
static const GUID PIECE = { 0x5c2e8e1b, 0x93f4, 0x4b0c, { 0xa6, 0xd1, 0x3e, 0x7f, 0x0b, 0x2a, 0x9c, 0x44 } };

extern "C" { extern unsigned long larp_d3d12ma_ready_on; extern volatile LONG64 larp_d3d12ma_ready_bytes; extern void* larp_d3d12ma_wake; }

// LARP_TEX_PRERESERVE: new blocks take the heap made ahead (`larp_d3d12ma_ready`), and a pool that makes a block
// wakes the thread that makes the next heap (`larp_d3d12ma_wait`).
extern "C" void larp_d3d12ma_prereserve(unsigned long on) {
    if (on && !larp_d3d12ma_wake) larp_d3d12ma_wake = CreateEventW(NULL, FALSE, FALSE, NULL);
    larp_d3d12ma_ready_on = on && larp_d3d12ma_wake ? 1 : 0;
}

// Waits up to `ms` for a pool to make a block (an auto-reset event).
extern "C" void larp_d3d12ma_wait(unsigned long ms) {
    if (larp_d3d12ma_wake) WaitForSingleObject((HANDLE)larp_d3d12ma_wake, ms);
    else Sleep(ms);
}

struct Heaps {
    D3D12MA::Allocator* allocator;
    // [0] textures that are no targets, [1] targets, [2] textures placed on 4 KiB (no targets).
    D3D12MA::Pool* pools[3];
    UINT64 block;
};

static D3D12_HEAP_FLAGS holds(int target) {
    return target ? D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES : D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;
}

// The allocator and its pools of heaps of `block` bytes.
extern "C" HRESULT larp_d3d12ma_create(ID3D12Device* device, IDXGIAdapter* adapter, UINT64 block, Heaps** heaps) {
    *heaps = nullptr;
    D3D12MA::ALLOCATOR_DESC desc = {};
    desc.pDevice = device;
    desc.pAdapter = adapter;
    // A heap is not zeroed at its making: a piece holds what the texture before it held anyway.
    desc.Flags = D3D12MA::ALLOCATOR_FLAG_DEFAULT_POOLS_NOT_ZEROED;
    Heaps made = {};
    made.block = block;
    HRESULT hr = D3D12MA::CreateAllocator(&desc, &made.allocator);
    for (int i = 0; SUCCEEDED(hr) && i < 3; ++i) {
        D3D12MA::POOL_DESC pool = {};
        pool.HeapProperties.Type = D3D12_HEAP_TYPE_DEFAULT;
        pool.HeapFlags = holds(i == 1) | D3D12MA_RECOMMENDED_HEAP_FLAGS;
        pool.BlockSize = block;
        hr = made.allocator->CreatePool(&pool, &made.pools[i]);
    }
    if (FAILED(hr)) {
        for (D3D12MA::Pool* pool : made.pools)
            if (pool) pool->Release();
        if (made.allocator) made.allocator->Release();
        return hr;
    }
    *heaps = new Heaps(made);
    return S_OK;
}

// The most a texture takes at the default alignment for the small alignment to be asked for it.
// The host allows 4 KiB for a texture whose most detailed level is 64 KiB at most, and such a
// texture with all its levels takes under 128 KiB; the device says whether one asked is allowed.
static const UINT64 SMALL_MOST = 128 << 10;

// DirectX-Headers exposes the COM return buffer explicitly on Windows GNU.
static D3D12_RESOURCE_ALLOCATION_INFO allocation_info(ID3D12Device* device, const D3D12_RESOURCE_DESC* desc) {
#if defined(_MSC_VER) || !defined(_WIN32)
    return device->GetResourceAllocationInfo(0, 1, desc);
#else
    D3D12_RESOURCE_ALLOCATION_INFO info;
    return *device->GetResourceAllocationInfo(&info, 0, 1, desc);
#endif
}

// LARP_TEX_SIZE_ONCE: the device's size answer for a description does not change, so it is asked once per
// description (the placed textures repeat a few hundred shapes).
static unsigned long g_size_once = 0;
static SRWLOCK g_size_lock = SRWLOCK_INIT;
typedef std::tuple<UINT, UINT64, UINT64, UINT, UINT16, UINT16, UINT, UINT, UINT, UINT, UINT> AskKey;
static std::map<AskKey, D3D12_RESOURCE_ALLOCATION_INFO>& ask_cache() {
    static std::map<AskKey, D3D12_RESOURCE_ALLOCATION_INFO> m;
    return m;
}
static D3D12_RESOURCE_ALLOCATION_INFO size_ask(ID3D12Device* device, const D3D12_RESOURCE_DESC* d) {
    if (!g_size_once) return allocation_info(device, d);
    const AskKey key((UINT)d->Dimension, d->Alignment, d->Width, d->Height, d->DepthOrArraySize, d->MipLevels,
                     (UINT)d->Format, d->SampleDesc.Count, d->SampleDesc.Quality, (UINT)d->Layout, (UINT)d->Flags);
    AcquireSRWLockShared(&g_size_lock);
    auto it = ask_cache().find(key);
    const bool hit = it != ask_cache().end();
    const D3D12_RESOURCE_ALLOCATION_INFO found = hit ? it->second : D3D12_RESOURCE_ALLOCATION_INFO{};
    ReleaseSRWLockShared(&g_size_lock);
    if (hit) return found;
    const D3D12_RESOURCE_ALLOCATION_INFO info = allocation_info(device, d);
    if (info.SizeInBytes != UINT64_MAX) {
        AcquireSRWLockExclusive(&g_size_lock);
        if (ask_cache().size() < 8192) ask_cache().emplace(key, info);
        ReleaseSRWLockExclusive(&g_size_lock);
    }
    return info;
}
extern "C" void larp_d3d12ma_size_once(unsigned long on) { g_size_once = on; }

// What `desc` takes placed on 4 KiB, where that is allowed and is less than `whole` (what it takes
// at the default alignment): `desc` then names that alignment, as the placed texture's description
// must. Not for a target (the host allows those only the default) nor a texture of several samples.
// A host that cannot place on 4 KiB answers with the default alignment, with a size made larger so
// that it can align the texture itself (vkd3d-proton, where the driver wants more), or with no
// size: each leaves `desc` as it was.
static bool on_4k(ID3D12Device* device, D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_ALLOCATION_INFO* whole) {
    if (whole->SizeInBytes > SMALL_MOST || desc->Alignment != 0 || desc->SampleDesc.Count != 1 ||
        desc->Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN || desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ||
        (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)))
        return false;
    desc->Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
    const D3D12_RESOURCE_ALLOCATION_INFO on = size_ask(device, desc);
    if (on.SizeInBytes != UINT64_MAX && on.Alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT &&
        on.SizeInBytes < whole->SizeInBytes) {
        *whole = on;
        return true;
    }
    desc->Alignment = 0;
    return false;
}

// A texture of `desc` in `state`, placed in a piece of `info`'s size and alignment (what the device
// answered for `desc`) of a heap, of the pool of the textures on 4 KiB with `on_small`; `how` as
// `larp_d3d12ma_texture`'s, without the 4.
static HRESULT place(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* desc,
                     const D3D12_RESOURCE_ALLOCATION_INFO* info, bool on_small, D3D12_RESOURCE_STATES state, BOOL grow,
                     ID3D12Resource** texture, UINT32* how) {
    *texture = nullptr;
    *how = 0;
    const int target = (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
    D3D12MA::Allocation* piece = nullptr;
    HRESULT hr;
    if (info->SizeInBytes > heaps->block) {
        D3D12MA::ALLOCATION_DESC own = {};
        own.HeapType = D3D12_HEAP_TYPE_DEFAULT;
        own.ExtraHeapFlags = holds(target);
        own.Flags = D3D12MA::ALLOCATION_FLAG_COMMITTED;
        hr = heaps->allocator->AllocateMemory(&own, info, &piece);
        *how = 2;
    } else {
        D3D12MA::ALLOCATION_DESC in = {};
        in.CustomPool = heaps->pools[on_small ? 2 : target];
        in.Flags = grow ? D3D12MA::ALLOCATION_FLAG_NONE : D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE;
        hr = heaps->allocator->AllocateMemory(&in, info, &piece);
        if (FAILED(hr) && !grow) {
            in.Flags = D3D12MA::ALLOCATION_FLAG_NONE;
            hr = heaps->allocator->AllocateMemory(&in, info, &piece);
            *how = 1;
        }
    }
    if (FAILED(hr)) return hr;
    hr = device->CreatePlacedResource(piece->GetHeap(), piece->GetOffset(), desc, state, nullptr, IID_PPV_ARGS(texture));
    if (SUCCEEDED(hr)) hr = (*texture)->SetPrivateDataInterface(PIECE, piece);
    // The texture holds the piece now; where it does not, this gives the piece back.
    piece->Release();
    if (FAILED(hr) && *texture) {
        (*texture)->Release();
        *texture = nullptr;
    }
    return hr;
}

// A texture of `asked` in `state`, placed in a piece of a heap; `bytes` is the piece's size. With
// `grow` its pool may make a heap for it; without, it is placed in the heaps there are, and only
// where none has room is a heap made all the same (`how` 1: the texture is needed). A texture
// larger than a heap gets a heap of its own (`how` 2). `how` has 4 added for a texture placed on
// 4 KiB, and `saved` is what that took less than the default alignment would have. A texture the
// device said it places on 4 KiB and then does not is placed at the default alignment.
extern "C" HRESULT larp_d3d12ma_texture(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                                           D3D12_RESOURCE_STATES state, BOOL grow, ID3D12Resource** texture,
                                           UINT64* bytes, UINT32* how, UINT64* saved) {
    *texture = nullptr;
    *how = 0;
    *saved = 0;
    D3D12_RESOURCE_DESC desc = *asked;
    const D3D12_RESOURCE_ALLOCATION_INFO whole = size_ask(device, &desc);
    if (whole.SizeInBytes == UINT64_MAX) return E_INVALIDARG;
    D3D12_RESOURCE_ALLOCATION_INFO info = whole;
    if (on_4k(device, &desc, &info)) {
        *bytes = info.SizeInBytes;
        if (SUCCEEDED(place(heaps, device, &desc, &info, true, state, grow, texture, how))) {
            *how += 4;
            *saved = whole.SizeInBytes - info.SizeInBytes;
            return S_OK;
        }
        desc.Alignment = 0;
    }
    *bytes = whole.SizeInBytes;
    return place(heaps, device, &desc, &whole, false, state, grow, texture, how);
}

// The bytes of the allocator's heaps of the card's own memory, and those of them in pieces taken (the
// allocator's own counts; no pass over its heaps). The heaps made ahead (LARP_TEX_PRERESERVE) are counted in
// the first figure from the moment they are made, though the allocator counts a heap only once a block has
// taken it.
extern "C" void larp_d3d12ma_bytes(Heaps* heaps, UINT64* all, UINT64* taken) {
    D3D12MA::Budget own = {};
    heaps->allocator->GetBudget(&own, nullptr);
    const LONG64 ahead = larp_d3d12ma_ready_bytes;
    *all = own.Stats.BlockBytes + (ahead > 0 ? (UINT64)ahead : 0);
    *taken = own.Stats.AllocationBytes;
}

// The pools' heaps: their count and bytes (a pass over them, for a line said now and then). What
// `larp_d3d12ma_bytes` counts beyond these bytes is in heaps of one texture and in the heaps made ahead.
extern "C" void larp_d3d12ma_blocks(Heaps* heaps, UINT64* count, UINT64* bytes) {
    *count = 0;
    *bytes = 0;
    for (D3D12MA::Pool* pool : heaps->pools) {
        D3D12MA::Statistics s = {};
        pool->GetStatistics(&s);
        *count += s.BlockCount;
        *bytes += s.BlockBytes;
    }
}

// A heap of pool `which` made ahead, off the thread that places textures; the pool's next new block takes it
// (see `BlockVector::MakeReady`). 0: nothing made (the pool has made no block yet, or none since its heap was
// let go for being idle, one is there already, or the heap could not be made), 1: a heap was made. Takes no
// lock of the pool.
extern "C" UINT32 larp_d3d12ma_ready(Heaps* heaps, int which) {
    return heaps->pools[which]->LarpMakeReady();
}

// Lets go of the heap made ahead of pool `which` if it has been there `idle_ms` or more (0: whatever its age:
// for a card over its target). 1: let go.
extern "C" UINT32 larp_d3d12ma_unready(Heaps* heaps, int which, UINT64 idle_ms) {
    return heaps->pools[which]->LarpDropReady(idle_ms);
}
