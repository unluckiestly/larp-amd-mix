//! Buffer shader resource views by byte offset.
//!
//! `ID3D12Device::CreateShaderResourceView` places a buffer view by element
//! and, on Microsoft's runtime, takes none that ends past the buffer's
//! first 4 GiB: it removes the device (DXGI_ERROR_INVALID_CALL), with or
//! without the debug layer, for raw, typed and structured views alike
//! (measured on D3D12Core 10.0.26100.9278 and on the Agility SDK's
//! 1.620.2; a raw view ending at byte
//! 0xFFFFFFC0 is taken, one ending at 0xFFFFFFF0 is not; unordered access
//! views are not held to it; vkd3d-proton takes any). A view inside a
//! host copy longer than 4 GiB needs a byte offset; the buffers of pieces
//! (`crate::pieces`) are far shorter.
//!
//! `ID3D12Device15::TryCreateShaderResourceView` with
//! `D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET` places the view by a 64-bit
//! byte offset and size (Microsoft's `D3D12RevisedCreateViews.md`), is
//! taken anywhere in the buffer, and answers a view it refuses with an
//! error in place of the removal. It needs the Agility SDK's runtime
//! (`apps/larp` names it to the loader) and a driver that reports
//! `D3D12_OPTIONS22.CreateByteOffsetViewsSupported`. Where the device has
//! it every buffer view is made that way; where it has not (vkd3d-proton),
//! by element as before.
//!
//! `LARP_BYTE_VIEWS=0` makes every buffer view by element, as on a device
//! without them, so a device removal that goes with this path can be told
//! from one that does not (a view ending past 4 GiB is then made null, as on
//! any device without byte offset views; see [`srv`]).

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// `ID3D12Device15`.
const DEVICE15: GUID = GUID::from_u128(0x76cff76f_1e9b_4450_8cdc_34f1af788e5b);
/// `D3D12_FEATURE_D3D12_OPTIONS22`.
const OPTIONS22: D3D12_FEATURE = D3D12_FEATURE(65);
/// `D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET`.
const BYTE_OFFSET: D3D12_SRV_DIMENSION = D3D12_SRV_DIMENSION(12);
/// The last byte a view by element may end at on Microsoft's runtime (measured: a raw view
/// ending at 0xFFFFFFC0 is taken, one ending at 0xFFFFFFF0 is not; see the module notes).
const LIMIT: u64 = 0xFFFF_FFC0;

/// `D3D12_SHADER_RESOURCE_VIEW_DESC` with its `D3D12_BUFFER_SRV_BYTE_OFFSET`.
#[repr(C)]
struct Desc {
    format: DXGI_FORMAT,
    dimension: D3D12_SRV_DIMENSION,
    mapping: u32,
    offset: u64,
    size: u64,
    stride: u32,
    flags: D3D12_BUFFER_SRV_FLAGS,
}
const _: () = assert!(size_of::<Desc>() == size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>());

type TryCreate =
    unsafe extern "system" fn(*mut c_void, *mut c_void, *const Desc, D3D12_CPU_DESCRIPTOR_HANDLE) -> HRESULT;

/// The device as `ID3D12Device15`, with its `TryCreateShaderResourceView`.
struct ByOffset {
    device: IUnknown,
    create: TryCreate,
}
// SAFETY: a D3D12 device is free-threaded.
unsafe impl Send for ByOffset {}
// SAFETY: as above.
unsafe impl Sync for ByOffset {}

/// Asked of the host device once, and said.
fn by_offset(device: &ID3D12Device) -> Option<&'static ByOffset> {
    static BY_OFFSET: OnceLock<Option<ByOffset>> = OnceLock::new();
    BY_OFFSET
        .get_or_init(|| {
            if std::env::var("LARP_BYTE_VIEWS").is_ok_and(|v| matches!(v.trim(), "0" | "off")) {
                tracing::info!(
                    "buffer views by byte offset: off (LARP_BYTE_VIEWS=0), every buffer view is made by element"
                );
                return None;
            }
            // `D3D12_FEATURE_DATA_D3D12_OPTIONS22`: BOOL ShaderExecutionReorderingActuallyReorders,
            // BOOL CreateByteOffsetViewsSupported, UINT Max1DDispatchSize, UINT Max1DDispatchMeshSize.
            let mut options = [0i32; 4];
            // SAFETY: writes `options` of the given size.
            let asked =
                unsafe { device.CheckFeatureSupport(OPTIONS22, options.as_mut_ptr().cast(), size_of_val(&options) as u32) };
            let supported = asked.is_ok() && options[1] != 0;
            let mut raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: a live device; `raw` takes a reference of its own.
            let device15 = unsafe { device.query(&DEVICE15, &mut raw) }
                .ok()
                .ok()
                .filter(|()| !raw.is_null())
                // SAFETY: the reference `query` gave.
                .map(|()| unsafe { IUnknown::from_raw(raw) });
            tracing::info!(
                device15 = device15.is_some(),
                asked = ?asked.as_ref().err(),
                supported,
                "buffer views by byte offset (ID3D12Device15, D3D12_OPTIONS22): without them a view ending past a \
                 buffer's first 4 GiB is refused by Microsoft's runtime, which removes the device"
            );
            let device = device15.filter(|_| supported)?;
            // `ID3D12Device15` adds RegisterTrimNotificationCallback,
            // UnregisterTrimNotificationCallback and then
            // TryCreateShaderResourceView to `ID3D12Device14`'s methods.
            let index = size_of::<ID3D12Device14_Vtbl>() / size_of::<usize>() + 2;
            // SAFETY: a COM object's first word is its table of methods,
            // which for this interface has more than `index` entries.
            let create = unsafe { *(*device.as_raw().cast::<*const TryCreate>()).add(index) };
            Some(ByOffset { device, create })
        })
        .as_ref()
}

/// Byte offset just past the last element of a buffer view, saturating on overflow.
fn element_view_end(first: u64, count: u32, element: u64) -> u64 {
    first
        .saturating_add(u64::from(count))
        .saturating_mul(element)
}

/// A sanitized null buffer SRV description (`FirstElement = 0`, `NumElements = 1`,
/// `ViewDimension = D3D12_SRV_DIMENSION_BUFFER`) preserving `Format`,
/// `Shader4ComponentMapping`, `StructureByteStride`, and `Flags` (matching `descriptor/host.rs`).
fn null_buffer_srv_desc(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    // SAFETY: the caller's view is a buffer's.
    let view = unsafe { desc.Anonymous.Buffer };
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: desc.Format,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: desc.Shader4ComponentMapping,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: 1,
                StructureByteStride: view.StructureByteStride,
                Flags: view.Flags,
            },
        },
    }
}

/// Builds a byte-offset buffer SRV description, returning `None` if `FirstElement * element`,
/// `NumElements * element`, or `offset + size` overflows `u64`.
fn byte_offset_desc(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC, element: u64) -> Option<Desc> {
    // SAFETY: the caller's view is a buffer's.
    let view = unsafe { desc.Anonymous.Buffer };
    let offset = view.FirstElement.checked_mul(element)?;
    let size = u64::from(view.NumElements).checked_mul(element)?;
    offset.checked_add(size)?;
    Some(Desc {
        format: desc.Format,
        dimension: BYTE_OFFSET,
        mapping: desc.Shader4ComponentMapping,
        offset,
        size,
        stride: view.StructureByteStride,
        flags: view.Flags,
    })
}

/// The buffer view `desc` (dimension BUFFER) of `buffer` into the slot `at`:
/// by byte offset where the device has it, else by element. `element` is the
/// bytes of one of its elements (4 for a raw view, the stride of a
/// structured one, the format's size of a typed one). A view the runtime
/// refuses by byte offset leaves the slot as it was, said once.
pub(crate) fn srv(
    device: &ID3D12Device,
    buffer: &ID3D12Resource,
    desc: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    element: u64,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let Some(by_offset) = by_offset(device).filter(|_| element > 0) else {
        // By element (a device without byte offset views, AMD RDNA 2 among them): a view that
        // ends past the buffer's first 4 GiB is one Microsoft's runtime does not take (see the
        // module notes); on such a device it removed the device or left a view that faulted.
        // It is made a null view instead, said once. Not under Wine: vkd3d-proton takes a view
        // by element anywhere in the buffer (module notes), so it is made as before there.
        // (From iceboerg00/larp-amd 05e41403.)
        // SAFETY: the caller's view is a buffer's.
        let view = unsafe { desc.Anonymous.Buffer };
        let end = element_view_end(view.FirstElement, view.NumElements, element);
        if element > 0 && end > LIMIT && !crate::host::on_wine() {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    end = format_args!("{end:#x}"),
                    first = view.FirstElement,
                    count = view.NumElements,
                    element,
                    "buffer view by element ending past 4 GiB (no byte offset views on this device): made null (said once)"
                );
            });
            let null_desc = null_buffer_srv_desc(desc);
            // SAFETY: a null view of the same kind into a slot of a heap of ours.
            unsafe { device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&null_desc), at) };
            crate::shows::wrote(at, None, "as a null buffer view");
            return;
        }
        // SAFETY: a live buffer and a slot of a heap of ours.
        unsafe { device.CreateShaderResourceView(buffer, Some(desc), at) };
        crate::shows::wrote(at, Some(buffer), "as a buffer view");
        return;
    };
    let Some(by_bytes) = byte_offset_desc(desc, element) else {
        // SAFETY: the caller's view is a buffer's.
        let view = unsafe { desc.Anonymous.Buffer };
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                first = view.FirstElement,
                count = view.NumElements,
                element,
                "buffer view by byte offset: byte range overflows u64, made null (said once)"
            );
        });
        let null_desc = null_buffer_srv_desc(desc);
        // SAFETY: a null view of the same kind into a slot of a heap of ours.
        unsafe { device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&null_desc), at) };
        crate::shows::wrote(at, None, "as a null buffer view");
        return;
    };
    // SAFETY: the device's own method, a live buffer, a slot of a heap of ours.
    let made = unsafe { (by_offset.create)(by_offset.device.as_raw(), buffer.as_raw(), &by_bytes, at) };
    if made.is_ok() {
        crate::shows::wrote(at, Some(buffer), "as a buffer view");
    }
    if made.is_err() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = %windows::core::Error::from(made),
                format = desc.Format.0,
                offset = format_args!("{:#x}", by_bytes.offset),
                size = format_args!("{:#x}", by_bytes.size),
                stride = by_bytes.stride,
                flags = by_bytes.flags.0,
                "buffer view by byte offset: refused, its slot is left as it was"
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_UNKNOWN,
    };

    fn make_buffer_srv_desc(
        format: DXGI_FORMAT,
        mapping: u32,
        first: u64,
        count: u32,
        stride: u32,
        flags: D3D12_BUFFER_SRV_FLAGS,
    ) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
        D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: mapping,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: first,
                    NumElements: count,
                    StructureByteStride: stride,
                    Flags: flags,
                },
            },
        }
    }

    #[test]
    fn element_view_end_respects_limit_boundary() {
        assert_eq!(element_view_end(0, 0x3FFF_FFF0, 4), LIMIT);
        assert_eq!(element_view_end(0, 0x3FFF_FFF1, 4), 0xFFFF_FFC4);
        assert!(element_view_end(0, 0x3FFF_FFF1, 4) > LIMIT);
        assert_eq!(element_view_end(0x3FFF_FFF0, 1, 4), 0xFFFF_FFC4);
        assert!(element_view_end(0x3FFF_FFF0, 1, 4) > LIMIT);
        assert_eq!(element_view_end(0x0FFF_FFFC, 0, 16), LIMIT);
        assert_eq!(element_view_end(0x0FFF_FFFC, 1, 16), 0xFFFF_FFD0);
        assert!(element_view_end(0x0FFF_FFFC, 1, 16) > LIMIT);
        assert_eq!(element_view_end(100, 50, 0), 0);
    }

    #[test]
    fn element_view_end_saturates_instead_of_wrapping() {
        let end = element_view_end(u64::MAX - 2, 4, 4);
        assert_eq!(end, u64::MAX);
        assert!(end > LIMIT);

        let mul_overflow = element_view_end(u64::MAX / 2, 0, 4);
        assert_eq!(mul_overflow, u64::MAX);
        assert!(mul_overflow > LIMIT);
    }

    #[test]
    fn null_buffer_srv_desc_sanitizes_range_and_preserves_kind() {
        let cases = [
            make_buffer_srv_desc(
                DXGI_FORMAT_R32_TYPELESS,
                D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                0x4000_0000,
                1024,
                0,
                D3D12_BUFFER_SRV_FLAG_RAW,
            ),
            make_buffer_srv_desc(
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                0x0053,
                0x1000_0000,
                512,
                0,
                D3D12_BUFFER_SRV_FLAG_NONE,
            ),
            make_buffer_srv_desc(
                DXGI_FORMAT_UNKNOWN,
                D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                0x0400_0000,
                256,
                64,
                D3D12_BUFFER_SRV_FLAG_NONE,
            ),
        ];

        for orig in cases {
            let orig_view = unsafe { orig.Anonymous.Buffer };
            let null = null_buffer_srv_desc(&orig);
            let null_view = unsafe { null.Anonymous.Buffer };
            assert_eq!(null.Format, orig.Format);
            assert_eq!(null.ViewDimension, D3D12_SRV_DIMENSION_BUFFER);
            assert_eq!(null.Shader4ComponentMapping, orig.Shader4ComponentMapping);
            assert_eq!(null_view.FirstElement, 0);
            assert_eq!(null_view.NumElements, 1);
            assert_eq!(null_view.StructureByteStride, orig_view.StructureByteStride);
            assert_eq!(null_view.Flags, orig_view.Flags);
        }

        let mut non_buffer = make_buffer_srv_desc(
            DXGI_FORMAT_R32_TYPELESS,
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            0x4000_0000,
            64,
            0,
            D3D12_BUFFER_SRV_FLAG_RAW,
        );
        non_buffer.ViewDimension = D3D12_SRV_DIMENSION_UNKNOWN;
        assert_eq!(
            null_buffer_srv_desc(&non_buffer).ViewDimension,
            D3D12_SRV_DIMENSION_BUFFER
        );
    }

    #[test]
    fn byte_offset_desc_checks_overflow() {
        let normal = make_buffer_srv_desc(
            DXGI_FORMAT_UNKNOWN,
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            10,
            20,
            64,
            D3D12_BUFFER_SRV_FLAG_NONE,
        );
        let built = byte_offset_desc(&normal, 64).expect("normal byte offset fits in u64");
        assert_eq!(built.format, DXGI_FORMAT_UNKNOWN);
        assert_eq!(built.dimension, BYTE_OFFSET);
        assert_eq!(built.mapping, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
        assert_eq!(built.offset, 640);
        assert_eq!(built.size, 1280);
        assert_eq!(built.stride, 64);
        assert_eq!(built.flags, D3D12_BUFFER_SRV_FLAG_NONE);

        let first_overflow = make_buffer_srv_desc(
            DXGI_FORMAT_R32_TYPELESS,
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            u64::MAX / 4 + 1,
            1,
            0,
            D3D12_BUFFER_SRV_FLAG_RAW,
        );
        assert!(byte_offset_desc(&first_overflow, 4).is_none());

        let count_overflow = make_buffer_srv_desc(
            DXGI_FORMAT_UNKNOWN,
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            0,
            2,
            0,
            D3D12_BUFFER_SRV_FLAG_NONE,
        );
        assert!(byte_offset_desc(&count_overflow, u64::MAX / 2 + 1).is_none());

        let range_overflow = make_buffer_srv_desc(
            DXGI_FORMAT_R32_TYPELESS,
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            u64::MAX / 4,
            2,
            0,
            D3D12_BUFFER_SRV_FLAG_RAW,
        );
        assert!(byte_offset_desc(&range_overflow, 4).is_none());
    }
}
