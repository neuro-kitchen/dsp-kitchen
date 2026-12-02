//! Typed device buffers: sizes come from the element type, never from a literal byte count.

use crate::base::compute::MAX_DEVICE_ELEMENTS;
use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// Bytes of `len` elements of `E`, at least one element (runtimes reject empty allocations).
///
/// # Panics
/// If `len` exceeds [`MAX_DEVICE_ELEMENTS`] (kernels index with 32-bit integers): sizes chosen by
/// users are checked earlier with [`crate::base::compute::device_elements`], so this is a backstop
/// against a silent wrap.
pub fn bytes<E: CubeElement>(len: usize) -> usize {
    assert!(
        len <= MAX_DEVICE_ELEMENTS,
        "device buffer of {len} elements exceeds the 32-bit index limit ({MAX_DEVICE_ELEMENTS})"
    );
    len.max(1) * size_of::<E>()
}

/// Uninitialized device buffer of `len` elements of `E`.
pub fn empty<E: CubeElement>(client: &Client, len: usize) -> Handle {
    client.empty(bytes::<E>(len))
}

/// Device copy of `data`.
///
/// # Panics
/// If `data` holds more than [`MAX_DEVICE_ELEMENTS`] elements (see [`bytes`]).
pub fn upload<E: CubeElement>(client: &Client, data: &[E]) -> Handle {
    bytes::<E>(data.len());
    // `create` with owned bytes: `create_from_slice` copies through a slower general path
    // (≈2–3× longer for a 92 MB window on wgpu and CUDA; `benchmarks/kernels/tests/bench_upload.rs`)
    client.create(Bytes::from_elems(data.to_vec()))
}

/// Writes `data` to the start of the existing device buffer `handle` (which holds at least
/// `data.len()` elements of `E`): no allocation, enqueued after the work already queued on the
/// client's stream, so a buffer reused every window is not overwritten before the previous window's
/// kernels have read it.
pub fn write<E: CubeElement>(client: &Client, handle: &Handle, data: &[E]) {
    bytes::<E>(data.len());
    write_bytes(client, handle, Bytes::from_elems(data.to_vec()));
}

/// [`fn@write`] taking ownership of `data`: the bytes move into the transfer without a copy (useful
/// when the buffer was filled on another thread, e.g. a read-ahead loader).
pub fn write_owned<E: CubeElement>(client: &Client, handle: &Handle, data: Vec<E>) {
    bytes::<E>(data.len());
    write_bytes(client, handle, Bytes::from_elems(data));
}

/// Writes `data` to the start of `handle`, narrowed to `data`'s length: a reused buffer is often
/// larger than the chunk written into it, and the CPU runtime copies the whole bound range (a write
/// shorter than its handle panics there; wgpu and CUDA accept it).
///
/// # Panics
/// If `data` is longer than the bytes `handle` addresses.
pub fn write_bytes(client: &Client, handle: &Handle, data: Bytes) {
    let (len, used) = (data.len() as u64, handle.size_in_used());
    assert!(len <= used, "writing {len} bytes into a device buffer of {used}");
    client.write(&handle.clone().offset_end(used - len), data);
}

/// Device buffer of `len` zeros, filled on the device (cubecl-std's zero kernel): nothing is
/// uploaded.
pub fn zeros<E: CubeElement + Scalar>(client: &Client, len: usize) -> Handle {
    bytes::<E>(len);
    cubecl::std::tensor::TensorHandle::zeros(client, [len.max(1)], E::elem_type_native()).handle
}

/// Device buffer of `len` copies of `value`, filled on the device: nothing is uploaded.
pub fn filled<F: crate::core::DspFloat>(client: &Client, len: usize, value: F) -> Handle {
    let out = empty::<F>(client, len);
    if len > 0 {
        let geom = crate::base::compute::LaunchGeometry::elementwise(client, len);
        unsafe {
            super::kernels::fill_kernel::launch::<F>(
                client,
                geom.cube_count,
                geom.cube_dim,
                BufferArg::from_raw_parts(out.clone(), len),
                value,
                len as u32,
            );
        }
    }
    out
}

/// Sets the first `len` values of `handle` (which holds at least `len` values of `F`) to `value`,
/// on the device.
pub fn fill<F: crate::core::DspFloat>(client: &Client, handle: &Handle, len: usize, value: F) {
    if len == 0 {
        return;
    }
    let geom = crate::base::compute::LaunchGeometry::elementwise(client, len);
    // SAFETY: `handle` holds at least `len` values of `F`
    unsafe {
        super::kernels::fill_kernel::launch::<F>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(handle.clone(), len),
            value,
            len as u32,
        );
    }
}

/// Copies the first `len` values of `F` of `src` into `dst`, on the device.
pub fn copy<F: crate::core::DspFloat>(client: &Client, src: &Handle, dst: &Handle, len: usize) {
    if len == 0 {
        return;
    }
    // SAFETY: both views cover `len` contiguous values of buffers that hold them
    let (src, dst) = unsafe {
        (
            TensorBinding::from_raw_parts(
                src.clone(),
                cubecl::zspace::Strides::new(&[1]),
                cubecl::zspace::Shape::new([len]),
            ),
            TensorBinding::from_raw_parts(
                dst.clone(),
                cubecl::zspace::Strides::new(&[1]),
                cubecl::zspace::Shape::new([len]),
            ),
        )
    };
    cubecl::std::tensor::copy_into(client, src, dst, F::elem_type_native());
}

/// Host copy of a device buffer of `E` (waits for the queued work that writes it).
pub fn download<E: CubeElement>(client: &Client, handle: Handle) -> Vec<E> {
    E::from_bytes(&client.read_one_unchecked(handle)).to_vec()
}

/// Device copies of several host buffers, made in one call (one allocation and one transfer instead
/// of one per buffer), in order.
pub fn upload_many<E: CubeElement>(client: &Client, data: Vec<Vec<E>>) -> Vec<Handle> {
    use cubecl::server::{MemoryLayoutDescriptor, MemoryLayoutStrategy};
    let described = data
        .into_iter()
        .map(|d| {
            bytes::<E>(d.len());
            let shape = cubecl::zspace::Shape::new([d.len()]);
            let layout = MemoryLayoutDescriptor::new(MemoryLayoutStrategy::Contiguous, shape, size_of::<E>());
            (layout, Bytes::from_elems(d))
        })
        .collect();
    client.create_tensors(described).into_iter().map(|l| l.memory).collect()
}

/// Host copies of several device buffers of `E`, asked for in one call (one wait for the queued
/// work instead of one per buffer), in order.
pub fn download_many<E: CubeElement>(client: &Client, handles: Vec<Handle>) -> Vec<Vec<E>> {
    client.read(handles).expect("reading device buffers").iter().map(|b| E::from_bytes(b).to_vec()).collect()
}

/// Host copy of the first `len` elements of `E` of a device buffer: only those bytes are read, so a
/// buffer sized for the largest batch costs only the current batch's transfer.
pub fn download_prefix<E: CubeElement>(client: &Client, handle: Handle, len: usize) -> Vec<E> {
    let used = handle.size_in_used();
    let want = (len * size_of::<E>()) as u64;
    assert!(want <= used, "{len} elements exceed the buffer's {used} bytes");
    let mut out = download::<E>(client, handle.offset_end(used - want));
    out.truncate(len);
    out
}

/// Host copy of elements `start .. start + len` of `E` of a device buffer: only those bytes are
/// read.
pub fn download_range<E: CubeElement>(client: &Client, handle: Handle, start: usize, len: usize) -> Vec<E> {
    let used = handle.size_in_used();
    let (from, want) = ((start * size_of::<E>()) as u64, (len * size_of::<E>()) as u64);
    assert!(from + want <= used, "elements {start}..{} exceed the buffer's {used} bytes", start + len);
    let mut out = download::<E>(client, handle.offset_start(from).offset_end(used - from - want));
    out.truncate(len);
    out
}

/// [`download`] without blocking: a browser hands back device memory only asynchronously (a
/// WebGPU map), and a page or a worker may not wait for it. The same bytes on every runtime.
pub async fn download_async<E: CubeElement>(client: &Client, handle: Handle) -> Result<Vec<E>, String> {
    let mut bytes = client.read_async(vec![handle]).await.map_err(|e| format!("reading the device's result: {e:?}"))?;
    Ok(E::from_bytes(&bytes.remove(0)).to_vec())
}

/// [`download_prefix`] without blocking (see [`download_async`]).
pub async fn download_prefix_async<E: CubeElement>(
    client: &Client,
    handle: Handle,
    len: usize,
) -> Result<Vec<E>, String> {
    let used = handle.size_in_used();
    let want = (len * size_of::<E>()) as u64;
    if want > used {
        return Err(format!("{len} elements exceed the buffer's {used} bytes"));
    }
    let mut out = download_async::<E>(client, handle.offset_end(used - want)).await?;
    out.truncate(len);
    Ok(out)
}

/// [`download_prefix_async`] into `out` (cleared, then filled). A large fresh `Vec` costs its page
/// faults on first write (46 MB: about 55 ms against a 4–9 ms transfer); a reused one's pages are
/// already mapped, so keep `out` from one read to the next.
pub async fn download_prefix_into_async<E: CubeElement>(
    client: &Client,
    handle: Handle,
    len: usize,
    out: &mut Vec<E>,
) -> Result<(), String> {
    let used = handle.size_in_used();
    let want = (len * size_of::<E>()) as u64;
    if want > used {
        return Err(format!("{len} elements exceed the buffer's {used} bytes"));
    }
    let bytes = client
        .read_async(vec![handle.offset_end(used - want)])
        .await
        .map_err(|e| format!("reading the device's result: {e:?}"))?;
    out.clear();
    out.extend_from_slice(&E::from_bytes(&bytes[0])[..len]);
    Ok(())
}

/// `handle` without its last `unused` elements of `E` (a view of a buffer larger than the data).
pub fn truncate<E: CubeElement>(handle: Handle, unused: usize) -> Handle {
    handle.offset_end((unused * size_of::<E>()) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fills_every_element(client: &Client) {
        // Not a multiple of any cube size, so the last cube is partial
        let len = 1_000_003;
        let v: Vec<f32> = download(client, filled::<f32>(client, len, f32::MAX));
        assert_eq!(v.len(), len);
        assert!(v.iter().all(|&x| x == f32::MAX), "{}", client.name());
    }
    runtime_test!(test_filled, fills_every_element);

    /// A chunk shorter than the reused buffer it is written into (a tail chunk): only its own
    /// elements change, on every runtime (the CPU runtime once panicked on the length mismatch).
    fn short_write_into_larger_buffer(client: &Client) {
        let handle = upload::<f32>(client, &[7.0; 100]);
        write(client, &handle, &[1.0f32; 10]);
        write_owned(client, &handle, vec![2.0f32; 3]);
        let v: Vec<f32> = download(client, handle);
        assert_eq!(&v[..3], &[2.0; 3], "{}", client.name());
        assert_eq!(&v[3..10], &[1.0; 7], "{}", client.name());
        assert!(v[10..].iter().all(|&x| x == 7.0), "{}", client.name());
    }
    runtime_test!(test_short_write, short_write_into_larger_buffer);
}
