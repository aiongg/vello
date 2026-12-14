// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Uploads that never write a resource that submitted GPU work still reads.
//!
//! ANGLE's Vulkan backend on `PowerVR` D-Series GPUs (Chrome on Android) does not order
//! `texSubImage2D`, `bufferData` and `bufferSubData` after submitted, unfinished draws that read
//! the same texture or buffer: those draws see the new data. GL forbids this, but to stay correct
//! there, every upload goes to a resource taken from a pool, and the resource it replaces returns
//! to the pool only after a fence placed behind its last use has signalled. Fences are polled
//! without blocking; when no pooled resource is free, a new one is created. Image atlases are
//! long-lived, so their uploads go to a staging texture that is then copied on the GPU, which ANGLE
//! orders correctly.

use crate::ResourceTexture;
use crate::render::common::DataTexture;
use crate::render::webgl::WebGlError;
use crate::render::webgl::gl::resource::{Buffer, SyncFence, Texture};
use crate::render::webgl::resources::create_placeholder_data_texture;
use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::mem;
use web_sys::WebGl2RenderingContext;

#[cfg(feature = "text")]
pub(crate) use staging::AtlasStaging;

enum Retired {
    Buffer(Buffer),
    DataTexture(DataTexture<Texture>),
    #[cfg(feature = "text")]
    Staging(staging::StagingPage),
}

/// Resources free for uploads, and the ones still read by submitted GPU work.
#[derive(Default)]
pub(crate) struct UploadPool {
    buffers: Vec<Buffer>,
    /// Indexed by [`data_slot`].
    data_textures: [Vec<DataTexture<Texture>>; 4],
    #[cfg(feature = "text")]
    staging_pages: Vec<staging::StagingPage>,
    /// Replaced since the last [`UploadPool::fence`].
    retired: Vec<Retired>,
    /// Oldest first; fences signal in submission order.
    in_flight: VecDeque<(SyncFence, Vec<Retired>)>,
}

impl core::fmt::Debug for UploadPool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("UploadPool")
            .field("free_buffers", &self.buffers.len())
            .field("retired", &self.retired.len())
            .field("in_flight", &self.in_flight.len())
            .finish_non_exhaustive()
    }
}

fn data_slot(kind: ResourceTexture) -> usize {
    match kind {
        ResourceTexture::Alphas => 0,
        ResourceTexture::EncodedPaints => 1,
        ResourceTexture::Gradients => 2,
        ResourceTexture::FilterData => 3,
    }
}

impl UploadPool {
    /// Replace `current` with a buffer that no submitted work reads, before uploading to it.
    pub(crate) fn replace_buffer(
        &mut self,
        gl: &WebGl2RenderingContext,
        current: &mut Buffer,
    ) -> Result<(), WebGlError> {
        if self.buffers.is_empty() {
            self.reclaim(gl);
        }
        let fresh = match self.buffers.pop() {
            Some(buffer) => buffer,
            None => Buffer::new(gl)?,
        };
        self.retired
            .push(Retired::Buffer(mem::replace(current, fresh)));
        Ok(())
    }

    /// Replace `current` with a data texture of the same kind that no submitted work reads, before
    /// uploading to it. The replacement may have fewer rows; grow it as usual.
    pub(crate) fn replace_data_texture(
        &mut self,
        gl: &WebGl2RenderingContext,
        current: &mut DataTexture<Texture>,
    ) -> Result<(), WebGlError> {
        let slot = data_slot(current.kind());
        if self.data_textures[slot].is_empty() {
            self.reclaim(gl);
        }
        let fresh = match self.data_textures[slot].pop() {
            Some(texture) => texture,
            None => create_placeholder_data_texture(
                gl,
                current.kind(),
                current.format(),
                current.width(),
            )?,
        };
        self.retired
            .push(Retired::DataTexture(mem::replace(current, fresh)));
        Ok(())
    }

    /// Place a fence behind all submitted work, which guards the resources replaced since the last
    /// fence.
    pub(crate) fn fence(&mut self, gl: &WebGl2RenderingContext) {
        if self.retired.is_empty() {
            return;
        }
        match SyncFence::new(gl) {
            Ok(fence) => self
                .in_flight
                .push_back((fence, mem::take(&mut self.retired))),
            // A lost context: deleting the resources is safe, GL defers it past their use.
            Err(_) => self.retired.clear(),
        }
    }

    /// Return the resources whose fences have signalled to the free lists.
    fn reclaim(&mut self, gl: &WebGl2RenderingContext) {
        while let Some((fence, _)) = self.in_flight.front() {
            let status = gl.get_sync_parameter(fence, WebGl2RenderingContext::SYNC_STATUS);
            if status.as_f64() != Some(f64::from(WebGl2RenderingContext::SIGNALED)) {
                break;
            }
            let (_, resources) = self.in_flight.pop_front().unwrap();
            for resource in resources {
                match resource {
                    Retired::Buffer(buffer) => self.buffers.push(buffer),
                    Retired::DataTexture(texture) => {
                        self.data_textures[data_slot(texture.kind())].push(texture);
                    }
                    #[cfg(feature = "text")]
                    Retired::Staging(page) => self.staging_pages.push(page),
                }
            }
        }
    }
}

#[cfg(feature = "text")]
mod staging {
    use super::{Retired, UploadPool};
    use crate::render::webgl::WebGlError;
    use crate::render::webgl::atlas::write_pixmap_to_atlas;
    use crate::render::webgl::gl::resource::{Framebuffer, Texture};
    use crate::render::webgl::resources::create_atlas_texture;
    use crate::render::webgl::target::{WebGlTextureTarget, create_framebuffer_for_texture};
    use alloc::vec::Vec;
    use vello_common::pixmap::Pixmap;
    use web_sys::WebGl2RenderingContext;

    /// Smallest staging page side; most uploads are glyph bitmaps far smaller than this.
    const MIN_PAGE_SIDE: u16 = 512;

    pub(crate) struct StagingPage {
        texture: Texture,
        framebuffer: Framebuffer,
        width: u16,
        height: u16,
    }

    struct Copy {
        atlas: usize,
        src: [u16; 2],
        dst: [u16; 2],
        size: [u16; 2],
    }

    /// Atlas uploads, packed into a staging page and copied into the atlases on [`Self::flush`].
    ///
    /// A page is written only before any copy reads it, and is retired by the flush.
    #[derive(Default)]
    pub(crate) struct AtlasStaging {
        page: Option<StagingPage>,
        /// Shelf packing: the next free spot and the height of the current shelf.
        cursor: [u16; 2],
        shelf_height: u16,
        copies: Vec<Copy>,
    }

    impl core::fmt::Debug for AtlasStaging {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("AtlasStaging")
                .field("copies", &self.copies.len())
                .finish_non_exhaustive()
        }
    }

    impl AtlasStaging {
        /// Queue `pixmap` for atlas `atlas` at `offset`.
        pub(crate) fn write(
            &mut self,
            gl: &WebGl2RenderingContext,
            pool: &mut UploadPool,
            atlas_targets: &[WebGlTextureTarget],
            pixmap: &Pixmap,
            atlas: usize,
            offset: [u16; 2],
        ) -> Result<(), WebGlError> {
            let size = [pixmap.width(), pixmap.height()];
            let spot = match self.allocate(size) {
                Some(spot) => spot,
                None => {
                    self.flush(gl, pool, atlas_targets);
                    self.page = Some(take_page(gl, pool, size)?);
                    self.cursor = [0, 0];
                    self.shelf_height = 0;
                    self.allocate(size).unwrap()
                }
            };
            let page = self.page.as_ref().unwrap();
            write_pixmap_to_atlas(gl, pixmap, &page.texture, spot)?;
            self.copies.push(Copy {
                atlas,
                src: spot,
                dst: offset,
                size,
            });
            Ok(())
        }

        fn allocate(&mut self, [width, height]: [u16; 2]) -> Option<[u16; 2]> {
            let page = self.page.as_ref()?;
            let [mut x, mut y] = self.cursor;
            if u32::from(x) + u32::from(width) > u32::from(page.width) {
                y = y.checked_add(self.shelf_height)?;
                x = 0;
                self.shelf_height = 0;
            }
            if u32::from(x) + u32::from(width) > u32::from(page.width)
                || u32::from(y) + u32::from(height) > u32::from(page.height)
            {
                return None;
            }
            self.cursor = [x + width, y];
            self.shelf_height = self.shelf_height.max(height);
            Some([x, y])
        }

        /// Copy the queued uploads into the atlases and retire the staging page.
        pub(crate) fn flush(
            &mut self,
            gl: &WebGl2RenderingContext,
            pool: &mut UploadPool,
            atlas_targets: &[WebGlTextureTarget],
        ) {
            let Some(page) = self.page.take() else {
                return;
            };
            if !self.copies.is_empty() {
                gl.bind_framebuffer(
                    WebGl2RenderingContext::READ_FRAMEBUFFER,
                    Some(&page.framebuffer),
                );
                gl.disable(WebGl2RenderingContext::SCISSOR_TEST);
                for copy in self.copies.drain(..) {
                    gl.bind_framebuffer(
                        WebGl2RenderingContext::DRAW_FRAMEBUFFER,
                        Some(&atlas_targets[copy.atlas].framebuffer),
                    );
                    let [sx, sy] = copy.src.map(i32::from);
                    let [dx, dy] = copy.dst.map(i32::from);
                    let [w, h] = copy.size.map(i32::from);
                    gl.blit_framebuffer(
                        sx,
                        sy,
                        sx + w,
                        sy + h,
                        dx,
                        dy,
                        dx + w,
                        dy + h,
                        WebGl2RenderingContext::COLOR_BUFFER_BIT,
                        WebGl2RenderingContext::NEAREST,
                    );
                }
                gl.bind_framebuffer(WebGl2RenderingContext::FRAMEBUFFER, None);
            }
            pool.retired.push(Retired::Staging(page));
        }
    }

    fn take_page(
        gl: &WebGl2RenderingContext,
        pool: &mut UploadPool,
        [width, height]: [u16; 2],
    ) -> Result<StagingPage, WebGlError> {
        let fits = |page: &StagingPage| page.width >= width && page.height >= height;
        if !pool.staging_pages.iter().any(fits) {
            pool.reclaim(gl);
        }
        if let Some(index) = pool.staging_pages.iter().position(fits) {
            return Ok(pool.staging_pages.swap_remove(index));
        }
        let (width, height) = (width.max(MIN_PAGE_SIDE), height.max(MIN_PAGE_SIDE));
        let texture = create_atlas_texture(gl, width, height)?;
        let framebuffer = create_framebuffer_for_texture(gl, &texture)?;
        Ok(StagingPage {
            texture,
            framebuffer,
            width,
            height,
        })
    }
}
