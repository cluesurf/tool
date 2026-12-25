use anyhow::{Context, Result};
use image::{ImageBuffer, Rgba};
use std::path::Path;

use crate::ibl::IblResources;
use crate::render_graph::RenderGraphTargets;
use crate::renderer_2d::{HudTelemetry, VelloOverlayRenderer};
use crate::renderer_3d::Renderer3d;
use crate::world::WorldScene;
use crate::{evaluate_camera_keyframes, CameraKeyframe};

pub fn readback_rgba_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    let unpadded_bytes_per_row = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback.staging"),
        size: (padded_bytes_per_row as u64) * (height as u64),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback.encoder") });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded_bytes_per_row), rows_per_image: Some(height) },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| { let _ = tx.send(res); });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().context("Waiting for GPU readback")?.context("Mapping readback buffer")?;

    let data = slice.get_mapped_range().map_err(|error| anyhow::anyhow!("Map readback range failed: {error:?}"))?;
    let mut pixels = vec![0u8; (unpadded_bytes_per_row as usize) * (height as usize)];
    for row in 0..(height as usize) {
        let src_start = row * (padded_bytes_per_row as usize);
        let dst_start = row * (unpadded_bytes_per_row as usize);
        pixels[dst_start..dst_start + (unpadded_bytes_per_row as usize)]
            .copy_from_slice(&data[src_start..src_start + (unpadded_bytes_per_row as usize)]);
    }
    drop(data);
    staging.unmap();
    Ok(pixels)
}

#[allow(clippy::too_many_arguments)]
pub fn record_cinema_video(
    device: &wgpu::Device, queue: &wgpu::Queue, renderer_3d: &Renderer3d,
    renderer_2d: &mut VelloOverlayRenderer, ibl: &IblResources, scene: &WorldScene,
    keyframes: &[CameraKeyframe], output_mp4_path: &Path, width: u32, height: u32,
    frames_per_second: u32, duration_seconds: f32, show_hud: bool,
) -> Result<()> {
    let frames_dir = if output_mp4_path.extension().is_some() { output_mp4_path.with_extension("frames") } else { output_mp4_path.to_path_buf() };
    std::fs::create_dir_all(&frames_dir)?;

    let targets = RenderGraphTargets::new(device, width, height);
    let output_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("video.output_rgba"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let output_view = output_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let total_frames = ((duration_seconds * (frames_per_second as f32)).round() as u32).max(1);
    let start = std::time::Instant::now();

    for frame_idx in 0..total_frames {
        let t_norm = (frame_idx as f64) / ((total_frames.saturating_sub(1)).max(1) as f64);
        let time_seconds = (frame_idx as f32) / (frames_per_second as f32);
        let camera = evaluate_camera_keyframes(keyframes, t_norm);
        if show_hud {
            let telemetry = HudTelemetry {
                preset_name: &camera.active_preset_name, fps: frames_per_second as f32,
                frame_ms: 1000.0 / (frames_per_second as f32), width, height, yaw_radians: camera.yaw as f32,
            };
            renderer_2d.render(device, queue, &targets.overlay_2d_view, &telemetry)?;
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("video.frame_encoder") });
        renderer_3d.encode_frame(device, queue, &mut encoder, &targets, &output_view, ibl, scene, &camera, time_seconds, show_hud);
        queue.submit(Some(encoder.finish()));

        let pixels = readback_rgba_texture(device, queue, &output_texture, width, height)?;
        let image_buf: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::from_raw(width, height, pixels)
            .ok_or_else(|| anyhow::anyhow!("Invalid RGBA buffer dimensions"))?;
        image_buf.save(frames_dir.join(format!("frame_{frame_idx:04}.png")))?;
    }

    println!(
        "Recorded deterministic cinema frames ({total_frames} frames @ {frames_per_second} FPS, {width}x{height}) in {:.2}s -> {}",
        start.elapsed().as_secs_f32(), frames_dir.display()
    );
    Ok(())
}
