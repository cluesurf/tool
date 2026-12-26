use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use image::codecs::hdr::HdrDecoder;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

const IBL_BAKE_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/ibl_bake.wgsl"));

pub const PREFILTER_MIP_COUNT: u32 = 6;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct IblBakeParams { width: u32, height: u32, roughness: f32, sample_count: u32 }

#[allow(dead_code)]
pub struct IblResources {
    pub sky_texture: wgpu::Texture, pub sky_view: wgpu::TextureView,
    pub irradiance_texture: wgpu::Texture, pub irradiance_view: wgpu::TextureView,
    pub prefilter_texture: wgpu::Texture, pub prefilter_view: wgpu::TextureView,
    pub brdf_lut_texture: wgpu::Texture, pub brdf_lut_view: wgpu::TextureView,
    pub sun_direction: Vec3, pub sun_color: Vec3, pub fog_color: Vec3,
}

pub(crate) fn load_hdr_equirect(path: &Path) -> Result<(u32, u32, Vec<u16>, Vec3, Vec3, Vec3)> {
    let file = File::open(path).with_context(|| format!("Opening HDRI file {}", path.display()))?;
    let decoder = HdrDecoder::new(BufReader::new(file)).with_context(|| format!("Decoding Radiance HDR {}", path.display()))?;
    let metadata = decoder.metadata();
    let (width, height) = (metadata.width, metadata.height);

    let mut rgb_bytes = vec![0u8; (width as usize) * (height as usize) * 12];
    use image::ImageDecoder;
    decoder.read_image(&mut rgb_bytes).context("Reading float32 HDR pixels")?;

    let floats: &[f32] = bytemuck::cast_slice(&rgb_bytes);
    let floats_f64: Vec<f64> = floats.iter().map(|&v| v as f64).collect();
    let max_radiance = floats_f64
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);
    let (packed, peak_dir, peak_color, fog_color) = if max_radiance > 60_000.0 {
        let split = crate::host_separate_daylight_rgbe_sun_sky(
            &floats_f64,
            width as i64,
            height as i64,
            50_000.0,
        );
        let packed = crate::pack_hdri_float_pixels(&split.cleaned_sky_rgb, width as i64, height as i64);
        let summary = crate::extract_sky_light_summary(&packed.downsampled_rgb, packed.sample_width, packed.sample_height);
        let split_dir = Vec3::new(
            split.sun_direction_x as f32,
            split.sun_direction_y as f32,
            split.sun_direction_z as f32,
        )
        .normalize_or_zero();
        let peak_dir = if split_dir.length_squared() > 1e-6 {
            split_dir
        } else {
            Vec3::new(summary.sun_direction_x as f32, summary.sun_direction_y as f32, summary.sun_direction_z as f32)
        };
        let beam_max = split.sun_beam_red.max(split.sun_beam_green).max(split.sun_beam_blue);
        let peak_color = if beam_max > 1e-6 {
            Vec3::new(
                (split.sun_beam_red / beam_max) as f32,
                (split.sun_beam_green / beam_max) as f32,
                (split.sun_beam_blue / beam_max) as f32,
            )
        } else {
            Vec3::new(summary.sun_color_red as f32, summary.sun_color_green as f32, summary.sun_color_blue as f32)
        };
        let fog_color = Vec3::new(summary.fog_color_red as f32, summary.fog_color_green as f32, summary.fog_color_blue as f32);
        (packed, peak_dir, peak_color, fog_color)
    } else {
        let packed = crate::pack_hdri_float_pixels(&floats_f64, width as i64, height as i64);
        let summary = crate::extract_sky_light_summary(&packed.downsampled_rgb, packed.sample_width, packed.sample_height);
        let peak_dir = Vec3::new(summary.sun_direction_x as f32, summary.sun_direction_y as f32, summary.sun_direction_z as f32);
        let peak_color = Vec3::new(summary.sun_color_red as f32, summary.sun_color_green as f32, summary.sun_color_blue as f32);
        let fog_color = Vec3::new(summary.fog_color_red as f32, summary.fog_color_green as f32, summary.fog_color_blue as f32);
        (packed, peak_dir, peak_color, fog_color)
    };
    let half_rgba: Vec<u16> = packed.half_rgba_u16.iter().map(|&v| v as u16).collect();
    Ok((width, height, half_rgba, peak_dir, peak_color, fog_color))
}

pub fn build_ibl_from_hdri(device: &wgpu::Device, queue: &wgpu::Queue, hdri_path: &Path) -> Result<IblResources> {
    let (width, height, half_rgba, sun_direction, sun_color, fog_color) = load_hdr_equirect(hdri_path)?;

    let sky_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ibl.sky_hdri"), size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &sky_texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytemuck::cast_slice(&half_rgba),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 8), rows_per_image: Some(height) },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    let sky_view = sky_texture.create_view(&wgpu::TextureViewDescriptor::default());

    let make_storage_tex = |label: &str, w: u32, h: u32, mips: u32| {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label), size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: mips, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    };
    let (irradiance_texture, irradiance_view) = make_storage_tex("ibl.irradiance", 128, 64, 1);
    let (prefilter_texture, prefilter_view) = make_storage_tex("ibl.prefilter", 512, 256, PREFILTER_MIP_COUNT);
    let (brdf_lut_texture, brdf_lut_view) = make_storage_tex("ibl.brdf_lut", 256, 256, 1);

    let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("ibl.bake_sampler"), address_mode_u: wgpu::AddressMode::Repeat, address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default()
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("slang.ibl_bake"), source: wgpu::ShaderSource::Wgsl(IBL_BAKE_WGSL.into()),
    });
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ibl.bake_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0, visibility: wgpu::ShaderStages::COMPUTE, count: None,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1, visibility: wgpu::ShaderStages::COMPUTE, count: None,
                ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2, visibility: wgpu::ShaderStages::COMPUTE, count: None,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3, visibility: wgpu::ShaderStages::COMPUTE, count: None,
                ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2 },
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ibl.bake_layout"), bind_group_layouts: &[Some(&bind_group_layout)], immediate_size: 0,
    });
    let make_pipeline = |entry_point: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry_point), layout: Some(&pipeline_layout), module: &shader,
            entry_point: Some(entry_point), compilation_options: Default::default(), cache: None,
        })
    };
    let (brdf_pipeline, irradiance_pipeline, prefilter_pipeline) =
        (make_pipeline("csBrdfLut"), make_pipeline("csIrradiance"), make_pipeline("csPrefilter"));

    let run_bake = |pipeline: &wgpu::ComputePipeline, output_view: &wgpu::TextureView, params: IblBakeParams| {
        let param_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ibl.params"), size: std::mem::size_of::<IblBakeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        queue.write_buffer(&param_buffer, 0, bytemuck::bytes_of(&params));
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ibl.bake_bg"), layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: param_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&sky_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&linear_sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(output_view) },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ibl.bake_encoder") });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ibl.bake_pass"), timestamp_writes: None });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(params.width.div_ceil(8), params.height.div_ceil(8), 1);
        }
        queue.submit(Some(encoder.finish()));
    };

    run_bake(&brdf_pipeline, &brdf_lut_view, IblBakeParams { width: 256, height: 256, roughness: 0.0, sample_count: 128 });
    run_bake(&irradiance_pipeline, &irradiance_view, IblBakeParams { width: 128, height: 64, roughness: 1.0, sample_count: 256 });
    for mip in 0..PREFILTER_MIP_COUNT {
        let mip_view = prefilter_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("ibl.prefilter_mip"), base_mip_level: mip, mip_level_count: Some(1), ..Default::default()
        });
        run_bake(&prefilter_pipeline, &mip_view, IblBakeParams {
            width: (512 >> mip).max(1), height: (256 >> mip).max(1),
            roughness: (mip as f32) / ((PREFILTER_MIP_COUNT - 1) as f32), sample_count: 128,
        });
    }

    Ok(IblResources {
        sky_texture, sky_view, irradiance_texture, irradiance_view, prefilter_texture, prefilter_view,
        brdf_lut_texture, brdf_lut_view, sun_direction, sun_color, fog_color,
    })
}
