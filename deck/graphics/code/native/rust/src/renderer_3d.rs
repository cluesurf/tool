use std::sync::Mutex;

use crate::assets::{InstanceRaw, Vertex};
use crate::ibl::{IblResources, PREFILTER_MIP_COUNT};
use crate::render_graph::{
    CompositeUniform, FrameUniform, RenderGraphTargets, ShadowCascadeUniform, MSAA_SAMPLE_COUNT,
};
use crate::world::WorldScene;
use crate::InteractiveCamera;

const SKY_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/sky.wgsl"));
const SCENE_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/scene.wgsl"));
const COMPOSITE_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/composite.wgsl"));

pub struct Renderer3d {
    pub material_bgl: wgpu::BindGroupLayout,
    frame_buffer: wgpu::Buffer,
    cascade_buffers: [wgpu::Buffer; 2],
    cascade_bind_groups: [wgpu::BindGroup; 2],
    composite_buffer: wgpu::Buffer,
    frame_bgl: wgpu::BindGroupLayout,
    shadow_frame_bg: wgpu::BindGroup,
    sky_bgl: wgpu::BindGroupLayout,
    composite_bgl: wgpu::BindGroupLayout,
    env_sampler: wgpu::Sampler,
    clamp_sampler: wgpu::Sampler,
    shadow_sampler: wgpu::Sampler,
    shadow_opaque_pipeline: wgpu::RenderPipeline,
    shadow_alpha_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    scene_opaque_pipeline: wgpu::RenderPipeline,
    scene_foliage_pipeline: wgpu::RenderPipeline,
    scene_water_pipeline: wgpu::RenderPipeline,
    scene_emissive_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    static_cascade_sun: Mutex<Option<[f32; 3]>>,
}

fn cols_f64_to_mat4_arr(cols: &[f64]) -> [[f32; 4]; 4] {
    let g = |i: usize| cols.get(i).copied().unwrap_or(0.0) as f32;
    [[g(0), g(1), g(2), g(3)], [g(4), g(5), g(6), g(7)], [g(8), g(9), g(10), g(11)], [g(12), g(13), g(14), g(15)]]
}

fn bgl_uniform(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn bgl_tex_2d(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn bgl_sampler(binding: u32, ty: wgpu::SamplerBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(ty), count: None }
}

fn make_uniform_buf(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn make_shadow_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    label: &str,
    fragment_entry: Option<&str>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vsShadow"),
            compilation_options: Default::default(),
            buffers: &[Some(Vertex::layout()), Some(InstanceRaw::layout())],
        },
        fragment: fragment_entry.map(|ep| wgpu::FragmentState {
            module: shader,
            entry_point: Some(ep),
            compilation_options: Default::default(),
            targets: &[],
        }),
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: wgpu::DepthBiasState { constant: 2, slope_scale: 1.8, clamp: 0.0 },
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn make_scene_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    label: &str,
    blend: Option<wgpu::BlendState>,
    cull_mode: Option<wgpu::Face>,
    depth_write: bool,
    depth_compare: wgpu::CompareFunction,
    alpha_to_coverage_enabled: bool,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vsMain"),
            compilation_options: Default::default(),
            buffers: &[Some(Vertex::layout()), Some(InstanceRaw::layout())],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fsMain"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(depth_write),
            depth_compare: Some(depth_compare),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState { count: MSAA_SAMPLE_COUNT, mask: !0, alpha_to_coverage_enabled },
        multiview_mask: None,
        cache: None,
    })
}

impl Renderer3d {
    pub fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let frame_buffer = make_uniform_buf(device, "r3d.frame_uniform", std::mem::size_of::<FrameUniform>() as u64);
        let composite_buffer = make_uniform_buf(device, "r3d.composite_uniform", std::mem::size_of::<CompositeUniform>() as u64);

        let env_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("r3d.env_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("r3d.clamp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("r3d.shadow_cmp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        // Group 0 for scene: frame uniform + IBL + shadow map + samplers
        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("r3d.frame_bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                bgl_tex_2d(1),
                bgl_tex_2d(2),
                bgl_tex_2d(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                bgl_sampler(5, wgpu::SamplerBindingType::Filtering),
                bgl_sampler(6, wgpu::SamplerBindingType::Filtering),
                bgl_sampler(7, wgpu::SamplerBindingType::Comparison),
            ],
        });

        // Group 1: Material textures + factors
        let material_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("r3d.material_bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                bgl_tex_2d(1),
                bgl_tex_2d(2),
                bgl_tex_2d(3),
                bgl_tex_2d(4),
                bgl_sampler(5, wgpu::SamplerBindingType::Filtering),
            ],
        });

        // Group 2: Shadow cascade matrix
        let cascade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("r3d.cascade_bgl"),
            entries: &[bgl_uniform(0, wgpu::ShaderStages::VERTEX)],
        });
        let cascade_size = std::mem::size_of::<ShadowCascadeUniform>() as u64;
        let cascade_buf_0 = make_uniform_buf(device, "r3d.cascade_0", cascade_size);
        let cascade_buf_1 = make_uniform_buf(device, "r3d.cascade_1", cascade_size);
        let cascade_bg_0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("r3d.cascade_bg_0"),
            layout: &cascade_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: cascade_buf_0.as_entire_binding() }],
        });
        let cascade_bg_1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("r3d.cascade_bg_1"),
            layout: &cascade_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: cascade_buf_1.as_entire_binding() }],
        });

        let sky_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("r3d.sky_bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::FRAGMENT),
                bgl_tex_2d(1),
                bgl_sampler(2, wgpu::SamplerBindingType::Filtering),
            ],
        });
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("r3d.composite_bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::FRAGMENT),
                bgl_tex_2d(1),
                bgl_tex_2d(2),
                bgl_sampler(3, wgpu::SamplerBindingType::Filtering),
            ],
        });

        let sky_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("term.slang.sky"),
            source: wgpu::ShaderSource::Wgsl(SKY_WGSL.into()),
        });
        let scene_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("term.slang.scene"),
            source: wgpu::ShaderSource::Wgsl(SCENE_WGSL.into()),
        });
        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("term.slang.composite"),
            source: wgpu::ShaderSource::Wgsl(COMPOSITE_WGSL.into()),
        });

        // Group 0 for shadow passes: only uFrame (never binds tShadowMap while writing to it!)
        let shadow_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("r3d.shadow_frame_bgl"),
            entries: &[bgl_uniform(0, wgpu::ShaderStages::VERTEX)],
        });
        let shadow_frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("r3d.shadow_frame_bg"),
            layout: &shadow_frame_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: frame_buffer.as_entire_binding() }],
        });

        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("r3d.shadow_layout"),
            bind_group_layouts: &[Some(&shadow_frame_bgl), Some(&material_bgl), Some(&cascade_bgl)],
            immediate_size: 0,
        });
        let shadow_opaque_pipeline = make_shadow_pipeline(device, &shadow_layout, &scene_shader, "r3d.shadow_opaque", None);
        let shadow_alpha_pipeline = make_shadow_pipeline(device, &shadow_layout, &scene_shader, "r3d.shadow_alpha", Some("fsShadowAlpha"));

        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("r3d.sky_layout"),
            bind_group_layouts: &[Some(&sky_bgl)],
            immediate_size: 0,
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("r3d.sky"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState { module: &sky_shader, entry_point: Some("vsSky"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &sky_shader,
                entry_point: Some("fsSky"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: MSAA_SAMPLE_COUNT, mask: !0, alpha_to_coverage_enabled: false },
            multiview_mask: None,
            cache: None,
        });

        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("r3d.scene_layout"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&material_bgl)],
            immediate_size: 0,
        });
        let scene_opaque_pipeline = make_scene_pipeline(
            device, &scene_layout, &scene_shader, "r3d.scene_opaque", None, None, true, wgpu::CompareFunction::Less, false,
        );
        let scene_foliage_pipeline = make_scene_pipeline(
            device, &scene_layout, &scene_shader, "r3d.scene_foliage_a2c", None, None, true, wgpu::CompareFunction::Less, MSAA_SAMPLE_COUNT > 1,
        );
        let scene_water_pipeline = make_scene_pipeline(
            device, &scene_layout, &scene_shader, "r3d.scene_water_transparent", Some(wgpu::BlendState::ALPHA_BLENDING), None, false, wgpu::CompareFunction::LessEqual, false,
        );
        let scene_emissive_pipeline = make_scene_pipeline(
            device, &scene_layout, &scene_shader, "r3d.scene_volumetric_fire", Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), Some(wgpu::Face::Back), false, wgpu::CompareFunction::LessEqual, false,
        );

        let composite_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("r3d.composite_layout"),
            bind_group_layouts: &[Some(&composite_bgl)],
            immediate_size: 0,
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("r3d.composite"),
            layout: Some(&composite_layout),
            vertex: wgpu::VertexState { module: &composite_shader, entry_point: Some("vsComposite"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &composite_shader,
                entry_point: Some("fsComposite"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: surface_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            material_bgl,
            frame_buffer,
            cascade_buffers: [cascade_buf_0, cascade_buf_1],
            cascade_bind_groups: [cascade_bg_0, cascade_bg_1],
            composite_buffer,
            frame_bgl,
            shadow_frame_bg,
            sky_bgl,
            composite_bgl,
            env_sampler,
            clamp_sampler,
            shadow_sampler,
            shadow_opaque_pipeline,
            shadow_alpha_pipeline,
            sky_pipeline,
            scene_opaque_pipeline,
            scene_foliage_pipeline,
            scene_water_pipeline,
            scene_emissive_pipeline,
            composite_pipeline,
            static_cascade_sun: Mutex::new(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_frame(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        targets: &RenderGraphTargets,
        output_view: &wgpu::TextureView,
        ibl: &IblResources,
        scene: &WorldScene,
        camera: &InteractiveCamera,
        time_seconds: f32,
        hud_enabled: bool,
    ) {
        let aspect = (targets.width as f32) / (targets.height.max(1) as f32);
        let l = &scene.lighting;
        let cf = &scene.campfire;
        let cf_pos = scene.campfire_world_pos;
        let fwd = crate::camera_forward(camera);
        let (prev_sun, prev_valid) = {
            let guard = self.static_cascade_sun.lock().unwrap();
            (guard.unwrap_or([0.0, 0.0, 0.0]), guard.is_some())
        };
        let plan = crate::build_renderer_3d_frame_plan(
            camera.position_x, camera.position_y, camera.position_z,
            fwd.x, fwd.y, fwd.z,
            camera.field_of_view_degrees, aspect as f64, camera.near, camera.far,
            ibl.sun_direction.x as f64, ibl.sun_direction.y as f64, ibl.sun_direction.z as f64,
            prev_sun[0] as f64, prev_sun[1] as f64, prev_sun[2] as f64, prev_valid,
            l.fog_color[0] as f64, l.fog_color[1] as f64, l.fog_color[2] as f64,
            ibl.fog_color.x as f64, ibl.fog_color.y as f64, ibl.fog_color.z as f64,
            time_seconds as f64, cf.intensity as f64, cf.enabled,
        );
        let refresh_c1 = plan.refresh_static_cascade;
        if refresh_c1 {
            *self.static_cascade_sun.lock().unwrap() = Some([ibl.sun_direction.x, ibl.sun_direction.y, ibl.sun_direction.z]);
        }

        let inv_vp_cols = plan.inverse_view_projection.borrow();
        let c0_cols = plan.light_view_projection_0.borrow();
        let c1_cols = plan.light_view_projection_1.borrow();
        let c0_arr = cols_f64_to_mat4_arr(&c0_cols);
        let c1_arr = cols_f64_to_mat4_arr(&c1_cols);

        let frame_uniform = FrameUniform {
            view_projection: cols_f64_to_mat4_arr(&plan.view_projection),
            inverse_view_projection: cols_f64_to_mat4_arr(&inv_vp_cols),
            light_view_projection_0: c0_arr,
            light_view_projection_1: c1_arr,
            camera_position: [camera.position_x as f32, camera.position_y as f32, camera.position_z as f32, time_seconds],
            sun_direction: [ibl.sun_direction.x, ibl.sun_direction.y, ibl.sun_direction.z, l.sun_intensity],
            sun_color: [ibl.sun_color.x, ibl.sun_color.y, ibl.sun_color.z, l.ibl_intensity],
            fog_color: [plan.alpine_fog_red as f32, plan.alpine_fog_green as f32, plan.alpine_fog_blue as f32, l.fog_density],
            render_params: [l.exposure, 13.0, l.shadow_bias, (PREFILTER_MIP_COUNT - 1) as f32],
            viewport_size: [targets.render_width as f32, targets.render_height as f32, 1.0 / (targets.render_width.max(1) as f32), 1.0 / (targets.render_height.max(1) as f32)],
            campfire_position: [cf_pos.x, cf_pos.y + 0.34, cf_pos.z, cf.radius],
            campfire_color: [cf.color[0], cf.color[1], cf.color[2], if cf.enabled { plan.campfire_emission_scale as f32 } else { 0.0 }],
        };
        queue.write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&frame_uniform));
        queue.write_buffer(&self.cascade_buffers[0], 0, bytemuck::bytes_of(&ShadowCascadeUniform { light_view_projection: c0_arr }));
        queue.write_buffer(&self.cascade_buffers[1], 0, bytemuck::bytes_of(&ShadowCascadeUniform { light_view_projection: c1_arr }));
        let composite_uniform = CompositeUniform { exposure: l.exposure, hud_enabled: if hud_enabled { 1.0 } else { 0.0 }, vignette_strength: l.vignette_strength, padding: 0.0 };
        queue.write_buffer(&self.composite_buffer, 0, bytemuck::bytes_of(&composite_uniform));

        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("r3d.frame_bg"), layout: &self.frame_bgl, entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.frame_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&ibl.irradiance_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&ibl.prefilter_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&ibl.brdf_lut_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&targets.shadow_array_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.env_sampler) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.clamp_sampler) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&self.shadow_sampler) },
            ],
        });
        let sky_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("r3d.sky_bg"), layout: &self.sky_bgl, entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.frame_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&ibl.sky_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.env_sampler) },
            ],
        });
        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("r3d.composite_bg"), layout: &self.composite_bgl, entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.composite_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&targets.hdr_resolve_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&targets.overlay_2d_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.clamp_sampler) },
            ],
        });

        // Pure-Fate 4-tier frustum + pixel-footprint + horizon culling and static far-cascade caching
        let tan_hf = (camera.field_of_view_degrees.to_radians() * 0.5).tan();
        let vh = targets.render_height.max(1) as f64;
        let (cx, cy, cz) = (camera.position_x, camera.position_y, camera.position_z);
        let mut main_lod_ranges: Vec<[(u32, u32); 4]> = Vec::with_capacity(scene.batches.len());
        let mut c0_counts: Vec<u32> = Vec::with_capacity(scene.batches.len());
        let mut c1_counts: Vec<u32> = Vec::with_capacity(scene.batches.len());
        let mut tmp_inst: Vec<InstanceRaw> = Vec::new();
        for batch in &scene.batches {
            let codes = crate::cull_world_scene_4tier(&plan.view_projection, cx, cy, cz, tan_hf, vh, &batch.sphere_cx, &batch.sphere_cy, &batch.sphere_cz, &batch.sphere_r, 8.0, 18.0, 34.0, 125.0, 4.5);
            tmp_inst.clear();
            let mut ranges = [(0u32, 0u32); 4];
            for lod in 0..4usize {
                let start = tmp_inst.len() as u32;
                for (idx, &code) in codes.borrow().iter().enumerate() { if code == lod as i64 { tmp_inst.push(batch.instances[idx]); } }
                ranges[lod] = (start, tmp_inst.len() as u32);
            }
            if !tmp_inst.is_empty() { queue.write_buffer(&batch.instance_buffer, 0, bytemuck::cast_slice(&tmp_inst)); }
            main_lod_ranges.push(ranges);

            let vis0 = crate::cull_shadow_cascade_instances(&*c0_cols, cx, cy, cz, 9.0, 0.55, &batch.sphere_cx, &batch.sphere_cy, &batch.sphere_cz, &batch.sphere_r);
            tmp_inst.clear();
            for (idx, &v) in vis0.iter().enumerate() { if v != 0 { tmp_inst.push(batch.instances[idx]); } }
            if !tmp_inst.is_empty() { queue.write_buffer(&batch.shadow_c0_buffer, 0, bytemuck::cast_slice(&tmp_inst)); }
            c0_counts.push(tmp_inst.len() as u32);

            if refresh_c1 && scene.asset_cast_far_shadow.get(batch.asset_index).copied().unwrap_or(false) {
                let vis1 = crate::cull_shadow_cascade_instances(&*c1_cols, 0.0, 2.0, -8.0, 56.0, 1.20, &batch.sphere_cx, &batch.sphere_cy, &batch.sphere_cz, &batch.sphere_r);
                tmp_inst.clear();
                for (idx, &v) in vis1.iter().enumerate() { if v != 0 { tmp_inst.push(batch.instances[idx]); } }
                if !tmp_inst.is_empty() { queue.write_buffer(&batch.shadow_c1_buffer, 0, bytemuck::cast_slice(&tmp_inst)); }
                c1_counts.push(tmp_inst.len() as u32);
            } else { c1_counts.push(0); }
        }

        // Pass 1 & 2: Near dynamic shadow cascade + cached static far shadow cascade (LOD3)
        for cascade_index in 0..2 {
            if cascade_index == 1 && !refresh_c1 { continue; }
            let mut shadow_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(if cascade_index == 0 { "rdg.shadow_cascade_0" } else { "rdg.shadow_cascade_1" }),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.shadow_cascade_views[cascade_index],
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            shadow_pass.set_bind_group(0, &self.shadow_frame_bg, &[]);
            shadow_pass.set_bind_group(2, &self.cascade_bind_groups[cascade_index], &[]);
            for (bi, batch) in scene.batches.iter().enumerate() {
                let count = if cascade_index == 0 { c0_counts[bi] } else { c1_counts[bi] };
                if count == 0 { continue; }
                let asset = &scene.assets[batch.asset_index];
                let primitive = &asset.primitives[batch.primitive_index];
                let material = &asset.materials[primitive.material_index];
                let (idx_off, idx_cnt) = primitive.lod_ranges[3];
                if idx_cnt == 0 { continue; }
                shadow_pass.set_pipeline(if material.is_alpha_masked { &self.shadow_alpha_pipeline } else { &self.shadow_opaque_pipeline });
                shadow_pass.set_bind_group(1, &material.bind_group, &[]);
                shadow_pass.set_vertex_buffer(0, primitive.vertex_buffer.slice(..));
                shadow_pass.set_vertex_buffer(1, if cascade_index == 0 { batch.shadow_c0_buffer.slice(..) } else { batch.shadow_c1_buffer.slice(..) });
                shadow_pass.set_index_buffer(primitive.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                shadow_pass.draw_indexed(idx_off..idx_off + idx_cnt, 0, 0..count);
            }
        }

        // Pass 3: Main 1x HDR OpenPBR Scene + Sky pass (upscaled + RCAS-sharpened in Pass 4)
        {
            let mut main_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rdg.hdr_scene_main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.hdr_resolve_view, depth_slice: None, resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.05, g: 0.07, b: 0.09, a: 1.0 }), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });

            main_pass.set_bind_group(0, &frame_bg, &[]);
            main_pass.set_pipeline(&self.scene_opaque_pipeline);
            main_pass.set_bind_group(1, &scene.terrain_material.bind_group, &[]);
            main_pass.set_vertex_buffer(0, scene.terrain_primitive.vertex_buffer.slice(..));
            main_pass.set_vertex_buffer(1, scene.terrain_instance_buffer.slice(..));
            main_pass.set_index_buffer(scene.terrain_primitive.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            main_pass.draw_indexed(0..scene.terrain_primitive.index_count, 0, 0..1);

            if let (Some(massif_prim), Some(massif_mat)) = (&scene.massif_primitive, &scene.massif_material) {
                main_pass.set_bind_group(1, &massif_mat.bind_group, &[]);
                main_pass.set_vertex_buffer(0, massif_prim.vertex_buffer.slice(..));
                main_pass.set_vertex_buffer(1, scene.terrain_instance_buffer.slice(..));
                main_pass.set_index_buffer(massif_prim.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                main_pass.draw_indexed(0..massif_prim.index_count, 0, 0..1);
            }

            // Opaque scanned assets first (pure-Fate 4-tier LOD0/1/2/3)
            for (bi, batch) in scene.batches.iter().enumerate() {
                let asset = &scene.assets[batch.asset_index];
                let primitive = &asset.primitives[batch.primitive_index];
                let material = &asset.materials[primitive.material_index];
                if material.is_alpha_masked { continue; }
                let lods = main_lod_ranges[bi];
                if lods.iter().all(|&(s, e)| s == e) { continue; }
                main_pass.set_bind_group(1, &material.bind_group, &[]);
                main_pass.set_vertex_buffer(0, primitive.vertex_buffer.slice(..));
                main_pass.set_vertex_buffer(1, batch.instance_buffer.slice(..));
                main_pass.set_index_buffer(primitive.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                for lod in 0..4usize {
                    let (s, e) = lods[lod];
                    let (io, ic) = primitive.lod_ranges[lod];
                    if s < e && ic > 0 { main_pass.draw_indexed(io..io + ic, 0, s..e); }
                }
            }

            // Distance-boosted foliage pass (pure-Fate 4-tier LOD0/1/2/3)
            main_pass.set_pipeline(&self.scene_foliage_pipeline);
            for (bi, batch) in scene.batches.iter().enumerate() {
                let asset = &scene.assets[batch.asset_index];
                let primitive = &asset.primitives[batch.primitive_index];
                let material = &asset.materials[primitive.material_index];
                if !material.is_alpha_masked { continue; }
                let lods = main_lod_ranges[bi];
                if lods.iter().all(|&(s, e)| s == e) { continue; }
                main_pass.set_bind_group(1, &material.bind_group, &[]);
                main_pass.set_vertex_buffer(0, primitive.vertex_buffer.slice(..));
                main_pass.set_vertex_buffer(1, batch.instance_buffer.slice(..));
                main_pass.set_index_buffer(primitive.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                for lod in 0..4usize {
                    let (s, e) = lods[lod];
                    let (io, ic) = primitive.lod_ranges[lod];
                    if s < e && ic > 0 { main_pass.draw_indexed(io..io + ic, 0, s..e); }
                }
            }

            // HDR Equirectangular Sky Dome + volumetric Cascade clouds (rendered where depth == 1.0)
            main_pass.set_pipeline(&self.sky_pipeline);
            main_pass.set_bind_group(0, &sky_bg, &[]);
            main_pass.draw(0..3, 0..1);

            // Transparent alpha-blended physical flowing water pass (reveals submerged wet riverbed!)
            if let (Some(water_prim), Some(water_mat)) =
                (&scene.water_primitive, &scene.water_material)
            {
                main_pass.set_pipeline(&self.scene_water_pipeline);
                main_pass.set_bind_group(0, &frame_bg, &[]);
                main_pass.set_bind_group(1, &water_mat.bind_group, &[]);
                main_pass.set_vertex_buffer(0, water_prim.vertex_buffer.slice(..));
                main_pass.set_vertex_buffer(1, scene.terrain_instance_buffer.slice(..));
                main_pass.set_index_buffer(
                    water_prim.index_buffer.slice(..),
                    wgpu::IndexFormat::Uint32,
                );
                main_pass.draw_indexed(0..water_prim.index_count, 0, 0..1);
            }

            // Additive HDR volumetric campfire flames, glowing embers, and rising sparks
            if let (Some(cf_prim), Some(cf_mat)) =
                (&scene.campfire_primitive, &scene.campfire_material)
            {
                main_pass.set_pipeline(&self.scene_emissive_pipeline);
                main_pass.set_bind_group(0, &frame_bg, &[]);
                main_pass.set_bind_group(1, &cf_mat.bind_group, &[]);
                main_pass.set_vertex_buffer(0, cf_prim.vertex_buffer.slice(..));
                main_pass.set_vertex_buffer(1, scene.terrain_instance_buffer.slice(..));
                main_pass.set_index_buffer(
                    cf_prim.index_buffer.slice(..),
                    wgpu::IndexFormat::Uint32,
                );
                main_pass.draw_indexed(0..cf_prim.index_count, 0, 0..1);
            }
        }

        // Pass 4: Final AgX Filmic Tonemap + Vello 2D Vector HUD Composite
        {
            let mut composite_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rdg.agx_vello_composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: output_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            composite_pass.set_pipeline(&self.composite_pipeline);
            composite_pass.set_bind_group(0, &composite_bg, &[]);
            composite_pass.draw(0..3, 0..1);
        }
    }
}
