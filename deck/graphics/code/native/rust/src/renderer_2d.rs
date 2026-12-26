use anyhow::Result;
use peniko::kurbo::{Affine, Circle, Line, Point, Rect, RoundedRect, Stroke};
use peniko::{Blob, Color, Fill, FontData};
use skrifa::raw::FileRef;
use skrifa::MetadataProvider;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;
use vello::{AaConfig, AaSupport, Glyph, RenderParams, Renderer, RendererOptions, Scene};

pub struct HudTelemetry<'a> {
    pub preset_name: &'a str,
    pub fps: f32,
    pub frame_ms: f32,
    pub width: u32,
    pub height: u32,
    pub yaw_radians: f32,
}

/// GPU Compute 2D Vector + CrowMark Typography overlay powered by Vello 0.12
/// sharing the exact same `wgpu::Device` and `wgpu::Queue` as the 3D engine.
pub struct VelloOverlayRenderer {
    renderer: Renderer,
    scene: Scene,
    font_data: Option<FontData>,
}

impl VelloOverlayRenderer {
    pub fn new(device: &wgpu::Device, crowmark_font_path: &Path) -> Result<Self> {
        let renderer = Renderer::new(
            device,
            RendererOptions {
                use_cpu: false,
                antialiasing_support: AaSupport::area_only(),
                num_init_threads: NonZeroUsize::new(1),
                pipeline_cache: None,
            },
        )
        .map_err(|error| anyhow::anyhow!("Initialize Vello 2D renderer: {error}"))?;
        let font_data = std::fs::read(crowmark_font_path)
            .ok()
            .map(|bytes| FontData::new(Blob::new(Arc::new(bytes)), 0));
        Ok(Self { renderer, scene: Scene::new(), font_data })
    }

    fn draw_text_line(&mut self, text: &str, x: f64, baseline_y: f64, font_size: f32, color: Color) {
        let Some(ref font) = self.font_data else { return; };
        let Ok(file_ref) = FileRef::new(font.data.as_ref()) else { return; };
        let font_ref = match file_ref {
            FileRef::Font(f) => f,
            FileRef::Collection(c) => match c.get(font.index) { Ok(f) => f, Err(_) => return },
        };
        let charmap = font_ref.charmap();
        let glyph_metrics = font_ref.glyph_metrics(skrifa::instance::Size::new(font_size), skrifa::instance::LocationRef::default());
        let mut cursor_x = x as f32;
        let mut glyphs = Vec::with_capacity(text.len());
        for ch in text.chars() {
            let gid = charmap.map(ch).unwrap_or_default();
            let advance = glyph_metrics.advance_width(gid).unwrap_or(font_size * 0.5);
            glyphs.push(Glyph { id: gid.to_u32(), x: cursor_x, y: baseline_y as f32 });
            cursor_x += advance;
        }
        self.scene.draw_glyphs(font).font_size(font_size).brush(color).draw(Fill::NonZero, glyphs.into_iter());
    }

    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        telemetry: &HudTelemetry<'_>,
    ) -> Result<()> {
        self.scene.reset();
        let layout = crate::build_hud_layout(
            telemetry.preset_name,
            telemetry.fps as f64,
            telemetry.frame_ms as f64,
            telemetry.width as i64,
            telemetry.height as i64,
            telemetry.yaw_radians as f64,
        )
        .map_err(|e| anyhow::anyhow!("HUD layout failed: {e:?}"))?;

        let top_pill = RoundedRect::from_rect(
            Rect::new(layout.top_pill_left, layout.top_pill_top, layout.top_pill_right, layout.top_pill_bottom),
            layout.top_pill_radius,
        );
        self.scene.fill(Fill::NonZero, Affine::IDENTITY, Color::from_rgba8(14, 15, 18, 198), None, &top_pill);
        self.scene.stroke(&Stroke::new(1.0), Affine::IDENTITY, Color::from_rgba8(244, 244, 248, 34), None, &top_pill);
        self.scene.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            Color::from_rgba8(52, 211, 153, 245),
            None,
            &Circle::new((layout.indicator_center_x, layout.indicator_center_y), layout.indicator_radius),
        );
        self.draw_text_line(&layout.title_text, layout.title_x, layout.title_baseline_y, layout.title_font_size as f32, Color::from_rgba8(248, 250, 252, 245));
        self.draw_text_line(&layout.stats_text, layout.stats_x, layout.stats_baseline_y, layout.stats_font_size as f32, Color::from_rgba8(180, 188, 198, 225));

        let center = (layout.compass_center_x, layout.compass_center_y);
        let center_pt = Point::new(layout.compass_center_x, layout.compass_center_y);
        let compass = Circle::new(center, layout.compass_radius);
        self.scene.fill(Fill::NonZero, Affine::IDENTITY, Color::from_rgba8(14, 15, 18, 185), None, &compass);
        self.scene.stroke(&Stroke::new(1.2), Affine::IDENTITY, Color::from_rgba8(244, 244, 248, 42), None, &compass);
        self.scene.stroke(&Stroke::new(2.2), Affine::IDENTITY, Color::from_rgba8(52, 211, 153, 245), None, &Line::new(center_pt, Point::new(layout.north_x, layout.north_y)));
        self.scene.stroke(&Stroke::new(1.5), Affine::IDENTITY, Color::from_rgba8(161, 161, 170, 180), None, &Line::new(center_pt, Point::new(layout.south_x, layout.south_y)));
        self.scene.fill(Fill::NonZero, Affine::IDENTITY, Color::from_rgba8(248, 250, 252, 245), None, &Circle::new(center, layout.compass_hub_radius));

        let hint_rect = RoundedRect::from_rect(
            Rect::new(layout.hint_pill_left, layout.hint_pill_top, layout.hint_pill_right, layout.hint_pill_bottom),
            layout.hint_pill_radius,
        );
        self.scene.fill(Fill::NonZero, Affine::IDENTITY, Color::from_rgba8(14, 15, 18, 178), None, &hint_rect);
        self.draw_text_line(&layout.hint_text, layout.hint_x, layout.hint_baseline_y, layout.hint_font_size as f32, Color::from_rgba8(212, 216, 224, 220));

        self.renderer
            .render_to_texture(
                device,
                queue,
                &self.scene,
                target_view,
                &RenderParams {
                    base_color: Color::TRANSPARENT,
                    width: telemetry.width,
                    height: telemetry.height,
                    antialiasing_method: AaConfig::Area,
                },
            )
            .map_err(|error| anyhow::anyhow!("Vello render_to_texture failed: {error}"))?;
        Ok(())
    }
}
