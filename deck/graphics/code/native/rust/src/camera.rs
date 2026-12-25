use glam::{Mat4, Vec3};

#[derive(Clone, Debug)]
pub struct CameraPreset {
    pub name: String,
    pub position: Vec3,
    pub target: Vec3,
    pub fov_degrees: f32,
}

#[derive(Clone, Debug)]
pub struct CameraKeyframe {
    pub time_normalized: f32,
    pub stage_name: String,
    pub position: Vec3,
    pub target: Vec3,
    pub fov_degrees: f32,
}

#[derive(Clone, Debug)]
pub struct InteractiveCamera {
    pub position: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_degrees: f32,
    pub near: f32,
    pub far: f32,
    pub active_preset_name: String,
    pub move_forward: bool,
    pub move_backward: bool,
    pub move_left: bool,
    pub move_right: bool,
    pub move_up: bool,
    pub move_down: bool,
    pub sprint: bool,
}

impl InteractiveCamera {
    pub fn from_preset(preset: &CameraPreset) -> Self {
        let mut camera = Self {
            position: preset.position,
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: preset.fov_degrees,
            near: 0.03,
            far: 12000.0,
            active_preset_name: preset.name.clone(),
            move_forward: false,
            move_backward: false,
            move_left: false,
            move_right: false,
            move_up: false,
            move_down: false,
            sprint: false,
        };
        camera.look_at(preset.target);
        camera
    }

    pub fn look_at(&mut self, target: Vec3) {
        let dir = (target - self.position).normalize_or_zero();
        if dir.length_squared() > 1e-6 {
            self.yaw = dir.z.atan2(dir.x);
            self.pitch = dir.y.clamp(-0.99, 0.99).asin();
        }
    }

    pub fn apply_preset(&mut self, preset: &CameraPreset) {
        self.position = preset.position;
        self.fov_degrees = preset.fov_degrees;
        self.active_preset_name = preset.name.to_string();
        self.look_at(preset.target);
    }

    pub fn forward(&self) -> Vec3 {
        let cos_pitch = self.pitch.cos();
        Vec3::new(
            self.yaw.cos() * cos_pitch,
            self.pitch.sin(),
            self.yaw.sin() * cos_pitch,
        )
        .normalize()
    }

    pub fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Y).normalize_or_zero()
    }

    pub fn rotate(&mut self, delta_x: f32, delta_y: f32) {
        let sensitivity = 0.0038;
        self.yaw += delta_x * sensitivity;
        self.pitch = (self.pitch - delta_y * sensitivity).clamp(-1.42, 1.42);
    }

    pub fn zoom(&mut self, scroll_delta: f32) {
        let step = scroll_delta * 0.45;
        self.position += self.forward() * step;
    }

    pub fn step_keyboard(&mut self, delta_seconds: f32, terrain_height_at: impl Fn(f32, f32) -> f32) {
        let mut direction = Vec3::ZERO;
        let forward = self.forward();
        let right = self.right();

        if self.move_forward {
            direction += forward;
        }
        if self.move_backward {
            direction -= forward;
        }
        if self.move_right {
            direction += right;
        }
        if self.move_left {
            direction -= right;
        }
        if self.move_up {
            direction += Vec3::Y;
        }
        if self.move_down {
            direction -= Vec3::Y;
        }

        if direction.length_squared() > 1e-6 {
            let speed = if self.sprint { 6.5 } else { 2.6 };
            self.position += direction.normalize() * speed * delta_seconds;
            let min_height = terrain_height_at(self.position.x, self.position.z) + 0.14;
            if self.position.y < min_height {
                self.position.y = min_height;
            }
        }
    }

    pub fn view_matrix(&self) -> Mat4 {
        let t = self.position + self.forward();
        let cols = crate::compute_camera_look_at(
            self.position.x as f64, self.position.y as f64, self.position.z as f64,
            t.x as f64, t.y as f64, t.z as f64, 0.0, 1.0, 0.0,
        );
        let c = cols.borrow();
        let mut arr = [0.0f32; 16];
        for i in 0..16 { arr[i] = c.get(i).copied().unwrap_or(0.0) as f32; }
        Mat4::from_cols_array(&arr)
    }

    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        let cols = crate::compute_camera_perspective(
            self.fov_degrees as f64, aspect.max(0.1) as f64, self.near as f64, self.far as f64,
        );
        let c = cols.borrow();
        let mut arr = [0.0f32; 16];
        for i in 0..16 { arr[i] = c.get(i).copied().unwrap_or(0.0) as f32; }
        Mat4::from_cols_array(&arr)
    }

    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        self.projection_matrix(aspect) * self.view_matrix()
    }

    /// Evaluates a C2 Catmull-Rom cinema spline from pure-Fate world keyframes.
    pub fn evaluate_keyframes(keys: &[CameraKeyframe], t_normalized: f32) -> Self {
        let t = t_normalized.clamp(0.0, 1.0);
        if keys.is_empty() {
            return Self::from_preset(&CameraPreset { name: "Default".to_string(), position: Vec3::new(0.0, 2.0, 8.0), target: Vec3::ZERO, fov_degrees: 45.0 });
        }
        if keys.len() == 1 {
            return Self::from_preset(&CameraPreset { name: keys[0].stage_name.clone(), position: keys[0].position, target: keys[0].target, fov_degrees: keys[0].fov_degrees });
        }
        let mut seg = 0usize;
        while seg + 1 < keys.len() - 1 && t > keys[seg + 1].time_normalized { seg += 1; }
        let (k0, k1, k2, k3) = (&keys[seg.saturating_sub(1)], &keys[seg], &keys[(seg + 1).min(keys.len() - 1)], &keys[(seg + 2).min(keys.len() - 1)]);
        let u = ((t - k1.time_normalized) / (k2.time_normalized - k1.time_normalized).max(1e-4)).clamp(0.0, 1.0);
        let (u2, u3) = (u * u, u * u * u);
        let cm = |p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3| 0.5 * ((2.0 * p1) + (-p0 + p2) * u + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3);
        let cmf = |p0: f32, p1: f32, p2: f32, p3: f32| 0.5 * ((2.0 * p1) + (-p0 + p2) * u + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3);
        Self::from_preset(&CameraPreset {
            name: k1.stage_name.clone(),
            position: cm(k0.position, k1.position, k2.position, k3.position),
            target: cm(k0.target, k1.target, k2.target, k3.target),
            fov_degrees: cmf(k0.fov_degrees, k1.fov_degrees, k2.fov_degrees, k3.fov_degrees).clamp(28.0, 56.0),
        })
    }
}
