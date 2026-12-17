//! Voxel models in local coordinates. Intersect the original grid in each
//! moving frame, retaining true silhouettes, shadows and water reflections.
use super::{Scene, Studio, Vec3, V};

pub struct Actor {
    pub model: Scene,
    origin: V,
    axes: [V; 3],
    pitch: f32,
    lo: V,
    hi: V,
}

impl Actor {
    pub fn load(path: &str, stage: &Scene, mood: &str) -> Self {
        let (a, b, c) = super::axes(0., 0.);
        let mut model = Scene::load(path, a, b, c, 1., false);
        assert!(model.data.is_empty() && !model.packed.is_empty());
        let palette: Vec<_> = model
            .color
            .chunks_exact(256)
            .map(|bank| {
                stage
                    .color
                    .chunks_exact(256)
                    .position(|v| v == bank)
                    .expect("unknown actor palette")
            })
            .collect();
        for paint in &mut model.packed {
            if *paint > 0 {
                *paint = (*paint & 255) + ((palette[*paint as usize / 256] as u16) << 8);
            }
        }
        model.color = stage.color.clone();
        if stage.studio.is_some() {
            model.studio = Some(Studio::new(&model, mood));
        }
        let m = model.size / 8;
        let mut start = [m; 3];
        let mut stop = [0; 3];
        for (i, &n) in model.bricks.iter().enumerate() {
            if n == 0 {
                continue;
            }
            for (k, w) in [i / m / m, i / m % m, i % m].iter().enumerate() {
                start[k] = start[k].min(*w);
                stop[k] = stop[k].max(w + 1);
            }
        }
        let lo = Vec3(
            (start[0] * 8) as f32,
            (start[1] * 8) as f32,
            (start[2] * 8) as f32,
        );
        let hi = Vec3(
            (stop[0] * 8) as f32,
            (stop[1] * 8) as f32,
            (stop[2] * 8) as f32,
        );
        Self {
            model,
            origin: V::default(),
            axes: [a, b, c],
            pitch: 1.,
            lo,
            hi,
        }
    }

    pub fn place(&mut self, q: &[f32]) {
        let v = |j: usize| Vec3(q[j], q[j + 1], q[j + 2]);
        self.origin = v(0);
        // A prop may be cut from finer voxels. Keep ray directions unit
        // length in both charts, converting distances at their boundary.
        let step = v(3).dot(v(3)).sqrt();
        self.pitch = if (step - 1.).abs() < 1e-6 { 1. } else { step };
        self.axes = [v(3), v(6), v(9)].map(|a| a * self.pitch.recip());
    }

    fn local(&self, v: V) -> V {
        Vec3(
            v.dot(self.axes[0]),
            v.dot(self.axes[1]),
            v.dot(self.axes[2]),
        )
    }
    fn world(&self, v: V) -> V {
        self.axes[0] * v.0 + self.axes[1] * v.1 + self.axes[2] * v.2
    }
    pub fn convert(&self, p: V, n: V) -> (V, V) {
        let d = self.local(n);
        // A world-space normal has already been turned once. Remove
        // rotation roundoff to recover its unique local face index.
        (
            self.local(p - self.origin) * self.pitch.recip(),
            Vec3(d.0.round(), d.1.round(), d.2.round()),
        )
    }
    pub fn point(&self, p: V) -> V {
        self.origin + self.world(p) * self.pitch
    }

    pub fn hit(&self, o: V, d: V, far: f32, stop: u8) -> Option<(u16, f32, V)> {
        let (p, v) = (
            self.local(o - self.origin) * self.pitch.recip(),
            self.local(d),
        );
        let far = far / self.pitch;
        let mut a = 0f32;
        let mut b = far;
        for (x, y, r, s) in [
            (p.0, v.0, self.lo.0, self.hi.0),
            (p.1, v.1, self.lo.1, self.hi.1),
            (p.2, v.2, self.lo.2, self.hi.2),
        ] {
            let inv = if y.abs() < 1e-12 { 1e25 } else { y.recip() };
            let u = (r - x) * inv;
            let w = (s - x) * inv;
            a = a.max(u.min(w));
            b = b.min(u.max(w));
            if a >= b {
                return None;
            }
        }
        self.model
            .local_hit(p, v, far, stop)
            .map(|(id, length, n)| (id, length * self.pitch, self.world(n)))
    }
}

impl Scene {
    pub fn closest(
        &self,
        o: V,
        d: V,
        limit: f32,
        last: u8,
    ) -> Option<(u16, f32, V, Option<&Actor>)> {
        let mut first = self
            .local_hit(o, d, limit, last)
            .map(|(c, t, n)| (c, t, n, None));
        let mut far = first.map_or(limit, |x| x.1);
        for actor in &self.actors {
            if let Some((c, t, n)) = actor.hit(o, d, far, last) {
                if t < far {
                    far = t;
                    first = Some((c, t, n, Some(actor)));
                }
            }
        }
        first
    }

    pub fn hit(&self, o: V, d: V, limit: f32, last: u8) -> Option<(u16, f32, V)> {
        if self.actors.is_empty() {
            return self.local_hit(o, d, limit, last);
        }
        self.closest(o, d, limit, last)
            .map(|(c, t, n, _)| (c, t, n))
    }

    pub fn lamp(&self, actor: Option<&Actor>, p: V, n: V) -> f32 {
        let (scene, face, normal) = if let Some(item) = actor {
            let (a, b) = item.convert(p, n);
            (&item.model, a, b)
        } else {
            (self, p, n)
        };
        scene
            .studio
            .as_ref()
            .map_or(0., |studio| studio.sample(scene, face, normal))
    }
}
