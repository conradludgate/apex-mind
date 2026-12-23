//! Offscreen observation probe for TMNF-C viewer scenes.
use serde::Deserialize;
use std::{fs, path::Path, sync::mpsc};
use wgpu::{self as gpu, util::DeviceExt};

mod imitation;
mod live;
mod mesh;
mod policy;

const WIDTH: u32 = 320;
const HEIGHT: u32 = 180;
const COLOR: gpu::TextureFormat = gpu::TextureFormat::Rgba8Unorm;
const DEPTH: gpu::TextureFormat = gpu::TextureFormat::Depth32Float;

#[derive(Deserialize)]
struct Scene {
    version: u32,
    track: mesh::Track,
    lap: Lap,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Lap {
    tick_ms: u32,
    finish_time_ms: u32,
    ticks: Vec<Vec<f32>>,
}

type RenderResult<T> = Result<T, Box<dyn std::error::Error>>;

fn poses(scene: &Scene, times: &[usize]) -> RenderResult<Vec<(usize, [f32; 8])>> {
    if scene.version != 3
        || scene.lap.tick_ms != 10
        || scene.lap.finish_time_ms != 24540
        || scene.lap.ticks.len() != 2455
    {
        return Err("expected TMNF-C v3 scene with the fastest A01 ghost".into());
    }
    let mut frames = Vec::with_capacity(times.len());
    for &ms in times {
        if ms % 10 != 0 || ms / 10 >= scene.lap.ticks.len() {
            return Err(format!("{ms} ms is outside the replay or between 10 ms ticks").into());
        }
        // The exporter stores the pose before each tick, in scalar-first quaternion order.
        let [_, x, y, z, w, i, j, k, ..] = scene.lap.ticks[ms / 10][..] else {
            return Err(format!("missing car pose at {ms} ms").into());
        };
        frames.push((ms, [x, y, z, 1., i, j, k, w]));
    }
    Ok(frames)
}

fn main() -> RenderResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../local/a01");
    if args == ["--school-reference"] {
        return live::school_reference(&dir);
    }
    if args.first().is_some_and(|s| s == "--challenge") {
        return live::challenge(&dir, &args[1..]);
    }
    if args.first().is_some_and(|s| s == "--recovery") {
        return live::recovery(&dir, &args[1..]);
    }
    if args.first().is_some_and(|s| s == "--trial") {
        return live::trial(&dir, &args[1..]);
    }
    if args.first().is_some_and(|s| s == "--experience") {
        return live::experience(&dir, &args[1..]);
    }
    if args.first().is_some_and(|s| s == "--practice") {
        return live::practice(&dir, &args[1..]);
    }
    if args.first().is_some_and(|s| s == "--evaluate") {
        return live::evaluate(&dir, &args[1..]);
    }
    if let [command, mode, map] = args.as_slice()
        && command == "--dataset"
        && matches!(mode.as_str(), "--multi" | "--pool" | "--intent")
    {
        return live::multi(&dir, map, mode);
    }
    if args == ["--dataset"] {
        let names = (0..4).map(|i| format!("ghost-{i}")).collect::<Vec<_>>();
        return live::dataset(&dir, &names);
    }
    if args == ["--dataset", "--tmx"] {
        let names = include_str!("../../smoke/a01-tmx.txt")
            .lines()
            .map(|line| {
                let (id, _) = line.split_once(' ').expect("replay id and finish time");
                format!("tmx/{id}")
            })
            .collect::<Vec<_>>();
        return live::dataset(&dir, &names);
    }
    if args.first().is_some_and(|s| s == "--drive") {
        return live::drive(&dir, &args[1..]);
    }
    let times = match args.as_slice() {
        [] => vec![0, 5000, 9000, 16000, 22000],
        [arg] if arg == "--lap" => (0..=24540).step_by(20).collect(),
        _ => args
            .iter()
            .map(|arg| arg.parse::<usize>())
            .collect::<Result<Vec<_>, _>>()?,
    };
    let scene: Scene = serde_json::from_slice(
        &fs::read(dir.join("scene.json"))
            .map_err(|e| format!("{e}. Run crates/trackmania/smoke/run.sh --scene first"))?,
    )?;
    let frames = poses(&scene, &times)?;
    let vertices = scene.track.vertices()?;
    let output = dir.canonicalize()?.join("frames");
    fs::create_dir_all(&output)?;
    let render = renderer(&vertices, false)?;
    for (ms, camera) in frames {
        let path = output.join(format!("{ms:05}.png"));
        save(&path, &render(&camera)?)?;
        println!("{}", path.display());
    }
    Ok(())
}

fn save(path: &Path, pixels: &[u8]) -> RenderResult<()> {
    let mut png = png::Encoder::new(fs::File::create(path)?, WIDTH, HEIGHT);
    png.set_color(png::ColorType::Rgba);
    png.set_compression(png::Compression::Fast);
    let mut writer = png.write_header()?;
    writer.write_image_data(pixels)?;
    writer.finish()?;
    Ok(())
}

fn renderer(
    vertices: &[[f32; 4]],
    elevated: bool,
) -> RenderResult<impl Fn(&[f32; 8]) -> RenderResult<Vec<u8>>> {
    camera_renderer(vertices, elevated, 0.)
}

fn camera_renderer(
    vertices: &[[f32; 4]],
    elevated: bool,
    pitch: f64,
) -> RenderResult<impl Fn(&[f32; 8]) -> RenderResult<Vec<u8>>> {
    let count = vertices.len() as u32;
    let instance = gpu::Instance::new(gpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    eprintln!("Rendering with {}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))?;
    let shader = device.create_shader_module(gpu::include_wgsl!("scene.wgsl"));
    let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("A01 chase camera"),
        layout: None,
        vertex: gpu::VertexState {
            module: &shader,
            entry_point: None,
            compilation_options: gpu::PipelineCompilationOptions {
                constants: &[("elevated", f64::from(elevated)), ("pitch", pitch)],
                ..Default::default()
            },
            buffers: &[Some(gpu::VertexBufferLayout {
                array_stride: 16,
                step_mode: gpu::VertexStepMode::Vertex,
                attributes: &gpu::vertex_attr_array![0 => Float32x4],
            })],
        },
        primitive: Default::default(),
        depth_stencil: Some(gpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(true),
            depth_compare: Some(gpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: gpu::MultisampleState {
            count: 4,
            ..Default::default()
        },
        fragment: Some(gpu::FragmentState {
            module: &shader,
            entry_point: None,
            compilation_options: Default::default(),
            targets: &[Some(COLOR.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let geometry = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
        label: Some("scene"),
        contents: bytemuck::cast_slice(vertices),
        usage: gpu::BufferUsages::VERTEX,
    });
    let pose = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("car pose"),
        size: 32,
        usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind = device.create_bind_group(&gpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[gpu::BindGroupEntry {
            binding: 0,
            resource: pose.as_entire_binding(),
        }],
    });
    let size = gpu::Extent3d {
        width: WIDTH,
        height: HEIGHT,
        depth_or_array_layers: 1,
    };
    let texture = |format, usage, sample_count| {
        device.create_texture(&gpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count,
            dimension: gpu::TextureDimension::D2,
            format,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT | usage,
            texture_binding_view_dimension: None,
            view_formats: &[],
        })
    };
    let color = texture(COLOR, gpu::TextureUsages::COPY_SRC, 1);
    let view = color.create_view(&Default::default());
    let multisampled =
        texture(COLOR, gpu::TextureUsages::empty(), 4).create_view(&Default::default());
    let depth = texture(DEPTH, gpu::TextureUsages::empty(), 4).create_view(&Default::default());
    const ROW: u32 = WIDTH * 4;
    const {
        assert!(ROW.is_multiple_of(gpu::COPY_BYTES_PER_ROW_ALIGNMENT));
    }
    let readback = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("pixels"),
        size: u64::from(ROW * HEIGHT),
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    Ok(move |camera: &[f32; 8]| {
        queue.write_buffer(&pose, 0, bytemuck::cast_slice(camera));
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                color_attachments: &[Some(gpu::RenderPassColorAttachment {
                    view: &multisampled,
                    depth_slice: None,
                    resolve_target: Some(&view),
                    ops: gpu::Operations::default(),
                })],
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Clear(1.),
                        store: gpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.set_vertex_buffer(0, geometry.slice(..));
            pass.draw(0..count, 0..1);
        }
        encoder.copy_texture_to_buffer(
            color.as_image_copy(),
            gpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: gpu::TexelCopyBufferLayout {
                    bytes_per_row: Some(ROW),
                    ..Default::default()
                },
            },
            size,
        );
        queue.submit([encoder.finish()]);
        let (send, recv) = mpsc::channel();
        readback.map_async(gpu::MapMode::Read, .., move |result| {
            let _ = send.send(result);
        });
        device.poll(gpu::PollType::wait_indefinitely())?;
        recv.recv()??;
        let pixels = readback.get_mapped_range(..)?.to_vec();
        readback.unmap();
        Ok(pixels)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pose_selection_includes_spawn_and_finish() {
        let track = serde_json::from_str(r#"{"positions":[],"indices":[],"groups":[]}"#).unwrap();
        let mut ticks = vec![vec![]; 2455];
        ticks[0] = vec![10., 1., 2., 3., 1., 0., 0., 0.];
        ticks[2454] = vec![24540., 4., 5., 6., 0., 0., 1., 0.];
        let scene = Scene {
            version: 3,
            track,
            lap: Lap {
                tick_ms: 10,
                finish_time_ms: 24540,
                ticks,
            },
        };
        let samples = poses(&scene, &[0, 24540]).unwrap();
        assert_eq!(samples[0].1, [1., 2., 3., 1., 0., 0., 0., 1.]);
        assert_eq!(samples[1].1, [4., 5., 6., 1., 0., 1., 0., 0.]);
        assert!(poses(&scene, &[1]).is_err());
        assert!(poses(&scene, &[24550]).is_err());
        assert!(poses(&scene, &[10]).is_err());
    }
}
