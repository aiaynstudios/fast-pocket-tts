//! Pocket TTS server on ONNX Runtime. HTTP API: see server.rs. Binds 127.0.0.1 only.
use anyhow::{bail, Context, Result};
use fast_pocket_tts::{engine::Engine, server::{trim, Server}};
use std::net::{Ipv4Addr, TcpListener};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const HELP: &str = "fast-pocket-tts [--bundle models/english] [--voices voices] [--default-voice alba] [--precision int8|fp32] [--port 8811] [--temp 0.3] [--seed N]";

fn main() -> Result<()> {
    let t0 = Instant::now();
    let (mut bundle, mut voices, mut default) = (PathBuf::from("models/english"), PathBuf::from("voices"), "alba".to_string());
    let (mut int8, mut port, mut temp, mut seed) = (true, 8811u16, 0.3f32, None);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--help" || a == "-h" {
            println!("{HELP}");
            return Ok(());
        }
        let v = args.next().with_context(|| format!("{a} needs a value\n{HELP}"))?;
        match a.as_str() {
            "--bundle" => bundle = PathBuf::from(v),
            "--voices" => voices = PathBuf::from(v),
            "--default-voice" => default = v,
            "--precision" => int8 = match v.as_str() { "int8" => true, "fp32" => false, _ => bail!("precision is fp32 or int8") },
            "--port" => port = v.parse()?,
            "--temp" => temp = v.parse::<f32>()?.max(0.0),
            "--seed" => seed = Some(v.parse()?),
            _ => bail!("unknown option {a}\n{HELP}"),
        }
    }
    // Bind first, so a second copy fails at once instead of after loading the model.
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).with_context(|| format!("port {port}"))?;
    let engine = Engine::load(&bundle, int8, temp, seed)?;
    let (name, rate) = (engine.name.clone(), engine.rate);
    let server = Server::new(engine, voices, &default, Duration::from_secs(30))?;
    trim();
    eprintln!("ready on 127.0.0.1:{port}, {name}, loaded in {:.2}s, rate {rate}", t0.elapsed().as_secs_f64());
    server.run(listener);
    Ok(())
}
