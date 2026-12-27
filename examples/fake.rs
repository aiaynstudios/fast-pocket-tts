//! The real HTTP server around a fake model, for tests/: no weights, no CPU load.
//! fake VOICES_DIR TIMEOUT_SECONDS. Prints "port N", then "load FILE", "say FILE TEXT" and "step" as they happen.
//! In a text, "#N" makes N chunks, and BOOM, MIDFAIL and BIG do what they say.
use anyhow::{bail, Result};
use fast_pocket_tts::server::{Server, Sink, Synth};
use std::path::Path;
use std::time::Duration;

struct Fake;

impl Synth for Fake {
    type Voice = String;

    fn rate(&self) -> u32 {
        24000
    }

    fn load_voice(&self, path: &Path) -> Result<String> {
        std::thread::sleep(Duration::from_millis(50));
        if std::fs::read(path)? == b"broken" {
            bail!("bad header");
        }
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        println!("load {name}");
        Ok(name)
    }

    fn plan(&self, _: &String, text: &str) -> Result<Vec<String>> {
        Ok(text.split('|').map(|s| s.trim().replace('\n', " ")).collect())
    }

    fn speak(&self, voice: &String, text: &str, _: usize, sink: Sink) -> Result<bool> {
        if text.starts_with("BOOM") {
            bail!("Text prompt cannot be empty");
        }
        println!("say {voice} {text}");
        let n = text.split('#').nth(1).and_then(|s| s.parse().ok()).unwrap_or(3);
        for i in 0..n {
            std::thread::sleep(Duration::from_millis(20));
            println!("step");
            if i == 2 && text.contains("MIDFAIL") {
                bail!("mid");
            }
            if !sink(&vec![0.25; if text.contains("BIG") { 200_000 } else { 1920 }]) {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let server = Server::new(Fake, a[1].clone().into(), "alba", Duration::from_secs(a[2].parse()?))?;
    println!("port {port}");
    server.run(listener);
    Ok(())
}
