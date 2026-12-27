//! The HTTP side, for any `Synth` (the tests use a fake one).
//!
//! POST /speak   body: text (utf-8)  -> audio/wav, mono int16
//! POST /stream  body: text (utf-8)  -> raw int16 mono PCM, chunked as it is generated
//! GET  /health                      -> {"ok": true, ...}
//! Header X-Voice: a voice in the voices folder, with or without ".safetensors" (default: --default-voice).
//! One that is not there falls back to the default, because a stale setting must not mean silence; the answer's
//! X-Voice says which spoke.
//! Mood tags in the text pick the mood voices, see `mood`.
//!
//! One generation at a time: live streams before whole files, each in arrival order. A file gives way between
//! its sentences. Work stops when the listener leaves.
use anyhow::{Context, Result};
use serde_json::json;
use std::collections::{BTreeSet, HashMap};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

use crate::mood;

/// Hermes sends up to 4000 characters a call, and more for plugin media.
const MAX_CHARS: usize = 20_000;

/// Takes audio as it is made; returns false to stop.
pub type Sink<'a> = &'a mut (dyn FnMut(&[f32]) -> bool + Send);

pub trait Synth: Send + Sync + 'static {
    type Voice: Send + Sync;
    fn rate(&self) -> u32;
    fn load_voice(&self, path: &Path) -> Result<Self::Voice>;
    /// Cut `text` into parts that `speak` takes one at a time. Must not wait for a running `speak`.
    fn plan(&self, voice: &Self::Voice, text: &str) -> Result<Vec<String>>;
    /// `batch`: least number of 80 ms frames per decoder call after the first (1 = lowest delay).
    /// Returns false when the sink stopped it.
    fn speak(&self, voice: &Self::Voice, part: &str, batch: usize, sink: Sink) -> Result<bool>;
}

/// A panic in one request must not take the server down with a poisoned lock.
pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Hand freed model buffers back to the system; glibc would keep them.
pub fn trim() {
    #[cfg(target_env = "gnu")]
    unsafe {
        libc::malloc_trim(0);
    }
}

type Ticket = (u8, u64);

#[derive(Default)]
struct Turns {
    queue: Mutex<Queue>,
    changed: Condvar,
}

#[derive(Default)]
struct Queue {
    waiting: BTreeSet<Ticket>,
    issued: u64,
    busy: bool,
}

/// A place in the queue, given up when dropped.
struct Place<'a>(&'a Turns, Ticket);

struct Turn<'a>(&'a Turns);

impl Turns {
    /// Lower `priority` goes first.
    fn place(&self, priority: u8) -> Place<'_> {
        let mut q = lock(&self.queue);
        q.issued += 1;
        let t = (priority, q.issued);
        q.waiting.insert(t);
        Place(self, t)
    }

    fn idle(&self) -> bool {
        let q = lock(&self.queue);
        !q.busy && q.waiting.is_empty()
    }
}

impl Place<'_> {
    /// Wait for the voice. Can be called again: the place in the queue stays.
    fn turn(&self) -> Turn<'_> {
        let mut q = lock(&self.0.queue);
        while q.busy || q.waiting.first() != Some(&self.1) {
            q = self.0.changed.wait(q).unwrap_or_else(|e| e.into_inner());
        }
        q.busy = true;
        Turn(self.0)
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        lock(&self.0.queue).waiting.remove(&self.1);
        self.0.changed.notify_all();
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        lock(&self.0.queue).busy = false;
        self.0.changed.notify_all();
    }
}

type Cache<V> = HashMap<String, (SystemTime, Arc<V>)>;

pub struct Server<S: Synth> {
    synth: S,
    voices: PathBuf,
    default: String,
    timeout: Duration,
    cache: Mutex<Cache<S::Voice>>,
    turns: Turns,
}

struct Request {
    method: String,
    path: String,
    headers: HashMap<String, String>,
}

struct Part<V> {
    voice: Arc<V>,
    text: String,
}

fn to_pcm(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()).collect()
}

fn wav(rate: u32, pcm: &[u8]) -> Vec<u8> {
    let n = pcm.len() as u32;
    let mut w = Vec::with_capacity(44 + pcm.len());
    w.extend(b"RIFF");
    w.extend((36 + n).to_le_bytes());
    w.extend(b"WAVEfmt ");
    w.extend(16u32.to_le_bytes());
    w.extend(1u16.to_le_bytes());
    w.extend(1u16.to_le_bytes());
    w.extend(rate.to_le_bytes());
    w.extend((rate * 2).to_le_bytes());
    w.extend(2u16.to_le_bytes());
    w.extend(16u16.to_le_bytes());
    w.extend(b"data");
    w.extend(n.to_le_bytes());
    w.extend(pcm);
    w
}

fn respond(out: &mut TcpStream, code: u16, headers: &str, body: &[u8], keep: bool) -> io::Result<()> {
    let reason = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        501 => "Not Implemented",
        _ => "Internal Server Error",
    };
    let conn = if keep { "" } else { "Connection: close\r\n" };
    let mut msg = format!("HTTP/1.1 {code} {reason}\r\n{headers}Content-Length: {}\r\n{conn}\r\n", body.len()).into_bytes();
    msg.extend(body);
    out.write_all(&msg)
}

fn respond_json(out: &mut TcpStream, code: u16, body: serde_json::Value, keep: bool) -> io::Result<bool> {
    respond(out, code, "Content-Type: application/json\r\n", body.to_string().as_bytes(), keep)?;
    Ok(keep)
}

/// Errors close the connection: the body may be unread and must never be parsed as the next request.
fn refuse(out: &mut TcpStream, code: u16, error: &str) -> io::Result<bool> {
    respond_json(out, code, json!({ "error": error }), false)
}

/// Hung up? Looks without taking anything or waiting.
fn gone(s: &TcpStream) -> bool {
    let mut b = 0u8;
    let n = unsafe { libc::recv(s.as_raw_fd(), (&mut b as *mut u8).cast(), 1, libc::MSG_PEEK | libc::MSG_DONTWAIT) };
    n == 0 || (n < 0 && !matches!(io::Error::last_os_error().kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted))
}

/// None on a closed connection or something that is not HTTP.
fn read_request(r: &mut BufReader<TcpStream>) -> Option<Request> {
    let mut head = r.by_ref().take(16 * 1024);
    let mut line = String::new();
    if head.read_line(&mut line).ok()? == 0 {
        return None;
    }
    let mut it = line.split_whitespace();
    let (method, path) = (it.next()?.to_string(), it.next()?.to_string());
    it.next().filter(|v| v.starts_with("HTTP/1."))?;
    let mut headers = HashMap::new();
    loop {
        line.clear();
        if head.read_line(&mut line).ok()? == 0 {
            return None;
        }
        match line.trim_end() {
            "" => return Some(Request { method, path, headers }),
            l => {
                let (k, v) = l.split_once(':')?;
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
    }
}

impl<S: Synth> Server<S> {
    /// `timeout`: per socket read or write, so a stalled client cannot hold the only voice.
    pub fn new(synth: S, voices: PathBuf, default: &str, timeout: Duration) -> Result<Self> {
        let default = format!("{}.safetensors", default.trim_end_matches(".safetensors"));
        let s = Self { synth, voices, default, timeout, cache: Mutex::default(), turns: Turns::default() };
        s.voice(&s.default)?;
        Ok(s)
    }

    pub fn run(self, listener: TcpListener) {
        let server = Arc::new(self);
        for stream in listener.incoming().flatten() {
            let s = server.clone();
            std::thread::spawn(move || {
                let _ = s.serve(stream);
            });
        }
    }

    fn voice_names(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&self.voices)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".safetensors"))
            .collect();
        v.sort();
        v
    }

    fn has(&self, name: &str) -> bool {
        self.voices.join(name).is_file()
    }

    fn pick(&self, asked: &str) -> String {
        let asked = asked.trim();
        let name = if asked.ends_with(".safetensors") { asked.to_string() } else { format!("{asked}.safetensors") };
        if asked.is_empty() || name.contains('/') || name.starts_with('.') || !self.has(&name) {
            if !asked.is_empty() {
                eprintln!("no voice {asked:?}, using {}", self.default);
            }
            return self.default.clone();
        }
        name
    }

    /// One version per file; a changed file is loaded again.
    fn voice(&self, name: &str) -> Result<Arc<S::Voice>> {
        let path = self.voices.join(name);
        let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).with_context(|| format!("voice {name}"))?;
        let mut cache = lock(&self.cache);
        if let Some((t, v)) = cache.get(name) {
            if *t == mtime {
                return Ok(v.clone());
            }
        }
        let v = Arc::new(self.synth.load_voice(&path).with_context(|| format!("voice {name}"))?);
        cache.insert(name.to_string(), (mtime, v.clone()));
        Ok(v)
    }

    fn parts(&self, text: &str, asked: &str) -> Result<Vec<Part<S::Voice>>> {
        let mut parts = vec![];
        for (mood, text) in mood::split(text) {
            let name = mood.map(|m| mood::voice_file(asked, m)).filter(|n| self.has(n)).unwrap_or_else(|| asked.to_string());
            let voice = self.voice(&name)?;
            let plan = self.synth.plan(&voice, &text)?;
            let speakable = plan.into_iter().filter(|p| p.chars().any(char::is_alphanumeric));
            parts.extend(speakable.map(|text| Part { voice: voice.clone(), text }));
        }
        Ok(parts)
    }

    fn read_text(&self, req: &Request, r: &mut BufReader<TcpStream>, out: &mut TcpStream) -> io::Result<Result<String>> {
        let bad = || Ok(Err(anyhow::anyhow!("expected 1 to {MAX_CHARS} characters")));
        let n: usize = req.headers.get("content-length").and_then(|v| v.parse().ok()).unwrap_or(0);
        if n == 0 || n > MAX_CHARS * 4 {
            return bad();
        }
        if req.headers.get("expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue")) {
            out.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        }
        let mut buf = vec![0; n];
        r.read_exact(&mut buf)?; // half-sent: drop the connection without an answer
        let Ok(text) = String::from_utf8(buf) else { return Ok(Err(anyhow::anyhow!("body is not utf-8"))) };
        if text.trim().is_empty() || text.chars().count() > MAX_CHARS {
            return bad();
        }
        Ok(Ok(text))
    }

    /// Returns whether the connection can serve another request.
    fn handle(&self, req: Request, r: &mut BufReader<TcpStream>, out: &mut TcpStream) -> io::Result<bool> {
        let keep = !req.headers.get("connection").is_some_and(|v| v.eq_ignore_ascii_case("close"));
        let path = req.path.split('?').next().unwrap_or("");
        let live = match (req.method.as_str(), path) {
            ("GET", "/health") => {
                let body = json!({"ok": true, "rate": self.synth.rate(), "voices": self.voice_names(), "moods": mood::MOODS, "default": self.default});
                return respond_json(out, 200, body, keep);
            }
            ("POST", "/stream") => true,
            ("POST", "/speak") => false,
            ("GET" | "POST", _) => return refuse(out, 404, "not found"),
            _ => return refuse(out, 501, "unsupported method"),
        };
        let text = match self.read_text(&req, r, out)? {
            Ok(t) => t,
            Err(e) => return refuse(out, 400, &format!("{e:#}")),
        };
        // The place in the queue counts from arrival, not from when the voice was loaded.
        let (t0, place) = (Instant::now(), self.turns.place(!live as u8));
        let voice = self.pick(req.headers.get("x-voice").map_or("", |v| v));
        let job = Job { live, chars: text.chars().count(), voice: &voice, t0, place };
        match self.parts(&text, &voice) {
            Ok(parts) if live => self.stream(&job, &parts, out, keep),
            Ok(parts) => self.file(&job, &parts, out, keep),
            Err(e) => {
                eprintln!("{path}: {e:#}");
                refuse(out, 500, &format!("{e:#}"))
            }
        }
    }

    fn secs(&self, bytes: usize) -> f64 {
        bytes as f64 / 2.0 / self.synth.rate() as f64
    }

    fn file(&self, job: &Job, parts: &[Part<S::Voice>], out: &mut TcpStream, keep: bool) -> io::Result<bool> {
        let mut pcm: Vec<u8> = vec![];
        for p in parts {
            let _turn = job.place.turn(); // per part, so a live sentence gets in between
            if gone(out) {
                eprintln!("/speak: client left");
                return Ok(false);
            }
            let res = self.synth.speak(&p.voice, &p.text, 4, &mut |a| {
                pcm.extend(to_pcm(a));
                !gone(out)
            });
            match res {
                Ok(true) => {}
                Ok(false) => {
                    eprintln!("/speak: client left");
                    return Ok(false);
                }
                Err(e) => {
                    eprintln!("/speak: generation failed: {e:#}");
                    return refuse(out, 500, &format!("generation failed: {e:#}"));
                }
            }
        }
        if pcm.is_empty() {
            pcm = vec![0; self.synth.rate() as usize / 5]; // nothing speakable: 0.1 s of silence
        }
        job.log(None, self.secs(pcm.len()));
        let headers = format!("Content-Type: audio/wav\r\nX-Voice: {}\r\n", job.voice);
        respond(out, 200, &headers, &wav(self.synth.rate(), &pcm), keep)?;
        Ok(keep)
    }

    fn stream(&self, job: &Job, parts: &[Part<S::Voice>], out: &mut TcpStream, keep: bool) -> io::Result<bool> {
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm; rate={0}\r\nX-Audio-Sample-Rate: {0}\r\nX-Voice: {1}\r\nTransfer-Encoding: chunked\r\n\r\n",
            self.synth.rate(),
            job.voice
        );
        let (mut first, mut total) = (None, 0);
        {
            let _turn = job.place.turn();
            for p in parts {
                if gone(out) {
                    eprintln!("/stream: client left");
                    return Ok(false);
                }
                let res = self.synth.speak(&p.voice, &p.text, 1, &mut |a| {
                    if a.is_empty() {
                        return true; // a zero-length chunk would end the response
                    }
                    let pcm = to_pcm(a);
                    // The headers wait for audio, so a model error is still a clean 500.
                    let mut msg = if first.is_none() { head.clone().into_bytes() } else { vec![] };
                    first.get_or_insert_with(|| job.t0.elapsed().as_secs_f64());
                    total += pcm.len();
                    msg.extend(format!("{:x}\r\n", pcm.len()).into_bytes());
                    msg.extend(pcm);
                    msg.extend(b"\r\n");
                    !gone(out) && out.write_all(&msg).is_ok()
                });
                match res {
                    Ok(true) => {}
                    Ok(false) => {
                        eprintln!("/stream: client left or stalled");
                        return Ok(false);
                    }
                    Err(e) => {
                        eprintln!("/stream: generation failed: {e:#}");
                        if first.is_none() {
                            return refuse(out, 500, &format!("generation failed: {e:#}"));
                        }
                        return Ok(false); // no terminating chunk, so the client sees a cut, not an end
                    }
                }
            }
        }
        if first.is_none() {
            out.write_all(head.as_bytes())?; // nothing speakable: an empty stream
        }
        out.write_all(b"0\r\n\r\n")?;
        job.log(Some(first.unwrap_or(0.0)), self.secs(total));
        Ok(keep)
    }

    fn serve(&self, stream: TcpStream) -> io::Result<()> {
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;
        let mut out = stream.try_clone()?;
        let mut r = BufReader::new(stream);
        while let Some(req) = read_request(&mut r) {
            let spoke = req.method == "POST";
            let more = self.handle(req, &mut r, &mut out);
            if spoke && self.turns.idle() {
                trim();
            }
            if !more? {
                break;
            }
        }
        Ok(())
    }
}

struct Job<'a> {
    live: bool,
    chars: usize,
    voice: &'a str,
    t0: Instant,
    place: Place<'a>,
}

impl Job<'_> {
    fn log(&self, first: Option<f64>, audio: f64) {
        let first = first.map(|f| format!("first {f:.2}s, ")).unwrap_or_default();
        let kind = if self.live { "stream" } else { "speak" };
        eprintln!("{kind} {} chars -> {first}{audio:.1}s audio in {:.1}s", self.chars, self.t0.elapsed().as_secs_f64());
    }
}
