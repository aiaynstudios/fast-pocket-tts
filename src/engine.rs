//! Pocket TTS inference on the ONNX graphs: language model on one thread, audio decoder on another.
use anyhow::{anyhow, bail, Context, Result};
use ort::environment::Environment;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor};
use rand::{rngs::StdRng, Rng, SeedableRng};
use rand_distr::StandardNormal;
use safetensors::{tensor::Dtype, SafeTensors};
use serde::Deserialize;
use std::path::Path;
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Mutex;

use crate::server::{lock, Sink, Synth};
use crate::text::{prepare, TextPrep};

const LATENT: usize = 32;
const COND: usize = 1024;
const EOS_THRESHOLD: f32 = -4.0;
const MIN_FRAMES_BEFORE_EOS: usize = 6;
const FRAME_RATE: f64 = 12.5;
/// Positions the exported language-model graph can address.
const GRAPH_POSITIONS: usize = 1000;
/// Most frames per decoder call; its ring cache would take up to 46.
const MAX_DECODE_BATCH: usize = 12;

#[derive(Deserialize, Clone)]
struct StateEntry {
    dtype: String,
    fill: String,
    index: usize,
    input_name: String,
    key: String,
    module: String,
    output_name: String,
    shape: Vec<usize>,
}

#[derive(Deserialize)]
struct Bundle {
    bundle_name: String,
    sample_rate: u32,
    flow_lm_state_manifest: Vec<StateEntry>,
    mimi_state_manifest: Vec<StateEntry>,
}

/// A voice prompt already run through the language model: one KV cache per layer.
pub struct Voice {
    steps: usize,
    caches: Vec<(String, Vec<f32>)>,
}

pub struct Engine {
    pub rate: u32,
    pub name: String,
    text: TextPrep,
    lm_state: Vec<StateEntry>,
    mimi_state: Vec<StateEntry>,
    temp: f32,
    run: Mutex<Runtime>,
}

/// What a generation changes. Apart from the rest, so text can be planned while another one speaks.
struct Runtime {
    embed: Session,
    lm: Session,
    flow: Session,
    mimi: Session,
    rng: StdRng,
}

fn oe(e: impl std::fmt::Display) -> anyhow::Error {
    anyhow!("onnxruntime: {e}")
}

fn open(env: &Environment, path: &Path) -> Result<Session> {
    let build = || -> Result<Session> {
        // One thread per session: the graphs are small sequential steps, and the box is shared.
        let b = Session::builder(env).map_err(oe)?;
        let b = b.with_intra_threads(1).map_err(oe)?;
        let mut b = b.with_inter_threads(1).map_err(oe)?;
        b.commit_from_file(path).map_err(oe)
    };
    build().with_context(|| format!("loading {}", path.display()))
}

fn tensor<T: ort::value::PrimitiveTensorElementType + std::fmt::Debug + Clone + 'static>(shape: &[usize], data: Vec<T>) -> Result<DynValue> {
    Ok(Tensor::from_array((shape.to_vec(), data)).map_err(oe)?.into_dyn())
}

/// Tensors with a zero-length axis cannot be made from a Vec, so let the allocator make them.
fn empty_f32(shape: &[usize]) -> Result<DynValue> {
    let s: Vec<i64> = shape.iter().map(|d| *d as i64).collect();
    Ok(Tensor::<f32>::new(&ort::memory::Allocator::default(), s).map_err(oe)?.into_dyn())
}

fn fresh(e: &StateEntry) -> Result<DynValue> {
    let n: usize = e.shape.iter().product();
    match e.dtype.as_str() {
        "float32" if n == 0 => empty_f32(&e.shape),
        "float32" => tensor(&e.shape, vec![if e.fill == "nan" { f32::NAN } else { 0.0 }; n]),
        "int64" => tensor(&e.shape, vec![0i64; n]),
        "bool" => tensor(&e.shape, vec![e.fill == "ones"; n]),
        other => bail!("unsupported state dtype {other}"),
    }
}

/// Run a stateful graph once: feeds `inputs` plus state, moves the new state into place.
fn step(sess: &mut Session, man: &[StateEntry], state: &mut [DynValue], inputs: Vec<(&str, DynValue)>, want: &[&str]) -> Result<Vec<Vec<f32>>> {
    let mut feed: Vec<(&str, SessionInputValue)> = inputs.into_iter().map(|(k, v)| (k, v.into())).collect();
    feed.extend(man.iter().zip(state.iter()).map(|(e, v)| (e.input_name.as_str(), v.into())));
    let mut out = sess.run(feed).map_err(oe)?;
    let floats = want
        .iter()
        .map(|w| Ok(out[*w].try_extract_tensor::<f32>().map_err(oe)?.1.to_vec()))
        .collect::<Result<Vec<_>>>()?;
    let new = man
        .iter()
        .map(|e| out.remove(&e.output_name).ok_or_else(|| anyhow!("graph lacks output {}", e.output_name)))
        .collect::<Result<Vec<_>>>()?;
    drop(out);
    for (slot, v) in state.iter_mut().zip(new) {
        *slot = v;
    }
    Ok(floats)
}

pub fn load_voice(path: &Path) -> Result<Voice> {
    let raw = std::fs::read(path)?;
    let st = SafeTensors::deserialize(&raw).context("not a safetensors file")?;
    let (mut steps, mut caches) = (None, vec![]);
    for (name, t) in st.tensors() {
        let Some((module, key)) = name.rsplit_once('/') else { bail!("unexpected tensor {name}") };
        match key {
            "offset" => {
                let v = i64::from_le_bytes(t.data().get(..8).context("bad offset")?.try_into()?) as usize;
                if *steps.get_or_insert(v) != v {
                    bail!("layers disagree on length");
                }
            }
            "cache" => {
                if t.dtype() != Dtype::F32 || t.shape().len() != 5 || t.shape()[..2] != [2, 1] || t.shape()[3..] != [16, 64] {
                    bail!("cache {name} has shape {:?} {:?}", t.shape(), t.dtype());
                }
                let data = t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                caches.push((module.to_string(), data, t.shape()[2]));
            }
            _ => {}
        }
    }
    let steps = steps.context("voice file has no offset")?;
    if caches.iter().any(|c| c.2 != steps) {
        bail!("cache length does not match offset {steps}");
    }
    Ok(Voice { steps, caches: caches.into_iter().map(|(m, d, _)| (m, d)).collect() })
}

impl Engine {
    pub fn load(dir: &Path, int8: bool, temp: f32, seed: Option<u64>) -> Result<Self> {
        let env = ort::init().with_name("fast-pocket-tts").with_telemetry(false).build().map_err(oe)?;
        let b: Bundle = serde_json::from_slice(&std::fs::read(dir.join("bundle.json")).context("bundle.json")?)?;
        let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!("tokenizer.json: {e}"))?;
        let q = |stem: &str| dir.join(if int8 { format!("{stem}_int8.onnx") } else { format!("{stem}.onnx") });
        let sorted = |mut m: Vec<StateEntry>| {
            m.sort_by_key(|e| e.index);
            m
        };
        Ok(Self {
            rate: b.sample_rate,
            name: format!("{}-{}", b.bundle_name, if int8 { "int8" } else { "fp32" }),
            text: TextPrep::new(tok)?,
            lm_state: sorted(b.flow_lm_state_manifest),
            mimi_state: sorted(b.mimi_state_manifest),
            temp,
            run: Mutex::new(Runtime {
                embed: open(&env, &dir.join("text_conditioner.onnx"))?,
                lm: open(&env, &q("flow_lm_main"))?,
                flow: open(&env, &q("flow_lm_flow"))?,
                mimi: open(&env, &q("mimi_decoder"))?,
                rng: seed.map_or_else(StdRng::from_entropy, StdRng::seed_from_u64),
            }),
        })
    }
}

impl Synth for Engine {
    type Voice = Voice;

    fn rate(&self) -> u32 {
        self.rate
    }

    fn load_voice(&self, path: &Path) -> Result<Voice> {
        load_voice(path)
    }

    fn plan(&self, voice: &Voice, text: &str) -> Result<Vec<String>> {
        // tokens + frames(tokens) must fit beside the voice prompt
        let room = GRAPH_POSITIONS.checked_sub(voice.steps + 26).context("voice prompt too long for the graph")?;
        let limit = (room as f64 / (1.0 + FRAME_RATE / 3.0)) as usize;
        let mut out = vec![];
        for chunk in self.text.chunks(text)? {
            out.extend(self.text.split_to_fit(chunk, limit)?);
        }
        Ok(out)
    }

    fn speak(&self, voice: &Voice, text: &str, batch: usize, sink: Sink) -> Result<bool> {
        let run = &mut *lock(&self.run);
        let (text, after_eos) = prepare(text)?;
        let ids: Vec<i64> = self.text.encode(&text)?.into_iter().map(i64::from).collect();
        let max_frames = ((ids.len() as f64 / 3.0 + 2.0) * FRAME_RATE).ceil() as usize;
        let cache_len = voice.steps + ids.len() + max_frames;

        let mut state = self.lm_state.iter().map(|e| lm_entry(e, voice, cache_len)).collect::<Result<Vec<_>>>()?;
        let n = ids.len();
        let out = run.embed.run(vec![("token_ids", tensor(&[1, n], ids)?)]).map_err(oe)?;
        let emb = out["embeddings"].try_extract_tensor::<f32>().map_err(oe)?.1.to_vec();
        drop(out);

        let (lm, flow, mimi) = (&mut run.lm, &mut run.flow, &mut run.mimi);
        let (lm_man, mimi_man, rng, std) = (&self.lm_state, &self.mimi_state, &mut run.rng, self.temp.sqrt());
        let fade = (self.rate / 200) as usize;
        let (tx, rx) = channel::<[f32; LATENT]>();
        std::thread::scope(|s| -> Result<bool> {
            let decoder = s.spawn(move || decode(mimi, mimi_man, rx, batch, fade, sink));
            let generated = (|| -> Result<()> {
                step(lm, lm_man, &mut state, vec![("sequence", empty_f32(&[1, 0, LATENT])?), ("text_embeddings", tensor(&[1, n, COND], emb)?)], &[])?;
                let (mut cur, mut eos) = ([f32::NAN; LATENT], None);
                for i in 0..max_frames {
                    let mut o = step(
                        lm,
                        lm_man,
                        &mut state,
                        vec![("sequence", tensor(&[1, 1, LATENT], cur.to_vec())?), ("text_embeddings", empty_f32(&[1, 0, COND])?)],
                        &["conditioning", "eos_logit"],
                    )?;
                    if eos.is_none() && i >= MIN_FRAMES_BEFORE_EOS && o[1][0] > EOS_THRESHOLD {
                        eos = Some(i);
                    }
                    if eos.is_some_and(|e| i >= e + after_eos) {
                        return Ok(());
                    }
                    let noise: Vec<f32> = (0..LATENT).map(|_| rng.sample::<f32, _>(StandardNormal) * std).collect();
                    let dir = flow
                        .run(vec![
                            ("c", tensor(&[1, COND], std::mem::take(&mut o[0]))?),
                            ("s", tensor(&[1, 1], vec![0f32])?),
                            ("t", tensor(&[1, 1], vec![1f32])?),
                            ("x", tensor(&[1, LATENT], noise.clone())?),
                        ])
                        .map_err(oe)?;
                    let dir = dir["flow_dir"].try_extract_tensor::<f32>().map_err(oe)?.1;
                    for k in 0..LATENT {
                        cur[k] = noise[k] + dir[k];
                    }
                    if tx.send(cur).is_err() {
                        return Ok(()); // decoder stopped: listener left, or it failed and says so below
                    }
                }
                eprintln!("warning: no end-of-speech signal within {max_frames} frames");
                Ok(())
            })();
            drop(tx);
            let decoded = decoder.join().map_err(|_| anyhow!("decoder thread panicked"))?;
            generated?;
            decoded
        })
    }
}

/// State entry for a new utterance: the voice prompt's cache followed by free slots.
fn lm_entry(e: &StateEntry, voice: &Voice, cache_len: usize) -> Result<DynValue> {
    match e.key.as_str() {
        "cache" => {
            let src = &voice.caches.iter().find(|c| c.0 == e.module).with_context(|| format!("voice lacks {}", e.module))?.1;
            let (half_src, half) = (src.len() / 2, cache_len * COND);
            let mut buf = vec![f32::NAN; 2 * half];
            buf[..half_src].copy_from_slice(&src[..half_src]);
            buf[half..half + half_src].copy_from_slice(&src[half_src..]);
            let mut shape = e.shape.clone();
            shape[2] = cache_len;
            tensor(&shape, buf)
        }
        "step" => tensor(&[1], vec![voice.steps as i64]),
        _ => fresh(e),
    }
}

/// Latents in, audio out. Returns false when the sink asked to stop.
fn decode(mimi: &mut Session, man: &[StateEntry], rx: Receiver<[f32; LATENT]>, batch: usize, fade: usize, sink: Sink) -> Result<bool> {
    let mut state = man.iter().map(fresh).collect::<Result<Vec<_>>>()?;
    let mut first = true;
    let mut open = true;
    while open {
        let mut lat: Vec<f32> = vec![];
        let least = if first { 1 } else { batch };
        // wait for `least` frames, then also take whatever has queued up
        while lat.len() < MAX_DECODE_BATCH * LATENT {
            let got = if lat.len() < least * LATENT {
                rx.recv().map_err(|_| TryRecvError::Disconnected)
            } else {
                rx.try_recv()
            };
            match got {
                Ok(l) => lat.extend_from_slice(&l),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    open = false;
                    break;
                }
            }
        }
        if lat.is_empty() {
            break;
        }
        let shape = [1, lat.len() / LATENT, LATENT];
        let mut pcm = step(mimi, man, &mut state, vec![("latent", tensor(&shape, lat)?)], &["audio_frame"])?.remove(0);
        if first {
            // a fresh decoder state starts with a small click; pocket-tts fades 5 ms in as well
            for (i, s) in pcm.iter_mut().take(fade).enumerate() {
                *s *= i as f32 / (fade - 1) as f32;
            }
            first = false;
        }
        if !sink(&pcm) {
            return Ok(false);
        }
    }
    Ok(true)
}
