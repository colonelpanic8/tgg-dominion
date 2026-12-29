//! The app's own files, and its library as a reference for [`crate::net`]: the original
//! ARM code (`probe/oracle`) under qemu-arm in a bubblewrap sandbox with no network. One
//! process per caller; requests are serial. `check` and `--emulated` use it.

use crate::net::{Brain, Network};
use crate::tables::Tables;
use anyhow::{Context, Result, anyhow, bail};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, OnceLock};

pub const STATE_BYTES: usize = 83_632;
const LIBRARY_SHA256: &str = "e9d6307a43afea655c788fe6ddd6512960e692cb2697f402d77a27d543ba7f83";

/// One candidate as the policy head takes it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Selection {
    pub cards: Vec<u32>,
    pub oks: Vec<u32>,
    pub name: u32,
    pub number: u32,
    pub place: u32,
}

/// Where the native pieces are. `work` holds the app's own files, which are never
/// packaged: `apk/assets/assets/xbin/res/net/dominion.net2.xbin` and, for the emulated
/// library, `libTGGAndroid.so` and `sysimg/root/system` (`--work`, else `$TGG_DOMINION_DIR`, else
/// `~/projects/tgg-dominion`). The probe and qemu come from `$TGG_ORACLE`, `$TGG_QEMU`
/// and `$TGG_QEMU_CLOSURE` (a file of store paths) when set, as the flake's wrapper sets
/// them, else from the work directory (`model-re/probe/oracle`, `sysimg/qemu-path`).
#[derive(Clone, Debug)]
pub struct Native {
    pub work: PathBuf,
}

impl Native {
    pub fn new(work: Option<PathBuf>) -> Native {
        let home = || PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
        Native {
            work: work
                .or_else(|| std::env::var_os("TGG_DOMINION_DIR").map(PathBuf::from))
                .unwrap_or_else(|| home().join("projects/tgg-dominion")),
        }
    }

    fn oracle(&self) -> PathBuf {
        std::env::var_os("TGG_ORACLE")
            .map(PathBuf::from)
            .unwrap_or_else(|| self.work.join("model-re/probe/oracle"))
    }

    /// qemu-arm's store path and its closure, every path of which the sandbox binds.
    fn qemu(&self) -> Result<(String, Vec<String>)> {
        if let (Some(qemu), Some(closure)) = (
            std::env::var_os("TGG_QEMU"),
            std::env::var_os("TGG_QEMU_CLOSURE"),
        ) {
            let paths = std::fs::read_to_string(&closure)?
                .lines()
                .map(str::to_string)
                .collect();
            return Ok((qemu.to_string_lossy().into_owned(), paths));
        }
        let store = std::fs::read_to_string(self.work.join("sysimg/qemu-path"))?
            .trim()
            .to_string();
        let out = Command::new("nix-store").args(["-qR", &store]).output()?;
        let paths = String::from_utf8(out.stdout)?
            .lines()
            .map(str::to_string)
            .collect();
        Ok((store, paths))
    }

    fn read_checkpoint(&self) -> Result<Vec<u8>> {
        let source = self
            .work
            .join("apk/assets/assets/xbin/res/net/dominion.net2.xbin");
        std::fs::read(&source).with_context(|| source.display().to_string())
    }

    /// The Rust network with the app's weights, loaded once.
    pub fn network(&self) -> Result<Arc<Network>> {
        static NETWORK: OnceLock<Arc<Network>> = OnceLock::new();
        if let Some(n) = NETWORK.get() {
            return Ok(n.clone());
        }
        let network = Arc::new(Network::parse(&self.read_checkpoint()?)?);
        Ok(NETWORK.get_or_init(|| network).clone())
    }

    /// The Rust network, or the library's own code under qemu-arm.
    pub fn scorer(&self, emulated: bool) -> Result<Box<dyn Scorer + Send>> {
        Ok(if emulated {
            Box::new(Oracle::start(self)?)
        } else {
            Box::new(Brain::new(self.network()?))
        })
    }

    fn payload(&self) -> Result<PathBuf> {
        static PAYLOAD: OnceLock<PathBuf> = OnceLock::new();
        if let Some(p) = PAYLOAD.get() {
            return Ok(p.clone());
        }
        let data = self.read_checkpoint()?;
        let start = u32::from_le_bytes(data[24..28].try_into()?) as usize;
        let digest = hex(&Sha256::digest(&data));
        let dir = std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache")
            })
            .join("tgg-dominion");
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{}.payload", &digest[..16]));
        if !path.exists() {
            let tmp = path.with_extension(format!("tmp{}", std::process::id()));
            std::fs::write(&tmp, &data[start..])?;
            std::fs::rename(&tmp, &path)?;
        }
        Ok(PAYLOAD.get_or_init(|| path).clone())
    }

    fn command(&self, mode: &str) -> Result<Command> {
        static CLOSURE: OnceLock<(String, Vec<String>)> = OnceLock::new();
        let library = self.work.join("libTGGAndroid.so");
        static CHECKED: OnceLock<()> = OnceLock::new();
        if CHECKED.get().is_none() {
            let bytes = std::fs::read(&library).with_context(|| library.display().to_string())?;
            if hex(&Sha256::digest(&bytes)) != LIBRARY_SHA256 {
                bail!("the oracle needs the libTGGAndroid.so from build 1.0.3315");
            }
            let _ = CHECKED.set(());
        }
        let (qemu, closure) = match CLOSURE.get() {
            Some(c) => c.clone(),
            None => {
                let found = self.qemu()?;
                CLOSURE.get_or_init(|| found).clone()
            }
        };
        let mut cmd = Command::new("bwrap");
        cmd.args(["--unshare-all", "--die-with-parent", "--clearenv"])
            .args(["--dev", "/dev", "--proc", "/proc", "--ro-bind"])
            .arg(self.work.join("sysimg/root/system"))
            .arg("/system")
            .arg("--ro-bind")
            .arg(self.oracle())
            .arg("/oracle")
            .arg("--ro-bind")
            .arg(&library)
            .arg("/libTGGAndroid.so")
            .arg("--ro-bind")
            .arg(self.payload()?)
            .arg("/checkpoint");
        for p in &closure {
            cmd.args(["--ro-bind", p, p]);
        }
        cmd.arg("--")
            .arg(format!("{qemu}/bin/qemu-arm"))
            .arg("/oracle")
            .arg(mode);
        Ok(cmd)
    }

    /// Checks every card id against the library's own catalogue.
    pub fn check_catalog(&self, tables: &Tables) -> Result<()> {
        let out = self.command("--cards")?.stderr(Stdio::null()).output()?;
        let text = String::from_utf8_lossy(&out.stdout);
        let mut found = std::collections::HashMap::new();
        for line in text.lines() {
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() == 4
                && let Ok(id) = parts[0].parse::<u32>()
            {
                found.entry(parts[3].to_string()).or_insert(id);
            }
        }
        let wrong: Vec<&String> = tables
            .cards
            .iter()
            .filter(|(_, c)| found.get(&c.tgg) != Some(&c.id))
            .map(|(n, _)| n)
            .take(5)
            .collect();
        if !wrong.is_empty() {
            bail!("native catalogue disagrees with tables/cards.json: {wrong:?}");
        }
        Ok(())
    }
}

/// What `ComputeNet` says of a position, per seat: the chance of winning, the score
/// output TGG's search squashes with asinh into its utility, and the relative output.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Net {
    pub win: [f32; 2],
    pub score: [f32; 2],
    pub relative: [f32; 2],
}

pub trait Scorer {
    /// The network's outputs and a policy score per selection.
    fn score(
        &mut self,
        state: &[u8],
        viewer: u8,
        hint: u32,
        source: u32,
        selections: &[Selection],
        list_choice: bool,
    ) -> Result<(Net, Vec<f32>)>;
}

pub struct Oracle {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

impl Oracle {
    pub fn start(native: &Native) -> Result<Oracle> {
        let mut child = native
            .command("--stream")?
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("starting the oracle")?;
        let stdin = child.stdin.take().expect("piped");
        let stdout = child.stdout.take().expect("piped");
        Ok(Oracle {
            child,
            stdin,
            stdout,
        })
    }
}

impl Drop for Oracle {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Scorer for Oracle {
    fn score(
        &mut self,
        state: &[u8],
        viewer: u8,
        hint: u32,
        source: u32,
        selections: &[Selection],
        list_choice: bool,
    ) -> Result<(Net, Vec<f32>)> {
        let mut wire = Vec::with_capacity(STATE_BYTES + 64 * selections.len() + 20);
        for v in [
            viewer as u32,
            hint,
            source,
            selections.len() as u32,
            list_choice as u32,
        ] {
            wire.extend_from_slice(&v.to_le_bytes());
        }
        wire.extend_from_slice(state);
        for s in selections {
            wire.extend_from_slice(&(s.cards.len() as u32).to_le_bytes());
            for c in &s.cards {
                wire.extend_from_slice(&c.to_le_bytes());
            }
            wire.extend_from_slice(&(s.oks.len() as u32).to_le_bytes());
            for o in &s.oks {
                wire.extend_from_slice(&o.to_le_bytes());
            }
            for v in [s.name, s.number, s.place] {
                wire.extend_from_slice(&v.to_le_bytes());
            }
        }
        self.stdin
            .write_all(&wire)
            .context("the oracle stopped reading")?;
        self.stdin.flush()?;
        let mut reply = vec![0u8; (6 + selections.len()) * 4];
        self.stdout
            .read_exact(&mut reply)
            .map_err(|_| anyhow!("the oracle stopped before returning all scores"))?;
        let floats: Vec<f32> = reply
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        if !floats.iter().all(|f| f.is_finite()) {
            bail!("the oracle returned a non-finite score");
        }
        let net = Net {
            win: [floats[0], floats[1]],
            score: [floats[2], floats[3]],
            relative: [floats[4], floats[5]],
        };
        Ok((net, floats[6..].to_vec()))
    }
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
