//! Plays Dominion Arena token seats with TGG's network, optionally searching each decision
//! over Arena's own engine.

mod arena;
mod check;
mod encode;
mod lanes;
mod net;
mod oracle;
mod policy;
mod search;
mod tables;
mod world;

use anyhow::{Context, Result, bail};
use arena::{Arena, Refused};
use clap::{Args, Parser, Subcommand};
use oracle::{Native, Scorer, Selection};
use policy::Policy;
use search::Search;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;
use tables::Tables;
use world::StateDir;

#[derive(Parser)]
#[command(about = "Plays Dominion Arena seats with TGG's network and search over Arena's engine")]
struct Cli {
    #[command(flatten)]
    bot: BotArgs,
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Args, Clone)]
struct BotArgs {
    /// The tgg-dominion work directory (APK assets, library, sysimg)
    #[arg(long, global = true)]
    work: Option<PathBuf>,
    #[arg(long, global = true)]
    verbose: bool,
    /// TGG's search target per decision, in network evaluations (Hard: 800; without
    /// --state-dir, or when no saved game exists, reconstructs worlds from the view);
    /// 0: policy only
    #[arg(long, global = true, default_value_t = 0)]
    search_iterations: u32,
    /// Threads sharing the search tree (1 searches exactly as TGG does; more add a
    /// virtual loss to paths in flight)
    #[arg(long, global = true, default_value_t = 8)]
    search_threads: usize,
    /// Run the library's own network code under qemu-arm, one process a thread, instead
    /// of the Rust port
    #[arg(long, global = true)]
    emulated: bool,
    /// Optional Arena server state directory, or host:/path to read it over ssh
    #[arg(long, global = true)]
    state_dir: Option<String>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Play the seat whose token is in DOMINION_SEAT_TOKEN (the server: URL, else
    /// DOMINION_SERVER, as Arena's runner starts an external agent)
    Join { url: Option<String> },
    /// Make a new game and play its other seats (or every seat with --self-play)
    New {
        url: String,
        #[arg(long)]
        seed: Option<u64>,
        /// Comma-separated names of ten Kingdom piles
        #[arg(long)]
        kingdom: Option<String>,
        /// Comma-separated Events, Projects, Ways, ...
        #[arg(long)]
        landscapes: Option<String>,
        #[arg(long, num_args = 1..)]
        sets: Vec<String>,
        #[arg(long, default_value_t = 2)]
        players: u8,
        #[arg(long)]
        self_play: bool,
        /// Turns per player before the game ends (0: none)
        #[arg(long, default_value_t = 60)]
        turn_limit: u32,
    },
    /// Play two flag sets against each other on fresh games, seats alternating
    Match {
        url: String,
        out: PathBuf,
        /// Flags for side A, e.g. "--search-iterations 400 --state-dir DIR"
        #[arg(long, default_value = "", allow_hyphen_values = true)]
        a: String,
        #[arg(long, default_value = "", allow_hyphen_values = true)]
        b: String,
        #[arg(long, default_value = "a")]
        a_name: String,
        #[arg(long, default_value = "b")]
        b_name: String,
        /// Another tgg-bot for side B (another build); else this one
        #[arg(long)]
        b_exe: Option<PathBuf>,
        #[arg(long, default_value_t = 8)]
        games: u32,
        #[arg(long, default_value_t = 2)]
        parallel: usize,
        #[arg(long, default_value_t = 1000)]
        seed: u64,
        #[arg(long, num_args = 0..)]
        sets: Vec<String>,
    },
    /// Check the card table and the network against the library
    Check {
        /// Random games to take positions from
        #[arg(long, default_value_t = 40)]
        games: u64,
    },
    /// Time the search over decisions of seeded random games
    Bench {
        /// Seed of the first game
        #[arg(long, default_value_t = 100)]
        first: u64,
        #[arg(long, default_value_t = 4)]
        games: u64,
        /// Search every n-th decision
        #[arg(long, default_value_t = 10)]
        every: usize,
        /// Seed the sampled worlds, so one thread repeats itself
        #[arg(long)]
        seed: Option<u64>,
    },
    /// Compare the requests this port sends the network with recorded ones (JSON lines)
    Parity { file: PathBuf },
    /// Replay a finished saved game (`<state dir>/<id>.json`) and print, at each of a
    /// seat's decisions, the policy's preferences beside the answer played
    Review { file: PathBuf, seat: u8 },
}

struct Bot {
    tables: &'static Tables,
    policy: Policy<'static>,
    scorer: Box<dyn Scorer + Send>,
    search: Option<Search>,
}

impl Bot {
    fn new(args: &BotArgs) -> Result<Bot> {
        let tables: &'static Tables = Box::leak(Box::new(Tables::load()?));
        let native = Native::new(args.work.clone());
        let search = if args.search_iterations == 0 {
            None
        } else {
            Some(Search::new(
                native.clone(),
                args.state_dir.as_deref().map(StateDir::parse),
                search::Config {
                    iterations: args.search_iterations,
                    ..search::HARD
                },
                args.search_threads,
                args.emulated,
                args.verbose,
            ))
        };
        Ok(Bot {
            tables,
            policy: Policy::new(tables, args.verbose),
            scorer: native.scorer(args.emulated)?,
            search,
        })
    }

    fn decide(&mut self, game: &str, view: &dominion_agent::AgentView) -> Vec<u32> {
        if let Some(search) = self.search.as_mut() {
            match search.choose(
                self.tables,
                &mut self.policy,
                self.scorer.as_mut(),
                game,
                view,
            ) {
                Ok(Some((answer, stats))) => {
                    self.policy.count_pub("search decisions");
                    if stats.overridden {
                        self.policy.count_pub("search overrides");
                    }
                    return answer;
                }
                Ok(None) => {}
                Err(e) => {
                    self.policy.count_pub("search errors");
                    eprintln!(
                        "search failed at {}: {e:#}",
                        view.decision.as_ref().map_or("", |d| &d.prompt)
                    );
                }
            }
        }
        self.policy.answer(view, self.scorer.as_mut())
    }

    fn play(
        &mut self,
        arena: &Arena,
        game: &str,
        seats: &HashMap<u8, String>,
        verbose: bool,
    ) -> Result<Value> {
        let first = seats.values().next().context("no seats")?;
        let mut state = arena.view(game, first)?;
        let g = &state.view.game;
        println!(
            "Game {game} · {}{}",
            g.kingdom.join(", "),
            if g.landscapes.is_empty() {
                String::new()
            } else {
                format!(" · {}", g.landscapes.join(", "))
            }
        );
        while state.view.game.running {
            let viewer = state.view.seat.unwrap_or(0);
            match state.deciding {
                Some(d) if seats.contains_key(&d) && d != viewer => {
                    state = arena.view(game, &seats[&d])?;
                    continue;
                }
                Some(d) if d == viewer => {}
                _ => {
                    std::thread::sleep(Duration::from_millis(500));
                    state = arena.view(game, &seats[&viewer])?;
                    continue;
                }
            }
            let view = &state.view;
            let decision = view
                .decision
                .clone()
                .context("deciding without a visible decision")?;
            let indices = self.decide(game, view);
            if verbose {
                let labels: BTreeMap<u32, &str> = decision
                    .options
                    .iter()
                    .map(|o| (o.index, o.label.as_str()))
                    .collect();
                let chosen: Vec<&str> = indices
                    .iter()
                    .map(|i| labels.get(i).copied().unwrap_or("?"))
                    .collect();
                println!(
                    "{} {viewer} {} → {}",
                    view.turn.number.unwrap_or(0),
                    decision.prompt,
                    if chosen.is_empty() {
                        "skip".into()
                    } else {
                        chosen.join(", ")
                    }
                );
            }
            let token = &seats[&viewer];
            state = match arena.answer(game, token, &decision.id, &indices)? {
                Ok(s) => s,
                Err(refused) => {
                    let now = arena.view(game, token)?;
                    if now.view.decision.as_ref().map(|d| &d.id) != Some(&decision.id) {
                        now
                    } else {
                        let detail = match refused {
                            Refused::Conflict(d) => bail!("Arena: conflict: {d}"),
                            Refused::Other(d) => d,
                        };
                        self.policy.count_pub("refused answers");
                        eprintln!(
                            "Arena refused {indices:?} for {}: {detail}",
                            decision.prompt
                        );
                        let fallback: Vec<u32> = decision
                            .options
                            .iter()
                            .take(decision.min.unwrap_or(0) as usize)
                            .map(|o| o.index)
                            .collect();
                        match arena.answer(game, token, &decision.id, &fallback)? {
                            Ok(s) => s,
                            Err(_) => arena.view(game, token)?,
                        }
                    }
                }
            };
        }
        let out = json!({"result": state.view.game.result, "stats": self.policy.stats});
        println!("{}", serde_json::to_string_pretty(&out)?);
        Ok(out)
    }
}

fn split(text: &Option<String>) -> Vec<String> {
    text.as_deref()
        .map(|t| {
            t.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

fn run_match(cli_bot: &BotArgs, cmd: &Cmd) -> Result<()> {
    let Cmd::Match {
        url,
        out,
        a,
        b,
        a_name,
        b_name,
        b_exe,
        games,
        parallel,
        seed,
        sets,
    } = cmd
    else {
        unreachable!()
    };
    std::fs::create_dir_all(out)?;
    let arena = Arena::new(url)?;
    let exe = std::env::current_exe()?;
    let next = std::sync::atomic::AtomicU32::new(0);
    let results = std::sync::Mutex::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(out.join("results.jsonl"))?,
    );
    std::thread::scope(|s| {
        for _ in 0..*parallel {
            s.spawn(|| -> Result<()> {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if i >= *games {
                        return Ok(());
                    }
                    let flip = i % 2 == 1;
                    let names = if flip {
                        vec![format!("B {b_name}"), format!("A {a_name}")]
                    } else {
                        vec![format!("A {a_name}"), format!("B {b_name}")]
                    };
                    let mut setup = json!({"players": 2, "names": names, "seed": seed + i as u64,
                                           "watchable": true, "turn_limit": 120});
                    if !sets.is_empty() {
                        setup["sets"] = json!(sets);
                    }
                    let (game, tokens) = arena.create(setup)?;
                    let mut children = Vec::new();
                    for (seat, token) in tokens.iter().enumerate() {
                        let flags = if (seat == 0) != flip { a } else { b };
                        let log = std::fs::File::create(out.join(format!("{game}-seat{seat}.log")))?;
                        let side_b = (seat == 0) == flip;
                        let mut cmd = Command::new(match b_exe {
                            Some(b) if side_b => b,
                            _ => &exe,
                        });
                        cmd.args(flags.split_whitespace());
                        if let Some(w) = &cli_bot.work {
                            cmd.arg("--work").arg(w);
                        }
                        children.push(
                            cmd.arg("join")
                                .arg(url)
                                .env("DOMINION_SEAT_TOKEN", token)
                                .stdout(log.try_clone()?)
                                .stderr(log)
                                .stdin(Stdio::null())
                                .spawn()?,
                        );
                    }
                    for mut c in children {
                        c.wait()?;
                    }
                    let text = std::fs::read_to_string(out.join(format!("{game}-seat0.log")))?;
                    let result = text
                        .find("{\n  \"result\"")
                        .and_then(|i| serde_json::from_str::<Value>(&text[i..]).ok())
                        .map(|v| v["result"].clone());
                    let kingdom = text.lines().find(|l| l.starts_with("Game ")).unwrap_or("").to_string();
                    let line = json!({"game": game, "seed": seed + i as u64, "names": names, "result": result, "kingdom": kingdom});
                    let summary = result
                        .as_ref()
                        .and_then(|r| r["players"].as_array().cloned())
                        .map(|ps| ps.iter().map(|p| format!("{} {}", p["name"], p["vp"])).collect::<Vec<_>>().join(" vs "))
                        .unwrap_or_else(|| "no result".into());
                    println!("{game} {summary}");
                    writeln!(results.lock().unwrap(), "{line}")?;
                }
            });
        }
    });
    Ok(())
}

struct Recorder {
    calls: Vec<Value>,
}

impl Scorer for Recorder {
    fn score(
        &mut self,
        state: &[u8],
        viewer: u8,
        hint: u32,
        source: u32,
        selections: &[Selection],
        list_choice: bool,
    ) -> Result<(oracle::Net, Vec<f32>)> {
        self.calls.push(json!({
            "state": oracle::hex(state), "viewer": viewer, "hint": hint, "source": source,
            "list": list_choice,
            "selections": selections.iter().map(|s| json!([s.cards, s.oks, s.name, s.number, s.place])).collect::<Vec<_>>(),
        }));
        let net = oracle::Net {
            win: [0.5, 0.5],
            ..Default::default()
        };
        Ok((net, vec![0.0; selections.len()]))
    }
}

fn parity(file: &PathBuf) -> Result<()> {
    let tables: &'static Tables = Box::leak(Box::new(Tables::load()?));
    let mut policy = Policy::new(tables, false);
    let (mut same, mut total) = (0, 0);
    for line in std::fs::read_to_string(file)?.lines() {
        let rec: Value = serde_json::from_str(line)?;
        let view: dominion_agent::AgentView = serde_json::from_value(rec["view"].clone())?;
        let mut r = Recorder { calls: Vec::new() };
        let answer = policy.answer(&view, &mut r);
        total += 1;
        let calls_match = Value::Array(r.calls.clone()) == rec["calls"];
        let answer_match = json!(answer) == rec["answer"];
        if calls_match && answer_match {
            same += 1;
        } else if total - same <= 5 {
            let d = view.decision.as_ref().unwrap();
            eprintln!(
                "differs: {} (calls {calls_match}, answer {answer_match}: {:?} vs {})",
                d.prompt, answer, rec["answer"]
            );
            if let (Some(a), Some(b)) = (r.calls.first(), rec["calls"].get(0)) {
                for k in ["viewer", "hint", "source", "list", "selections"] {
                    if a[k] != b[k] {
                        eprintln!("  {k}: {} vs {}", a[k], b[k]);
                    }
                }
                let (sa, sb) = (
                    a["state"].as_str().unwrap_or(""),
                    b["state"].as_str().unwrap_or(""),
                );
                if let Some(pos) = sa.bytes().zip(sb.bytes()).position(|(x, y)| x != y) {
                    let byte = pos / 2;
                    eprintln!(
                        "  state differs first at byte {byte:#x} (row {}, offset {:#x})",
                        byte.saturating_sub(0x18) / 104,
                        byte.saturating_sub(0x18) % 104
                    );
                }
            }
        }
    }
    println!("{same}/{total} decisions identical");
    if same != total {
        bail!("parity failed");
    }
    Ok(())
}

fn review(args: &BotArgs, file: &PathBuf, seat: u8) -> Result<()> {
    use dominion_agent::{Answer, Table};
    use dominion_engine::PlayerId;
    let tables: &'static Tables = Box::leak(Box::new(Tables::load()?));
    let mut policy = Policy::new(tables, false);
    let mut scorer = Native::new(args.work.clone()).scorer(args.emulated)?;
    let mut saved: Value = serde_json::from_slice(&std::fs::read(file)?)?;
    let mut table = saved.get_mut("table").map(Value::take).unwrap_or(saved);
    table["recorder"] = Value::Null;
    table["unwritten"] = Value::Null;
    table["game"]["journal"] = Value::Null;
    let full: Table = serde_json::from_value(table)?;
    let seat = PlayerId(seat);
    let mut at = full.replay(0, None).map_err(|e| anyhow::anyhow!("{e}"))?;
    for i in 0..full.answers() {
        let next = full
            .replay(i + 1, Some(at.clone()))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        if at.deciding() == Some(seat) {
            let view = at.view_from(seat, at.game().log().len());
            let exp = policy.expand(&view, scorer.as_mut());
            if exp.candidates.len() > 1 {
                let d = view.decision.as_ref().unwrap();
                let labels: BTreeMap<u32, &str> = d
                    .options
                    .iter()
                    .map(|o| (o.index, o.label.as_str()))
                    .collect();
                let name = |ix: &[u32]| {
                    let n: Vec<&str> = ix
                        .iter()
                        .map(|i| labels.get(i).copied().unwrap_or("?"))
                        .collect();
                    if n.is_empty() {
                        "none".to_string()
                    } else {
                        n.join("+")
                    }
                };
                let top = exp
                    .candidates
                    .iter()
                    .map(|c| c.1)
                    .fold(f32::NEG_INFINITY, f32::max);
                let total: f32 = exp.candidates.iter().map(|c| (c.1 - top).exp()).sum();
                let mut ranked: Vec<(f32, &Vec<u32>)> = exp
                    .candidates
                    .iter()
                    .map(|(ix, s)| ((s - top).exp() / total, ix))
                    .collect();
                ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
                let played = exp.candidates.iter().map(|c| &c.0).find(|ix| {
                    let mut t = at.clone();
                    let answer = Answer {
                        decision: t.decision_id().unwrap_or_default(),
                        indices: Some((*ix).clone()),
                        name: None,
                    };
                    t.answer(seat, &answer).is_ok() && t.game().log() == next.game().log()
                });
                let played = played.map(|ix| name(ix)).unwrap_or_else(|| "?".into());
                let best = name(ranked[0].1);
                let prefs: Vec<String> = ranked
                    .iter()
                    .take(4)
                    .map(|(p, ix)| format!("{} {:.2}", name(ix), p))
                    .collect();
                println!(
                    "t{} {}: played {}{} | {}",
                    view.turn.number.unwrap_or(0),
                    d.prompt,
                    played,
                    if played != best { " (search)" } else { "" },
                    prefs.join("; ")
                );
            }
        }
        at = next;
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match &cli.command {
        Cmd::Check { games } => {
            let tables = Tables::load()?;
            let native = Native::new(cli.bot.work.clone());
            native.check_catalog(&tables)?;
            println!("{} cards match the library's catalogue", tables.cards.len());
            check::network(&tables, &native, *games)
        }
        Cmd::Bench {
            first,
            games,
            every,
            seed,
        } => check::bench(
            &Tables::load()?,
            &Native::new(cli.bot.work.clone()),
            check::Bench {
                config: search::Config {
                    iterations: cli.bot.search_iterations,
                    seed: *seed,
                    ..search::HARD
                },
                threads: cli.bot.search_threads,
                emulated: cli.bot.emulated,
                first: *first,
                games: *games,
                every: *every,
            },
        ),
        Cmd::Parity { file } => parity(file),
        Cmd::Review { file, seat } => review(&cli.bot, file, *seat),
        Cmd::Match { .. } => run_match(&cli.bot, &cli.command),
        Cmd::Join { url } => {
            let url = match url {
                Some(u) => u.clone(),
                None => std::env::var("DOMINION_SERVER")
                    .context("give the server URL or set DOMINION_SERVER")?,
            };
            let arena = Arena::new(&url)?;
            let token = std::env::var("DOMINION_SEAT_TOKEN")
                .context("set DOMINION_SEAT_TOKEN to the seat token")?;
            let seat = arena.seat(&token)?;
            let mut bot = Bot::new(&cli.bot)?;
            bot.play(
                &arena,
                &seat.game_id,
                &HashMap::from([(seat.seat, token)]),
                cli.bot.verbose,
            )?;
            Ok(())
        }
        Cmd::New {
            url,
            seed,
            kingdom,
            landscapes,
            sets,
            players,
            self_play,
            turn_limit,
        } => {
            let arena = Arena::new(url)?;
            let names: Vec<String> = (0..*players)
                .map(|i| {
                    if i == 0 && !self_play {
                        "You".into()
                    } else {
                        format!("TGG {}", (b'A' + i) as char)
                    }
                })
                .collect();
            let mut setup = json!({"players": players, "names": names, "watchable": true});
            if *turn_limit > 0 {
                setup["turn_limit"] = json!(turn_limit * *players as u32);
            }
            if let Some(s) = seed {
                setup["seed"] = json!(s);
            }
            let (k, l) = (split(kingdom), split(landscapes));
            if !k.is_empty() {
                setup["kingdom"] = json!(k);
            } else if !sets.is_empty() {
                setup["sets"] = json!(sets);
            }
            if !l.is_empty() {
                setup["landscapes"] = json!(l);
            }
            let (game, tokens) = arena.create(setup)?;
            let mut seats: HashMap<u8, String> = tokens
                .into_iter()
                .enumerate()
                .map(|(i, t)| (i as u8, t))
                .collect();
            if !self_play {
                let yours = seats.remove(&0).unwrap();
                println!("Play at {}/game/{game}#token={yours}", arena.url);
            }
            let mut bot = Bot::new(&cli.bot)?;
            bot.play(&arena, &game, &seats, cli.bot.verbose)?;
            Ok(())
        }
    }
}
