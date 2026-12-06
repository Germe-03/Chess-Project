//! UCI-Schnittstelle der Engine. Neben dem Üblichen (position, go depth /
//! go movetime, bestmove) gibt es zwei Prüfbefehle für den Vergleich mit
//! Python: 'bewertung' und 'zuege'.
//!
//! Für das Training (TD-Leaf) gibt die Engine mit der Option 'Blattausgabe'
//! nach jeder Suche zusätzlich die Hauptvariante bis zum Blatt aus, samt
//! Ruhesuche:
//!
//!     info string blatt wert W exakt 0|1 luecke 0|1 pv ZUG ...
//!
//! 'exakt': Die Variante endet in Matt, Remis oder einer Wiederholung, der
//! Wert kommt nicht aus der Bewertung. 'luecke': Die Variante ist unvollständig.
//! Ohne die Option ändert sich an Ausgabe und Suche nichts.

mod eval;
mod search;

use std::io::{self, BufRead, Write};

use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess, Color, Position};

use eval::Net;
use search::{
    code, finde_zug, hat_legales_ep, legale_zuege, stellungsschluessel, uci, unumkehrbar, Bewerter, Optionen, Sucher,
    LINIE_EXAKT, LINIE_LUECKE,
};

const MAX_TIEFE: i32 = 64;

struct Partie {
    pos: Chess,
    verlauf: Vec<(u64, bool)>,
}

impl Partie {
    fn neu(pos: Chess) -> Partie {
        let th = stellungsschluessel(&pos);
        Partie { pos, verlauf: vec![(th, false)] }
    }

    fn ziehe(&mut self, text: &str) -> bool {
        let Some(mv) = finde_zug(&self.pos, text) else { return false };
        let legal_ep = hat_legales_ep(&self.pos);
        let mut child = self.pos.clone();
        child.play_unchecked(mv);
        let irr = unumkehrbar(&self.pos, mv, &child, legal_ep);
        self.verlauf.push((stellungsschluessel(&child), irr));
        self.pos = child;
        true
    }
}

fn lies_position(teile: &[&str]) -> Option<Partie> {
    let zuege_ab = teile.iter().position(|&t| t == "moves").unwrap_or(teile.len());
    let mut partie = match teile.first() {
        Some(&"startpos") => Partie::neu(Chess::default()),
        Some(&"fen") => {
            let fen: Fen = teile[1..zuege_ab].join(" ").parse().ok()?;
            Partie::neu(fen.into_position(CastlingMode::Standard).ok()?)
        }
        _ => return None,
    };
    for text in teile.iter().skip(zuege_ab + 1) {
        if !partie.ziehe(text) {
            return None;
        }
    }
    Some(partie)
}

fn zahl<T: std::str::FromStr>(teile: &[&str], name: &str) -> Option<T> {
    let i = teile.iter().position(|&t| t == name)?;
    teile.get(i + 1)?.parse().ok()
}

fn main() {
    let stdin = io::stdin();
    let mut out = io::stdout();
    let mut partie = Partie::neu(Chess::default());
    let mut optionen = Optionen { gamma: 0.99, cap: Some(0.9), tt: true, reduktionen: true };
    let mut cache_mb = 32usize;
    let mut tiefe_vorgabe = 4i32;
    let mut treu = false;
    let mut blattausgabe = false;
    let mut bewerter: Option<Bewerter> = None;

    if let Some(pfad) = std::env::args().nth(1) {
        match Net::load(&pfad) {
            Ok(net) => bewerter = Some(Bewerter::new(net, cache_mb)),
            Err(fehler) => {
                eprintln!("{fehler}");
                std::process::exit(2);
            }
        }
    }

    for zeile in stdin.lock().lines() {
        let Ok(zeile) = zeile else { break };
        let teile: Vec<&str> = zeile.split_whitespace().collect();
        let Some(&befehl) = teile.first() else { continue };
        match befehl {
            "uci" => {
                println!("id name Schach-RL Rust {}", env!("CARGO_PKG_VERSION"));
                println!("id author Projekt Schach-RL");
                println!("option name Gewichte type string default <leer>");
                println!("option name Hash type spin default 32 min 1 max 4096");
                println!("option name Tiefe type spin default 4 min 1 max {MAX_TIEFE}");
                println!("option name Deckel type string default 0.9");
                println!("option name Gamma type string default 0.99");
                println!("option name Suchtabelle type check default true");
                println!("option name Reduktionen type check default true");
                println!("option name Pythontreu type check default false");
                println!("option name Blattausgabe type check default false");
                println!("uciok");
            }
            "isready" => println!("readyok"),
            "setoption" => {
                let name = zahl::<String>(&teile, "name").unwrap_or_default().to_lowercase();
                let wert_ab = teile.iter().position(|&t| t == "value").map_or(teile.len(), |i| i + 1);
                let wert = teile[wert_ab.min(teile.len())..].join(" ");
                match name.as_str() {
                    "gewichte" => match Net::load(&wert) {
                        Ok(net) => bewerter = Some(Bewerter::new(net, cache_mb)),
                        Err(fehler) => println!("info string Fehler: {fehler}"),
                    },
                    "hash" => {
                        cache_mb = wert.parse().unwrap_or(cache_mb);
                        if let Some(alt) = bewerter.take() {
                            bewerter = Some(Bewerter::new(alt.net, cache_mb));
                        }
                    }
                    "tiefe" => tiefe_vorgabe = wert.parse().unwrap_or(tiefe_vorgabe),
                    "deckel" => optionen.cap = wert.parse().ok().filter(|&c: &f64| c > 0.0),
                    "gamma" => optionen.gamma = wert.parse().unwrap_or(optionen.gamma),
                    "suchtabelle" => optionen.tt = wert == "true",
                    "reduktionen" => optionen.reduktionen = wert == "true",
                    "pythontreu" => treu = wert == "true",
                    "blattausgabe" => blattausgabe = wert == "true",
                    _ => {}
                }
            }
            "ucinewgame" => {
                if let Some(b) = bewerter.as_mut() {
                    b.leeren();
                }
            }
            "position" => match lies_position(&teile[1..]) {
                Some(neu) => partie = neu,
                None => println!("info string Fehler: Stellung nicht lesbar"),
            },
            "go" => {
                let Some(bw) = bewerter.as_mut() else {
                    println!("info string Fehler: keine Gewichte geladen (setoption name Gewichte value PFAD)");
                    println!("bestmove 0000");
                    out.flush().ok();
                    continue;
                };
                let mut zeit: Option<f64> = zahl::<f64>(&teile, "movetime").map(|ms| ms / 1000.0);
                let tiefe = zahl::<i32>(&teile, "depth");
                if zeit.is_none() && tiefe.is_none() {
                    // Partie mit Uhr: ein Dreissigstel der Restzeit plus der halbe Zuschlag.
                    let (uhr, plus) = if partie.pos.turn() == Color::White { ("wtime", "winc") } else { ("btime", "binc") };
                    if let Some(rest) = zahl::<f64>(&teile, uhr) {
                        let inc = zahl::<f64>(&teile, plus).unwrap_or(0.0);
                        zeit = Some(((rest / 30.0 + inc / 2.0).min(rest / 2.0) / 1000.0).max(0.01));
                    }
                }
                let tiefe = tiefe.unwrap_or(if zeit.is_some() { MAX_TIEFE } else { tiefe_vorgabe }).clamp(1, MAX_TIEFE);
                bw.treu = treu;
                let start = std::time::Instant::now();
                let mut sucher = Sucher::new(bw, &optionen, partie.verlauf.clone());
                sucher.linien = blattausgabe;
                let ergebnis = sucher.suche(&partie.pos, tiefe, zeit, |d, wert, zug, s| {
                    let ms = start.elapsed().as_millis();
                    println!(
                        "info depth {d} score cp {} nodes {} time {ms} pv {}",
                        (wert * 1000.0).round() as i64,
                        s.blaetter(),
                        zug.map_or("0000".to_string(), uci)
                    );
                });
                println!(
                    "info string wert {:.9} tiefe {} blaetter {} knoten {}",
                    ergebnis.wert, ergebnis.tiefe, ergebnis.blaetter, ergebnis.knoten
                );
                if blattausgabe {
                    let zuege: Vec<String> =
                        ergebnis.linie.iter().filter(|&&c| c < LINIE_LUECKE).map(|&c| uci(c)).collect();
                    println!(
                        "info string blatt wert {:?} exakt {} luecke {} pv {}",
                        ergebnis.wert,
                        u8::from(ergebnis.linie.last() == Some(&LINIE_EXAKT)),
                        u8::from(ergebnis.linie.contains(&LINIE_LUECKE)),
                        zuege.join(" ")
                    );
                }
                println!("bestmove {}", ergebnis.zug.map_or("0000".to_string(), uci));
            }
            "bewertung" => {
                if let Some(bw) = bewerter.as_mut() {
                    let v = bw.net.value(&partie.pos);
                    let (phi, material, zentrum, eigene, gegner) = bw.phi.teile(&partie.pos);
                    println!("bewertung v {v:.9} phi {phi:.17} material {material} zentrum {zentrum:.17} eigene {eigene} gegner {gegner}");
                } else {
                    println!("info string Fehler: keine Gewichte geladen");
                }
            }
            "zuege" => {
                let zuege: Vec<String> = legale_zuege(&partie.pos).into_iter().map(|m| uci(code(m))).collect();
                println!("zuege {}", zuege.join(" "));
            }
            "quit" => break,
            _ => {}
        }
        out.flush().ok();
    }
}
