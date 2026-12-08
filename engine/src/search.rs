//! Suche, übertragen aus Code/rl/suche2.py (Schnellsucher) und Code/rl/search.py
//! (Ruhesuche mit ruhe_schach). Die Zugreihenfolge folgt python-chess, damit
//! beide Programme bei gleicher Tiefe dieselben Züge wählen.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

use shakmaty::zobrist::Zobrist64;
use shakmaty::{CastlingMode, Chess, EnPassantMode, FromSetup, Move, Position, Role, Square};

use crate::eval::{piece_value, static_exchange, Net, Phi};

pub const QUIESCENCE_PLIES: i32 = 6;
const INF: f64 = f64::INFINITY;

const EXAKT: u8 = 0;
const UNTERE: u8 = 1;
const OBERE: u8 = 2;

const OFFEN: u8 = 1;
const MATT: u8 = 2;
const REMIS: u8 = 3;

/// Marken am Ende einer Hauptvariante (nur mit 'linien'): Die Variante endet in
/// einem exakten Wert (Matt, Remis, Wiederholung) bzw. an einem Tabellentreffer,
/// zu dem keine Variante vorliegt. Zugcodes bleiben unter 0x5000.
pub const LINIE_EXAKT: u16 = 0xFFFF;
pub const LINIE_LUECKE: u16 = 0xFFFE;

fn kette(code: u16, rest: Vec<u16>) -> Vec<u16> {
    let mut linie = Vec::with_capacity(rest.len() + 1);
    linie.push(code);
    linie.extend(rest);
    linie
}

// ---------------------------------------------------------------------------
// Züge wie in python-chess: (von, nach, Umwandlung), Rochade als Königszug.
// ---------------------------------------------------------------------------

fn ziel(m: Move) -> Square {
    match m {
        Move::Castle { king, rook } => {
            let file = if rook > king { shakmaty::File::G } else { shakmaty::File::C };
            Square::from_coords(file, king.rank())
        }
        _ => m.to(),
    }
}

fn umwandlung(m: Move) -> u16 {
    match m.promotion() {
        Some(Role::Queen) => 1,
        Some(Role::Rook) => 2,
        Some(Role::Bishop) => 3,
        Some(Role::Knight) => 4,
        _ => 0,
    }
}

pub fn code(m: Move) -> u16 {
    let from = u16::from(m.from().expect("kein Einsetzzug"));
    from | (u16::from(ziel(m)) << 6) | (umwandlung(m) << 12)
}

pub fn uci(code: u16) -> String {
    let name = |s: u16| {
        let s = s as u8;
        format!("{}{}", (b'a' + (s & 7)) as char, (b'1' + (s >> 3)) as char)
    };
    let promo = ["", "q", "r", "b", "n"][(code >> 12) as usize];
    format!("{}{}{}", name(code & 63), name((code >> 6) & 63), promo)
}

/// Legale Züge in der Reihenfolge, in der python-chess sie erzeugt: im Schach
/// zuerst die Königszüge; dann Figurenzüge, Rochaden, Bauernschläge, einfache
/// und doppelte Bauernzüge, en passant. Innerhalb davon absteigend nach
/// Ausgangs- und Zielfeld, Umwandlungen in der Folge Dame, Turm, Läufer, Springer.
pub fn legale_zuege(pos: &Chess) -> Vec<Move> {
    let in_check = pos.is_check();
    let mut moves: Vec<(u32, Move)> = pos
        .legal_moves()
        .into_iter()
        .map(|m| {
            let from = u32::from(m.from().expect("kein Einsetzzug"));
            let to = u32::from(ziel(m));
            let klasse = match m {
                Move::Castle { .. } => 2,
                Move::EnPassant { .. } => 6,
                Move::Normal { role: Role::Pawn, capture: Some(_), .. } => 3,
                Move::Normal { role: Role::Pawn, .. } => {
                    if from.abs_diff(to) == 16 {
                        5
                    } else {
                        4
                    }
                }
                Move::Normal { role: Role::King, .. } if in_check => 0,
                _ => 1,
            };
            // Einfache Bauernzüge laufen in python-chess über das Zielfeld,
            // das ist dieselbe Reihenfolge wie über das Ausgangsfeld.
            let key = (klasse << 16) | ((63 - from) << 10) | ((63 - to) << 4) | u32::from(umwandlung(m));
            (key, m)
        })
        .collect();
    moves.sort_unstable_by_key(|(key, _)| *key);
    moves.into_iter().map(|(_, m)| m).collect()
}

/// search._tactical_moves: Schlagzüge (ohne Unterverwandlung), danach
/// Umwandlungen zur Dame ohne Schlag.
fn taktische_zuege(pos: &Chess) -> Vec<Move> {
    let alle = legale_zuege(pos);
    let ok = |m: &Move| matches!(m.promotion(), None | Some(Role::Queen));
    let mut moves: Vec<Move> = alle.iter().copied().filter(|m| m.is_capture() && ok(m)).collect();
    moves.extend(alle.iter().copied().filter(|m| !m.is_capture() && m.promotion() == Some(Role::Queen)));
    moves
}

// ---------------------------------------------------------------------------
// Stellungsschlüssel, Vorgeschichte
// ---------------------------------------------------------------------------

#[inline]
pub fn stellungsschluessel(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

/// Schlüssel samt Zugzähler (wie _Schnellsucher._key).
#[inline]
fn mit_zaehler(th: u64, pos: &Chess) -> u64 {
    th ^ u64::from(pos.halfmoves()).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Board.is_irreversible von python-chess, ausgewertet vor dem Zug.
#[inline]
pub fn unumkehrbar(pos: &Chess, m: Move, child: &Chess, legal_ep: bool) -> bool {
    m.is_zeroing() || legal_ep || pos.castles().castling_rights() != child.castles().castling_rights()
}

#[inline]
pub fn hat_legales_ep(pos: &Chess) -> bool {
    pos.maybe_ep_square().is_some() && pos.legal_ep_square().is_some()
}

/// Zug ausführen wie Board.push(Move.null()): Zugrecht wechselt, en passant
/// verfällt, der Zugzähler läuft weiter.
fn nullzug(pos: &Chess) -> Option<Chess> {
    let mut setup = pos.to_setup(EnPassantMode::Always);
    setup.swap_turn();
    setup.ep_square = None;
    setup.halfmoves += 1;
    Chess::from_setup(setup, CastlingMode::Standard).ok()
}

/// engine.terminal_value: +1 Matt, 0 Remis, None wenn die Partie weitergeht.
fn partieende(pos: &Chess) -> u8 {
    if pos.legal_moves().is_empty() {
        return if pos.is_check() { MATT } else { REMIS };
    }
    if pos.is_insufficient_material() || pos.halfmoves() >= 100 {
        return REMIS;
    }
    OFFEN
}

#[derive(Default)]
pub struct Identitaet(u64);

impl Hasher for Identitaet {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

#[derive(Clone, Copy)]
struct Eintrag {
    depth: i32,
    value: f64,
    kind: u8,
    mv: Option<u16>,
}

#[derive(Clone, Copy, Default)]
struct Bewertung {
    key: u64,
    total: f32,
    art: u8,
    runde: u16,
}

/// Netz, Φ und der Bewertungs-Cache. Der Cache bleibt über Züge hinweg gültig,
/// solange das Netz dasselbe ist.
///
/// Python (suche2.py) legt den Cache je Suche neu an und unterscheidet im
/// Schlüssel nicht, ob das En-passant-Merkmal des Netzes gesetzt ist (Doppel-
/// schritt ohne legales Schlagen): Zwei solche Stellungen teilen sich dort den
/// Wert derjenigen, die zuerst bewertet wurde. Hier gehört das Merkmal zum
/// Schlüssel. Mit 'treu' rechnet die Engine stattdessen genau wie Python; das
/// dient dem Vergleich Zug für Zug.
pub struct Bewerter {
    pub net: Net,
    pub phi: Phi,
    pub treu: bool,
    cache: Vec<Bewertung>,
    runde: u16,
}

impl Bewerter {
    pub fn new(net: Net, cache_mb: usize) -> Bewerter {
        let entries = (cache_mb.max(1) * 1024 * 1024 / std::mem::size_of::<Bewertung>()).next_power_of_two() / 2;
        Bewerter { net, phi: Phi::new(), treu: false, cache: vec![Bewertung::default(); entries.max(1024)], runde: 1 }
    }

    pub fn leeren(&mut self) {
        self.cache.fill(Bewertung::default());
        self.runde = 1;
    }

    /// Vor jeder Suche: im Python-treuen Modus gelten ältere Einträge nicht mehr.
    pub fn neue_suche(&mut self) {
        if self.treu {
            if self.runde == u16::MAX {
                self.leeren();
            } else {
                self.runde += 1;
            }
        }
    }

    #[inline]
    fn schluessel(&self, th: u64, pos: &Chess) -> u64 {
        let key = mit_zaehler(th, pos);
        if !self.treu && pos.maybe_ep_square().is_some() {
            key ^ 0xD1B5_4A32_D192_ED03
        } else {
            key
        }
    }

    #[inline]
    fn lies(&self, key: u64) -> Option<Bewertung> {
        let hit = self.cache[(key as usize) & (self.cache.len() - 1)];
        (hit.art != 0 && hit.key == key && hit.runde == self.runde).then_some(hit)
    }

    #[inline]
    fn schreibe(&mut self, key: u64, total: f32, art: u8) {
        let slot = (key as usize) & (self.cache.len() - 1);
        self.cache[slot] = Bewertung { key, total, art, runde: self.runde };
    }

    /// Rohe Gesamtbewertung V (+ Φ bei Modellen mit Shaping), float32 wie in Python.
    pub fn gesamt(&mut self, pos: &Chess) -> f32 {
        let v = self.net.value(pos);
        if self.net.shaped {
            v + self.phi.potential(pos) as f32
        } else {
            v
        }
    }
}

pub struct Optionen {
    pub gamma: f64,
    pub cap: Option<f64>,
    pub tt: bool,
    pub reduktionen: bool,
}

struct Kind {
    code: u16,
    pos: Chess,
    th: u64,
    irr: bool,
    /// Ein-Zug-Bewertung, über float32 gerundet wie in Python.
    score: f64,
    /// Gestauchte Gesamtbewertung der Folgestellung; None: Wert ist exakt.
    total: Option<f64>,
}

pub struct Ergebnis {
    pub zug: Option<u16>,
    pub wert: f64,
    pub tiefe: i32,
    pub blaetter: u64,
    pub knoten: u64,
    /// Hauptvariante bis zum Blatt samt Ruhesuche; leer ohne 'linien'.
    pub linie: Vec<u16>,
}

pub struct Sucher<'a> {
    bw: &'a mut Bewerter,
    opt: &'a Optionen,
    /// (Stellungsschlüssel, war der Zug hierher unumkehrbar) ab Partiebeginn.
    verlauf: Vec<(u64, bool)>,
    tt: HashMap<u64, Eintrag, BuildHasherDefault<Identitaet>>,
    killers: Vec<Option<u16>>,
    killers2: Vec<Vec<u16>>,
    history: Vec<i64>,
    root_best: Option<u16>,
    root_order: Vec<u16>,
    deadline: Option<Instant>,
    zeit_aktiv: bool,
    abbruch: bool,
    blaetter: u64,
    knoten: u64,
    /// Hauptvariante mitführen (für TD-Leaf). Rein zusätzlich: Die Suche
    /// rechnet mit und ohne dieselben Werte und besucht dieselben Knoten.
    pub linien: bool,
    /// Varianten zu den exakten Einträgen der Suchtabelle, damit die
    /// Hauptvariante nicht an einem Tabellentreffer endet.
    tt_linien: HashMap<u64, Vec<u16>, BuildHasherDefault<Identitaet>>,
}

impl<'a> Sucher<'a> {
    pub fn new(bw: &'a mut Bewerter, opt: &'a Optionen, verlauf: Vec<(u64, bool)>) -> Sucher<'a> {
        bw.neue_suche();
        Sucher {
            bw,
            opt,
            verlauf,
            tt: HashMap::default(),
            killers: Vec::new(),
            killers2: Vec::new(),
            history: vec![0; 4096],
            root_best: None,
            root_order: Vec::new(),
            deadline: None,
            zeit_aktiv: false,
            abbruch: false,
            blaetter: 0,
            knoten: 0,
            linien: false,
            tt_linien: HashMap::default(),
        }
    }

    /// Variante aus einem Zug mit exaktem Wert; leer ohne 'linien'.
    #[inline]
    fn exakt_linie(&self, code: u16) -> Vec<u16> {
        if self.linien {
            vec![code, LINIE_EXAKT]
        } else {
            Vec::new()
        }
    }

    #[inline]
    fn zug_linie(&self, code: u16) -> Vec<u16> {
        if self.linien {
            vec![code]
        } else {
            Vec::new()
        }
    }

    #[inline]
    fn squash(&self, total: f32) -> f32 {
        match self.opt.cap {
            Some(cap) => (cap * (f64::from(total) / cap).tanh()) as f32,
            None => total,
        }
    }

    /// Board.is_repetition(count) für die oberste Stellung des Verlaufs.
    fn wiederholung(&self, count: usize) -> bool {
        let top = self.verlauf.len() - 1;
        let current = self.verlauf[top].0;
        let mut need = count - 1;
        let mut i = top;
        while i > 0 {
            if self.verlauf[i].1 {
                break;
            }
            i -= 1;
            if self.verlauf[i].0 == current {
                need -= 1;
                if need == 0 {
                    return true;
                }
            }
        }
        false
    }

    /// Partieende und rohe Gesamtbewertung einer Stellung, über den Cache.
    fn bewerte(&mut self, pos: &Chess, th: u64) -> (u8, f32) {
        let key = self.bw.schluessel(th, pos);
        if let Some(hit) = self.bw.lies(key) {
            return (hit.art, hit.total);
        }
        let art = partieende(pos);
        let total = if art == OFFEN {
            self.blaetter += 1;
            self.bw.gesamt(pos)
        } else {
            0.0
        };
        self.bw.schreibe(key, total, art);
        (art, total)
    }

    /// _Schnellsucher._total: rohe Gesamtbewertung der obersten Stellung.
    fn total(&mut self, pos: &Chess) -> f32 {
        // potential_open: Bei fünffacher Wiederholung ist Φ null.
        if self.bw.net.shaped && self.wiederholung(5) {
            return self.bw.net.value(pos);
        }
        let th = self.verlauf[self.verlauf.len() - 1].0;
        let key = self.bw.schluessel(th, pos);
        if let Some(hit) = self.bw.lies(key) {
            if hit.art == OFFEN {
                return hit.total;
            }
        }
        self.blaetter += 1;
        let total = self.bw.gesamt(pos);
        self.bw.schreibe(key, total, OFFEN);
        total
    }

    /// _Schnellsucher._children: Ein-Zug-Bewertung der Züge und ihre Reihenfolge
    /// (absteigend, bei Gleichstand in der gegebenen Folge).
    fn kinder(&mut self, pos: &Chess, moves: &[Move]) -> (Vec<Kind>, Vec<usize>) {
        let legal_ep = hat_legales_ep(pos);
        let mut kinder = Vec::with_capacity(moves.len());
        for &mv in moves {
            let mut child = pos.clone();
            child.play_unchecked(mv);
            let th = stellungsschluessel(&child);
            let irr = unumkehrbar(pos, mv, &child, legal_ep);
            let (art, roh) = self.bewerte(&child, th);
            let (score, total) = match art {
                MATT => (1.0, None),
                REMIS => (0.0, None),
                _ => {
                    let mut wiederholt = false;
                    if !irr {
                        self.verlauf.push((th, irr));
                        wiederholt = self.wiederholung(2);
                        self.verlauf.pop();
                    }
                    if wiederholt {
                        (0.0, None)
                    } else {
                        let total = f64::from(self.squash(roh));
                        (f64::from((-self.opt.gamma * total) as f32), Some(total))
                    }
                }
            };
            kinder.push(Kind { code: code(mv), pos: child, th, irr, score, total });
        }
        let mut order: Vec<usize> = (0..kinder.len()).collect();
        order.sort_by(|&a, &b| kinder[b].score.partial_cmp(&kinder[a].score).unwrap());
        (kinder, order)
    }

    /// shaping.loses_material: Verschenkt dieser Zug Material?
    fn verliert_material(pos: &Chess, mv: Move) -> bool {
        let gain = mv.capture().map_or(0, piece_value);
        let mut child = pos.clone();
        child.play_unchecked(mv);
        static_exchange(&child, mv.to()) - gain > 0
    }

    /// Ruhesuche mit Schach-Verlängerung (search._quiesce_mit_schach). Rückgabe:
    /// Wert, ob eine Zugfolge angehängt wurde, und (mit 'linien') diese Zugfolge.
    fn ruhesuche(
        &mut self,
        pos: &Chess,
        stand_pat: f64,
        mut alpha: f64,
        beta: f64,
        plies: i32,
    ) -> (f64, bool, Vec<u16>) {
        if plies == 0 {
            return (stand_pat, false, Vec::new());
        }
        let mut best;
        let moves: Vec<Move>;
        if pos.is_check() {
            best = -INF;
            moves = legale_zuege(pos);
        } else {
            best = stand_pat;
            if best >= beta {
                return (best, false, Vec::new());
            }
            alpha = alpha.max(best);
            moves = taktische_zuege(pos).into_iter().filter(|&m| !Self::verliert_material(pos, m)).collect();
        }
        if moves.is_empty() {
            return (best, false, Vec::new());
        }
        let mut line = false;
        let mut pv: Vec<u16> = Vec::new();
        let (kinder, order) = self.kinder(pos, &moves);
        let gamma = self.opt.gamma;
        for i in order {
            let k = &kinder[i];
            let mut rest: Vec<u16> = Vec::new();
            let value = match k.total {
                None => {
                    if self.linien {
                        rest.push(LINIE_EXAKT);
                    }
                    k.score
                }
                Some(total) => {
                    if k.score <= alpha && !k.pos.is_check() {
                        // Der Gegner darf stehen bleiben, mehr als die Ein-Zug-Bewertung ist der Zug nicht wert.
                        if k.score > best {
                            best = k.score;
                            line = true;
                            pv = self.zug_linie(k.code);
                        }
                        continue;
                    }
                    self.verlauf.push((k.th, k.irr));
                    let (reply, folge, weiter) =
                        self.ruhesuche(&k.pos, total, -beta / gamma, -alpha / gamma, plies - 1);
                    self.verlauf.pop();
                    if folge {
                        rest = weiter;
                        -gamma * reply
                    } else {
                        k.score
                    }
                }
            };
            if value > best {
                best = value;
                line = true;
                if self.linien {
                    pv = kette(k.code, rest);
                }
            }
            if best >= beta {
                break;
            }
            alpha = alpha.max(best);
        }
        (best, line, pv)
    }

    /// search._frontier_value: Ein-Zug-Bewertung plus Ruhesuche. Dazu (mit
    /// 'linien') die Variante ab diesem Zug.
    fn front_wert(&mut self, k: &Kind, alpha: f64, beta: f64) -> (f64, Vec<u16>) {
        let total = match k.total {
            Some(total) if k.score > alpha => total,
            Some(_) => return (k.score, self.zug_linie(k.code)),
            None => return (k.score, self.exakt_linie(k.code)),
        };
        let gamma = self.opt.gamma;
        self.verlauf.push((k.th, k.irr));
        let (reply, folge, rest) = self.ruhesuche(&k.pos, total, -beta / gamma, -alpha / gamma, QUIESCENCE_PLIES);
        self.verlauf.pop();
        if folge {
            (-gamma * reply, if self.linien { kette(k.code, rest) } else { Vec::new() })
        } else {
            (k.score, self.zug_linie(k.code))
        }
    }

    fn merke_killer(&mut self, ply: usize, mv: u16) {
        if self.killers.len() <= ply {
            self.killers.resize(ply + 1, None);
            self.killers2.resize(ply + 1, Vec::new());
        }
        let list = &mut self.killers2[ply];
        list.retain(|&m| m != mv);
        list.insert(0, mv);
        list.truncate(2);
        self.killers[ply] = Some(mv);
    }

    /// _ordered_inner_moves: Tabellenzug, Schlagzüge nach Opferwert, Killer,
    /// ruhige Züge nach Erfolgsgeschichte.
    fn innere_folge(&self, pos: &Chess, moves: &[Move], codes: &[u16], tt_move: Option<u16>, ply: usize) -> Vec<usize> {
        let mut ordered: Vec<usize> = Vec::with_capacity(moves.len());
        let mut drin = vec![false; moves.len()];
        let position = |c: u16| codes.iter().position(|&x| x == c);
        if let Some(i) = tt_move.and_then(position) {
            ordered.push(i);
            drin[i] = true;
        }
        let board = pos.board();
        let mut tactical: Vec<(i32, i32, usize)> = Vec::new();
        let mut quiet: Vec<(i64, usize)> = Vec::new();
        for (index, &mv) in moves.iter().enumerate() {
            if drin[index] {
                continue;
            }
            let capture = mv.is_capture();
            let queen_promotion = mv.promotion() == Some(Role::Queen);
            if capture || queen_promotion {
                let mut victim = mv.capture().map_or(0, piece_value);
                if queen_promotion && !capture {
                    victim = piece_value(Role::Queen) - piece_value(Role::Pawn);
                }
                let attacker = board.role_at(mv.from().unwrap()).map_or(1, piece_value);
                tactical.push((-victim, attacker, index));
            } else {
                quiet.push((-self.history[usize::from(codes[index] & 0xFFF)], index));
            }
        }
        tactical.sort();
        for (_, _, i) in tactical {
            ordered.push(i);
            drin[i] = true;
        }
        if let Some(list) = self.killers2.get(ply) {
            for &killer in list {
                if let Some(i) = position(killer) {
                    if !drin[i] {
                        ordered.push(i);
                        drin[i] = true;
                    }
                }
            }
        }
        quiet.sort_by_key(|(h, _)| *h);
        for (_, i) in quiet {
            if !drin[i] {
                ordered.push(i);
                drin[i] = true;
            }
        }
        ordered
    }

    #[allow(clippy::too_many_arguments)]
    fn speichere(
        &mut self,
        key: u64,
        depth: i32,
        value: f64,
        alpha0: f64,
        beta0: f64,
        mv: Option<u16>,
        linie: &[u16],
    ) {
        if !self.opt.tt {
            return;
        }
        let kind = if value <= alpha0 {
            OBERE
        } else if value >= beta0 {
            UNTERE
        } else {
            EXAKT
        };
        match self.tt.get(&key) {
            Some(old) if depth < old.depth => {}
            _ => {
                self.tt.insert(key, Eintrag { depth, value, kind, mv });
                if self.linien {
                    if kind == EXAKT {
                        self.tt_linien.insert(key, linie.to_vec());
                    } else {
                        self.tt_linien.remove(&key);
                    }
                }
            }
        }
    }

    /// Wert und bester Zug aus Sicht der Zugpartei (_Schnellsucher.negamax).
    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        pos: &Chess,
        depth: i32,
        mut alpha: f64,
        beta: f64,
        ply: usize,
        root: bool,
        null_ok: bool,
    ) -> (f64, Option<u16>, Vec<u16>) {
        self.knoten += 1;
        if self.zeit_aktiv && self.knoten & 31 == 0 {
            if let Some(deadline) = self.deadline {
                if Instant::now() > deadline {
                    self.abbruch = true;
                }
            }
        }
        if self.abbruch {
            return (0.0, None, Vec::new());
        }
        let gamma = self.opt.gamma;

        if depth <= 0 {
            if pos.legal_moves().is_empty() {
                return (0.0, None, Vec::new());
            }
            let roh = self.total(pos);
            let stand = f64::from(self.squash(roh));
            let (value, _, linie) = self.ruhesuche(pos, stand, alpha, beta, QUIESCENCE_PLIES);
            return (value, None, linie);
        }

        let (alpha0, beta0) = (alpha, beta);
        let th = self.verlauf[self.verlauf.len() - 1].0;
        let key = mit_zaehler(th, pos);
        let mut tt_move = None;
        if self.opt.tt {
            if let Some(&e) = self.tt.get(&key) {
                tt_move = e.mv;
                if ply > 0 && !root && e.depth >= depth {
                    let schnitt = match e.kind {
                        EXAKT => true,
                        UNTERE => e.value >= beta,
                        _ => e.value <= alpha,
                    };
                    if schnitt {
                        let linie = if self.linien && e.kind == EXAKT {
                            self.tt_linien.get(&key).cloned().unwrap_or_else(|| vec![LINIE_LUECKE])
                        } else {
                            Vec::new()
                        };
                        return (e.value, e.mv, linie);
                    }
                }
            }
        }

        let moves = legale_zuege(pos);
        if moves.is_empty() {
            return (0.0, None, Vec::new());
        }
        let codes: Vec<u16> = moves.iter().map(|&m| code(m)).collect();
        let stelle = |c: u16| codes.iter().position(|&x| x == c);

        let folge: Vec<usize>;
        if root {
            if depth == 1 {
                let (kinder, order) = self.kinder(pos, &moves);
                self.root_order = order.iter().map(|&i| kinder[i].code).collect();
                let (mut best, mut best_move) = (-INF, None);
                let mut pv: Vec<u16> = Vec::new();
                for i in order {
                    let k = &kinder[i];
                    let (value, linie) = if k.total.is_none() {
                        (k.score, self.exakt_linie(k.code))
                    } else if k.score <= alpha {
                        if k.score > best {
                            best = k.score;
                            best_move = Some(k.code);
                            pv = self.zug_linie(k.code);
                        }
                        break;
                    } else {
                        self.front_wert(k, alpha, beta)
                    };
                    if value > best {
                        best = value;
                        best_move = Some(k.code);
                        pv = linie;
                    }
                    if best >= beta {
                        break;
                    }
                    alpha = alpha.max(best);
                }
                self.speichere(key, depth, best, alpha0, beta0, best_move, &pv);
                return (best, best_move, pv);
            }
            let mut order: Vec<usize> = Vec::with_capacity(moves.len());
            let mut drin = vec![false; moves.len()];
            let kandidaten = self.root_best.into_iter().chain(self.root_order.iter().copied());
            for c in kandidaten {
                if let Some(i) = stelle(c) {
                    if !drin[i] {
                        order.push(i);
                        drin[i] = true;
                    }
                }
            }
            order.extend((0..moves.len()).filter(|&i| !drin[i]));
            folge = order;
        } else {
            if self.opt.reduktionen && depth >= 3 && ply > 0 && null_ok {
                let b = pos.board();
                let has_non_pawn = !(pos.us() & !(b.pawns() | b.kings())).is_empty();
                if !pos.is_check() && has_non_pawn && beta < 0.85 && beta > -INF {
                    if let Some(null) = nullzug(pos) {
                        self.verlauf.push((stellungsschluessel(&null), hat_legales_ep(pos)));
                        let (reply, _, _) = self.negamax(
                            &null,
                            depth - 3,
                            -beta / gamma,
                            -(beta - 1e-4) / gamma,
                            ply + 1,
                            false,
                            false,
                        );
                        self.verlauf.pop();
                        if self.abbruch {
                            return (0.0, None, Vec::new());
                        }
                        let value = -gamma * reply;
                        if value >= beta {
                            return (value, None, Vec::new());
                        }
                    }
                }
            }
            folge = self.innere_folge(pos, &moves, &codes, tt_move, ply);
        }

        let (mut best, mut best_move) = (-INF, None);
        let mut pv: Vec<u16> = Vec::new();

        if depth == 1 && !root {
            let mut candidate = self.killers.get(ply).copied().flatten().filter(|&c| stelle(c).is_some());
            if candidate.is_none() {
                candidate = tt_move.filter(|&c| stelle(c).is_some());
            }
            let mut tried = None;
            if let Some(c) = candidate {
                let i = stelle(c).unwrap();
                tried = Some(i);
                let (kinder, _) = self.kinder(pos, &moves[i..=i]);
                (best, pv) = self.front_wert(&kinder[0], alpha, beta);
                best_move = Some(c);
                if best >= beta {
                    self.merke_killer(ply, c);
                    self.speichere(key, depth, best, alpha0, beta0, best_move, &pv);
                    return (best, best_move, pv);
                }
                alpha = alpha.max(best);
            }
            let remaining: Vec<Move> =
                moves.iter().enumerate().filter(|(i, _)| Some(*i) != tried).map(|(_, &m)| m).collect();
            let (kinder, order) = self.kinder(pos, &remaining);
            for i in order {
                let k = &kinder[i];
                let (value, linie) = if k.total.is_none() {
                    (k.score, self.exakt_linie(k.code))
                } else if k.score <= alpha {
                    if k.score > best {
                        best = k.score;
                        best_move = Some(k.code);
                        pv = self.zug_linie(k.code);
                    }
                    break;
                } else {
                    self.front_wert(k, alpha, beta)
                };
                if value > best {
                    best = value;
                    best_move = Some(k.code);
                    pv = linie;
                }
                if best >= beta {
                    self.merke_killer(ply, k.code);
                    break;
                }
                alpha = alpha.max(best);
            }
            self.speichere(key, depth, best, alpha0, beta0, best_move, &pv);
            return (best, best_move, pv);
        }

        let in_check = pos.is_check();
        let legal_ep = hat_legales_ep(pos);
        for (index, &i) in folge.iter().enumerate() {
            let mv = moves[i];
            let c = codes[i];
            let mut child = pos.clone();
            child.play_unchecked(mv);
            let gives_check = child.is_check();
            let irr = unumkehrbar(pos, mv, &child, legal_ep);
            let quiet = !mv.is_capture() && mv.promotion().is_none();

            let child_th = stellungsschluessel(&child);
            self.verlauf.push((child_th, irr));
            let mut rest: Vec<u16> = Vec::new();
            let exakt = match partieende(&child) {
                MATT => Some(1.0),
                REMIS => Some(0.0),
                _ if !irr && self.wiederholung(2) => Some(0.0),
                _ => None,
            };
            let value = match exakt {
                Some(v) => {
                    if self.linien {
                        rest.push(LINIE_EXAKT);
                    }
                    v
                }
                None => {
                    let mut value = None;
                    if self.opt.reduktionen && depth >= 3 && index >= 3 && quiet && !in_check && !gives_check {
                        let (reply, _, weiter) =
                            self.negamax(&child, depth - 2, -beta / gamma, -alpha / gamma, ply + 1, false, true);
                        let reduced = -gamma * reply;
                        if reduced <= alpha {
                            value = Some(reduced);
                            rest = weiter;
                        }
                    }
                    match value {
                        Some(v) => v,
                        None if self.abbruch => 0.0,
                        None => {
                            let (reply, _, weiter) =
                                self.negamax(&child, depth - 1, -beta / gamma, -alpha / gamma, ply + 1, false, true);
                            rest = weiter;
                            -gamma * reply
                        }
                    }
                }
            };
            self.verlauf.pop();
            if self.abbruch {
                return (0.0, None, Vec::new());
            }

            if value > best {
                best = value;
                best_move = Some(c);
                if self.linien {
                    pv = kette(c, rest);
                }
            }
            if best >= beta {
                if quiet {
                    self.merke_killer(ply, c);
                    self.history[usize::from(c & 0xFFF)] += i64::from(depth * depth);
                }
                break;
            }
            alpha = alpha.max(best);
        }

        self.speichere(key, depth, best, alpha0, beta0, best_move, &pv);
        (best, best_move, pv)
    }

    /// schnellsuche(): iterativ vertiefen, Ergebnis der letzten fertigen Runde.
    /// 'melde' bekommt nach jeder fertigen Runde (Tiefe, Wert, Zug, Sucher).
    pub fn suche(
        &mut self,
        pos: &Chess,
        depth: i32,
        zeit: Option<f64>,
        mut melde: impl FnMut(i32, f64, Option<u16>, &Sucher),
    ) -> Ergebnis {
        let mut ergebnis = Ergebnis { zug: None, wert: 0.0, tiefe: 0, blaetter: 0, knoten: 0, linie: Vec::new() };
        if pos.legal_moves().is_empty() {
            return ergebnis;
        }
        let started = Instant::now();
        self.deadline = zeit.map(|z| started + std::time::Duration::from_secs_f64(z));
        for current in 1..=depth {
            self.zeit_aktiv = zeit.is_some() && current >= 2;
            let (value, mv, linie) = self.negamax(pos, current, -INF, INF, 0, true, true);
            if self.abbruch {
                break;
            }
            ergebnis.linie = linie;
            ergebnis.zug = mv;
            ergebnis.wert = value;
            ergebnis.tiefe = current;
            self.root_best = mv;
            melde(current, value, mv, self);
            if let Some(z) = zeit {
                if started.elapsed().as_secs_f64() > 0.4 * z {
                    break;
                }
            }
        }
        ergebnis.blaetter = self.blaetter;
        ergebnis.knoten = self.knoten;
        ergebnis
    }

    pub fn blaetter(&self) -> u64 {
        self.blaetter
    }
}

/// UCI-Zug (z. B. e7e8q, Rochade als Königszug) in der Stellung nachschlagen.
pub fn finde_zug(pos: &Chess, text: &str) -> Option<Move> {
    pos.legal_moves().into_iter().find(|&m| uci(code(m)) == text)
}
