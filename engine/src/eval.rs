//! Bewertung: V (Netz) und Φ (Potential), übertragen aus Code/rl/features.py,
//! valuenet.py und shaping.py. Reihenfolgen von Summen und Schleifen folgen dem
//! Python-Code, damit die Werte bis auf Fliesskomma-Rauschen gleich sind.

use std::fs;

use shakmaty::{attacks, Bitboard, CastlingSide, Chess, Color, Position, Role, Square};

const MAGIC: &[u8; 8] = b"SNETZ01\0";
const PIECE_FEATURES: usize = 768;

pub struct Net {
    pub input: usize,
    pub hidden: usize,
    pub shaped: bool,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: f32,
    acc: Vec<f32>,
}

impl Net {
    pub fn load(path: &str) -> Result<Net, String> {
        let data = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        if data.len() < 20 || &data[..8] != MAGIC {
            return Err(format!("{path}: kein Gewichtsformat SNETZ01"));
        }
        let u = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap()) as usize;
        let (input, hidden, shaped) = (u(8), u(12), u(16) != 0);
        let count = input * hidden + hidden + hidden + 1;
        if data.len() != 20 + 4 * count {
            return Err(format!("{path}: Länge passt nicht zu {input}x{hidden}"));
        }
        let f: Vec<f32> = data[20..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let (w1, rest) = f.split_at(input * hidden);
        let (b1, rest) = rest.split_at(hidden);
        let (w2, b2) = rest.split_at(hidden);
        Ok(Net {
            input,
            hidden,
            shaped,
            w1: w1.to_vec(),
            b1: b1.to_vec(),
            w2: w2.to_vec(),
            b2: b2[0],
            acc: vec![0.0; hidden],
        })
    }

    #[inline]
    fn add_row(acc: &mut [f32], w1: &[f32], hidden: usize, feature: usize) {
        let row = &w1[feature * hidden..(feature + 1) * hidden];
        for (a, w) in acc.iter_mut().zip(row) {
            *a += *w;
        }
    }

    /// V(s) aus Sicht der Zugpartei.
    pub fn value(&mut self, pos: &Chess) -> f32 {
        let hidden = self.hidden;
        let acc = &mut self.acc;
        acc.fill(0.0);
        let board = pos.board();
        let me = pos.turn();
        let flip = if me == Color::Black { 56 } else { 0 };
        let mut plane = 0;
        for color in [me, !me] {
            for role in Role::ALL {
                for sq in board.by_role(role) & board.by_color(color) {
                    Self::add_row(acc, &self.w1, hidden, plane * 64 + (usize::from(sq) ^ flip));
                }
                plane += 1;
            }
        }
        if self.input > PIECE_FEATURES {
            let castles = pos.castles();
            let flags = [
                castles.has(me, CastlingSide::KingSide),
                castles.has(me, CastlingSide::QueenSide),
                castles.has(!me, CastlingSide::KingSide),
                castles.has(!me, CastlingSide::QueenSide),
                pos.maybe_ep_square().is_some(),
            ];
            for (i, flag) in flags.iter().enumerate() {
                if *flag {
                    Self::add_row(acc, &self.w1, hidden, PIECE_FEATURES + i);
                }
            }
            let clock = (f64::from(pos.halfmoves()) / 100.0).min(1.0) as f32;
            if clock != 0.0 {
                let f = PIECE_FEATURES + 5;
                let row = &self.w1[f * hidden..(f + 1) * hidden];
                for (a, w) in acc.iter_mut().zip(row) {
                    *a += clock * *w;
                }
            }
        }
        let mut sums = [0.0f32; 8];
        for ((chunk_a, chunk_b), chunk_w) in acc
            .chunks_exact(8)
            .zip(self.b1.chunks_exact(8))
            .zip(self.w2.chunks_exact(8))
        {
            for i in 0..8 {
                sums[i] += (chunk_a[i] + chunk_b[i]).max(0.0) * chunk_w[i];
            }
        }
        let mut out: f32 = sums.iter().sum();
        let tail = hidden - hidden % 8;
        for i in tail..hidden {
            out += (acc[i] + self.b1[i]).max(0.0) * self.w2[i];
        }
        f64::from(out + self.b2).tanh() as f32
    }
}

// ---------------------------------------------------------------------------
// Φ
// ---------------------------------------------------------------------------

const CENTER_4_WEIGHT: f64 = 0.20;
const CENTER_16_WEIGHT: f64 = 0.05;
const CENTER_SATURATION: f64 = 0.7;
const OWN_THREAT_WEIGHT: f64 = 0.7;
const OPPONENT_THREAT_WEIGHT: f64 = 0.3;
const CHECK_PENALTY: f64 = 0.3;
const DOUBLE_CHECK_PENALTY: f64 = 1.5;
const SCALE: f64 = 8.0;
const AMPLITUDE: f64 = 0.5;

const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = 0x8080_8080_8080_8080;

/// INNER_16 aus shaping.py: Reihen 3 bis 6, Linien c bis f, reihenweise.
const INNER_16: [u32; 16] = [18, 19, 20, 21, 26, 27, 28, 29, 34, 35, 36, 37, 42, 43, 44, 45];
/// Stellen von d4, e4, d5, e5 in INNER_16.
const INNER_4_INDEX: [usize; 4] = [5, 6, 9, 10];

pub fn piece_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 1,
        Role::Knight | Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 0,
    }
}

#[derive(Clone, Copy)]
struct Masks {
    occupied: u64,
    kings: u64,
    knights: u64,
    pawns: u64,
    minors: u64,
    rooks: u64,
    queens: u64,
    qr: u64,
    qb: u64,
    wp: u64,
    bp: u64,
}

impl Masks {
    fn new(pos: &Chess) -> Masks {
        let b = pos.board();
        let (pawns, knights, bishops) = (b.pawns().0, b.knights().0, b.bishops().0);
        let (rooks, queens, kings) = (b.rooks().0, b.queens().0, b.kings().0);
        Masks {
            occupied: b.occupied().0,
            kings,
            knights,
            pawns,
            minors: knights | bishops,
            rooks,
            queens,
            qr: queens | rooks,
            qb: queens | bishops,
            wp: pawns & b.white().0,
            bp: pawns & b.black().0,
        }
    }

    #[inline]
    fn sliders(&self, sq: Square, occupied: u64) -> u64 {
        (attacks::rook_attacks(sq, Bitboard(occupied)).0 & self.qr)
            | (attacks::bishop_attacks(sq, Bitboard(occupied)).0 & self.qb)
    }

    #[inline]
    fn attackers(&self, sq: Square, occupied: u64) -> u64 {
        (attacks::king_attacks(sq).0 & self.kings)
            | (attacks::knight_attacks(sq).0 & self.knights)
            | self.sliders(sq, occupied)
            | (attacks::pawn_attacks(Color::Black, sq).0 & self.wp)
            | (attacks::pawn_attacks(Color::White, sq).0 & self.bp)
    }
}

#[inline]
fn sq(index: u32) -> Square {
    Square::new(index)
}

/// Abtauschrechnung auf 'square'; 'own' schlägt zuerst.
fn see(m: &Masks, square: Square, mut captured_value: i32, mut own: u64, mut other: u64) -> i32 {
    let mut occupied = m.occupied;
    let mut attackers = m.attackers(square, occupied);
    let mut gains = [0i32; 40];
    let mut n = 0;
    loop {
        let available = attackers & own & occupied;
        if available == 0 {
            break;
        }
        let (candidates, value) = if available & m.kings != 0 {
            (available & m.kings, 0)
        } else if available & m.pawns != 0 {
            (available & m.pawns, 1)
        } else if available & m.minors != 0 {
            (available & m.minors, 3)
        } else if available & m.rooks != 0 {
            (available & m.rooks, 5)
        } else if available & m.queens != 0 {
            (available & m.queens, 9)
        } else {
            break;
        };
        gains[n] = captured_value;
        n += 1;
        captured_value = value;
        occupied &= !(candidates & candidates.wrapping_neg());
        attackers |= m.sliders(square, occupied);
        attackers &= occupied;
        std::mem::swap(&mut own, &mut other);
    }
    let mut value = 0;
    for gain in gains[..n].iter().rev() {
        value = (gain - value).max(0);
    }
    value
}

fn best_exchange(m: &Masks, targets: u64, own: u64, other: u64) -> i32 {
    let mut best = 0;
    for (pieces, value) in [(m.queens, 9), (m.rooks, 5), (m.minors, 3), (m.pawns, 1)] {
        if best >= value {
            break;
        }
        let mut group = pieces & targets;
        while group != 0 {
            let square = sq(group.trailing_zeros());
            group &= group - 1;
            let gain = see(m, square, value, own, other);
            if gain > best {
                best = gain;
                if best >= value {
                    break;
                }
            }
        }
    }
    best
}

/// Alle Felder, die eine Seite angreift.
fn angriffe(pos: &Chess, color: Color, m: &Masks) -> u64 {
    let b = pos.board();
    let own = b.by_color(color).0;
    let own_pawns = m.pawns & own;
    let mut attacks = if color == Color::White {
        ((own_pawns & !FILE_A) << 7) | ((own_pawns & !FILE_H) << 9)
    } else {
        ((own_pawns & !FILE_A) >> 9) | ((own_pawns & !FILE_H) >> 7)
    };
    for s in Bitboard(m.knights & own) {
        attacks |= attacks::knight_attacks(s).0;
    }
    for s in Bitboard(m.kings & own) {
        attacks |= attacks::king_attacks(s).0;
    }
    for s in Bitboard(m.qr & own) {
        attacks |= attacks::rook_attacks(s, Bitboard(m.occupied)).0;
    }
    for s in Bitboard(m.qb & own) {
        attacks |= attacks::bishop_attacks(s, Bitboard(m.occupied)).0;
    }
    attacks
}

pub struct Phi {
    wert_4: [f64; 33],
    wert_16: [f64; 33],
}

impl Phi {
    pub fn new() -> Phi {
        let mut phi = Phi { wert_4: [0.0; 33], wert_16: [0.0; 33] };
        for balance in -16i32..=16 {
            let t = (CENTER_SATURATION * f64::from(balance)).tanh();
            phi.wert_4[(balance + 16) as usize] = CENTER_4_WEIGHT * t;
            phi.wert_16[(balance + 16) as usize] = CENTER_16_WEIGHT * t;
        }
        phi
    }

    fn center(&self, m: &Masks, mine: u64, theirs: u64) -> f64 {
        let mut balances = [0i32; 16];
        for (i, square) in INNER_16.iter().enumerate() {
            let attackers = m.attackers(sq(*square), m.occupied);
            balances[i] =
                (attackers & mine).count_ones() as i32 - (attackers & theirs).count_ones() as i32;
        }
        let mut score = 0.0;
        for index in INNER_4_INDEX {
            score += self.wert_4[(balances[index] + 16) as usize];
        }
        for balance in balances {
            score += self.wert_16[(balance + 16) as usize];
        }
        score
    }

    /// Φ(s) ohne Prüfung auf Partieende, wie shaping._potential. Rückgabe:
    /// (Φ, Material, Zentrum, eigene Drohung, gegnerische Drohung).
    pub fn teile(&self, pos: &Chess) -> (f64, f64, f64, i32, i32) {
        let m = Masks::new(pos);
        let b = pos.board();
        let me = pos.turn();
        let (mine, theirs) = (b.by_color(me).0, b.by_color(!me).0);
        let diff = |mask: u64| (mask & mine).count_ones() as i32 - (mask & theirs).count_ones() as i32;
        let material =
            f64::from(diff(m.pawns) + 3 * diff(m.minors) + 5 * diff(m.rooks) + 9 * diff(m.queens));

        let zentrum = self.center(&m, mine, theirs);

        let angriff_ich = angriffe(pos, me, &m);
        let angriff_gegner = angriffe(pos, !me, &m);
        let eigene = if theirs & angriff_ich & !m.kings != 0 {
            best_exchange(&m, theirs & angriff_ich, mine, theirs)
        } else {
            0
        };
        let gegner = if mine & angriff_gegner & !m.kings != 0 {
            best_exchange(&m, mine & angriff_gegner, theirs, mine)
        } else {
            0
        };
        let abtausch = OWN_THREAT_WEIGHT * f64::from(eigene) - OPPONENT_THREAT_WEIGHT * f64::from(gegner);

        let mut schach = 0.0;
        let king_mask = m.kings & mine;
        if king_mask & angriff_gegner != 0 {
            let king = sq(63 - king_mask.leading_zeros());
            let checkers = m.attackers(king, m.occupied) & theirs;
            schach = if checkers.count_ones() >= 2 { -DOUBLE_CHECK_PENALTY } else { -CHECK_PENALTY };
        }

        let total = material + zentrum + abtausch + schach;
        (AMPLITUDE * (total / SCALE).tanh(), material, zentrum, eigene, gegner)
    }

    #[inline]
    pub fn potential(&self, pos: &Chess) -> f64 {
        self.teile(pos).0
    }
}

/// shaping.static_exchange: Netto-Gewinn für die Zugpartei, wenn sie auf
/// 'square' abtauscht (dort steht eine gegnerische Figur).
pub fn static_exchange(pos: &Chess, square: Square) -> i32 {
    let b = pos.board();
    let side = pos.turn();
    let other = b.by_color(!side).0;
    if other & (1u64 << u32::from(square)) == 0 {
        return 0;
    }
    let m = Masks::new(pos);
    let role = b.role_at(square).expect("Figur auf dem Feld");
    see(&m, square, piece_value(role), b.by_color(side).0, other)
}
