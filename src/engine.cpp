// UCI chess engine that evaluates positions with a custom network (net.bin).
// g++ -O3 -march=native -ffast-math -static -std=c++17 engine.cpp -o engine.exe
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using std::string;
typedef uint64_t U64;

// ---------------------------------------------------------------- network
const int MAX_N = 1024;
static int N = 256, H = 32;
static std::vector<float> W0, W1, B1, W2;
static float B2 = 0;
static bool net_ok = false;

bool load_net(const string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[4];
    int dims[2];
    bool ok = fread(magic, 1, 4, f) == 4 && !memcmp(magic, "NET1", 4) && fread(dims, 4, 2, f) == 2
              && dims[0] > 0 && dims[0] <= MAX_N && dims[1] > 0 && dims[1] <= 256;
    if (ok) {
        N = dims[0]; H = dims[1];
        W0.resize(768 * N); W1.resize(H * N); B1.resize(H); W2.resize(H);
        auto read = [&](float* p, size_t n) { return fread(p, 4, n, f) == n; };
        ok = read(W0.data(), W0.size()) && read(W1.data(), W1.size()) && read(B1.data(), H)
             && read(W2.data(), H) && read(&B2, 1);
    }
    fclose(f);
    return net_ok = ok;
}

// ---------------------------------------------------------------- board
enum { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NONE };
enum { WHITE, BLACK };

struct Position {
    U64 bb[2][6];
    int8_t board[64];  // color*6 + piece, -1 = empty
    int stm, castle, ep, half;
    U64 key;
};

// accumulator: sum of first-layer weights from white's and black's point of view
struct Acc { float v[2][MAX_N]; };

static U64 Z[12][64], Zside, Zcastle[16], Zep[64];
static U64 KNIGHT_A[64], KING_A[64], PAWN_A[2][64], RAY[8][64];
static int CASTLE_MASK[64];

static inline int lsb(U64 b) { return __builtin_ctzll(b); }
static inline int msb(U64 b) { return 63 - __builtin_clzll(b); }
static inline int popc(U64 b) { return __builtin_popcountll(b); }

void init_tables() {
    U64 s = 0x9E3779B97F4A7C15ULL;
    auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    for (auto& p : Z) for (auto& x : p) x = rnd();
    for (auto& x : Zcastle) x = rnd();
    for (auto& x : Zep) x = rnd();
    Zside = rnd();
    const int dirs[8][2] = {{0,1},{1,0},{1,1},{-1,1},{0,-1},{-1,0},{-1,-1},{1,-1}};  // 0-3 point upwards
    const int jumps[8][2] = {{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
    auto on = [](int f, int r) { return f >= 0 && f < 8 && r >= 0 && r < 8; };
    for (int sq = 0; sq < 64; sq++) {
        int f = sq % 8, r = sq / 8;
        for (int d = 0; d < 8; d++) {
            for (int i = 1; on(f + dirs[d][0] * i, r + dirs[d][1] * i); i++)
                RAY[d][sq] |= 1ULL << ((r + dirs[d][1] * i) * 8 + f + dirs[d][0] * i);
            if (on(f + jumps[d][0], r + jumps[d][1]))
                KNIGHT_A[sq] |= 1ULL << ((r + jumps[d][1]) * 8 + f + jumps[d][0]);
            if (on(f + dirs[d][0], r + dirs[d][1]))
                KING_A[sq] |= 1ULL << ((r + dirs[d][1]) * 8 + f + dirs[d][0]);
        }
        for (int df : {-1, 1}) {
            if (on(f + df, r + 1)) PAWN_A[WHITE][sq] |= 1ULL << (sq + 8 + df);
            if (on(f + df, r - 1)) PAWN_A[BLACK][sq] |= 1ULL << (sq - 8 + df);
        }
        CASTLE_MASK[sq] = 15;
    }
    CASTLE_MASK[0] = 13; CASTLE_MASK[4] = 12; CASTLE_MASK[7] = 14;
    CASTLE_MASK[56] = 7; CASTLE_MASK[60] = 3; CASTLE_MASK[63] = 11;
}

static inline U64 ray_attack(int d, int sq, U64 occ) {
    U64 a = RAY[d][sq], blockers = a & occ;
    if (blockers) a ^= RAY[d][d < 4 ? lsb(blockers) : msb(blockers)];
    return a;
}
static inline U64 bishop_att(int sq, U64 occ) {
    return ray_attack(2, sq, occ) | ray_attack(3, sq, occ) | ray_attack(6, sq, occ) | ray_attack(7, sq, occ);
}
static inline U64 rook_att(int sq, U64 occ) {
    return ray_attack(0, sq, occ) | ray_attack(1, sq, occ) | ray_attack(4, sq, occ) | ray_attack(5, sq, occ);
}
static inline U64 side_occ(const Position& p, int c) {
    return p.bb[c][0] | p.bb[c][1] | p.bb[c][2] | p.bb[c][3] | p.bb[c][4] | p.bb[c][5];
}

bool attacked(const Position& p, int sq, int by) {
    U64 occ = side_occ(p, 0) | side_occ(p, 1);
    return (PAWN_A[by ^ 1][sq] & p.bb[by][PAWN]) || (KNIGHT_A[sq] & p.bb[by][KNIGHT])
        || (KING_A[sq] & p.bb[by][KING])
        || (bishop_att(sq, occ) & (p.bb[by][BISHOP] | p.bb[by][QUEEN]))
        || (rook_att(sq, occ) & (p.bb[by][ROOK] | p.bb[by][QUEEN]));
}
static inline bool in_check(const Position& p) { return attacked(p, lsb(p.bb[p.stm][KING]), p.stm ^ 1); }

// adds (sign=1) or removes (sign=-1) a piece from both accumulators
static inline void acc_update(Acc& a, int color, int type, int sq, float sign) {
    for (int view = 0; view < 2; view++) {
        int idx = (6 * (color != view) + type) * 64 + (view == WHITE ? sq : sq ^ 56);
        const float* w = &W0[(size_t)idx * N];
        float* v = a.v[view];
        for (int i = 0; i < N; i++) v[i] += sign * w[i];
    }
}

static inline void put(Position& p, Acc* a, int c, int t, int sq) {
    p.bb[c][t] |= 1ULL << sq;
    p.board[sq] = c * 6 + t;
    p.key ^= Z[c * 6 + t][sq];
    if (a) acc_update(*a, c, t, sq, 1);
}
static inline void take(Position& p, Acc* a, int sq) {
    int c = p.board[sq] / 6, t = p.board[sq] % 6;
    p.bb[c][t] &= ~(1ULL << sq);
    p.board[sq] = -1;
    p.key ^= Z[c * 6 + t][sq];
    if (a) acc_update(*a, c, t, sq, -1);
}

// move: from | to<<6 | promotion<<12 (0 = none)
typedef int Move;
static inline int from_of(Move m) { return m & 63; }
static inline int to_of(Move m) { return (m >> 6) & 63; }
static inline int promo_of(Move m) { return m >> 12; }
static inline bool is_capture(const Position& p, Move m) {
    return p.board[to_of(m)] >= 0 || (to_of(m) == p.ep && p.board[from_of(m)] % 6 == PAWN);
}

void make(Position& p, Acc* a, Move m) {
    int from = from_of(m), to = to_of(m), us = p.stm, type = p.board[from] % 6;
    int ep = p.ep;
    if (ep >= 0) p.key ^= Zep[ep];
    p.ep = -1;
    p.half++;
    if (p.board[to] >= 0) { take(p, a, to); p.half = 0; }
    take(p, a, from);
    put(p, a, us, promo_of(m) ? promo_of(m) : type, to);
    if (type == PAWN) {
        p.half = 0;
        if (to == ep) take(p, a, us == WHITE ? to - 8 : to + 8);
        if (std::abs(to - from) == 16) {
            int mid = (from + to) / 2;
            if (PAWN_A[us][mid] & p.bb[us ^ 1][PAWN]) { p.ep = mid; p.key ^= Zep[mid]; }
        }
    }
    if (type == KING && std::abs(to - from) == 2) {  // castling: move the rook
        int rf = to > from ? from + 3 : from - 4, rt = (from + to) / 2;
        take(p, a, rf);
        put(p, a, us, ROOK, rt);
    }
    p.key ^= Zcastle[p.castle];
    p.castle &= CASTLE_MASK[from] & CASTLE_MASK[to];
    p.key ^= Zcastle[p.castle];
    p.stm ^= 1;
    p.key ^= Zside;
}

struct List { Move m[256]; int n = 0; void add(int f, int t, int pr = 0) { m[n++] = f | t << 6 | pr << 12; } };

// pseudo-legal moves (may leave the king in check - verified after making the move)
void generate(const Position& p, List& l) {
    int us = p.stm, them = us ^ 1;
    U64 own = side_occ(p, us), opp = side_occ(p, them), occ = own | opp;
    int up = us == WHITE ? 8 : -8;
    for (U64 b = p.bb[us][PAWN]; b; b &= b - 1) {
        int f = lsb(b), t = f + up;
        auto add = [&](int to) {
            if (to / 8 == 0 || to / 8 == 7) for (int pr = QUEEN; pr >= KNIGHT; pr--) l.add(f, to, pr);
            else l.add(f, to);
        };
        if (!(occ >> t & 1)) {
            add(t);
            if (f / 8 == (us == WHITE ? 1 : 6) && !(occ >> (t + up) & 1)) l.add(f, t + up);
        }
        U64 cap = PAWN_A[us][f] & (opp | (p.ep >= 0 ? 1ULL << p.ep : 0));
        for (; cap; cap &= cap - 1) add(lsb(cap));
    }
    for (int type = KNIGHT; type <= KING; type++)
        for (U64 b = p.bb[us][type]; b; b &= b - 1) {
            int f = lsb(b);
            U64 a = type == KNIGHT ? KNIGHT_A[f] : type == KING ? KING_A[f]
                  : type == BISHOP ? bishop_att(f, occ) : type == ROOK ? rook_att(f, occ)
                  : bishop_att(f, occ) | rook_att(f, occ);
            for (a &= ~own; a; a &= a - 1) l.add(f, lsb(a));
        }
    int base = us == WHITE ? 0 : 56, rights = us == WHITE ? p.castle : p.castle >> 2;
    if ((rights & 3) && p.board[base + 4] == us * 6 + KING && !attacked(p, base + 4, them)) {
        if ((rights & 1) && p.board[base + 7] == us * 6 + ROOK && !(occ & (0x60ULL << base))
            && !attacked(p, base + 5, them)) l.add(base + 4, base + 6);
        if ((rights & 2) && p.board[base] == us * 6 + ROOK && !(occ & (0x0EULL << base))
            && !attacked(p, base + 3, them)) l.add(base + 4, base + 2);
    }
}

static inline bool legal_after(const Position& child) {
    int mover = child.stm ^ 1;
    return !attacked(child, lsb(child.bb[mover][KING]), child.stm);
}

bool set_fen(Position& p, const string& fen) {
    memset(&p, 0, sizeof p);
    memset(p.board, -1, sizeof p.board);
    std::istringstream ss(fen);
    string place, side, castle = "-", ep = "-";
    ss >> place >> side >> castle >> ep;
    if (!(ss >> p.half)) p.half = 0;
    int sq = 56;
    for (char c : place) {
        if (c == '/') sq -= 16;
        else if (c >= '1' && c <= '8') sq += c - '0';
        else {
            const char* f = strchr("PNBRQKpnbrqk", c);
            if (!f || sq < 0 || sq > 63) return false;
            int i = f - "PNBRQKpnbrqk";
            put(p, nullptr, i / 6, i % 6, sq++);
        }
    }
    p.stm = side == "b";
    for (char c : castle) p.castle |= c == 'K' ? 1 : c == 'Q' ? 2 : c == 'k' ? 4 : c == 'q' ? 8 : 0;
    p.ep = ep.size() == 2 ? (ep[1] - '1') * 8 + ep[0] - 'a' : -1;
    if (p.ep >= 0) p.key ^= Zep[p.ep];
    p.key ^= Zcastle[p.castle];
    if (p.stm) p.key ^= Zside;
    return popc(p.bb[0][KING]) == 1 && popc(p.bb[1][KING]) == 1;
}

string move_str(Move m) {
    if (!m) return "0000";
    string s;
    s += 'a' + from_of(m) % 8; s += '1' + from_of(m) / 8;
    s += 'a' + to_of(m) % 8;   s += '1' + to_of(m) / 8;
    if (promo_of(m)) s += " nbrq"[promo_of(m)];
    return s;
}

// ---------------------------------------------------------------- evaluation
const int INF = 32000, MATE = 30000, MAX_PLY = 100;

int evaluate(const Position& p, const Acc& a) {
    float x[MAX_N];
    const float* v = a.v[p.stm];
    for (int i = 0; i < N; i++) x[i] = v[i] > 0 ? v[i] : 0;
    float out = B2;
    for (int h = 0; h < H; h++) {
        const float* w = &W1[(size_t)h * N];
        float s = B1[h];
        for (int i = 0; i < N; i++) s += w[i] * x[i];
        if (s > 0) out += W2[h] * s;
    }
    int score = (int)(out * 400);
    // endgames against a lone king: push it to the edge and bring your own king closer
    for (int weak = 0; weak < 2; weak++) {
        int strong = weak ^ 1;
        if (popc(side_occ(p, weak)) != 1) continue;
        bool can_mate = p.bb[strong][QUEEN] || p.bb[strong][ROOK] || p.bb[strong][PAWN]
                        || popc(p.bb[strong][BISHOP] | p.bb[strong][KNIGHT]) >= 2;
        if (!can_mate) continue;
        int wk = lsb(p.bb[weak][KING]), sk = lsb(p.bb[strong][KING]);
        int edge = std::max(3 - wk % 8, wk % 8 - 4) + std::max(3 - wk / 8, wk / 8 - 4);
        int dist = std::abs(wk % 8 - sk % 8) + std::abs(wk / 8 - sk / 8);
        int bonus = 800 + 30 * edge + 15 * (14 - dist)
                    + 900 * popc(p.bb[strong][QUEEN]) + 500 * popc(p.bb[strong][ROOK]);
        for (U64 b = p.bb[strong][PAWN]; b; b &= b - 1) {
            int r = lsb(b) / 8;
            bonus += 100 + 40 * (strong == WHITE ? r : 7 - r);
        }
        score = (p.stm == strong ? bonus : -bonus) + score / 8;
    }
    return std::max(-20000, std::min(20000, score));
}

// ---------------------------------------------------------------- search
struct Entry { U64 key = 0; int16_t score = 0; int8_t depth = 0, flag = 0; Move move = 0; };
static std::vector<Entry> TT(1 << 22);
static std::vector<U64> history_keys;  // positions from the game and the search branch
static Move killers[MAX_PLY + 2][2];
static int hist[2][64][64];
static Acc stack_acc[MAX_PLY + 2];
static U64 nodes;
static double limit_ms;
static bool stopped;
static std::chrono::steady_clock::time_point t0;
static Move root_move;

static double elapsed() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void order(const Position& p, List& l, Move first, int ply, int* score) {
    static const int val[7] = {1, 3, 3, 5, 9, 10, 1};
    for (int i = 0; i < l.n; i++) {
        Move m = l.m[i];
        if (m == first) score[i] = 1000000;
        else if (is_capture(p, m)) {
            int victim = p.board[to_of(m)] >= 0 ? p.board[to_of(m)] % 6 : PAWN;
            score[i] = 100000 + 100 * val[victim] - val[p.board[from_of(m)] % 6];
        } else if (promo_of(m)) score[i] = 90000 + promo_of(m);
        else if (m == killers[ply][0]) score[i] = 80001;
        else if (m == killers[ply][1]) score[i] = 80000;
        else score[i] = hist[p.stm][from_of(m)][to_of(m)];
    }
}
static inline Move pick(List& l, int* score, int i) {
    int best = i;
    for (int j = i + 1; j < l.n; j++) if (score[j] > score[best]) best = j;
    std::swap(l.m[i], l.m[best]);
    std::swap(score[i], score[best]);
    return l.m[i];
}

static inline bool time_up() {
    if ((++nodes & 1023) == 0 && elapsed() >= limit_ms) stopped = true;
    return stopped;
}

int quiesce(const Position& p, int alpha, int beta, int ply) {
    if (time_up()) return 0;
    if (ply >= MAX_PLY) return evaluate(p, stack_acc[ply]);
    bool check = in_check(p);
    int best = -MATE + ply;
    if (!check) {
        best = evaluate(p, stack_acc[ply]);
        if (best >= beta) return best;
        alpha = std::max(alpha, best);
    }
    List l; generate(p, l);
    int score[256]; order(p, l, 0, ply, score);
    for (int i = 0; i < l.n; i++) {
        Move m = pick(l, score, i);
        if (!check && !is_capture(p, m) && promo_of(m) != QUEEN) continue;
        Position c = p;
        make(c, nullptr, m);
        if (!legal_after(c)) continue;
        stack_acc[ply + 1] = stack_acc[ply];
        c = p;
        make(c, &stack_acc[ply + 1], m);
        int s = -quiesce(c, -beta, -alpha, ply + 1);
        if (s > best) {
            best = s;
            if (s >= beta) break;
            alpha = std::max(alpha, s);
        }
    }
    return best;
}

bool repeated(const Position& p) {
    int n = history_keys.size();  // the last element is the current position
    for (int i = n - 3; i >= 0 && i >= n - 1 - p.half; i -= 2)
        if (history_keys[i] == p.key) return true;
    return false;
}

int search(const Position& p, int depth, int alpha, int beta, int ply, bool allow_null) {
    bool check = in_check(p);
    if (ply > 0) {
        if (repeated(p)) return 0;
        if (!(p.bb[0][PAWN] | p.bb[1][PAWN] | p.bb[0][ROOK] | p.bb[1][ROOK] | p.bb[0][QUEEN] | p.bb[1][QUEEN])
            && popc(side_occ(p, 0) | side_occ(p, 1)) <= 3) return 0;  // insufficient material
    }
    if (check && ply < MAX_PLY / 2) depth++;
    if (depth <= 0 || ply >= MAX_PLY) return quiesce(p, alpha, beta, ply);
    if (time_up()) return 0;

    Entry& e = TT[p.key & (TT.size() - 1)];
    Move first = 0;
    if (e.key == p.key) {
        first = e.move;
        int s = e.score;
        if (s > MATE - 1000) s -= ply; else if (s < -MATE + 1000) s += ply;
        if (ply > 0 && e.depth >= depth && p.half < 90
            && (e.flag == 0 || (e.flag > 0 && s >= beta) || (e.flag < 0 && s <= alpha)))
            return s;
    }

    // null move: if we stand great even after passing the turn, cut the branch
    bool pieces = p.bb[p.stm][KNIGHT] | p.bb[p.stm][BISHOP] | p.bb[p.stm][ROOK] | p.bb[p.stm][QUEEN];
    if (allow_null && !check && ply > 0 && depth >= 3 && pieces && beta < MATE - 1000
        && evaluate(p, stack_acc[ply]) >= beta) {
        Position c = p;
        if (c.ep >= 0) c.key ^= Zep[c.ep];
        c.ep = -1; c.stm ^= 1; c.key ^= Zside; c.half = 0;
        stack_acc[ply + 1] = stack_acc[ply];
        history_keys.push_back(c.key);
        int s = -search(c, depth - 3 - depth / 6, -beta, -beta + 1, ply + 1, false);
        history_keys.pop_back();
        if (stopped) return 0;
        if (s >= beta) return beta;
    }

    List l; generate(p, l);
    int score[256]; order(p, l, first, ply, score);
    int original = alpha, best = -INF, legal = 0;
    Move best_move = 0;
    for (int i = 0; i < l.n; i++) {
        Move m = pick(l, score, i);
        bool quiet = !is_capture(p, m) && !promo_of(m);
        Position c = p;
        make(c, nullptr, m);
        if (!legal_after(c)) continue;
        stack_acc[ply + 1] = stack_acc[ply];
        c = p;
        make(c, &stack_acc[ply + 1], m);
        legal++;
        if (p.half >= 99 && c.half >= 100) {  // 50-move rule (mate takes precedence)
            List r; generate(c, r);
            bool escape = false;
            for (int j = 0; j < r.n && !escape; j++) { Position g = c; make(g, nullptr, r.m[j]); escape = legal_after(g); }
            if (escape || !in_check(c)) {
                if (0 > best) { best = 0; best_move = m; alpha = std::max(alpha, 0); }
                if (alpha >= beta) break;
                continue;
            }
        }
        history_keys.push_back(c.key);
        int s;
        if (legal == 1) s = -search(c, depth - 1, -beta, -alpha, ply + 1, true);
        else {
            // late quiet moves are searched at reduced depth first (LMR)
            int r = 0;
            if (depth >= 3 && legal > 3 && quiet && !check && !in_check(c))
                r = 1 + (legal > 10) + (depth > 7);
            s = -search(c, depth - 1 - r, -alpha - 1, -alpha, ply + 1, true);
            if (s > alpha && r) s = -search(c, depth - 1, -alpha - 1, -alpha, ply + 1, true);
            if (s > alpha && s < beta) s = -search(c, depth - 1, -beta, -alpha, ply + 1, true);
        }
        history_keys.pop_back();
        if (stopped) return 0;
        if (s > best) {
            best = s; best_move = m;
            if (ply == 0) root_move = m;
            alpha = std::max(alpha, s);
            if (s >= beta) {
                if (quiet) {
                    if (killers[ply][0] != m) { killers[ply][1] = killers[ply][0]; killers[ply][0] = m; }
                    int& h = hist[p.stm][from_of(m)][to_of(m)];
                    h = std::min(h + depth * depth, 70000);
                }
                break;
            }
        }
    }
    if (!legal) return check ? -MATE + ply : 0;

    int stored = best;
    if (stored > MATE - 1000) stored += ply; else if (stored < -MATE + 1000) stored -= ply;
    e.key = p.key; e.score = stored; e.depth = depth; e.move = best_move;
    e.flag = best >= beta ? 1 : best <= original ? -1 : 0;
    return best;
}

void think(const Position& root, int max_depth, double ms) {
    t0 = std::chrono::steady_clock::now();
    limit_ms = ms; stopped = false; nodes = 0; root_move = 0;
    memset(killers, 0, sizeof killers);
    memset(hist, 0, sizeof hist);
    Acc& a = stack_acc[0];
    memset(&a, 0, sizeof a);
    for (int sq = 0; sq < 64; sq++)
        if (root.board[sq] >= 0) acc_update(a, root.board[sq] / 6, root.board[sq] % 6, sq, 1);

    // fallback move in case time runs out immediately
    Move fallback = 0;
    List l; generate(root, l);
    for (int i = 0; i < l.n && !fallback; i++) {
        Position c = root; make(c, nullptr, l.m[i]);
        if (legal_after(c)) fallback = l.m[i];
    }
    Move best = fallback;
    size_t base = history_keys.size();
    for (int d = 1; fallback && d <= max_depth; d++) {
        int s = search(root, d, -INF, INF, 0, false);
        history_keys.resize(base);
        if (root_move) best = root_move;
        if (stopped) break;
        std::cout << "info depth " << d << " score ";
        if (std::abs(s) > MATE - 1000)
            std::cout << "mate " << (s > 0 ? (MATE - s + 1) / 2 : -(MATE + s) / 2);
        else std::cout << "cp " << s;
        std::cout << " nodes " << nodes << " time " << (int)elapsed()
                  << " nps " << (U64)(nodes / std::max(elapsed(), 1.0) * 1000)
                  << " pv " << move_str(best) << std::endl;
        if (elapsed() > limit_ms * 0.5) break;
    }
    std::cout << "bestmove " << move_str(best) << std::endl;
}

// number of all positions at a given depth - move generation correctness test
U64 perft(const Position& p, int depth) {
    if (!depth) return 1;
    U64 n = 0;
    List l; generate(p, l);
    for (int i = 0; i < l.n; i++) {
        Position c = p; make(c, nullptr, l.m[i]);
        if (legal_after(c)) n += perft(c, depth - 1);
    }
    return n;
}

int main(int argc, char** argv) {
    init_tables();
    string dir = argc ? argv[0] : "";
    size_t slash = dir.find_last_of("/\\");
    dir = slash == string::npos ? "" : dir.substr(0, slash + 1);
    string net_path = dir + "net.bin";
    load_net(net_path);

    const string START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    Position pos;
    set_fen(pos, START);
    history_keys = {pos.key};
    string line;
    while (std::getline(std::cin, line)) {
        std::istringstream ss(line);
        string cmd;
        ss >> cmd;
        if (cmd == "uci") {
            std::cout << "id name MyNet\nid author me\n"
                      << "option name Hash type spin default 64 min 1 max 1024\n"
                      << "option name Threads type spin default 1 min 1 max 256\n"
                      << "option name EvalFile type string default net.bin\nuciok" << std::endl;
        } else if (cmd == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (cmd == "setoption") {
            string w, name, value;
            ss >> w >> name >> w;
            std::getline(ss >> std::ws, value);
            if (name == "EvalFile") load_net(net_path = value);
            if (name == "Hash") {
                size_t want = (size_t)std::max(1, atoi(value.c_str())) * 1024 * 1024 / sizeof(Entry), n = 1;
                while (n * 2 <= want) n *= 2;
                TT.assign(n, Entry());
            }
        } else if (cmd == "ucinewgame") {
            std::fill(TT.begin(), TT.end(), Entry());
        } else if (cmd == "position") {
            string tok, fen;
            ss >> tok;
            if (tok == "startpos") { fen = START; ss >> tok; }
            else { tok = ""; string part; while (ss >> part) { if (part == "moves") { tok = part; break; } fen += part + " "; } }
            if (!set_fen(pos, fen)) { std::cout << "info string bad FEN" << std::endl; set_fen(pos, START); }
            history_keys = {pos.key};
            if (tok == "moves") while (ss >> tok) {
                List l; generate(pos, l);
                for (int i = 0; i < l.n; i++)
                    if (move_str(l.m[i]) == tok) { make(pos, nullptr, l.m[i]); history_keys.push_back(pos.key); break; }
            }
        } else if (cmd == "go") {
            if (!net_ok) {
                std::cout << "info string NO NETWORK: " << net_path << " (run export.py)" << std::endl;
                std::cerr << "No network: " << net_path << std::endl;
                return 1;
            }
            int depth = 64;
            double ms = -1, time[2] = {-1, -1}, inc[2] = {0, 0};
            bool has_depth = false;
            string tok;
            while (ss >> tok) {
                if (tok == "depth") { ss >> depth; has_depth = true; }
                else if (tok == "movetime") ss >> ms;
                else if (tok == "wtime") ss >> time[0];
                else if (tok == "btime") ss >> time[1];
                else if (tok == "winc") ss >> inc[0];
                else if (tok == "binc") ss >> inc[1];
            }
            if (ms < 0) {
                if (time[pos.stm] >= 0) ms = std::max(10.0, time[pos.stm] / 30 + inc[pos.stm] / 2);
                else ms = has_depth ? 1e12 : 5000;
            }
            think(pos, std::min(depth, 64), ms);
        } else if (cmd == "perft") {
            int d = 1;
            ss >> d;
            std::cout << "perft " << perft(pos, d) << std::endl;
        } else if (cmd == "eval" && net_ok) {
            Acc a;
            memset(&a, 0, sizeof a);
            for (int sq = 0; sq < 64; sq++)
                if (pos.board[sq] >= 0) acc_update(a, pos.board[sq] / 6, pos.board[sq] % 6, sq, 1);
            std::cout << "eval " << evaluate(pos, a) << std::endl;
        } else if (cmd == "quit") break;
    }
}
