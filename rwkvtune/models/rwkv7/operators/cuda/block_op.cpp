// One RWKV-7 block as one forward and one backward call (operators/fused_block.py):
//
//     x_mid = x + time_mix(ln1(x));   out = x_mid + channel_mix(ln2(x_mid))
//
// The operations are PyTorch's own and the fused kernels of tmix_mix6, tmix_core, relu2 and wkv7, on the same operands,
// rounded at the same places and summed in autograd's order as in the module code with those kernels, so outputs and
// gradients are bit-identical to it. They are called from here in one go, without a Python call and an autograd node
// around each. Forward keeps what backward cannot get back cheaply; backward computes the rest again.
//
// Low-rank adapters ("lora"): y += B (A x) * scale for the six linear maps, and offsets of the decay's and the learning
// rate's pre-activations; each adapter works on its own rows of [B * T, C] (`rows`), or one adapter on all of them.
//
// Batches of sequences of different lengths can come without their padding (struct Rows). The arithmetic is the same; the
// matrix products then have fewer rows and take in what is added to them, so results differ by rounding, with fewer roundings.
#include <torch/extension.h>
#include <ATen/core/LegacyTypeDispatch.h>
#include <ATen/core/dispatch/Dispatcher.h>

#include <array>
#include <tuple>
#include <utility>
#include <vector>

using at::Tensor;
using List = std::vector<Tensor>;
using Opt = c10::optional<Tensor>;

// block_cuda.cu
Tensor block_shift_rows(const Tensor& x, const Tensor& rows, int64_t n, const Tensor& prev, const List& p);
Tensor block_take_rows(const List& x, const Tensor& rows, bool square);
void block_add_rows(const List& y, const Tensor& rows, const Tensor& d);
void block_add_tap(const Tensor& y, const Tensor& tap, const Tensor& slot, const Tensor& d);

namespace {

constexpr int64_t HEAD = 64, CHUNK = 16;   // the WKV kernel's

// The order of `p`, the block's weights. fused_block.py lists them the same way. Layer 0 has no V0, V1, V2 (empty tensors).
enum Weight {
    LN1_W, LN1_B, X_R, X_W, X_K, X_V, X_A, X_G, W0, W1, W2, A0, A1, A2, V0, V1, V2, G1, G2, K_K, K_A, R_K,
    REC, KEY, VAL, OUT, LNX_W, LNX_B, LN2_W, LN2_B, FX_K, FKEY, FVAL, N_WEIGHTS
};

// ---------------------------------------------------------------------------------------------------------------
// the fused kernels, in their own extensions (names from operators/wkv_loader.py)
// ---------------------------------------------------------------------------------------------------------------
#define RWKVTUNE_STR_(x) #x
#define RWKVTUNE_STR(x) RWKVTUNE_STR_(x)
#define MIX6 RWKVTUNE_STR(RWKVTUNE_NS_MIX6)
#define CORE RWKVTUNE_STR(RWKVTUNE_NS_CORE)
#define RELU2 RWKVTUNE_STR(RWKVTUNE_NS_RELU2)
#define WKV7 RWKVTUNE_STR(RWKVTUNE_NS_WKV7)

template <class F>
c10::TypedOperatorHandle<F> find(const char* name) {
    return c10::Dispatcher::singleton().findSchemaOrThrow(name, "").typed<F>();
}

// Where the positions of a batch are in its [B, T, C] tensors. Without lists: B sequences of T rows, in time order. With them
// (rwkv7/packed.py): B = 1 and the T rows are the steps of sequences of any lengths, in any order.
struct Rows {
    Opt prev, next;                 // per row the row one step earlier / later in its sequence, -1: none
    Tensor time, start, chunk;      // what the recurrence needs: `Listed` in wkv7_cuda.cu
    int64_t longest = 0, chunks = 0;   // steps of the longest sequence; chunk ends of all sequences
    bool listed;

    Rows(const List& lists, at::IntArrayRef sizes) : listed(!lists.empty()) {
        if (!listed) return;
        TORCH_CHECK(lists.size() == 5 && sizes.size() == 2, "expected the lists prev, next, time, start, chunk and two sizes");
        prev = lists[0]; next = lists[1]; time = lists[2]; start = lists[3]; chunk = lists[4];
        longest = sizes[0]; chunks = sizes[1];
    }
};

List mix6_forward(const Tensor& x, const List& p, const Rows& where) {
    using F = List(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, int64_t,
                   const Opt&);
    static const auto f = find<F>(MIX6 "::forward");
    return f.call(x, p[X_R], p[X_W], p[X_K], p[X_V], p[X_A], p[X_G], 0, where.prev);
}

List mix6_backward(const std::array<Tensor, 6>& g, const Opt& x, const List& p, const Rows& where) {
    using F = List(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Opt&,
                   const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, bool, int64_t, int64_t,
                   const Opt&, const Opt&);
    static const auto f = find<F>(MIX6 "::backward");
    return f.call(g[0], g[1], g[2], g[3], g[4], g[5], x, p[X_R], p[X_W], p[X_K], p[X_V], p[X_A], p[X_G], x.has_value(), 0, 16,
                  where.prev, where.next);
}

Tensor shift_forward(const Tensor& x, const Tensor& x_k, const Rows& where) {
    static const auto f = find<Tensor(const Tensor&, const Tensor&, int64_t, const Opt&)>(MIX6 "::shift_forward");
    return f.call(x, x_k, 0, where.prev);
}

List shift_backward(const Tensor& g, const Opt& x, const Tensor& x_k, const Rows& where) {
    static const auto f = find<List(const Tensor&, const Opt&, const Tensor&, int64_t, const Opt&, const Opt&)>(MIX6 "::shift_backward");
    return f.call(g, x, x_k, 0, where.prev, where.next);
}

Tensor relu2_forward(const Tensor& h) {
    static const auto f = find<Tensor(const Tensor&, int64_t)>(RELU2 "::forward");
    return f.call(h, 0);
}

Tensor relu2_backward(const Tensor& g, const Tensor& h) {
    static const auto f = find<Tensor(const Tensor&, const Tensor&, int64_t)>(RELU2 "::backward");
    return f.call(g, h, 0);
}

// ---------------------------------------------------------------------------------------------------------------
// low-rank adapters
// ---------------------------------------------------------------------------------------------------------------
enum Map { M_REC, M_KEY, M_VAL, M_OUT, M_FKEY, M_FVAL, N_MAPS };
constexpr int PER_ADAPTER = 2 * N_MAPS + 2;   // tensors of one adapter: A, B of every map, then the offsets w0, a0

// A buffer cut into matrices, each starting at a multiple of 512 bytes as an allocation of its own would.
class Slices {
  public:
    void add(int64_t rows, int64_t cols) {
        at_.push_back({total_, rows, cols});
        total_ += (rows * cols + 255) / 256 * 256;
    }
    Tensor allocate(const Tensor& like) const { return at::empty({total_}, like.options()); }
    Tensor get(const Tensor& buffer, int i) const {
        const auto& s = at_[i];
        return buffer.narrow(0, s[0], s[1] * s[2]).view({s[1], s[2]});
    }

  private:
    std::vector<std::array<int64_t, 3>> at_;
    int64_t total_ = 0;
};

// The adapters' places come in one of three ways: one adapter at every row; lists of rows in time-ordered tensors (`rows`,
// gathered and scattered); or, in listed batches, rows side by side at the start of the tensors (`sliced`). There the products
// go straight into the base map's output, rounded once instead of twice.
struct Lora {
    const List& t;                  // PER_ADAPTER tensors per adapter; an empty one: the adapter has no such part
    Tensor rows, slot;              // rows undefined: see above
    const bool sliced;
    at::IntArrayRef cuts;           // rows[cuts[j] : cuts[j + 1]], or the rows cuts[j] : cuts[j + 1], are adapter j's
    at::ArrayRef<double> scales;
    int J;                          // adapters
    int64_t n;                      // rows, over all adapters
    Slices low;                     // A x of every map and adapter, kept for backward

    Lora(const List& tensors, const Opt& rows_, const Opt& slot_, bool sliced_, at::IntArrayRef cuts_, at::ArrayRef<double> scales_)
        : t(tensors), rows(rows_.value_or(Tensor())), slot(slot_.value_or(Tensor())), sliced(sliced_), cuts(cuts_), scales(scales_),
          J(static_cast<int>(scales_.size())), n(cuts_.back()) {
        TORCH_CHECK(static_cast<int>(t.size()) == J * PER_ADAPTER && static_cast<int>(cuts.size()) == J + 1);
        TORCH_CHECK(rows.defined() ? rows.numel() == n && slot.defined() && !sliced : J <= 1 || sliced);
        for (int j = 0; j < J; j++)
            for (int m = 0; m < N_MAPS; m++) low.add(cuts[j + 1] - cuts[j], has(j, m) ? A(j, m).size(0) : 0);
    }
    const Tensor& A(int j, int m) const { return t[j * PER_ADAPTER + 2 * m]; }
    const Tensor& B(int j, int m) const { return t[j * PER_ADAPTER + 2 * m + 1]; }
    const Tensor& offset(int j, int k) const { return t[j * PER_ADAPTER + 2 * N_MAPS + k]; }
    bool has(int j, int m) const { return A(j, m).numel() > 0; }
    Tensor part(const Tensor& x, int j) const {
        return x.size(0) == cuts[j + 1] - cuts[j] ? x : x.narrow(0, cuts[j], cuts[j + 1] - cuts[j]);
    }
    bool everywhere() const { return !rows.defined() && !sliced; }
    // For the offsets, which only adapters at some of the positions have.
    at::ArrayRef<double> offset_scales() const { return slot.defined() ? scales : at::ArrayRef<double>(); }
    at::IntArrayRef offset_ends() const { return slot.defined() ? cuts.slice(1) : at::IntArrayRef(); }

    // Those of `maps` that any adapter works on.
    std::vector<int> active(std::initializer_list<int> maps) const {
        std::vector<int> out;
        for (int m : maps)
            for (int j = 0; j < J; j++)
                if (has(j, m)) { out.push_back(m); break; }
        return out;
    }
    // The adapters' rows of full-size tensors, stacked: [K, n, C] or, for all rows, the tensors themselves.
    List take(const List& x) const {
        if (rows.defined()) return block_take_rows(x, rows, false).unbind(0);
        return sliced ? first(x) : x;
    }
    List first(const List& x) const {   // the first n rows
        List y;
        for (const Tensor& u : x) y.push_back(u.size(0) == n ? u : u.narrow(0, 0, n));
        return y;
    }

    // y[k] += B (A x) * scale at the adapters' rows, for the k-th map; x: the maps' inputs there.
    void forward(const std::vector<int>& maps, const List& x, const List& y, const Tensor& buffer) const {
        if (maps.empty()) return;
        if (sliced) {
            for (size_t k = 0; k < maps.size(); k++)
                for (int j = 0; j < J; j++)
                    if (has(j, maps[k])) {
                        Tensor p = low.get(buffer, j * N_MAPS + maps[k]);
                        at::mm_out(p, part(x[k], j), A(j, maps[k]).t());
                        part(y[k], j).addmm_(p, B(j, maps[k]).t(), 1, scales[j]);
                    }
            return;
        }
        const List d = at::empty({static_cast<int64_t>(maps.size()), n, y[0].size(1)}, y[0].options()).unbind(0);
        for (size_t k = 0; k < maps.size(); k++) {
            for (int j = 0; j < J; j++) {
                const int m = maps[k];
                Tensor dj = part(d[k], j);
                if (!has(j, m)) {
                    dj.zero_();
                    continue;
                }
                Tensor p = low.get(buffer, j * N_MAPS + m);
                at::mm_out(p, part(x[k], j), A(j, m).t());
                at::mm_out(dj, p, B(j, m).t());
                if (scales[j] != 1) dj.mul_(scales[j]);
            }
        }
        if (rows.defined()) {
            block_add_rows(y, rows, d[0]);   // d[0] starts the whole [K, n, C]
        } else {
            for (size_t k = 0; k < maps.size(); k++) y[k].add_(d[k]);
        }
    }

    // g: the gradients of the maps' outputs at the adapters' rows; x: the maps' inputs there (for the gradients of A).
    // Fills in the gradients of A and B asked for in `need` (bit = index in t); returns those of the inputs, stacked, or,
    // where the rows are slices, adds them to `into`, the gradients of the base maps' inputs.
    List backward(const std::vector<int>& maps, const List& g, const List& x, const Tensor& buffer, int64_t in,
                  bool need_x, uint64_t need, List& grads, const List& into) const {
        List d;
        if (sliced) {
            for (size_t k = 0; k < maps.size(); k++) {
                for (int j = 0; j < J; j++) {
                    const int m = maps[k], i = j * PER_ADAPTER + 2 * m;
                    const bool need_a = need >> i & 1, need_b = need >> (i + 1) & 1;
                    if (!has(j, m)) continue;
                    const Tensor gj = part(g[k], j);
                    if (need_b) grads[i + 1] = scaled(at::mm(gj.t(), low.get(buffer, j * N_MAPS + m)), j);
                    if (!need_x && !need_a) continue;
                    const Tensor gp = scaled(at::mm(gj, B(j, m)), j);
                    if (need_x) part(into[k], j).addmm_(gp, A(j, m));
                    if (need_a) grads[i] = at::mm(gp.t(), part(x[k], j));
                }
            }
            return d;
        }
        if (need_x) d = at::empty({static_cast<int64_t>(maps.size()), n, in}, g[0].options()).unbind(0);
        for (size_t k = 0; k < maps.size(); k++) {
            for (int j = 0; j < J; j++) {
                const int m = maps[k], i = j * PER_ADAPTER + 2 * m;
                if (!has(j, m)) {
                    if (need_x) part(d[k], j).zero_();
                    continue;
                }
                const bool need_a = need >> i & 1, need_b = need >> (i + 1) & 1;
                Tensor gj = part(g[k], j);
                if (scales[j] != 1) gj = gj * scales[j];
                if (need_b) grads[i + 1] = at::mm(gj.t(), low.get(buffer, j * N_MAPS + m));
                if (!need_x && !need_a) continue;
                const Tensor gp = at::mm(gj, B(j, m));
                if (need_x) {
                    Tensor dj = part(d[k], j);
                    at::mm_out(dj, gp, A(j, m));
                }
                if (need_a) grads[i] = at::mm(gp.t(), part(x[k], j));
            }
        }
        return d;
    }
    void add_inputs(const List& g, const List& d) const {
        if (sliced) return;   // backward has done it
        if (rows.defined()) {
            block_add_rows(g, rows, d[0]);
        } else {
            for (size_t k = 0; k < g.size(); k++) g[k].add_(d[k]);
        }
    }
    Tensor scaled(Tensor x, int j) const { return scales[j] == 1 ? x : x.mul_(scales[j]); }
    bool need_a(uint64_t need, const std::vector<int>& maps) const {
        for (int m : maps)
            for (int j = 0; j < J; j++)
                if (need >> (j * PER_ADAPTER + 2 * m) & 1) return true;
        return false;
    }
};

// ---------------------------------------------------------------------------------------------------------------
// time mix
// ---------------------------------------------------------------------------------------------------------------
struct Shape {
    int64_t B, T, C, BT, pad;
    explicit Shape(const Tensor& x) : B(x.size(0)), T(x.size(1)), C(x.size(2)), BT(B * T), pad((CHUNK - T % CHUNK) % CHUNK) {}
    Tensor flat(const Tensor& t) const { return t.view({BT, -1}); }
    Tensor full(const Tensor& t) const { return t.view({B, T, -1}); }
    Tensor rows(const Tensor& t) const { return t.view({BT, C / HEAD, HEAD}); }
    // [B, T, C] -> [B, T + pad, H, 64]
    Tensor heads(const Tensor& t, double value = 0) const {
        const Tensor u = pad ? at::constant_pad_nd(t, {0, 0, 0, pad}, value) : t;
        return u.view({B, T + pad, C / HEAD, HEAD});
    }
    Tensor unpad(const Tensor& t) const {
        const Tensor u = t.view({B, T + pad, C});
        return pad ? u.narrow(1, 0, T).contiguous() : u;
    }
};

struct Gates {                      // the low-rank gates: act(x W1), kept for backward, and what follows
    Slices low;
    Gates(const Shape& s, const List& p) {
        for (int w1 : {W1, A1, V1, G1}) low.add(s.BT, p[w1].numel() ? p[w1].size(1) : 0);
    }
};

struct Pre {                        // the products act(x W1) W2; the bias and the adapters' offsets are added where they are used
    Tensor w, a, v, g;              // for the decay, the learning rate, v's gate; the output gate itself
    List bias, off;                 // `Sums` in tmix_core_cuda.cu
};

Pre gate_outputs(const Shape& s, const List& p, const Gates& gates, const Tensor& low, const Lora& lora, bool gate) {
    Pre o;
    o.w = s.full(at::mm(gates.low.get(low, 0), p[W2]));
    o.a = s.full(at::mm(gates.low.get(low, 1), p[A2]));
    if (gate) o.v = s.full(at::mm(gates.low.get(low, 2), p[V2]));
    o.g = s.full(at::mm(gates.low.get(low, 3), p[G2]));
    o.bias = {p[W0], p[A0]};
    if (gate) o.bias.push_back(p[V0]);
    if (lora.slot.defined())
        for (int j = 0; j < lora.J; j++)
            for (int k = 0; k < 2; k++) o.off.push_back(lora.offset(j, k));
    return o;
}

struct Core {                       // see operators/fused_tmix.py
    Tensor w, z, b, k2, v2, norm, raw, s, sa, y, mean, rstd, out, bonus;
};

Core core_forward(const Shape& s, const List& p, const Tensor& r, const Tensor& k, const Tensor& v, const Pre& pre,
                  const Lora& lora, const Rows& where, const Opt& v_first, double eps, int64_t order, bool states, const List& kept) {
    using PreF = List(const Tensor&, const Opt&, const Tensor&, const Tensor&, const Opt&, const Opt&, const Tensor&,
                      const Tensor&, int64_t, const List&, const List&, at::ArrayRef<double>, at::IntArrayRef, const Opt&);
    using PostF = List(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, int64_t);
    using WkvF = void(Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&);
    using WkvR = void(Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, const Tensor&,
                      const Tensor&, const Tensor&, int64_t);
    static const auto pre_forward = find<PreF>(CORE "::pre_forward");
    static const auto post_forward = find<PostF>(CORE "::post_forward");
    static const auto wkv_forward = find<WkvF>(WKV7 "::forward");
    static const auto wkv_forward_rows = find<WkvR>(WKV7 "::forward_rows");
    const bool gate = pre.v.defined();
    Core c;
    List o = pre_forward.call(k, v, pre.w, pre.a, gate ? Opt(pre.v) : Opt(), gate ? v_first : Opt(), p[K_K], p[K_A], order,
                              pre.bias, pre.off, lora.offset_scales(), lora.offset_ends(), lora.slot);
    c.w = o[0]; c.z = o[1]; c.b = o[2]; c.k2 = o[3]; c.v2 = gate ? o[4] : v; c.norm = o[5];
    if (!kept.empty()) {
        c.raw = kept[0]; c.s = kept[1]; c.sa = kept[2];
    } else if (where.listed) {
        Tensor x[6] = {s.rows(c.w), s.rows(r), s.rows(c.k2), s.rows(c.v2), s.rows(c.z), s.rows(c.b)};
        const auto f32 = r.options().dtype(at::kFloat);
        c.raw = at::empty_like(r);
        c.s = states ? at::empty({where.chunks * (s.C / HEAD), HEAD, HEAD}, f32) : at::empty({0}, f32);
        c.sa = states ? at::empty({s.BT, s.C / HEAD, HEAD}, f32) : at::empty({0}, f32);
        Tensor y = s.rows(c.raw);
        wkv_forward_rows.call(x[0], x[1], x[2], x[3], x[4], x[5], y, c.s, c.sa, where.time, where.start, where.chunk, where.longest);
    } else {
        Tensor x[6] = {s.heads(c.w, -20.0), s.heads(r), s.heads(c.k2), s.heads(c.v2), s.heads(c.z), s.heads(c.b)};
        Tensor y = at::empty_like(x[0]);
        const auto f32 = r.options().dtype(at::kFloat);
        const int64_t len = s.T + s.pad, H = s.C / HEAD;
        c.s = states ? at::empty({s.B, H, len / CHUNK, HEAD, HEAD}, f32) : at::empty({0}, f32);
        c.sa = states ? at::empty({s.B, len, H, HEAD}, f32) : at::empty({0}, f32);
        wkv_forward.call(x[0], x[1], x[2], x[3], x[4], x[5], y, c.s, c.sa);
        c.raw = s.unpad(y);
    }
    std::tie(c.y, c.mean, c.rstd) = at::native_group_norm(s.flat(c.raw), p[LNX_W], p[LNX_B], s.BT, s.C, 1, s.C / HEAD, eps);
    c.y = s.full(c.y);
    o = post_forward.call(c.y, r, c.k2, c.v2, pre.g, p[R_K], order);
    c.out = o[0]; c.bonus = o[1];
    return c;
}

std::tuple<Tensor, Tensor, Tensor> layer_norm(const Tensor& x, const Tensor& w, const Tensor& b, double eps) {
    return at::native_layer_norm(x, {x.size(2)}, w, b, eps);
}

void check(const Tensor& x, const List& p) {
    TORCH_CHECK(x.dim() == 3 && x.size(2) % HEAD == 0 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
                "expected contiguous bf16 [B, T, C]");
    TORCH_CHECK(p.size() == N_WEIGHTS, "expected ", static_cast<int>(N_WEIGHTS), " weights");
}

} // namespace

// Whether these tensors can take this path: contiguous bf16 weights of the expected sizes on x's device.
bool supported(const Tensor& x, const Opt& v_first, const List& p, const List& lora) {
    const auto ok = [&](const Tensor& t, int64_t numel) {
        return t.numel() == numel && t.scalar_type() == at::kBFloat16 && t.device() == x.device() && t.is_contiguous();
    };
    if (x.dim() != 3 || x.size(2) % HEAD != 0 || x.scalar_type() != at::kBFloat16 || x.numel() < 32 * HEAD || p.size() != N_WEIGHTS)
        return false;
    const int64_t C = x.size(2);
    const bool gate = v_first.has_value();
    if (gate && (v_first->sizes() != x.sizes() || v_first->scalar_type() != at::kBFloat16)) return false;
    for (int i : {LN1_W, LN1_B, X_R, X_W, X_K, X_V, X_A, X_G, W0, A0, K_K, K_A, R_K, LNX_W, LNX_B, LN2_W, LN2_B, FX_K})
        if (!ok(p[i], C)) return false;
    if (gate && !ok(p[V0], C)) return false;
    for (int i : {W1, A1, V1, G1}) {
        if (i == V1 && !gate) continue;
        const Tensor &a = p[i], &b = p[i + 1];
        if (a.dim() != 2 || b.dim() != 2 || !ok(a, C * a.size(1)) || !ok(b, a.size(1) * C)) return false;
    }
    for (int i : {REC, KEY, VAL, OUT})
        if (p[i].dim() != 2 || p[i].size(1) != C || !ok(p[i], C * C)) return false;
    const Tensor &fk = p[FKEY], &fv = p[FVAL];
    if (fk.dim() != 2 || fv.dim() != 2 || fk.size(1) != C || !ok(fk, C * fk.size(0)) || !ok(fv, C * fk.size(0))) return false;
    for (const Tensor& t : lora)
        if (t.numel() && !ok(t, t.numel())) return false;
    return true;
}

// [out, and with `save`: x_mid, r, k, v, h, the low-rank gates' and the adapters' activations; with `keep` also the WKV
// kernel's output and states]; without `save` [out, v].
List forward(const Tensor& x_, const Opt& v_first, const List& p, const List& adapters, const Opt& rows, const Opt& slot,
             at::IntArrayRef cuts, at::ArrayRef<double> scales, at::ArrayRef<double> eps, int64_t order, const List& lists,
             at::IntArrayRef sizes, bool save, bool keep) {
    const at::AutoDispatchBelowADInplaceOrView guard;
    const Tensor x = x_.contiguous();
    check(x, p);
    const Shape s(x);
    const Rows where(lists, sizes);
    const Lora lora(adapters, rows, slot, where.listed, cuts, scales);
    const Gates gates(s, p);
    const bool gate = v_first.has_value();
    const Tensor low = gates.low.allocate(x), alow = lora.low.allocate(x);

    // time mix: the linear maps, the low-rank gates, the recurrence
    Tensor r, k, v;
    {
        const List m = mix6_forward(std::get<0>(layer_norm(x, p[LN1_W], p[LN1_B], eps[0])), p, where);   // r, w, k, v, a, g
        const Tensor in[3] = {s.flat(m[0]), s.flat(m[2]), s.flat(m[3])};
        const List y{at::mm(in[0], p[REC].t()), at::mm(in[1], p[KEY].t()), at::mm(in[2], p[VAL].t())};
        const std::vector<int> maps = lora.active({M_REC, M_KEY, M_VAL});
        if (!maps.empty()) {
            List xs, ys;
            for (int i : maps) { xs.push_back(in[i]); ys.push_back(y[i]); }
            lora.forward(maps, lora.take(xs), ys, alow);
        }
        r = s.full(y[0]); k = s.full(y[1]); v = s.full(y[2]);
        Tensor l = gates.low.get(low, 0);
        at::mm_out(l, s.flat(m[1]), p[W1]).tanh_();
        l = gates.low.get(low, 1);
        at::mm_out(l, s.flat(m[4]), p[A1]);
        if (gate) {
            l = gates.low.get(low, 2);
            at::mm_out(l, in[2], p[V1]);
        }
        l = gates.low.get(low, 3);
        at::mm_out(l, s.flat(m[5]), p[G1]).sigmoid_();
    }
    Core c = core_forward(s, p, r, k, v, gate_outputs(s, p, gates, low, lora, gate), lora, where, v_first, eps[1], order, keep, {});
    Tensor y = at::mm(s.flat(c.out), p[OUT].t());
    std::vector<int> maps = lora.active({M_OUT});
    if (!maps.empty()) lora.forward(maps, lora.take({s.flat(c.out)}), {y}, alow);
    const Tensor x_mid = s.full(y.add_(s.flat(x)));
    List kept;
    if (keep) kept = {c.raw, c.s, c.sa};
    c = Core();

    // channel mix
    Tensor f = s.flat(shift_forward(std::get<0>(layer_norm(x_mid, p[LN2_W], p[LN2_B], eps[2])), p[FX_K], where));
    const Tensor h = at::mm(f, p[FKEY].t());
    maps = lora.active({M_FKEY});
    if (!maps.empty()) lora.forward(maps, lora.take({f}), {h}, alow);
    f = relu2_forward(h);
    y = at::mm(f, p[FVAL].t());
    maps = lora.active({M_FVAL});
    if (!maps.empty()) lora.forward(maps, lora.take({f}), {y}, alow);
    const Tensor out = s.full(y.add_(s.flat(x_mid)));
    if (!save) return {out, v};
    List all{out, x_mid, r, k, v, h, low, alow};
    all.insert(all.end(), kept.begin(), kept.end());
    return all;
}

// saved: what forward returned after `out`. Returns the gradients asked for, in this order: x, v_first, the weights in
// need_p (bit = index in p), the adapters' tensors in need_a (bit = index in the list).
List backward(const Tensor& g_out, const Opt& g_v_later, const Tensor& x_, const Opt& v_first, const List& saved, const List& p,
              const List& adapters, const Opt& rows, const Opt& slot, at::IntArrayRef cuts, at::ArrayRef<double> scales,
              at::ArrayRef<double> eps, int64_t order, const List& lists, at::IntArrayRef sizes, bool need_x, bool need_first,
              int64_t need_p, int64_t need_a) {
    using PostB = List(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, int64_t);
    using PreB = List(const List&, const Tensor&, const Tensor&, const Opt&, const Tensor&, const Tensor&, const Opt&, const Opt&,
                      const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, bool, int64_t,
                      const List&, const List&, at::ArrayRef<double>, at::IntArrayRef, const Opt&);
    using WkvB = void(Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&,
                      Tensor&, Tensor&, Tensor&, Tensor&);
    using WkvR = void(Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&,
                      Tensor&, Tensor&, Tensor&, Tensor&, const Tensor&, const Tensor&, const Tensor&, int64_t);
    static const auto post_backward = find<PostB>(CORE "::post_backward");
    static const auto pre_backward = find<PreB>(CORE "::pre_backward");
    static const auto wkv_backward = find<WkvB>(WKV7 "::backward");
    static const auto wkv_backward_rows = find<WkvR>(WKV7 "::backward_rows");
    const at::AutoDispatchBelowADInplaceOrView guard;
    const Tensor x = x_.contiguous(), g_y = g_out.contiguous();
    check(x, p);
    const Shape s(x);
    const Rows where(lists, sizes);
    const Lora lora(adapters, rows, slot, where.listed, cuts, scales);
    const Gates gates(s, p);
    const bool gate = v_first.has_value(), all_rows = lora.everywhere();
    const uint64_t need_l = static_cast<uint64_t>(need_a);
    const auto need = [&](int i) { return (need_p >> i & 1) != 0; };
    const auto any = [&](std::initializer_list<int> w) { bool a = false; for (int i : w) a = a || need(i); return a; };
    TORCH_CHECK(saved.size() == 7 || saved.size() == 10, "unexpected number of saved tensors");
    const Tensor &x_mid = saved[0], &r = saved[1], &k = saved[2], &v = saved[3], &h = saved[4], &low = saved[5], &alow = saved[6];
    List gp(N_WEIGHTS), gl(adapters.size());
    // The token shift of x with each of the factors p_k at the adapters' rows; whole: at all rows, where it has been computed.
    const auto shifted = [&](const Tensor& x, const List& p_k, const List& whole) -> List {
        if (all_rows) return whole;
        if (lora.sliced && !whole.empty()) return lora.first(whole);
        return block_shift_rows(x, lora.rows, lora.n, where.prev.value_or(Tensor()), p_k).unbind(0);
    };

    // channel mix
    Tensor g_mid;
    {
        Tensor x2, mean, rstd, f;
        std::tie(x2, mean, rstd) = layer_norm(x_mid, p[LN2_W], p[LN2_B], eps[2]);
        const Tensor g = s.flat(g_y);
        std::vector<int> maps = lora.active({M_FVAL});
        const bool a_fv = lora.need_a(need_l, maps);
        if (need(FVAL) || (a_fv && all_rows)) f = relu2_forward(h);
        if (need(FVAL)) gp[FVAL] = at::mm(g.t(), f);
        Tensor d = at::mm(g, p[FVAL]);
        if (!maps.empty()) {
            List in;
            if (a_fv)
                in = f.defined() && (all_rows || lora.sliced) ? lora.first({f}) : lora.sliced ? List{relu2_forward(lora.first({h})[0])}
                                                                                            : block_take_rows({h}, lora.rows, true).unbind(0);
            lora.add_inputs({d}, lora.backward(maps, lora.take({g}), in, alow, h.size(1), true, need_l, gl, {d}));
        }
        d = relu2_backward(d, h);
        maps = lora.active({M_FKEY});
        const bool a_fk = lora.need_a(need_l, maps);
        if (need(FKEY) || (a_fk && all_rows)) f = s.flat(shift_forward(x2, p[FX_K], where));
        else f.reset();
        if (need(FKEY)) gp[FKEY] = at::mm(d.t(), f);
        Tensor e = at::mm(d, p[FKEY]);
        if (!maps.empty()) {
            const List in = a_fk ? shifted(x2, {p[FX_K]}, f.defined() ? List{f} : List{}) : List{};
            lora.add_inputs({e}, lora.backward(maps, lora.take({d}), in, alow, s.C, true, need_l, gl, {e}));
        }
        const List o = shift_backward(s.full(e), need(FX_K) ? Opt(x2) : Opt(), p[FX_K], where);
        if (need(FX_K)) gp[FX_K] = o[1].sum_to_size(p[FX_K].sizes());
        std::tie(g_mid, gp[LN2_W], gp[LN2_B]) = at::native_layer_norm_backward(
            o[0], x_mid, {s.C}, mean, rstd, p[LN2_W], p[LN2_B], {true, need(LN2_W), need(LN2_B)});
        g_mid.add_(g_y);
    }

    // time mix: the output projection, group norm and the recurrence
    Tensor x1, mean1, rstd1;
    std::tie(x1, mean1, rstd1) = layer_norm(x, p[LN1_W], p[LN1_B], eps[0]);
    const Pre pre = gate_outputs(s, p, gates, low, lora, gate);
    List g_pre;   // gradients of r, k, v, w_pre, a_pre (, the gate, v_first) and the terms of those of k_k, k_a, r_k
    Tensor g_g;
    {
        Core c = core_forward(s, p, r, k, v, pre, lora, where, v_first, eps[1], order, true, List(saved.begin() + 7, saved.end()));
        const Tensor g = s.flat(g_mid);
        const std::vector<int> maps = lora.active({M_OUT});
        if (need(OUT)) gp[OUT] = at::mm(g.t(), s.flat(c.out));
        const Tensor d = at::mm(g, p[OUT]);
        if (!maps.empty()) {
            const List in = lora.need_a(need_l, maps) ? lora.take({s.flat(c.out)}) : List{};
            lora.add_inputs({d}, lora.backward(maps, lora.take({g}), in, alow, s.C, true, need_l, gl, {d}));
        }
        List o = post_backward.call(s.full(d), c.y, c.v2, pre.g, c.bonus, order);
        const Tensor d_y = o[0], d_bonus = o[2];
        g_g = o[1];
        c.y.reset(); c.out.reset();
        Tensor d_raw;
        std::tie(d_raw, gp[LNX_W], gp[LNX_B]) = at::native_group_norm_backward(
            s.flat(d_y), s.flat(c.raw), c.mean, c.rstd, p[LNX_W], s.BT, s.C, 1, s.C / HEAD, {true, need(LNX_W), need(LNX_B)});
        List q;
        if (where.listed) {
            Tensor in[7] = {s.rows(c.w), s.rows(r), s.rows(c.k2), s.rows(c.v2), s.rows(c.z), s.rows(c.b), s.rows(d_raw)}, o[6];
            for (int i = 0; i < 6; i++) { q.push_back(at::empty_like(r)); o[i] = s.rows(q[i]); }
            wkv_backward_rows.call(in[0], in[1], in[2], in[3], in[4], in[5], in[6], c.s, c.sa, o[0], o[1], o[2], o[3], o[4], o[5],
                                   where.time, where.start, where.chunk, where.longest);
        } else {
            Tensor in[6] = {s.heads(c.w, -20.0), s.heads(r), s.heads(c.k2), s.heads(c.v2), s.heads(c.z), s.heads(c.b)};
            Tensor dy = s.heads(s.full(d_raw));
            for (int i = 0; i < 6; i++) q.push_back(at::empty_like(in[0]));
            wkv_backward.call(in[0], in[1], in[2], in[3], in[4], in[5], dy, c.s, c.sa, q[0], q[1], q[2], q[3], q[4], q[5]);
            for (Tensor& t : q) t = s.unpad(t);
        }
        c.w.reset(); c.b.reset(); c.k2.reset(); c.v2.reset(); c.raw.reset(); c.s.reset(); c.sa.reset(); d_raw.reset();
        const bool params = any({K_K, K_A, R_K});
        const Tensor d_v = q[3];
        g_pre = pre_backward.call({q[0], q[1], q[2], q[3], q[4], q[5], d_y, d_bonus}, r, k, v, pre.w, pre.a,
                                  gate ? Opt(pre.v) : Opt(), gate ? v_first : Opt(), c.z, c.norm, c.bonus, p[K_K], p[K_A], p[R_K],
                                  params, order, pre.bias, pre.off, lora.offset_scales(), lora.offset_ends(), lora.slot);
        // Layer 0's v also goes to the later layers: their gradient, the bonus term's, the recurrence's, in this order.
        if (!gate) g_pre[2] = (g_v_later.has_value() ? at::add(*g_v_later, g_pre[2]) : g_pre[2]).add_(d_v);
        if (params) {   // the same reductions over positions as autograd's for the broadcast parameters
            const size_t i = g_pre.size() - 3;
            if (need(K_K)) gp[K_K] = g_pre[i].sum_to_size(p[K_K].sizes());
            if (need(K_A)) gp[K_A] = g_pre[i + 1].sum_to_size(p[K_A].sizes());
            if (need(R_K)) gp[R_K] = g_pre[i + 2].view({s.B, s.T, -1, HEAD}).sum_to_size(p[R_K].sizes());
        }
    }

    // the low-rank gates and the three linear maps; x's gradient only if something upstream needs it
    const bool mix_params = any({X_R, X_W, X_K, X_V, X_A, X_G}), ln1_params = any({LN1_W, LN1_B});
    const bool up = need_x || mix_params || ln1_params;
    List m;       // the token shift's outputs, where a gradient needs them whole
    const std::vector<int> maps = lora.active({M_REC, M_KEY, M_VAL});
    const bool a_maps = lora.need_a(need_l, maps);
    if (any({W1, A1, V1, G1, REC, KEY, VAL}) || (a_maps && all_rows)) m = mix6_forward(x1, p, where);
    if (need(W0)) gp[W0] = g_pre[3].sum_to_size(p[W0].sizes());
    if (need(A0)) gp[A0] = g_pre[4].sum_to_size(p[A0].sizes());
    if (gate && need(V0)) gp[V0] = g_pre[5].sum_to_size(p[V0].sizes());
    if (lora.slot.defined()) {   // the adapters' offsets: sums over their rows
        const List g = lora.take({s.flat(g_pre[3]), s.flat(g_pre[4])});
        for (int j = 0; j < lora.J; j++) {
            for (int i = 0; i < 2; i++) {
                const int at = j * PER_ADAPTER + 2 * N_MAPS + i;
                if (!(need_l >> at & 1)) continue;
                gl[at] = lora.part(g[i], j).sum_to_size(adapters[at].sizes());
                if (scales[j] != 1) gl[at].mul_(scales[j]);
            }
        }
    }
    // Of act(x W1) W2; g3: its gradient. Returns x's, or adds it to `into`.
    const auto gate_backward = [&](int i, int w1, const Tensor& g3, int in, Tensor into = Tensor()) -> Tensor {
        const Tensor g = s.flat(g3), a = gates.low.get(low, i);
        if (need(w1 + 1)) gp[w1 + 1] = at::mm(a.t(), g);
        if (!up && !need(w1)) return Tensor();
        Tensor d = at::mm(g, p[w1 + 1].t());
        if (i == 0) at::tanh_backward_out(d, d, a);
        if (i == 3) at::sigmoid_backward_out(d, d, a);
        if (need(w1)) gp[w1] = at::mm(s.flat(m[in]).t(), d);
        if (into.defined()) return into.addmm_(d, p[w1].t());
        return up ? at::mm(d, p[w1].t()) : Tensor();
    };
    const int weight[3] = {REC, KEY, VAL}, mixed[3] = {0, 2, 3};
    Tensor g_in[3];
    for (int i = 0; i < 3; i++) {
        const Tensor g = s.flat(g_pre[i]);
        if (need(weight[i])) gp[weight[i]] = at::mm(g.t(), s.flat(m[mixed[i]]));
        if (up) g_in[i] = at::mm(g, p[weight[i]]);
    }
    const Tensor g_xw = gate_backward(0, W1, g_pre[3], 1), g_xa = gate_backward(1, A1, g_pre[4], 4);
    const Tensor tap = gate ? gate_backward(2, V1, g_pre[5], 3, lora.sliced ? g_in[2] : Tensor()) : Tensor(), g_xg = gate_backward(3, G1, g_g, 5);
    if (!maps.empty()) {
        List in, whole, into;
        for (int i : maps) { whole.push_back(s.flat(g_pre[i])); into.push_back(g_in[i]); }
        if (a_maps) {
            List x_p, given;
            for (int i : maps) x_p.push_back(p[i == M_REC ? X_R : i == M_KEY ? X_K : X_V]);
            if (!m.empty())
                for (int i : maps) given.push_back(s.flat(m[mixed[i]]));
            in = shifted(x1, x_p, given);
        }
        const List d = lora.backward(maps, lora.take(whole), in, alow, s.C, up, need_l, gl, into);
        if (up && !lora.sliced) {   // xv has one more consumer, its gate's: that gradient comes first, then the adapters', then the map's
            List y;
            for (int i : maps)
                if (i != M_VAL || !gate) y.push_back(g_in[i]);
            if (!y.empty()) lora.add_inputs(y, d);
            if (gate && maps.back() == M_VAL) {
                if (all_rows) g_in[2].add_(at::add(tap, d.back()));
                else block_add_tap(g_in[2], tap, lora.slot, d.back());
            } else if (gate) {
                g_in[2].add_(tap);
            }
        }
    } else if (up && gate && !lora.sliced) {
        g_in[2].add_(tap);
    }
    m.clear();
    Tensor g_x;
    if (up) {
        const List o = mix6_backward({s.full(g_in[0]), s.full(g_xw), s.full(g_in[1]), s.full(g_in[2]), s.full(g_xa), s.full(g_xg)},
                                     mix_params ? Opt(x1) : Opt(), p, where);
        if (mix_params)
            for (int i = 0; i < 6; i++)
                if (need(X_R + i)) gp[X_R + i] = o[1].select(0, i).to(at::kBFloat16).view(p[X_R + i].sizes());
        std::tie(g_x, gp[LN1_W], gp[LN1_B]) = at::native_layer_norm_backward(
            o[0], x, {s.C}, mean1, rstd1, p[LN1_W], p[LN1_B], {need_x, need(LN1_W), need(LN1_B)});
    }

    List out;
    if (need_x) out.push_back(g_x.add_(g_mid));
    if (need_first) out.push_back(g_pre[6]);
    for (int i = 0; i < N_WEIGHTS; i++)
        if (need(i)) out.push_back(gp[i]);
    for (size_t i = 0; i < gl.size(); i++)
        if (need_l >> i & 1) out.push_back(gl[i]);
    return out;
}

// The extension loader passes -DRWKVTUNE_OP_NAMESPACE=<name> (see wkv7_op.cpp for why the wrappers are needed).
#ifndef RWKVTUNE_OP_NAMESPACE
#error "RWKVTUNE_OP_NAMESPACE must be defined (see rwkvtune/models/rwkv7/operators/wkv_loader.py)"
#endif
#define RWKVTUNE_TORCH_LIBRARY(ns, m) TORCH_LIBRARY(ns, m)
#define RWKVTUNE_TORCH_LIBRARY_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)

RWKVTUNE_TORCH_LIBRARY(RWKVTUNE_OP_NAMESPACE, m) {
    m.def("supported(Tensor x, Tensor? v_first, Tensor[] p, Tensor[] lora) -> bool");
    m.def("forward(Tensor x, Tensor? v_first, Tensor[] p, Tensor[] lora, Tensor? rows, Tensor? slot, int[] cuts, "
          "float[] scales, float[] eps, int order, Tensor[] lists, int[] sizes, bool save, bool keep) -> Tensor[]");
    m.def("backward(Tensor g, Tensor? g_v_later, Tensor x, Tensor? v_first, Tensor[] saved, Tensor[] p, Tensor[] lora, "
          "Tensor? rows, Tensor? slot, int[] cuts, float[] scales, float[] eps, int order, Tensor[] lists, int[] sizes, "
          "bool need_x, bool need_first, int need_p, int need_a) -> Tensor[]");
}

RWKVTUNE_TORCH_LIBRARY_IMPL(RWKVTUNE_OP_NAMESPACE, CUDA, m) {
    m.impl("supported", &supported);
    m.impl("forward", &forward);
    m.impl("backward", &backward);
}
