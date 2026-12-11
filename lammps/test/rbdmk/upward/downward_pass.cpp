#include "downward_pass.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace upward {

namespace {

template <class F>
inline void for_box(const Box3 &b, F f)
{
  for (int i = b.a[0].lo; i < b.a[0].hi; ++i)
    for (int j = b.a[1].lo; j < b.a[1].hi; ++j)
      for (int k = b.a[2].lo; k < b.a[2].hi; ++k) f(i, j, k);
}

inline int checked_count(long long words, const char *what)
{
  if (words > 2000000000LL) {
    std::fprintf(stderr, "downward: %s block of %lld complex words exceeds "
                         "the int message count\n", what, words);
    std::abort();
  }
  return (int)words;
}

size_t assign_offsets(std::vector<PeerBlock> &b, int M)
{
  size_t off = 0;
  for (PeerBlock &p : b) {
    p.offset = off;
    off += (size_t)p.count * M;
  }
  return off;
}

}  // namespace

// ---------------------------------------------------------------------------

void DownwardExchange::build(const Geometry &g, int plev, int me, int M)
{
  plev_ = plev;
  me_ = me;
  M_ = M;
  ownedP_ = g.owned_box(plev, me);
  ownedC_ = g.owned_box(plev + 1, me);
  parentsOfMine_ = parent_box(ownedC_);
  local_ = intersect(ownedP_, parentsOfMine_);
  sends_.clear();
  recvs_.clear();

  const int nr = g.nranks();
  for (int q = 0; q < nr; ++q) {
    if (q == me) continue;
    // I send q the parents I own that q has a child of.
    const Box3 s = intersect(ownedP_, parent_box(g.owned_box(plev + 1, q)));
    if (!s.empty()) sends_.push_back(PeerBlock{q, s, 0, s.count()});
    // I receive from q the parents q owns that I have a child of.
    const Box3 r = intersect(parentsOfMine_, g.owned_box(plev, q));
    if (!r.empty()) recvs_.push_back(PeerBlock{q, r, 0, r.count()});
  }

  sbuf_.resize(assign_offsets(sends_, M));
  rbuf_.resize(assign_offsets(recvs_, M));
  reqs_.resize(sends_.size() + recvs_.size());

  // Downward fan-out: distinct remote child representatives one parent feeds.
  max_fanout_ = 0;
  for_box(ownedP_, [&](int i, int j, int k) {
    int seen[8], n = 0;
    for (int b = 0; b < 8; ++b) {
      const int o = g.node_owner(plev + 1, 2 * i + ((b >> 2) & 1),
                                 2 * j + ((b >> 1) & 1), 2 * k + (b & 1));
      if (o == me) continue;
      bool dup = false;
      for (int t = 0; t < n; ++t)
        if (seen[t] == o) dup = true;
      if (!dup) seen[n++] = o;
    }
    if (n > max_fanout_) max_fanout_ = n;
  });
}

void DownwardExchange::run(const Geometry &g, const DownTranslate &dt,
                           const NodeField &Jp, const NodeField &Ic,
                           NodeField &Jc, MPI_Comm comm, int tag,
                           DownStats &st)
{
  (void)g;
  const int M = M_;

  double t0 = MPI_Wtime();
  // J_{l+1}(C) starts as its own lateral term.
  for (long long s = 0; s < Ic.nnodes(); ++s) {
    cplx *d = Jc.at_slot(s);
    const cplx *src = Ic.at_slot(s);
    for (int m = 0; m < M; ++m) d[m] = src[m];
  }
  st.t_local += MPI_Wtime() - t0;

  int nreq = 0;
  for (const PeerBlock &r : recvs_) {
    MPI_Irecv(rbuf_.data() + r.offset, checked_count(r.count * M, "recv"),
              MPI_C_DOUBLE_COMPLEX, r.peer, tag, comm, &reqs_[nreq++]);
    ++st.msgs_recv;
    st.words_recv += r.count * M;
  }

  t0 = MPI_Wtime();
  for (const PeerBlock &s : sends_) {
    cplx *out = sbuf_.data() + s.offset;
    size_t w = 0;
    for_box(s.nodes, [&](int i, int j, int k) {
      const cplx *src = Jp.at(i, j, k);
      for (int m = 0; m < M; ++m) out[w + m] = src[m];
      w += M;
    });
    MPI_Isend(out, checked_count(s.count * M, "send"), MPI_C_DOUBLE_COMPLEX,
              s.peer, tag, comm, &reqs_[nreq++]);
    ++st.msgs_sent;
    st.words_sent += s.count * M;
    st.nodes_sent += s.count;
  }
  st.t_pack += MPI_Wtime() - t0;

  // Children whose parent I also own need no wire.
  t0 = MPI_Wtime();
  for_box(local_, [&](int i, int j, int k) {
    const cplx *Jparent = Jp.at(i, j, k);
    for (int b = 0; b < 8; ++b) {
      const int ci = 2 * i + ((b >> 2) & 1);
      const int cj = 2 * j + ((b >> 1) & 1);
      const int ck = 2 * k + (b & 1);
      if (!Jc.box.contains(ci, cj, ck)) continue;
      cplx *d = Jc.at(ci, cj, ck);
      const cplx *D = dt.d(plev_, b);
      for (int m = 0; m < M; ++m) d[m] += D[m] * Jparent[m];
      ++st.xlate_local;
    }
  });
  st.t_local += MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  if (nreq) MPI_Waitall(nreq, reqs_.data(), MPI_STATUSES_IGNORE);
  st.t_wait += MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  for (const PeerBlock &r : recvs_) {
    const cplx *in = rbuf_.data() + r.offset;
    size_t w = 0;
    for_box(r.nodes, [&](int i, int j, int k) {
      const cplx *Jparent = in + w;
      for (int b = 0; b < 8; ++b) {
        const int ci = 2 * i + ((b >> 2) & 1);
        const int cj = 2 * j + ((b >> 1) & 1);
        const int ck = 2 * k + (b & 1);
        if (!Jc.box.contains(ci, cj, ck)) continue;
        cplx *d = Jc.at(ci, cj, ck);
        const cplx *D = dt.d(plev_, b);
        for (int m = 0; m < M; ++m) d[m] += D[m] * Jparent[m];
        ++st.xlate_remote;
      }
      w += M;
    });
  }
  st.t_unpack += MPI_Wtime() - t0;

  st.peers_sent += (int)sends_.size();
  st.peers_recv += (int)recvs_.size();
  if ((int)sends_.size() > st.max_peers_sent) st.max_peers_sent = (int)sends_.size();
  if ((int)recvs_.size() > st.max_peers_recv) st.max_peers_recv = (int)recvs_.size();
  if (max_fanout_ > st.max_fanout) st.max_fanout = max_fanout_;
}

// ---------------------------------------------------------------------------

void NodeScatter::build(const Geometry &g, int lev, int me, int M)
{
  lev_ = lev;
  me_ = me;
  M_ = M;
  owned_ = g.owned_box(lev, me);
  touch_ = g.touch_box(lev, me);
  local_ = intersect(owned_, touch_);
  sends_.clear();
  recvs_.clear();

  const int nr = g.nranks();
  for (int q = 0; q < nr; ++q) {
    if (q == me) continue;
    // I send q the nodes I own that q's subdomain touches.
    const Box3 s = intersect(owned_, g.touch_box(lev, q));
    if (!s.empty()) sends_.push_back(PeerBlock{q, s, 0, s.count()});
    // I receive the nodes my subdomain touches that q owns.
    const Box3 r = intersect(touch_, g.owned_box(lev, q));
    if (!r.empty()) recvs_.push_back(PeerBlock{q, r, 0, r.count()});
  }

  sbuf_.resize(assign_offsets(sends_, M));
  rbuf_.resize(assign_offsets(recvs_, M));
  reqs_.resize(sends_.size() + recvs_.size());

  max_fanout_ = 0;
  for_box(owned_, [&](int i, int j, int k) {
    const Box3 pb = g.producer_box(lev, i, j, k);
    int n = (int)pb.count();
    int mc[3];
    g.rank_coords(me, mc);
    if (pb.contains(mc[0], mc[1], mc[2])) --n;
    if (n > max_fanout_) max_fanout_ = n;
  });
}

void NodeScatter::run(const NodeField &src, NodeField &dst, MPI_Comm comm,
                      int tag, DownStats &st)
{
  const int M = M_;
  double t0 = MPI_Wtime();
  dst.zero();
  for_box(local_, [&](int i, int j, int k) {
    cplx *d = dst.at(i, j, k);
    const cplx *s = src.at(i, j, k);
    for (int m = 0; m < M; ++m) d[m] = s[m];
  });
  st.t_local += MPI_Wtime() - t0;

  int nreq = 0;
  for (const PeerBlock &r : recvs_) {
    MPI_Irecv(rbuf_.data() + r.offset, checked_count(r.count * M, "recv"),
              MPI_C_DOUBLE_COMPLEX, r.peer, tag, comm, &reqs_[nreq++]);
    ++st.msgs_recv;
    st.words_recv += r.count * M;
  }
  t0 = MPI_Wtime();
  for (const PeerBlock &s : sends_) {
    cplx *out = sbuf_.data() + s.offset;
    size_t w = 0;
    for_box(s.nodes, [&](int i, int j, int k) {
      const cplx *p = src.at(i, j, k);
      for (int m = 0; m < M; ++m) out[w + m] = p[m];
      w += M;
    });
    MPI_Isend(out, checked_count(s.count * M, "send"), MPI_C_DOUBLE_COMPLEX,
              s.peer, tag, comm, &reqs_[nreq++]);
    ++st.msgs_sent;
    st.words_sent += s.count * M;
    st.nodes_sent += s.count;
  }
  st.t_pack += MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  if (nreq) MPI_Waitall(nreq, reqs_.data(), MPI_STATUSES_IGNORE);
  st.t_wait += MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  for (const PeerBlock &r : recvs_) {
    const cplx *in = rbuf_.data() + r.offset;
    size_t w = 0;
    for_box(r.nodes, [&](int i, int j, int k) {
      cplx *d = dst.at(i, j, k);
      for (int m = 0; m < M; ++m) d[m] = in[w + m];
      w += M;
    });
  }
  st.t_unpack += MPI_Wtime() - t0;

  st.peers_sent += (int)sends_.size();
  st.peers_recv += (int)recvs_.size();
  if ((int)sends_.size() > st.max_peers_sent) st.max_peers_sent = (int)sends_.size();
  if ((int)recvs_.size() > st.max_peers_recv) st.max_peers_recv = (int)recvs_.size();
  if (max_fanout_ > st.max_fanout) st.max_fanout = max_fanout_;
}

// ---------------------------------------------------------------------------

long long Evaluator::evaluate(const Particles &p,
                              const std::vector<const NodeField *> &fields,
                              std::vector<double> &out)
{
  const int M = md_.M;
  const int nlev = g_.nlevels();
  const long long chunk = 64;
  buf_.resize((size_t)chunk * M);
  out.assign((size_t)p.n, 0.0);
  long long stray = 0;

  for (long long i0 = 0; i0 < p.n; i0 += chunk) {
    const long long i1 = std::min(i0 + chunk, p.n);
    const long long nc = i1 - i0;

    // exp(+i k_m . x_i), paid once for every level the caller wants.
    for (long long ii = 0; ii < nc; ++ii) {
      const double *uu = p.pos(i0 + ii);
      const double x0 = uu[0] * g_.boxlen(0);
      const double x1 = uu[1] * g_.boxlen(1);
      const double x2 = uu[2] * g_.boxlen(2);
      cplx *b = &buf_[(size_t)ii * M];
      for (int m = 0; m < M; ++m) {
        const double *kk = md_.kv(m);
        const double a = kk[0] * x0 + kk[1] * x1 + kk[2] * x2;
        b[m] = cplx(std::cos(a), std::sin(a));
      }
    }

    for (int lev = 0; lev < nlev; ++lev) {
      const NodeField *f = (lev < (int)fields.size()) ? fields[lev] : nullptr;
      if (!f) continue;
      // exp(-i k.c) is the conjugate of the upward centre phase.
      const cplx *ex = ph_.center(lev, 0);
      const cplx *ey = ph_.center(lev, 1);
      const cplx *ez = ph_.center(lev, 2);
      for (long long ii = 0; ii < nc; ++ii) {
        const double *uu = p.pos(i0 + ii);
        const int ci = g_.cell_of(lev, 0, uu[0]);
        const int cj = g_.cell_of(lev, 1, uu[1]);
        const int ck = g_.cell_of(lev, 2, uu[2]);
        if (!f->box.contains(ci, cj, ck)) {
          ++stray;
          continue;
        }
        const cplx *J = f->at(ci, cj, ck);
        const cplx *bx = ex + (size_t)ci * M;
        const cplx *by = ey + (size_t)cj * M;
        const cplx *bz = ez + (size_t)ck * M;
        const cplx *b = &buf_[(size_t)ii * M];
        double acc = 0.0;
        for (int m = 0; m < M; ++m)
          acc += (J[m] * b[m] * std::conj(bx[m] * by[m] * bz[m])).real();
        out[(size_t)(i0 + ii)] += acc;
        ++evals_;
      }
    }
  }
  return stray;
}

}  // namespace upward
