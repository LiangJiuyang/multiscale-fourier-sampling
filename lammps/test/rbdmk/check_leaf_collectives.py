#!/usr/bin/env python3
"""Structural gate (plan 2026-08-09-leaf-interface-opt, O2 / brief section 11):
NO MPI COLLECTIVE ON THE PER-STEP LEAF PATH.

After Task 3 the claim is that the pre-existing excursion Allreduce is the ONLY
per-step collective in the leaf interface -- the count handshake is folded into
the envelope header and the memory guard moved to the epoch rebuild (init()).
That is a property of the SOURCE, and it is exactly the kind of property a later
patch reintroduces by accident: an Allreduce added "just for a check" inside
reduce_leaves is invisible to every correctness gate and costs the whole
optimization. So it is gated here rather than asserted in a report.

EXTENDED [tree-comm-opt CF-8, Task 4] to rbdmk_noderelay.cpp. `tree_scatter
node` puts the relay's begin/flush/deliver/finish cycle ON that same per-step
path, so the claim now covers it too: every collective the relay makes must be
inside set_epoch() (an epoch rebuild, where collectives are explicitly allowed
-- the two Allgathers, the D7 step-4 signature Allreduce and the step-5 memory
cap all live there), and NONE inside the four step-path functions. The relay's
own header says so; this is where it is checked.

This does NOT replace the runtime gates in test_treeleaf.cpp / test_treenode.cpp,
which assert one envelope per edge per phase and one packet per relay edge per
phase from measured counts. The three catch different regressions: this one
catches a collective, those catch an extra point-to-point message. All run in
`run_tree_tests.sh all`.

Usage: check_leaf_collectives.py [<source> ...]
       (defaults to the two tree sources this gate covers)
"""
import re
import sys

BAD = ("MPI_Allreduce", "MPI_Alltoall", "MPI_Alltoallv", "MPI_Barrier", "MPI_Bcast",
       "MPI_Gather", "MPI_Gatherv", "MPI_Allgather", "MPI_Allgatherv", "MPI_Reduce",
       "MPI_Scan", "MPI_Scatter", "MPI_Scatterv", "MPI_Exscan", "MPI_Neighbor_alltoall")

# Per source file: the step-path functions, each as
#   (label, definition line, end sentinel)
# THE END SENTINEL IS LOAD-BEARING AND IT IS NOT SELF-DESCRIBING. If it stops
# matching, this gate reports "could not delimit" rather than passing vacuously
# -- which is the right failure and is how the 2026-08-10 change to
# `ph.t_local = ...` (it became the residual slice, `slice_local(t_start, ph)`)
# was caught. Keep every sentinel in step with its function's tail.
#
# The two leaf stages after O3 live on RbdmkLeafTransport (one round serves every
# fused channel); the thin RbdmkTreeComm<T> wrappers that still carry the old
# names only forward to them.
LEAF_END = "ph.t_local = slice_local(t_start, ph);"
FILES = {
    "rbdmk_tree_comm.cpp": (
        ("reduce_leaves", "void RbdmkLeafTransport::reduce()", LEAF_END),
        ("scatter_leaves", "void RbdmkLeafTransport::scatter()", LEAF_END),
        # ---- D8's OWN GATE [tree-comm-opt Task 6] -------------------------
        # THE THREE TREE STAGES. `tree_ranks owners` lets a non-tree rank RETURN
        # EARLY from each of these, which is sound if and only if the body they
        # skip contains no collective -- a collective there would be a rank
        # missing from it, i.e. a hang, and it is the ONE structural precondition
        # the whole mode rests on. It is true today (the stages are pure p2p,
        # which is why D8 is implementable at all) and the plan asks for it to be
        # GATED so it stays true: this is that gate. The three sentinels are each
        # stage's own tail statement -- the peer-count block that closes its last
        # level -- so a rewrite that moved them fails loudly instead of silently
        # dropping the check.
        # tree_wait_all() IS the stage waits now [Task 6 review item 4]: upward and
        # downward route their MPI_Waitall through it, which makes the textual scan
        # of THEIR bodies blind to anything added inside it. Delimited and scanned
        # like any other step-path helper, so a collective added to the watchdog
        # (an Allreduce "to agree on the deadline", say) fails this gate instead of
        # hiding one function call away from every body that uses it.
        ("tree_wait_all", "inline void tree_wait_all(std::vector<MPI_Request> &reqs",
         "MPI_Waitall((int) reqs.size(), reqs.data(), MPI_STATUSES_IGNORE);"),
        ("upward", "template <class T> void RbdmkTreeComm<T>::upward()", "ph.peers = np;"),
        ("lateral",
         "template <class T> void RbdmkTreeComm<T>::lateral(int l, const std::complex<float> *tw27)",
         "1e3 * ph.t_wait, 1e3 * ph.t_test, 1e3 * ph.t_unpack);"),
        ("downward", "template <class T> void RbdmkTreeComm<T>::downward()", "ph.peers = np;"),
    ),
    # The relay's four step-path entry points [D4 steps 1-6]. Each is delimited
    # by its own tail statement rather than by a shared one, because they are
    # four separate functions -- and the tails chosen are the state transitions
    # the protocol itself is written around, so a rewrite that moved them would
    # be a rewrite of the state machine and should fail this gate loudly.
    #
    # NOT set_epoch(): that IS the epoch rebuild, and its collectives are the
    # point of it (D7's two Allgathers, the step-4 signature Allreduce, the
    # step-5 memory cap). A gate that forbade them there would forbid the
    # design.
    "rbdmk_noderelay.cpp": (
        ("relay begin", "void RbdmkNodeRelay::begin(int phase_id)",
         "if (stats_on_) pstats_->g.t_post += MPI_Wtime() - t0;"),
        ("relay flush", "void RbdmkNodeRelay::flush()", "state_ = FLUSHED;"),
        ("relay deliver", "void RbdmkNodeRelay::deliver(", "state_ = DELIVERED;"),
        ("relay finish", "void RbdmkNodeRelay::finish()", "state_ = IDLE;"),
    ),
}
# The functions the step-path entry points call, which therefore inherit the same
# rule. Checked as whole functions, same delimiting discipline.
HELPERS = {
    "rbdmk_noderelay.cpp": (
        ("relay build_trunk", "void RbdmkNodeRelay::build_trunk()",
         "if (stats_on_) pstats_->t.t_pack += MPI_Wtime() - t0;"),
        ("relay build_distribute", "void RbdmkNodeRelay::build_distribute()",
         "if (stats_on_) pstats_->d.t_pack += MPI_Wtime() - t0;"),
        ("relay stage_block", "void RbdmkNodeRelay::stage_block(",
         "if (stats_on_) pstats_->g.t_pack += MPI_Wtime() - t0;"),
        # [Task 4 review, item 6] stage() and build_self_g() are on the step path
        # too and were missing from this list -- an omission is the same hole this
        # gate exists to close, one function along.
        ("relay stage", "void RbdmkNodeRelay::stage(int dst_grank",
         "if (stats_on_) pstats_->g.t_pack += MPI_Wtime() - t0;"),
        ("relay build_self_g", "void RbdmkNodeRelay::build_self_g()",
         "note_recv(RbdmkRelayStage::G, my_urank_, (long long) (8 * self_g_words_));"),
        ("relay parse_d_packet", "void RbdmkNodeRelay::parse_d_packet(",
         "if (sfn) sfn(src, pay, (size_t) nbytes, refs, (int) nrefs);"),
    ),
    # The leaf transport's own node-mode step path [Task 4 review, item 6]: the
    # three functions scatter() calls when tree_scatter node is active. They are
    # as much "the per-step leaf path" as scatter() itself.
    "rbdmk_tree_comm.cpp": (
        ("scatter_node_stage", "void RbdmkLeafTransport::scatter_node_stage()",
         "E.nblocks > 0 ? E.ids.data() : nullptr, E.nblocks);"),
        ("scatter_node_block", "void RbdmkLeafTransport::scatter_node_block(",
         "nd_blk_key_[(size_t) j].push_back(key);"),
        ("scatter_node_section", "void RbdmkLeafTransport::scatter_node_section(",
         "nd_nbytes_[(size_t) j] = h->wire_bytes;"),
        # [tree-comm-opt Task 5] The LATERAL node-mode step path: the three
        # functions lateral() calls when tree_lateral node is active. Same rule and
        # same reason as the scatter three -- and worth stating why lateral() itself
        # is not in FILES above: it has never contained a collective (the stages are
        # pure p2p, which is what makes `tree_ranks owners` gateable at all, D8),
        # and its own grep-gate for that lives in Task 6's scope. What is NEW here
        # is the node path, so that is what this list covers.
        ("lateral_node_stage", "void RbdmkTreeComm<T>::lateral_node_stage(int l)",
         "lat_relay_->stage(p.rank, &h, sizeof(h), refs, nrefs);"),
        ("lateral_node_block", "void RbdmkTreeComm<T>::lateral_node_block(",
         "N.arena[(size_t) b] = reinterpret_cast<const T *>(data);"),
        ("lateral_node_section", "void RbdmkTreeComm<T>::lateral_node_section(",
         "++N.secs_seen;"),
    ),
}


def check(path, specs):
    src = open(path).read()
    rc = 0
    for label, sig, end_sentinel in specs:
        start = src.find(sig)
        if start < 0:
            print("  FAIL: %s not found in %s" % (label, path))
            rc = 1
            continue
        tail = src.find(end_sentinel, start)
        end = src.find("\n}\n", tail) if tail >= 0 else -1
        if tail < 0 or end < 0:
            print("  FAIL: could not delimit %s's body in %s (the end sentinel no longer "
                  "matches -- update it rather than dropping the check)" % (label, path))
            rc = 1
            continue
        body = src[start:end]
        hits = sorted({c for c in BAD if c in body})
        if hits:
            print("  FAIL: %s contains %s -- the per-step path must have no collective"
                  % (label, ", ".join(hits)))
            rc = 1
        else:
            used = sorted(set(re.findall(
                r"MPI_(?:Isend|Irecv|Waitall|Testall|Get_count|Wtime|Abort)", body)))
            print("  ok: %s uses only %s" % (label, ", ".join(used) if used else "no MPI call"))
    return rc


def main(argv):
    paths = argv or ["src/KSPACE/rbdmk_tree_comm.cpp", "src/KSPACE/rbdmk_noderelay.cpp"]
    rc = 0
    for p in paths:
        key = p.split("/")[-1]
        specs = FILES.get(key)
        if specs is None:
            print("  FAIL: %s is not a file this gate knows how to delimit" % p)
            rc = 1
            continue
        rc |= check(p, specs)
        if key in HELPERS:
            rc |= check(p, HELPERS[key])
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
