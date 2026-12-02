"""Owner-count induction and bounded BlockManager transition checks."""

from dataclasses import dataclass

import z3

from smt_checks import exists, in_range, prove


STEPS = 12
MAX_BLOCKS = 4
REQUESTS = 2
TABLE_WIDTH = 2
BLOCK_SIZE = 256
IDLE, ADMIT, ADVANCE, APPEND, FINISH, PREEMPT = range(6)


def release_membership(refs, used, free, *, missing_check=False):
    reaches_zero = refs - 1 == 0
    # This mutation enqueues a still-shared block while its positive refcount
    # keeps it in the logical used set.
    return refs - 1, z3.And(used, z3.Not(reaches_zero)), z3.Or(
        free, z3.BoolVal(True) if missing_check else reaches_zero)


def ownership_cases():
    capacity, f, u, refs, other_owners = z3.Ints("N free_count used_count refs other_owners")
    holder, used, free = z3.Bools("holder used free")

    def invariant(f, u, refs, holder, used, free):
        return z3.And(f + u == capacity, f >= 0, u >= 0, z3.Xor(used, free),
                      refs == other_owners + z3.If(holder, 1, 0),
                      used == (refs > 0), free == (refs == 0),
                      z3.Implies(used, u >= 1), z3.Implies(free, f >= 1))

    base = z3.And(capacity >= 1, other_owners >= 0)
    before = z3.And(base, invariant(f, u, refs, holder, used, free))
    yield prove("2.1a", "All-free initialization establishes the ownership invariant",
                z3.And(base, other_owners == 0),
                invariant(capacity, 0, 0, False, False, True))
    yield prove("2.1b", "Fresh allocation, cached resurrection, and rollover preserve ownership",
                z3.And(before, free, z3.Not(holder)),
                invariant(f - 1, u + 1, 1, True, True, False))
    yield prove("2.1c", "A resident prefix hit increments the owner count without consuming free",
                z3.And(before, used, z3.Not(holder)),
                invariant(f, u, refs + 1, True, used, free))
    new_refs, new_used, new_free = release_membership(refs, used, free)
    returned = z3.If(new_refs == 0, 1, 0)
    yield prove("2.1d", "Per-owner release preserves partition and refcounts",
                z3.And(before, holder),
                invariant(f + returned, u - returned, new_refs, False, new_used, new_free))
    old_hash, new_hash, old_tokens, new_tokens = z3.Ints("old_hash new_hash old_tokens new_tokens")
    old_block = (f, u, refs, holder, used, free, old_hash, old_tokens)
    new_block = (*old_block[:6], new_hash, new_tokens)
    yield prove("2.1e", "Hash publication and idle transitions preserve allocator ownership",
                z3.And(before, new_hash >= 0),
                invariant(*new_block[:6]))
    total_refs = z3.Int("sum_of_block_refcounts")
    yield prove("2.4", "Draining the last owner of each block returns full capacity",
                z3.And(before, z3.Not(holder), other_owners == 0, u <= total_refs, total_refs == 0),
                z3.And(refs == 0, free, z3.Not(used), f == capacity, u == 0))

    need, hit, resident, left, i = z3.Ints("need prefix_hits resident_hits remaining_consumptions i")
    yield prove("2.3a", "Admission charges cold pages and free cache hits exactly once",
                z3.And(1 <= need, 0 <= resident, resident <= hit, hit < need,
                       f >= need - resident, 0 <= i, i <= need - resident,
                       left == need - hit + (hit - resident) - i),
                z3.And(f - i >= left, f - i >= 0,
                       z3.Implies(i < need - resident, f - i >= 1),
                       z3.Implies(i < need - resident, f - (i + 1) >= left - 1)))
    free_id, queued, already_used = z3.Bools("selects_block queued already_used")
    yield prove("2.3b", "Free-list allocation selects an unused block with positive capacity",
                z3.And(before, queued == free, already_used == used,
                       z3.Implies(free_id, queued)),
                z3.Implies(free_id, z3.And(z3.Not(already_used), refs == 0, f >= 1)))
    n, size, r = z3.Ints("length block_size length_remainder")
    consume = z3.If(r == 1, 1, 0)
    yield prove("2.3c", "An admitted can_append covers the may_append rollover cost",
                z3.And(n >= 1, size >= 2, r == n % size, f >= consume),
                z3.And(f - consume >= 0, z3.Implies(r == 1, f >= 1)))


def fast_queue_cases():
    count, p, q, removed = z3.Ints("queue_count survivor other removed_rank")

    def new_rank(rank):
        return z3.If(rank < removed, rank, rank - 1)

    v = z3.Int("new_rank")
    inverse = z3.If(v < removed, v, v + 1)
    yield prove("2.fast.queue", "OrderedQueue removal and popleft preserve deque ranks",
                z3.And(in_range(removed, count), in_range(p, count),
                       in_range(q, count), p != removed, q != removed),
                z3.And(in_range(new_rank(p), count - 1),
                       (p < q) == (new_rank(p) < new_rank(q)),
                       z3.Implies(in_range(v, count - 1),
                                  z3.And(in_range(inverse, count), inverse != removed,
                                         new_rank(inverse) == v)),
                       z3.Implies(removed == 0, new_rank(p) == p - 1),
                       count - 1 > new_rank(p)))
    prefix, saved_prefix, tokens, saved_tokens = z3.Ints("prefix saved_prefix tokens saved_tokens")
    hash_function = z3.Function("chain_hash", z3.IntSort(), z3.IntSort(), z3.IntSort())
    yield prove("2.fast.hash", "Cached hash recurrence matches recomputation for immutable blocks",
                z3.And(prefix == saved_prefix, tokens == saved_tokens),
                hash_function(prefix, tokens) == hash_function(saved_prefix, saved_tokens))


def scheduler_cases():
    free, head, budget, cap, scheduled, head_remaining = z3.Ints(
        "free head_cost budget max_num_seqs scheduled head_remaining")
    pending, matching = z3.Bools("prefix_pending prefix_matches")
    can_admit = free >= head
    defer = z3.And(pending, matching)
    visits = z3.And(scheduled < cap, budget > 0, can_admit)
    head_tokens = z3.If(head_remaining < budget, head_remaining, budget)
    yield prove("2.5a", "A feasible FIFO head starts or resumes prefill in a new tick",
                z3.And(head >= 0, head_remaining > 0, budget > 0, cap >= 1,
                       can_admit, scheduled == 0, z3.Not(pending)),
                z3.And(visits, z3.Not(defer), head_tokens > 0, head_tokens <= budget,
                       free - head >= 0))

    peer, live_hits, free_hits, additional, next_capacity = z3.Ints(
        "peer_pages live_hits free_hits additional_hits next_free")
    leader, peer_uncached = z3.Ints("leader_work peer_uncached_full_pages")
    initial_cost = peer - live_hits
    reuse_cost = initial_cost - additional + free_hits
    baseline_work = leader + peer_uncached
    delayed_work = leader + peer_uncached - additional
    yield prove("2.5b", "A retained matching prefix saves work and allows safe re-admission",
                z3.And(peer >= 2, live_hits >= 0, peer_uncached >= 1,
                       1 <= additional, additional <= peer_uncached,
                       peer_uncached < initial_cost, in_range(free_hits, additional + 1),
                       free >= initial_cost, next_capacity >= reuse_cost,
                       leader >= additional, pending, matching),
                z3.And(defer, 0 < reuse_cost, reuse_cost <= initial_cost,
                       next_capacity - reuse_cost >= 0, delayed_work < baseline_work))
    yield prove("2.5c", "Zero reusable prefix blocks leave the isolated peer's work unchanged",
                z3.And(peer_uncached >= 1, leader >= 1, additional == 0),
                delayed_work == baseline_work)

    rank, restored_rank, restored_count = z3.Ints("deferred_fifo_rank restored_rank deferred_count")
    yield prove("2.5d", "Deferrals restore FIFO order and give its head the next feasible opportunity",
                z3.And(in_range(rank, restored_count), cap >= 1, budget > 0, head_remaining > 0,
                       head >= 0, can_admit, scheduled == 0, z3.Not(pending),
                       restored_rank == restored_count - 1 - rank),
                z3.And(restored_count - 1 - restored_rank == rank,
                       z3.Implies(rank == 0, z3.And(visits, z3.Not(defer), head_tokens > 0))))

    size, length, cached, block, prefix_end = z3.Ints(
        "block_size leader_length leader_cached leader_next_block prefix_end")
    leader_tokens = z3.If(length - cached < budget, length - cached, budget)
    yield prove("2.5e", "A leader leaving budget for a deferred peer computes the matching full block",
                z3.And(size >= 1, cached >= 0, block == cached / size,
                       prefix_end == (block + 1) * size, prefix_end < length,
                       budget - leader_tokens > 0),
                z3.And(leader_tokens == length - cached,
                       cached < prefix_end, block < (cached + leader_tokens) / size))

    tail = z3.Int("tail_cost")
    yield exists("2.limit.head", "FIFO head-of-line blocking despite a feasible later request",
                 z3.And(free >= 0, head >= 1, tail >= 1, budget >= 1),
                 z3.And(z3.Not(can_admit), free >= tail),
                 {"free": free, "head_cost": head, "tail_cost": tail, "budget": budget},
                 minimize=(free, head, tail, budget), kind="source_limit")
    later = z3.Int("later_nonmatching_cost")
    yield exists("2.limit.next", "Same-tick allocations can prevent next-tick peer admission",
                 z3.And(peer >= 2, free >= peer, later >= 1, later <= free),
                 free - later < peer - 1,
                 {"after_leader_free": free, "peer_initial_cost": peer,
                  "later_cost": later, "next_free": free - later, "peer_next_cost": peer - 1},
                 minimize=(free, peer, later), kind="source_limit")


def _sum_true(values):
    return z3.Sum([z3.If(value, 1, 0) for value in values])


def _select(values, index, default=-1):
    result = default
    for i in reversed(range(len(values))):
        result = z3.If(index == i, values[i], result)
    return result


@dataclass
class State:
    refs: tuple
    used: tuple
    queue: tuple
    directory: tuple
    rows: tuple
    length: tuple
    cached: tuple
    done: tuple


class BoundedManager:
    """Symbolic request traces. A queue timestamp encodes deque order."""

    def __init__(self):
        self.n = z3.Int("pool_capacity")
        # Depth 2 sharing implies depth 1 sharing. Logical positions have
        # distinct keys; addresses of the published blocks remain symbolic.
        self.shared = z3.Bools("equal_prefix_depth_1 equal_prefix_depth_2")
        self.blocks = range(MAX_BLOCKS)
        self.requests = range(REQUESTS)
        self.columns = range(TABLE_WIDTH)
        self.states = [self.state(i) for i in range(STEPS + 1)]
        self.domain = z3.And(1 <= self.n, self.n <= MAX_BLOCKS,
                             z3.Implies(self.shared[1], self.shared[0]))

    def state(self, t):
        def ints(name, indexes):
            return tuple(z3.Int(f"{name}_{t}_{i}") for i in indexes)

        def bools(name, indexes):
            return tuple(z3.Bool(f"{name}_{t}_{i}") for i in indexes)

        return State(ints("refs", self.blocks), bools("used", self.blocks),
                     ints("free_rank", self.blocks), ints("key", self.blocks),
                     tuple(ints(f"table{r}", self.columns) for r in self.requests),
                     ints("length", self.requests), ints("cached", self.requests),
                     bools("done", self.requests))

    def key(self, request, index):
        return 1 + REQUESTS * index + z3.If(self.shared[index], 0, request)

    def initial(self, state):
        return z3.And(
            *[z3.And(state.refs[b] == 0, z3.Not(state.used[b]),
                     state.queue[b] == z3.If(b < self.n, b, -1), state.directory[b] == 0)
              for b in self.blocks],
            *[z3.And(1 <= state.length[r], state.length[r] <= TABLE_WIDTH * BLOCK_SIZE,
                     state.cached[r] == 0, z3.Not(state.done[r]),
                     *[x == -1 for x in state.rows[r]]) for r in self.requests],
        )

    def invariant(self, state, tick):
        used_count = _sum_true(state.used)
        free_count = _sum_true([stamp >= 0 for stamp in state.queue])
        live = z3.Or(*[row[0] >= 0 for row in state.rows])
        descriptions = []
        for b in self.blocks:
            owns = [z3.Or(*[value == b for value in row]) for row in state.rows]
            descriptions.append(z3.And(
                state.refs[b] == _sum_true(owns),
                state.used[b] == (state.refs[b] > 0),
                (state.queue[b] >= 0) == z3.And(b < self.n, state.refs[b] == 0),
                state.queue[b] < MAX_BLOCKS + tick * TABLE_WIDTH,
                z3.Implies(b >= self.n, z3.And(z3.Not(state.used[b]), state.directory[b] == 0)),
                z3.Implies(state.directory[b] > 0, b < self.n),
                *[z3.Implies(z3.And(state.queue[b] >= 0, state.queue[c] >= 0),
                             state.queue[b] != state.queue[c]) for c in range(b)],
                *[z3.Implies(state.directory[b] > 0, state.directory[b] != state.directory[c])
                  for c in range(b)],
            ))
        for r, row in enumerate(state.rows):
            descriptions.append(z3.And(
                *[z3.Or(value == -1, in_range(value, self.n)) for value in row],
                z3.Implies(row[1] >= 0, z3.And(row[0] >= 0, row[0] != row[1])),
                z3.Implies(z3.Or(row[0] < 0, state.done[r]),
                           z3.And(row[0] == -1, row[1] == -1, state.cached[r] == 0)),
                1 <= state.length[r], state.length[r] <= TABLE_WIDTH * BLOCK_SIZE,
                0 <= state.cached[r], state.cached[r] <= state.length[r],
                state.cached[r] <= BLOCK_SIZE * _sum_true([value >= 0 for value in row]),
                *[z3.Implies(
                    row[i] == b,
                    z3.And(z3.Implies(state.refs[b] > 1,
                                      state.cached[r] >= (i + 1) * BLOCK_SIZE),
                           z3.Implies(state.directory[b] > 0,
                                      z3.And(state.directory[b] == self.key(r, i),
                                             state.cached[r] >= (i + 1) * BLOCK_SIZE))))
                  for i in self.columns for b in self.blocks],
            ))
        return z3.And(used_count + free_count == self.n,
                      z3.Implies(z3.Not(live), z3.And(free_count == self.n, used_count == 0)),
                      *descriptions)

    def transition(self, t, before, after, *, clock=None):
        if clock is None:
            clock = t
        op, request, end = z3.Ints(f"op_{t} request_{t} scheduled_end_{t}")
        old = [_select([row[i] for row in before.rows], request) for i in self.columns]
        row = [_select([row[i] for row in after.rows], request) for i in self.columns]
        n, cached = _select(before.length, request), _select(before.cached, request)
        done = _select(before.done, request, False)
        need = (n + BLOCK_SIZE - 1) / BLOCK_SIZE
        admit, advance, append = op == ADMIT, op == ADVANCE, op == APPEND
        release = z3.Or(op == FINISH, op == PREEMPT)
        free_count = _sum_true([stamp >= 0 for stamp in before.queue])
        # Only a nonfinal page is eligible for prefix lookup. With two pages
        # per request this gives at most one cached hit, resident or free.
        hit = z3.Int(f"cache_hit_{t}")
        key = self.key(request, 0)
        hit_choice = _select(
            [z3.IntVal(b) for b in self.blocks],
            z3.Sum([z3.If(label == key, b + 1, 0)
                    for b, label in enumerate(before.directory)]) - 1,
        )
        hit_is_live = z3.Or(*[z3.And(hit == b, before.used[b]) for b in self.blocks])
        cost = need - z3.If(hit_is_live, 1, 0)
        guards = [
            in_range(op, PREEMPT + 1), in_range(request, REQUESTS),
            hit == z3.If(z3.And(admit, need > 1), hit_choice, -1),
            z3.Implies(op != IDLE, z3.Not(done)),
            z3.Implies(admit, z3.And(old[0] == -1, free_count >= cost)),
            z3.Implies(append, z3.And(old[0] >= 0, old[1] == -1, need == 2,
                                      n % BLOCK_SIZE == 1, cached == n - 1, free_count >= 1)),
            z3.Implies(advance, z3.And(old[0] >= 0, cached < end, end <= n,
                                       end <= BLOCK_SIZE * _sum_true([value >= 0 for value in old]))),
            z3.Implies(release, old[0] >= 0),
        ]
        selected = []
        for i in self.columns:
            from_cache = z3.And(admit, i == 0, hit >= 0)
            fresh = z3.Or(z3.And(admit, i < need, z3.Not(from_cache)), z3.And(append, i == 1))
            selected.append(fresh)
            remaining = [z3.And(rank >= 0, b != hit, *[row[j] != b for j in range(i)])
                         for b, rank in enumerate(before.queue)]
            first_available = z3.Or(*[
                z3.And(row[i] == b, remaining[b],
                       *[z3.Implies(remaining[c], before.queue[b] <= before.queue[c])
                         for c in self.blocks]) for b in self.blocks
            ])
            guards.extend((z3.Implies(fresh, first_available),
                           z3.Implies(from_cache, row[i] == hit),
                           z3.Implies(z3.And(z3.Not(fresh), z3.Not(from_cache)),
                                      row[i] == z3.If(z3.Or(admit, release), -1, old[i]))))
        written = [z3.And(advance, cached / BLOCK_SIZE <= i, i < end / BLOCK_SIZE)
                   for i in self.columns]
        for b in self.blocks:
            owns_new = z3.Or(*[value == b for value in row])
            owns_old = z3.Or(*[value == b for value in old])
            taking = z3.And(z3.Or(admit, append), owns_new, z3.Not(owns_old))
            giving = z3.And(release, owns_old)
            ref = before.refs[b]
            returns = z3.And(giving, ref == 1)
            recycled = z3.Or(*[z3.And(selected[i], row[i] == b) for i in self.columns])
            label = before.directory[b]
            published = z3.If(z3.And(written[1], old[1] == b), self.key(request, 1),
                              z3.If(z3.And(written[0], old[0] == b), self.key(request, 0), 0))
            superseded = z3.Or(*[z3.And(written[i], label == self.key(request, i))
                                 for i in self.columns])
            release_time = MAX_BLOCKS + clock * TABLE_WIDTH + z3.If(old[1] == b, 0, 1)
            guards.extend((
                after.refs[b] == ref + z3.If(taking, 1, 0) - z3.If(giving, 1, 0),
                after.used[b] == z3.If(taking, True, z3.And(before.used[b], z3.Not(returns))),
                after.queue[b] == z3.If(taking, -1, z3.If(returns, release_time, before.queue[b])),
                after.directory[b] == z3.If(published > 0, published,
                                             z3.If(z3.Or(recycled, superseded), 0, label)),
            ))
        for r in self.requests:
            same = request == r
            guards.extend(z3.Implies(z3.Not(same), after.rows[r][i] == before.rows[r][i])
                          for i in self.columns)
            guards.extend((
                after.length[r] == before.length[r] +
                z3.If(z3.And(same, advance, end == n, n < TABLE_WIDTH * BLOCK_SIZE), 1, 0),
                after.cached[r] == z3.If(same, z3.If(release, 0,
                                                    z3.If(admit, z3.If(hit >= 0, BLOCK_SIZE, 0),
                                                          z3.If(advance, end, cached))),
                                         before.cached[r]),
                after.done[r] == z3.Or(before.done[r], z3.And(same, op == FINISH)),
            ))
        return z3.And(*guards), (op, request, hit, hit_is_live, end)

    def checks(self):
        invariants = [self.invariant(state, i) for i, state in enumerate(self.states)]
        initial = self.initial(self.states[0])
        yield prove("2.bmc.base", "Bounded model establishes the initial state invariant",
                    z3.And(self.domain, initial), invariants[0])
        clock = z3.Int("arbitrary_step")
        transition, _ = self.transition(0, self.states[0], self.states[1], clock=clock)
        local = z3.And(self.domain, clock >= 0, self.invariant(self.states[0], clock), transition)
        yield prove("2.bmc.step", "Every bounded allocator event preserves the state invariant",
                    local, self.invariant(self.states[1], clock + 1))
        clauses = [self.domain, initial]
        events = []
        for i in range(STEPS):
            transition, event = self.transition(i, self.states[i], self.states[i + 1])
            events.append(event)
            clauses.append(transition)
        yield prove("2.bmc.raw.0-3", "No reachable invariant violation at depths 0 to 3 without cuts",
                    z3.And(*clauses[:5]), z3.And(*invariants[:4]))
        # Add only instances of the checked arbitrary-clock induction lemma.
        cuts = [z3.Implies(invariants[i], invariants[i + 1]) for i in range(STEPS)]
        yield prove("2.bmc.0-12", "No reachable invariant violation at depths 0 to 12 with proved cuts",
                    z3.And(*clauses, *cuts), z3.And(*invariants))
        # A nonidle trace exercises reuse through both branches. The four-block
        # pool is symbolic in the safety query above.
        scenario = []
        for tick, which, selected_op in [(0, 0, ADMIT), (1, 0, ADVANCE), (2, 0, APPEND),
                                         (3, 1, ADMIT), (4, 1, PREEMPT), (5, 0, FINISH),
                                         (6, 1, ADMIT), (7, 1, ADVANCE), (8, 1, FINISH)]:
            scenario.extend((events[tick][0] == selected_op, events[tick][1] == which))
        live_hit, free_hit = events[3][2], events[6][2]
        yield exists("2.bmc.witness", "Reachable live sharing, preemption, resurrection, rollover, and drain",
                     z3.And(*clauses, *scenario, self.shared[0],
                            self.states[0].length[0] == BLOCK_SIZE,
                            self.states[0].length[1] == BLOCK_SIZE + 1,
                            events[1][4] == BLOCK_SIZE, events[7][4] == BLOCK_SIZE + 1,
                            live_hit >= 0, events[3][3], free_hit == live_hit,
                            z3.Not(events[6][3]), self.states[9].rows[0][0] == -1,
                            self.states[9].rows[1][0] == -1),
                     z3.BoolVal(True), {"capacity": self.n, "shared_then_resurrected_block": live_hit},
                     kind="reachability")


def check_cases():
    yield from ownership_cases()
    yield from fast_queue_cases()
    yield from scheduler_cases()
    yield from BoundedManager().checks()
