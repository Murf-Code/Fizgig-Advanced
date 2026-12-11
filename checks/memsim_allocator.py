"""CPU-only model of PyTorch CUDA caching-allocator pools.

Adapted from shootthesound/Fizgig checks/memsim.py at 3c3e95c8cc74f5dc900489ebf9b6843356039efe.
Apache-2.0; upstream contributor credit retained. Advanced adaptation: isolate
pure Python allocator from FakeTensor/CUDA runtime for CPU regression tests.
This is a single-stream allocator model, not a complete training VRAM simulator.
"""

import bisect

GB = 1 << 30
MB = 1 << 20

# ---- the caching allocator (c10/cuda/CUDACachingAllocator.cpp) -------------------------------------------------------
# sizes rounded to 512 B; requests up to 1 MB from a small pool of 2 MB segments, larger ones from a large pool (a new
# segment is 20 MB for requests under 10 MB, else the request rounded up to 2 MB); best fit among cached free blocks; a
# block split when the rest is big enough (over 1 MB in the large pool, 512 B in the small one); freed blocks merge with
# free neighbours. Expandable segments (Linux): one segment per pool that grows at its end, in 2 MB pages. One stream.
SMALL, SMALL_BUFFER, LARGE_BUFFER, MIN_LARGE_ALLOC, ROUND_LARGE, PAGE = MB, 2 * MB, 20 * MB, 10 * MB, 2 * MB, 2 * MB


def _round(n):
    return 512 if n < 512 else (n + 511) // 512 * 512


class _Block:
    __slots__ = ("seg", "off", "size", "free", "prev", "next", "mapped")

    def __init__(self, seg, off, size, mapped=True):
        self.seg, self.off, self.size, self.free, self.prev, self.next = seg, off, size, True, None, None
        self.mapped = mapped                   # expandable: False for a hole empty_cache unmapped (free, no memory)


class _Pool:
    """One pool. Expandable (PyTorch's expandable segments): one segment, its blocks a list by address; empty_cache
    unmaps every whole free page anywhere in it (a hole: free address space, no memory); a request no mapped free block
    fits takes the lowest hole whose free run - with the free block just before it - is big enough, mapping the pages it
    needs, else grows the segment at its end (try_allocate_expandable_block / unmap_block in CUDACachingAllocator.cpp).
    Blocks only merge with neighbours in the same state."""

    def __init__(self, small, expandable, room):
        self.small, self.expandable, self.room = small, expandable, room
        self.free = []                         # mapped free blocks, sorted (size, seg, off, id, block)
        self.holes = []                        # expandable: unmapped blocks, sorted (off, id, block)
        self.nseg = 0
        self.tail = None                       # expandable: the segment's last block
        self.end = 0                           # expandable: the segment's used address space (mapped or not)

    @staticmethod
    def _key(b):
        return b.size, b.seg, b.off, id(b)

    def _add_free(self, b):
        bisect.insort(self.free, (*self._key(b), b))

    def _drop_free(self, b):
        i = bisect.bisect_left(self.free, self._key(b), key=lambda e: e[:4])
        assert self.free[i][4] is b
        del self.free[i]

    def _segment(self, size):
        return SMALL_BUFFER if self.small else (LARGE_BUFFER if size < MIN_LARGE_ALLOC else
                                                (size + ROUND_LARGE - 1) // ROUND_LARGE * ROUND_LARGE)

    # ---- expandable: holes ----
    def _hole_key(self, b):
        return b.off, id(b)

    def _add_hole(self, b):
        bisect.insort(self.holes, (*self._hole_key(b), b))

    def _drop_hole(self, b):
        i = bisect.bisect_left(self.holes, self._hole_key(b), key=lambda e: e[:2])
        assert self.holes[i][2] is b
        del self.holes[i]

    def _unlink(self, b):
        if b.prev is not None:
            b.prev.next = b.next
        if b.next is not None:
            b.next.prev = b.prev
        if self.tail is b:
            self.tail = b.prev

    def _split_at(self, b, at):
        """b becomes [b.off, at); -> the new block [at, old end), linked after it, same state."""
        r = _Block(b.seg, at, b.off + b.size - at, b.mapped)
        r.prev, r.next = b, b.next
        if b.next is not None:
            b.next.prev = r
        b.next, b.size = r, at - b.off
        if self.tail is b:
            self.tail = r
        return r

    def _span(self, size):
        """Where a request no mapped free block fits goes: (first block of the run or None for the end, pages to map).
        The lowest hole whose free run (from the free mapped block just before it) holds the request, else the end."""
        def run(c):
            got, need, x = 0, 0, c
            while x is not None and x.free and got < size:
                take = x.size if x.mapped else min(x.size, (size - got + PAGE - 1) // PAGE * PAGE)
                need += 0 if x.mapped else take
                got += take
                x = x.next
            if got < size and x is None:       # the run reaches the segment's end: it grows there
                more = (size - got + PAGE - 1) // PAGE * PAGE
                return got + more, need + more
            return got, need
        for _, _, h in self.holes:
            c = h.prev if h.prev is not None and h.prev.free and h.prev.mapped else h
            got, need = run(c)
            if got >= size:
                return c, need
        t = self.tail
        c = t if t is not None and t.free and t.mapped else None
        return c, run(c)[1] if c is not None else (size + PAGE - 1) // PAGE * PAGE

    def _take_span(self, c, size):
        """The run from c (None: the end) as one mapped block of at least size. -> (block, newly mapped bytes)"""
        grown = 0
        if c is None:
            t = self.tail
            c = _Block(0, self.end, 0)
            c.prev, self.tail = t, c
            if t is not None:
                t.next = c
        elif c.mapped:
            self._drop_free(c)
        else:
            self._drop_hole(c)
            m = min(c.size, (size + PAGE - 1) // PAGE * PAGE)
            grown += m
            if m < c.size:
                self._add_hole(self._split_at(c, c.off + m))
            c.mapped = True
        while c.size < size:
            x = c.next
            if x is None:                      # the end: grow the segment
                more = (size - c.size + PAGE - 1) // PAGE * PAGE
                c.size += more
                self.end += more
                grown += more
                break
            if x.mapped:
                self._drop_free(x)
                take = x.size
            else:
                self._drop_hole(x)
                take = min(x.size, (size - c.size + PAGE - 1) // PAGE * PAGE)
                grown += take
                if take < x.size:
                    self._add_hole(self._split_at(x, x.off + take))
            c.size += x.size if x.mapped else take
            self._unlink(x)
        x = c.next                             # a free mapped block after it joins (map_block's merge)
        if x is not None and x.free and x.mapped:
            self._drop_free(x)
            c.size += x.size
            self._unlink(x)
        return c, grown

    def alloc(self, size):
        """-> (block, newly reserved bytes)"""
        i = bisect.bisect_left(self.free, (size,), key=lambda e: e[:1])
        if i >= len(self.free):                # nothing cached fits: the card must give more (or the cache back)
            self.room(self._span(size)[1] if self.expandable else self._segment(size))
            i = bisect.bisect_left(self.free, (size,), key=lambda e: e[:1])
        grown = 0
        if i < len(self.free):
            b = self.free[i][4]
            self._drop_free(b)
        elif self.expandable:
            b, grown = self._take_span(self._span(size)[0], size)
        else:
            self.nseg += 1
            b = _Block(self.nseg, 0, self._segment(size))
            grown = b.size
        rest = b.size - size
        if rest >= 512 if self.small else rest > SMALL:
            r = _Block(b.seg, b.off + size, rest)
            r.prev, r.next = b, b.next
            if b.next is not None:
                b.next.prev = r
            b.next, b.size = r, size
            if self.expandable and self.tail is b:
                self.tail = r
            self._add_free(r)
        b.free = False
        return b, grown

    def empty_cache(self):
        """torch.cuda.empty_cache: whole free segments go back (expandable: every whole free page, wherever it is - each
        becomes a hole). -> bytes"""
        back = 0
        if self.expandable:
            for e in list(self.free):
                b = e[4]
                lo, hi = (b.off + PAGE - 1) // PAGE * PAGE, (b.off + b.size) // PAGE * PAGE
                if hi <= lo:
                    continue
                self._drop_free(b)
                back += hi - lo
                if hi < b.off + b.size:        # the part page after the hole stays mapped and free
                    self._add_free(self._split_at(b, hi))
                if lo > b.off:                 # and the one before it
                    head, b = b, self._split_at(b, lo)
                    self._add_free(head)
                b.mapped = False
                for nb in (b.prev, b.next):    # holes side by side are one hole
                    if nb is not None and nb.free and not nb.mapped:
                        self._drop_hole(nb)
                        if nb is b.prev:
                            nb.size += b.size
                            self._unlink(b)
                            b = nb
                        else:
                            b.size += nb.size
                            self._unlink(nb)
                self._add_hole(b)
            t = self.tail
            if t is not None and not t.mapped:     # a hole at the end: the segment ends before it
                self._drop_hole(t)
                self.end = t.off
                self._unlink(t)
            return back
        for e in [e for e in self.free if e[4].prev is None and e[4].next is None]:
            self._drop_free(e[4])
            back += e[4].size
        return back

    def release(self, b):
        b.free = True
        for nb in (b.prev, b.next):
            if nb is not None and nb.free and nb.mapped:
                self._drop_free(nb)
                if nb is b.prev:               # merge into the lower block
                    nb.size += b.size
                    nb.next = b.next
                    if b.next is not None:
                        b.next.prev = nb
                    if self.tail is b:
                        self.tail = nb
                    b = nb
                else:
                    b.size += nb.size
                    b.next = nb.next
                    if nb.next is not None:
                        nb.next.prev = b
                    if self.tail is nb:
                        self.tail = b
        self._add_free(b)


class SimulatedOOM(MemoryError):
    """The modeled card cannot satisfy an allocation after returning its cache."""


class SimulatedCard:
    """Capacity-limited single-stream storage simulation without Torch.

    Explicit storage keys represent independent allocations, not tensor views.
    A caller must release the backing storage only when its final view dies.
    Account both allocator-rounded live bytes and reserved segment bytes.
    No actual host or device tensors are allocated by this meter.
    """

    def __init__(self, capacity_bytes=None, *, expandable=False):
        if capacity_bytes is not None and (type(capacity_bytes) is not int or capacity_bytes < 0):
            raise ValueError("invalid simulated card capacity")
        self.capacity_bytes = capacity_bytes
        self.allocated = self.reserved = self.peak_allocated = self.peak_reserved = 0
        self.total_peak_allocated = self.total_peak_reserved = self.ooms = 0
        self._live = {}
        self._pools = {small: _Pool(small, expandable, self._require_room)
                       for small in (True, False)}

    def _require_room(self, amount):
        # Do not trim inside _Pool.alloc: expandable allocation can need
        # more newly mapped pages after trimming invalidates its old span.
        if self.capacity_bytes is not None and self.reserved + amount > self.capacity_bytes:
            raise SimulatedOOM("simulated allocator capacity exhausted")

    def allocate(self, key, nbytes):
        if key in self._live:
            raise ValueError("simulated storage key already live")
        if type(nbytes) is not int or nbytes < 0:
            raise ValueError("invalid simulated allocation size")
        if not nbytes:
            self._live[key] = (None, 0, None)
            return
        size = _round(nbytes)
        pool = self._pools[size <= SMALL]
        try:
            block, grown = pool.alloc(size)
        except SimulatedOOM:
            self.empty_cache()
            try:
                block, grown = pool.alloc(size)
            except SimulatedOOM:
                self.ooms += 1
                raise
        self._live[key] = (pool, size, block)
        self.allocated += size
        self.reserved += grown
        self.peak_allocated = max(self.peak_allocated, self.allocated)
        self.peak_reserved = max(self.peak_reserved, self.reserved)
        self.total_peak_allocated = max(self.total_peak_allocated, self.allocated)
        self.total_peak_reserved = max(self.total_peak_reserved, self.reserved)

    def release(self, key):
        pool, size, block = self._live.pop(key)
        if pool is not None:
            pool.release(block)
        self.allocated -= size

    def empty_cache(self):
        self.reserved -= sum(pool.empty_cache() for pool in self._pools.values())

    def reset_peaks(self):
        self.peak_allocated, self.peak_reserved = self.allocated, self.reserved

    def snapshot(self):
        return dict(allocated=self.allocated, reserved=self.reserved,
                    peak_allocated=self.peak_allocated, peak_reserved=self.peak_reserved,
                    total_peak_allocated=self.total_peak_allocated,
                    total_peak_reserved=self.total_peak_reserved, ooms=self.ooms)
