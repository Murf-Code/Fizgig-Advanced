# Block swap storage accounting

The shared planner reports advisory CPU transfer weight and staging components
for standard exchange families and the synchronous frozen Linear streamer.
Klein has separate double/single groups; Anima and SDXL stream an additional
CPU-master block to cover the live device materialization. Fibo 2's
heterogeneous injection-block layouts can retain multiple staging pools.
MOSS send-only uses the greater component estimates of the ring and classic
fallback. The header estimate never replaces the measured training peak or
claims that a missing/packed/unmapped header has zero cost.

The initialized-transfer log reads actual backing storage without copying
tensors: Krea 2 (including Refined INT4) and MOSS rings, MiniMax INT8/NF4 flat
masters and slots, and MiniMax HQQ tensor triples. CPU masters and staging
are distinct; pinned bytes are a subset, not an additional allocation.
The log is a snapshot, not a phase maximum. Classic staging buffers are
lazy, so at initialization their actual allocation can be zero.

The header model does not yet cover MiniMax packed checkpoint conversion,
original LDM SDXL keys, all unusual model variants, or complete preview
rebuild peaks. Native validation and separate allocator/OS measurement are
necessary before these advisory components can reject Auto candidates.
