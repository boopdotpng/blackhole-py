# llm hillclimbing / kernel writing for tenstorrent blackhole

## X280 dispatch

Each Blackhole card has one ordered command ring. X280 cluster 0 runs the dispatcher at NoC coordinate `(8, 3)`. All Tensix tiles are available to kernels, including all 140 on a P150 and 120 on a P100. Hardware startup requires cluster 0 and matching firmware images.

### From a Queue to a completed launch

1. `Queue.compile()` encodes one stream per card in recording order. Copies, launches, CPU calls, timestamps and Ethernet transfers share the same 32-byte packet header size. JIT replay patches addresses and scalar arguments in place.
2. The host publishes one descriptor and advances the write pointer. Streams up to 16 KiB go into one of 16 inline slots. For larger streams, X280 reads pinned host memory in 256 KiB windows. It fetches a split packet again from its start. The host checks the read pointer before reusing a slot.
3. Cluster 0 hart 0 looks up each program in an 8 MiB image cache and multicasts code and arguments to the active workers. Two L1 slots let it prepare the next launch while the current kernel runs. It waits for the last active worker in each column to report the current epoch before issuing the next start signal.
4. Copies and CPU calls wait for prior kernels. For example, a sampling call after a logits kernel reads the result on the card and returns a token ID to pinned memory. The other three harts on cluster 0 help with conversion and argmax.
5. After all workers and Ethernet transfers finish, X280 releases the descriptor and writes its sequence number to a pinned completion word. `Card.sync()` waits on that word. Staged host transfers and PCIe peer copies also use explicit waits and signals to protect their shared buffers.

Aligned copies can stripe DRAM pages across X280 clusters. Large aligned bulk transfers can also use an ordinary X280-launched worker kernel. No worker is permanently assigned to copying. Auxiliary harts can sample worker PCs and counters while the program runs.

Ordering keeps the frontend simple. An independent copy on the same card waits behind a running kernel. If profiling shows this matters, the dispatcher could prefetch upcoming pinned commands or overlap transfers proven independent while retaining a single submission ring and ordered completion.

### Build and test

Build the images with Clang and LLVM tools. Rebuild after changing the wire format or switching firmware revisions. The runtime and firmware use ABI version 8.

```sh
make -C fw all verify
python3 -m pytest -q tests/test_runtime.py
flock /tmp/tt-device.lock env TT_TEST_DEVICE=1 python3 -m pytest -q tests/test_runtime.py tests/roofline/test_dram.py tests/roofline/test_noc.py tests/roofline/test_eth.py
```

The first test run exercises encoding, replay and ring limits offline. The hardware run also checks worker completion, PCIe and Ethernet transfers, sampling, and profiling. Peer tests require two visible cards.
