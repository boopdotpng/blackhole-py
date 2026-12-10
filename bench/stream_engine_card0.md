# Blackhole stream engine on card 0

Both builds used the same nine timed launches after one warmup, the same profiling stubs, and the same TRISC0 consumer or TRISC2 producer. Each launch moved 12 MiB on one core or 96 MiB on 138 cores, rounded down to whole slots and divided evenly between streams. The single-core CSR measurements cover the stream engine. Chip GB/s includes launch overhead. Bandwidth uses decimal GB.

The full matrix is in [stream_engine_card0.csv](stream_engine_card0.csv). It contains 784 matched configurations. The baseline supported 476. Its 12-ID budget excluded the other 308. The CSV marks those cells `unsupported`.

## Matched measurements at 512 B

Each cell shows before → after. A dash marks a baseline configuration exceeding the transaction-ID budget.

| Direction | Streams | Depth | One core Mslots/s | One core cycles/slot | One core instructions/slot | 138 cores GB/s |
|---|---|---|---|---|---|---|
| read | 1 | 4 | 7.74 → 6.58 | 174.2 → 204.9 | 66.6 → 103.9 | 397.3 → 378.3 |
| read | 2 | 4 | 3.06 → 10.66 | 441.3 → 126.4 | 373.9 → 73.0 | 213.1 → 393.0 |
| read | 3 | 4 | 3.01 → 11.29 | 448.9 → 119.4 | 379.1 → 74.0 | 209.6 → 415.3 |
| read | 4 | 4 | — → 11.40 | — → 118.1 | — → 76.8 | — → 406.4 |
| read | 1 | 8 | 13.43 → 12.13 | 100.3 → 111.1 | 43.9 → 62.3 | 398.9 → 408.2 |
| read | 2 | 8 | — → 16.06 | — → 83.9 | — → 52.0 | — → 401.7 |
| read | 3 | 8 | — → 13.22 | — → 101.9 | — → 59.3 | — → 420.0 |
| read | 4 | 8 | — → 14.00 | — → 96.4 | — → 59.4 | — → 385.7 |
| write | 1 | 4 | 18.06 → 13.10 | 74.6 → 102.8 | 40.9 → 73.9 | 472.4 → 479.2 |
| write | 2 | 4 | 3.11 → 15.39 | 434.2 → 87.5 | 368.6 → 63.4 | 216.8 → 473.6 |
| write | 3 | 4 | 3.07 → 12.76 | 439.6 → 105.6 | 372.7 → 70.8 | 214.0 → 473.4 |
| write | 4 | 4 | — → 14.63 | — → 92.1 | — → 69.1 | — → 479.5 |
| write | 1 | 8 | 22.91 → 17.82 | 58.8 → 75.6 | 34.1 → 54.1 | 451.8 → 477.5 |
| write | 2 | 8 | — → 20.82 | — → 64.7 | — → 46.8 | — → 477.5 |
| write | 3 | 8 | — → 15.79 | — → 85.3 | — → 55.8 | — → 465.0 |
| write | 4 | 8 | — → 17.55 | — → 76.7 | — → 54.8 | — → 450.9 |

## Peak 138-core throughput across depths 2–8

Each entry gives before → after in GB/s. Each build uses its best measured depth for that entry. Use the CSV for a fixed-depth comparison.

| Direction | DRAM bytes per slot | 1 stream | 2 streams | 3 streams | 4 streams |
|---|---|---|---|---|---|
| read | 144 | 129.0 → 132.6 | 61.4 → 136.1 | 59.1 → 143.0 | 56.7 → 134.1 |
| read | 272 | 225.4 → 240.2 | 114.1 → 242.6 | 109.7 → 247.2 | 105.5 → 251.2 |
| read | 512 | 406.0 → 408.2 | 219.3 → 401.7 | 209.6 → 426.0 | 201.3 → 406.4 |
| read | 576 | 417.1 → 426.3 | 235.1 → 416.5 | 225.4 → 420.1 | 216.4 → 413.7 |
| read | 1024 | 490.1 → 490.0 | 422.4 → 489.7 | 409.1 → 489.3 | 394.9 → 484.0 |
| read | 2048 | 491.5 → 492.7 | 450.6 → 492.1 | 479.9 → 491.6 | 392.8 → 489.8 |
| read | 4096 | 496.4 → 494.6 | 473.2 → 493.4 | 460.4 → 483.0 | 440.6 → 458.9 |
| write | 144 | 123.1 → 121.8 | 62.8 → 120.2 | 60.2 → 127.4 | 57.6 → 115.4 |
| write | 272 | 192.4 → 191.0 | 116.9 → 190.7 | 112.0 → 195.5 | 107.1 → 186.1 |
| write | 512 | 490.3 → 479.2 | 223.2 → 486.4 | 214.0 → 485.6 | 204.1 → 479.5 |
| write | 576 | 487.0 → 481.5 | 239.8 → 482.4 | 229.6 → 481.7 | 220.0 → 471.4 |
| write | 1024 | 474.9 → 481.1 | 431.3 → 469.7 | 419.9 → 472.0 | 401.5 → 465.3 |
| write | 2048 | 446.9 → 447.3 | 377.8 → 440.2 | 370.4 → 436.0 | 355.2 → 423.8 |
| write | 4096 | 454.5 → 449.5 | 413.5 → 439.4 | 399.4 → 427.9 | 382.1 → 412.1 |

## Simultaneous multicast

A full 13 × 10 rectangle ran A along rows on BRISC/NoC0, B along columns on NCRISC/NoC1, and C writes on NCRISC. TRISC0 consumed one word of A and B per slot and verified per-core checksums. TRISC2 stamped each C slot and the host checked the entire output. The two input streams and output ran concurrently. The benchmark models matmul traffic without timing a matrix multiply. The device’s 138-worker grid has an incomplete final column, so this measurement used the largest full-width rectangle with ten members per column.

DRAM GB/s counts one read per multicast group plus all C writes. CB GB/s counts A and B on each recipient plus all C writes. The [multicast CSV](stream_engine_multicast_card0.csv) also gives launch times.

| Slab B | Depth | DRAM GB/s | CB GB/s |
|---|---|---|---|
| 512 | 2 | 71.7 → 82.8 | 182.8 → 211.1 |
| 512 | 3 | 92.0 → 107.3 | 234.5 → 273.6 |
| 512 | 4 | 99.9 → 124.1 | 254.6 → 316.4 |
| 512 | 5 | 102.3 → 135.0 | 260.8 → 344.1 |
| 512 | 6 | 102.9 → 137.3 | 262.3 → 349.9 |
| 512 | 7 | — → 141.4 | — → 360.5 |
| 512 | 8 | — → 141.1 | — → 359.7 |
| 2048 | 2 | 227.8 → 247.8 | 580.6 → 631.8 |
| 2048 | 3 | 259.5 → 282.2 | 661.5 → 719.3 |
| 2048 | 4 | 281.3 → 296.0 | 717.1 → 754.4 |
| 2048 | 5 | 285.0 → 306.0 | 726.4 → 780.1 |
| 2048 | 6 | 283.4 → 306.3 | 722.3 → 780.8 |
| 2048 | 7 | — → 310.9 | — → 792.5 |
| 2048 | 8 | — → 312.6 | — → 796.8 |

## Firmware and compatibility

One issuer handles dense rows, fragments, and page-local strided packets. Both engines use data transaction ID 4 and bound aggregate unacknowledged reservations at 16. Multicast payloads and arrival words use ID 2, and credit atomics use ID 3. Each engine accepts six descriptors independently of CB depth. Descriptor seven returns error 2 at its table index. The canonical inline-table packer starts just the failing engine in this case so dependent peers cannot spin on its CBs. A custom stub that obtains its table at runtime still needs a cooperative peer to end a failed dispatch.

Table words, flags, addressing, CB counter locations, and the L1 map retain their existing binary layout. Depths 1–12 are supported, with multicast limited to 8. The old aggregate-depth error 7 is retired.

The worker was linked at 0x200 with 14 columns and eight banks, the repository’s LTO and fixed-register flags, and the linker assertion at 0x4000.

| Build | .text B | .data B | Installed image B including padding | Free region B |
|---|---|---|---|---|
| before | 13412 | 512 | 13952 | 1920 |
| after | 13332 | 512 | 13888 | 1984 |

<details><summary>Full llvm-nm -S --size-sort listings (hexadecimal addresses and sizes)</summary>

Before

~~~text
00000200 00000000 A _start
0000023c 00000000 t brisc_ret
00000210 00000000 T kapi_table
00000248 00000000 t ncrisc_entry
00000254 00000000 t ncrisc_ret
00000260 00000000 t trisc0_entry
00000268 00000000 t trisc1_entry
00000270 00000000 t trisc2_entry
00000280 00000000 t trisc_ret
00003680 00000005 d perf_cmd.ctrls
000008dc 00000010 t wait_zero
000012a8 00000018 T k_put
00003648 0000001c t OUTLINED_FUNCTION_1
00003628 00000020 t OUTLINED_FUNCTION_0
000037c0 00000020 d eth_ret
00001a48 00000020 T memset
00003686 00000030 d dram_ports
0000074c 00000030 T ncrisc_next
000035a8 0000003c t fire
000035e4 00000044 t refresh
000020a4 00000048 t fail
0000077c 00000048 T ncrisc_main
00001158 00000050 T k_atomic
00000e94 00000050 t noc_wait
00000f50 00000060 t noc_atomic_inc
000016c4 00000064 T k_l1_zero
00000ee4 0000006c t noc_atomic_add
000010e8 00000070 T k_dma_wait
000008ec 00000070 T noc_init
000012c0 00000078 t put
00003800 00000080 d eth_hdr
000032ec 00000080 t mcast
0000326c 00000080 t sent
0000348c 00000088 t drain_data
00000850 0000008c T trisc_main
000007c4 0000008c T trisc_next
00003514 00000094 t cmd
0000160c 000000b8 T k_l1_copy
000011a8 00000100 T k_mcast
000036c0 00000100 d mcast_stage
0000336c 00000120 t send_credits
00000468 0000012c t brisc_launch
00000fb0 00000138 T k_dma
00000594 000001b8 T brisc_done
00000cbc 000001d8 t noc_move_dram
0000028c 000001dc T brisc_main
00001338 000002d4 T k_eth_send
00001728 00000320 T k_stream_fill
0000095c 00000360 t noc_move
000025d8 00000458 t linear
000020ec 000004ec t setup
00001a68 0000063c T streams_run
00002a30 0000083c t step_stream
~~~

After

~~~text
00000200 00000000 A _start
0000023c 00000000 t brisc_ret
00000210 00000000 T kapi_table
00000248 00000000 t ncrisc_entry
00000254 00000000 t ncrisc_ret
00000260 00000000 t trisc0_entry
00000268 00000000 t trisc1_entry
00000270 00000000 t trisc2_entry
00000280 00000000 t trisc_ret
00003640 00000005 d perf_cmd.ctrls
000008ec 0000000c t noc_wait_idle
000008dc 00000010 t wait_zero
000012b4 00000018 T k_put
00003524 0000001c t OUTLINED_FUNCTION_0
0000357c 00000020 t OUTLINED_FUNCTION_2
00003780 00000020 d eth_ret
00001a54 00000020 T memset
00003646 00000030 d dram_ports
0000074c 00000030 T ncrisc_next
0000252c 00000034 t fifo_mode
00003540 0000003c t OUTLINED_FUNCTION_1
0000359c 0000003c t OUTLINED_FUNCTION_3
000035d8 0000003c t OUTLINED_FUNCTION_4
00001e5c 00000048 t fail
0000077c 00000048 T ncrisc_main
000033f4 0000004c t step
000024dc 00000050 t idle_commands
00001164 00000050 T k_atomic
00000ea0 00000050 t noc_wait
00002bb8 00000058 t drain_data
00000f5c 00000060 t noc_atomic_inc
000016d0 00000064 T k_l1_zero
00000ef0 0000006c t noc_atomic_add
000010f4 00000070 T k_dma_wait
000008f8 00000070 T noc_init
000012cc 00000078 t put
00003378 0000007c t cmd
000037c0 00000080 d eth_hdr
00000850 0000008c T trisc_main
000007c4 0000008c T trisc_next
000032e0 00000098 t mcast
00001618 000000b8 T k_l1_copy
00003440 000000e4 t seek
00002c10 000000f8 t begin_row
000011b4 00000100 T k_mcast
00003680 00000100 d mcast_stage
00000468 0000012c t brisc_launch
00000fbc 00000138 T k_dma
00002d08 00000138 t send_credits
00003128 000001b8 t arrivals
00000594 000001b8 T brisc_done
00000cc8 000001d8 t noc_move_dram
0000028c 000001dc T brisc_main
00001344 000002d4 T k_eth_send
00002e40 000002e8 t fragment
00001734 00000320 T k_stream_fill
00000968 00000360 t noc_move
00001a74 000003e8 T streams_run
00001ea4 00000638 t setup
00002560 00000658 t pump
~~~

</details>

## Card tests

The combined unittest run passed all 27 cases, including the original 26. The additional case checks page-local positive, negative, and zero strides in FIFO and poll mode. The aggregate-depth assertion in the original error test was replaced by depth-12, six-stream success and seventh-descriptor failure on both engines. The failure case includes a waiting TRISC.

**test_streams** — 13 passed. `test_streams`, `test_gather_scatter`, `test_block_format_faces`, `test_errors`, `test_stale_fifo_fallback`, `test_trisc2_producer`, `test_packed_face_reuse`, `test_mixed_streams`, `test_many_requests_one_slot`, `test_page_local_affine_batches`, `test_noc1_multicast_gather`, `test_random_walks`, `test_multicast`.

**test_card** — 7 passed. `test_add`, `test_plus_one`, `test_chain`, `test_unary`, `test_row_sums`, `test_matmul`, `test_row_maxes`.

**test_lower** — 7 passed. `test_plus_one_cores`, `test_image_sizes`, `test_last_reads`, `test_accumulator`, `test_src0`, `test_rings_balance`, `test_semaphores_balance`.

The seeded stress run passed 256 launches each for seeds 7, 45484 and 91735 (768 additional launches). It checks output bytes for signed four-dimensional walks, mixed directions on either engine, single-bank DRAM, and concurrent row and column multicast.

## Reproduction

Run from the blackhole-py root with exclusive card 0 access. Use the pre-change firmware with the same benchmark and add `--baseline` to mark unsupported configurations.

~~~bash
flock /tmp/tenstorrent-card-0.lock .venv/bin/python -m unittest test.test_streams test.test_card test.test_lower
for seed in 7 45484 91735; do
  flock /tmp/tenstorrent-card-0.lock env STREAM_SEED="$seed" STREAM_STRESS=256 .venv/bin/python -m unittest test.test_streams.TestStreams.test_random_walks
done
for direction in read write; do
  flags=()
  if [[ $direction == write ]]; then flags=(--write); fi
  flock /tmp/tenstorrent-card-0.lock .venv/bin/python -m bench.stream_tiles --mib 96 --reps 9 --profile --streams 1 2 3 4 --sizes 144 272 512 576 1024 2048 4096 "${flags[@]}"
done
flock /tmp/tenstorrent-card-0.lock .venv/bin/python -m bench.stream_tiles --multicast --mib 96 --reps 9 --sizes 512 2048
~~~
