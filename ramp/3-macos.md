# tenstorrent on macos

You need a Thunderbolt / USB4 PCIe enclosure. The comma [chestnut](https://comma.ai/shop/chestnut) and this [JMT PCIe 4.0 x4 adapter](https://www.amazon.com/JMT-PCIe4-0x4-Conversion-Compatible-Thunderbolt/dp/B0CNXNGYF9) both work with tenstorrent cards.

The macOS blackhole driver works much like the tinygrad macOS driver. blackhole-py talks to a small server (`TTGPU.app`) over a socket, and the server talks to the driver extension. We use a socket instead of exposing the BARs directly due to Apple's entitlement rules: the app that opens the driver needs an entitlement naming it, and `python3` can't carry one.

The driver is a thin PCI pass-through (BARs, config space, reset, DMA pinning). Everything else is done in python (`tinybh/pci_macos.py`), so it mostly just emulates the ioctls of `tt-kmd`, tenstorrent's out-of-tree kernel driver. A few extra additions for Apple:

- tt-kmd automatically clears your power flags (idling the card) when the fd closes. we have to do this manually, and a crashed process leaves the card powered until the next run.
- special handling for when your mac goes to sleep or you unplug the card: the server drops everything and exits, and you reopen the card.
- every BAR access is a socket round trip, so MMIO is slower than on linux. DMA buffers are shared memory, so those are zero-copy.
- pinned memory works, but only memory the server allocates. on linux, tt-kmd pins any page you hand it and maps it through the IOMMU as one range. on macos the server allocates shared memory, the driver pins it, and macOS hands back a scatter-gather list of pieces; python maps each piece to its own iATU window (the card has 16) so the card still sees one range. so `alloc_host` (the command queues and staging) works, but pinning arbitrary memory (`dev.pinned`, direct copies from numpy arrays) doesn't yet.

You need a $99 developer account (alternatively, disable SIP) to install the driver, and some entitlements that Apple gives you if you ask for them nicely. Later, when this gets upstreamed into tinygrad, this driver will merge into theirs and they will have to request a new entitlement that covers the Tenstorrent vendor id alongside AMD and Nvidia.

Entitlements:

- driver: `com.apple.developer.driverkit`, `com.apple.developer.driverkit.transport.pci`, `com.apple.developer.driverkit.allow-any-userclient-access`
- app: `com.apple.developer.system-extension.install`

Install with `macos/ttgpu-dext/install.sh`; `macos/dext.sh` reinstalls after a change.
