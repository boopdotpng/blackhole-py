"""Offline checks for the standalone monitor. No device access or resets."""
import contextlib, io, os, struct, subprocess, sys, unittest
from pathlib import Path
from unittest.mock import Mock, call, patch
import smi
from tinybh.runtime.card import ARC, NOC_READ, RESET_ASIC, RESET_PCIE_LINK, RESET_POST, TELEMETRY_DATA, TELEMETRY_PTR, Card

class TestSmi(unittest.TestCase):
  @patch("smi.cards", return_value=[])
  @patch("smi.rd", return_value=None)
  @patch.object(Card, "attach")
  def test_clock_limit(self, attach, *_):
    # Doppler can own the ceiling even when idle or running at full clock.
    values = {14:800, 54:92, 63:1350, 65:1 << 16 | 800, 66:8 << 16 | 1350, 69:1}
    card = attach.return_value
    card.telemetry_table = values
    card.telemetry.side_effect = values.__getitem__
    m = smi.Mon(0)
    for clock, request, info, state, limit in (
        (800, 800, 1, "idle", ""), (1350, 1350, 1, "awake", ""),
        (1060, 1350, 0x10008, "awake", "avg power"), (1000, 1350, 0x10004, "awake", "thermal"),
        (1000, 1350, 0x10007, "awake", "GDDR thermal"), (1000, 1350, 0x100ff, "awake", "#255")):
      values.update({14:clock, 65:1 << 16 | request, 69:info})
      s = m.sample()
      self.assertEqual((s["state"], s["throttle"], s["ppm_info"]), (state, limit, info))
      self.assertIn("limit " + (limit or "none"), smi.ANSI.sub("", smi.render_card(m, s, 100)[0]))
    self.assertIn("ppm_info", smi.CSV)

  def test_no_site_packages(self):
    script = Path(__file__).resolve().parents[1] / "smi.py"
    result = subprocess.run([sys.executable, "-S", script, "--help"], capture_output=True, text=True, check=True)
    self.assertIn("--csv", result.stdout)

  @patch("tinybh.runtime.card.FileIOInterface")
  def test_passive_attach(self, device):
    # One tag. Cache its address, but read the current value every time.
    words = {TELEMETRY_PTR:0x100, TELEMETRY_DATA:0x200, 0x100:0, 0x104:1, 0x108:3 << 16 | 54, 0x20c:91}
    def read(request, buf):
      self.assertEqual(request, 0xfa00 | NOC_READ)
      size, flags, x, y, noc, width, addr, _ = struct.unpack("<IIHHBB2xQQ", buf)
      self.assertEqual((size, flags, x, y, noc, width), (32, 0, *ARC, 0, 4))
      struct.pack_into("<Q", buf, 24, words[addr])
    device.return_value.ioctl.side_effect = read
    with patch.dict(os.environ, TT_RESET="1"), contextlib.closing(Card.attach(7)) as card:
      device.assert_called_once_with("/dev/tenstorrent/7", os.O_RDONLY | os.O_CLOEXEC | os.O_APPEND | os.O_NONBLOCK)
      self.assertEqual(card.telemetry(54), 91)
      words.clear()
      words[0x20c] = 105
      self.assertEqual(card.telemetry(54), 105)
      with self.assertRaises(PermissionError): card.read32((1, 2), 0x10)
      with self.assertRaises(PermissionError): card.set_power(False)
      with self.assertRaises(PermissionError): card.reset_device(RESET_ASIC)
    device.return_value.close.assert_called_once()

  @patch("smi.cards", return_value=[])
  @patch("smi.rd", return_value=None)
  @patch.object(Card, "attach")
  def test_sample_reconnect(self, attach, *_):
    values = {54:93, 11:0xfffe8000, 14:1100, 63:1350, 65:800, 66:4 << 16 | 1100, 32:123}
    card = attach.return_value
    card.telemetry_table = values
    card.telemetry.side_effect = values.__getitem__
    m = smi.Mon(3)
    s = m.sample()
    self.assertEqual((s["board_w"], s["asic_c"], s["state"], s["throttle"]), (93, -1.5, "awake", "thermal"))
    values[32] += 1
    self.assertTrue(m.sample()["alive"])
    values[14] = values[54] = 0xffffffff
    self.assertNotIn("board_w", m.sample())
    self.assertIn("invalid ARC telemetry", m.err)
    self.assertFalse(m.hist)
    card.close.assert_called_once()
    m.retry_at = 0
    values[14], values[54] = 1100, 93
    self.assertIsNone(m.sample()["alive"])
    self.assertEqual(attach.call_args_list, [call(3), call(3)])
    card.telemetry.side_effect = OSError("device reset")
    self.assertNotIn("board_w", m.sample())
    m.close()

  @patch.object(Card, "attach")
  def test_busy_prevents_all_resets(self, attach):
    attach.return_value.in_use.side_effect = [False, True]
    with self.assertRaisesRegex(SystemExit, "in use"): smi.reset([0, 1])
    self.assertEqual(attach.call_args_list, [call(0), call(1)])
    attach.return_value.reset_device.assert_not_called()

  @patch("smi.time.sleep")
  @patch("smi.wait_for")
  @patch("smi.telemetry", return_value=dict(board_w=90, eth_live=0))
  @patch.object(Card, "attach")
  def test_reset_order_and_renumbering(self, attach, _, wait, sleep):
    events = Mock()
    def open_card(node, *, allow_reset=False):
      c = Mock()
      c.in_use.return_value = False
      if allow_reset:
        c.reset_device.side_effect = lambda flag: events.reset(node, flag)
        c.set_power.side_effect = lambda on: events.power(node, on)
      return c
    attach.side_effect = open_card
    wait.side_effect = [3, True, True, 1, 0, True, True, 1]
    with contextlib.redirect_stdout(io.StringIO()): smi.reset([0, 1])
    self.assertEqual(events.mock_calls, [call.reset(0, RESET_PCIE_LINK), call.reset(1, RESET_PCIE_LINK),
                                        call.reset(0, RESET_ASIC), call.reset(1, RESET_ASIC),
                                        call.reset(3, RESET_POST), call.power(3, False),
                                        call.reset(0, RESET_POST), call.power(0, False)])
