import unittest
from unittest.mock import patch

from scripts.host_info import host_info


class HostTests(unittest.TestCase):
    @patch("scripts.host_info.platform.system", return_value="Darwin")
    @patch("scripts.host_info.subprocess.check_output")
    def test_mac(self, command, _system):
        command.side_effect = ["Apple M4\n", "8589934592\n"]
        self.assertEqual(host_info(), {"cpu": "Apple M4", "host_ram_kib": 8388608})
        self.assertEqual(
            [call.args[0][-1] for call in command.call_args_list],
            ["machdep.cpu.brand_string", "hw.memsize"],
        )

    @patch("scripts.host_info.platform.system", return_value="Darwin")
    @patch("scripts.host_info.subprocess.check_output", side_effect=OSError)
    @patch("scripts.host_info.platform.machine", return_value="arm64")
    def test_missing_sysctl(self, *_):
        self.assertEqual(host_info(), {"cpu": "arm64", "host_ram_kib": None})

    @patch("scripts.host_info.platform.system", return_value="Linux")
    @patch("scripts.host_info.Path.read_text", side_effect=FileNotFoundError)
    def test_missing_proc(self, *_):
        self.assertIsNone(host_info()["host_ram_kib"])
