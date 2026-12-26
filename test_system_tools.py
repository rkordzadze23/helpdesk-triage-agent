"""Offline tests for the three system tools (no Ollama needed). Run: python -m unittest -v"""
import socket
import unittest
from unittest import mock

import system_tools
from tools import execute_tool

needs_psutil = unittest.skipUnless(system_tools.psutil_available(), "psutil is not installed")


@needs_psutil
class SystemStatusTests(unittest.TestCase):
    def test_returns_sane_values(self):
        r = execute_tool("get_system_status", {})
        self.assertEqual(r["status"], "ok")
        self.assertTrue(0 <= r["cpu_percent"] <= 100)
        self.assertTrue(0 <= r["ram_used_percent"] <= 100)
        self.assertTrue(0 <= r["disk_used_percent"] <= 100)
        self.assertGreater(r["ram_total_gb"], 0)

    def test_extra_arguments_are_ignored(self):
        self.assertEqual(execute_tool("get_system_status", {"query": "ram"})["status"], "ok")

    def test_measuring_failure_becomes_error_dict(self):
        with mock.patch.object(system_tools.psutil, "virtual_memory", side_effect=OSError("boom")):
            r = execute_tool("get_system_status", {})
        self.assertEqual(r["status"], "error")
        self.assertIn("boom", r["message"])

    def test_missing_psutil_is_reported_not_raised(self):
        with mock.patch.object(system_tools, "psutil", None):
            self.assertEqual(execute_tool("get_system_status", {})["status"], "error")
            self.assertEqual(execute_tool("list_top_processes", {})["status"], "error")


@needs_psutil
class ProcessTests(unittest.TestCase):
    def test_default_call(self):
        r = execute_tool("list_top_processes", {})
        self.assertEqual(r["status"], "ok")
        self.assertLessEqual(len(r["processes"]), 5)
        self.assertEqual(r["sort_by"], "memory")

    def test_sorted_by_memory_descending(self):
        mem = [p["memory_mb"] for p in execute_tool("list_top_processes", {"limit": 10})["processes"]]
        self.assertEqual(mem, sorted(mem, reverse=True))

    def test_cpu_sort_and_limit(self):
        r = execute_tool("list_top_processes", {"sort_by": "CPU", "limit": "2"})
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["sort_by"], "cpu")
        self.assertLessEqual(len(r["processes"]), 2)

    def test_limit_is_clamped(self):
        r = execute_tool("list_top_processes", {"limit": 500})
        self.assertLessEqual(len(r["processes"]), system_tools.HARD_MAX_PROCESSES)

    def test_wrong_sort_by_returns_helpful_error(self):
        r = execute_tool("list_top_processes", {"sort_by": "disk"})
        self.assertEqual(r["status"], "error")
        self.assertIn("memory, cpu", r["message"])

    def test_wrong_limit_type(self):
        self.assertEqual(execute_tool("list_top_processes", {"limit": "many"})["status"], "error")
        self.assertEqual(execute_tool("list_top_processes", {"limit": True})["status"], "error")

    def test_no_readable_processes(self):
        with mock.patch.object(system_tools.psutil, "process_iter", return_value=iter([])):
            self.assertEqual(execute_tool("list_top_processes", {})["status"], "no_results")


class NetworkTests(unittest.TestCase):
    ADDRINFO = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

    def run_check(self, connect=None, dns=None, **args):
        connect = connect or mock.MagicMock()
        with mock.patch.object(system_tools.socket, "create_connection", connect), \
             mock.patch.object(system_tools.socket, "getaddrinfo", dns or mock.MagicMock(return_value=self.ADDRINFO)):
            return execute_tool("check_network", args)

    def test_everything_works(self):
        r = self.run_check()
        self.assertEqual(r["status"], "ok")
        self.assertTrue(r["internet_by_ip"]["reachable"])
        self.assertTrue(r["dns"]["ok"])
        self.assertTrue(r["website"]["reachable"])

    def test_dns_failure_but_ip_works(self):
        r = self.run_check(dns=mock.MagicMock(side_effect=socket.gaierror(-2, "Name or service not known")))
        self.assertEqual(r["status"], "ok")           # the tool worked, the network did not
        self.assertTrue(r["internet_by_ip"]["reachable"])
        self.assertFalse(r["dns"]["ok"])
        self.assertIsNone(r["website"]["reachable"])  # step 3 skipped
        self.assertIn("not tested", r["summary"])

    def test_network_completely_down(self):
        r = self.run_check(connect=mock.MagicMock(side_effect=OSError("Network is unreachable")),
                           dns=mock.MagicMock(side_effect=socket.gaierror(-3, "Temporary failure")))
        self.assertEqual(r["status"], "ok")
        self.assertFalse(r["internet_by_ip"]["reachable"])
        self.assertFalse(r["dns"]["ok"])
        self.assertIn("unreachable", r["internet_by_ip"]["error"])

    def test_second_public_ip_is_tried(self):
        connect = mock.MagicMock(side_effect=[OSError("first fails"), mock.MagicMock(), mock.MagicMock()])
        r = self.run_check(connect=connect)
        self.assertEqual(r["internet_by_ip"]["tested"], "8.8.8.8:443")

    def test_website_unreachable_while_dns_ok(self):
        connect = mock.MagicMock(side_effect=[mock.MagicMock(), OSError("refused")])
        r = self.run_check(connect=connect)
        self.assertFalse(r["website"]["reachable"])

    def test_dns_timeout(self):
        with mock.patch.object(system_tools, "DNS_TIMEOUT", 0.1):
            r = self.run_check(dns=mock.MagicMock(side_effect=lambda *a, **k: __import__("time").sleep(1)))
        self.assertFalse(r["dns"]["ok"])
        self.assertIn("TimeoutError", r["dns"]["error"])

    def test_invalid_hostnames(self):
        for bad in ("", "  ", 5, "http://example.com", "exa mple.com", "a..b", "x/y", "-bad.com"):
            self.assertEqual(execute_tool("check_network", {"hostname": bad})["status"], "error", bad)

    def test_hostname_is_normalised(self):
        r = self.run_check(hostname="  Example.COM ")
        self.assertEqual(r["hostname"], "example.com")

    def test_unexpected_crash_is_caught(self):
        with mock.patch.object(system_tools, "check_network", side_effect=RuntimeError("bug")), \
             mock.patch.dict("tools.TOOLS", {"check_network": (system_tools.validate_network_arguments,
                                                              system_tools.check_network)}):
            r = execute_tool("check_network", {})
        self.assertEqual(r["status"], "error")
        self.assertIn("failed unexpectedly", r["message"])


if __name__ == "__main__":
    unittest.main()
