import os
import unittest
from unittest.mock import patch

import api_gateway


class GatewayPortTests(unittest.TestCase):
    def test_uses_env_port_when_provided(self):
        with patch.dict(os.environ, {"GATEWAY_PORT": "9001"}, clear=False):
            self.assertEqual(api_gateway.resolve_gateway_port(), 9001)

    def test_falls_back_to_next_port_when_requested_port_is_busy(self):
        with patch("api_gateway.is_port_available", side_effect=[False, True]):
            self.assertEqual(api_gateway.resolve_gateway_port(8000), 8001)

    def test_gateway_bind_host_defaults_to_loopback(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(api_gateway.resolve_gateway_host(), "127.0.0.1")

    def test_gateway_bind_host_accepts_all_interfaces_for_containers(self):
        with patch.dict(os.environ, {"GATEWAY_BIND_HOST": "0.0.0.0"}, clear=False):
            self.assertEqual(api_gateway.resolve_gateway_host(), "0.0.0.0")

    def test_gateway_bind_host_rejects_unknown_host(self):
        with patch.dict(os.environ, {"GATEWAY_BIND_HOST": "external.example"}, clear=False):
            self.assertEqual(api_gateway.resolve_gateway_host(), "127.0.0.1")


if __name__ == "__main__":
    unittest.main()
