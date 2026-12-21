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


if __name__ == "__main__":
    unittest.main()
