"""The tests start small servers on this machine. A proxy setting must not send those calls elsewhere."""

import os

os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
