#!/bin/sh
cd "/home/cloud/Strata"
exec "/home/cloud/Strata/.venv/bin/python" "/home/cloud/Strata/serve/server.py" "--engine" "strata" "--config" "/home/cloud/Strata/strata-iq3_xxs.json" "--port" "8090" "--open"
