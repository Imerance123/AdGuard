#!/bin/bash
cd /root/autodl-tmp/adguard
python -m uvicorn api.server:app --host 0.0.0.0 --port 8000
