#!/bin/bash
python - <<'PY'
import requests
import json
print("Skipping automated remote test: run locally after starting uvicorn.")
PY
