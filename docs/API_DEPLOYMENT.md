# FastAPI service and Render deployment

## Start locally

```bash
pip install -r requirements.txt
pip install -e .
uvicorn retailgrowth.api:app --reload --host 127.0.0.1 --port 8000
```

- Interactive schema: `/docs`
- Liveness: `/health`
- Readiness: `/ready`
- Aggregate dashboard payload: `/api/v1/dashboard`

## Dashboard-compatible routes

| Route | Payload |
|---|---|
| `GET /api/v1/quality` | Existing `quality_audit.json` object |
| `GET /api/v1/eda` | Existing `eda_summary.json` object |
| `GET /api/v1/evaluation` | Existing `evaluation.json` object |
| `GET /api/v1/monthly-trends` | JSON array of monthly CSV rows |
| `GET /api/v1/top-countries` | JSON array of country CSV rows |
| `GET /api/v1/top-products` | JSON array of product CSV rows |
| `GET /api/v1/segment-profiles` | JSON array of segment CSV rows |
| `GET /api/v1/product-affinity` | JSON array of product-pair CSV rows |

The dashboard's current local file layout remains unchanged. The API maps those files to JSON responses and does not change analytical definitions.

## Object-store hydration manifest

The API can hydrate generated artefacts from the Hugging Face S3-compatible bucket at startup. Configure `HF_S3_BUCKET`, `HF_S3_ENDPOINT_URL`, `HF_S3_ACCESS_KEY_ID`, `HF_S3_SECRET_ACCESS_KEY`, and `HF_S3_PREFIX`.

The manifest defaults to `$HF_S3_PREFIX/manifest.json`; override its complete key with `HF_S3_MANIFEST_KEY`. Its schema is:

```json
{
  "artifacts": {
    "eda": {
      "path": "reports/eda/eda_summary.json",
      "key": "retailgrowth/uci-online-retail-ii/reports/eda/eda_summary.json",
      "size": 1234,
      "sha256": "64-character-lowercase-sha256"
    }
  }
}
```

Include each artefact used by the dashboard. The service downloads to a temporary file, verifies exact byte size and SHA-256, then atomically replaces the local file. Manifest paths are restricted to the project root.

`POST /admin/hydrate` triggers the same process manually. Do not expose it to untrusted clients: add authentication or disable the route before production exposure.

## Render

The repository's `render.yaml` defines a web service using `uvicorn retailgrowth.api:app --host 0.0.0.0 --port $PORT`. The blueprint asks Render to collect bucket secrets as environment variables. Set `HF_S3_MANIFEST_KEY` to the manifest's actual object key once the artifact-publishing workflow has created it.

The existing dataset workflow uploads the source workbook, not processed dashboard outputs. It must be extended to publish the generated API artefacts and manifest (with byte size and SHA-256) before startup hydration can report ready. Until then, a deployment without pre-bundled outputs returns HTTP 503 from `/ready`; `/health` remains available for liveness.

Use object storage or a persistent service for durable runtime artefacts. Do not assume local disk survives redeploys or instance replacement.
