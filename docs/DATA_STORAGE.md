# RetailGrowth dataset storage

The raw UCI Online Retail II source is stored outside Git in the Hugging Face Storage Bucket:

`hf://buckets/Harshith003/credit-risk-storage/retailgrowth/uci-online-retail-ii/`

The workflow `.github/workflows/store-retail-dataset-in-hf-bucket.yml` downloads the official UCI archive, verifies its SHA-256 checksum, extracts the original workbook, uploads the archive, workbook and attribution metadata, then verifies the uploaded object sizes.

Run it from GitHub: **Actions → Store RetailGrowth dataset in Hugging Face Bucket → Run workflow**.

Required repository Actions secrets (already configured according to the project setup):
- `HF_S3_ACCESS_KEY_ID`
- `HF_S3_SECRET_ACCESS_KEY`
- `HF_S3_BUCKET` (must be `credit-risk-storage`)
- `HF_S3_ENDPOINT_URL` (for this namespace, normally `https://harshith003.s3.hf.co`)
- `HF_S3_REGION` (normally `us-east-1`)

The workflow writes only beneath `retailgrowth/uci-online-retail-ii/`; it does not alter the existing `lendingclub/` objects.

Source: Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. Licence: CC BY 4.0.
