# Streamlit Community Cloud deployment

Use the GitHub repository `ARUNADEVI-0716/CircuitScholar-AI`, branch `cloud-deployment`, and app file `cloud/app.py`. In **Advanced settings**, select Python 3.11. Deploy a public Community Cloud app using the free tier. The app needs no secrets, paid inference or Qwen model.

The cloud entry point uses [cloud requirements](requirements.txt), which reuse the [local pins](../requirements.txt) and select CPU-only PyTorch for Linux. Keep using the [original setup](../README.md#installation-and-setup) for Windows.

First load downloads the pinned BGE and TinyBERT snapshots and retrieves the two exact Fiore editions from the author's site. It verifies the PDF and model hashes, regenerates the full 1,337-chunk corpus, checks its original SHA-256 fingerprint, and generates the FAISS index and embeddings. The existing index loader validates chunk ordering and index and embedding checksums. The generated vector files have their own checksums because numerical output can differ across platforms. The downloaded PDFs are temporary. Models, chunks and indexes are reused from the ignored `artifacts/cloud` directory while the host retains it. A new container can take several minutes to provision. Check the startup log for elapsed time and peak memory if provisioning fails or is slow.

## Textbook attribution

James M. Fiore, © James M. Fiore, published via dissidents. The verified editions are *DC Electrical Circuit Analysis: A Practical Approach*, v1.0.14, 11 December 2025, and *Semiconductor Devices: Theory and Application*, 2E v2.0.10, 4 August 2026. The author makes these available under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This is a noncommercial educational deployment. Extracted, normalized and displayed excerpts retain the same terms. The books' copyright notices reserve third-party datasheets and other material to their respective owners. The app uses native text and does not serve book PDFs, figures or scanned datasheets. The internship brief requires keeping the PDFs out of the repository. [Author’s source editions](https://dissidents.com/books.htm)

## Redeploy and verify

Push deployment changes to `cloud-deployment` and use **Manage app** to monitor the deployment or reboot. If a source PDF changes, initialization stops at the hash check. Restore a byte-identical author-hosted source for that edition before attempting a redeploy. Changing editions requires rebuilding provenance, reconciling the fingerprint and rerunning evaluation.

Open the public URL in a signed-out browser. Wait for knowledge-base readiness, check both retrieval modes, and try a conceptual question, an Ohm's law calculation and an unsupported question. Inspect the physical-page citations, exact excerpts, mathematical steps and evaluation tab. Verify conversation reset and a second question on the same instance.
