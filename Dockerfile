FROM condaforge/miniforge3:24.11.3-2

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# Single env (/app/env): MCP server + NucleicBERT stack. All scripts hard-code
# device "cpu", so CPU-only PyTorch wheels are used (no GPU needed).
RUN mamba create -y -p /app/env python=3.10 pip && mamba clean -afy
RUN /app/env/bin/pip install --no-cache-dir \
      torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
RUN /app/env/bin/pip install --no-cache-dir \
      fastmcp==2.14.1 "mcp<2" loguru==0.7.3 \
      transformers==4.57.3 tokenizers==0.22.1 pytorch-lightning==2.6.0 torchmetrics==1.8.2 \
      torchinfo==1.8.0 numpy==2.2.6 pandas==2.3.3 scipy==1.15.3 scikit-learn \
      matplotlib==3.10.8 seaborn==0.13.2 plotly==6.5.0 pyyaml==6.0.3 tqdm

# NucleicBERT source (imported from repo/NucleicBERT by scripts/*.py), pinned commit
ARG NB_COMMIT=7a35161e2b37dea77d40cf8b28b52867f20fb845
RUN for i in 1 2 3; do git clone https://github.com/KIT-MBS/NucleicBERT /app/repo/NucleicBERT && break; sleep 5; done \
    && git -C /app/repo/NucleicBERT checkout ${NB_COMMIT} \
    && rm -rf /app/repo/NucleicBERT/.git

COPY --chmod=a+rX src/ ./src/
COPY --chmod=a+rX scripts/ ./scripts/
COPY --chmod=a+rX configs/ ./configs/
COPY --chmod=a+rX examples/ ./examples/

# Lightning trainers write lightning_logs/ into the working dir (/app)
RUN mkdir -p /app/jobs /app/results /app/tmp /app/models /app/lightning_logs \
    && chmod a+rwx /app /app/jobs /app/results /app/tmp /app/models /app/lightning_logs

ENV HOME=/tmp \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torch_cache \
    PATH=/app/env/bin:$PATH
ENTRYPOINT []
CMD ["/app/env/bin/python", "src/server.py"]
