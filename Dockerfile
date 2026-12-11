FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements.txt .

# 1) CPU-only PyTorch, from the PyTorch CPU index ONLY. PyPI's Linux torch wheels depend on the
#    multi-GB CUDA/NVIDIA libraries, which this service never uses. (--index-url, not
#    --extra-index-url: with an extra index pip may still pick the CUDA build from PyPI.)
ARG TORCH_SPEC="torch>=2.4,<3"
RUN pip install --index-url https://download.pytorch.org/whl/cpu "${TORCH_SPEC}"

# 2) Everything else from PyPI. torch is already satisfied, so pip leaves the CPU build in place.
RUN pip install -r requirements.txt

# 3) Fail the build if a CUDA build of torch or any NVIDIA package ended up in the image,
#    or if scikit-learn does not match the version the artifacts were pickled with (F5).
RUN python -c "import torch; assert torch.version.cuda is None, 'CUDA torch build installed: ' + str(torch.version.cuda); print('torch', torch.__version__, 'CPU-only')" \
 && if pip list --format=freeze | grep -i '^nvidia-'; then echo 'NVIDIA packages found in image' >&2; exit 1; fi \
 && python -c "import re, sklearn; pin = re.search(r'^scikit-learn==(\S+)', open('requirements.txt').read(), re.M).group(1); assert sklearn.__version__ == pin, (sklearn.__version__, pin); print('scikit-learn', sklearn.__version__)"

COPY app ./app
COPY training ./training
COPY artifacts ./artifacts
COPY configs ./configs
COPY docs ./docs
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
ENV PORT=10000
EXPOSE 10000
CMD ["sh","-c","uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers"]
