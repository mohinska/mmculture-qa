# Hugging Face Space (Docker SDK) for the Task 2 predictions viewer: app/streamlit_app.py of this repo.
# The image holds only the Python packages; start.sh fetches the code, dev data and preds when the Space starts.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

# Spaces run the container as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user

# what the viewer imports (requirements.txt also has torch and the scorer, which the viewer does not need)
RUN pip install --no-cache-dir --user "streamlit>=1.50" pandas pillow python-dotenv huggingface_hub

COPY --chown=user start.sh .
EXPOSE 8501
CMD ["bash", "start.sh"]
