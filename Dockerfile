FROM python:3.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /work/HARM
COPY . .
RUN bash install.sh && mkdir -p results delta/results && chown -R 65534:65534 results delta
USER 65534:65534
ENTRYPOINT ["bash","run.sh"]
CMD ["--demo"]
