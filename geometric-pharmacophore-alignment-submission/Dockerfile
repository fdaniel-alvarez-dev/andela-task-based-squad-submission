FROM mambaorg/micromamba:1.5.8

WORKDIR /app

COPY environment.yml /tmp/environment.yml
RUN micromamba install -y -n base -f /tmp/environment.yml && \
    micromamba clean --all --yes

COPY src/ /app/src/
COPY scripts/ /app/scripts/
COPY README.md /app/README.md

ENV PYTHONPATH=/app

USER root

ENTRYPOINT ["/opt/conda/bin/python", "-m", "src.dock", "--input", "/root/data/targets.json", "--output", "/root/results/docked_poses.sdf"]
