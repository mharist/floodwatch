FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    openmpi-bin \
    libopenmpi-dev \
    libomp-dev \
    python3 \
    python3-pip \
    python3-dev \
    gdal-bin \
    libgdal-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip3 install --no-cache-dir \
    numpy pandas scipy pillow pyyaml fastapi uvicorn httpx pytest matplotlib rasterio

COPY . /app

RUN cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && \
    cmake --build build -j"$(nproc)"

# Generate default synthetic dataset so the container runs out of the box
RUN python3 -m preprocess.synth_data --out data --nx 200 --ny 200 --dx 90

EXPOSE 8000

ENV FW_SOLVER_BIN=/app/build/floodwatch_solver
ENV OMPI_ALLOW_RUN_AS_ROOT=1
ENV OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

CMD ["uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
