FROM apache/spark:3.5.8

USER root
RUN apt-get update && apt-get install -y --no-install-recommends     python3 python3-pip python3-venv  && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir pyspark==3.5.8 numpy pandas plotly kaleido jupyterlab notebook ipykernel

ENV PYSPARK_PYTHON=python3

# Course-wide Spark config (logging + optional console progress settings)
ENV SPARK_CONF_DIR=/BigData
ENV SPARK_SUBMIT_OPTS="-Dspark.ui.showConsoleProgress=false"

WORKDIR /BigData

USER root
RUN mkdir -p /home/sparkuser/.jupyter /home/sparkuser/.local/share/jupyter/runtime \
    && chown -R 185:0 /home/sparkuser /BigData

ENV HOME=/home/sparkuser
ENV JUPYTER_CONFIG_DIR=/home/sparkuser/.jupyter
ENV JUPYTER_RUNTIME_DIR=/home/sparkuser/.local/share/jupyter/runtime

USER 185
