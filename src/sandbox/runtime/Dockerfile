FROM sagemath/sagemath:10.7@sha256:4f5589eb6c565949a006f8665de2876b8414410daf5ac554f4434a15d4f3d528

USER sage
COPY requirements.txt /opt/agent/requirements.txt
RUN sage -pip install --disable-pip-version-check --no-cache-dir --no-deps --require-hashes -r /opt/agent/requirements.txt
ENV MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
COPY environment.py /opt/agent/
RUN sage -python /opt/agent/environment.py
USER root
RUN mkdir /workspace && chown sage:sage /workspace && \
    ln -s /home/sage/sage/local/var/lib/sage/venv-python3.12.5/bin/python3 /usr/local/bin/runtime-python
COPY startup.py inspect_workspace.py transfer.py /opt/agent/
ENV HOME=/tmp PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
LABEL org.agent-math.runtime="1" org.agent-math.base="sagemath/sagemath:10.7@sha256:4f5589eb6c565949a006f8665de2876b8414410daf5ac554f4434a15d4f3d528"
WORKDIR /workspace
USER 1000:1000
ENTRYPOINT ["/usr/bin/sage","-python","/opt/agent/startup.py"]
CMD []
