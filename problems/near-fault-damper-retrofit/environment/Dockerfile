FROM python:3.11-slim

ARG PROBLEM_DIR=.

RUN useradd --create-home --uid 1000 agent
RUN python -m pip install --no-cache-dir numpy==2.0.2 openseespy==3.7.1.2

COPY --chown=root:root ${PROBLEM_DIR}/data/ /data/
RUN chmod -R a+rX /data

COPY --chown=root:root ${PROBLEM_DIR}/scorer/data/ /mcp_server/data/
COPY --chown=root:root ${PROBLEM_DIR}/scorer/ /mcp_server/grader/
RUN rm -rf /mcp_server/grader/data \
    && chown -R root:root /mcp_server/data /mcp_server/grader \
    && find /mcp_server/data /mcp_server/grader -type d -exec chmod 0700 {} + \
    && find /mcp_server/data /mcp_server/grader -type f -exec chmod 0600 {} +

COPY --chown=root:root ${PROBLEM_DIR}/solution/ /mcp_server/solution/
RUN chmod -R a+rX /mcp_server/solution

USER agent
WORKDIR /workspace
