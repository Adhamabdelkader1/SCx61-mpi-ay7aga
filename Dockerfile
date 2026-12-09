# SCx61 capstone - one image for all three cluster nodes.
#
# Built from the Week 1 cluster image (ssh + the shared keypair that lets any
# node reach any other by name) with the Week 2 MPI delta (Open MPI + mpi4py)
# and the Python stack this project needs.
#
# Everything is installed from Debian bookworm's own packages on purpose:
# mpi4py has to be linked against the SAME Open MPI build that mpirun comes
# from, and building it from source would need a compiler on every student
# machine. The versions that come out of this are pinned in requirements.txt
# and printed at the end of the build.
FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        openssh-server \
        openssh-client \
        openmpi-bin \
        python3 \
        python3-numpy \
        python3-mpi4py \
        python3-matplotlib \
        iputils-ping \
        iproute2 \
        net-tools \
        procps \
        sudo \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/run/sshd

# The account every lab and every mpirun launch runs as. Key-only SSH: no
# password auth anywhere in this cluster.
RUN useradd -m -s /bin/bash student \
    && echo "student ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/student \
    && mkdir -p /home/student/.ssh \
    && chmod 700 /home/student/.ssh

# ONE keypair generated at build time and trusted by every node, so any node
# can reach any other node by name with no per-node key exchange. This is the
# Week 1 pattern mpirun depends on.
RUN ssh-keygen -t ed25519 -N "" -f /home/student/.ssh/id_ed25519 -C "scx61-capstone" \
    && cat /home/student/.ssh/id_ed25519.pub >> /home/student/.ssh/authorized_keys \
    && chmod 600 /home/student/.ssh/authorized_keys /home/student/.ssh/id_ed25519 \
    && chmod 644 /home/student/.ssh/id_ed25519.pub \
    && chown -R student:student /home/student/.ssh

# No host-key prompts between OUR OWN disposable cluster nodes. Never do this
# against a host you do not own.
RUN printf 'Host node0 node1 node2 node3 node4\n\tStrictHostKeyChecking no\n\tUserKnownHostsFile /dev/null\n\tLogLevel ERROR\n' \
    > /home/student/.ssh/config \
    && chmod 600 /home/student/.ssh/config \
    && chown student:student /home/student/.ssh/config

# sshd's own host keys (the server identity, distinct from the client keys).
RUN ssh-keygen -A

# The repo is bind-mounted here by docker-compose.yml, at the same path on
# every node so one mpirun command works everywhere.
RUN mkdir -p /home/student/app && chown student:student /home/student/app

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod 755 /usr/local/bin/entrypoint.sh

# Evidence in the build log: the exact versions this image shipped with.
RUN python3 -c "import numpy, mpi4py, matplotlib; \
print('numpy', numpy.__version__); print('mpi4py', mpi4py.__version__); \
print('matplotlib', matplotlib.__version__)" \
    && mpirun --version | head -1

EXPOSE 22

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["/usr/sbin/sshd", "-D", "-e"]
