# Kernel repository

Follow /hpc/home/jq81/repos/AGENTS.md and this repository's ARCHITECTURE.md.
This repository owns reusable computation shared by dataset drivers. Keep
dataset-specific orchestration and generated analysis outputs outside it.
For coordinated changes, commit and integrate the kernel before updating drivers,
and record the exact kernel commit in each dependent driver commit.
