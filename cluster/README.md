# Cluster templates

`legacy/` preserves the original Slurm recipes by workflow. Machine paths and
account names have been replaced with `/path/to/workspace` and
`YOUR_SLURM_ACCOUNT`. The scripts still describe the old workspace layout,
partitions, environment names, and job dependencies; adapt them before use.

Some handoff scripts submit or cancel jobs. Repository validation does not
execute these scripts. For new runs, start with the documented Python
entrypoints and your cluster's normal scheduler configuration.
