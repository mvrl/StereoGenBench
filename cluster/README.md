# Cluster templates

`legacy/` holds the original Slurm recipes, grouped by workflow. Machine paths
and account names have been replaced with `/path/to/workspace` and
`YOUR_SLURM_ACCOUNT`. The workspace layout, partitions, environment names, and
job dependencies are those of the original cluster, so adapt them before use.

Some handoff scripts submit or cancel jobs. For new runs, start with the
documented Python entrypoints and your cluster's normal scheduler
configuration.
