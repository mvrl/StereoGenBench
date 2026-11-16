"""Editor startup hook: start a run when STEREOGEN_CONFIG names a config file."""

import os

if os.environ.get("STEREOGEN_CONFIG", "").strip():
    import unreal

    try:
        from stereogen_rig import editor

        editor.schedule_run_from_environment()
    except Exception as exc:
        unreal.log_error(f"[StereoGenRig] Could not schedule the configured run: {exc}")
