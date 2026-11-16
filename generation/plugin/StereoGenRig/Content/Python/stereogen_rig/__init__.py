"""StereoGenRig: multi-camera RGB and depth generation for Unreal Editor.

Inside the editor's Python console::

    import stereogen_rig
    stereogen_rig.run("D:/configs/my_run.toml")
    print(stereogen_rig.spawn_points_block())
"""

__version__ = "0.1.0"


def run(config_path, quit_on_finish: bool = False) -> None:
    """Start generation for a config file. Requires Unreal Editor."""
    from . import editor

    editor.run(config_path, quit_on_finish=quit_on_finish)


def spawn_points_block(actor_class_name: str = "TargetPoint") -> str:
    """Return a ``[spawn]`` config block from marker actors in the open map."""
    from . import editor

    return editor.spawn_points_block(actor_class_name)
