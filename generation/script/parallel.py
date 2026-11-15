import unreal

# ================= 配置区 =================
CAMERA_NAMES = [
    "Local_Cam_L",
    "Local_Cam_R_1",
    "Local_Cam_R_2",
    "Local_Cam_R_3",
    "Local_Cam_R_4",
    "Local_Cam_R_5",
]
FRAME_COUNT = 81
PRESET_PATH = "/Game/settings_with_depth.settings_with_depth"

# 强制写死你的物理硬盘根目录（保证100%存到这里，避免盲盒）
OUTPUT_ROOT = "./_workspace/Output/"
# ==========================================

# 1. 检查并获取当前打开的主 Sequence
seq = unreal.LevelSequenceEditorBlueprintLibrary.get_current_level_sequence()
if not seq:
    unreal.log_error("请先在编辑器里双击打开你的主 Level Sequence！")
    raise RuntimeError("No active level sequence")

seq_path_full = seq.get_path_name()
seq_base_path = seq_path_full.split('.')[0]
seq_name = seq.get_name()
seq_dir = unreal.Paths.get_path(seq_base_path)

def find_binding_by_name(sequence, name):
    for b in sequence.get_bindings():
        if b.get_name() == name:
            return b
        try:
            if unreal.MovieSceneBindingExtensions.get_name(b) == name:
                return b
        except Exception:
            pass
    return None

def bind_full_length_camera_cut(sequence, camera_name):
    binding = find_binding_by_name(sequence, camera_name)
    if not binding:
        unreal.log_error(f"没找到相机 binding: {camera_name}")
        return False

    tracks = sequence.find_tracks_by_type(unreal.MovieSceneCameraCutTrack)
    if tracks:
        cut_track = tracks[0]
    else:
        cut_track = sequence.add_track(unreal.MovieSceneCameraCutTrack)

    for sec in list(cut_track.get_sections()):
        cut_track.remove_section(sec)

    sec = cut_track.add_section()
    sec.set_range(0, FRAME_COUNT)
    
    guid = unreal.MovieSceneBindingExtensions.get_id(binding)
    obj_id = unreal.MovieSceneObjectBindingID()
    obj_id.set_editor_property("guid", guid)
    sec.set_camera_binding_id(obj_id)

    # 尝试绕过源码控制弹窗保存
    unreal.EditorAssetLibrary.save_asset(sequence.get_path_name(), only_if_is_dirty=False)
    return True

# 2. 准备 MRQ 队列
queue_subsystem = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem)
queue = queue_subsystem.get_queue()

for old_job in list(queue.get_jobs()):
    queue.delete_job(old_job)

preset = unreal.EditorAssetLibrary.load_asset(PRESET_PATH)
if not preset:
    unreal.log_error(f"❌ 找不到预设文件: {PRESET_PATH}")
    raise RuntimeError("Preset not found")

# UE 5.5 新写法获取 World
editor_world = unreal.UnrealEditorSubsystem().get_editor_world()
world_path = editor_world.get_path_name()

# 3. 循环创建 6 个独立的 Job
for cam_name in CAMERA_NAMES:
    unreal.log(f"正在准备相机: {cam_name} ...")
    
    # 动态克隆专属 Sequence，避免异步覆盖
    temp_package_path = f"{seq_dir}/{seq_name}_{cam_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(temp_package_path):
        unreal.EditorAssetLibrary.delete_asset(temp_package_path)
        
    duplicated_asset = unreal.EditorAssetLibrary.duplicate_asset(seq_base_path, temp_package_path)
    if not duplicated_asset:
        unreal.log_error(f"无法复制 Sequence 给 {cam_name}")
        continue
        
    temp_seq = unreal.LevelSequence.cast(duplicated_asset)
    if not bind_full_length_camera_cut(temp_seq, cam_name):
        continue

    job = queue.allocate_new_job(unreal.MoviePipelineExecutorJob)
    job.job_name = cam_name
    
    # UE 5.5 属性赋值写法
    job.sequence = unreal.SoftObjectPath(temp_seq.get_path_name())
    job.map = unreal.SoftObjectPath(world_path)

    job.set_preset_origin(preset)
    config = job.get_configuration()
    config.copy_from(preset)

    output_setting = config.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting)
    
    # 【终极修复区】：锁死根目录 + 使用 {job_name} 绕过相机实体同名 Bug
    output_setting.output_directory = unreal.DirectoryPath(OUTPUT_ROOT)
    output_setting.file_name_format = "{job_name}/{job_name}.{frame_number}"
    
    output_setting.use_custom_playback_range = True
    output_setting.custom_start_frame = 0
    output_setting.custom_end_frame = FRAME_COUNT - 1
    
    unreal.log(f"✅ {cam_name} 渲染任务已就绪！")

# 4. 触发执行引擎！
executor = unreal.MoviePipelinePIEExecutor()
queue_subsystem.render_queue_with_executor_instance(executor)

unreal.log("🚀 批量渲染已启动！请勿关闭弹出的预览窗口，等待 6 轮跑完。")