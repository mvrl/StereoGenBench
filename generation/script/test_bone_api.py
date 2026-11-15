import unreal

asset = unreal.load_asset('/Game/DatasetImported/Characters/Ch41_nonPBR/SK_Ch41_nonPBR')
skel = asset.get_editor_property('skeleton')

actor = unreal.EditorLevelLibrary.spawn_actor_from_class(unreal.SkeletalMeshActor, unreal.Vector(0, 0, -10000))
mc = actor.skeletal_mesh_component
mc.set_skeletal_mesh_asset(asset)

try:
    names = mc.get_bone_names()
    print("A get_bone_names type={} len={}".format(type(names), len(names)))
    if len(names) > 0:
        print("  first 3: {}".format([str(n) for n in names[:3]]))
except Exception as e:
    print("A get_bone_names failed: {}".format(e))

try:
    print("B get_num_bones={}".format(mc.get_num_bones()))
except Exception as e:
    print("B failed: {}".format(e))

try:
    print("C get_bone_name(0)={}".format(mc.get_bone_name(0)))
except Exception as e:
    print("C failed: {}".format(e))

try:
    skel_names = skel.get_bone_names()
    print("D skel.get_bone_names len={}".format(len(skel_names)))
except Exception as e:
    print("D failed: {}".format(e))

try:
    bone_names = unreal.AnimationLibrary.get_bone_names(skel)
    print("E AnimationLibrary len={}".format(len(bone_names)))
except Exception as e:
    print("E failed: {}".format(e))

actor.destroy_actor()
print("DONE")
