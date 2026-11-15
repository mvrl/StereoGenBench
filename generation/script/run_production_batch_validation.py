import importlib

import run_production_batch


def run_validation_batch():
    importlib.reload(run_production_batch)

    run_production_batch.USE_DISCOVERED_MAPS = False
    run_production_batch.MAP_PATHS = [
        "/Game/JapaneseStyleRoom/Levels/Map_Day",
        "/Game/RestaurantScene/Maps/Showcase",
        "/Game/UndergroundSciFi/Maps/UndergroundSciFi_Demo",
    ]
    run_production_batch.TOTAL_SCENES = 3
    run_production_batch.SCENES_PER_MAP = 1
    run_production_batch.RANDOM_SEED = None
    run_production_batch.OUTPUT_DIR = "./_workspace/OutputProduction_validation"
    run_production_batch.FALLBACK_OUTPUT_DIRS = []
    run_production_batch.OUTPUT_MIN_FREE_GB = 10
    run_production_batch.RESUME_FROM_EXISTING_OUTPUT = False
    run_production_batch.HOST_PYTHON_EXECUTABLE = "python"
    run_production_batch.RGB_CRF = 18
    run_production_batch.CAMERA_COUNT = 6
    run_production_batch.IMPORT_LOCAL_FBX_ASSETS = False
    run_production_batch.REIMPORT_LOCAL_FBX_ASSETS = False
    run_production_batch.MAX_SCENE_GENERATION_ATTEMPTS = 24
    run_production_batch.MAX_RENDER_RETRIES_PER_SCENE = 2
    run_production_batch.PREFERRED_FIRST_MAP = "/Game/JapaneseStyleRoom/Levels/Map_Day"

    return run_production_batch.run_production_batch()


if __name__ == "__main__":
    run_validation_batch()
