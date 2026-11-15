# Asset Manifest

This repository does not redistribute third-party Unreal environment packs or licensed FBX binaries. It documents the asset categories and content roots expected by the pipeline so that the project can be reconstructed with locally downloaded assets.

## External Sources

- Environment packs: free assets downloaded through Fab and added to the Unreal project under matching `/Game/...` roots
- Character FBX source: Mixamo Characters
  - https://www.mixamo.com/#/?page=1&type=Character
- Motion FBX source: Mixamo Motions and Motion Packs
  - https://www.mixamo.com/#/?page=1&type=Motion%2CMotionPack

## Character and Motion Interface

The pipeline can import locally provided FBX assets from:

- `./external_assets/characters`
- `./external_assets/actions`

Current configuration expects:

- `15` character FBX files
- `30` animation FBX files

Imported UE content roots:

- Characters: `/Game/DatasetImported/Characters`
- Animations: `/Game/DatasetImported/Animations`

## Environment Packs Used by the Current Dataset Snapshot

The table below lists the dataset-facing environments used by the final public snapshot, the corresponding UE content roots, and representative `.umap` entries expected by launchers or validation scripts.

| Dataset-facing environment | UE content root | Representative UE map path(s) | Source channel |
| --- | --- | --- | --- |
| `AbandonedPowerPlant` | `/Game/AbandonedPowerPlant` | `/Game/AbandonedPowerPlant/Maps/PowerPlant` | Fab free environment pack |
| `AssetsvilleTown` | `/Game/AssetsvilleTown` | `/Game/AssetsvilleTown/Maps/Demonstration` | Fab free environment pack |
| `Car_Dealer` | `/Game/Car_Dealer` | `/Game/Car_Dealer/Maps/Demo` | Fab free environment pack |
| `DeepWaterStation_DemoMapScalabilityEpic` | `/Game/DeepWaterStation` | `/Game/DeepWaterStation/Maps/DemoMapScalabilityEpic`, `/Game/DeepWaterStation/Maps/DemoMapScalabilityCinematic` | Fab free environment pack |
| `Downtown_West` | `/Game/Downtown_West` | `/Game/Downtown_West/Maps/Demo_Environment` | Fab free environment pack |
| `GangnyeongieonComplex` | `/Game/GangnyeongieonComplex` | `/Game/GangnyeongieonComplex/Maps/Demo_Gangnyeongjeon` | Fab free environment pack |
| `GeunjeongjeonComplex` | `/Game/GeunjeongjeonComplex` | `/Game/GeunjeongjeonComplex/Map/Demo_Geunjeongjeon` | Fab free environment pack |
| `JapaneseStyleRoom` | `/Game/JapaneseStyleRoom` | `/Game/JapaneseStyleRoom/Levels/Map_Day` | Fab free environment pack |
| `JesuhabComplex` | `/Game/JesuhabComplex` | `/Game/JesuhabComplex/Jesuhab/Map/Demo_Jesuhab` | Fab free environment pack |
| `Light_Foliage` | `/Game/Light_Foliage` | `/Game/Light_Foliage/Maps/Showcase` | Fab free environment pack |
| `Modular_Scifi_Mechanic_Base` | `/Game/Modular_Scifi_Mechanic_Base` | `/Game/Modular_Scifi_Mechanic_Base/Map/Map` | Fab free environment pack |
| `OWD_Yucca_Pack` | `/Game/OWD_Yucca_Pack` | `/Game/OWD_Yucca_Pack/Maps/Scene` | Fab free environment pack |
| `ProceduralBuildingGenerator` | `/Game/ProceduralBuildingGenerator` | `/Game/ProceduralBuildingGenerator/Maps/Demo_GhostCity` | Fab free environment pack |
| `ProceduralNtr_vol2` | `/Game/ProceduralNtr_vol2` | `/Game/ProceduralNtr_vol2/maps/Demo_Scene` | Fab free environment pack |
| `ROCKY_SAND_PACK` | `/Game/ROCKY_SAND_PACK` | `/Game/ROCKY_SAND_PACK/maps/Volume01` ... `/Game/ROCKY_SAND_PACK/maps/Volume20` | Fab free environment pack |
| `RestaurantScene` | `/Game/RestaurantScene` | `/Game/RestaurantScene/Maps/Showcase` | Fab free environment pack |
| `STF_TestMap` | `/Game/STF` | `/Game/STF/Pack03-LandscapePro/Maps/TestMap` | Fab free environment pack |
| `Scene_Bazaar_Vol1` | `/Game/Scene_Bazaar_Vol1` | `/Game/Scene_Bazaar_Vol1/Maps/Historic_Bazaar_Vol1` | Fab free environment pack |
| `Scene_Saloon` | `/Game/Scene_Saloon` | `/Game/Scene_Saloon/Maps/Historic_Saloon` | Fab free environment pack |
| `Scene_UnfinishedBuilding` | `/Game/Scene_UnfinishedBuilding` | `/Game/Scene_UnfinishedBuilding/Maps/Industrial_UnfinishedBuilding` | Fab free environment pack |
| `Scene_Warehouse` | `/Game/Scene_Warehouse` | `/Game/Scene_Warehouse/Maps/Industrial_Warehouse` | Fab free environment pack |
| `SeyeonjeongPavilion` | `/Game/SeyeonjeongPavilion` | `/Game/SeyeonjeongPavilion/Level/Demo` | Fab free environment pack |
| `Stylized_Egypt` | `/Game/Stylized_Egypt` | `/Game/Stylized_Egypt/Maps/Stylized_Egypt_Demo` | Fab free environment pack |
| `UndergroundSciFi` | `/Game/UndergroundSciFi` | `/Game/UndergroundSciFi/Maps/UndergroundSciFi_Demo`, `/Game/UndergroundSciFi/Maps/DemoMap3` | Fab free environment pack |
| `UtopianCity` | `/Game/UtopianCity` | `/Game/UtopianCity/Maps/UtopianCityDemoMap` | Fab free environment pack |

## Reviewer-Friendly Reconstruction Path

To reconstruct a runnable local project:

1. Install Unreal Engine `5.5.x`.
2. Add the required free Fab packs so their `/Game/...` content roots match the table above.
3. Download Mixamo characters and motions.
4. Place FBX files into:
   - `external_assets/characters`
   - `external_assets/actions`
5. Open `StereoDataset.uproject` and run the pipeline entrypoints described in `README.md`.

## Redistribution Note

This package documents asset dependencies for reproducibility only. It does not assert redistribution rights for the original third-party assets.
