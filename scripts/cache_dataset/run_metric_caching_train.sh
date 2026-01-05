TRAIN_TEST_SPLIT=navmini
export NUPLAN_MAP_VERSION="/D2/NXT/vlm/dataset/navsim/maps/nuplan-maps-v1.0.json"
export NUPLAN_MAPS_ROOT="/D2/NXT/vlm/dataset/navsim/maps"
export NAVSIM_EXP_ROOT="/D2/NXT/vlm/chenhaiying/recogdrive-main/exp"
export NAVSIM_DEVKIT_ROOT="/D2/NXT/vlm/chenhaiying/recogdrive-main"
export OPENSCENE_DATA_ROOT="/D2/NXT/vlm/dataset/navsim"
CACHE_PATH=$NAVSIM_EXP_ROOT/metric_cache

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_metric_caching.py \
train_test_split=$TRAIN_TEST_SPLIT \
cache.cache_path=$CACHE_PATH